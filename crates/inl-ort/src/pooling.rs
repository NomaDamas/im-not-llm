//! The host side of the ONNX graph: batch inputs in, SPLADE vectors out.
//!
//! The graph returns the per-term max over speaking positions of the decoder
//! logits (`[batch, vocab]`, bias included). Everything after that max is
//! monotone, so it runs here exactly as `inl-sparse` runs it: `ln(1 + relu(x -
//! shift))`, the vocabulary mask, then a max fold onto canonical terms.

use inl_core::{InlError, Result};
use inl_sparse::modernbert::SpladePooling;
use inl_sparse::SparseVector;

/// Right-padded `[batch, seq]` graph inputs, row-major.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphInputs {
    pub batch: usize,
    pub seq: usize,
    pub input_ids: Vec<i64>,
    pub attention_mask: Vec<i64>,
    /// 1 where a position may speak: a real token that is not a prefix marker.
    pub pool_mask: Vec<i64>,
}

pub fn build_inputs(rows: &[Vec<u32>], pad_id: u32, prefix_token_ids: &[u32]) -> GraphInputs {
    let seq = rows.iter().map(Vec::len).max().unwrap_or(0).max(1);
    let mut inputs = GraphInputs {
        batch: rows.len(),
        seq,
        input_ids: Vec::with_capacity(rows.len() * seq),
        attention_mask: Vec::with_capacity(rows.len() * seq),
        pool_mask: Vec::with_capacity(rows.len() * seq),
    };
    for row in rows {
        for &id in row {
            inputs.input_ids.push(i64::from(id));
            inputs.attention_mask.push(1);
            inputs
                .pool_mask
                .push(i64::from(!prefix_token_ids.contains(&id)));
        }
        for _ in row.len()..seq {
            inputs.input_ids.push(i64::from(pad_id));
            inputs.attention_mask.push(0);
            inputs.pool_mask.push(0);
        }
    }
    inputs
}

/// One row of graph output to a sparse vector.
pub fn pool_max_logits(max_logits: &[f32], pooling: &SpladePooling) -> Result<SparseVector> {
    if max_logits.iter().any(|logit| logit.is_nan()) {
        return Err(InlError::Inference(
            "ort sparse encoder produced non-finite weights".to_string(),
        ));
    }
    let shift = pooling.logit_shift as f32;
    let mut weights: Vec<f32> = max_logits
        .iter()
        .map(|&logit| (1.0 + (logit - shift).max(0.0)).ln())
        .collect();
    for &id in &pooling.masked_vocab_ids {
        if let Some(weight) = weights.get_mut(id as usize) {
            *weight = 0.0;
        }
    }
    let Some(canonical) = &pooling.canonical_ids else {
        return Ok(SparseVector::from_pairs(
            weights
                .iter()
                .enumerate()
                .map(|(term, &weight)| (term as u32, weight)),
        ));
    };
    let mut folded = vec![0f32; pooling.dimension(canonical.len())];
    for (&weight, &term) in weights.iter().zip(canonical) {
        let slot = &mut folded[term as usize];
        if weight > *slot {
            *slot = weight;
        }
    }
    Ok(SparseVector::from_pairs(
        folded
            .iter()
            .enumerate()
            .map(|(term, &weight)| (term as u32, weight)),
    ))
}

/// Put length-sorted results back in input order: `order[position]` is the
/// input that sat at `position` in the sorted run.
pub fn restore_order<T>(order: &[usize], sorted: Vec<T>) -> Result<Vec<T>> {
    if order.len() != sorted.len() {
        return Err(InlError::Inference(format!(
            "ort sparse encoder returned {} vectors for {} inputs",
            sorted.len(),
            order.len()
        )));
    }
    let mut slots: Vec<Option<T>> = (0..sorted.len()).map(|_| None).collect();
    for (position, value) in sorted.into_iter().enumerate() {
        slots[order[position]] = Some(value);
    }
    slots
        .into_iter()
        .map(|slot| {
            slot.ok_or_else(|| InlError::Inference("ort sparse encoder lost an input".to_string()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use inl_sparse::native::{longest_first, plan_batches};

    fn pooling(json: &str) -> SpladePooling {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn build_inputs_right_pads_and_masks_prefix_and_padding() {
        let rows = vec![vec![0, 50001, 7, 8], vec![0, 9]];
        let inputs = build_inputs(&rows, 4, &[50000, 50001]);
        assert_eq!((inputs.batch, inputs.seq), (2, 4));
        assert_eq!(inputs.input_ids, vec![0, 50001, 7, 8, 0, 9, 4, 4]);
        assert_eq!(inputs.attention_mask, vec![1, 1, 1, 1, 1, 1, 0, 0]);
        assert_eq!(inputs.pool_mask, vec![1, 0, 1, 1, 1, 1, 0, 0]);
    }

    #[test]
    fn pooling_applies_shift_relu_log1p_to_known_logits() {
        let p = pooling(r#"{"logit_shift": 10.0}"#);
        let vector =
            pool_max_logits(&[9.0, 10.0, 11.0, 10.0 + std::f32::consts::E - 1.0], &p).unwrap();
        assert_eq!(vector.indices(), &[2, 3]);
        assert!((vector.values()[0] - 2f32.ln()).abs() < 1e-6);
        assert!((vector.values()[1] - std::f32::consts::E.ln()).abs() < 1e-5);
    }

    #[test]
    fn pooling_silences_masked_vocab_and_a_row_with_no_speaker() {
        let p = pooling(r#"{"logit_shift": 1.0, "masked_vocab_ids": [1]}"#);
        let vector = pool_max_logits(&[5.0, 50.0, -10000.0], &p).unwrap();
        assert_eq!(vector.indices(), &[0]);
        assert!(pool_max_logits(&[-10000.0, -10000.0], &p)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn pooling_folds_canonical_terms_by_max() {
        let p = pooling(r#"{"logit_shift": 0.0, "canonical_ids": [0, 1, 1, 2]}"#);
        let vector = pool_max_logits(&[3.0, 1.0, 7.0, 0.0], &p).unwrap();
        assert_eq!(vector.indices(), &[0, 1]);
        assert!((vector.values()[0] - 4f32.ln()).abs() < 1e-6);
        assert!(
            (vector.values()[1] - 8f32.ln()).abs() < 1e-6,
            "max of the two folded terms"
        );
    }

    #[test]
    fn pooling_rejects_nan_logits() {
        let p = pooling(r#"{"logit_shift": 0.0}"#);
        assert!(pool_max_logits(&[1.0, f32::NAN], &p).is_err());
    }

    #[test]
    fn longest_first_batches_restore_to_input_order() {
        let lengths = [3usize, 9, 1, 9, 5];
        let order = longest_first(&lengths);
        let sorted_lengths: Vec<usize> = order.iter().map(|&i| lengths[i]).collect();
        let batches = plan_batches(&sorted_lengths, 2, 100);
        assert_eq!(batches.len(), 3);
        let encoded: Vec<usize> = batches
            .into_iter()
            .flat_map(|range| sorted_lengths[range].to_vec())
            .collect();
        assert_eq!(restore_order(&order, encoded).unwrap(), lengths.to_vec());
    }

    #[test]
    fn restore_order_refuses_a_short_result() {
        assert!(restore_order(&[1, 0], vec!["only one"]).is_err());
    }
}
