//! Live parity of `OrtSparseEncoder` against the candle `inl-sparse` encoder
//! on the REAL `nlpai-lab/KURE-Sparse-nano` checkpoint (fp32, CPU).
//!
//! Needs the exported graphs (`scripts/ort/export_modernbert_splade_onnx.py`)
//! in `INL_ORT_MODEL_DIR` and the model in the Hugging Face cache:
//! `INL_ORT_MODEL_DIR=/tmp/kure-ort cargo test --release -p inl-ort --test ort_live -- --ignored --nocapture`

use inl_ort::{OrtDevice, OrtPrecision, OrtSparseEncoder, OrtSparseOptions};
use inl_sparse::{SparseEncoder, SparseOptions, SparseVector};

fn passages() -> Vec<String> {
    let tenk = "Item 1A. Risk Factors. Our business, financial condition and results of operations could be \
        materially and adversely affected by supply chain disruptions, inflationary pressures, and changes in \
        interest rates. We depend on a limited number of suppliers for certain key components, and any \
        interruption could delay product shipments and harm our revenue. ";
    vec![
        "삼성전자는 2025년 반도체 부문에서 영업이익 개선을 발표했으며 HBM 수요 증가가 주요 요인이라고 밝혔다.".to_string(),
        "계약 해지의 효력은 상대방에 대한 의사표시가 도달한 때 발생하며, 민법 제543조에 따라 소급효가 있다.".to_string(),
        "The quick brown fox jumps over the lazy dog while the committee reviews the quarterly budget.".to_string(),
        tenk.repeat(4),
        "짧은 문장".to_string(),
        format!("{} 한국어와 English가 섞인 연결 문장입니다. {}", tenk, tenk.repeat(2)),
        "Net revenue increased 12% year over year to $4.2 billion, driven by data center demand.".to_string(),
    ]
}

fn cosine(a: &SparseVector, b: &SparseVector) -> f32 {
    a.dot(b) / (a.dot(a).sqrt() * b.dot(b).sqrt())
}

fn top_overlap(a: &SparseVector, b: &SparseVector, k: usize) -> f32 {
    let top = |v: &SparseVector| -> std::collections::HashSet<u32> {
        let mut pairs: Vec<(u32, f32)> = v
            .indices()
            .iter()
            .copied()
            .zip(v.values().iter().copied())
            .collect();
        pairs.sort_by(|x, y| y.1.total_cmp(&x.1));
        pairs.into_iter().take(k).map(|p| p.0).collect()
    };
    let (ta, tb) = (top(a), top(b));
    ta.intersection(&tb).count() as f32 / tb.len().max(1) as f32
}

async fn parity(precision: OrtPrecision, min_cosine: f32, min_overlap: f32) {
    let dir = std::env::var("INL_ORT_MODEL_DIR").expect("INL_ORT_MODEL_DIR");
    let candle = SparseEncoder::new(SparseOptions {
        device: Some("cpu".into()),
        dtype: Some("f32".into()),
        ..SparseOptions::default()
    })
    .unwrap();
    let ort = OrtSparseEncoder::new(
        OrtSparseOptions::default()
            .with_id(dir)
            .with_device(OrtDevice::Cpu)
            .with_precision(precision),
    )
    .unwrap();
    let texts = passages();
    let want = candle.encode(&texts).await.unwrap();
    let got = ort.encode_passages(&texts).await.unwrap();
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        let (cos, overlap) = (cosine(g, w), top_overlap(g, w, 64));
        eprintln!(
            "{precision:?} text{i}: cosine={cos:.5} top64_overlap={overlap:.3} nnz={}/{}",
            g.len(),
            w.len()
        );
        assert!(cos >= min_cosine, "text{i} cosine {cos}");
        assert!(overlap >= min_overlap, "text{i} overlap {overlap}");
    }
    let query = ort.encode_query("반도체 영업이익 전망").await.unwrap();
    let query_ref = candle.encode_query("반도체 영업이익 전망").await.unwrap();
    assert!(cosine(&query, &query_ref) >= min_cosine);
}

#[tokio::test]
#[ignore = "needs exported ONNX graphs and the KURE-Sparse-nano checkpoint"]
async fn fp32_matches_candle() {
    parity(OrtPrecision::Fp32, 0.9999, 0.98).await;
}

#[tokio::test]
#[ignore = "needs exported ONNX graphs and the KURE-Sparse-nano checkpoint"]
async fn int8_stays_close_to_candle() {
    parity(OrtPrecision::Int8, 0.99, 0.90).await;
}

#[tokio::test]
#[ignore = "needs exported ONNX graphs and the KURE-Sparse-nano checkpoint"]
async fn directml_request_without_directml_runs_on_the_cpu() {
    let dir = std::env::var("INL_ORT_MODEL_DIR").expect("INL_ORT_MODEL_DIR");
    let ort = OrtSparseEncoder::new(
        OrtSparseOptions::default()
            .with_id(dir)
            .with_device(OrtDevice::DirectMl)
            .with_precision(OrtPrecision::Fp32),
    )
    .unwrap();
    let info = ort.identity().await.unwrap();
    if !cfg!(all(windows, feature = "directml")) {
        assert_eq!(info.device, "cpu");
    }
    assert_eq!(info.dtype, "f32");
    assert_eq!(info.dimension, 36282);
}
