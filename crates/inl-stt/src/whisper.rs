use crate::config::WhisperConfig;
use candle_core::{DType, Device, Result, Tensor, D};
use candle_nn::{
    conv1d, embedding, linear, Conv1d, Conv1dConfig, Embedding, LayerNorm, Linear, Module,
    VarBuilder,
};
use inl_core::attention::{AttentionBackend, AttentionRequest, QUERY_TILE};
use inl_core::Result as InlResult;

struct StableLayerNorm {
    inner: LayerNorm,
    cast_to_f32: bool,
}

impl StableLayerNorm {
    fn new(size: usize, vb: VarBuilder) -> Result<Self> {
        let dtype = vb.dtype();
        let cast_to_f32 = dtype != DType::F32 && !vb.device().is_metal();
        let norm_dtype = if cast_to_f32 { DType::F32 } else { dtype };
        let weight = vb.get(size, "weight")?.to_dtype(norm_dtype)?;
        let bias = vb.get(size, "bias")?.to_dtype(norm_dtype)?;
        Ok(Self {
            inner: LayerNorm::new(weight, bias, 1e-5),
            cast_to_f32,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        if self.cast_to_f32 {
            let dtype = xs.dtype();
            self.inner
                .forward(&xs.to_dtype(DType::F32)?)?
                .to_dtype(dtype)
        } else {
            self.inner.forward(xs)
        }
    }
}

fn split_heads(xs: &Tensor, heads: usize, head_dim: usize) -> Result<Tensor> {
    let (batch, seq, _) = xs.dims3()?;
    if batch == 1 && seq == 1 {
        xs.reshape((1, heads, 1, head_dim))
    } else {
        xs.reshape((batch, seq, heads, head_dim))?
            .transpose(1, 2)?
            .contiguous()
    }
}

fn merge_heads(out: &Tensor, batch: usize, q_len: usize, d_model: usize) -> Result<Tensor> {
    if batch == 1 && q_len == 1 {
        out.reshape((1, 1, d_model))
    } else {
        out.transpose(1, 2)?
            .contiguous()?
            .reshape((batch, q_len, d_model))
    }
}

fn attend_with_backend(
    backend: AttentionBackend,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    causal: bool,
) -> Result<Tensor> {
    let (batch, heads, q_len, _) = q.dims4()?;
    let k_len = k.dim(2)?;
    match backend {
        AttentionBackend::MetalSdpa => {
            if causal && q_len > 1 && q_len < k_len {
                let mask = causal_mask(q_len, k_len, q.device(), q.dtype())?
                    .expand((batch, heads, q_len, k_len))?;
                candle_nn::ops::sdpa(q, k, v, Some(&mask), false, scale, 1.0)
            } else {
                let do_causal = causal && q_len > 1;
                candle_nn::ops::sdpa(q, k, v, None, do_causal, scale, 1.0)
            }
        }
        AttentionBackend::CpuFlash if q_len > 1 => {
            let q_seq = q.transpose(1, 2)?.contiguous()?;
            let k_seq = k.transpose(1, 2)?.contiguous()?;
            let v_seq = v.transpose(1, 2)?.contiguous()?;
            let mask = if causal {
                candle_nn::attention::AttnMask::causal_with_offset(k_len.saturating_sub(q_len))
            } else {
                candle_nn::attention::AttnMask::None
            };
            candle_nn::attention::flash_attn::<f32>(&q_seq, &k_seq, &v_seq, scale, mask, None, None)
        }
        AttentionBackend::Tiled if q_len > QUERY_TILE => {
            let kt = k.transpose(2, 3)?.contiguous()?;
            let q_scaled = (q * f64::from(scale))?;
            let past = k_len.saturating_sub(q_len);
            let mut blocks = Vec::with_capacity(q_len.div_ceil(QUERY_TILE));
            let mut start = 0;
            while start < q_len {
                let rows = QUERY_TILE.min(q_len - start);
                let mut scores = q_scaled.narrow(2, start, rows)?.matmul(&kt)?;
                if causal {
                    let mask = causal_mask_slice(rows, k_len, past + start, q.device(), q.dtype())?;
                    scores = scores.broadcast_add(&mask)?;
                }
                let probs = candle_nn::ops::softmax_last_dim(&scores.to_dtype(DType::F32)?)?
                    .to_dtype(q.dtype())?;
                blocks.push(probs.matmul(v)?);
                start += rows;
            }
            if blocks.len() == 1 {
                Ok(blocks.swap_remove(0))
            } else {
                Tensor::cat(&blocks, 2)
            }
        }
        _ => {
            let kt = k.transpose(2, 3)?;
            let scores = (q.matmul(&kt)? * f64::from(scale))?;
            let scores = if causal && q_len > 1 {
                let mask = causal_mask(q_len, k_len, q.device(), q.dtype())?;
                scores.broadcast_add(&mask)?
            } else {
                scores
            };
            let probs = candle_nn::ops::softmax_last_dim(&scores.to_dtype(DType::F32)?)?
                .to_dtype(q.dtype())?;
            probs.matmul(v)
        }
    }
}

struct FusedSelfAttention {
    qkv_proj: Linear,
    out_proj: Linear,
    d_model: usize,
    heads: usize,
    head_dim: usize,
    scale: f32,
    backend: AttentionBackend,
}

impl FusedSelfAttention {
    fn new(d_model: usize, heads: usize, backend: AttentionBackend, vb: VarBuilder) -> Result<Self> {
        let head_dim = d_model / heads;
        let q_w = vb.pp("q_proj").get((d_model, d_model), "weight")?;
        let q_b = vb.pp("q_proj").get(d_model, "bias")?;
        let k_w = vb.pp("k_proj").get((d_model, d_model), "weight")?;
        let k_b = Tensor::zeros(d_model, q_b.dtype(), q_b.device())?;
        let v_w = vb.pp("v_proj").get((d_model, d_model), "weight")?;
        let v_b = vb.pp("v_proj").get(d_model, "bias")?;
        let qkv_w = Tensor::cat(&[&q_w, &k_w, &v_w], 0)?;
        let qkv_b = Tensor::cat(&[&q_b, &k_b, &v_b], 0)?;
        let qkv_proj = Linear::new(qkv_w, Some(qkv_b));
        let out_proj = linear(d_model, d_model, vb.pp("out_proj"))?;
        Ok(Self {
            qkv_proj,
            out_proj,
            d_model,
            heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            backend,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        kv_cache: Option<&mut Option<(Tensor, Tensor)>>,
        causal: bool,
    ) -> Result<Tensor> {
        let (batch, seq, _) = xs.dims3()?;
        let qkv = self.qkv_proj.forward(xs)?;
        let q = split_heads(&qkv.narrow(2, 0, self.d_model)?, self.heads, self.head_dim)?;
        let mut k = split_heads(
            &qkv.narrow(2, self.d_model, self.d_model)?,
            self.heads,
            self.head_dim,
        )?;
        let mut v = split_heads(
            &qkv.narrow(2, 2 * self.d_model, self.d_model)?,
            self.heads,
            self.head_dim,
        )?;
        if let Some(cache) = kv_cache {
            if let Some((prev_k, prev_v)) = cache.as_ref() {
                k = Tensor::cat(&[prev_k, &k], 2)?;
                v = Tensor::cat(&[prev_v, &v], 2)?;
            }
            *cache = Some((k.clone(), v.clone()));
        }
        let out = attend_with_backend(self.backend, &q, &k, &v, self.scale, causal)?;
        let merged = merge_heads(&out, batch, seq, self.d_model)?;
        self.out_proj.forward(&merged)
    }
}

struct FusedCrossAttention {
    q_proj: Linear,
    kv_proj: Linear,
    out_proj: Linear,
    d_model: usize,
    heads: usize,
    head_dim: usize,
    scale: f32,
    backend: AttentionBackend,
}

impl FusedCrossAttention {
    fn new(d_model: usize, heads: usize, backend: AttentionBackend, vb: VarBuilder) -> Result<Self> {
        let head_dim = d_model / heads;
        let q_proj = linear(d_model, d_model, vb.pp("q_proj"))?;
        let k_w = vb.pp("k_proj").get((d_model, d_model), "weight")?;
        let v_w = vb.pp("v_proj").get((d_model, d_model), "weight")?;
        let v_b = vb.pp("v_proj").get(d_model, "bias")?;
        let k_b = Tensor::zeros(d_model, v_b.dtype(), v_b.device())?;
        let kv_w = Tensor::cat(&[&k_w, &v_w], 0)?;
        let kv_b = Tensor::cat(&[&k_b, &v_b], 0)?;
        let kv_proj = Linear::new(kv_w, Some(kv_b));
        let out_proj = linear(d_model, d_model, vb.pp("out_proj"))?;
        Ok(Self {
            q_proj,
            kv_proj,
            out_proj,
            d_model,
            heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            backend,
        })
    }

    fn project_kv(&self, xs: &Tensor) -> Result<(Tensor, Tensor)> {
        let kv = self.kv_proj.forward(xs)?;
        let k = split_heads(&kv.narrow(2, 0, self.d_model)?, self.heads, self.head_dim)?;
        let v = split_heads(
            &kv.narrow(2, self.d_model, self.d_model)?,
            self.heads,
            self.head_dim,
        )?;
        Ok((k, v))
    }

    fn forward(&self, xs: &Tensor, cross_kv: &(Tensor, Tensor)) -> Result<Tensor> {
        let (batch, seq, _) = xs.dims3()?;
        let q = split_heads(&self.q_proj.forward(xs)?, self.heads, self.head_dim)?;
        let out = attend_with_backend(self.backend, &q, &cross_kv.0, &cross_kv.1, self.scale, false)?;
        let merged = merge_heads(&out, batch, seq, self.d_model)?;
        self.out_proj.forward(&merged)
    }
}

fn causal_mask(q_len: usize, k_len: usize, device: &Device, dtype: DType) -> Result<Tensor> {
    let past = k_len.saturating_sub(q_len);
    causal_mask_slice(q_len, k_len, past, device, dtype)
}

fn causal_mask_slice(
    q_len: usize,
    k_len: usize,
    past_offset: usize,
    device: &Device,
    dtype: DType,
) -> Result<Tensor> {
    let mut data = vec![0.0f32; q_len * k_len];
    for q in 0..q_len {
        let limit = past_offset + q;
        for k in (limit + 1)..k_len {
            data[q * k_len + k] = -1e4;
        }
    }
    Tensor::from_vec(data, (1, 1, q_len, k_len), device)?.to_dtype(dtype)
}

struct EncoderLayer {
    self_attn: FusedSelfAttention,
    self_attn_layer_norm: StableLayerNorm,
    fc1: Linear,
    fc2: Linear,
    final_layer_norm: StableLayerNorm,
}

impl EncoderLayer {
    fn new(cfg: &WhisperConfig, backend: AttentionBackend, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            self_attn: FusedSelfAttention::new(
                cfg.d_model,
                cfg.encoder_attention_heads,
                backend,
                vb.pp("self_attn"),
            )?,
            self_attn_layer_norm: StableLayerNorm::new(cfg.d_model, vb.pp("self_attn_layer_norm"))?,
            fc1: linear(cfg.d_model, cfg.encoder_ffn_dim, vb.pp("fc1"))?,
            fc2: linear(cfg.encoder_ffn_dim, cfg.d_model, vb.pp("fc2"))?,
            final_layer_norm: StableLayerNorm::new(cfg.d_model, vb.pp("final_layer_norm"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let residual = xs;
        let h = self.self_attn_layer_norm.forward(xs)?;
        let h = self.self_attn.forward(&h, None, false)?;
        let xs = (residual + h)?;
        let residual = &xs;
        let h = self.final_layer_norm.forward(&xs)?;
        let h = self.fc1.forward(&h)?.gelu_erf()?;
        let h = self.fc2.forward(&h)?;
        residual + h
    }
}

struct DecoderLayer {
    self_attn: FusedSelfAttention,
    self_attn_layer_norm: StableLayerNorm,
    encoder_attn: FusedCrossAttention,
    encoder_attn_layer_norm: StableLayerNorm,
    fc1: Linear,
    fc2: Linear,
    final_layer_norm: StableLayerNorm,
}

impl DecoderLayer {
    fn new(cfg: &WhisperConfig, backend: AttentionBackend, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            self_attn: FusedSelfAttention::new(
                cfg.d_model,
                cfg.decoder_attention_heads,
                backend,
                vb.pp("self_attn"),
            )?,
            self_attn_layer_norm: StableLayerNorm::new(cfg.d_model, vb.pp("self_attn_layer_norm"))?,
            encoder_attn: FusedCrossAttention::new(
                cfg.d_model,
                cfg.decoder_attention_heads,
                backend,
                vb.pp("encoder_attn"),
            )?,
            encoder_attn_layer_norm: StableLayerNorm::new(
                cfg.d_model,
                vb.pp("encoder_attn_layer_norm"),
            )?,
            fc1: linear(cfg.d_model, cfg.decoder_ffn_dim, vb.pp("fc1"))?,
            fc2: linear(cfg.decoder_ffn_dim, cfg.d_model, vb.pp("fc2"))?,
            final_layer_norm: StableLayerNorm::new(cfg.d_model, vb.pp("final_layer_norm"))?,
        })
    }

    fn precompute_cross_kv(&self, enc_hidden: &Tensor) -> Result<(Tensor, Tensor)> {
        self.encoder_attn.project_kv(enc_hidden)
    }

    fn forward(
        &self,
        xs: &Tensor,
        self_kv: &mut Option<(Tensor, Tensor)>,
        cross_kv: &(Tensor, Tensor),
    ) -> Result<Tensor> {
        let residual = xs;
        let h = self.self_attn_layer_norm.forward(xs)?;
        let h = self.self_attn.forward(&h, Some(self_kv), true)?;
        let xs = (residual + h)?;

        let residual = &xs;
        let h = self.encoder_attn_layer_norm.forward(&xs)?;
        let h = self.encoder_attn.forward(&h, cross_kv)?;
        let xs = (residual + h)?;

        let residual = &xs;
        let h = self.final_layer_norm.forward(&xs)?;
        let h = self.fc1.forward(&h)?.gelu_erf()?;
        let h = self.fc2.forward(&h)?;
        residual + h
    }
}

pub struct Encoder {
    conv1: Conv1d,
    conv2: Conv1d,
    embed_positions: Tensor,
    layers: Vec<EncoderLayer>,
    layer_norm: StableLayerNorm,
}

impl Encoder {
    fn new(cfg: &WhisperConfig, backend: AttentionBackend, vb: VarBuilder) -> Result<Self> {
        let conv1 = conv1d(
            cfg.num_mel_bins,
            cfg.d_model,
            3,
            Conv1dConfig {
                padding: 1,
                ..Default::default()
            },
            vb.pp("conv1"),
        )?;
        let conv2 = conv1d(
            cfg.d_model,
            cfg.d_model,
            3,
            Conv1dConfig {
                padding: 1,
                stride: 2,
                ..Default::default()
            },
            vb.pp("conv2"),
        )?;
        let embed_positions = vb.get(
            (cfg.max_source_positions, cfg.d_model),
            "embed_positions.weight",
        )?;
        let layers = (0..cfg.encoder_layers)
            .map(|i| EncoderLayer::new(cfg, backend, vb.pp(format!("layers.{i}"))))
            .collect::<Result<Vec<_>>>()?;
        let layer_norm = StableLayerNorm::new(cfg.d_model, vb.pp("layer_norm"))?;
        Ok(Self {
            conv1,
            conv2,
            embed_positions,
            layers,
            layer_norm,
        })
    }

    pub fn forward(&self, mel: &Tensor) -> Result<Tensor> {
        let xs = self.conv1.forward(mel)?.gelu_erf()?;
        let xs = self.conv2.forward(&xs)?.gelu_erf()?;
        let xs = xs.transpose(1, 2)?.contiguous()?;
        let seq = xs.dim(1)?;
        let pos = self.embed_positions.narrow(0, 0, seq)?.unsqueeze(0)?;
        let mut xs = xs.broadcast_add(&pos)?;
        for layer in &self.layers {
            xs = layer.forward(&xs)?;
        }
        self.layer_norm.forward(&xs)
    }
}

pub struct DecoderCache {
    self_kvs: Vec<Option<(Tensor, Tensor)>>,
    cross_kvs: Vec<(Tensor, Tensor)>,
    position: usize,
}

impl DecoderCache {
    pub fn reset_self(&mut self) {
        for slot in &mut self.self_kvs {
            *slot = None;
        }
        self.position = 0;
    }

    pub fn position(&self) -> usize {
        self.position
    }
}

pub struct Decoder {
    embed_tokens: Embedding,
    embed_positions: Tensor,
    layers: Vec<DecoderLayer>,
    layer_norm: StableLayerNorm,
    embed_scale: Option<f64>,
    proj_out_t: Tensor,
}

impl Decoder {
    fn new(cfg: &WhisperConfig, backend: AttentionBackend, vb: VarBuilder) -> Result<Self> {
        let embed_tokens = embedding(cfg.vocab_size, cfg.d_model, vb.pp("embed_tokens"))?;
        let proj_out_t = embed_tokens.embeddings().t()?;
        let embed_positions = vb.get(
            (cfg.max_target_positions, cfg.d_model),
            "embed_positions.weight",
        )?;
        let layers = (0..cfg.decoder_layers)
            .map(|i| DecoderLayer::new(cfg, backend, vb.pp(format!("layers.{i}"))))
            .collect::<Result<Vec<_>>>()?;
        let layer_norm = StableLayerNorm::new(cfg.d_model, vb.pp("layer_norm"))?;
        let embed_scale = cfg.scale_embedding.then(|| (cfg.d_model as f64).sqrt());
        Ok(Self {
            embed_tokens,
            embed_positions,
            layers,
            layer_norm,
            embed_scale,
            proj_out_t,
        })
    }

    pub fn init_cache(&self, encoder_hidden: &Tensor) -> Result<DecoderCache> {
        let cross_kvs = self
            .layers
            .iter()
            .map(|layer| layer.precompute_cross_kv(encoder_hidden))
            .collect::<Result<Vec<_>>>()?;
        Ok(DecoderCache {
            self_kvs: vec![None; self.layers.len()],
            cross_kvs,
            position: 0,
        })
    }

    pub fn forward_last_logits(&self, tokens: &Tensor, cache: &mut DecoderCache) -> Result<Tensor> {
        let (batch, seq) = tokens.dims2()?;
        let mut xs = self.embed_tokens.forward(tokens)?;
        if let Some(scale) = self.embed_scale {
            xs = (xs * scale)?;
        }
        let pos = self
            .embed_positions
            .narrow(0, cache.position, seq)?
            .unsqueeze(0)?;
        xs = xs.broadcast_add(&pos)?;
        for (idx, layer) in self.layers.iter().enumerate() {
            xs = layer.forward(&xs, &mut cache.self_kvs[idx], &cache.cross_kvs[idx])?;
        }
        cache.position += seq;
        let last = if seq > 1 {
            xs.narrow(1, seq - 1, 1)?
        } else {
            xs
        };
        let normed = self.layer_norm.forward(&last)?;
        let flat = normed.reshape((batch, normed.dim(2)?))?;
        flat.matmul(&self.proj_out_t)?.to_dtype(DType::F32)
    }
}

pub struct WhisperModel {
    pub encoder: Encoder,
    pub decoder: Decoder,
    pub config: WhisperConfig,
    pub attention_label: &'static str,
}

impl WhisperModel {
    pub fn load(
        cfg: WhisperConfig,
        attention: AttentionRequest,
        vb: VarBuilder,
    ) -> InlResult<Self> {
        let head_dim = cfg.encoder_head_dim();
        let resolved = AttentionBackend::resolve(attention, vb.device(), vb.dtype(), head_dim)?;
        let backend = if resolved == AttentionBackend::MetalSdpa
            && cfg.encoder_head_dim() != cfg.decoder_head_dim()
        {
            AttentionBackend::Tiled
        } else {
            resolved
        };
        let attention_label = match backend {
            AttentionBackend::MetalSdpa => "metal_sdpa",
            AttentionBackend::CpuFlash => "cpu_flash",
            AttentionBackend::Tiled => "tiled",
            AttentionBackend::Eager => "eager",
        };
        let model_vb = vb.pp("model");
        let encoder = Encoder::new(&cfg, backend, model_vb.pp("encoder"))
            .map_err(|e| inl_core::InlError::Inference(format!("whisper encoder load: {e}")))?;
        let decoder = Decoder::new(&cfg, backend, model_vb.pp("decoder"))
            .map_err(|e| inl_core::InlError::Inference(format!("whisper decoder load: {e}")))?;
        Ok(Self {
            encoder,
            decoder,
            config: cfg,
            attention_label,
        })
    }

    pub fn encode(&self, mel: &Tensor) -> Result<Tensor> {
        self.encoder.forward(mel)
    }

    pub fn init_decoder_cache(&self, encoder_hidden: &Tensor) -> Result<DecoderCache> {
        self.decoder.init_cache(encoder_hidden)
    }

    pub fn decode_step(&self, tokens: &Tensor, cache: &mut DecoderCache) -> Result<Vec<f32>> {
        let logits = self.decoder.forward_last_logits(tokens, cache)?;
        logits.squeeze(0)?.to_vec1::<f32>()
    }

    pub fn decode_step_argmax(
        &self,
        tokens: &Tensor,
        cache: &mut DecoderCache,
        suppress_mask: &Tensor,
    ) -> Result<u32> {
        let logits = self.decoder.forward_last_logits(tokens, cache)?;
        let masked = logits.broadcast_add(suppress_mask)?;
        masked.argmax(D::Minus1)?.squeeze(0)?.to_scalar::<u32>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn tiny_config() -> WhisperConfig {
        WhisperConfig {
            model_type: "whisper".to_string(),
            vocab_size: 64,
            d_model: 64,
            encoder_layers: 2,
            encoder_attention_heads: 2,
            encoder_ffn_dim: 128,
            decoder_layers: 2,
            decoder_attention_heads: 2,
            decoder_ffn_dim: 128,
            max_source_positions: 16,
            max_target_positions: 16,
            num_mel_bins: 16,
            scale_embedding: false,
            decoder_start_token_id: 1,
            eos_token_id: 2,
            pad_token_id: 2,
            suppress_tokens: vec![],
            begin_suppress_tokens: vec![],
        }
    }

    fn seeded(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(17);
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.2
            })
            .collect()
    }

    fn tiny_weights(cfg: &WhisperConfig, device: &Device, dtype: DType) -> HashMap<String, Tensor> {
        let mut map = HashMap::new();
        let mut seed = 1u32;
        let mut insert = |name: String, shape: &[usize]| {
            seed += 1;
            let len: usize = shape.iter().product();
            let t = Tensor::from_vec(seeded(len, seed), shape, device)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            map.insert(name, t);
        };
        let d = cfg.d_model;
        let ffn = cfg.encoder_ffn_dim;
        insert(
            "model.encoder.conv1.weight".into(),
            &[d, cfg.num_mel_bins, 3],
        );
        insert("model.encoder.conv1.bias".into(), &[d]);
        insert("model.encoder.conv2.weight".into(), &[d, d, 3]);
        insert("model.encoder.conv2.bias".into(), &[d]);
        insert(
            "model.encoder.embed_positions.weight".into(),
            &[cfg.max_source_positions, d],
        );
        insert("model.encoder.layer_norm.weight".into(), &[d]);
        insert("model.encoder.layer_norm.bias".into(), &[d]);
        for i in 0..cfg.encoder_layers {
            let p = format!("model.encoder.layers.{i}");
            for proj in ["q_proj", "v_proj", "out_proj"] {
                insert(format!("{p}.self_attn.{proj}.weight"), &[d, d]);
                insert(format!("{p}.self_attn.{proj}.bias"), &[d]);
            }
            insert(format!("{p}.self_attn.k_proj.weight"), &[d, d]);
            insert(format!("{p}.self_attn_layer_norm.weight"), &[d]);
            insert(format!("{p}.self_attn_layer_norm.bias"), &[d]);
            insert(format!("{p}.fc1.weight"), &[ffn, d]);
            insert(format!("{p}.fc1.bias"), &[ffn]);
            insert(format!("{p}.fc2.weight"), &[d, ffn]);
            insert(format!("{p}.fc2.bias"), &[d]);
            insert(format!("{p}.final_layer_norm.weight"), &[d]);
            insert(format!("{p}.final_layer_norm.bias"), &[d]);
        }

        insert(
            "model.decoder.embed_tokens.weight".into(),
            &[cfg.vocab_size, d],
        );
        insert(
            "model.decoder.embed_positions.weight".into(),
            &[cfg.max_target_positions, d],
        );
        insert("model.decoder.layer_norm.weight".into(), &[d]);
        insert("model.decoder.layer_norm.bias".into(), &[d]);
        for i in 0..cfg.decoder_layers {
            let p = format!("model.decoder.layers.{i}");
            for attn in ["self_attn", "encoder_attn"] {
                for proj in ["q_proj", "v_proj", "out_proj"] {
                    insert(format!("{p}.{attn}.{proj}.weight"), &[d, d]);
                    insert(format!("{p}.{attn}.{proj}.bias"), &[d]);
                }
                insert(format!("{p}.{attn}.k_proj.weight"), &[d, d]);
                insert(format!("{p}.{attn}_layer_norm.weight"), &[d]);
                insert(format!("{p}.{attn}_layer_norm.bias"), &[d]);
            }
            insert(format!("{p}.fc1.weight"), &[ffn, d]);
            insert(format!("{p}.fc1.bias"), &[ffn]);
            insert(format!("{p}.fc2.weight"), &[d, ffn]);
            insert(format!("{p}.fc2.bias"), &[d]);
            insert(format!("{p}.final_layer_norm.weight"), &[d]);
            insert(format!("{p}.final_layer_norm.bias"), &[d]);
        }
        map
    }

    #[test]
    fn incremental_kv_cache_matches_full_sequence_decode() {
        let cfg = tiny_config();
        let device = Device::Cpu;
        let vb =
            VarBuilder::from_tensors(tiny_weights(&cfg, &device, DType::F32), DType::F32, &device);
        let model = WhisperModel::load(cfg.clone(), AttentionRequest::Eager, vb).unwrap();
        let mel = Tensor::from_vec(seeded(16 * 32, 99), (1, 16, 32), &device).unwrap();
        let enc = model.encode(&mel).unwrap();

        let seq = [1u32, 5, 11, 23, 7];
        let mut full_cache = model.init_decoder_cache(&enc).unwrap();
        let full_tokens = Tensor::from_vec(seq.to_vec(), (1, seq.len()), &device).unwrap();
        let full_logits = model.decode_step(&full_tokens, &mut full_cache).unwrap();

        let mut inc_cache = model.init_decoder_cache(&enc).unwrap();
        let prefill = Tensor::from_vec(seq[..3].to_vec(), (1, 3), &device).unwrap();
        let _ = model.decode_step(&prefill, &mut inc_cache).unwrap();
        let step3 = Tensor::from_vec(vec![seq[3]], (1, 1), &device).unwrap();
        let _ = model.decode_step(&step3, &mut inc_cache).unwrap();
        let step4 = Tensor::from_vec(vec![seq[4]], (1, 1), &device).unwrap();
        let inc_logits = model.decode_step(&step4, &mut inc_cache).unwrap();

        let max_diff = full_logits
            .iter()
            .zip(inc_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "kv cache diverged by {max_diff}");
    }

    #[test]
    fn cpu_flash_and_tiled_match_eager_on_encoder_and_decoder() {
        let cfg = tiny_config();
        let device = Device::Cpu;
        let weights = tiny_weights(&cfg, &device, DType::F32);
        let eager = WhisperModel::load(
            cfg.clone(),
            AttentionRequest::Eager,
            VarBuilder::from_tensors(weights.clone(), DType::F32, &device),
        )
        .unwrap();
        let flash = WhisperModel::load(
            cfg.clone(),
            AttentionRequest::Auto,
            VarBuilder::from_tensors(weights.clone(), DType::F32, &device),
        )
        .unwrap();
        let tiled = WhisperModel::load(
            cfg.clone(),
            AttentionRequest::Tiled,
            VarBuilder::from_tensors(weights, DType::F32, &device),
        )
        .unwrap();
        assert_eq!(flash.attention_label, "cpu_flash");
        assert_eq!(tiled.attention_label, "tiled");

        let mel = Tensor::from_vec(seeded(16 * 32, 77), (1, 16, 32), &device).unwrap();
        let enc_e = eager.encode(&mel).unwrap();
        let enc_f = flash.encode(&mel).unwrap();
        let enc_t = tiled.encode(&mel).unwrap();

        let seq = Tensor::from_vec(vec![1u32, 5, 11], (1, 3), &device).unwrap();
        let mut ce = eager.init_decoder_cache(&enc_e).unwrap();
        let mut cf = flash.init_decoder_cache(&enc_f).unwrap();
        let mut ct = tiled.init_decoder_cache(&enc_t).unwrap();
        let le = eager.decode_step(&seq, &mut ce).unwrap();
        let lf = flash.decode_step(&seq, &mut cf).unwrap();
        let lt = tiled.decode_step(&seq, &mut ct).unwrap();

        let df = le
            .iter()
            .zip(lf.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let dt = le
            .iter()
            .zip(lt.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(df < 1e-4, "cpu_flash diff {df}");
        assert!(dt < 1e-4, "tiled diff {dt}");
    }

    #[test]
    fn decode_step_argmax_matches_cpu_suppression() {
        let cfg = tiny_config();
        let device = Device::Cpu;
        let vb =
            VarBuilder::from_tensors(tiny_weights(&cfg, &device, DType::F32), DType::F32, &device);
        let model = WhisperModel::load(cfg.clone(), AttentionRequest::Eager, vb).unwrap();
        let mel = Tensor::from_vec(seeded(16 * 32, 55), (1, 16, 32), &device).unwrap();
        let enc = model.encode(&mel).unwrap();

        let mut c1 = model.init_decoder_cache(&enc).unwrap();
        let mut c2 = model.init_decoder_cache(&enc).unwrap();
        let tokens = Tensor::from_vec(vec![1u32, 4], (1, 2), &device).unwrap();
        let mut logits = model.decode_step(&tokens, &mut c1).unwrap();
        let top_unmasked = crate::config::argmax(&logits);

        let mut mask_vec = vec![0.0f32; cfg.vocab_size];
        mask_vec[top_unmasked as usize] = f32::NEG_INFINITY;
        logits[top_unmasked as usize] = f32::NEG_INFINITY;
        let expected = crate::config::argmax(&logits);

        let mask = Tensor::from_vec(mask_vec, (1, cfg.vocab_size), &device).unwrap();
        let actual = model.decode_step_argmax(&tokens, &mut c2, &mask).unwrap();
        assert_eq!(actual, expected);
        assert_ne!(actual, top_unmasked);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_sdpa_matches_eager_on_whisper_encoder_and_decoder() {
        let Ok(device) = Device::new_metal(0) else {
            return;
        };
        let cfg = tiny_config();
        for (dtype, tol) in [(DType::F32, 1e-4), (DType::F16, 2e-2)] {
            let weights = tiny_weights(&cfg, &device, dtype);
            let eager = WhisperModel::load(
                cfg.clone(),
                AttentionRequest::Eager,
                VarBuilder::from_tensors(weights.clone(), dtype, &device),
            )
            .unwrap();
            let fused = WhisperModel::load(
                cfg.clone(),
                AttentionRequest::Auto,
                VarBuilder::from_tensors(weights, dtype, &device),
            )
            .unwrap();
            assert_eq!(fused.attention_label, "metal_sdpa");

            let mel = Tensor::from_vec(seeded(16 * 32, 101), (1, 16, 32), &device)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let enc_e = eager.encode(&mel).unwrap();
            let enc_f = fused.encode(&mel).unwrap();
            let mut cache_e = eager.init_decoder_cache(&enc_e).unwrap();
            let mut cache_f = fused.init_decoder_cache(&enc_f).unwrap();

            let prefill = Tensor::from_vec(vec![1u32, 5, 11], (1, 3), &device).unwrap();
            let l_e1 = eager.decode_step(&prefill, &mut cache_e).unwrap();
            let l_f1 = fused.decode_step(&prefill, &mut cache_f).unwrap();
            let d1 = l_e1
                .iter()
                .zip(l_f1.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(d1 < tol, "{dtype:?} prefill diff {d1}");

            let next = Tensor::from_vec(vec![19u32], (1, 1), &device).unwrap();
            let l_e2 = eager.decode_step(&next, &mut cache_e).unwrap();
            let l_f2 = fused.decode_step(&next, &mut cache_f).unwrap();
            let d2 = l_e2
                .iter()
                .zip(l_f2.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(d2 < tol, "{dtype:?} decode diff {d2}");
        }
    }
}
