use crate::options::{
    effective_max_batch_tokens, plan_with_availability, ExecutionPlan, OrtPrecision,
    OrtSparseOptions, Provider, ProviderAvailability,
};
use crate::pooling::{build_inputs, pool_max_logits, restore_order};
use async_trait::async_trait;
use inl_core::device::{default_cpu_intra_threads, model_cache_dir, LoadSlot};
use inl_core::hub::ModelSource;
use inl_core::{EngineInfo, InlError, Modality, Result};
use inl_sparse::modernbert::SpladePooling;
use inl_sparse::native::{longest_first, plan_batches};
use inl_sparse::{SparseEngine, SparseVector};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use std::sync::{Arc, Mutex};
use tokenizers::{Tokenizer, TruncationParams};
use tokio::sync::OnceCell;

struct Loaded {
    session: Mutex<Session>,
    tokenizer: Tokenizer,
    pooling: SpladePooling,
    vocab_size: usize,
    pad_id: u32,
    precision: OrtPrecision,
    provider: Provider,
}

pub struct OrtSparseEncoder {
    options: OrtSparseOptions,
    inner: LoadSlot<Arc<Loaded>>,
    tokenizer: OnceCell<Tokenizer>,
}

fn ort_error(what: &str, error: impl std::fmt::Display) -> InlError {
    InlError::Inference(format!("ort sparse model {what}: {error}"))
}

#[cfg(feature = "cuda")]
pub(crate) fn cuda_available() -> bool {
    use ort::ep::ExecutionProvider;
    ort::ep::CUDA::default().is_available().unwrap_or(false)
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn cuda_available() -> bool {
    false
}

#[cfg(feature = "directml")]
pub(crate) fn directml_available() -> bool {
    use ort::ep::ExecutionProvider;
    ort::ep::DirectML::default().is_available().unwrap_or(false)
}

#[cfg(not(feature = "directml"))]
pub(crate) fn directml_available() -> bool {
    false
}

pub(crate) fn build_session(
    path: &std::path::Path,
    provider: Provider,
    intra_threads: Option<usize>,
) -> std::result::Result<Session, ort::Error> {
    let mut builder =
        Session::builder()?.with_optimization_level(GraphOptimizationLevel::Level3)?;
    match provider {
        Provider::Cuda => {
            #[cfg(feature = "cuda")]
            {
                builder = builder.with_execution_providers([ort::ep::CUDA::default()
                    .build()
                    .error_on_failure()])?;
            }
        }
        Provider::DirectMl => {
            #[cfg(feature = "directml")]
            {
                builder = builder
                    .with_memory_pattern(false)?
                    .with_parallel_execution(false)?
                    .with_execution_providers([ort::ep::DirectML::default()
                        .build()
                        .error_on_failure()])?;
            }
        }
        Provider::Cpu => {
            let threads = intra_threads.unwrap_or_else(default_cpu_intra_threads);
            builder = builder
                .with_memory_pattern(false)?
                .with_inter_threads(1)?
                .with_intra_threads(threads)?
                .with_config_entry("session.intra_op.allow_spinning", "0")?
                .with_execution_providers([ort::ep::CPU::default()
                    .with_arena_allocator(false)
                    .build()])?;
        }
    }
    builder.commit_from_file(path)
}

impl OrtSparseEncoder {
    pub fn new(options: OrtSparseOptions) -> Result<Self> {
        options.validate()?;
        Ok(Self {
            options,
            inner: LoadSlot::new(),
            tokenizer: OnceCell::new(),
        })
    }

    async fn tokenizer(&self) -> Result<&Tokenizer> {
        self.tokenizer
            .get_or_try_init(|| async {
                let id = self.options.id.clone();
                let cache_dir = self.options.cache_dir.clone();
                tokio::task::spawn_blocking(move || {
                    let source = ModelSource::resolve(&id, model_cache_dir(cache_dir.as_deref()))?;
                    let mut tokenizer = Tokenizer::from_file(source.fetch("tokenizer.json")?)
                        .map_err(|error| ort_error("tokenizer parse failed", error))?;
                    tokenizer.with_padding(None);
                    tokenizer
                        .with_truncation(None)
                        .map_err(|error| ort_error("tokenizer setup failed", error))?;
                    Ok(tokenizer)
                })
                .await
                .map_err(|error| ort_error("tokenizer join failed", error))?
            })
            .await
    }

    fn execution_plan(&self) -> Result<ExecutionPlan> {
        plan_with_availability(
            self.options.device,
            self.options.precision,
            ProviderAvailability {
                cuda: cuda_available(),
                directml: directml_available(),
            },
        )
    }

    async fn loaded(&self) -> Result<Arc<Loaded>> {
        self.inner
            .get_or_load(|| async {
                let options = self.options.clone();
                let execution = self.execution_plan()?;
                tokio::task::spawn_blocking(move || load(&options, execution))
                    .await
                    .map_err(|error| ort_error("load join failed", error))?
                    .map(Arc::new)
            })
            .await
    }

    pub async fn identity(&self) -> Result<EngineInfo> {
        let loaded = self.loaded().await?;
        Ok(EngineInfo {
            model_id: self.options.id.clone(),
            dimension: loaded.pooling.dimension(loaded.vocab_size),
            dtype: loaded.precision.dtype_name().to_string(),
            device: loaded.provider.label().to_string(),
            attention: "onnxruntime".to_string(),
            max_length: self.options.max_length,
            modalities: vec![Modality::Text],
        })
    }

    fn prefixed(prefix: &Option<String>, text: &str) -> String {
        match prefix {
            Some(prefix) => format!("{prefix}{text}"),
            None => text.to_string(),
        }
    }

    pub async fn encode_passages(&self, texts: &[String]) -> Result<Vec<SparseVector>> {
        let inputs = texts
            .iter()
            .map(|text| Self::prefixed(&self.options.passage_prefix, text))
            .collect();
        self.encode_inputs(inputs).await
    }

    pub async fn encode_query(&self, text: &str) -> Result<SparseVector> {
        self.encode_inputs(vec![Self::prefixed(&self.options.query_prefix, text)])
            .await?
            .into_iter()
            .next()
            .ok_or_else(|| InlError::Inference("empty response".to_string()))
    }

    async fn encode_inputs(&self, inputs: Vec<String>) -> Result<Vec<SparseVector>> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let loaded = self.loaded().await?;
        let batch_size = self.options.batch_size;
        let max_batch_tokens =
            effective_max_batch_tokens(self.options.max_batch_tokens, loaded.provider);
        tokio::task::spawn_blocking(move || {
            let tokenized = tokenize_all(&loaded.tokenizer, &inputs)?;
            let lengths: Vec<usize> = tokenized.iter().map(Vec::len).collect();
            let order = longest_first(&lengths);
            let sorted: Vec<&Vec<u32>> = order.iter().map(|&index| &tokenized[index]).collect();
            let sorted_lengths: Vec<usize> = sorted.iter().map(|row| row.len()).collect();
            let mut encoded = Vec::with_capacity(sorted.len());
            for range in plan_batches(&sorted_lengths, batch_size, max_batch_tokens) {
                let rows: Vec<Vec<u32>> = sorted[range].iter().map(|row| (*row).clone()).collect();
                encoded.extend(encode_batch(&loaded, &rows)?);
            }
            restore_order(&order, encoded)
        })
        .await
        .map_err(|error| ort_error("encode join failed", error))?
    }

    pub async fn unload(&self) -> bool {
        self.inner.unload().await
    }

    pub fn is_loaded(&self) -> bool {
        self.inner.is_loaded()
    }
}

fn load(options: &OrtSparseOptions, execution: ExecutionPlan) -> Result<Loaded> {
    let source = ModelSource::resolve(&options.id, model_cache_dir(options.cache_dir.as_deref()))?;
    let (precision, model_path) = execution
        .precisions
        .iter()
        .find_map(|&precision| {
            let name = precision.file_name()?;
            source.fetch(name).ok().map(|path| (precision, path))
        })
        .ok_or_else(|| {
            InlError::Inference(format!(
                "no ONNX graph found for {:?} in {:?}; run scripts/ort/export_modernbert_splade_onnx.py",
                execution.precisions, options.id
            ))
        })?;

    let mut last_err = None;
    let mut built = None;
    for &candidate in &execution.providers {
        match build_session(&model_path, candidate, options.intra_threads) {
            Ok(session) => {
                built = Some((candidate, session));
                break;
            }
            Err(error) => {
                if candidate.is_gpu() {
                    tracing::warn!(
                        provider = candidate.label(),
                        %error,
                        "GPU ORT session failed; trying next execution provider"
                    );
                }
                last_err = Some(error);
            }
        }
    }
    let (provider, session) = match built {
        Some(pair) => pair,
        None => {
            return Err(ort_error(
                "session build failed",
                last_err
                    .map(|e| e.to_string())
                    .unwrap_or_else(|| "no execution provider available".to_string()),
            ));
        }
    };
    if let Some(reason) = &execution.fallback {
        tracing::warn!(%reason, "ort sparse encoder runs on the CPU provider");
    }

    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(source.fetch("config.json")?)?)?;
    let vocab_size = config["vocab_size"]
        .as_u64()
        .ok_or_else(|| ort_error("config.json", "vocab_size is missing"))?
        as usize;
    let max_positions = config["max_position_embeddings"]
        .as_u64()
        .map_or(usize::MAX, |v| v as usize);
    let pooling: SpladePooling =
        serde_json::from_slice(&std::fs::read(source.fetch("pooling.json")?)?)?;
    pooling.validate(vocab_size)?;

    let positions = options.max_length.min(max_positions);
    let mut tokenizer = Tokenizer::from_file(source.fetch("tokenizer.json")?)
        .map_err(|error| ort_error("tokenizer parse failed", error))?;
    tokenizer.with_padding(None);
    tokenizer
        .with_truncation(Some(TruncationParams {
            max_length: positions,
            ..Default::default()
        }))
        .map_err(|error| ort_error("tokenizer truncation setup failed", error))?;
    let pad_id = tokenizer.token_to_id("<pad>").unwrap_or(0);
    Ok(Loaded {
        session: Mutex::new(session),
        tokenizer,
        pooling,
        vocab_size,
        pad_id,
        precision,
        provider,
    })
}

fn tokenize_all(tokenizer: &Tokenizer, inputs: &[String]) -> Result<Vec<Vec<u32>>> {
    inputs
        .iter()
        .map(|text| {
            tokenizer
                .encode(text.as_str(), true)
                .map(|encoding| encoding.get_ids().to_vec())
                .map_err(|error| ort_error("tokenizer encode failed", error))
        })
        .collect()
}

fn encode_batch(loaded: &Loaded, rows: &[Vec<u32>]) -> Result<Vec<SparseVector>> {
    let inputs = build_inputs(rows, loaded.pad_id, &loaded.pooling.prefix_token_ids);
    let shape = [inputs.batch, inputs.seq];
    let tensor = |values: Vec<i64>| {
        Tensor::from_array((shape, values)).map_err(|error| ort_error("input failed", error))
    };
    let feeds = ort::inputs![
        "input_ids" => tensor(inputs.input_ids)?,
        "attention_mask" => tensor(inputs.attention_mask)?,
        "pool_mask" => tensor(inputs.pool_mask)?,
    ];
    let mut session = loaded
        .session
        .lock()
        .map_err(|error| ort_error("session lock poisoned", error))?;
    let outputs = session
        .run(feeds)
        .map_err(|error| ort_error("forward failed", error))?;
    let (shape, data) = outputs["max_logits"]
        .try_extract_tensor::<f32>()
        .map_err(|error| ort_error("output failed", error))?;
    if shape.len() != 2 || shape[0] as usize != rows.len() || shape[1] as usize != loaded.vocab_size
    {
        return Err(ort_error(
            "output failed",
            format!("unexpected output shape {shape:?}"),
        ));
    }
    data.chunks(loaded.vocab_size)
        .map(|row| pool_max_logits(row, &loaded.pooling))
        .collect()
}

#[async_trait]
impl SparseEngine for OrtSparseEncoder {
    async fn load(&self) -> Result<EngineInfo> {
        self.identity().await
    }

    async fn token_counts(&self, texts: &[String]) -> Result<Vec<usize>> {
        let tokenizer = self.tokenizer().await?.clone();
        let texts = texts.to_vec();
        tokio::task::spawn_blocking(move || {
            Ok(tokenize_all(&tokenizer, &texts)?
                .iter()
                .map(Vec::len)
                .collect())
        })
        .await
        .map_err(|error| ort_error("tokenize join failed", error))?
    }

    async fn encode(&self, texts: Vec<String>) -> Result<Vec<SparseVector>> {
        self.encode_inputs(texts).await
    }

    async fn unload(&self) -> bool {
        self.inner.unload().await
    }

    fn is_loaded(&self) -> bool {
        self.inner.is_loaded()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn ort_sparse_token_counts_does_not_load_onnx_session() {
        let model_dir = tempfile::tempdir().unwrap();
        let tokenizer_src = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../inl-sparse/tests/fixtures/tiny_splade/tokenizer.json");
        std::fs::copy(&tokenizer_src, model_dir.path().join("tokenizer.json")).unwrap();
        let encoder = OrtSparseEncoder::new(
            OrtSparseOptions::default().with_id(model_dir.path().display().to_string()),
        )
        .unwrap();
        assert!(!encoder.is_loaded());
        let counts = SparseEngine::token_counts(&encoder, &["hello world".to_string()])
            .await
            .unwrap();
        assert_eq!(counts.len(), 1);
        assert!(counts[0] > 0);
        assert!(!encoder.is_loaded());
    }
}
