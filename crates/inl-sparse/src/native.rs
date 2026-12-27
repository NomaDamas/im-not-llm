use super::modernbert::{ModernBertConfig, ModernBertMlm, SpladePooling};
use super::{SparseEngine, SparseVector};
use async_trait::async_trait;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use inl_core::deadline::BatchDeadline;
use inl_core::device::{
    device_label, dtype_name, effective_batch_timeout, model_cache_dir, resolve_device, DeviceSpec,
    DtypeSpec, LoadSlot,
};
use inl_core::hub::ModelSource;
use inl_core::{EngineInfo, InlError, Modality, Result};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokenizers::{Tokenizer, TruncationParams};
use tokio::sync::OnceCell;

pub const DEFAULT_MODEL_ID: &str = "nlpai-lab/KURE-Sparse-nano";

pub const DEFAULT_MAX_LENGTH: usize = 2048;

pub const DEFAULT_MAX_BATCH_TOKENS: usize = 1024;

pub const DEFAULT_QUERY_PREFIX: &str = "[Q] ";
pub const DEFAULT_PASSAGE_PREFIX: &str = "[D] ";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparseOptions {
    pub id: String,
    pub device: Option<String>,
    pub dtype: Option<String>,
    pub max_length: usize,
    pub batch_size: usize,
    pub max_batch_tokens: usize,
    pub timeout_seconds: u64,
    pub per_batch_timeout_seconds: Option<u64>,
    pub cache_dir: Option<PathBuf>,
    pub query_prefix: Option<String>,
    pub passage_prefix: Option<String>,
}

impl Default for SparseOptions {
    fn default() -> Self {
        Self {
            id: DEFAULT_MODEL_ID.to_string(),
            device: None,
            dtype: None,
            max_length: DEFAULT_MAX_LENGTH,
            batch_size: 64,
            max_batch_tokens: DEFAULT_MAX_BATCH_TOKENS,
            timeout_seconds: 60,
            per_batch_timeout_seconds: None,
            cache_dir: None,
            query_prefix: Some(DEFAULT_QUERY_PREFIX.to_string()),
            passage_prefix: Some(DEFAULT_PASSAGE_PREFIX.to_string()),
        }
    }
}

impl SparseOptions {
    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = id.into();
        self
    }

    pub fn with_device(mut self, device: impl Into<String>) -> Self {
        self.device = Some(device.into());
        self
    }

    pub fn with_dtype(mut self, dtype: impl Into<String>) -> Self {
        self.dtype = Some(dtype.into());
        self
    }

    pub fn with_max_length(mut self, max_length: usize) -> Self {
        self.max_length = max_length;
        self
    }

    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }

    pub fn with_max_batch_tokens(mut self, max_batch_tokens: usize) -> Self {
        self.max_batch_tokens = max_batch_tokens;
        self
    }

    pub fn with_timeout_seconds(mut self, timeout_seconds: u64) -> Self {
        self.timeout_seconds = timeout_seconds;
        self
    }

    pub fn with_per_batch_timeout_seconds(mut self, seconds: u64) -> Self {
        self.per_batch_timeout_seconds = Some(seconds);
        self
    }

    pub fn with_cache_dir(mut self, cache_dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(cache_dir.into());
        self
    }

    pub fn with_query_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.query_prefix = Some(prefix.into());
        self
    }

    pub fn with_passage_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.passage_prefix = Some(prefix.into());
        self
    }
}

static SPARSE_DEADLINE: BatchDeadline = BatchDeadline::new();

struct Loaded {
    model: ModernBertMlm,
    pooling: SpladePooling,
    tokenizer: Tokenizer,
    pad_id: u32,
    device: String,
    dtype: DType,
    batch_timeout: Duration,
}

pub struct SparseEncoder {
    model_id: String,
    device: DeviceSpec,
    dtype: Option<DtypeSpec>,
    max_length: usize,
    batch_size: usize,
    max_batch_tokens: usize,
    batch_timeout: Duration,
    batch_timeout_explicit: bool,
    cache_dir: Option<PathBuf>,
    query_prefix: Option<String>,
    passage_prefix: Option<String>,
    inner: LoadSlot<Arc<Loaded>>,
    tokenizer: OnceCell<(Tokenizer, usize)>,
    gate: Arc<tokio::sync::Mutex<()>>,
    forward: Arc<Mutex<()>>,
}

impl SparseEncoder {
    pub fn new(options: SparseOptions) -> Result<Self> {
        if options.id.trim().is_empty() {
            return Err(InlError::Config(
                "sparse encoder id is missing a model name or directory".to_string(),
            ));
        }
        let seconds = options
            .per_batch_timeout_seconds
            .unwrap_or(options.timeout_seconds);
        if seconds == 0 {
            return Err(InlError::Config(
                "timeout_seconds / per_batch_timeout_seconds must be greater than 0 for the native encoder"
                    .to_string(),
            ));
        }
        if options.batch_size == 0 {
            return Err(InlError::Config(
                "batch_size must be greater than 0".to_string(),
            ));
        }
        Ok(Self {
            model_id: options.id,
            device: DeviceSpec::parse(options.device.as_deref())?,
            dtype: DtypeSpec::parse(options.dtype.as_deref())?,
            max_length: options.max_length,
            batch_size: options.batch_size,
            max_batch_tokens: options.max_batch_tokens,
            batch_timeout: Duration::from_secs(seconds),
            batch_timeout_explicit: options.per_batch_timeout_seconds.is_some(),
            cache_dir: options.cache_dir,
            query_prefix: options.query_prefix,
            passage_prefix: options.passage_prefix,
            inner: LoadSlot::new(),
            tokenizer: OnceCell::new(),
            gate: Arc::new(tokio::sync::Mutex::new(())),
            forward: Arc::new(Mutex::new(())),
        })
    }

    async fn tokenizer(&self) -> Result<&(Tokenizer, usize)> {
        self.tokenizer
            .get_or_try_init(|| async {
                let model_id = self.model_id.clone();
                let max_length = self.max_length;
                let cache_dir = self.cache_dir.clone();
                tokio::task::spawn_blocking(move || {
                    let source =
                        ModelSource::resolve(&model_id, model_cache_dir(cache_dir.as_deref()))?;
                    let config_bytes = std::fs::read(source.fetch("config.json")?)?;
                    let config: ModernBertConfig = serde_json::from_slice(&config_bytes)
                        .map_err(|error| load_error("config.json is not a ModernBERT config", &error))?;
                    let positions = max_length.min(config.max_position_embeddings);
                    let mut tokenizer = Tokenizer::from_file(source.fetch("tokenizer.json")?)
                        .map_err(|error| load_error("tokenizer parse failed", &error))?;
                    tokenizer.with_padding(None);
                    tokenizer
                        .with_truncation(None)
                        .map_err(|error| load_error("tokenizer setup failed", &error))?;
                    Ok((tokenizer, positions))
                })
                .await
                .map_err(|error| {
                    InlError::Inference(format!("native sparse tokenizer join failed: {error}"))
                })?
            })
            .await
    }

    async fn loaded(&self) -> Result<Arc<Loaded>> {
        self.inner
            .get_or_load(|| async {
                let model_id = self.model_id.clone();
                let device = self.device;
                let dtype = self.dtype;
                let max_length = self.max_length;
                let cache_dir = self.cache_dir.clone();
                let (timeout, explicit) = (self.batch_timeout, self.batch_timeout_explicit);
                tokio::task::spawn_blocking(move || {
                    let device = resolve_device(device)?;
                    let dtype = dtype.map_or(DType::F32, DtypeSpec::to_candle);
                    let source =
                        ModelSource::resolve(&model_id, model_cache_dir(cache_dir.as_deref()))?;
                    let loaded = load_model(&source, &device, dtype, max_length)?;
                    let batch_timeout = effective_batch_timeout(timeout, explicit, device.is_cpu());
                    tracing::debug!(
                        device = ?device.location(),
                        ?dtype,
                        batch_timeout_seconds = batch_timeout.as_secs(),
                        "native sparse encoder ready"
                    );
                    Ok(Arc::new(Loaded {
                        device: device_label(&device),
                        dtype,
                        batch_timeout,
                        ..loaded
                    }))
                })
                .await
                .map_err(|error| {
                    InlError::Inference(format!("native sparse model load join failed: {error}"))
                })?
            })
            .await
    }

    pub async fn identity(&self) -> Result<EngineInfo> {
        let loaded = self.loaded().await?;
        Ok(EngineInfo {
            model_id: self.model_id.clone(),
            dimension: loaded.pooling.dimension(loaded.model.vocab_size()),
            dtype: dtype_name(loaded.dtype).to_string(),
            device: loaded.device.clone(),
            attention: loaded.model.attention_name().to_string(),
            max_length: self.max_length,
            modalities: vec![Modality::Text],
        })
    }

    pub async fn unload(&self) -> bool {
        self.inner.unload().await
    }

    pub fn is_loaded(&self) -> bool {
        self.inner.is_loaded()
    }

    fn prefixed(&self, prefix: &Option<String>, text: &str) -> String {
        match prefix {
            Some(prefix) => format!("{prefix}{text}"),
            None => text.to_string(),
        }
    }

    pub async fn encode(&self, texts: &[String]) -> Result<Vec<SparseVector>> {
        let inputs = texts
            .iter()
            .map(|text| self.prefixed(&self.passage_prefix, text))
            .collect();
        self.encode_inputs(inputs).await
    }

    pub async fn encode_query(&self, text: &str) -> Result<SparseVector> {
        self.encode_inputs(vec![self.prefixed(&self.query_prefix, text)])
            .await?
            .into_iter()
            .next()
            .ok_or_else(|| InlError::Inference("empty response".to_string()))
    }

    pub async fn count_truncated(&self, texts: &[String]) -> Result<usize> {
        let candidates: Vec<String> = texts
            .iter()
            .filter(|text| text.len() >= self.max_length)
            .map(|text| self.prefixed(&self.passage_prefix, text))
            .collect();
        if candidates.is_empty() {
            return Ok(0);
        }
        let (tokenizer, limit) = self.tokenizer().await?;
        let tokenizer = tokenizer.clone();
        let limit = *limit;
        let counted = tokio::task::spawn_blocking(move || -> Result<usize> {
            Ok(tokenize_all(&tokenizer, &candidates)?
                .iter()
                .filter(|ids| ids.len() >= limit)
                .count())
        })
        .await
        .map_err(|error| {
            InlError::Inference(format!("native sparse tokenize join failed: {error}"))
        })??;
        Ok(counted)
    }

    async fn encode_inputs(&self, inputs: Vec<String>) -> Result<Vec<SparseVector>> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        SPARSE_DEADLINE.ensure_healthy("native sparse encoding")?;
        let loaded = self.loaded().await?;
        let tokenized = {
            let loaded = Arc::clone(&loaded);
            tokio::task::spawn_blocking(move || tokenize_all(&loaded.tokenizer, &inputs))
                .await
                .map_err(|error| {
                    InlError::Inference(format!("native sparse tokenize join failed: {error}"))
                })??
        };
        let lengths: Vec<usize> = tokenized.iter().map(Vec::len).collect();
        let order = longest_first(&lengths);
        let mut slots: Vec<Option<Vec<u32>>> = tokenized.into_iter().map(Some).collect();
        let sorted: Vec<Vec<u32>> = order
            .iter()
            .map(|&index| slots[index].take().unwrap_or_default())
            .collect();
        let sorted_lengths: Vec<usize> = sorted.iter().map(Vec::len).collect();
        let batches = plan_batches(&sorted_lengths, self.batch_size, self.max_batch_tokens);
        let sorted = Arc::new(sorted);
        let mut encoded = Vec::with_capacity(sorted.len());
        for range in batches {
            let expected = range.len();
            let _turn = self.gate.lock().await;
            let forward = Arc::clone(&self.forward);
            let model = Arc::clone(&loaded);
            let rows = Arc::clone(&sorted);
            let vectors = SPARSE_DEADLINE
                .run(
                    "native sparse encoding batch",
                    loaded.batch_timeout,
                    move || {
                        let _guard = forward.lock().map_err(|error| {
                            InlError::Inference(format!(
                                "native sparse model lock poisoned: {error}"
                            ))
                        })?;
                        encode_batch(&model, &rows[range])
                    },
                )
                .await?;
            if vectors.len() != expected {
                return Err(InlError::Inference(format!(
                    "native sparse encoder returned {} vectors for {expected} inputs",
                    vectors.len()
                )));
            }
            encoded.extend(vectors);
        }
        let mut all: Vec<Option<SparseVector>> = (0..encoded.len()).map(|_| None).collect();
        for (position, vector) in encoded.into_iter().enumerate() {
            all[order[position]] = Some(vector);
        }
        all.into_iter()
            .map(|vector| {
                vector.ok_or_else(|| {
                    InlError::Inference("native sparse encoder lost an input".to_string())
                })
            })
            .collect()
    }
}

fn load_error(what: &str, error: &dyn std::fmt::Display) -> InlError {
    InlError::Inference(format!("native sparse model {what}: {error}"))
}

fn load_model(
    source: &ModelSource,
    device: &Device,
    dtype: DType,
    max_length: usize,
) -> Result<Loaded> {
    let config_bytes = std::fs::read(source.fetch("config.json")?)?;
    let config: ModernBertConfig = serde_json::from_slice(&config_bytes)
        .map_err(|error| load_error("config.json is not a ModernBERT config", &error))?;
    config.validate()?;
    let pooling = load_pooling(source)?;
    pooling.validate(config.vocab_size)?;

    let weights = source.weight_files()?;
    // SAFETY: the safetensors files are not modified while the model is loaded.
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&weights, dtype, device) }
        .map_err(|error| load_error("weight load failed", &error))?;
    let positions = max_length.min(config.max_position_embeddings);
    let model = ModernBertMlm::load(&config, vb, positions)?;

    let tokenizer_path = source.fetch("tokenizer.json")?;
    let mut tokenizer = Tokenizer::from_file(tokenizer_path)
        .map_err(|error| load_error("tokenizer parse failed", &error))?;
    tokenizer.with_padding(None);
    tokenizer
        .with_truncation(Some(TruncationParams {
            max_length: positions,
            ..Default::default()
        }))
        .map_err(|error| load_error("tokenizer truncation setup failed", &error))?;
    let pad_id = tokenizer
        .get_padding()
        .map(|padding| padding.pad_id)
        .or_else(|| tokenizer.token_to_id("<pad>"))
        .unwrap_or(0);
    Ok(Loaded {
        model,
        pooling,
        tokenizer,
        pad_id,
        device: String::new(),
        dtype,
        batch_timeout: Duration::ZERO,
    })
}

fn load_pooling(source: &ModelSource) -> Result<SpladePooling> {
    let modules: Vec<serde_json::Value> =
        serde_json::from_slice(&std::fs::read(source.fetch("modules.json")?)?)
            .map_err(|error| load_error("modules.json is invalid", &error))?;
    let module = modules
        .iter()
        .find(|module| {
            module["type"]
                .as_str()
                .is_some_and(|kind| kind.to_ascii_lowercase().contains("splade"))
        })
        .ok_or_else(|| {
            InlError::Inference(
                "native sparse model modules.json has no SPLADE pooling module".to_string(),
            )
        })?;
    let dir = module["path"].as_str().unwrap_or("");
    let path = if dir.is_empty() {
        "config.json".to_string()
    } else {
        format!("{}/config.json", dir.trim_end_matches('/'))
    };
    serde_json::from_slice(&std::fs::read(source.fetch(&path)?)?)
        .map_err(|error| load_error("SPLADE pooling config is invalid", &error))
}

fn tokenize_all(tokenizer: &Tokenizer, inputs: &[String]) -> Result<Vec<Vec<u32>>> {
    inputs
        .iter()
        .map(|text| {
            tokenizer
                .encode(text.as_str(), true)
                .map(|encoding| encoding.get_ids().to_vec())
                .map_err(|error| {
                    InlError::Inference(format!("native sparse tokenizer encode failed: {error}"))
                })
        })
        .collect()
}

fn encode_batch(loaded: &Loaded, rows: &[Vec<u32>]) -> Result<Vec<SparseVector>> {
    let seq = rows.iter().map(Vec::len).max().unwrap_or(0).max(1);
    let mut flat = Vec::with_capacity(rows.len() * seq);
    for row in rows {
        flat.extend_from_slice(row);
        flat.extend(std::iter::repeat_n(loaded.pad_id, seq - row.len()));
    }
    let ids = Tensor::from_vec(flat, (rows.len(), seq), loaded.model.device())
        .map_err(|error| InlError::Inference(format!("native sparse input failed: {error}")))?;
    let dense = loaded.model.splade(&ids, rows, &loaded.pooling)?;
    dense
        .into_iter()
        .map(|row| {
            let vector = SparseVector::from_pairs(
                row.iter()
                    .enumerate()
                    .map(|(term, &weight)| (term as u32, weight)),
            );
            // `from_pairs` drops non-finite weights silently; a vector that lost
            // terms to NaN would index wrongly, so fail the batch instead.
            if row.iter().any(|weight| !weight.is_finite()) {
                return Err(InlError::Inference(
                    "native sparse encoder produced non-finite weights".to_string(),
                ));
            }
            Ok(vector)
        })
        .collect()
}

pub fn longest_first(lengths: &[usize]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..lengths.len()).collect();
    order.sort_by_key(|&index| std::cmp::Reverse(lengths[index]));
    order
}

pub fn plan_batches(
    lengths: &[usize],
    batch_size: usize,
    max_batch_tokens: usize,
) -> Vec<std::ops::Range<usize>> {
    let mut batches = Vec::new();
    let (mut start, mut padded) = (0, 0);
    for (index, &length) in lengths.iter().enumerate() {
        let candidate_padded = padded.max(length.max(1));
        let candidate_len = index - start + 1;
        if index > start
            && (candidate_len > batch_size
                || candidate_len.saturating_mul(candidate_padded) > max_batch_tokens)
        {
            batches.push(start..index);
            start = index;
            padded = length.max(1);
        } else {
            padded = candidate_padded;
        }
    }
    if start < lengths.len() {
        batches.push(start..lengths.len());
    }
    batches
}

#[async_trait]
impl SparseEngine for SparseEncoder {
    async fn load(&self) -> Result<EngineInfo> {
        self.identity().await
    }

    async fn token_counts(&self, texts: &[String]) -> Result<Vec<usize>> {
        let (tokenizer, _) = self.tokenizer().await?;
        let tokenizer = tokenizer.clone();
        let texts = texts.to_vec();
        tokio::task::spawn_blocking(move || -> Result<Vec<usize>> {
            Ok(tokenize_all(&tokenizer, &texts)?
                .iter()
                .map(Vec::len)
                .collect())
        })
        .await
        .map_err(|error| {
            InlError::Inference(format!("native sparse tokenize join failed: {error}"))
        })?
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
pub(crate) mod tests {
    use super::*;
    use serde::Deserialize;
    use std::path::Path;

    pub(crate) fn tiny_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_splade")
    }

    pub(crate) fn tiny_options() -> SparseOptions {
        SparseOptions {
            id: tiny_dir().display().to_string(),
            device: Some("cpu".to_string()),
            ..SparseOptions::default()
        }
    }

    #[derive(Deserialize)]
    struct Golden {
        cases: Vec<Case>,
    }

    #[derive(Deserialize)]
    struct Case {
        kind: String,
        max_length: usize,
        texts: Vec<String>,
        batched: Vec<Row>,
    }

    #[derive(Deserialize)]
    struct Row {
        indices: Vec<u32>,
        values: Vec<f32>,
    }

    fn golden() -> Golden {
        serde_json::from_slice(&std::fs::read(tiny_dir().join("golden.json")).unwrap()).unwrap()
    }

    fn assert_close(got: &SparseVector, want: &Row, label: &str) {
        assert_eq!(got.indices(), want.indices.as_slice(), "{label}: terms");
        for (a, b) in got.values().iter().zip(&want.values) {
            assert!((a - b).abs() < 1e-4, "{label}: {a} vs {b}");
        }
    }

    #[tokio::test]
    async fn encodes_text_end_to_end_like_the_huggingface_reference() {
        for case in golden().cases.iter().filter(|c| c.max_length == 64) {
            let encoder = SparseEncoder::new(tiny_options()).unwrap();
            let got = if case.kind == "document" {
                encoder.encode(&case.texts).await.unwrap()
            } else {
                let mut out = Vec::new();
                for text in &case.texts {
                    out.push(encoder.encode_query(text).await.unwrap());
                }
                out
            };
            assert_eq!(got.len(), case.batched.len());
            for (index, (got, want)) in got.iter().zip(&case.batched).enumerate() {
                assert_close(got, want, &format!("{} text {index}", case.kind));
            }
        }
    }

    #[tokio::test]
    async fn small_batches_and_token_budgets_do_not_change_vectors() {
        let case = golden().cases.into_iter().next().unwrap();
        let reference = SparseEncoder::new(tiny_options())
            .unwrap()
            .encode(&case.texts)
            .await
            .unwrap();
        for (batch_size, tokens) in [(1, 8192), (2, 8192), (64, 20), (3, 1)] {
            let options = SparseOptions {
                batch_size,
                max_batch_tokens: tokens,
                ..tiny_options()
            };
            let got = SparseEncoder::new(options)
                .unwrap()
                .encode(&case.texts)
                .await
                .unwrap();
            for (index, (a, b)) in got.iter().zip(&reference).enumerate() {
                assert_eq!(
                    a.indices(),
                    b.indices(),
                    "batch {batch_size}/{tokens} text {index}"
                );
                for (x, y) in a.values().iter().zip(b.values()) {
                    assert!((x - y).abs() < 1e-4);
                }
            }
        }
    }

    #[tokio::test]
    async fn max_length_truncation_matches_the_reference_and_is_counted() {
        let golden = golden();
        let case = golden
            .cases
            .iter()
            .find(|c| c.kind == "document" && c.max_length == 12)
            .unwrap();
        let options = SparseOptions {
            max_length: 12,
            ..tiny_options()
        };
        let encoder = SparseEncoder::new(options).unwrap();
        let got = encoder.encode(&case.texts).await.unwrap();
        for (index, (got, want)) in got.iter().zip(&case.batched).enumerate() {
            assert_close(got, want, &format!("truncated text {index}"));
        }
        assert_eq!(encoder.count_truncated(&case.texts).await.unwrap(), 1);
        assert_eq!(encoder.count_truncated(&case.texts[..1]).await.unwrap(), 0);
    }

    #[tokio::test]
    async fn empty_input_loads_nothing_and_returns_nothing() {
        let encoder = SparseEncoder::new(tiny_options()).unwrap();
        assert!(encoder.encode(&[]).await.unwrap().is_empty());
        assert!(!encoder.is_loaded(), "empty input must not load the model");
    }

    #[tokio::test]
    async fn identity_reports_the_term_space_and_unload_releases_the_model() {
        let encoder = SparseEncoder::new(tiny_options()).unwrap();
        let identity = encoder.identity().await.unwrap();
        assert_eq!(identity.dimension, 62);
        assert_eq!(
            (identity.dtype.as_str(), identity.device.as_str()),
            ("f32", "cpu")
        );
        assert!(encoder.is_loaded());
        assert!(encoder.unload().await);
        assert!(!encoder.is_loaded());
        assert!(!encoder.encode_query("w1").await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn a_missing_model_is_a_clear_error_not_a_panic() {
        let empty = tempfile::tempdir().unwrap();
        let options = SparseOptions {
            id: empty.path().display().to_string(),
            cache_dir: Some(tempfile::tempdir().unwrap().path().to_path_buf()),
            ..tiny_options()
        };
        let encoder = SparseEncoder::new(options).unwrap();
        let error = encoder.encode_query("x").await.unwrap_err();
        assert!(matches!(error, InlError::Inference(_)), "{error}");
        assert!(error.to_string().contains("config.json"), "{error}");
    }

    #[test]
    fn rejects_unusable_settings_up_front() {
        for options in [
            SparseOptions {
                batch_size: 0,
                ..tiny_options()
            },
            SparseOptions {
                timeout_seconds: 0,
                per_batch_timeout_seconds: None,
                ..tiny_options()
            },
            SparseOptions {
                id: String::new(),
                ..tiny_options()
            },
            SparseOptions {
                device: Some("tpu".to_string()),
                ..tiny_options()
            },
            SparseOptions {
                dtype: Some("int4".to_string()),
                ..tiny_options()
            },
        ] {
            assert!(SparseEncoder::new(options.clone()).is_err(), "{options:?}");
        }
    }

    #[test]
    fn plan_batches_covers_inputs_in_order_within_both_budgets() {
        let lengths = [5, 5, 200, 5, 5, 5, 90, 90, 90];
        let batches = plan_batches(&lengths, 4, 100);
        let mut next = 0;
        for range in &batches {
            assert_eq!(range.start, next);
            next = range.end;
            let longest = lengths[range.clone()].iter().max().unwrap();
            assert!(range.len() <= 4);
            assert!(
                range.len() == 1 || range.len() * longest <= 100,
                "{range:?} pads to {}",
                range.len() * longest
            );
        }
        assert_eq!(next, lengths.len());
        assert!(plan_batches(&[], 4, 100).is_empty());
        assert_eq!(plan_batches(&[500], 4, 100), vec![0..1]);
    }

    #[test]
    fn longest_first_orders_by_token_length_and_keeps_ties_in_input_order() {
        assert_eq!(longest_first(&[3, 9, 3, 7, 9]), vec![1, 4, 3, 0, 2]);
        assert!(longest_first(&[]).is_empty());
    }

    #[tokio::test]
    async fn token_counts_and_count_truncated_do_not_load_model_weights() {
        let encoder = SparseEncoder::new(tiny_options()).unwrap();
        assert!(!encoder.is_loaded());
        let counts = SparseEngine::token_counts(
            &encoder,
            &["hello world".to_string(), "one two three".to_string()],
        )
        .await
        .unwrap();
        assert_eq!(counts.len(), 2);
        assert!(counts.iter().all(|&n| n > 0));
        assert!(!encoder.is_loaded());
        let truncated = encoder
            .count_truncated(&["a ".repeat(4000)])
            .await
            .unwrap();
        assert_eq!(truncated, 1);
        assert!(!encoder.is_loaded());
    }

    #[test]
    fn sorting_before_batching_cuts_padding() {
        let lengths: Vec<usize> = (0..64).map(|i| if i % 2 == 0 { 20 } else { 400 }).collect();
        let padded = |lengths: &[usize]| -> usize {
            plan_batches(lengths, 64, 2048)
                .iter()
                .map(|range| range.len() * lengths[range.clone()].iter().max().unwrap())
                .sum()
        };
        let sorted: Vec<usize> = longest_first(&lengths)
            .iter()
            .map(|&index| lengths[index])
            .collect();
        let (before, after) = (padded(&lengths), padded(&sorted));
        assert!(after * 10 < before * 7, "padded tokens {before} -> {after}");
    }

    #[tokio::test]
    async fn results_follow_input_order_when_batches_are_sorted_by_length() {
        let case = golden()
            .cases
            .into_iter()
            .find(|c| c.kind == "document" && c.max_length == 64)
            .unwrap();
        let alone = SparseEncoder::new(SparseOptions {
            batch_size: 1,
            ..tiny_options()
        })
        .unwrap();
        let mut want = Vec::new();
        for text in &case.texts {
            want.push(
                alone
                    .encode(std::slice::from_ref(text))
                    .await
                    .unwrap()
                    .remove(0),
            );
        }
        let got = SparseEncoder::new(tiny_options())
            .unwrap()
            .encode(&case.texts)
            .await
            .unwrap();
        assert_eq!(got.len(), want.len());
        for (index, (got, want)) in got.iter().zip(&want).enumerate() {
            assert_eq!(got.indices(), want.indices(), "text {index}: terms");
            for (a, b) in got.values().iter().zip(want.values()) {
                assert!((a - b).abs() < 1e-4, "text {index}: {a} vs {b}");
            }
        }
    }
}
