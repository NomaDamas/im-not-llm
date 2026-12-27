use crate::encoder::{build_session, cuda_available, directml_available};
use crate::options::{ExecutionPlan, OrtDevice, OrtPrecision, Provider, ProviderAvailability};
use crate::pooling::restore_order;
use async_trait::async_trait;
use inl_core::device::{model_cache_dir, LoadSlot};
use inl_core::hub::ModelSource;
use inl_core::{
    DenseEngine, EngineInfo, InlError, Modality, MultimodalEngine, MultimodalInput, Result,
};
use inl_sparse::native::{longest_first, plan_batches};
use inl_vision::audio::{self, AudioFeatures, MEL_BINS};
use inl_vision::preprocess::{self, PreprocessedImage, PATCH_SIZE, SUPPORTED_SOFT_TOKENS};
use inl_vision::video;
use ort::session::Session;
use ort::value::Tensor;
use parking_lot::Mutex;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime};
use tokenizers::{Tokenizer, TruncationParams};
use tokio::sync::OnceCell;

pub const DEFAULT_GEMMA2_MODEL_ID: &str = "google/embeddinggemma-2";
pub const DEFAULT_GEMMA2_ORT_REPO: &str = "onnx-community/embeddinggemma-2-ONNX";
pub const DEFAULT_GEMMA2_MAX_LENGTH: usize = 8192;
pub const DEFAULT_GEMMA2_MAX_SOFT_TOKENS: usize = 280;
pub const DEFAULT_GEMMA2_VIDEO_MAX_SOFT_TOKENS: usize = 140;
pub const DEFAULT_GEMMA2_BATCH_SIZE: usize = 8;
pub const DEFAULT_GEMMA2_MAX_BATCH_TOKENS: usize = 4096;

const IMAGE_KIND: usize = 0;
const VIDEO_KIND: usize = 1;
const AUDIO_KIND: usize = 2;

pub fn resolve_gemma2_ort_model_id(id: &str) -> String {
    if id.eq_ignore_ascii_case(DEFAULT_GEMMA2_MODEL_ID) {
        DEFAULT_GEMMA2_ORT_REPO.to_string()
    } else {
        id.to_string()
    }
}

pub fn is_gemma2_ort_model(id: &str) -> bool {
    id.eq_ignore_ascii_case(DEFAULT_GEMMA2_MODEL_ID)
        || id.eq_ignore_ascii_case(DEFAULT_GEMMA2_ORT_REPO)
        || id.to_ascii_lowercase().contains("embeddinggemma-2")
}

#[derive(Debug, Clone, PartialEq)]
pub struct OrtGemma2Options {
    pub id: String,
    pub device: OrtDevice,
    pub precision: OrtPrecision,
    pub media_precision: Option<OrtPrecision>,
    pub intra_threads: Option<usize>,
    pub max_length: usize,
    pub max_soft_tokens: usize,
    pub video_max_soft_tokens: usize,
    pub video_fps: f64,
    pub modalities: Option<Vec<Modality>>,
    pub batch_size: usize,
    pub max_batch_tokens: usize,
    pub cache_dir: Option<PathBuf>,
}

impl Default for OrtGemma2Options {
    fn default() -> Self {
        Self {
            id: DEFAULT_GEMMA2_MODEL_ID.to_string(),
            device: OrtDevice::Auto,
            precision: OrtPrecision::Auto,
            media_precision: None,
            intra_threads: None,
            max_length: DEFAULT_GEMMA2_MAX_LENGTH,
            max_soft_tokens: DEFAULT_GEMMA2_MAX_SOFT_TOKENS,
            video_max_soft_tokens: DEFAULT_GEMMA2_VIDEO_MAX_SOFT_TOKENS,
            video_fps: video::DEFAULT_FPS,
            modalities: None,
            batch_size: DEFAULT_GEMMA2_BATCH_SIZE,
            max_batch_tokens: DEFAULT_GEMMA2_MAX_BATCH_TOKENS,
            cache_dir: None,
        }
    }
}

impl OrtGemma2Options {
    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = id.into();
        self
    }

    pub fn with_device(mut self, device: OrtDevice) -> Self {
        self.device = device;
        self
    }

    pub fn with_precision(mut self, precision: OrtPrecision) -> Self {
        self.precision = precision;
        self
    }

    pub fn with_media_precision(mut self, precision: OrtPrecision) -> Self {
        self.media_precision = Some(precision);
        self
    }

    pub fn with_intra_threads(mut self, threads: usize) -> Self {
        self.intra_threads = Some(threads);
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

    pub fn with_modalities(mut self, modalities: Vec<Modality>) -> Self {
        self.modalities = Some(modalities);
        self
    }

    pub fn with_cache_dir(mut self, cache_dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(cache_dir.into());
        self
    }

    pub fn validate(&self) -> Result<()> {
        if self.id.trim().is_empty() {
            return Err(InlError::Config(
                "ort gemma2 embedder id is missing a model name or directory".to_string(),
            ));
        }
        if self.precision == OrtPrecision::Bf16 || self.media_precision == Some(OrtPrecision::Bf16)
        {
            return Err(InlError::Config(
                "EmbeddingGemma 2 ONNX does not provide bf16 graphs; use q4, int8, q4f16, fp16 or fp32"
                    .to_string(),
            ));
        }
        if self.batch_size == 0 {
            return Err(InlError::Config(
                "batch_size must be greater than 0".to_string(),
            ));
        }
        if self.max_length == 0 {
            return Err(InlError::Config(
                "max_length must be greater than 0".to_string(),
            ));
        }
        if self.intra_threads == Some(0) {
            return Err(InlError::Config(
                "intra_threads must be greater than 0".to_string(),
            ));
        }
        if !SUPPORTED_SOFT_TOKENS.contains(&self.max_soft_tokens) {
            return Err(InlError::Config(format!(
                "max_soft_tokens {} is not one of {:?}",
                self.max_soft_tokens, SUPPORTED_SOFT_TOKENS
            )));
        }
        if !SUPPORTED_SOFT_TOKENS.contains(&self.video_max_soft_tokens) {
            return Err(InlError::Config(format!(
                "video_max_soft_tokens {} is not one of {:?}",
                self.video_max_soft_tokens, SUPPORTED_SOFT_TOKENS
            )));
        }
        if !self.video_fps.is_finite() || self.video_fps <= 0.0 {
            return Err(InlError::Config("video_fps must be positive".to_string()));
        }
        Ok(())
    }
}

pub fn plan_gemma2_with_availability(
    device: OrtDevice,
    precision: OrtPrecision,
    avail: ProviderAvailability,
) -> Result<ExecutionPlan> {
    if precision == OrtPrecision::Bf16 {
        return Err(InlError::Config(
            "EmbeddingGemma 2 ONNX does not provide bf16 graphs; use q4, int8, q4f16, fp16 or fp32"
                .to_string(),
        ));
    }
    if matches!(device, OrtDevice::Cuda | OrtDevice::DirectMl) && precision == OrtPrecision::Int8 {
        return Err(InlError::Config(
            "int8 graphs run on the CPU only; use q4, q4f16, fp16 or fp32 with GPU providers"
                .to_string(),
        ));
    }

    let (provider, providers, fallback) = match device {
        OrtDevice::Cpu => (Provider::Cpu, vec![Provider::Cpu], None),
        OrtDevice::Auto => {
            if precision == OrtPrecision::Int8 {
                (Provider::Cpu, vec![Provider::Cpu], None)
            } else {
                let mut chain = Vec::with_capacity(3);
                if avail.cuda {
                    chain.push(Provider::Cuda);
                }
                if avail.directml {
                    chain.push(Provider::DirectMl);
                }
                chain.push(Provider::Cpu);
                (chain[0], chain, None)
            }
        }
        OrtDevice::Cuda => {
            if avail.cuda {
                let mut chain = vec![Provider::Cuda];
                if avail.directml {
                    chain.push(Provider::DirectMl);
                }
                chain.push(Provider::Cpu);
                (Provider::Cuda, chain, None)
            } else if avail.directml {
                (
                    Provider::DirectMl,
                    vec![Provider::DirectMl, Provider::Cpu],
                    Some("CUDA is not available; falling back to DirectML".to_string()),
                )
            } else {
                (
                    Provider::Cpu,
                    vec![Provider::Cpu],
                    Some("CUDA is not available in this build or on this machine".to_string()),
                )
            }
        }
        OrtDevice::DirectMl => {
            if avail.directml {
                (
                    Provider::DirectMl,
                    vec![Provider::DirectMl, Provider::Cpu],
                    None,
                )
            } else {
                (
                    Provider::Cpu,
                    vec![Provider::Cpu],
                    Some("DirectML is not available in this build or on this machine".to_string()),
                )
            }
        }
    };

    let precisions = match (precision, provider) {
        (OrtPrecision::Auto, p) if p.is_gpu() => vec![
            OrtPrecision::Q4F16,
            OrtPrecision::Q4,
            OrtPrecision::Fp16,
            OrtPrecision::Fp32,
        ],
        (OrtPrecision::Auto, Provider::Cpu) => {
            vec![OrtPrecision::Q4, OrtPrecision::Int8, OrtPrecision::Fp32]
        }
        (explicit, _) => vec![explicit],
    };

    Ok(ExecutionPlan {
        provider,
        providers,
        precisions,
        fallback,
    })
}

fn text_candidates(precision: OrtPrecision) -> &'static [&'static str] {
    match precision {
        OrtPrecision::Q4 => &["onnx/model_q4.onnx", "model_q4.onnx", "model.q4.onnx"],
        OrtPrecision::Q4F16 => &[
            "onnx/model_q4f16.onnx",
            "model_q4f16.onnx",
            "model.q4f16.onnx",
        ],
        OrtPrecision::Int8 | OrtPrecision::W8 => &[
            "onnx/model_quantized.onnx",
            "onnx/model_int8.onnx",
            "model_quantized.onnx",
            "model.int8.onnx",
        ],
        OrtPrecision::Fp16 => &["onnx/model_fp16.onnx", "model_fp16.onnx", "model.fp16.onnx"],
        OrtPrecision::Fp32 => &["onnx/model.onnx", "model.onnx", "model.fp32.onnx"],
        OrtPrecision::Auto | OrtPrecision::Bf16 => &[],
    }
}

fn vision_candidates(precision: OrtPrecision) -> &'static [&'static str] {
    match precision {
        OrtPrecision::Q4 => &["onnx/vision_encoder_q4.onnx", "vision_encoder_q4.onnx"],
        OrtPrecision::Q4F16 => &[
            "onnx/vision_encoder_q4f16.onnx",
            "vision_encoder_q4f16.onnx",
        ],
        OrtPrecision::Int8 | OrtPrecision::W8 => &[
            "onnx/vision_encoder_quantized.onnx",
            "onnx/vision_encoder_int8.onnx",
            "vision_encoder_quantized.onnx",
        ],
        OrtPrecision::Fp16 => &["onnx/vision_encoder_fp16.onnx", "vision_encoder_fp16.onnx"],
        OrtPrecision::Fp32 => &["onnx/vision_encoder.onnx", "vision_encoder.onnx"],
        OrtPrecision::Auto | OrtPrecision::Bf16 => &[],
    }
}

fn audio_candidates(precision: OrtPrecision) -> &'static [&'static str] {
    match precision {
        OrtPrecision::Q4 => &["onnx/audio_encoder_q4.onnx", "audio_encoder_q4.onnx"],
        OrtPrecision::Q4F16 => &["onnx/audio_encoder_q4f16.onnx", "audio_encoder_q4f16.onnx"],
        OrtPrecision::Int8 | OrtPrecision::W8 => &[
            "onnx/audio_encoder_quantized.onnx",
            "onnx/audio_encoder_int8.onnx",
            "audio_encoder_quantized.onnx",
        ],
        OrtPrecision::Fp16 => &["onnx/audio_encoder_fp16.onnx", "audio_encoder_fp16.onnx"],
        OrtPrecision::Fp32 => &["onnx/audio_encoder.onnx", "audio_encoder.onnx"],
        OrtPrecision::Auto | OrtPrecision::Bf16 => &[],
    }
}

fn fetch_onnx_with_data(source: &ModelSource, name: &str, cache_dir: &Path) -> Option<PathBuf> {
    let path = source.fetch(name).ok()?;
    let data_name = format!("{name}_data");
    let data_path = source.fetch(&data_name).ok();
    match data_path {
        Some(data_path) => materialize_external_pair(&path, &data_path, cache_dir).ok(),
        None => Some(path),
    }
}

const ORT_STAGED_DIR: &str = "ort-staged";
const ORT_STAGED_USED_STAMP: &str = ".used";
const ORT_STAGED_MAX_AGE: Duration = Duration::from_secs(7 * 24 * 60 * 60);

fn materialize_external_pair(
    model_path: &Path,
    data_path: &Path,
    cache_dir: &Path,
) -> Result<PathBuf> {
    let real_model = std::fs::canonicalize(model_path)?;
    let real_data = std::fs::canonicalize(data_path)?;
    if real_model.parent() == real_data.parent()
        && model_path.file_name() == real_model.file_name()
        && data_path.file_name() == real_data.file_name()
    {
        return Ok(model_path.to_path_buf());
    }
    let model_name = model_path
        .file_name()
        .ok_or_else(|| InlError::Inference("onnx model path has no file name".to_string()))?;
    let data_name = data_path
        .file_name()
        .ok_or_else(|| InlError::Inference("onnx data path has no file name".to_string()))?;
    let mut hasher = Sha256::new();
    hasher.update(real_model.to_string_lossy().as_bytes());
    hasher.update(b"\0");
    hasher.update(real_data.to_string_lossy().as_bytes());
    let digest = hasher.finalize();
    let key: String = digest.iter().take(12).map(|b| format!("{b:02x}")).collect();
    let stage_dir = cache_dir.join(ORT_STAGED_DIR).join(&key);
    std::fs::create_dir_all(&stage_dir)?;
    let staged_model = stage_dir.join(model_name);
    let staged_data = stage_dir.join(data_name);
    stage_file(&real_model, &staged_model)?;
    stage_file(&real_data, &staged_data)?;
    let _ = std::fs::write(stage_dir.join(ORT_STAGED_USED_STAMP), b"");
    prune_stale_ort_staged(cache_dir, Some(&key), ORT_STAGED_MAX_AGE);
    Ok(staged_model)
}

fn stage_file(src: &Path, dst: &Path) -> Result<()> {
    let src_len = std::fs::metadata(src)?.len();
    if let Ok(meta) = std::fs::metadata(dst) {
        if meta.len() == src_len {
            return Ok(());
        }
        let _ = std::fs::remove_file(dst);
    } else if std::fs::symlink_metadata(dst).is_ok() {
        let _ = std::fs::remove_file(dst);
    }
    if std::fs::hard_link(src, dst).is_ok() {
        return Ok(());
    }
    #[cfg(unix)]
    if std::os::unix::fs::symlink(src, dst).is_ok() {
        return Ok(());
    }
    let tmp = dst.with_extension(format!("part.{}", std::process::id()));
    std::fs::copy(src, &tmp)?;
    std::fs::rename(&tmp, dst)?;
    Ok(())
}

pub fn prune_stale_ort_staged(cache_dir: &Path, keep_key: Option<&str>, max_age: Duration) -> usize {
    let root = cache_dir.join(ORT_STAGED_DIR);
    let Ok(entries) = std::fs::read_dir(&root) else {
        return 0;
    };
    let now = SystemTime::now();
    let mut removed = 0usize;
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        if keep_key.is_some_and(|keep| entry.file_name().to_str() == Some(keep)) {
            continue;
        }
        let has_broken_link = std::fs::read_dir(&path)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .any(|child| {
                let p = child.path();
                std::fs::symlink_metadata(&p)
                    .map(|m| m.file_type().is_symlink())
                    .unwrap_or(false)
                    && std::fs::metadata(&p).is_err()
            });
        let stamp_mtime = std::fs::metadata(path.join(ORT_STAGED_USED_STAMP))
            .or_else(|_| std::fs::metadata(&path))
            .and_then(|m| m.modified())
            .ok();
        let expired = stamp_mtime
            .and_then(|ts| now.duration_since(ts).ok())
            .is_some_and(|age| age >= max_age);
        if (has_broken_link || expired) && std::fs::remove_dir_all(&path).is_ok() {
            removed += 1;
        }
    }
    removed
}

fn fetch_first_tower(
    source: &ModelSource,
    precisions: &[OrtPrecision],
    candidates_fn: fn(OrtPrecision) -> &'static [&'static str],
    cache_dir: &Path,
) -> Option<(OrtPrecision, PathBuf)> {
    for &precision in precisions {
        for &candidate in candidates_fn(precision) {
            if let Some(path) = fetch_onnx_with_data(source, candidate, cache_dir) {
                return Some((precision, path));
            }
        }
    }
    None
}

fn ort_gemma2_error(what: &str, error: impl std::fmt::Display) -> InlError {
    InlError::Inference(format!("ort gemma2 model {what}: {error}"))
}

fn build_with_providers(
    path: &std::path::Path,
    providers: &[Provider],
    intra_threads: Option<usize>,
) -> Result<(Provider, Session)> {
    let mut last_err = None;
    for &candidate in providers {
        match build_session(path, candidate, intra_threads) {
            Ok(session) => return Ok((candidate, session)),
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
    Err(ort_gemma2_error(
        "session build failed",
        last_err
            .map(|e| e.to_string())
            .unwrap_or_else(|| "no execution provider available".to_string()),
    ))
}

struct Placeholder {
    token: String,
    open: String,
    close: String,
    id: u32,
}

impl Placeholder {
    fn block(&self, count: usize) -> String {
        format!("{}{}{}", self.open, self.token.repeat(count), self.close)
    }
}

struct SpecialTokens {
    kinds: [Placeholder; 3],
}

impl SpecialTokens {
    fn load(
        config: &serde_json::Value,
        source: &ModelSource,
        tokenizer: &Tokenizer,
    ) -> Result<Self> {
        let tokenizer_config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(source.fetch("tokenizer_config.json")?)?)?;
        let string = |key: &str| -> Result<String> {
            tokenizer_config
                .get(key)
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .ok_or_else(|| InlError::Inference(format!("tokenizer_config.json has no {key:?}")))
        };
        let id = |key: &str| -> Result<u32> {
            config
                .get(key)
                .and_then(|v| v.as_u64())
                .map(|v| v as u32)
                .ok_or_else(|| InlError::Inference(format!("config.json has no {key:?}")))
        };
        let placeholder =
            |token: &str, open: &str, close: &str, id_key: &str| -> Result<Placeholder> {
                let placeholder = Placeholder {
                    token: string(token)?,
                    open: string(open)?,
                    close: string(close)?,
                    id: id(id_key)?,
                };
                match tokenizer.token_to_id(&placeholder.token) {
                    Some(found) if found == placeholder.id => Ok(placeholder),
                    other => Err(InlError::Inference(format!(
                        "tokenizer maps {:?} to {other:?}, expected id {}",
                        placeholder.token, placeholder.id
                    ))),
                }
            };
        Ok(Self {
            kinds: [
                placeholder("image_token", "boi_token", "eoi_token", "image_token_id")?,
                placeholder("video_token", "boi_token", "eoi_token", "video_token_id")?,
                placeholder("audio_token", "boa_token", "eoa_token", "audio_token_id")?,
            ],
        })
    }
}

struct LoadedCore {
    source: ModelSource,
    cache_dir: PathBuf,
    text_session: Mutex<Session>,
    vision_session: Mutex<Option<Session>>,
    audio_session: Mutex<Option<Session>>,
    tokenizer: Tokenizer,
    tokens: Option<SpecialTokens>,
    hidden_size: usize,
    embedding_dim: usize,
    pad_id: u32,
    precision: OrtPrecision,
    media_precisions: Vec<OrtPrecision>,
    providers: Vec<Provider>,
    intra_threads: Option<usize>,
    info: EngineInfo,
    options: OrtGemma2Options,
}

impl LoadedCore {
    fn load(
        options: &OrtGemma2Options,
        execution: ExecutionPlan,
        multimodal: bool,
    ) -> Result<Self> {
        let resolved_id = resolve_gemma2_ort_model_id(&options.id);
        let cache_dir = model_cache_dir(options.cache_dir.as_deref());
        let source = ModelSource::resolve(&resolved_id, cache_dir.clone())?;
        let (precision, model_path) =
            fetch_first_tower(&source, &execution.precisions, text_candidates, &cache_dir)
                .ok_or_else(|| {
                    InlError::Inference(format!(
                        "no EmbeddingGemma 2 ONNX text graph found for {:?} in {resolved_id:?}",
                        execution.precisions
                    ))
                })?;
        let (provider, text_session) =
            build_with_providers(&model_path, &execution.providers, options.intra_threads)?;
        if let Some(reason) = &execution.fallback {
            tracing::warn!(%reason, "ort gemma2 runs on the fallback provider");
        }

        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(source.fetch("config.json")?)?)?;
        let text_config = config.get("text_config").unwrap_or(&config);
        let hidden_size = text_config["hidden_size"].as_u64().unwrap_or(512) as usize;
        let embedding_dim = text_config["embedding_dim"].as_u64().unwrap_or(768) as usize;
        let pad_id = text_config["pad_token_id"].as_u64().unwrap_or(0) as u32;

        let mut tokenizer = Tokenizer::from_file(source.fetch("tokenizer.json")?)
            .map_err(|error| ort_gemma2_error("tokenizer parse failed", error))?;
        tokenizer.with_padding(None);
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: options.max_length,
                ..Default::default()
            }))
            .map_err(|error| ort_gemma2_error("tokenizer truncation setup failed", error))?;

        let (modalities, tokens) = if multimodal {
            let wants = |modality: Modality| {
                options
                    .modalities
                    .as_ref()
                    .is_none_or(|list| list.contains(&modality))
            };
            let has_vision_cfg = config.get("vision_config").is_some();
            let has_audio_cfg = config.get("audio_config").is_some();
            if wants(Modality::Audio) && !has_audio_cfg && options.modalities.is_some() {
                return Err(InlError::Config(format!(
                    "{} has no audio tower",
                    options.id
                )));
            }
            if (wants(Modality::Image) || wants(Modality::Video))
                && !has_vision_cfg
                && options.modalities.is_some()
            {
                return Err(InlError::Config(format!(
                    "{} has no vision tower",
                    options.id
                )));
            }
            let mut mods = vec![Modality::Text];
            if has_vision_cfg {
                for m in [Modality::Image, Modality::Video] {
                    if wants(m) {
                        mods.push(m);
                    }
                }
            }
            if has_audio_cfg && wants(Modality::Audio) {
                mods.push(Modality::Audio);
            }
            let tokens = SpecialTokens::load(&config, &source, &tokenizer)?;
            (mods, Some(tokens))
        } else {
            (vec![Modality::Text], None)
        };

        let media_precisions = match options.media_precision {
            Some(OrtPrecision::Auto) | None => vec![precision],
            Some(explicit) => vec![explicit],
        };

        let info = EngineInfo {
            model_id: options.id.clone(),
            dimension: embedding_dim,
            dtype: precision.dtype_name().to_string(),
            device: provider.label().to_string(),
            attention: "onnxruntime".to_string(),
            max_length: options.max_length,
            modalities,
        };

        Ok(Self {
            source,
            cache_dir,
            text_session: Mutex::new(text_session),
            vision_session: Mutex::new(None),
            audio_session: Mutex::new(None),
            tokenizer,
            tokens,
            hidden_size,
            embedding_dim,
            pad_id,
            precision,
            media_precisions,
            providers: execution.providers,
            intra_threads: options.intra_threads,
            info,
            options: options.clone(),
        })
    }

    fn is_vision_loaded(&self) -> bool {
        self.vision_session.lock().is_some()
    }

    fn is_audio_loaded(&self) -> bool {
        self.audio_session.lock().is_some()
    }

    fn loaded_modalities(&self) -> Vec<Modality> {
        let mut active = vec![Modality::Text];
        if self.is_vision_loaded() {
            for modality in [Modality::Image, Modality::Video] {
                if self.info.modalities.contains(&modality) {
                    active.push(modality);
                }
            }
        }
        if self.is_audio_loaded() && self.info.modalities.contains(&Modality::Audio) {
            active.push(Modality::Audio);
        }
        active
    }

    fn unload_media(&self) -> bool {
        let had_vision = self.vision_session.lock().take().is_some();
        let had_audio = self.audio_session.lock().take().is_some();
        had_vision || had_audio
    }

    fn encode_text_batch(
        &self,
        rows: &[Vec<u32>],
        image_features: &[f32],
        video_features: &[f32],
        audio_features: &[f32],
    ) -> Result<Vec<Vec<f32>>> {
        let batch = rows.len();
        let seq = rows.iter().map(Vec::len).max().unwrap_or(0);
        if seq == 0 {
            return Err(InlError::InvalidInput(
                "the input tokenized to nothing".to_string(),
            ));
        }
        let mut input_ids = vec![i64::from(self.pad_id); batch * seq];
        let mut attention_mask = vec![0i64; batch * seq];
        for (row, ids) in rows.iter().enumerate() {
            for (col, &id) in ids.iter().enumerate() {
                input_ids[row * seq + col] = i64::from(id);
                attention_mask[row * seq + col] = 1;
            }
        }
        let h = self.hidden_size;
        let feeds = ort::inputs![
            "input_ids" => Tensor::from_array(([batch, seq], input_ids))
                .map_err(|e| ort_gemma2_error("input_ids tensor", e))?,
            "attention_mask" => Tensor::from_array(([batch, seq], attention_mask))
                .map_err(|e| ort_gemma2_error("attention_mask tensor", e))?,
            "image_features" => feature_tensor(image_features, h)?,
            "video_features" => feature_tensor(video_features, h)?,
            "audio_features" => feature_tensor(audio_features, h)?,
        ];
        let mut session = self.text_session.lock();
        let outputs = session
            .run(feeds)
            .map_err(|e| ort_gemma2_error("text forward failed", e))?;
        let (shape, data) = outputs["sentence_embedding"]
            .try_extract_tensor::<f32>()
            .map_err(|e| ort_gemma2_error("sentence_embedding extract failed", e))?;
        if shape.len() != 2 || shape[0] as usize != batch || shape[1] as usize != self.embedding_dim
        {
            return Err(ort_gemma2_error(
                "output shape",
                format!("expected [{batch}, {}], got {shape:?}", self.embedding_dim),
            ));
        }
        if data.iter().any(|v| !v.is_finite()) {
            return Err(ort_gemma2_error(
                "output",
                format!(
                    "non-finite embedding values with precision {:?}",
                    self.precision
                ),
            ));
        }
        Ok(data
            .chunks_exact(self.embedding_dim)
            .map(|row| row.to_vec())
            .collect())
    }

    fn run_vision_frame(&self, frame: &PreprocessedImage) -> Result<(Vec<f32>, usize)> {
        let mut slot = self.vision_session.lock();
        if slot.is_none() {
            let (_, path) = fetch_first_tower(
                &self.source,
                &self.media_precisions,
                vision_candidates,
                &self.cache_dir,
            )
            .ok_or_else(|| {
                InlError::Inference(format!(
                    "no EmbeddingGemma 2 ONNX vision_encoder graph found for {:?}",
                    self.media_precisions
                ))
            })?;
            let (_, session) = build_with_providers(&path, &self.providers, self.intra_threads)?;
            *slot = Some(session);
        }
        let session = slot.as_mut().expect("vision session loaded on demand");
        let patches = frame.real_patches.max(1);
        let row_len = 3 * PATCH_SIZE * PATCH_SIZE;
        let pixels = frame.pixel_values[..patches * row_len].to_vec();
        let positions = frame.position_ids[..patches * 2].to_vec();
        let feeds = ort::inputs![
            "pixel_values" => Tensor::from_array(([1usize, patches, row_len], pixels))
                .map_err(|e| ort_gemma2_error("pixel_values tensor", e))?,
            "pixel_position_ids" => Tensor::from_array(([1usize, patches, 2], positions))
                .map_err(|e| ort_gemma2_error("pixel_position_ids tensor", e))?,
        ];
        let outputs = session
            .run(feeds)
            .map_err(|e| ort_gemma2_error("vision forward failed", e))?;
        let (shape, data) = outputs["image_features"]
            .try_extract_tensor::<f32>()
            .map_err(|e| ort_gemma2_error("image_features extract failed", e))?;
        if shape.len() != 2 || shape[1] as usize != self.hidden_size {
            return Err(ort_gemma2_error(
                "vision output shape",
                format!("expected [tokens, {}], got {shape:?}", self.hidden_size),
            ));
        }
        Ok((data.to_vec(), shape[0] as usize))
    }

    fn run_audio_clip(&self, clip: &AudioFeatures) -> Result<(Vec<f32>, usize)> {
        let mut slot = self.audio_session.lock();
        if slot.is_none() {
            let (_, path) = fetch_first_tower(
                &self.source,
                &self.media_precisions,
                audio_candidates,
                &self.cache_dir,
            )
            .ok_or_else(|| {
                InlError::Inference(format!(
                    "no EmbeddingGemma 2 ONNX audio_encoder graph found for {:?}",
                    self.media_precisions
                ))
            })?;
            let (_, session) = build_with_providers(&path, &self.providers, self.intra_threads)?;
            *slot = Some(session);
        }
        let session = slot.as_mut().expect("audio session loaded on demand");
        let mut mask = vec![false; clip.frames];
        mask[..clip.valid.min(clip.frames)].fill(true);
        let feeds = ort::inputs![
            "input_features" => Tensor::from_array(([1usize, clip.frames, MEL_BINS], clip.data.clone()))
                .map_err(|e| ort_gemma2_error("input_features tensor", e))?,
            "input_features_mask" => Tensor::from_array(([1usize, clip.frames], mask))
                .map_err(|e| ort_gemma2_error("input_features_mask tensor", e))?,
        ];
        let outputs = session
            .run(feeds)
            .map_err(|e| ort_gemma2_error("audio forward failed", e))?;
        let (shape, data) = outputs["audio_features"]
            .try_extract_tensor::<f32>()
            .map_err(|e| ort_gemma2_error("audio_features extract failed", e))?;
        if shape.len() != 2 || shape[1] as usize != self.hidden_size {
            return Err(ort_gemma2_error(
                "audio output shape",
                format!("expected [tokens, {}], got {shape:?}", self.hidden_size),
            ));
        }
        Ok((data.to_vec(), shape[0] as usize))
    }

    fn embed_texts(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let tokenized: Vec<Vec<u32>> = texts
            .iter()
            .map(|text| {
                self.tokenizer
                    .encode(text.as_str(), true)
                    .map(|enc| enc.get_ids().to_vec())
                    .map_err(|e| ort_gemma2_error("tokenizer encode failed", e))
            })
            .collect::<Result<Vec<_>>>()?;
        let lengths: Vec<usize> = tokenized.iter().map(Vec::len).collect();
        let order = longest_first(&lengths);
        let sorted: Vec<&Vec<u32>> = order.iter().map(|&idx| &tokenized[idx]).collect();
        let sorted_lengths: Vec<usize> = sorted.iter().map(|row| row.len()).collect();
        let mut encoded = Vec::with_capacity(sorted.len());
        for range in plan_batches(
            &sorted_lengths,
            self.options.batch_size,
            self.options.max_batch_tokens,
        ) {
            let rows: Vec<Vec<u32>> = sorted[range].iter().map(|row| (*row).clone()).collect();
            encoded.extend(self.encode_text_batch(&rows, &[], &[], &[])?);
        }
        restore_order(&order, encoded)
    }

    fn embed_multimodal(&self, inputs: &[MultimodalInput]) -> Result<Vec<Vec<f32>>> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let tokens = self
            .tokens
            .as_ref()
            .ok_or_else(|| InlError::Config("multimodal special tokens not loaded".to_string()))?;
        let all_text_only = inputs
            .iter()
            .all(|i| i.images.is_empty() && i.videos.is_empty() && i.audios.is_empty());
        if all_text_only {
            let texts: Vec<String> = inputs
                .iter()
                .map(|i| {
                    i.text.clone().ok_or_else(|| {
                        InlError::InvalidInput("input has no text and no media".to_string())
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            return self.embed_texts(&texts);
        }

        let mut prepared = Vec::with_capacity(inputs.len());
        for input in inputs {
            for (count, modality) in [
                (input.images.len(), Modality::Image),
                (input.videos.len(), Modality::Video),
                (input.audios.len(), Modality::Audio),
            ] {
                if count > 0 && !self.info.modalities.contains(&modality) {
                    return Err(InlError::InvalidInput(format!(
                        "this engine was loaded without {} support",
                        modality.as_str()
                    )));
                }
            }

            let mut image_blocks = Vec::with_capacity(input.images.len());
            let mut image_feats = Vec::new();
            let mut image_tokens_total = 0usize;
            for image in &input.images {
                let pre = preprocess::preprocess(&image.bytes, self.options.max_soft_tokens)?;
                let (feats, count) = self.run_vision_frame(&pre)?;
                image_blocks.push(tokens.kinds[IMAGE_KIND].block(count));
                image_feats.extend_from_slice(&feats);
                image_tokens_total += count;
            }

            let mut video_blocks = Vec::with_capacity(input.videos.len());
            let mut video_feats = Vec::new();
            let mut video_tokens_total = 0usize;
            let video_budget = self.options.video_max_soft_tokens;
            let max_frames =
                (self.options.max_length / (video_budget + 2)).clamp(1, video::DEFAULT_MAX_FRAMES);
            for vid in &input.videos {
                let frames = video::extract_frames(&vid.bytes, self.options.video_fps, max_frames)?;
                if frames.is_empty() {
                    return Err(InlError::InvalidInput(
                        "the video decoded to zero frames".to_string(),
                    ));
                }
                let mut frame_str = String::new();
                for frame in &frames {
                    let pre = preprocess::preprocess_rgb(frame, video_budget)?;
                    let (feats, count) = self.run_vision_frame(&pre)?;
                    frame_str.push_str(&tokens.kinds[VIDEO_KIND].block(count));
                    video_feats.extend_from_slice(&feats);
                    video_tokens_total += count;
                }
                video_blocks.push(frame_str);
            }

            let mut audio_blocks = Vec::with_capacity(input.audios.len());
            let mut audio_feats = Vec::new();
            let mut audio_tokens_total = 0usize;
            for clip in &input.audios {
                let samples = audio::decode(&clip.bytes)?;
                let mel = audio::log_mel(&samples)?;
                let (feats, count) = self.run_audio_clip(&mel)?;
                audio_blocks.push(tokens.kinds[AUDIO_KIND].block(count));
                audio_feats.extend_from_slice(&feats);
                audio_tokens_total += count;
            }

            let text = match &input.text {
                Some(text) => text.clone(),
                None => [
                    (IMAGE_KIND, input.images.len()),
                    (VIDEO_KIND, input.videos.len()),
                    (AUDIO_KIND, input.audios.len()),
                ]
                .into_iter()
                .flat_map(|(kind, count)| {
                    std::iter::repeat_n(tokens.kinds[kind].token.as_str(), count)
                })
                .collect::<Vec<_>>()
                .join(" "),
            };

            let expanded = expand_placeholders(
                &text,
                &[
                    (tokens.kinds[IMAGE_KIND].token.as_str(), &image_blocks),
                    (tokens.kinds[VIDEO_KIND].token.as_str(), &video_blocks),
                    (tokens.kinds[AUDIO_KIND].token.as_str(), &audio_blocks),
                ],
            )?;
            let encoding = self
                .tokenizer
                .encode(expanded, true)
                .map_err(|e| ort_gemma2_error("tokenizer encode failed", e))?;
            let ids = encoding.get_ids().to_vec();
            if ids.is_empty() {
                return Err(InlError::InvalidInput(
                    "the input tokenized to nothing".to_string(),
                ));
            }
            for (kind, expected) in [
                (IMAGE_KIND, image_tokens_total),
                (VIDEO_KIND, video_tokens_total),
                (AUDIO_KIND, audio_tokens_total),
            ] {
                let seen = ids
                    .iter()
                    .filter(|&&id| id == tokens.kinds[kind].id)
                    .count();
                if seen != expected {
                    return Err(InlError::InvalidInput(format!(
                        "text has {seen} {} placeholders but the media produced {expected} soft tokens",
                        tokens.kinds[kind].token
                    )));
                }
            }
            prepared.push((ids, image_feats, video_feats, audio_feats));
        }

        let mut out = Vec::with_capacity(prepared.len());
        for chunk in prepared.chunks(self.options.batch_size.max(1)) {
            let rows: Vec<Vec<u32>> = chunk.iter().map(|p| p.0.clone()).collect();
            let img_feats: Vec<f32> = chunk.iter().flat_map(|p| p.1.iter().copied()).collect();
            let vid_feats: Vec<f32> = chunk.iter().flat_map(|p| p.2.iter().copied()).collect();
            let aud_feats: Vec<f32> = chunk.iter().flat_map(|p| p.3.iter().copied()).collect();
            out.extend(self.encode_text_batch(&rows, &img_feats, &vid_feats, &aud_feats)?);
        }
        Ok(out)
    }
}

fn feature_tensor(data: &[f32], hidden: usize) -> Result<Tensor<f32>> {
    if data.is_empty() {
        Tensor::<f32>::new(&ort::memory::Allocator::default(), [0usize, hidden])
            .map_err(|e| ort_gemma2_error("empty feature tensor", e))
    } else {
        Tensor::from_array(([data.len() / hidden, hidden], data.to_vec()))
            .map_err(|e| ort_gemma2_error("feature tensor", e))
    }
}

fn expand_placeholders(text: &str, kinds: &[(&str, &[String])]) -> Result<String> {
    let mut out = String::with_capacity(text.len());
    let mut remaining = text;
    let mut used = vec![0usize; kinds.len()];
    loop {
        let next = kinds
            .iter()
            .enumerate()
            .filter_map(|(kind, (token, _))| remaining.find(token).map(|pos| (pos, kind)))
            .min();
        let Some((pos, kind)) = next else {
            out.push_str(remaining);
            break;
        };
        let (token, replacements) = kinds[kind];
        out.push_str(&remaining[..pos]);
        let replacement = replacements.get(used[kind]).ok_or_else(|| {
            InlError::InvalidInput(format!(
                "text has more {token} placeholders than media items ({})",
                replacements.len()
            ))
        })?;
        out.push_str(replacement);
        used[kind] += 1;
        remaining = &remaining[pos + token.len()..];
    }
    for ((token, replacements), used) in kinds.iter().zip(used) {
        if used != replacements.len() {
            return Err(InlError::InvalidInput(format!(
                "text has {used} {token} placeholders for {} media items",
                replacements.len()
            )));
        }
    }
    Ok(out)
}

pub struct OrtDenseEmbedder {
    options: OrtGemma2Options,
    inner: LoadSlot<Arc<LoadedCore>>,
    tokenizer: OnceCell<Tokenizer>,
}

impl OrtDenseEmbedder {
    pub fn new(options: OrtGemma2Options) -> Result<Self> {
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
                let repo = resolve_gemma2_ort_model_id(&self.options.id);
                let cache_dir = self.options.cache_dir.clone();
                tokio::task::spawn_blocking(move || {
                    let source = ModelSource::resolve(&repo, model_cache_dir(cache_dir.as_deref()))?;
                    let mut tokenizer = Tokenizer::from_file(source.fetch("tokenizer.json")?)
                        .map_err(|e| ort_gemma2_error("tokenizer parse failed", e))?;
                    tokenizer.with_padding(None);
                    tokenizer
                        .with_truncation(None)
                        .map_err(|e| ort_gemma2_error("tokenizer setup failed", e))?;
                    Ok(tokenizer)
                })
                .await
                .map_err(|e| ort_gemma2_error("tokenizer join failed", e))?
            })
            .await
    }

    fn execution_plan(&self) -> Result<ExecutionPlan> {
        plan_gemma2_with_availability(
            self.options.device,
            self.options.precision,
            ProviderAvailability {
                cuda: cuda_available(),
                directml: directml_available(),
            },
        )
    }

    async fn loaded(&self) -> Result<Arc<LoadedCore>> {
        self.inner
            .get_or_load(|| async {
                let options = self.options.clone();
                let execution = self.execution_plan()?;
                tokio::task::spawn_blocking(move || LoadedCore::load(&options, execution, false))
                    .await
                    .map_err(|e| ort_gemma2_error("load join failed", e))?
                    .map(Arc::new)
            })
            .await
    }
}

#[async_trait]
impl DenseEngine for OrtDenseEmbedder {
    async fn load(&self) -> Result<EngineInfo> {
        Ok(self.loaded().await?.info.clone())
    }

    async fn token_counts(&self, texts: &[String]) -> Result<Vec<usize>> {
        let tokenizer = self.tokenizer().await?.clone();
        let texts = texts.to_vec();
        tokio::task::spawn_blocking(move || {
            texts
                .iter()
                .map(|text| {
                    tokenizer
                        .encode(text.as_str(), true)
                        .map(|enc| enc.len())
                        .map_err(|e| ort_gemma2_error("tokenizer encode failed", e))
                })
                .collect()
        })
        .await
        .map_err(|e| ort_gemma2_error("tokenize join failed", e))?
    }

    async fn embed(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let loaded = self.loaded().await?;
        tokio::task::spawn_blocking(move || loaded.embed_texts(&texts))
            .await
            .map_err(|e| ort_gemma2_error("embed join failed", e))?
    }

    async fn unload(&self) -> bool {
        self.inner.unload().await
    }

    fn is_loaded(&self) -> bool {
        self.inner.is_loaded()
    }
}

pub struct OrtMultimodalEmbedder {
    options: OrtGemma2Options,
    inner: LoadSlot<Arc<LoadedCore>>,
}

impl OrtMultimodalEmbedder {
    pub fn new(options: OrtGemma2Options) -> Result<Self> {
        options.validate()?;
        Ok(Self {
            options,
            inner: LoadSlot::new(),
        })
    }

    fn execution_plan(&self) -> Result<ExecutionPlan> {
        plan_gemma2_with_availability(
            self.options.device,
            self.options.precision,
            ProviderAvailability {
                cuda: cuda_available(),
                directml: directml_available(),
            },
        )
    }

    async fn loaded(&self) -> Result<Arc<LoadedCore>> {
        self.inner
            .get_or_load(|| async {
                let options = self.options.clone();
                let execution = self.execution_plan()?;
                tokio::task::spawn_blocking(move || LoadedCore::load(&options, execution, true))
                    .await
                    .map_err(|e| ort_gemma2_error("load join failed", e))?
                    .map(Arc::new)
            })
            .await
    }

    pub fn is_vision_loaded(&self) -> bool {
        self.inner
            .try_get()
            .is_some_and(|loaded| loaded.is_vision_loaded())
    }

    pub fn is_audio_loaded(&self) -> bool {
        self.inner
            .try_get()
            .is_some_and(|loaded| loaded.is_audio_loaded())
    }
}

#[async_trait]
impl MultimodalEngine for OrtMultimodalEmbedder {
    async fn load(&self) -> Result<EngineInfo> {
        Ok(self.loaded().await?.info.clone())
    }

    async fn embed(&self, inputs: Vec<MultimodalInput>) -> Result<Vec<Vec<f32>>> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let loaded = self.loaded().await?;
        tokio::task::spawn_blocking(move || loaded.embed_multimodal(&inputs))
            .await
            .map_err(|e| ort_gemma2_error("multimodal embed join failed", e))?
    }

    async fn unload(&self) -> bool {
        self.inner.unload().await
    }

    fn is_loaded(&self) -> bool {
        self.inner.is_loaded()
    }

    fn loaded_modalities(&self) -> Vec<Modality> {
        self.inner
            .try_get()
            .map(|loaded| loaded.loaded_modalities())
            .unwrap_or_default()
    }

    async fn unload_media(&self) -> bool {
        let Some(loaded) = self.inner.try_get() else {
            return false;
        };
        tokio::task::spawn_blocking(move || loaded.unload_media())
            .await
            .unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_gemma2_id_resolves_to_onnx_community_repo() {
        assert_eq!(
            resolve_gemma2_ort_model_id("google/embeddinggemma-2"),
            "onnx-community/embeddinggemma-2-ONNX"
        );
        assert_eq!(
            resolve_gemma2_ort_model_id("GOOGLE/EMBEDDINGGEMMA-2"),
            "onnx-community/embeddinggemma-2-ONNX"
        );
        assert_eq!(
            resolve_gemma2_ort_model_id("/tmp/local-eg2-onnx"),
            "/tmp/local-eg2-onnx"
        );
    }

    #[test]
    fn cpu_auto_prefers_q4_then_int8_then_fp32() {
        let plan = plan_gemma2_with_availability(
            OrtDevice::Cpu,
            OrtPrecision::Auto,
            ProviderAvailability {
                cuda: true,
                directml: true,
            },
        )
        .unwrap();
        assert_eq!(plan.provider, Provider::Cpu);
        assert_eq!(
            plan.precisions,
            vec![OrtPrecision::Q4, OrtPrecision::Int8, OrtPrecision::Fp32]
        );
    }

    #[test]
    fn gpu_auto_prefers_q4f16_then_q4_then_fp16_then_fp32() {
        let plan = plan_gemma2_with_availability(
            OrtDevice::Auto,
            OrtPrecision::Auto,
            ProviderAvailability {
                cuda: false,
                directml: true,
            },
        )
        .unwrap();
        assert_eq!(plan.provider, Provider::DirectMl);
        assert_eq!(
            plan.precisions,
            vec![
                OrtPrecision::Q4F16,
                OrtPrecision::Q4,
                OrtPrecision::Fp16,
                OrtPrecision::Fp32,
            ]
        );
    }

    #[test]
    fn bf16_and_invalid_options_are_rejected() {
        assert!(OrtGemma2Options::default().validate().is_ok());
        assert!(OrtGemma2Options::default()
            .with_precision(OrtPrecision::Bf16)
            .validate()
            .is_err());
        assert!(OrtGemma2Options::default().with_id(" ").validate().is_err());
        assert!(OrtGemma2Options::default()
            .with_batch_size(0)
            .validate()
            .is_err());
        assert!(OrtGemma2Options::default()
            .with_max_length(0)
            .validate()
            .is_err());
        assert!(OrtGemma2Options::default()
            .with_intra_threads(0)
            .validate()
            .is_err());
    }

    #[test]
    fn expand_placeholders_matches_media_order_and_rejects_mismatches() {
        let imgs = vec!["I0".to_string(), "I1".to_string()];
        let vids = vec!["V0".to_string()];
        let auds = vec!["A0".to_string()];
        let got = expand_placeholders(
            "a <|image|> b <|audio|><|video|> c <|image|>",
            &[
                ("<|image|>", &imgs),
                ("<|video|>", &vids),
                ("<|audio|>", &auds),
            ],
        )
        .unwrap();
        assert_eq!(got, "a I0 b A0V0 c I1");
        assert!(expand_placeholders(
            "missing <|image|>",
            &[("<|image|>", &[]), ("<|video|>", &[]), ("<|audio|>", &[])]
        )
        .is_err());
    }

    #[test]
    fn prune_stale_ort_staged_removes_expired_and_broken_dirs() {
        let cache = tempfile::tempdir().unwrap();
        let staged = cache.path().join(ORT_STAGED_DIR);
        let kept = staged.join("keep-key");
        let expired = staged.join("old-key");
        std::fs::create_dir_all(&kept).unwrap();
        std::fs::create_dir_all(&expired).unwrap();
        std::fs::write(kept.join(ORT_STAGED_USED_STAMP), b"").unwrap();
        std::fs::write(expired.join(ORT_STAGED_USED_STAMP), b"").unwrap();
        let removed = prune_stale_ort_staged(cache.path(), Some("keep-key"), Duration::ZERO);
        assert_eq!(removed, 1);
        assert!(kept.exists());
        assert!(!expired.exists());
    }

    #[tokio::test]
    async fn ort_dense_token_counts_does_not_load_onnx_session() {
        let model_dir = tempfile::tempdir().unwrap();
        let tokenizer_src = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../inl-sparse/tests/fixtures/tiny_splade/tokenizer.json");
        std::fs::copy(&tokenizer_src, model_dir.path().join("tokenizer.json")).unwrap();
        let embedder = OrtDenseEmbedder::new(
            OrtGemma2Options::default().with_id(model_dir.path().display().to_string()),
        )
        .unwrap();
        assert!(!embedder.is_loaded());
        let counts = embedder
            .token_counts(&["hello world".to_string()])
            .await
            .unwrap();
        assert_eq!(counts.len(), 1);
        assert!(counts[0] > 0);
        assert!(!embedder.is_loaded());
    }
}
