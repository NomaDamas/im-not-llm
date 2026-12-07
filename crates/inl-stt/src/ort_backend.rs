use crate::audio::{
    decode_audio, duration_seconds, is_silent, MelSpectrogram, CHUNK_SAMPLES, N_FRAMES, SAMPLE_RATE,
};
use crate::config::{
    argmax, filter_special_tokens, has_repetition_loop, softmax_prob, trim_repetition_tail,
    GenerationConfig, SpecialTokens, WhisperConfig,
};
use async_trait::async_trait;
use half::f16;
use inl_core::device::{model_cache_dir, LoadSlot};
use inl_core::hub::ModelSource;
use inl_core::{
    EngineInfo, InlError, Modality, Result, TranscribeEngine, TranscribeOutput, TranscribeRequest,
    TranscribeSegment,
};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, Tensor, TensorElementType};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tokenizers::Tokenizer;

pub const DEFAULT_ORT_STT_MODEL: &str = "onnx-community/whisper-small";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OrtSttDevice {
    #[default]
    Auto,
    Cuda,
    DirectMl,
    Rocm,
    CoreMl,
    OpenVino,
    WebGpu,
    Cpu,
}

impl OrtSttDevice {
    pub fn parse(value: Option<&str>) -> Result<Self> {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            None | Some("") | Some("auto") | Some("ort") => Ok(Self::Auto),
            Some("cuda") | Some("ort-cuda") => Ok(Self::Cuda),
            Some("directml") | Some("dml") => Ok(Self::DirectMl),
            Some("rocm") | Some("amd") => Ok(Self::Rocm),
            Some("coreml") | Some("ane") => Ok(Self::CoreMl),
            Some("openvino") | Some("igpu") => Ok(Self::OpenVino),
            Some("webgpu") => Ok(Self::WebGpu),
            Some("cpu") | Some("ort-cpu") => Ok(Self::Cpu),
            Some(other) => Err(InlError::Config(format!(
                "unknown ort stt device {other:?} (expected auto, cuda, directml, rocm, coreml, ane, openvino, webgpu, or cpu)"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OrtSttPrecision {
    #[default]
    Auto,
    Fp16,
    Int8,
    Uint8,
    Fp32,
}

impl OrtSttPrecision {
    pub fn parse(value: Option<&str>) -> Result<Self> {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            None | Some("") | Some("auto") => Ok(Self::Auto),
            Some("fp16") | Some("f16") => Ok(Self::Fp16),
            Some("int8") | Some("i8") => Ok(Self::Int8),
            Some("uint8") | Some("u8") | Some("q8") => Ok(Self::Uint8),
            Some("fp32") | Some("f32") => Ok(Self::Fp32),
            Some(other) => Err(InlError::Config(format!(
                "unknown ort stt precision {other:?} (expected auto, fp16, int8, uint8, or fp32)"
            ))),
        }
    }

    pub fn dtype_name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Fp16 => "f16",
            Self::Int8 => "int8",
            Self::Uint8 => "uint8",
            Self::Fp32 => "f32",
        }
    }

    pub fn encoder_candidates(self) -> &'static [&'static str] {
        match self {
            Self::Auto | Self::Fp32 => &["onnx/encoder_model.onnx", "encoder_model.onnx"],
            Self::Fp16 => &["onnx/encoder_model_fp16.onnx", "encoder_model_fp16.onnx"],
            Self::Int8 => &[
                "onnx/encoder_model_int8.onnx",
                "onnx/encoder_model_quantized.onnx",
                "encoder_model_int8.onnx",
            ],
            Self::Uint8 => &[
                "onnx/encoder_model_uint8.onnx",
                "onnx/encoder_model_quantized.onnx",
                "encoder_model_uint8.onnx",
            ],
        }
    }

    pub fn decoder_init_candidates(self) -> &'static [&'static str] {
        match self {
            Self::Auto | Self::Fp32 => &["onnx/decoder_model.onnx", "decoder_model.onnx"],
            Self::Fp16 => &["onnx/decoder_model_fp16.onnx", "decoder_model_fp16.onnx"],
            Self::Int8 => &[
                "onnx/decoder_model_int8.onnx",
                "onnx/decoder_model_quantized.onnx",
                "decoder_model_int8.onnx",
            ],
            Self::Uint8 => &[
                "onnx/decoder_model_uint8.onnx",
                "onnx/decoder_model_quantized.onnx",
                "decoder_model_uint8.onnx",
            ],
        }
    }

    pub fn decoder_past_candidates(self) -> &'static [&'static str] {
        match self {
            Self::Auto | Self::Fp32 => &[
                "onnx/decoder_with_past_model.onnx",
                "decoder_with_past_model.onnx",
            ],
            Self::Fp16 => &[
                "onnx/decoder_with_past_model_fp16.onnx",
                "decoder_with_past_model_fp16.onnx",
            ],
            Self::Int8 => &[
                "onnx/decoder_with_past_model_int8.onnx",
                "onnx/decoder_with_past_model_quantized.onnx",
                "decoder_with_past_model_int8.onnx",
            ],
            Self::Uint8 => &[
                "onnx/decoder_with_past_model_uint8.onnx",
                "onnx/decoder_with_past_model_quantized.onnx",
                "decoder_with_past_model_uint8.onnx",
            ],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrtSttProvider {
    Cuda,
    DirectMl,
    Rocm,
    CoreMl,
    OpenVino,
    WebGpu,
    Cpu,
}

impl OrtSttProvider {
    pub fn label(self) -> &'static str {
        match self {
            Self::Cuda => "ort-cuda",
            Self::DirectMl => "directml",
            Self::Rocm => "rocm",
            Self::CoreMl => "coreml",
            Self::OpenVino => "openvino",
            Self::WebGpu => "webgpu",
            Self::Cpu => "ort-cpu",
        }
    }

    pub fn is_accelerator(self) -> bool {
        self != Self::Cpu
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct OrtSttProviderAvailability {
    pub cuda: bool,
    pub directml: bool,
    pub rocm: bool,
    pub coreml: bool,
    pub openvino: bool,
    pub webgpu: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrtSttPlan {
    pub provider: OrtSttProvider,
    pub providers: Vec<OrtSttProvider>,
    pub precisions: Vec<OrtSttPrecision>,
    pub fallback: Option<String>,
}

pub fn plan_ort_stt(
    device: OrtSttDevice,
    precision: OrtSttPrecision,
    avail: OrtSttProviderAvailability,
) -> Result<OrtSttPlan> {
    let mut all_available = Vec::with_capacity(7);
    if avail.cuda {
        all_available.push(OrtSttProvider::Cuda);
    }
    if avail.directml {
        all_available.push(OrtSttProvider::DirectMl);
    }
    if avail.rocm {
        all_available.push(OrtSttProvider::Rocm);
    }
    if avail.coreml {
        all_available.push(OrtSttProvider::CoreMl);
    }
    if avail.openvino {
        all_available.push(OrtSttProvider::OpenVino);
    }
    if avail.webgpu {
        all_available.push(OrtSttProvider::WebGpu);
    }
    all_available.push(OrtSttProvider::Cpu);

    let (provider, providers, fallback) = match device {
        OrtSttDevice::Cpu => (OrtSttProvider::Cpu, vec![OrtSttProvider::Cpu], None),
        OrtSttDevice::Auto => {
            if matches!(precision, OrtSttPrecision::Int8 | OrtSttPrecision::Uint8) {
                (OrtSttProvider::Cpu, vec![OrtSttProvider::Cpu], None)
            } else {
                (all_available[0], all_available, None)
            }
        }
        requested => {
            let (target, ok, name) = match requested {
                OrtSttDevice::Cuda => (OrtSttProvider::Cuda, avail.cuda, "CUDA"),
                OrtSttDevice::DirectMl => (OrtSttProvider::DirectMl, avail.directml, "DirectML"),
                OrtSttDevice::Rocm => (OrtSttProvider::Rocm, avail.rocm, "ROCm"),
                OrtSttDevice::CoreMl => (OrtSttProvider::CoreMl, avail.coreml, "CoreML"),
                OrtSttDevice::OpenVino => (OrtSttProvider::OpenVino, avail.openvino, "OpenVINO"),
                OrtSttDevice::WebGpu => (OrtSttProvider::WebGpu, avail.webgpu, "WebGPU"),
                OrtSttDevice::Auto | OrtSttDevice::Cpu => unreachable!(),
            };
            if ok {
                let mut chain = vec![target];
                for p in all_available {
                    if p != target {
                        chain.push(p);
                    }
                }
                (target, chain, None)
            } else {
                (
                    all_available[0],
                    all_available,
                    Some(format!("{name} is not available in this build or host")),
                )
            }
        }
    };

    let precisions = match (precision, provider) {
        (OrtSttPrecision::Auto, OrtSttProvider::CoreMl) => {
            vec![OrtSttPrecision::Fp32, OrtSttPrecision::Fp16]
        }
        (OrtSttPrecision::Auto, p) if p.is_accelerator() => {
            vec![OrtSttPrecision::Fp16, OrtSttPrecision::Fp32]
        }
        (OrtSttPrecision::Auto, OrtSttProvider::Cpu) => {
            vec![
                OrtSttPrecision::Fp32,
                OrtSttPrecision::Int8,
                OrtSttPrecision::Uint8,
            ]
        }
        (explicit, _) => vec![explicit],
    };

    Ok(OrtSttPlan {
        provider,
        providers,
        precisions,
        fallback,
    })
}

pub fn probe_ort_availability() -> OrtSttProviderAvailability {
    OrtSttProviderAvailability {
        cuda: ep_cuda_available(),
        directml: ep_directml_available(),
        rocm: ep_rocm_available(),
        coreml: ep_coreml_available(),
        openvino: ep_openvino_available(),
        webgpu: ep_webgpu_available(),
    }
}

#[cfg(feature = "ort-cuda")]
fn ep_cuda_available() -> bool {
    use ort::ep::ExecutionProvider;
    ort::ep::CUDA::default().is_available().unwrap_or(false)
}
#[cfg(not(feature = "ort-cuda"))]
fn ep_cuda_available() -> bool {
    false
}

#[cfg(feature = "directml")]
fn ep_directml_available() -> bool {
    use ort::ep::ExecutionProvider;
    ort::ep::DirectML::default().is_available().unwrap_or(false)
}
#[cfg(not(feature = "directml"))]
fn ep_directml_available() -> bool {
    false
}

#[cfg(feature = "rocm")]
fn ep_rocm_available() -> bool {
    use ort::ep::ExecutionProvider;
    ort::ep::ROCm::default().is_available().unwrap_or(false)
}
#[cfg(not(feature = "rocm"))]
fn ep_rocm_available() -> bool {
    false
}

#[cfg(feature = "coreml")]
fn ep_coreml_available() -> bool {
    use ort::ep::ExecutionProvider;
    ort::ep::CoreML::default().is_available().unwrap_or(false)
}
#[cfg(not(feature = "coreml"))]
fn ep_coreml_available() -> bool {
    false
}

#[cfg(feature = "openvino")]
fn ep_openvino_available() -> bool {
    use ort::ep::ExecutionProvider;
    ort::ep::OpenVINO::default().is_available().unwrap_or(false)
}
#[cfg(not(feature = "openvino"))]
fn ep_openvino_available() -> bool {
    false
}

#[cfg(feature = "webgpu")]
fn ep_webgpu_available() -> bool {
    use ort::ep::ExecutionProvider;
    ort::ep::WebGPU::default().is_available().unwrap_or(false)
}
#[cfg(not(feature = "webgpu"))]
fn ep_webgpu_available() -> bool {
    false
}

#[derive(Debug, Clone)]
pub struct OrtSttOptions {
    pub id: String,
    pub device: OrtSttDevice,
    pub precision: OrtSttPrecision,
    pub intra_threads: Option<usize>,
    pub cache_dir: Option<PathBuf>,
    pub default_language: Option<String>,
    pub max_tokens_per_chunk: usize,
    pub no_speech_threshold: f32,
}

impl Default for OrtSttOptions {
    fn default() -> Self {
        Self {
            id: DEFAULT_ORT_STT_MODEL.to_string(),
            device: OrtSttDevice::Auto,
            precision: OrtSttPrecision::Auto,
            intra_threads: None,
            cache_dir: None,
            default_language: None,
            max_tokens_per_chunk: crate::native::DEFAULT_MAX_TOKENS_PER_CHUNK,
            no_speech_threshold: crate::native::DEFAULT_NO_SPEECH_THRESHOLD,
        }
    }
}

impl OrtSttOptions {
    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = id.into();
        self
    }

    pub fn with_device(mut self, device: OrtSttDevice) -> Self {
        self.device = device;
        self
    }

    pub fn with_precision(mut self, precision: OrtSttPrecision) -> Self {
        self.precision = precision;
        self
    }

    pub fn with_cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(dir.into());
        self
    }

    pub fn validate(&self) -> Result<()> {
        if self.id.trim().is_empty() {
            return Err(InlError::Config("ort stt id must not be empty".to_string()));
        }
        if self.max_tokens_per_chunk == 0 {
            return Err(InlError::Config(
                "max_tokens_per_chunk must be greater than 0".to_string(),
            ));
        }
        Ok(())
    }
}

fn ort_error(what: &str, error: impl std::fmt::Display) -> InlError {
    InlError::Inference(format!("ort stt {what}: {error}"))
}

fn build_session(
    path: &Path,
    provider: OrtSttProvider,
    intra_threads: Option<usize>,
) -> std::result::Result<Session, ort::Error> {
    let mut builder =
        Session::builder()?.with_optimization_level(GraphOptimizationLevel::Level3)?;
    match provider {
        OrtSttProvider::Cuda => {
            #[cfg(feature = "ort-cuda")]
            {
                builder = builder.with_execution_providers([ort::ep::CUDA::default()
                    .build()
                    .error_on_failure()])?;
            }
        }
        OrtSttProvider::DirectMl => {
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
        OrtSttProvider::Rocm => {
            #[cfg(feature = "rocm")]
            {
                builder = builder.with_execution_providers([ort::ep::ROCm::default()
                    .build()
                    .error_on_failure()])?;
            }
        }
        OrtSttProvider::CoreMl => {
            #[cfg(feature = "coreml")]
            {
                builder = builder.with_execution_providers([ort::ep::CoreML::default()
                    .with_subgraphs(true)
                    .build()
                    .error_on_failure()])?;
            }
        }
        OrtSttProvider::OpenVino => {
            #[cfg(feature = "openvino")]
            {
                builder = builder.with_execution_providers([ort::ep::OpenVINO::default()
                    .build()
                    .error_on_failure()])?;
            }
        }
        OrtSttProvider::WebGpu => {
            #[cfg(feature = "webgpu")]
            {
                builder = builder.with_execution_providers([ort::ep::WebGPU::default()
                    .build()
                    .error_on_failure()])?;
            }
        }
        OrtSttProvider::Cpu => {
            builder = builder
                .with_memory_pattern(false)?
                .with_inter_threads(1)?
                .with_config_entry("session.intra_op.allow_spinning", "0")?
                .with_execution_providers([ort::ep::CPU::default()
                    .with_arena_allocator(false)
                    .build()])?;
            if let Some(threads) = intra_threads {
                builder = builder.with_intra_threads(threads)?;
            }
        }
    }
    builder.commit_from_file(path)
}

fn input_is_f16(session: &Session, name: &str) -> bool {
    session
        .inputs()
        .iter()
        .find(|i| i.name() == name)
        .and_then(|i| i.dtype().tensor_type())
        .is_some_and(|ty| ty == TensorElementType::Float16)
}

struct OrtSessions {
    encoder: Session,
    decoder_init: Session,
    decoder_past: Session,
}

struct LoadedOrtWhisper {
    sessions: Mutex<OrtSessions>,
    config: WhisperConfig,
    mel: MelSpectrogram,
    tokenizer: Tokenizer,
    special: SpecialTokens,
    encoder_f16: bool,
    info: EngineInfo,
}

pub struct OrtWhisperTranscriber {
    options: OrtSttOptions,
    inner: LoadSlot<Arc<LoadedOrtWhisper>>,
}

impl OrtWhisperTranscriber {
    pub fn new(options: OrtSttOptions) -> Result<Self> {
        options.validate()?;
        Ok(Self {
            options,
            inner: LoadSlot::new(),
        })
    }

    async fn loaded(&self) -> Result<Arc<LoadedOrtWhisper>> {
        self.inner
            .get_or_load(|| async {
                let options = self.options.clone();
                let plan =
                    plan_ort_stt(options.device, options.precision, probe_ort_availability())?;
                tokio::task::spawn_blocking(move || load_ort(&options, plan))
                    .await
                    .map_err(|error| ort_error("load join failed", error))?
                    .map(Arc::new)
            })
            .await
    }
}

fn resolve_ort_model_id(id: &str) -> String {
    if id.eq_ignore_ascii_case(crate::native::WHISPER_SMALL_MODEL) {
        "onnx-community/whisper-small".to_string()
    } else if id.eq_ignore_ascii_case(crate::native::WHISPER_BASE_MODEL) {
        "onnx-community/whisper-base".to_string()
    } else if id.eq_ignore_ascii_case(crate::native::WHISPER_TINY_MODEL) {
        "onnx-community/whisper-tiny".to_string()
    } else {
        id.to_string()
    }
}

fn fetch_first(source: &ModelSource, candidates: &[&str]) -> Option<PathBuf> {
    candidates.iter().find_map(|name| source.fetch(name).ok())
}

fn load_ort(options: &OrtSttOptions, plan: OrtSttPlan) -> Result<LoadedOrtWhisper> {
    let resolved_id = resolve_ort_model_id(&options.id);
    let source = ModelSource::resolve(&resolved_id, model_cache_dir(options.cache_dir.as_deref()))?;

    let (precision, enc_path, dec_init_path, dec_past_path) = plan
        .precisions
        .iter()
        .find_map(|&prec| {
            let enc = fetch_first(&source, prec.encoder_candidates())?;
            let dec_init = fetch_first(&source, prec.decoder_init_candidates())?;
            let dec_past = fetch_first(&source, prec.decoder_past_candidates())?;
            Some((prec, enc, dec_init, dec_past))
        })
        .ok_or_else(|| {
            InlError::Inference(format!(
                "no ONNX whisper encoder/decoder graphs found for {:?} in {:?}",
                plan.precisions, resolved_id
            ))
        })?;

    let mut enc_built = None;
    let mut last_err = None;
    for &candidate in &plan.providers {
        match build_session(&enc_path, candidate, options.intra_threads) {
            Ok(session) => {
                enc_built = Some((candidate, session));
                break;
            }
            Err(err) => {
                tracing::warn!(provider = candidate.label(), %err, "ort whisper encoder EP failed; trying fallback");
                last_err = Some(err);
            }
        }
    }
    let (provider, encoder) = enc_built.ok_or_else(|| {
        ort_error(
            "encoder session build failed",
            last_err
                .map(|e| e.to_string())
                .unwrap_or_else(|| "no execution provider available".to_string()),
        )
    })?;

    let decoder_provider = if provider == OrtSttProvider::CoreMl {
        OrtSttProvider::Cpu
    } else {
        provider
    };
    let decoder_init = build_session(&dec_init_path, decoder_provider, options.intra_threads)
        .or_else(|_| build_session(&dec_init_path, OrtSttProvider::Cpu, options.intra_threads))
        .map_err(|err| ort_error("decoder_init session build failed", err))?;
    let decoder_past = build_session(&dec_past_path, decoder_provider, options.intra_threads)
        .or_else(|_| build_session(&dec_past_path, OrtSttProvider::Cpu, options.intra_threads))
        .map_err(|err| ort_error("decoder_past session build failed", err))?;

    let cfg = WhisperConfig::parse(&std::fs::read(source.fetch("config.json")?)?)?;
    let gen_cfg = source
        .fetch("generation_config.json")
        .ok()
        .and_then(|p| std::fs::read(p).ok())
        .and_then(|b| serde_json::from_slice::<GenerationConfig>(&b).ok());
    let mel = source
        .fetch("preprocessor_config.json")
        .ok()
        .and_then(|p| std::fs::read(p).ok())
        .and_then(|b| MelSpectrogram::from_preprocessor_bytes(&b, cfg.num_mel_bins).ok())
        .unwrap_or_else(|| MelSpectrogram::new(cfg.num_mel_bins));
    let tokenizer = Tokenizer::from_file(source.fetch("tokenizer.json")?)
        .map_err(|err| ort_error("tokenizer parse failed", err))?;
    let special = SpecialTokens::resolve(&cfg, gen_cfg.as_ref(), &tokenizer);

    let encoder_f16 = input_is_f16(&encoder, "input_features");

    let info = EngineInfo {
        model_id: options.id.clone(),
        dimension: 0,
        dtype: precision.dtype_name().to_string(),
        device: provider.label().to_string(),
        attention: "onnxruntime".to_string(),
        max_length: cfg.max_target_positions,
        modalities: vec![Modality::Audio],
    };

    Ok(LoadedOrtWhisper {
        sessions: Mutex::new(OrtSessions {
            encoder,
            decoder_init,
            decoder_past,
        }),
        config: cfg,
        mel,
        tokenizer,
        special,
        encoder_f16,
        info,
    })
}

#[derive(Clone)]
struct TensorBuf {
    shape: Vec<usize>,
    data_f32: Option<Vec<f32>>,
    data_f16: Option<Vec<f16>>,
}

impl TensorBuf {
    fn from_value(value: &DynValue) -> Result<Self> {
        if let Ok((shape, data)) = value.try_extract_tensor::<f32>() {
            return Ok(Self {
                shape: shape.iter().map(|&d| d as usize).collect(),
                data_f32: Some(data.to_vec()),
                data_f16: None,
            });
        }
        if let Ok((shape, data)) = value.try_extract_tensor::<f16>() {
            return Ok(Self {
                shape: shape.iter().map(|&d| d as usize).collect(),
                data_f32: None,
                data_f16: Some(data.to_vec()),
            });
        }
        Err(ort_error("tensor extract", "expected f32 or f16 tensor"))
    }

    fn last_token_logits(&self) -> Result<Vec<f32>> {
        if self.shape.len() != 3 {
            return Err(ort_error(
                "logits shape",
                format!("expected 3D logits, got {:?}", self.shape),
            ));
        }
        let seq = self.shape[1];
        let vocab = self.shape[2];
        let start = (seq - 1) * vocab;
        if let Some(ref data) = self.data_f32 {
            Ok(data[start..start + vocab].to_vec())
        } else if let Some(ref data) = self.data_f16 {
            Ok(data[start..start + vocab]
                .iter()
                .map(|v| v.to_f32())
                .collect())
        } else {
            Err(ort_error("logits", "missing data"))
        }
    }
}

fn make_mel_value(mel: &[f32], n_mels: usize, as_f16: bool) -> Result<DynValue> {
    let shape = vec![1usize, n_mels, N_FRAMES];
    if as_f16 {
        let data: Vec<f16> = mel.iter().map(|&v| f16::from_f32(v)).collect();
        Ok(Tensor::from_array((shape, data))
            .map_err(|e| ort_error("mel f16", e))?
            .into_dyn())
    } else {
        Ok(Tensor::from_array((shape, mel.to_vec()))
            .map_err(|e| ort_error("mel f32", e))?
            .into_dyn())
    }
}

type KvMap = HashMap<String, DynValue>;

fn run_decoder_init(
    decoder_init: &mut Session,
    tokens: &[u32],
    encoder_hidden: &DynValue,
    cfg: &WhisperConfig,
) -> Result<(Vec<f32>, KvMap, KvMap)> {
    let ids: Vec<i64> = tokens.iter().map(|&t| i64::from(t)).collect();
    let input_ids = Tensor::from_array((vec![1usize, ids.len()], ids))
        .map_err(|e| ort_error("input_ids", e))?
        .into_dyn();

    let mut outputs = decoder_init
        .run(ort::inputs![
            "input_ids" => input_ids,
            "encoder_hidden_states" => encoder_hidden.view(),
        ])
        .map_err(|e| ort_error("decoder_init forward failed", e))?;

    let logits = TensorBuf::from_value(&outputs["logits"])?.last_token_logits()?;
    let mut dec_kv = HashMap::with_capacity(cfg.decoder_layers * 2);
    let mut enc_kv = HashMap::with_capacity(cfg.decoder_layers * 2);
    for layer in 0..cfg.decoder_layers {
        for sub in ["key", "value"] {
            let dec_present = format!("present.{layer}.decoder.{sub}");
            let dec_past = format!("past_key_values.{layer}.decoder.{sub}");
            if let Some(val) = outputs.remove(&dec_present) {
                dec_kv.insert(dec_past, val);
            }
            let enc_present = format!("present.{layer}.encoder.{sub}");
            let enc_past = format!("past_key_values.{layer}.encoder.{sub}");
            if let Some(val) = outputs.remove(&enc_present) {
                enc_kv.insert(enc_past, val);
            }
        }
    }
    Ok((logits, dec_kv, enc_kv))
}

fn run_decoder_past(
    decoder_past: &mut Session,
    tokens: &[u32],
    dec_kv: &KvMap,
    enc_kv: &KvMap,
    cfg: &WhisperConfig,
) -> Result<(Vec<f32>, KvMap)> {
    let ids: Vec<i64> = tokens.iter().map(|&t| i64::from(t)).collect();
    let input_ids = Tensor::from_array((vec![1usize, ids.len()], ids))
        .map_err(|e| ort_error("input_ids", e))?
        .into_dyn();

    let input_names: Vec<String> = decoder_past
        .inputs()
        .iter()
        .map(|i| i.name().to_string())
        .collect();
    let mut ort_inputs: Vec<(String, SessionInputValue<'_>)> =
        Vec::with_capacity(input_names.len());
    for name in input_names {
        if name == "input_ids" {
            ort_inputs.push((name, SessionInputValue::from(input_ids.view())));
        } else if let Some(val) = dec_kv.get(&name).or_else(|| enc_kv.get(&name)) {
            ort_inputs.push((name, SessionInputValue::from(val.view())));
        }
    }

    let mut outputs = decoder_past
        .run(ort_inputs)
        .map_err(|e| ort_error("decoder_past forward failed", e))?;
    let logits = TensorBuf::from_value(&outputs["logits"])?.last_token_logits()?;

    let mut next_dec_kv = HashMap::with_capacity(cfg.decoder_layers * 2);
    for layer in 0..cfg.decoder_layers {
        for sub in ["key", "value"] {
            let present = format!("present.{layer}.decoder.{sub}");
            let past = format!("past_key_values.{layer}.decoder.{sub}");
            if let Some(val) = outputs.remove(&present) {
                next_dec_kv.insert(past, val);
            }
        }
    }
    Ok((logits, next_dec_kv))
}

fn run_ort_transcription(
    loaded: &LoadedOrtWhisper,
    options: &OrtSttOptions,
    request: &TranscribeRequest,
) -> Result<TranscribeOutput> {
    let samples = decode_audio(&request.audio)?;
    let duration = duration_seconds(&samples);
    if samples.is_empty() || is_silent(&samples) {
        return Ok(TranscribeOutput {
            text: String::new(),
            language: request
                .language
                .as_deref()
                .or(options.default_language.as_deref())
                .map(crate::config::normalize_language_code),
            duration,
            segments: Vec::new(),
        });
    }

    let requested_lang = request
        .language
        .as_deref()
        .or(options.default_language.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let explicit_lang = match requested_lang {
        Some(lang) if loaded.special.is_multilingual => Some(loaded.special.language_token(lang)?),
        _ => None,
    };

    let mut sessions = loaded
        .sessions
        .lock()
        .map_err(|e| ort_error("session lock poisoned", e))?;

    let mut segments = Vec::new();
    let mut detected_language = explicit_lang.as_ref().map(|(code, _)| code.clone());
    let mut offset = 0usize;

    while offset < samples.len() {
        let end = (offset + CHUNK_SAMPLES).min(samples.len());
        let chunk = &samples[offset..end];
        let start_sec = offset as f64 / SAMPLE_RATE as f64;
        let end_sec = end as f64 / SAMPLE_RATE as f64;
        offset = end;

        if is_silent(chunk) {
            continue;
        }

        let mel_vec = loaded.mel.compute_chunk(chunk);
        let mel_val = make_mel_value(&mel_vec, loaded.mel.n_mels(), loaded.encoder_f16)?;
        let enc_hidden = {
            let mut enc_out = sessions
                .encoder
                .run(ort::inputs!["input_features" => mel_val])
                .map_err(|e| ort_error("encoder forward failed", e))?;
            enc_out
                .remove("last_hidden_state")
                .ok_or_else(|| ort_error("encoder", "missing last_hidden_state"))?
        };

        let mut sot_state: Option<(HashMap<String, DynValue>, HashMap<String, DynValue>)> = None;
        let lang_token = if let Some((_, id)) = &explicit_lang {
            Some(*id)
        } else if let Some(ref lang_code) = detected_language {
            loaded.special.lang_to_id.get(lang_code).copied()
        } else if loaded.special.is_multilingual {
            let (sot_logits, dec_kv, enc_kv) = run_decoder_init(
                &mut sessions.decoder_init,
                &[loaded.special.sot],
                &enc_hidden,
                &loaded.config,
            )?;
            if let Some(ns_id) = loaded.special.no_speech {
                if softmax_prob(&sot_logits, ns_id as usize) > options.no_speech_threshold {
                    continue;
                }
            }
            sot_state = Some((dec_kv, enc_kv));
            if let Some((code, id)) = loaded.special.detect_language_from_logits(&sot_logits) {
                detected_language = Some(code);
                Some(id)
            } else {
                None
            }
        } else {
            None
        };

        let prompt = loaded.special.build_prompt(lang_token);
        let prompt_len = prompt.len();
        let (mut logits, mut dec_kv, enc_kv) = if let Some((mut d_kv, e_kv)) = sot_state {
            let mut last_logits = Vec::new();
            for &tok in &prompt[1..] {
                let (l, next_d) = run_decoder_past(
                    &mut sessions.decoder_past,
                    &[tok],
                    &d_kv,
                    &e_kv,
                    &loaded.config,
                )?;
                last_logits = l;
                d_kv = next_d;
            }
            (last_logits, d_kv, e_kv)
        } else {
            run_decoder_init(
                &mut sessions.decoder_init,
                &prompt,
                &enc_hidden,
                &loaded.config,
            )?
        };

        if explicit_lang.is_some() || !loaded.special.is_multilingual {
            if let Some(ns_id) = loaded.special.no_speech {
                if softmax_prob(&logits, ns_id as usize) > options.no_speech_threshold {
                    continue;
                }
            }
        }

        let max_new = options.max_tokens_per_chunk.min(
            loaded
                .config
                .max_target_positions
                .saturating_sub(prompt_len),
        );
        let mut generated = Vec::with_capacity(max_new.min(128));

        for step in 0..max_new {
            loaded.special.suppress_logits(&mut logits, step == 0);
            let next_token = argmax(&logits);
            if next_token == loaded.special.eot {
                break;
            }
            generated.push(next_token);
            if has_repetition_loop(&generated) {
                generated = trim_repetition_tail(&generated);
                break;
            }
            if step + 1 >= max_new {
                break;
            }
            let (next_logits, next_dec_kv) = run_decoder_past(
                &mut sessions.decoder_past,
                &[next_token],
                &dec_kv,
                &enc_kv,
                &loaded.config,
            )?;
            logits = next_logits;
            dec_kv = next_dec_kv;
        }

        let clean_ids = filter_special_tokens(&generated, &loaded.special);
        let text = loaded
            .tokenizer
            .decode(&clean_ids, true)
            .map_err(|e| ort_error("tokenizer decode failed", e))?
            .trim()
            .to_string();

        if !text.is_empty() {
            segments.push(TranscribeSegment {
                start: start_sec,
                end: end_sec,
                text,
            });
        }
    }

    let full_text = segments
        .iter()
        .map(|s| s.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");

    Ok(TranscribeOutput {
        text: full_text,
        language: detected_language,
        duration,
        segments,
    })
}

#[async_trait]
impl TranscribeEngine for OrtWhisperTranscriber {
    async fn load(&self) -> Result<EngineInfo> {
        Ok(self.loaded().await?.info.clone())
    }

    async fn transcribe(&self, request: TranscribeRequest) -> Result<TranscribeOutput> {
        let loaded = self.loaded().await?;
        let options = self.options.clone();
        tokio::task::spawn_blocking(move || run_ort_transcription(&loaded, &options, &request))
            .await
            .map_err(|e| ort_error("transcribe join failed", e))?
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

    #[test]
    fn ort_stt_plan_prioritizes_gpu_and_igpu_providers() {
        let win_igpu = plan_ort_stt(
            OrtSttDevice::Auto,
            OrtSttPrecision::Auto,
            OrtSttProviderAvailability {
                directml: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(win_igpu.provider, OrtSttProvider::DirectMl);
        assert_eq!(
            win_igpu.precisions,
            vec![OrtSttPrecision::Fp16, OrtSttPrecision::Fp32]
        );

        let amd_linux = plan_ort_stt(
            OrtSttDevice::Auto,
            OrtSttPrecision::Auto,
            OrtSttProviderAvailability {
                rocm: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(amd_linux.provider, OrtSttProvider::Rocm);

        let apple_ane = plan_ort_stt(
            OrtSttDevice::CoreMl,
            OrtSttPrecision::Auto,
            OrtSttProviderAvailability {
                coreml: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(apple_ane.provider, OrtSttProvider::CoreMl);

        let cpu_only = plan_ort_stt(
            OrtSttDevice::Auto,
            OrtSttPrecision::Auto,
            OrtSttProviderAvailability::default(),
        )
        .unwrap();
        assert_eq!(cpu_only.provider, OrtSttProvider::Cpu);
        assert_eq!(
            cpu_only.precisions,
            vec![
                OrtSttPrecision::Fp32,
                OrtSttPrecision::Int8,
                OrtSttPrecision::Uint8
            ]
        );
    }

    #[test]
    fn resolve_maps_openai_ids_to_onnx_community() {
        assert_eq!(
            resolve_ort_model_id("openai/whisper-base"),
            "onnx-community/whisper-base"
        );
        assert_eq!(
            resolve_ort_model_id("openai/whisper-tiny"),
            "onnx-community/whisper-tiny"
        );
        assert_eq!(resolve_ort_model_id("/tmp/custom"), "/tmp/custom");
    }
}
