//! Settings for the ONNX Runtime sparse encoder and the rules that turn them
//! into an execution plan (which provider, which precision files to try).

use inl_core::{InlError, Result};
use inl_sparse::native::{
    DEFAULT_MAX_LENGTH, DEFAULT_MODEL_ID, DEFAULT_PASSAGE_PREFIX, DEFAULT_QUERY_PREFIX,
};
use std::path::PathBuf;

/// Where the graph runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OrtDevice {
    /// DirectML when this build and machine have it, else the CPU.
    #[default]
    Auto,
    DirectMl,
    Cpu,
}

impl OrtDevice {
    pub fn parse(value: Option<&str>) -> Result<Self> {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            None | Some("") | Some("auto") => Ok(Self::Auto),
            Some("directml") | Some("dml") => Ok(Self::DirectMl),
            Some("cpu") => Ok(Self::Cpu),
            Some(other) => Err(InlError::Config(format!(
                "unknown ort device {other:?} (expected auto, directml or cpu)"
            ))),
        }
    }
}

/// Which exported graph to load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OrtPrecision {
    /// FP16 on DirectML, INT8 on the CPU; the next best graph when the file is absent.
    #[default]
    Auto,
    Fp16,
    Int8,
    Fp32,
}

impl OrtPrecision {
    pub fn parse(value: Option<&str>) -> Result<Self> {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            None | Some("") | Some("auto") => Ok(Self::Auto),
            Some("fp16") | Some("f16") => Ok(Self::Fp16),
            Some("int8") | Some("i8") => Ok(Self::Int8),
            Some("fp32") | Some("f32") => Ok(Self::Fp32),
            Some(other) => Err(InlError::Config(format!(
                "unknown ort precision {other:?} (expected auto, fp16, int8 or fp32)"
            ))),
        }
    }

    /// File name of the exported graph; `Auto` has none of its own.
    pub fn file_name(self) -> Option<&'static str> {
        match self {
            Self::Auto => None,
            Self::Fp16 => Some("model.fp16.onnx"),
            Self::Int8 => Some("model.int8.onnx"),
            Self::Fp32 => Some("model.fp32.onnx"),
        }
    }

    /// `EngineInfo::dtype` spelling.
    pub fn dtype_name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Fp16 => "f16",
            Self::Int8 => "int8",
            Self::Fp32 => "f32",
        }
    }
}

/// Settings for [`crate::OrtSparseEncoder`]; `id` is a Hugging Face repo id or
/// a directory holding the files `scripts/ort/export_modernbert_splade_onnx.py`
/// wrote.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrtSparseOptions {
    pub id: String,
    pub device: OrtDevice,
    pub precision: OrtPrecision,
    /// ONNX Runtime intra-op threads on the CPU; `None` lets it choose.
    pub intra_threads: Option<usize>,
    pub batch_size: usize,
    pub max_batch_tokens: usize,
    pub max_length: usize,
    pub cache_dir: Option<PathBuf>,
    pub query_prefix: Option<String>,
    pub passage_prefix: Option<String>,
}

/// Smaller than Candle's 4096 default so `[batch, seq, vocab]` MLM logits stay
/// bounded on 8–16 GB machines without hurting throughput.
pub const DEFAULT_ORT_MAX_BATCH_TOKENS: usize = 1024;

impl Default for OrtSparseOptions {
    fn default() -> Self {
        Self {
            id: DEFAULT_MODEL_ID.to_string(),
            device: OrtDevice::Auto,
            precision: OrtPrecision::Auto,
            intra_threads: None,
            batch_size: 64,
            max_batch_tokens: DEFAULT_ORT_MAX_BATCH_TOKENS,
            max_length: DEFAULT_MAX_LENGTH,
            cache_dir: None,
            query_prefix: Some(DEFAULT_QUERY_PREFIX.to_string()),
            passage_prefix: Some(DEFAULT_PASSAGE_PREFIX.to_string()),
        }
    }
}

impl OrtSparseOptions {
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

    pub fn with_intra_threads(mut self, threads: usize) -> Self {
        self.intra_threads = Some(threads);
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

    pub fn with_max_length(mut self, max_length: usize) -> Self {
        self.max_length = max_length;
        self
    }

    pub fn with_cache_dir(mut self, cache_dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(cache_dir.into());
        self
    }

    /// Reject settings that cannot work, before anything is loaded.
    pub fn validate(&self) -> Result<()> {
        if self.id.trim().is_empty() {
            return Err(InlError::Config(
                "ort sparse encoder id is missing a model name or directory".to_string(),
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
        Ok(())
    }
}

/// The execution provider a session is built on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Provider {
    DirectMl,
    Cpu,
}

impl Provider {
    pub fn label(self) -> &'static str {
        match self {
            Self::DirectMl => "directml",
            Self::Cpu => "cpu",
        }
    }
}

/// What [`plan`] decided: the provider and the graphs to try, best first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionPlan {
    pub provider: Provider,
    pub precisions: Vec<OrtPrecision>,
    /// Why the provider is not the one asked for, when it is not.
    pub fallback: Option<String>,
}

/// Resolve `device` / `precision` against what the machine offers.
///
/// An explicit `directml` that is unavailable runs on the CPU and says why;
/// an explicit INT8 never goes to DirectML (dynamic quantization uses
/// integer MatMul kernels it does not have), so `auto` picks the CPU for it
/// and an explicit `directml` + `int8` is a configuration error.
pub fn plan(
    device: OrtDevice,
    precision: OrtPrecision,
    directml_available: bool,
) -> Result<ExecutionPlan> {
    let wants_directml = match device {
        OrtDevice::Cpu => false,
        OrtDevice::DirectMl => true,
        OrtDevice::Auto => directml_available && precision != OrtPrecision::Int8,
    };
    if device == OrtDevice::DirectMl && precision == OrtPrecision::Int8 {
        return Err(InlError::Config(
            "int8 graphs run on the CPU only; use precision fp16 with directml".to_string(),
        ));
    }
    let (provider, fallback) = if wants_directml && directml_available {
        (Provider::DirectMl, None)
    } else if wants_directml {
        (
            Provider::Cpu,
            Some("DirectML is not available in this build or on this machine".to_string()),
        )
    } else {
        (Provider::Cpu, None)
    };
    let precisions = match (precision, provider) {
        (OrtPrecision::Auto, Provider::DirectMl) => vec![OrtPrecision::Fp16, OrtPrecision::Fp32],
        (OrtPrecision::Auto, Provider::Cpu) => vec![OrtPrecision::Int8, OrtPrecision::Fp32],
        (explicit, _) => vec![explicit],
    };
    Ok(ExecutionPlan {
        provider,
        precisions,
        fallback,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_and_precision_parse_names_case_insensitively() {
        assert_eq!(OrtDevice::parse(None).unwrap(), OrtDevice::Auto);
        assert_eq!(OrtDevice::parse(Some("")).unwrap(), OrtDevice::Auto);
        assert_eq!(
            OrtDevice::parse(Some("DirectML")).unwrap(),
            OrtDevice::DirectMl
        );
        assert_eq!(OrtDevice::parse(Some(" cpu ")).unwrap(), OrtDevice::Cpu);
        assert!(OrtDevice::parse(Some("cuda")).is_err());
        assert_eq!(
            OrtPrecision::parse(Some("INT8")).unwrap(),
            OrtPrecision::Int8
        );
        assert_eq!(
            OrtPrecision::parse(Some("f16")).unwrap(),
            OrtPrecision::Fp16
        );
        assert_eq!(
            OrtPrecision::parse(Some("fp32")).unwrap(),
            OrtPrecision::Fp32
        );
        assert_eq!(OrtPrecision::parse(None).unwrap(), OrtPrecision::Auto);
        assert!(OrtPrecision::parse(Some("bf16")).is_err());
    }

    #[test]
    fn validate_rejects_unusable_settings() {
        assert!(OrtSparseOptions::default().validate().is_ok());
        assert!(OrtSparseOptions::default().with_id(" ").validate().is_err());
        assert!(OrtSparseOptions::default()
            .with_batch_size(0)
            .validate()
            .is_err());
        assert!(OrtSparseOptions::default()
            .with_max_length(0)
            .validate()
            .is_err());
        assert!(OrtSparseOptions::default()
            .with_intra_threads(0)
            .validate()
            .is_err());
    }

    #[test]
    fn auto_prefers_directml_fp16_then_cpu_int8() {
        let gpu = plan(OrtDevice::Auto, OrtPrecision::Auto, true).unwrap();
        assert_eq!(gpu.provider, Provider::DirectMl);
        assert_eq!(gpu.precisions, vec![OrtPrecision::Fp16, OrtPrecision::Fp32]);
        assert_eq!(gpu.fallback, None);

        let cpu = plan(OrtDevice::Auto, OrtPrecision::Auto, false).unwrap();
        assert_eq!(cpu.provider, Provider::Cpu);
        assert_eq!(cpu.precisions, vec![OrtPrecision::Int8, OrtPrecision::Fp32]);
        assert_eq!(
            cpu.fallback, None,
            "auto choosing the CPU is not a fallback"
        );
    }

    #[test]
    fn explicit_directml_falls_back_to_cpu_with_a_reason() {
        let fell = plan(OrtDevice::DirectMl, OrtPrecision::Fp16, false).unwrap();
        assert_eq!(fell.provider, Provider::Cpu);
        assert_eq!(fell.precisions, vec![OrtPrecision::Fp16]);
        assert!(fell.fallback.is_some());

        let kept = plan(OrtDevice::DirectMl, OrtPrecision::Auto, true).unwrap();
        assert_eq!(kept.provider, Provider::DirectMl);
        assert_eq!(kept.fallback, None);
    }

    #[test]
    fn int8_never_lands_on_directml() {
        let auto = plan(OrtDevice::Auto, OrtPrecision::Int8, true).unwrap();
        assert_eq!(auto.provider, Provider::Cpu);
        assert_eq!(auto.precisions, vec![OrtPrecision::Int8]);
        assert!(plan(OrtDevice::DirectMl, OrtPrecision::Int8, true).is_err());
        assert_eq!(
            plan(OrtDevice::Cpu, OrtPrecision::Int8, true)
                .unwrap()
                .provider,
            Provider::Cpu
        );
    }

    #[test]
    fn cpu_device_ignores_directml_availability() {
        let plan = plan(OrtDevice::Cpu, OrtPrecision::Auto, true).unwrap();
        assert_eq!(plan.provider, Provider::Cpu);
        assert_eq!(plan.fallback, None);
    }

    #[test]
    fn precision_maps_to_the_exported_file_names() {
        assert_eq!(OrtPrecision::Fp16.file_name(), Some("model.fp16.onnx"));
        assert_eq!(OrtPrecision::Int8.file_name(), Some("model.int8.onnx"));
        assert_eq!(OrtPrecision::Fp32.file_name(), Some("model.fp32.onnx"));
        assert_eq!(OrtPrecision::Auto.file_name(), None);
    }
}
