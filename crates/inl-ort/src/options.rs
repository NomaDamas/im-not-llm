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
    /// CUDA when available (servers / NVIDIA workstations), else DirectML
    /// (Windows WDDM AMD / Intel / NVIDIA GPUs), else CPU.
    #[default]
    Auto,
    Cuda,
    DirectMl,
    Cpu,
}

impl OrtDevice {
    pub fn parse(value: Option<&str>) -> Result<Self> {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            None | Some("") | Some("auto") => Ok(Self::Auto),
            Some("cuda") | Some("gpu") => Ok(Self::Cuda),
            Some("directml") | Some("dml") => Ok(Self::DirectMl),
            Some("cpu") => Ok(Self::Cpu),
            Some(other) => Err(InlError::Config(format!(
                "unknown ort device {other:?} (expected auto, cuda, directml or cpu)"
            ))),
        }
    }
}

/// Which exported graph to load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OrtPrecision {
    /// FP16 on GPU (CUDA / DirectML), FP32 (then FP16) on CPU. Never selects INT8 automatically.
    #[default]
    Auto,
    Fp16,
    Bf16,
    Int8,
    Fp32,
}

impl OrtPrecision {
    pub fn parse(value: Option<&str>) -> Result<Self> {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            None | Some("") | Some("auto") => Ok(Self::Auto),
            Some("fp16") | Some("f16") => Ok(Self::Fp16),
            Some("bf16") => Ok(Self::Bf16),
            Some("int8") | Some("i8") => Ok(Self::Int8),
            Some("fp32") | Some("f32") => Ok(Self::Fp32),
            Some(other) => Err(InlError::Config(format!(
                "unknown ort precision {other:?} (expected auto, fp16, bf16, fp32 or int8)"
            ))),
        }
    }

    /// File name of the exported graph; `Auto` has none of its own.
    pub fn file_name(self) -> Option<&'static str> {
        match self {
            Self::Auto => None,
            Self::Fp16 => Some("model.fp16.onnx"),
            Self::Bf16 => Some("model.bf16.onnx"),
            Self::Int8 => Some("model.int8.onnx"),
            Self::Fp32 => Some("model.fp32.onnx"),
        }
    }

    /// `EngineInfo::dtype` spelling.
    pub fn dtype_name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Fp16 => "f16",
            Self::Bf16 => "bf16",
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
    Cuda,
    DirectMl,
    Cpu,
}

impl Provider {
    pub fn label(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::DirectMl => "directml",
            Self::Cpu => "cpu",
        }
    }

    pub fn is_gpu(self) -> bool {
        matches!(self, Self::Cuda | Self::DirectMl)
    }
}

/// Which GPU execution providers this build and host report as available.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ProviderAvailability {
    pub cuda: bool,
    pub directml: bool,
}

/// What [`plan_with_availability`] decided: the provider chain (best first)
/// and the graphs to try, best first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionPlan {
    pub provider: Provider,
    /// Ordered providers to attempt at session build time (always starts with
    /// `provider` and ends with `Provider::Cpu`).
    pub providers: Vec<Provider>,
    pub precisions: Vec<OrtPrecision>,
    /// Why the provider is not the one asked for, when it is not.
    pub fallback: Option<String>,
}

/// Backwards-compatible wrapper for DirectML-only probing.
pub fn plan(
    device: OrtDevice,
    precision: OrtPrecision,
    directml_available: bool,
) -> Result<ExecutionPlan> {
    plan_with_availability(
        device,
        precision,
        ProviderAvailability {
            cuda: false,
            directml: directml_available,
        },
    )
}

/// Resolve `device` / `precision` against what the machine offers, serving both
/// consumer Windows desktops (DirectML on WDDM AMD/Intel/NVIDIA GPUs) and
/// Linux/Windows servers (CUDA on NVIDIA GPUs, with fallback to DirectML/CPU).
///
/// `Auto` never selects INT8 because dynamic INT8 quantization suffers severe
/// accuracy degradation on non-VNNI AVX2 CPUs (`vpmaddubsw` saturation) and
/// inconsistent speed across hardware. Explicit `int8` remains CPU-only.
pub fn plan_with_availability(
    device: OrtDevice,
    precision: OrtPrecision,
    avail: ProviderAvailability,
) -> Result<ExecutionPlan> {
    if matches!(device, OrtDevice::Cuda | OrtDevice::DirectMl) && precision == OrtPrecision::Int8 {
        return Err(InlError::Config(
            "int8 graphs run on the CPU only; use precision fp16 or fp32 with GPU providers"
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
        (OrtPrecision::Auto, p) if p.is_gpu() => vec![OrtPrecision::Fp16, OrtPrecision::Fp32],
        (OrtPrecision::Auto, Provider::Cpu) => vec![OrtPrecision::Fp32, OrtPrecision::Fp16],
        (explicit, _) => vec![explicit],
    };

    Ok(ExecutionPlan {
        provider,
        providers,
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
        assert_eq!(OrtDevice::parse(Some("CUDA")).unwrap(), OrtDevice::Cuda);
        assert_eq!(OrtDevice::parse(Some("gpu")).unwrap(), OrtDevice::Cuda);
        assert_eq!(
            OrtDevice::parse(Some("DirectML")).unwrap(),
            OrtDevice::DirectMl
        );
        assert_eq!(OrtDevice::parse(Some(" cpu ")).unwrap(), OrtDevice::Cpu);
        assert!(OrtDevice::parse(Some("rocm")).is_err());
        assert_eq!(
            OrtPrecision::parse(Some("INT8")).unwrap(),
            OrtPrecision::Int8
        );
        assert_eq!(
            OrtPrecision::parse(Some("f16")).unwrap(),
            OrtPrecision::Fp16
        );
        assert_eq!(
            OrtPrecision::parse(Some("bf16")).unwrap(),
            OrtPrecision::Bf16
        );
        assert_eq!(
            OrtPrecision::parse(Some("fp32")).unwrap(),
            OrtPrecision::Fp32
        );
        assert_eq!(OrtPrecision::parse(None).unwrap(), OrtPrecision::Auto);
        assert!(OrtPrecision::parse(Some("fp8")).is_err());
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
    fn auto_prefers_cuda_then_directml_fp16_and_never_picks_int8() {
        let server = plan_with_availability(
            OrtDevice::Auto,
            OrtPrecision::Auto,
            ProviderAvailability {
                cuda: true,
                directml: true,
            },
        )
        .unwrap();
        assert_eq!(server.provider, Provider::Cuda);
        assert_eq!(
            server.providers,
            vec![Provider::Cuda, Provider::DirectMl, Provider::Cpu]
        );
        assert_eq!(
            server.precisions,
            vec![OrtPrecision::Fp16, OrtPrecision::Fp32]
        );
        assert_eq!(server.fallback, None);

        let consumer = plan(OrtDevice::Auto, OrtPrecision::Auto, true).unwrap();
        assert_eq!(consumer.provider, Provider::DirectMl);
        assert_eq!(consumer.providers, vec![Provider::DirectMl, Provider::Cpu]);
        assert_eq!(
            consumer.precisions,
            vec![OrtPrecision::Fp16, OrtPrecision::Fp32]
        );
        assert_eq!(consumer.fallback, None);

        let cpu = plan(OrtDevice::Auto, OrtPrecision::Auto, false).unwrap();
        assert_eq!(cpu.provider, Provider::Cpu);
        assert_eq!(cpu.providers, vec![Provider::Cpu]);
        assert_eq!(cpu.precisions, vec![OrtPrecision::Fp32, OrtPrecision::Fp16]);
        assert!(!cpu.precisions.contains(&OrtPrecision::Int8));
        assert_eq!(
            cpu.fallback, None,
            "auto choosing the CPU is not a fallback"
        );
    }

    #[test]
    fn explicit_cuda_and_directml_fall_back_with_a_reason() {
        let cuda_to_dml = plan_with_availability(
            OrtDevice::Cuda,
            OrtPrecision::Auto,
            ProviderAvailability {
                cuda: false,
                directml: true,
            },
        )
        .unwrap();
        assert_eq!(cuda_to_dml.provider, Provider::DirectMl);
        assert!(cuda_to_dml.fallback.is_some());

        let fell = plan(OrtDevice::DirectMl, OrtPrecision::Fp16, false).unwrap();
        assert_eq!(fell.provider, Provider::Cpu);
        assert_eq!(fell.precisions, vec![OrtPrecision::Fp16]);
        assert!(fell.fallback.is_some());

        let kept = plan(OrtDevice::DirectMl, OrtPrecision::Auto, true).unwrap();
        assert_eq!(kept.provider, Provider::DirectMl);
        assert_eq!(kept.fallback, None);
    }

    #[test]
    fn int8_never_lands_on_gpu_providers() {
        let auto = plan_with_availability(
            OrtDevice::Auto,
            OrtPrecision::Int8,
            ProviderAvailability {
                cuda: true,
                directml: true,
            },
        )
        .unwrap();
        assert_eq!(auto.provider, Provider::Cpu);
        assert_eq!(auto.precisions, vec![OrtPrecision::Int8]);
        assert!(plan(OrtDevice::DirectMl, OrtPrecision::Int8, true).is_err());
        assert!(plan_with_availability(
            OrtDevice::Cuda,
            OrtPrecision::Int8,
            ProviderAvailability {
                cuda: true,
                directml: false,
            }
        )
        .is_err());
        assert_eq!(
            plan(OrtDevice::Cpu, OrtPrecision::Int8, true)
                .unwrap()
                .provider,
            Provider::Cpu
        );
    }

    #[test]
    fn cpu_device_ignores_gpu_availability() {
        let plan = plan_with_availability(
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
            vec![OrtPrecision::Fp32, OrtPrecision::Fp16]
        );
        assert_eq!(plan.fallback, None);
    }

    #[test]
    fn precision_maps_to_the_exported_file_names() {
        assert_eq!(OrtPrecision::Fp16.file_name(), Some("model.fp16.onnx"));
        assert_eq!(OrtPrecision::Bf16.file_name(), Some("model.bf16.onnx"));
        assert_eq!(OrtPrecision::Int8.file_name(), Some("model.int8.onnx"));
        assert_eq!(OrtPrecision::Fp32.file_name(), Some("model.fp32.onnx"));
        assert_eq!(OrtPrecision::Auto.file_name(), None);
    }
}
