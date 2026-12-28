use inl_core::device::{DeviceSpec, DtypeSpec};
use inl_core::{InlError, Result};
use inl_server::{Engine, EngineKind, InstanceKey};
use std::path::PathBuf;
use std::sync::Arc;

pub const DEFAULT_DENSE_MODEL: &str = "Qwen/Qwen3-Embedding-0.6B";
pub const DEFAULT_SPARSE_MODEL: &str = "nlpai-lab/KURE-Sparse-nano";
pub const DEFAULT_MULTIMODAL_MODEL: &str = "google/embeddinggemma-2";
pub const DEFAULT_LATE_MODEL: &str = inl_late::DEFAULT_MODEL_ID;
pub const DEFAULT_TRANSCRIBE_MODEL: &str = inl_stt::DEFAULT_STT_MODEL;

#[derive(Debug, Clone, Default)]
pub struct EngineArgs {
    pub model: Option<String>,
    pub device: Option<String>,
    pub dtype: Option<String>,
    pub cache_dir: Option<PathBuf>,
    pub modalities: Option<Vec<String>>,
    pub audio_package: Option<String>,
}

impl EngineArgs {
    pub fn model_or_default(&self, kind: EngineKind) -> String {
        match &self.model {
            Some(model) if !model.is_empty() => model.clone(),
            _ => default_model(kind).to_string(),
        }
    }

    pub fn instance_key(&self, kind: EngineKind) -> Result<String> {
        inl_server::instance_key(&InstanceKey {
            model: self.model_or_default(kind),
            device: self.device.clone(),
            dtype: self.dtype.clone(),
            attention: None,
            max_length: match kind {
                EngineKind::Dense => Some(inl_text::TextOptions::default().max_length),
                EngineKind::Sparse => Some(inl_sparse::SparseOptions::default().max_length),
                EngineKind::Multimodal => Some(inl_vision::MultimodalOptions::default().max_length),
                EngineKind::Late => inl_late::LateOptions::default().max_length,
                EngineKind::Transcribe => Some(inl_stt::native::DEFAULT_MAX_TOKENS_PER_CHUNK),
            },
            kind,
        })
    }
}

pub fn default_model(kind: EngineKind) -> &'static str {
    match kind {
        EngineKind::Dense => DEFAULT_DENSE_MODEL,
        EngineKind::Sparse => DEFAULT_SPARSE_MODEL,
        EngineKind::Multimodal => DEFAULT_MULTIMODAL_MODEL,
        EngineKind::Late => DEFAULT_LATE_MODEL,
        EngineKind::Transcribe => DEFAULT_TRANSCRIBE_MODEL,
    }
}

pub fn detect_kind(args: &EngineArgs) -> Result<EngineKind> {
    let Some(model) = args.model.as_deref().filter(|model| !model.is_empty()) else {
        return Ok(EngineKind::Dense);
    };
    if args.device.as_deref() == Some(ANE_DEVICE) {
        return Ok(match inl_ane::package_family(model)? {
            Some(family) if family.is_sparse() => EngineKind::Sparse,
            _ => EngineKind::Dense,
        });
    }
    let cache = inl_core::device::model_cache_dir(args.cache_dir.as_deref());
    let path = inl_core::hub::ModelSource::resolve(model, cache)?.fetch("config.json")?;
    let config: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)
        .map_err(|error| inl_core::InlError::Config(format!("{model}: config.json: {error}")))?;
    let model_type = &config["model_type"];
    Ok(if model_type == inl_sparse::modernbert::MODEL_TYPE {
        EngineKind::Sparse
    } else if model_type == inl_late::qwen3_5::MODEL_TYPE {
        EngineKind::Late
    } else if model_type == inl_stt::config::MODEL_TYPE {
        EngineKind::Transcribe
    } else {
        EngineKind::Dense
    })
}

pub fn default_prefixes(kind: EngineKind, model: &str) -> (Option<String>, Option<String>) {
    match kind {
        EngineKind::Sparse => (Some("[Q] ".to_string()), Some("[D] ".to_string())),
        EngineKind::Dense | EngineKind::Multimodal => {
            let lower = model.to_ascii_lowercase();
            if lower.contains("embeddinggemma") {
                (
                    Some("task: search result | query: ".to_string()),
                    Some("title: none | text: ".to_string()),
                )
            } else if lower.contains("qwen3-embedding") {
                (
                    Some(
                        "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
                            .to_string(),
                    ),
                    None,
                )
            } else {
                (None, None)
            }
        }
        EngineKind::Late | EngineKind::Transcribe => (None, None),
    }
}

pub fn build(kind: EngineKind, args: &EngineArgs) -> Result<Engine> {
    let model = args.model_or_default(kind);
    if kind != EngineKind::Transcribe && effective_device(kind, args).as_deref() == Some(ANE_DEVICE)
    {
        return build_ane(kind, model, args);
    }
    if args.audio_package.is_some() {
        return Err(InlError::Config(format!(
            "an audio package runs on the Neural Engine: use --device {ANE_DEVICE} (the other devices serve audio from the checkpoint)"
        )));
    }
    match kind {
        EngineKind::Dense => {
            #[cfg(feature = "ort")]
            if let Some(options) = ort_gemma2_options(model.clone(), args, false)? {
                let embedder = inl_ort::OrtDenseEmbedder::new(options)?;
                return Ok(Engine::dense(Arc::new(embedder)));
            }
            #[cfg(not(feature = "ort"))]
            if wants_ort_gemma2(&model, args) {
                return Err(InlError::Config(format!(
                    "--device {} / --dtype {} requires building inl-server with the `ort` feature",
                    args.device.as_deref().unwrap_or("auto"),
                    args.dtype.as_deref().unwrap_or("auto")
                )));
            }
            let options = inl_text::TextOptions {
                id: model,
                device: DeviceSpec::parse(args.device.as_deref())?,
                dtype: DtypeSpec::parse(args.dtype.as_deref())?,
                cache_dir: args.cache_dir.clone(),
                ..inl_text::TextOptions::default()
            };
            let embedder = inl_text::TextEmbedder::new(options)?;
            Ok(Engine::dense(Arc::new(embedder)))
        }
        EngineKind::Sparse => {
            #[cfg(feature = "ort")]
            if let Some(options) = ort_sparse_options(model.clone(), args)? {
                let encoder = inl_ort::OrtSparseEncoder::new(options)?;
                return Ok(Engine::sparse(Arc::new(encoder)));
            }
            #[cfg(not(feature = "ort"))]
            if matches!(
                args.device
                    .as_deref()
                    .map(|d| d.trim().to_ascii_lowercase())
                    .as_deref(),
                Some(ORT_DEVICE) | Some(DIRECTML_DEVICE) | Some("dml")
            ) {
                return Err(InlError::Config(format!(
                    "--device {} requires building inl-server with the `ort` feature",
                    args.device.as_deref().unwrap_or(ORT_DEVICE)
                )));
            }
            let options = inl_sparse::SparseOptions {
                id: model,
                device: args.device.clone(),
                dtype: args.dtype.clone(),
                cache_dir: args.cache_dir.clone(),
                ..inl_sparse::SparseOptions::default()
            };
            let encoder = inl_sparse::SparseEncoder::new(options)?;
            Ok(Engine::sparse(Arc::new(encoder)))
        }
        EngineKind::Multimodal => {
            #[cfg(feature = "ort")]
            if let Some(options) = ort_gemma2_options(model.clone(), args, true)? {
                let embedder = inl_ort::OrtMultimodalEmbedder::new(options)?;
                return Ok(Engine::multimodal(Arc::new(embedder)));
            }
            #[cfg(not(feature = "ort"))]
            if wants_ort_gemma2(&model, args) {
                return Err(InlError::Config(format!(
                    "--device {} / --dtype {} requires building inl-server with the `ort` feature",
                    args.device.as_deref().unwrap_or("auto"),
                    args.dtype.as_deref().unwrap_or("auto")
                )));
            }
            let options = inl_vision::MultimodalOptions {
                id: model,
                device: DeviceSpec::parse(args.device.as_deref())?,
                dtype: DtypeSpec::parse(args.dtype.as_deref())?,
                cache_dir: args.cache_dir.clone(),
                modalities: args
                    .modalities
                    .as_deref()
                    .map(inl_core::Modality::parse_list)
                    .transpose()?,
                ..inl_vision::MultimodalOptions::default()
            };
            Ok(Engine::multimodal(Arc::new(
                inl_vision::MultimodalEmbedder::new(options),
            )))
        }
        EngineKind::Late => {
            let options = inl_late::LateOptions {
                id: model,
                device: args.device.clone(),
                dtype: args.dtype.clone(),
                cache_dir: args.cache_dir.clone(),
                ..inl_late::LateOptions::default()
            };
            Ok(Engine::late(Arc::new(inl_late::LateEncoder::new(options)?)))
        }
        EngineKind::Transcribe => {
            let dev_lower = args
                .device
                .as_deref()
                .map(|d| d.trim().to_ascii_lowercase());
            let wants_ort = matches!(
                dev_lower.as_deref(),
                Some(ORT_DEVICE)
                    | Some(DIRECTML_DEVICE)
                    | Some("dml")
                    | Some("rocm")
                    | Some("amd")
                    | Some("coreml")
                    | Some("ane")
                    | Some("openvino")
                    | Some("igpu")
                    | Some("webgpu")
                    | Some("ort-cuda")
                    | Some("ort-cpu")
            );
            #[cfg(feature = "ort")]
            if wants_ort {
                let options = inl_stt::OrtSttOptions {
                    id: model,
                    device: inl_stt::OrtSttDevice::parse(args.device.as_deref())?,
                    precision: inl_stt::OrtSttPrecision::parse(args.dtype.as_deref())?,
                    cache_dir: args.cache_dir.clone(),
                    ..inl_stt::OrtSttOptions::default()
                };
                return Ok(Engine::transcribe(Arc::new(
                    inl_stt::OrtWhisperTranscriber::new(options)?,
                )));
            }
            #[cfg(not(feature = "ort"))]
            if wants_ort {
                return Err(InlError::Config(format!(
                    "--device {} for --transcribe requires building inl-server with the `ort` feature",
                    args.device.as_deref().unwrap_or(ORT_DEVICE)
                )));
            }
            let options = inl_stt::SttOptions {
                id: model,
                device: DeviceSpec::parse(args.device.as_deref())?,
                dtype: DtypeSpec::parse(args.dtype.as_deref())?,
                cache_dir: args.cache_dir.clone(),
                ..inl_stt::SttOptions::default()
            };
            Ok(Engine::transcribe(Arc::new(
                inl_stt::WhisperTranscriber::new(options)?,
            )))
        }
    }
}

pub const ANE_DEVICE: &str = "ane";

pub const ORT_DEVICE: &str = "ort";
pub const DIRECTML_DEVICE: &str = "directml";

fn is_quantized_dtype_str(dtype: Option<&str>) -> bool {
    matches!(
        dtype.map(|d| d.trim().to_ascii_lowercase()).as_deref(),
        Some("q4")
            | Some("int4")
            | Some("i4")
            | Some("q4f16")
            | Some("int4f16")
            | Some("int8")
            | Some("i8")
            | Some("q8")
    )
}

#[cfg(not(feature = "ort"))]
fn wants_ort_gemma2(model: &str, args: &EngineArgs) -> bool {
    let explicit_ort = matches!(
        args.device
            .as_deref()
            .map(|d| d.trim().to_ascii_lowercase())
            .as_deref(),
        Some(ORT_DEVICE) | Some("ort-cpu") | Some("ort-cuda") | Some(DIRECTML_DEVICE) | Some("dml")
    );
    let quantized_eg2 = model.to_ascii_lowercase().contains("embeddinggemma-2")
        && is_quantized_dtype_str(args.dtype.as_deref());
    explicit_ort || quantized_eg2
}

#[cfg(feature = "ort")]
fn ort_gemma2_options(
    model: String,
    args: &EngineArgs,
    multimodal: bool,
) -> Result<Option<inl_ort::OrtGemma2Options>> {
    let dev_lower = args
        .device
        .as_deref()
        .map(|d| d.trim().to_ascii_lowercase());
    let explicit_device = match dev_lower.as_deref() {
        Some(ORT_DEVICE) | Some("ort-cpu") => Some(inl_ort::OrtDevice::Cpu),
        Some("ort-cuda") => Some(inl_ort::OrtDevice::Cuda),
        Some(DIRECTML_DEVICE) | Some("dml") => Some(inl_ort::OrtDevice::DirectMl),
        _ => None,
    };
    let quantized_eg2 = inl_ort::is_gemma2_ort_model(&model)
        && is_quantized_dtype_str(args.dtype.as_deref())
        && matches!(dev_lower.as_deref(), None | Some("auto") | Some("cpu"));
    let device = match explicit_device {
        Some(device) => device,
        None if quantized_eg2 => inl_ort::OrtDevice::Cpu,
        None => return Ok(None),
    };
    let precision = inl_ort::OrtPrecision::parse(args.dtype.as_deref())?;
    let modalities = if multimodal {
        args.modalities
            .as_deref()
            .map(inl_core::Modality::parse_list)
            .transpose()?
    } else {
        None
    };
    let options = inl_ort::OrtGemma2Options {
        id: model,
        device,
        precision,
        modalities,
        cache_dir: args.cache_dir.clone(),
        ..inl_ort::OrtGemma2Options::default()
    };
    options.validate()?;
    inl_ort::plan_gemma2_with_availability(
        device,
        precision,
        inl_ort::ProviderAvailability::default(),
    )?;
    Ok(Some(options))
}

#[cfg(feature = "ort")]
fn ort_sparse_options(
    model: String,
    args: &EngineArgs,
) -> Result<Option<inl_ort::OrtSparseOptions>> {
    let device = match args
        .device
        .as_deref()
        .map(|d| d.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some(ORT_DEVICE) | Some("ort-cpu") => inl_ort::OrtDevice::Cpu,
        Some("ort-cuda") => inl_ort::OrtDevice::Cuda,
        Some(DIRECTML_DEVICE) | Some("dml") => inl_ort::OrtDevice::DirectMl,
        _ => return Ok(None),
    };
    let precision = inl_ort::OrtPrecision::parse(args.dtype.as_deref())?;
    inl_ort::plan_with_availability(device, precision, inl_ort::ProviderAvailability::default())?;
    Ok(Some(inl_ort::OrtSparseOptions {
        id: model,
        device,
        precision,
        cache_dir: args.cache_dir.clone(),
        ..inl_ort::OrtSparseOptions::default()
    }))
}

fn ane_by_default(kind: EngineKind, model: &str, args: &EngineArgs) -> bool {
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return false;
    }
    if !matches!(args.device.as_deref(), None | Some("auto"))
        || !matches!(args.dtype.as_deref(), None | Some("auto" | "f16"))
    {
        return false;
    }
    inl_ane::known_package(model).is_some_and(|package| {
        package.default_on_apple
            && match kind {
                EngineKind::Dense => !package.family.is_sparse(),
                EngineKind::Sparse => package.family.is_sparse(),
                EngineKind::Multimodal | EngineKind::Late | EngineKind::Transcribe => false,
            }
    })
}

pub fn effective_device(kind: EngineKind, args: &EngineArgs) -> Option<String> {
    if ane_by_default(kind, &args.model_or_default(kind), args) {
        Some(ANE_DEVICE.to_string())
    } else {
        args.device.clone()
    }
}

fn build_ane(kind: EngineKind, model: String, args: &EngineArgs) -> Result<Engine> {
    if !matches!(
        kind,
        EngineKind::Dense | EngineKind::Sparse | EngineKind::Multimodal
    ) {
        return Err(InlError::Config(format!(
            "--device {ANE_DEVICE} serves dense, sparse and multimodal (text and image) embeddings only, not {}",
            kind.as_str()
        )));
    }
    if !matches!(args.dtype.as_deref(), None | Some("auto" | "f16")) {
        return Err(InlError::Config(format!(
            "--device {ANE_DEVICE} runs fp16 graphs: --dtype must be auto or f16"
        )));
    }
    #[cfg(target_os = "macos")]
    {
        if kind == EngineKind::Multimodal {
            let options = inl_ane::AneMultimodalOptions {
                id: model,
                cache_dir: args.cache_dir.clone(),
                modalities: args
                    .modalities
                    .as_deref()
                    .map(inl_core::Modality::parse_list)
                    .transpose()?,
                audio_package: args.audio_package.clone(),
                ..inl_ane::AneMultimodalOptions::default()
            };
            return Ok(Engine::multimodal(Arc::new(
                inl_ane::AneMultimodalEmbedder::new(options)?,
            )));
        }
        let options = inl_ane::AneOptions {
            id: model,
            cache_dir: args.cache_dir.clone(),
            ..inl_ane::AneOptions::default()
        };
        Ok(match kind {
            EngineKind::Sparse => {
                Engine::sparse(Arc::new(inl_ane::AneSparseEncoder::new(options)?))
            }
            _ => Engine::dense(Arc::new(inl_ane::AneEmbedder::new(options)?)),
        })
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = model;
        Err(InlError::Config(format!(
            "--device {ANE_DEVICE} needs an Apple silicon Mac"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kind_of_config(config: &str) -> EngineKind {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), config).unwrap();
        detect_kind(&EngineArgs {
            model: Some(dir.path().display().to_string()),
            ..EngineArgs::default()
        })
        .unwrap()
    }

    #[test]
    fn the_model_config_decides_between_sparse_late_and_dense() {
        assert_eq!(
            kind_of_config(r#"{"model_type":"modernbert"}"#),
            EngineKind::Sparse
        );
        assert_eq!(
            kind_of_config(r#"{"model_type":"qwen3"}"#),
            EngineKind::Dense
        );
        assert_eq!(
            kind_of_config(r#"{"model_type":"qwen3_5"}"#),
            EngineKind::Late
        );
        assert_eq!(
            kind_of_config(r#"{"model_type":"embedding_gemma2"}"#),
            EngineKind::Dense
        );
        assert_eq!(
            kind_of_config(r#"{"model_type":"whisper"}"#),
            EngineKind::Transcribe
        );
    }

    #[test]
    fn no_model_is_the_dense_default_without_reading_anything() {
        assert_eq!(
            detect_kind(&EngineArgs::default()).unwrap(),
            EngineKind::Dense
        );
    }

    #[test]
    fn a_model_without_a_config_is_an_error_not_a_guess() {
        let dir = tempfile::tempdir().unwrap();
        let error = detect_kind(&EngineArgs {
            model: Some(dir.path().display().to_string()),
            ..EngineArgs::default()
        })
        .unwrap_err();
        assert!(error.to_string().contains("config.json"), "{error}");
    }

    #[test]
    fn a_neural_engine_package_directory_is_dense_without_a_config() {
        let dir = tempfile::tempdir().unwrap();
        let kind = detect_kind(&EngineArgs {
            model: Some(dir.path().display().to_string()),
            device: Some(ANE_DEVICE.into()),
            ..EngineArgs::default()
        });
        assert_eq!(kind.unwrap(), EngineKind::Dense);
    }

    #[test]
    fn a_sparse_neural_engine_package_serves_sparse() {
        let kind = detect_kind(&EngineArgs {
            model: Some(DEFAULT_SPARSE_MODEL.into()),
            device: Some(ANE_DEVICE.into()),
            ..EngineArgs::default()
        });
        assert_eq!(kind.unwrap(), EngineKind::Sparse);
    }

    fn ane(kind: EngineKind, dtype: Option<&str>) -> Result<Engine> {
        build(
            kind,
            &EngineArgs {
                device: Some("ane".into()),
                dtype: dtype.map(str::to_string),
                ..EngineArgs::default()
            },
        )
    }

    #[test]
    fn the_neural_engine_runs_its_fp16_graphs_and_nothing_else() {
        for kind in [
            EngineKind::Dense,
            EngineKind::Sparse,
            EngineKind::Multimodal,
        ] {
            let error = ane(kind, Some("f32")).err().unwrap();
            assert!(error.to_string().contains("f16"), "{kind:?}: {error}");
        }
        let error = ane(EngineKind::Late, None).err().unwrap();
        assert!(
            error.to_string().contains("dense, sparse and multimodal"),
            "{error}"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn the_neural_engine_serves_multimodal_text_and_images() {
        let engine = ane(EngineKind::Multimodal, None).unwrap();
        assert_eq!(engine.kind(), EngineKind::Multimodal);
        let towers = |names: &[&str]| {
            build(
                EngineKind::Multimodal,
                &EngineArgs {
                    device: Some("ane".into()),
                    modalities: Some(names.iter().map(|n| n.to_string()).collect()),
                    ..EngineArgs::default()
                },
            )
        };
        assert!(towers(&["text", "image"]).is_ok());
        assert!(towers(&["text", "image", "video"]).is_ok());
        assert!(towers(&["text", "video"]).is_ok());
        assert!(towers(&["text"]).is_ok());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn the_neural_engine_serves_audio_by_default_from_the_pinned_package() {
        for modalities in [None, Some(vec!["text".to_string(), "audio".to_string()])] {
            let engine = build(
                EngineKind::Multimodal,
                &EngineArgs {
                    device: Some("ane".into()),
                    modalities,
                    ..EngineArgs::default()
                },
            )
            .unwrap();
            assert_eq!(engine.kind(), EngineKind::Multimodal);
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn the_neural_engine_serves_audio_from_an_audio_package_directory() {
        let engine = build(
            EngineKind::Multimodal,
            &EngineArgs {
                device: Some("ane".into()),
                audio_package: Some("/a/package/directory".into()),
                modalities: Some(vec!["text".into(), "audio".into()]),
                ..EngineArgs::default()
            },
        )
        .unwrap();
        assert_eq!(engine.kind(), EngineKind::Multimodal);
    }

    #[test]
    fn an_audio_package_is_for_the_neural_engine_only() {
        for device in [None, Some("metal"), Some("cpu")] {
            let error = build(
                EngineKind::Multimodal,
                &EngineArgs {
                    device: device.map(str::to_string),
                    audio_package: Some("/a/package/directory".into()),
                    ..EngineArgs::default()
                },
            )
            .err()
            .unwrap()
            .to_string();
            assert!(error.contains("audio package"), "{device:?}: {error}");
            assert!(error.contains("--device ane"), "{device:?}: {error}");
        }
    }

    fn device(
        kind: EngineKind,
        model: Option<&str>,
        device: Option<&str>,
        dtype: Option<&str>,
    ) -> Option<String> {
        effective_device(
            kind,
            &EngineArgs {
                model: model.map(str::to_string),
                device: device.map(str::to_string),
                dtype: dtype.map(str::to_string),
                ..EngineArgs::default()
            },
        )
    }

    #[test]
    fn apple_silicon_serves_the_default_models_on_the_neural_engine_unless_told_otherwise() {
        let on_apple = cfg!(all(target_os = "macos", target_arch = "aarch64"));
        let ane = on_apple.then(|| ANE_DEVICE.to_string());
        assert_eq!(device(EngineKind::Dense, None, None, None), ane);
        let passed_through =
            |device: Option<&str>| (!on_apple).then(|| device.map(str::to_string)).flatten();
        assert_eq!(
            device(EngineKind::Sparse, None, Some("auto"), None),
            ane.clone().or_else(|| passed_through(Some("auto")))
        );
        assert_eq!(device(EngineKind::Sparse, None, None, Some("f16")), ane);
        assert_eq!(
            device(EngineKind::Dense, None, Some("metal"), None).as_deref(),
            Some("metal")
        );
        assert_eq!(device(EngineKind::Dense, None, None, Some("f32")), None);
        assert_eq!(
            device(
                EngineKind::Dense,
                Some("google/embeddinggemma-2"),
                None,
                None
            ),
            None
        );
        assert_eq!(device(EngineKind::Multimodal, None, None, None), None);
        assert_eq!(
            device(EngineKind::Dense, Some(DEFAULT_SPARSE_MODEL), None, None),
            None
        );
        assert_eq!(
            device(EngineKind::Sparse, Some(DEFAULT_DENSE_MODEL), None, None),
            None
        );
    }

    #[cfg(feature = "ort")]
    #[test]
    fn ort_and_directml_route_sparse_engine_options() {
        let ort_opts = ort_sparse_options(
            DEFAULT_SPARSE_MODEL.to_string(),
            &EngineArgs {
                device: Some("ort".into()),
                ..EngineArgs::default()
            },
        )
        .unwrap()
        .expect("ort should route to OrtSparseOptions");
        assert_eq!(ort_opts.device, inl_ort::OrtDevice::Cpu);
        assert_eq!(ort_opts.precision, inl_ort::OrtPrecision::Auto);

        let dml_opts = ort_sparse_options(
            DEFAULT_SPARSE_MODEL.to_string(),
            &EngineArgs {
                device: Some("DirectML".into()),
                dtype: Some("f16".into()),
                ..EngineArgs::default()
            },
        )
        .unwrap()
        .expect("directml should route to OrtSparseOptions");
        assert_eq!(dml_opts.device, inl_ort::OrtDevice::DirectMl);
        assert_eq!(dml_opts.precision, inl_ort::OrtPrecision::Fp16);

        let int8_opts = ort_sparse_options(
            DEFAULT_SPARSE_MODEL.to_string(),
            &EngineArgs {
                device: Some("ort".into()),
                dtype: Some("int8".into()),
                ..EngineArgs::default()
            },
        )
        .unwrap()
        .expect("ort int8 should route to OrtSparseOptions");
        assert_eq!(int8_opts.device, inl_ort::OrtDevice::Cpu);
        assert_eq!(int8_opts.precision, inl_ort::OrtPrecision::Int8);

        assert!(ort_sparse_options(
            DEFAULT_SPARSE_MODEL.to_string(),
            &EngineArgs {
                device: Some("directml".into()),
                dtype: Some("bf16".into()),
                ..EngineArgs::default()
            },
        )
        .is_err());

        assert!(ort_sparse_options(
            DEFAULT_SPARSE_MODEL.to_string(),
            &EngineArgs {
                device: Some("cpu".into()),
                ..EngineArgs::default()
            },
        )
        .unwrap()
        .is_none());
    }

    #[cfg(feature = "ort")]
    #[test]
    fn build_sparse_with_ort_and_directml_constructs_sparse_engine() {
        for dev in ["ort", "directml"] {
            assert_eq!(
                device(EngineKind::Sparse, None, Some(dev), None).as_deref(),
                Some(dev)
            );
            let engine = build(
                EngineKind::Sparse,
                &EngineArgs {
                    device: Some(dev.into()),
                    ..EngineArgs::default()
                },
            )
            .unwrap();
            assert_eq!(engine.kind(), EngineKind::Sparse);
        }
    }

    #[cfg(feature = "ort")]
    #[test]
    fn ort_and_quantized_dtypes_route_gemma2_dense_and_multimodal() {
        let q4_dense = ort_gemma2_options(
            "google/embeddinggemma-2".into(),
            &EngineArgs {
                dtype: Some("q4".into()),
                ..EngineArgs::default()
            },
            false,
        )
        .unwrap()
        .expect("q4 on EG2 routes to ORT");
        assert_eq!(q4_dense.device, inl_ort::OrtDevice::Cpu);
        assert_eq!(q4_dense.precision, inl_ort::OrtPrecision::Q4);

        let int8_mm = ort_gemma2_options(
            "google/embeddinggemma-2".into(),
            &EngineArgs {
                device: Some("ort".into()),
                dtype: Some("int8".into()),
                ..EngineArgs::default()
            },
            true,
        )
        .unwrap()
        .expect("ort int8 multimodal routes to ORT");
        assert_eq!(int8_mm.device, inl_ort::OrtDevice::Cpu);
        assert_eq!(int8_mm.precision, inl_ort::OrtPrecision::Int8);

        let engine = build(
            EngineKind::Multimodal,
            &EngineArgs {
                model: Some("google/embeddinggemma-2".into()),
                device: Some("ort".into()),
                dtype: Some("q4".into()),
                ..EngineArgs::default()
            },
        )
        .unwrap();
        assert_eq!(engine.kind(), EngineKind::Multimodal);
    }

    #[test]
    fn default_prefixes_returns_canonical_retrieval_prompts_per_model() {
        assert_eq!(
            default_prefixes(EngineKind::Dense, "google/embeddinggemma-2"),
            (
                Some("task: search result | query: ".to_string()),
                Some("title: none | text: ".to_string()),
            )
        );
        assert_eq!(
            default_prefixes(EngineKind::Multimodal, "google/embeddinggemma-2"),
            (
                Some("task: search result | query: ".to_string()),
                Some("title: none | text: ".to_string()),
            )
        );
        assert_eq!(
            default_prefixes(EngineKind::Dense, "Qwen/Qwen3-Embedding-0.6B"),
            (
                Some(
                    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
                        .to_string()
                ),
                None,
            )
        );
        assert_eq!(
            default_prefixes(EngineKind::Sparse, DEFAULT_SPARSE_MODEL),
            (Some("[Q] ".to_string()), Some("[D] ".to_string()))
        );
        assert_eq!(
            default_prefixes(EngineKind::Dense, "custom/unknown-model"),
            (None, None)
        );
        assert_eq!(
            default_prefixes(EngineKind::Late, DEFAULT_LATE_MODEL),
            (None, None)
        );
        assert_eq!(
            default_prefixes(EngineKind::Transcribe, "openai/whisper-base"),
            (None, None)
        );
    }
}
