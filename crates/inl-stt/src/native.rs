use crate::audio::{
    decode_audio, duration_seconds, is_silent, MelSpectrogram, CHUNK_SAMPLES, N_FRAMES, SAMPLE_RATE,
};
use crate::config::{
    argmax, filter_special_tokens, has_repetition_loop, softmax_prob, trim_repetition_tail,
    GenerationConfig, SpecialTokens, WhisperConfig,
};
use crate::whisper::WhisperModel;
use async_trait::async_trait;
use candle_core::safetensors::MmapedSafetensors;
use candle_core::{DType, Device, Shape, Tensor};
use candle_nn::var_builder::SimpleBackend;
use candle_nn::{Init, VarBuilder};
use inl_core::attention::AttentionRequest;
use inl_core::device::{
    cuda_prefers_bf16, device_label, dtype_name, model_cache_dir, resolve_device, DeviceSpec,
    DtypeSpec, LoadSlot,
};
use inl_core::hub::ModelSource;
use inl_core::{
    EngineInfo, InlError, Modality, Result, TranscribeEngine, TranscribeOutput, TranscribeRequest,
    TranscribeSegment,
};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tokenizers::Tokenizer;

pub const WHISPER_SMALL_MODEL: &str = "openai/whisper-small";
pub const WHISPER_BASE_MODEL: &str = "openai/whisper-base";
pub const WHISPER_TINY_MODEL: &str = "openai/whisper-tiny";
pub const DEFAULT_STT_MODEL: &str = WHISPER_SMALL_MODEL;
pub const DEFAULT_MAX_TOKENS_PER_CHUNK: usize = 224;
pub const DEFAULT_NO_SPEECH_THRESHOLD: f32 = 0.85;

struct StagedSafetensorsBackend {
    inner: MmapedSafetensors,
}

impl SimpleBackend for StagedSafetensorsBackend {
    fn get(
        &self,
        s: Shape,
        name: &str,
        _h: Init,
        dtype: DType,
        dev: &Device,
    ) -> candle_core::Result<Tensor> {
        let tensor = self.get_unchecked(name, dtype, dev)?;
        if tensor.shape() != &s {
            candle_core::bail!(
                "shape mismatch for {name}: expected {s:?}, got {:?}",
                tensor.shape()
            );
        }
        Ok(tensor)
    }

    fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> candle_core::Result<Tensor> {
        let cpu = self.inner.load(name, &Device::Cpu)?;
        let cast = if cpu.dtype() != dtype {
            cpu.to_dtype(dtype)?
        } else {
            cpu
        };
        cast.to_device(dev)
    }

    fn contains_tensor(&self, name: &str) -> bool {
        self.inner.get(name).is_ok()
    }
}

fn build_suppress_mask(
    special: &SpecialTokens,
    vocab_size: usize,
    is_first_step: bool,
    device: &Device,
) -> Result<Tensor> {
    let mut mask = vec![0.0f32; vocab_size];
    special.suppress_logits(&mut mask, is_first_step);
    Tensor::from_vec(mask, (1, vocab_size), device)
        .map_err(|e| InlError::Inference(format!("whisper suppress mask: {e}")))
}

#[derive(Debug, Clone)]
pub struct SttOptions {
    pub id: String,
    pub device: DeviceSpec,
    pub dtype: Option<DtypeSpec>,
    pub attention: AttentionRequest,
    pub cache_dir: Option<PathBuf>,
    pub default_language: Option<String>,
    pub max_tokens_per_chunk: usize,
    pub no_speech_threshold: f32,
}

impl Default for SttOptions {
    fn default() -> Self {
        Self {
            id: DEFAULT_STT_MODEL.to_string(),
            device: DeviceSpec::Auto,
            dtype: None,
            attention: AttentionRequest::Auto,
            cache_dir: None,
            default_language: None,
            max_tokens_per_chunk: DEFAULT_MAX_TOKENS_PER_CHUNK,
            no_speech_threshold: DEFAULT_NO_SPEECH_THRESHOLD,
        }
    }
}

impl SttOptions {
    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = id.into();
        self
    }

    pub fn with_device(mut self, device: DeviceSpec) -> Self {
        self.device = device;
        self
    }

    pub fn with_dtype(mut self, dtype: Option<DtypeSpec>) -> Self {
        self.dtype = dtype;
        self
    }

    pub fn with_attention(mut self, attention: AttentionRequest) -> Self {
        self.attention = attention;
        self
    }

    pub fn with_cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(dir.into());
        self
    }

    pub fn validate(&self) -> Result<()> {
        if self.id.trim().is_empty() {
            return Err(InlError::Config(
                "stt model id must not be empty".to_string(),
            ));
        }
        if self.max_tokens_per_chunk == 0 {
            return Err(InlError::Config(
                "max_tokens_per_chunk must be greater than 0".to_string(),
            ));
        }
        Ok(())
    }
}

struct LoadedWhisper {
    model: Mutex<WhisperModel>,
    mel: MelSpectrogram,
    tokenizer: Tokenizer,
    special: SpecialTokens,
    suppress_mask: Tensor,
    begin_suppress_mask: Tensor,
    device: Device,
    dtype: DType,
    info: EngineInfo,
}

pub struct WhisperTranscriber {
    options: SttOptions,
    inner: LoadSlot<Arc<LoadedWhisper>>,
}

impl WhisperTranscriber {
    pub fn new(options: SttOptions) -> Result<Self> {
        options.validate()?;
        Ok(Self {
            options,
            inner: LoadSlot::new(),
        })
    }

    async fn loaded(&self) -> Result<Arc<LoadedWhisper>> {
        self.inner
            .get_or_load(|| async {
                let options = self.options.clone();
                tokio::task::spawn_blocking(move || load_native(&options))
                    .await
                    .map_err(|error| InlError::Inference(format!("stt load join failed: {error}")))?
                    .map(Arc::new)
            })
            .await
    }

    pub async fn transcribe_audio(&self, request: TranscribeRequest) -> Result<TranscribeOutput> {
        let loaded = self.loaded().await?;
        let options = self.options.clone();
        tokio::task::spawn_blocking(move || run_transcription(&loaded, &options, &request))
            .await
            .map_err(|error| InlError::Inference(format!("stt transcribe join failed: {error}")))?
    }
}

fn default_dtype_for_device(device: &Device) -> DType {
    if device.is_metal() {
        DType::F16
    } else if device.is_cuda() {
        if cuda_prefers_bf16(device) {
            DType::BF16
        } else {
            DType::F16
        }
    } else {
        DType::F32
    }
}

fn load_native(options: &SttOptions) -> Result<LoadedWhisper> {
    let device = resolve_device(options.device)?;
    let dtype = options
        .dtype
        .map(DtypeSpec::to_candle)
        .unwrap_or_else(|| default_dtype_for_device(&device));
    let cache = model_cache_dir(options.cache_dir.as_deref());
    let source = ModelSource::resolve(&options.id, cache)?;

    let cfg_bytes = std::fs::read(source.fetch("config.json")?)?;
    let cfg = WhisperConfig::parse(&cfg_bytes)?;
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
        .map_err(|error| InlError::Inference(format!("whisper tokenizer load failed: {error}")))?;
    let special = SpecialTokens::resolve(&cfg, gen_cfg.as_ref(), &tokenizer);

    let weights = source.weight_files()?;
    let vocab_size = cfg.vocab_size;
    let max_length = cfg.max_target_positions;
    let vb = if !device.is_cpu() && dtype != DType::F32 {
        // SAFETY: memory-mapped safetensors files are immutable inside the model cache.
        let mmap = unsafe {
            MmapedSafetensors::multi(&weights)
                .map_err(|e| InlError::Inference(format!("whisper weights mmap: {e}")))?
        };
        VarBuilder::from_backend(
            Box::new(StagedSafetensorsBackend { inner: mmap }),
            dtype,
            device.clone(),
        )
    } else {
        // SAFETY: memory-mapped safetensors files are immutable inside the model cache.
        unsafe {
            VarBuilder::from_mmaped_safetensors(&weights, dtype, &device)
                .map_err(|e| InlError::Inference(format!("whisper weights load: {e}")))?
        }
    };
    let model = WhisperModel::load(cfg, options.attention, vb)?;
    let suppress_mask = build_suppress_mask(&special, vocab_size, false, &device)?;
    let begin_suppress_mask = build_suppress_mask(&special, vocab_size, true, &device)?;
    let _ = device.synchronize();

    let info = EngineInfo {
        model_id: options.id.clone(),
        dimension: 0,
        dtype: dtype_name(dtype).to_string(),
        device: device_label(&device),
        attention: model.attention_label.to_string(),
        max_length,
        modalities: vec![Modality::Audio],
    };

    Ok(LoadedWhisper {
        model: Mutex::new(model),
        mel,
        tokenizer,
        special,
        suppress_mask,
        begin_suppress_mask,
        device,
        dtype,
        info,
    })
}

fn run_transcription(
    loaded: &LoadedWhisper,
    options: &SttOptions,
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

    let model = loaded
        .model
        .lock()
        .map_err(|error| InlError::Inference(format!("whisper lock poisoned: {error}")))?;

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
        let mel_tensor =
            Tensor::from_vec(mel_vec, (1, loaded.mel.n_mels(), N_FRAMES), &loaded.device)
                .and_then(|t| t.to_dtype(loaded.dtype))
                .map_err(|e| InlError::Inference(format!("whisper mel tensor: {e}")))?;
        let enc_hidden = model
            .encode(&mel_tensor)
            .map_err(|e| InlError::Inference(format!("whisper encode: {e}")))?;
        let mut cache = model
            .init_decoder_cache(&enc_hidden)
            .map_err(|e| InlError::Inference(format!("whisper decoder cache: {e}")))?;

        let mut sot_cached = false;
        let lang_token = if let Some((_, id)) = &explicit_lang {
            Some(*id)
        } else if let Some(ref lang_code) = detected_language {
            loaded.special.lang_to_id.get(lang_code).copied()
        } else if loaded.special.is_multilingual {
            let sot_tensor = Tensor::from_vec(vec![loaded.special.sot], (1, 1), &loaded.device)
                .map_err(|e| InlError::Inference(format!("whisper sot tensor: {e}")))?;
            let sot_logits = model
                .decode_step(&sot_tensor, &mut cache)
                .map_err(|e| InlError::Inference(format!("whisper lang detect: {e}")))?;
            if let Some(ns_id) = loaded.special.no_speech {
                if softmax_prob(&sot_logits, ns_id as usize) > options.no_speech_threshold {
                    continue;
                }
            }
            let detected = loaded.special.detect_language_from_logits(&sot_logits);
            sot_cached = true;
            if let Some((code, id)) = detected {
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
        let feed_prompt = if sot_cached && prompt.len() > 1 {
            prompt[1..].to_vec()
        } else {
            if sot_cached {
                cache.reset_self();
            }
            prompt
        };
        let feed_len = feed_prompt.len();
        let prompt_tensor = Tensor::from_vec(feed_prompt, (1, feed_len), &loaded.device)
            .map_err(|e| InlError::Inference(format!("whisper prompt tensor: {e}")))?;

        let check_no_speech_after_prefill =
            (explicit_lang.is_some() || !loaded.special.is_multilingual)
                && loaded.special.no_speech.is_some();

        let first_token = if check_no_speech_after_prefill {
            let mut logits = model
                .decode_step(&prompt_tensor, &mut cache)
                .map_err(|e| InlError::Inference(format!("whisper prefill: {e}")))?;
            if let Some(ns_id) = loaded.special.no_speech {
                if softmax_prob(&logits, ns_id as usize) > options.no_speech_threshold {
                    continue;
                }
            }
            loaded.special.suppress_logits(&mut logits, true);
            argmax(&logits)
        } else {
            model
                .decode_step_argmax(&prompt_tensor, &mut cache, &loaded.begin_suppress_mask)
                .map_err(|e| InlError::Inference(format!("whisper prefill: {e}")))?
        };

        let max_new = options
            .max_tokens_per_chunk
            .min(model.config.max_target_positions.saturating_sub(prompt_len));
        let mut generated = Vec::with_capacity(max_new.min(128));
        let mut next_token = first_token;

        for step in 0..max_new {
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
            let next_tensor = Tensor::from_vec(vec![next_token], (1, 1), &loaded.device)
                .map_err(|e| InlError::Inference(format!("whisper token tensor: {e}")))?;
            next_token = model
                .decode_step_argmax(&next_tensor, &mut cache, &loaded.suppress_mask)
                .map_err(|e| InlError::Inference(format!("whisper decode step: {e}")))?;
        }

        let clean_ids = filter_special_tokens(&generated, &loaded.special);
        let text = loaded
            .tokenizer
            .decode(&clean_ids, true)
            .map_err(|error| InlError::Inference(format!("whisper decode failed: {error}")))?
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
impl TranscribeEngine for WhisperTranscriber {
    async fn load(&self) -> Result<EngineInfo> {
        Ok(self.loaded().await?.info.clone())
    }

    async fn transcribe(&self, request: TranscribeRequest) -> Result<TranscribeOutput> {
        self.transcribe_audio(request).await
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
    fn options_validate_rejects_empty_id_and_zero_tokens() {
        assert!(SttOptions::default().validate().is_ok());
        assert!(SttOptions::default().with_id(" ").validate().is_err());
        let mut bad = SttOptions::default();
        bad.max_tokens_per_chunk = 0;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn default_dtype_picks_f32_on_cpu() {
        assert_eq!(default_dtype_for_device(&Device::Cpu), DType::F32);
    }
}
