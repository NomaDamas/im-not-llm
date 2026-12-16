use crate::audio::{self, AudioConfig, AudioFeatures, AudioTower};
use crate::preprocess::{self, PreprocessedImage};
use crate::video;
use crate::vision::{AttentionImpl, VisionBatch, VisionConfig, VisionTower};
use async_trait::async_trait;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use inl_core::attention::AttentionRequest;
use inl_core::deadline::BatchDeadline;
use inl_core::device::{
    device_label, dtype_name, model_cache_dir, resolve_device, DeviceSpec, DtypeSpec, LoadSlot,
};
use inl_core::engine::{EngineInfo, Modality, MultimodalEngine, MultimodalInput};
use inl_core::hub::ModelSource;
use inl_core::{InlError, Result};
use parking_lot::Mutex;
use std::path::PathBuf;
use std::sync::Arc;
use tokenizers::Tokenizer;

const DEFAULT_MAX_LENGTH: usize = 8192;
const DEFAULT_MAX_SOFT_TOKENS: usize = 280;
const DEFAULT_VIDEO_MAX_SOFT_TOKENS: usize = 140;
const DEFAULT_BATCH_SIZE: usize = 8;
const DEFAULT_MAX_BATCH_TOKENS: usize = 8192;
const DEFAULT_TIMEOUT_SECONDS: u64 = 120;

const MATRYOSHKA_DIMS: [usize; 4] = [128, 256, 512, 768];

const FULL_DIM: usize = 768;

#[derive(Debug, Clone, PartialEq)]
pub struct MultimodalOptions {
    pub id: String,
    pub device: DeviceSpec,
    pub dtype: Option<DtypeSpec>,
    pub attention: AttentionRequest,
    pub vision_attention_tile: Option<usize>,
    pub max_length: usize,
    pub max_soft_tokens: usize,
    pub video_max_soft_tokens: usize,
    pub video_fps: f64,
    pub modalities: Option<Vec<Modality>>,
    pub output_dim: Option<usize>,
    pub batch_size: usize,
    pub max_batch_tokens: usize,
    pub timeout_seconds: u64,
    pub cache_dir: Option<PathBuf>,
}

impl Default for MultimodalOptions {
    fn default() -> Self {
        Self {
            id: "google/embeddinggemma-2".to_string(),
            device: DeviceSpec::Auto,
            dtype: None,
            attention: AttentionRequest::Auto,
            vision_attention_tile: None,
            max_length: DEFAULT_MAX_LENGTH,
            max_soft_tokens: DEFAULT_MAX_SOFT_TOKENS,
            video_max_soft_tokens: DEFAULT_VIDEO_MAX_SOFT_TOKENS,
            video_fps: video::DEFAULT_FPS,
            modalities: None,
            output_dim: None,
            batch_size: DEFAULT_BATCH_SIZE,
            max_batch_tokens: DEFAULT_MAX_BATCH_TOKENS,
            timeout_seconds: DEFAULT_TIMEOUT_SECONDS,
            cache_dir: None,
        }
    }
}

impl MultimodalOptions {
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

    pub fn with_vision_attention_tile(mut self, tile: usize) -> Self {
        self.vision_attention_tile = Some(tile);
        self
    }

    pub fn with_max_length(mut self, max_length: usize) -> Self {
        self.max_length = max_length;
        self
    }

    pub fn with_max_soft_tokens(mut self, tokens: usize) -> Self {
        self.max_soft_tokens = tokens;
        self
    }

    pub fn with_video_max_soft_tokens(mut self, tokens: usize) -> Self {
        self.video_max_soft_tokens = tokens;
        self
    }

    pub fn with_video_fps(mut self, fps: f64) -> Self {
        self.video_fps = fps;
        self
    }

    pub fn with_modalities(mut self, modalities: Vec<Modality>) -> Self {
        self.modalities = Some(modalities);
        self
    }

    pub fn with_output_dim(mut self, dim: usize) -> Self {
        self.output_dim = Some(dim);
        self
    }

    pub fn with_cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(dir.into());
        self
    }

    fn validate(&self) -> Result<()> {
        if !preprocess::SUPPORTED_SOFT_TOKENS.contains(&self.max_soft_tokens) {
            return Err(InlError::Config(format!(
                "max_soft_tokens {} is not one of {:?}",
                self.max_soft_tokens,
                preprocess::SUPPORTED_SOFT_TOKENS
            )));
        }
        if !preprocess::SUPPORTED_SOFT_TOKENS.contains(&self.video_max_soft_tokens) {
            return Err(InlError::Config(format!(
                "video_max_soft_tokens {} is not one of {:?}",
                self.video_max_soft_tokens,
                preprocess::SUPPORTED_SOFT_TOKENS
            )));
        }
        if let Some(dim) = self.output_dim {
            if !MATRYOSHKA_DIMS.contains(&dim) {
                return Err(InlError::Config(format!(
                    "output_dim {dim} is not one of {MATRYOSHKA_DIMS:?}"
                )));
            }
        }
        if self.video_fps.is_nan() || self.video_fps <= 0.0 {
            return Err(InlError::Config("video_fps must be positive".to_string()));
        }
        if self.vision_attention_tile == Some(0) {
            return Err(InlError::Config(
                "vision attention tile must be positive".to_string(),
            ));
        }
        Ok(())
    }
}

const IMAGE: usize = 0;
const VIDEO: usize = 1;
const AUDIO: usize = 2;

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
    fn load(config_bytes: &[u8], source: &ModelSource, tokenizer: &Tokenizer) -> Result<Self> {
        let tokenizer_config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(source.fetch("tokenizer_config.json")?)?)?;
        let string = |key: &str| -> Result<String> {
            tokenizer_config
                .get(key)
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .ok_or_else(|| InlError::Inference(format!("tokenizer_config.json has no {key:?}")))
        };
        let ids: serde_json::Value = serde_json::from_slice(config_bytes)?;
        let id = |key: &str| -> Result<u32> {
            ids.get(key)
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

struct Loaded {
    text: inl_text::Gemma2Embedder,
    source: ModelSource,
    vision_config: Option<VisionConfig>,
    audio_config: Option<AudioConfig>,
    vision: Mutex<Option<VisionTower>>,
    audio: Mutex<Option<AudioTower>>,
    tokenizer: Tokenizer,
    tokens: SpecialTokens,
    device: Device,
    dtype: DType,
    options: MultimodalOptions,
    info: EngineInfo,
    text_hidden: usize,
}

impl Loaded {
    fn load(options: &MultimodalOptions) -> Result<Self> {
        options.validate()?;
        let device = resolve_device(options.device)?;
        let dtype = match options.dtype {
            None | Some(DtypeSpec::F32) => DType::F32,
            Some(DtypeSpec::Bf16) => DType::BF16,
            Some(DtypeSpec::F16) => {
                return Err(InlError::Config(
                    "EmbeddingGemma 2 overflows float16 and returns NaN: use dtype f32 or bf16"
                        .to_string(),
                ))
            }
        };
        if dtype == DType::BF16 && device.is_cpu() {
            return Err(InlError::Config(
                "EmbeddingGemma 2 in bf16 needs a GPU: the CPU matmul has no bf16 kernel; \
                 use dtype f32 on the CPU"
                    .to_string(),
            ));
        }
        let cache = model_cache_dir(options.cache_dir.as_deref());
        let source = ModelSource::resolve(&options.id, cache.clone())?;

        let text = inl_text::Gemma2Embedder::from_hf(&inl_text::LoadOptions {
            repo_id: &options.id,
            default_cache_dir: cache,
            device: &device,
            dtype,
            max_length: options.max_length,
            attention: options.attention,
        })?;
        let text_hidden = text.hidden_size();

        let config_bytes = std::fs::read(source.fetch("config.json")?)?;
        let wants = |modality: Modality| {
            options
                .modalities
                .as_ref()
                .is_none_or(|list| list.contains(&modality))
        };
        let audio_config = match (wants(Modality::Audio), AudioConfig::parse(&config_bytes)?) {
            (true, Some(config)) => Some(config),
            (true, None) if options.modalities.is_some() => {
                return Err(InlError::Config(format!(
                    "{} has no audio tower",
                    options.id
                )))
            }
            _ => None,
        };
        let wants_vision = wants(Modality::Image) || wants(Modality::Video);
        let vision_config = if wants_vision {
            Some(VisionConfig::parse(&config_bytes)?)
        } else {
            None
        };
        let vision_attention = match &vision_config {
            Some(config) => Some(AttentionImpl::resolve(
                options.attention,
                &device,
                config.head_dim,
            )?),
            None => None,
        };

        let tokenizer = Tokenizer::from_file(source.fetch("tokenizer.json")?)
            .map_err(|e| InlError::Inference(format!("tokenizer parse failed: {e}")))?;
        let tokens = SpecialTokens::load(&config_bytes, &source, &tokenizer)?;

        let mut modalities = vec![Modality::Text];
        if vision_config.is_some() {
            modalities.extend(
                [Modality::Image, Modality::Video]
                    .into_iter()
                    .filter(|&m| wants(m)),
            );
        }
        if audio_config.is_some() {
            modalities.push(Modality::Audio);
        }
        let info = EngineInfo {
            model_id: options.id.clone(),
            dimension: options.output_dim.unwrap_or(FULL_DIM),
            dtype: dtype_name(dtype).to_string(),
            device: device_label(&device),
            attention: match vision_attention {
                Some(AttentionImpl::MetalSdpa) => "fused",
                Some(AttentionImpl::Tiled) => "tiled",
                None => "eager",
            }
            .to_string(),
            max_length: options.max_length,
            modalities,
        };
        Ok(Self {
            text,
            source,
            vision_config,
            audio_config,
            vision: Mutex::new(None),
            audio: Mutex::new(None),
            tokenizer,
            tokens,
            device,
            dtype,
            options: options.clone(),
            info,
            text_hidden,
        })
    }

    fn is_vision_loaded(&self) -> bool {
        self.vision.lock().is_some()
    }

    fn is_audio_loaded(&self) -> bool {
        self.audio.lock().is_some()
    }

    fn loaded_modalities(&self) -> Vec<Modality> {
        let mut loaded = vec![Modality::Text];
        if self.is_vision_loaded() {
            for modality in [Modality::Image, Modality::Video] {
                if self.info.modalities.contains(&modality) {
                    loaded.push(modality);
                }
            }
        }
        if self.is_audio_loaded() && self.info.modalities.contains(&Modality::Audio) {
            loaded.push(Modality::Audio);
        }
        loaded
    }

    fn unload_media(&self) -> bool {
        let had_vision = self.vision.lock().take().is_some();
        let had_audio = self.audio.lock().take().is_some();
        had_vision || had_audio
    }

    fn build_vision_tower(&self) -> Result<VisionTower> {
        let config = self.vision_config.clone().ok_or_else(|| {
            InlError::InvalidInput("this engine was loaded without image/video support".to_string())
        })?;
        let weights = self.source.weight_files()?;
        // SAFETY: the safetensors files are not modified while the model is loaded.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&weights, self.dtype, &self.device) }
            .map_err(|e| InlError::Inference(format!("vision weight load failed: {e}")))?;
        let mut tower = VisionTower::new(config, self.text_hidden, vb)
            .map_err(|e| InlError::Inference(format!("vision build failed: {e}")))?
            .with_attention(self.options.attention)?;
        if let Some(tile) = self.options.vision_attention_tile {
            tower = tower.with_attention_tile(tile)?;
        }
        Ok(tower)
    }

    fn build_audio_tower(&self) -> Result<AudioTower> {
        let config = self.audio_config.clone().ok_or_else(|| {
            InlError::InvalidInput("this engine was loaded without audio support".to_string())
        })?;
        let weights = self.source.weight_files()?;
        // SAFETY: the safetensors files are not modified while the model is loaded.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&weights, self.dtype, &self.device) }
            .map_err(|e| InlError::Inference(format!("audio weight load failed: {e}")))?;
        AudioTower::new(config, self.text_hidden, vb)
            .map_err(|e| InlError::Inference(format!("audio build failed: {e}")))
    }

    fn decode_media(&self, inputs: &[MultimodalInput]) -> Result<DecodedMedia> {
        let mut decoded = DecodedMedia {
            items: Vec::new(),
            clips: Vec::new(),
            layout: Vec::with_capacity(inputs.len()),
        };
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
            let mut media = InputMedia {
                images: Vec::with_capacity(input.images.len()),
                videos: Vec::with_capacity(input.videos.len()),
                audios: Vec::with_capacity(input.audios.len()),
            };
            let items = &mut decoded.items;
            let budget = self.options.max_soft_tokens;
            for image in &input.images {
                media.images.push(items.len());
                items.push(MediaItem {
                    pre: preprocess::preprocess(&image.bytes, budget)?,
                    budget,
                });
            }
            let budget = self.options.video_max_soft_tokens;
            let max_frames =
                (self.options.max_length / (budget + 2)).clamp(1, video::DEFAULT_MAX_FRAMES);
            for video in &input.videos {
                let frames =
                    video::extract_frames(&video.bytes, self.options.video_fps, max_frames)?;
                if frames.is_empty() {
                    return Err(InlError::InvalidInput(
                        "the video decoded to zero frames".to_string(),
                    ));
                }
                media.videos.push((items.len(), frames.len()));
                for frame in &frames {
                    items.push(MediaItem {
                        pre: preprocess::preprocess_rgb(frame, budget)?,
                        budget,
                    });
                }
            }
            for clip in &input.audios {
                media.audios.push(decoded.clips.len());
                decoded
                    .clips
                    .push(audio::log_mel(&audio::decode(&clip.bytes)?)?);
            }
            decoded.layout.push(media);
        }
        Ok(decoded)
    }

    fn run_vision(
        &self,
        frames: &[&PreprocessedImage],
        output_length: usize,
    ) -> Result<Vec<SoftTokens>> {
        let mut slot = self.vision.lock();
        if slot.is_none() {
            *slot = Some(self.build_vision_tower()?);
        }
        let vision = slot.as_ref().expect("vision tower initialized on demand");
        let batch = frames.len();
        let patches = frames
            .iter()
            .map(|frame| frame.real_patches)
            .max()
            .unwrap_or(0)
            .max(1);
        let row = 3 * preprocess::PATCH_SIZE * preprocess::PATCH_SIZE;
        let mut pixels = Vec::with_capacity(batch * patches * row);
        let mut positions = Vec::with_capacity(batch * patches * 2);
        let mut padding = Vec::with_capacity(batch * patches);
        for frame in frames {
            pixels.extend_from_slice(&frame.pixel_values[..patches * row]);
            positions.extend_from_slice(&frame.position_ids[..patches * 2]);
            padding.extend((0..patches).map(|p| if p < frame.real_patches { 0f32 } else { 1f32 }));
        }
        let pixel_values = infer(
            Tensor::from_vec(pixels, (batch, patches, row), &self.device)
                .and_then(|tensor| tensor.to_dtype(self.dtype)),
        )?;
        let position_ids = infer(Tensor::from_slice(
            &positions,
            (batch, patches, 2),
            &self.device,
        ))?;
        let padding_tensor = infer(Tensor::from_slice(&padding, (batch, patches), &self.device))?;
        let output = infer(vision.forward(VisionBatch {
            pixel_values: &pixel_values,
            position_ids: &position_ids,
            padding: &padding_tensor,
            pool_positions: &positions,
            pool_padding: &padding,
            output_length,
        }))?;
        let soft = infer(vision.embed_vision(&output.hidden))?;
        let flat: Vec<f32> = infer(
            soft.to_dtype(DType::F32)
                .and_then(|tensor| tensor.flatten_all())
                .and_then(|tensor| tensor.to_vec1()),
        )?;
        let mut offset = 0;
        Ok(output
            .tokens_per_row
            .iter()
            .map(|&tokens| {
                let len = tokens * self.text_hidden;
                let rows = flat[offset..offset + len].to_vec();
                offset += len;
                SoftTokens { rows, tokens }
            })
            .collect())
    }

    fn run_audio(&self, clips: &[&AudioFeatures]) -> Result<Vec<SoftTokens>> {
        let mut slot = self.audio.lock();
        if slot.is_none() {
            *slot = Some(self.build_audio_tower()?);
        }
        let tower = slot.as_ref().expect("audio tower initialized on demand");
        let output = infer(tower.forward(clips))?;
        let soft = infer(
            tower
                .embed_audio(&output.hidden)
                .and_then(|tensor| tensor.to_dtype(DType::F32)),
        )?;
        let frames = infer(soft.dim(1))?;
        let flat: Vec<f32> = infer(soft.flatten_all().and_then(|tensor| tensor.to_vec1()))?;
        Ok(output
            .valid
            .iter()
            .enumerate()
            .map(|(row, &tokens)| {
                let start = row * frames * self.text_hidden;
                SoftTokens {
                    rows: flat[start..start + tokens * self.text_hidden].to_vec(),
                    tokens,
                }
            })
            .collect())
    }

    fn prepare_text(
        &self,
        input: &MultimodalInput,
        media: &InputMedia,
        vision: &[SoftTokens],
        audio: &[SoftTokens],
    ) -> Result<PreparedText> {
        let kinds = &self.tokens.kinds;
        let text = match &input.text {
            Some(text) => text.clone(),
            None => [
                (IMAGE, input.images.len()),
                (VIDEO, input.videos.len()),
                (AUDIO, input.audios.len()),
            ]
            .into_iter()
            .flat_map(|(kind, count)| std::iter::repeat_n(kinds[kind].token.as_str(), count))
            .collect::<Vec<_>>()
            .join(" "),
        };

        let images: Vec<&SoftTokens> = media.images.iter().map(|&i| &vision[i]).collect();
        let videos: Vec<&[SoftTokens]> = media
            .videos
            .iter()
            .map(|&(first, frames)| &vision[first..first + frames])
            .collect();
        let audios: Vec<&SoftTokens> = media.audios.iter().map(|&i| &audio[i]).collect();
        let replacements: [Vec<String>; 3] = [
            images
                .iter()
                .map(|soft| kinds[IMAGE].block(soft.tokens))
                .collect(),
            videos
                .iter()
                .map(|frames| {
                    frames
                        .iter()
                        .map(|soft| kinds[VIDEO].block(soft.tokens))
                        .collect()
                })
                .collect(),
            audios
                .iter()
                .map(|soft| kinds[AUDIO].block(soft.tokens))
                .collect(),
        ];
        let expanded = expand(
            &text,
            &[
                (kinds[IMAGE].token.as_str(), replacements[IMAGE].as_slice()),
                (kinds[VIDEO].token.as_str(), replacements[VIDEO].as_slice()),
                (kinds[AUDIO].token.as_str(), replacements[AUDIO].as_slice()),
            ],
        )?;

        let encoding = self
            .tokenizer
            .encode(expanded, true)
            .map_err(|e| InlError::Inference(format!("tokenizer failed: {e}")))?;
        let ids: Vec<u32> = encoding.get_ids().to_vec();
        let seq = ids.len();
        if seq == 0 {
            return Err(InlError::InvalidInput(
                "the input tokenized to nothing".to_string(),
            ));
        }
        if seq > self.options.max_length {
            return Err(InlError::InvalidInput(format!(
                "input is {seq} tokens, over the {}-token context",
                self.options.max_length
            )));
        }

        let ordered: [Vec<&SoftTokens>; 3] = [
            images,
            videos.iter().flat_map(|frames| frames.iter()).collect(),
            audios,
        ];
        let mut rows: [Vec<f32>; 3] = Default::default();
        for (kind, soft) in ordered.iter().enumerate() {
            let tokens: usize = soft.iter().map(|soft| soft.tokens).sum();
            let seen = ids.iter().filter(|&&id| id == kinds[kind].id).count();
            if seen != tokens {
                return Err(InlError::InvalidInput(format!(
                    "text has {seen} {} placeholders but the media produced {tokens} soft tokens",
                    kinds[kind].token
                )));
            }
            rows[kind] = soft
                .iter()
                .flat_map(|soft| soft.rows.iter().copied())
                .collect();
        }
        Ok(PreparedText { ids, rows })
    }

    fn embed_texts(&self, batch: &[PreparedText]) -> Result<Vec<Vec<f32>>> {
        let rows = batch.len();
        let seq = batch.iter().map(|p| p.ids.len()).max().unwrap_or(0);
        let hidden = self.text_hidden;
        let mut ids = Vec::with_capacity(rows * seq);
        for prepared in batch {
            ids.extend_from_slice(&prepared.ids);
            ids.extend(std::iter::repeat_n(0u32, seq - prepared.ids.len()));
        }
        let input_ids = infer(Tensor::from_vec(ids, (rows, seq), &self.device))?;
        let mut embeds: Vec<f32> = infer(
            self.text
                .token_embeddings(&input_ids)
                .and_then(|tensor| tensor.to_dtype(DType::F32))
                .and_then(|tensor| tensor.flatten_all())
                .and_then(|tensor| tensor.to_vec1()),
        )?;

        let placeholder_ids = self.tokens.kinds.each_ref().map(|kind| kind.id);
        for (row, prepared) in batch.iter().enumerate() {
            let mut cursors = [0usize; 3];
            for (pos, &id) in prepared.ids.iter().enumerate() {
                let Some(kind) = placeholder_ids.iter().position(|&p| p == id) else {
                    continue;
                };
                let start = cursors[kind];
                cursors[kind] += hidden;
                let dst = (row * seq + pos) * hidden;
                embeds[dst..dst + hidden]
                    .copy_from_slice(&prepared.rows[kind][start..start + hidden]);
            }
        }

        let embeds = infer(
            Tensor::from_vec(embeds, (rows, seq, hidden), &self.device)
                .and_then(|tensor| tensor.to_dtype(self.dtype)),
        )?;
        let lens: Vec<usize> = batch.iter().map(|p| p.ids.len()).collect();
        let mut embeddings = infer(self.text.embed_from_embeds(&embeds, &lens))?;
        if let Some(dim) = self.options.output_dim {
            for embedding in &mut embeddings {
                truncate_and_normalize(embedding, dim);
            }
        }
        Ok(embeddings)
    }
}

struct MediaItem {
    pre: PreprocessedImage,
    budget: usize,
}

struct DecodedMedia {
    items: Vec<MediaItem>,
    clips: Vec<AudioFeatures>,
    layout: Vec<InputMedia>,
}

struct InputMedia {
    images: Vec<usize>,
    videos: Vec<(usize, usize)>,
    audios: Vec<usize>,
}

struct SoftTokens {
    rows: Vec<f32>,
    tokens: usize,
}

struct PreparedText {
    ids: Vec<u32>,
    rows: [Vec<f32>; 3],
}

fn plan_batches(lengths: &[usize], max_items: usize, max_tokens: usize) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..lengths.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(lengths[i]));
    let mut batches: Vec<Vec<usize>> = Vec::new();
    for index in order {
        match batches.last_mut() {
            Some(batch)
                if batch.len() < max_items
                    && (batch.len() + 1) * lengths[batch[0]] <= max_tokens =>
            {
                batch.push(index)
            }
            _ => batches.push(vec![index]),
        }
    }
    batches
}

fn plan_vision(
    items: &[MediaItem],
    max_items: usize,
    max_tokens: usize,
) -> Vec<(usize, Vec<usize>)> {
    let mut budgets: Vec<usize> = items.iter().map(|item| item.budget).collect();
    budgets.sort_unstable();
    budgets.dedup();
    let mut passes = Vec::new();
    for budget in budgets {
        let members: Vec<usize> = (0..items.len())
            .filter(|&i| items[i].budget == budget)
            .collect();
        let lengths: Vec<usize> = members.iter().map(|&i| items[i].pre.real_patches).collect();
        for batch in plan_batches(&lengths, max_items, max_tokens) {
            passes.push((budget, batch.into_iter().map(|j| members[j]).collect()));
        }
    }
    passes
}

fn expand(text: &str, kinds: &[(&str, &[String])]) -> Result<String> {
    let mut out = String::with_capacity(text.len());
    let mut remaining = text;
    let mut used = vec![0usize; kinds.len()];
    loop {
        let next = kinds
            .iter()
            .enumerate()
            .filter_map(|(kind, (token, _))| remaining.find(token).map(|position| (position, kind)))
            .min();
        let Some((position, kind)) = next else {
            out.push_str(remaining);
            break;
        };
        let (token, replacements) = kinds[kind];
        out.push_str(&remaining[..position]);
        let replacement = replacements.get(used[kind]).ok_or_else(|| {
            InlError::InvalidInput(format!(
                "text has more {token} placeholders than media items ({})",
                replacements.len()
            ))
        })?;
        out.push_str(replacement);
        used[kind] += 1;
        remaining = &remaining[position + token.len()..];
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

fn truncate_and_normalize(vector: &mut Vec<f32>, dim: usize) {
    vector.truncate(dim);
    let norm: f32 = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 0.0 {
        for value in vector.iter_mut() {
            *value /= norm;
        }
    }
}

fn infer<T>(result: candle_core::Result<T>) -> Result<T> {
    result.map_err(|error| InlError::Inference(format!("candle: {error}")))
}

async fn blocking<T, F>(task: F) -> Result<T>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T> + Send + 'static,
{
    tokio::task::spawn_blocking(task)
        .await
        .map_err(|error| InlError::Inference(format!("blocking task failed: {error}")))?
}

pub struct MultimodalEmbedder {
    options: MultimodalOptions,
    slot: LoadSlot<Arc<Loaded>>,
    deadline: BatchDeadline,
}

const WHAT: &str = "multimodal forward pass";

impl MultimodalEmbedder {
    pub fn new(options: MultimodalOptions) -> Self {
        Self {
            options,
            slot: LoadSlot::new(),
            deadline: BatchDeadline::new(),
        }
    }

    pub fn options(&self) -> &MultimodalOptions {
        &self.options
    }

    pub async fn engine_info(&self) -> Result<EngineInfo> {
        Ok(self.ensure_loaded().await?.info.clone())
    }

    pub async fn embed_inputs(&self, inputs: Vec<MultimodalInput>) -> Result<Vec<Vec<f32>>> {
        self.deadline.ensure_healthy(WHAT)?;
        let loaded = self.ensure_loaded().await?;
        let budget = std::time::Duration::from_secs(self.options.timeout_seconds);
        let max_items = self.options.batch_size.max(1);
        let max_tokens = self.options.max_batch_tokens.max(1);
        let mut out = Vec::with_capacity(inputs.len());
        let mut inputs = inputs.into_iter().peekable();
        while inputs.peek().is_some() {
            let chunk: Arc<Vec<MultimodalInput>> =
                Arc::new(inputs.by_ref().take(max_items).collect());

            let DecodedMedia {
                items,
                clips,
                layout,
            } = {
                let (loaded, chunk) = (loaded.clone(), chunk.clone());
                blocking(move || loaded.decode_media(&chunk)).await?
            };
            let items = Arc::new(items);
            let mut soft: Vec<Option<SoftTokens>> = (0..items.len()).map(|_| None).collect();
            for (output_length, members) in plan_vision(&items, max_items, max_tokens) {
                let (loaded, items, pass) = (loaded.clone(), items.clone(), members.clone());
                let outputs = self
                    .deadline
                    .run(WHAT, budget, move || {
                        let frames: Vec<&PreprocessedImage> =
                            pass.iter().map(|&i| &items[i].pre).collect();
                        loaded.run_vision(&frames, output_length)
                    })
                    .await?;
                for (index, output) in members.into_iter().zip(outputs) {
                    soft[index] = Some(output);
                }
            }
            drop(items);
            let soft: Vec<SoftTokens> = soft
                .into_iter()
                .map(|output| output.expect("every media item is in one vision pass"))
                .collect();

            let clips = Arc::new(clips);
            let lengths: Vec<usize> = clips.iter().map(AudioFeatures::tokens).collect();
            let mut heard: Vec<Option<SoftTokens>> = (0..clips.len()).map(|_| None).collect();
            for members in plan_batches(&lengths, max_items, max_tokens) {
                let (loaded, clips, pass) = (loaded.clone(), clips.clone(), members.clone());
                let outputs = self
                    .deadline
                    .run(WHAT, budget, move || {
                        let pass: Vec<&AudioFeatures> = pass.iter().map(|&i| &clips[i]).collect();
                        loaded.run_audio(&pass)
                    })
                    .await?;
                for (index, output) in members.into_iter().zip(outputs) {
                    heard[index] = Some(output);
                }
            }
            drop(clips);
            let heard: Vec<SoftTokens> = heard
                .into_iter()
                .map(|output| output.expect("every clip is in one audio pass"))
                .collect();
            let prepared = {
                let (loaded, chunk) = (loaded.clone(), chunk.clone());
                blocking(move || {
                    chunk
                        .iter()
                        .zip(&layout)
                        .map(|(input, media)| loaded.prepare_text(input, media, &soft, &heard))
                        .collect::<Result<Vec<_>>>()
                })
                .await?
            };
            let lengths: Vec<usize> = prepared.iter().map(|p| p.ids.len()).collect();
            let mut prepared: Vec<Option<PreparedText>> = prepared.into_iter().map(Some).collect();
            let mut embeddings: Vec<Option<Vec<f32>>> = (0..lengths.len()).map(|_| None).collect();
            for members in plan_batches(&lengths, max_items, max_tokens) {
                let batch: Vec<PreparedText> = members
                    .iter()
                    .map(|&i| prepared[i].take().expect("each input is in one text pass"))
                    .collect();
                let loaded = loaded.clone();
                let outputs = self
                    .deadline
                    .run(WHAT, budget, move || loaded.embed_texts(&batch))
                    .await?;
                for (index, output) in members.into_iter().zip(outputs) {
                    embeddings[index] = Some(output);
                }
            }
            out.extend(
                embeddings
                    .into_iter()
                    .map(|output| output.expect("every input is embedded")),
            );
        }
        Ok(out)
    }

    pub fn is_vision_loaded(&self) -> bool {
        self.slot
            .try_get()
            .is_some_and(|loaded| loaded.is_vision_loaded())
    }

    pub fn is_audio_loaded(&self) -> bool {
        self.slot
            .try_get()
            .is_some_and(|loaded| loaded.is_audio_loaded())
    }

    pub fn loaded_modalities(&self) -> Vec<Modality> {
        self.slot
            .try_get()
            .map(|loaded| loaded.loaded_modalities())
            .unwrap_or_default()
    }

    pub async fn unload_media(&self) -> bool {
        let Some(loaded) = self.slot.try_get() else {
            return false;
        };
        tokio::task::spawn_blocking(move || loaded.unload_media())
            .await
            .unwrap_or(false)
    }

    async fn ensure_loaded(&self) -> Result<Arc<Loaded>> {
        self.slot
            .get_or_load(|| {
                let options = self.options.clone();
                async move {
                    let loaded = tokio::task::spawn_blocking(move || Loaded::load(&options))
                        .await
                        .map_err(|e| {
                            InlError::Inference(format!("model load task failed: {e}"))
                        })??;
                    Ok(Arc::new(loaded))
                }
            })
            .await
    }
}

#[async_trait]
impl MultimodalEngine for MultimodalEmbedder {
    async fn load(&self) -> Result<EngineInfo> {
        self.engine_info().await
    }

    async fn embed(&self, inputs: Vec<MultimodalInput>) -> Result<Vec<Vec<f32>>> {
        self.embed_inputs(inputs).await
    }

    async fn unload(&self) -> bool {
        self.slot.unload().await
    }

    fn is_loaded(&self) -> bool {
        self.slot.is_loaded()
    }

    fn loaded_modalities(&self) -> Vec<Modality> {
        MultimodalEmbedder::loaded_modalities(self)
    }

    async fn unload_media(&self) -> bool {
        MultimodalEmbedder::unload_media(self).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matryoshka_validation_rejects_unknown_dims() {
        let options = MultimodalOptions {
            output_dim: Some(100),
            ..Default::default()
        };
        let error = Loaded::load(&options).err().expect("must fail");
        assert_eq!(error.code(), "config");
    }

    #[test]
    fn f16_is_rejected() {
        let options = MultimodalOptions {
            dtype: Some(DtypeSpec::F16),
            ..Default::default()
        };
        let error = Loaded::load(&options).err().expect("must fail");
        assert!(matches!(error, InlError::Config(_)));
    }

    #[test]
    fn expand_consumes_media_in_order() {
        let images = vec!["I0".to_string(), "I1".to_string()];
        let videos = vec!["V0".to_string()];
        let audios = vec!["A0".to_string()];
        let text = "a <|image|> b <|audio|><|video|> c <|image|>";
        let kinds = [
            ("<|image|>", images.as_slice()),
            ("<|video|>", videos.as_slice()),
            ("<|audio|>", audios.as_slice()),
        ];
        assert_eq!(expand(text, &kinds).unwrap(), "a I0 b A0V0 c I1");
    }

    #[test]
    fn expand_rejects_a_placeholder_media_mismatch() {
        let none: &[String] = &[];
        let one = ["A0".to_string()];
        let error = expand("x <|audio|>", &[("<|image|>", none), ("<|audio|>", none)]).unwrap_err();
        assert_eq!(error.code(), "invalid_input");
        let error = expand("x", &[("<|image|>", none), ("<|audio|>", &one)]).unwrap_err();
        assert_eq!(error.code(), "invalid_input");
    }

    #[test]
    fn truncate_renormalizes() {
        let mut vector = vec![3.0f32, 4.0, 100.0];
        truncate_and_normalize(&mut vector, 2);
        assert_eq!(vector.len(), 2);
        assert!((vector[0] - 0.6).abs() < 1e-6);
        assert!((vector[1] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn batches_respect_the_item_and_padded_token_caps() {
        let batches = plan_batches(&[50, 100, 80, 100, 10], 8, 300);
        assert_eq!(batches, vec![vec![1, 3, 2], vec![0, 4]]);
        let batches = plan_batches(&[1, 1, 1, 1, 1], 2, 1000);
        assert_eq!(batches, vec![vec![0, 1], vec![2, 3], vec![4]]);
    }

    #[test]
    fn an_item_over_the_token_cap_runs_alone() {
        let batches = plan_batches(&[5000, 10, 10], 8, 100);
        assert_eq!(batches, vec![vec![0], vec![1, 2]]);
        assert!(plan_batches(&[], 8, 100).is_empty());
    }

    fn tiny_multimodal_dir() -> tempfile::TempDir {
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../inl-text/tests/fixtures/tiny_embeddinggemma2");
        let dir = tempfile::tempdir().unwrap();
        for name in ["model.safetensors", "tokenizer.json"] {
            std::fs::copy(src.join(name), dir.path().join(name)).unwrap();
        }
        let mut config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(src.join("config.json")).unwrap()).unwrap();
        config["image_token_id"] = serde_json::json!(61);
        config["video_token_id"] = serde_json::json!(62);
        config["audio_token_id"] = serde_json::json!(63);
        config["vision_config"] = serde_json::json!({
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "hidden_activation": "gelu_pytorch_tanh",
            "rms_norm_eps": 1e-6,
            "attention_bias": false,
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "position_embedding_size": 32,
            "rope_parameters": { "rope_theta": 100.0, "rope_type": "axial" },
            "standardize": false,
            "use_clipped_linears": false
        });
        config["audio_config"] = serde_json::json!({
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "attention_chunk_size": 12,
            "attention_context_left": 13,
            "attention_context_right": 0,
            "attention_logit_cap": 50.0,
            "conv_kernel_size": 5,
            "hidden_act": "silu",
            "residual_weight": 0.5,
            "rms_norm_eps": 1e-6,
            "subsampling_conv_channels": [128, 32],
            "output_proj_dims": 32,
            "use_clipped_linears": true
        });
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&config).unwrap(),
        )
        .unwrap();
        let tokenizer_config = serde_json::json!({
            "image_token": "w57",
            "video_token": "w58",
            "audio_token": "w59",
            "boi_token": "w55",
            "eoi_token": "w56",
            "boa_token": "w53",
            "eoa_token": "w54"
        });
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            serde_json::to_vec(&tokenizer_config).unwrap(),
        )
        .unwrap();
        dir
    }

    #[tokio::test]
    async fn text_only_requests_in_multimodal_mode_never_load_vision_or_audio_towers() {
        let dir = tiny_multimodal_dir();
        let embedder = MultimodalEmbedder::new(
            MultimodalOptions::default()
                .with_id(dir.path().display().to_string())
                .with_device(DeviceSpec::Cpu),
        );
        assert!(embedder.loaded_modalities().is_empty());
        let info = embedder.load().await.unwrap();
        assert_eq!(
            info.modalities,
            vec![
                Modality::Text,
                Modality::Image,
                Modality::Video,
                Modality::Audio
            ]
        );
        assert_eq!(embedder.loaded_modalities(), vec![Modality::Text]);
        assert!(!embedder.is_vision_loaded());
        assert!(!embedder.is_audio_loaded());

        let vectors = embedder
            .embed(vec![MultimodalInput {
                text: Some("w0 w1 w2".to_string()),
                ..Default::default()
            }])
            .await
            .unwrap();
        assert_eq!(vectors.len(), 1);
        assert_eq!(vectors[0].len(), 24);
        assert_eq!(embedder.loaded_modalities(), vec![Modality::Text]);
        assert!(!embedder.is_vision_loaded());
        assert!(!embedder.is_audio_loaded());
        assert!(!embedder.unload_media().await);
    }
}
