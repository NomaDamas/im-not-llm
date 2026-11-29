//! EmbeddingGemma 2 text and image embeddings on the Apple Neural Engine.
//!
//! The package's vision functions turn a preprocessed image into soft tokens
//! of the text tower's width; the host puts them in the text sequence where
//! the `<|image|>` placeholders are and the packed text functions pool the
//! sequence into one 768-d vector, in the same space as the text-only
//! embeddings and as the Metal engine's.
//!
//! Like the text functions, each vision function is loaded by the first image
//! that needs it and checked against the package's reference tokens before it
//! serves anything. A caller that serves text only never fetches, hashes or
//! compiles the vision half.

use crate::coreml::Function;
use crate::embedder::{
    compiled_part, Ane, AneOptions, Loaded, ANE_DEADLINE, DEFAULT_TIMEOUT_SECONDS,
};
use crate::layout;
use crate::package::{FunctionSpec, Package, Part};
use crate::vision::{
    self, PositionTable, VisionFeed, VisionManifest, IMAGE_CLOSE, IMAGE_CLOSE_ID, IMAGE_OPEN,
    IMAGE_OPEN_ID, IMAGE_PLACEHOLDER, IMAGE_PLACEHOLDER_ID, POSITION_TABLE_FILE,
};
use async_trait::async_trait;
use half::f16;
use inl_core::{EngineInfo, InlError, Modality, MultimodalEngine, MultimodalInput, Result};
use inl_vision::PreprocessedImage;
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokenizers::Tokenizer;

/// Context length when the options name none (the Metal engine's default).
pub const DEFAULT_MULTIMODAL_MAX_LENGTH: usize = 8192;
/// Soft tokens an image gets when the options name no budget.
pub const DEFAULT_MAX_SOFT_TOKENS: usize = 280;
/// Soft tokens a video frame gets when the options name no budget (the
/// reference processor's `video_processor` setting).
pub const DEFAULT_MAX_VIDEO_SOFT_TOKENS: usize = 140;
/// The image budgets the package has functions for.
pub const SUPPORTED_SOFT_TOKENS: [usize; 3] = [70, 140, 280];
/// The Matryoshka widths of the 768-d vector.
const MATRYOSHKA_DIMS: [usize; 4] = [128, 256, 512, 768];
/// Width of the full embedding.
const FULL_DIM: usize = 768;
/// The model a default [`AneMultimodalOptions`] serves.
const DEFAULT_MODEL: &str = "google/embeddinggemma-2";

/// Settings of an [`AneMultimodalEmbedder`].
#[derive(Debug, Clone, PartialEq)]
pub struct AneMultimodalOptions {
    /// A known model id (`google/embeddinggemma-2`), its package repo, or a
    /// local package directory with a vision section.
    pub id: String,
    /// Model cache directory; `None` uses the shared cache.
    pub cache_dir: Option<PathBuf>,
    /// Context length in tokens, image soft tokens included; an input over it
    /// is refused.
    pub max_length: usize,
    /// Soft tokens per image: 70, 140 or 280. More is more detail and slower.
    pub max_soft_tokens: usize,
    /// Soft tokens per video frame: 70, 140 or 280 (the reference uses 140).
    pub max_video_soft_tokens: usize,
    /// Frames sampled per second of video (the reference uses 1).
    pub video_fps: f64,
    /// The towers to serve: `text`, `image` and `video` (the default is all
    /// three; a video is its frames through the image tower, so it costs no
    /// extra weights). The package has no audio tower, so that is refused.
    pub modalities: Option<Vec<Modality>>,
    /// Output width: 768, or a Matryoshka prefix of 512, 256 or 128 that is
    /// re-normalized.
    pub output_dim: usize,
    /// Deadline of one Neural Engine call, in seconds.
    pub timeout_seconds: u64,
}

impl Default for AneMultimodalOptions {
    fn default() -> Self {
        Self {
            id: DEFAULT_MODEL.to_string(),
            cache_dir: None,
            max_length: DEFAULT_MULTIMODAL_MAX_LENGTH,
            max_soft_tokens: DEFAULT_MAX_SOFT_TOKENS,
            max_video_soft_tokens: DEFAULT_MAX_VIDEO_SOFT_TOKENS,
            video_fps: inl_vision::video::DEFAULT_FPS,
            modalities: None,
            output_dim: FULL_DIM,
            timeout_seconds: DEFAULT_TIMEOUT_SECONDS,
        }
    }
}

impl AneMultimodalOptions {
    /// The towers this engine serves, after checking the options.
    fn validate(&self) -> Result<Vec<Modality>> {
        if !SUPPORTED_SOFT_TOKENS.contains(&self.max_soft_tokens) {
            return Err(InlError::Config(format!(
                "max_soft_tokens {} is not one of the Neural Engine budgets {SUPPORTED_SOFT_TOKENS:?}",
                self.max_soft_tokens
            )));
        }
        if !SUPPORTED_SOFT_TOKENS.contains(&self.max_video_soft_tokens) {
            return Err(InlError::Config(format!(
                "max_video_soft_tokens {} is not one of the Neural Engine budgets {SUPPORTED_SOFT_TOKENS:?}",
                self.max_video_soft_tokens
            )));
        }
        if !self.video_fps.is_finite() || self.video_fps <= 0.0 {
            return Err(InlError::Config(format!(
                "video_fps {} must be a positive number of frames per second",
                self.video_fps
            )));
        }
        if !MATRYOSHKA_DIMS.contains(&self.output_dim) {
            return Err(InlError::Config(format!(
                "output_dim {} is not a Matryoshka width {MATRYOSHKA_DIMS:?}",
                self.output_dim
            )));
        }
        let wanted = self
            .modalities
            .clone()
            .unwrap_or_else(|| vec![Modality::Text, Modality::Image, Modality::Video]);
        let mut modalities = Vec::new();
        for modality in wanted {
            match modality {
                Modality::Text | Modality::Image | Modality::Video => {
                    if !modalities.contains(&modality) {
                        modalities.push(modality);
                    }
                }
                other => {
                    return Err(InlError::Config(format!(
                        "the Neural Engine package has no {} tower: it serves text, image and video (use --device metal for {})",
                        other.as_str(),
                        other.as_str()
                    )))
                }
            }
        }
        if !modalities.contains(&Modality::Text) {
            return Err(InlError::Config(
                "the text tower is required: images and video frames are pooled by it".into(),
            ));
        }
        Ok(modalities)
    }
}

/// Images and video frames both go through the vision functions; text alone
/// never needs the image half of the package.
fn needs_vision(modalities: &[Modality]) -> bool {
    modalities.contains(&Modality::Image) || modalities.contains(&Modality::Video)
}

/// An EmbeddingGemma 2 embedder over text, images and video on the Neural
/// Engine (a [`MultimodalEngine`]).
pub struct AneMultimodalEmbedder {
    ane: Ane,
    modalities: Vec<Modality>,
    max_soft_tokens: usize,
    max_video_soft_tokens: usize,
    video_fps: f64,
    output_dim: usize,
}

impl AneMultimodalEmbedder {
    /// Nothing is read or loaded until the first call.
    pub fn new(options: AneMultimodalOptions) -> Result<Self> {
        let modalities = options.validate()?;
        let with_vision = needs_vision(&modalities);
        let ane = Ane::new(
            AneOptions {
                id: options.id,
                cache_dir: options.cache_dir,
                max_length: options.max_length,
                timeout_seconds: options.timeout_seconds,
            },
            false,
            with_vision,
        )?;
        Ok(Self {
            ane,
            modalities,
            max_soft_tokens: options.max_soft_tokens,
            max_video_soft_tokens: options.max_video_soft_tokens,
            video_fps: options.video_fps,
            output_dim: options.output_dim,
        })
    }

    async fn info(&self) -> Result<EngineInfo> {
        ANE_DEADLINE.ensure_healthy("ANE embedding")?;
        let loaded = self.ane.loaded().await?;
        Ok(EngineInfo {
            model_id: self.ane.options.id.clone(),
            dimension: self.output_dim,
            dtype: "f16".to_string(),
            device: "ane".to_string(),
            attention: "packed".to_string(),
            max_length: loaded.max_length,
            modalities: self.modalities.clone(),
        })
    }

    /// Refuse what this engine cannot serve before anything loads.
    fn check(&self, input: &MultimodalInput) -> Result<()> {
        if !input.videos.is_empty() && !self.modalities.contains(&Modality::Video) {
            return Err(InlError::InvalidInput(
                "video input is not enabled: serve with the video modality".into(),
            ));
        }
        if !input.audios.is_empty() {
            return Err(InlError::InvalidInput(
                "audio is not supported on the Neural Engine: the package has no audio tower (use --device metal)"
                    .into(),
            ));
        }
        if !input.images.is_empty() && !self.modalities.contains(&Modality::Image) {
            return Err(InlError::InvalidInput(
                "image input is not enabled: serve with the image modality".into(),
            ));
        }
        if input.text.is_none() && input.images.is_empty() && input.videos.is_empty() {
            return Err(InlError::InvalidInput(
                "an input has neither text nor media".into(),
            ));
        }
        Ok(())
    }

    async fn vectors(&self, inputs: Vec<MultimodalInput>) -> Result<Vec<Vec<f32>>> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        for input in &inputs {
            self.check(input)?;
        }
        ANE_DEADLINE.ensure_healthy("ANE embedding")?;
        let loaded = self.ane.loaded().await?;
        let budget = self.max_soft_tokens;
        let video_budget = self.max_video_soft_tokens;

        // Media: decode, resize and patchify off the device (a video is
        // sampled into frames first), then one vision call each. The gate is
        // taken per call, as for text, so a request of many frames does not
        // starve a short query behind it.
        let images: Vec<Vec<u8>> = inputs
            .iter()
            .flat_map(|input| input.images.iter().map(|image| image.bytes.clone()))
            .collect();
        let videos: Vec<Vec<u8>> = inputs
            .iter()
            .flat_map(|input| input.videos.iter().map(|video| video.bytes.clone()))
            .collect();
        let media = if images.is_empty() && videos.is_empty() {
            PreparedMedia::default()
        } else {
            let preparing = Arc::clone(&loaded);
            let fps = self.video_fps;
            ANE_DEADLINE
                .run("ANE media preprocessing", self.ane.budget(), move || {
                    preparing.prepare_media(&images, budget, &videos, video_budget, fps)
                })
                .await?
        };
        let mut soft_images: Vec<(Vec<f16>, usize)> = Vec::with_capacity(media.images.len());
        for feed in media.images {
            soft_images.push(self.encode(&loaded, budget, feed).await?);
        }
        let mut soft_videos: Vec<Vec<(Vec<f16>, usize)>> = Vec::with_capacity(media.videos.len());
        for frames in media.videos {
            let mut encoded = Vec::with_capacity(frames.len());
            for feed in frames {
                encoded.push(self.encode(&loaded, video_budget, feed).await?);
            }
            soft_videos.push(encoded);
        }

        // Text: expand each input's placeholders, tokenize, and lay the token
        // and soft-token rows out as the text function's `inputs_embeds`.
        let (mut next_image, mut next_video) = (0, 0);
        let mut prepared = Vec::with_capacity(inputs.len());
        for input in &inputs {
            let own_images = &soft_images[next_image..next_image + input.images.len()];
            next_image += input.images.len();
            let own_videos = &soft_videos[next_video..next_video + input.videos.len()];
            next_video += input.videos.len();
            let text = input.text.clone().unwrap_or_else(|| {
                vision::placeholders_only(input.images.len(), input.videos.len())
            });
            let image_counts: Vec<usize> = own_images.iter().map(|(_, tokens)| *tokens).collect();
            let video_counts: Vec<Vec<usize>> = own_videos
                .iter()
                .map(|frames| frames.iter().map(|(_, tokens)| *tokens).collect())
                .collect();
            let rows_of =
                |soft: &(Vec<f16>, usize)| -> Vec<f16> { soft.0[..soft.1 * POSITION_ROW].to_vec() };
            let image_rows: Vec<f16> = own_images.iter().flat_map(rows_of).collect();
            let video_rows: Vec<f16> = own_videos
                .iter()
                .flat_map(|frames| frames.iter().flat_map(rows_of))
                .collect();
            prepared.push((text, image_counts, video_counts, image_rows, video_rows));
        }
        let building = Arc::clone(&loaded);
        let rows = Arc::new(
            ANE_DEADLINE
                .run("ANE tokenization", self.ane.budget(), move || {
                    prepared
                        .iter()
                        .map(|(text, images, videos, image_rows, video_rows)| {
                            building.input_rows(text, images, videos, image_rows, video_rows)
                        })
                        .collect::<Result<Vec<Vec<f16>>>>()
                })
                .await?,
        );

        // Pool: pack the sequences into the text functions, as for text.
        let hidden = loaded.table.hidden();
        let lengths: Vec<usize> = rows.iter().map(|row| row.len() / hidden).collect();
        let calls = layout::plan(loaded.family, &loaded.lengths, &lengths);
        let mut vectors: Vec<Vec<f32>> = vec![Vec::new(); rows.len()];
        for call in calls {
            let _gate = self.ane.gate.lock().await;
            let running = Arc::clone(&loaded);
            let call_rows = Arc::clone(&rows);
            let dimension = loaded.dimension;
            let budget_of_call =
                call_budget(self.ane.budget(), !loaded.text_function_loaded(call.length));
            let out = ANE_DEADLINE
                .run("ANE embedding", budget_of_call, move || {
                    let out = running.run_rows(&call, &call_rows)?;
                    Ok((call, out))
                })
                .await?;
            let (call, out) = out;
            for (slot, segment) in call.segments.iter().enumerate() {
                vectors[segment.item] = out[slot * dimension..(slot + 1) * dimension].to_vec();
            }
        }
        for vector in &mut vectors {
            truncate_and_normalize(vector, self.output_dim);
        }
        Ok(vectors)
    }
}

impl AneMultimodalEmbedder {
    /// One vision call under the gate: the soft tokens of `feed` and how many
    /// rows of the result are real.
    async fn encode(
        &self,
        loaded: &Arc<Loaded>,
        budget: usize,
        feed: VisionFeed,
    ) -> Result<(Vec<f16>, usize)> {
        let _gate = self.ane.gate.lock().await;
        let running = Arc::clone(loaded);
        let tokens = feed.tokens;
        let budget_of_call = call_budget(self.ane.budget(), !loaded.vision_function_loaded(budget));
        let rows = ANE_DEADLINE
            .run("ANE image embedding", budget_of_call, move || {
                running.run_image(budget, &feed)
            })
            .await?;
        Ok((rows, tokens))
    }
}

/// Time a function's first call may take beyond the usual deadline: the Neural
/// Engine compiles each function for this Mac the first time it loads (minutes
/// for the long text functions), which is not a hang. A call that exceeds its
/// deadline cannot be cancelled and wedges every ANE call in the process, so a
/// compile must not be mistaken for one.
const FIRST_LOAD_ALLOWANCE: std::time::Duration = std::time::Duration::from_secs(900);

/// The deadline of one call: `base`, plus the compile allowance when the
/// function it runs is not loaded yet.
fn call_budget(base: std::time::Duration, first_load: bool) -> std::time::Duration {
    if first_load {
        base + FIRST_LOAD_ALLOWANCE
    } else {
        base
    }
}

/// Values of one soft-token row.
const POSITION_ROW: usize = 512;

/// The first `dim` values, unit length again (the full vector already is).
fn truncate_and_normalize(vector: &mut Vec<f32>, dim: usize) {
    if dim >= vector.len() {
        return;
    }
    vector.truncate(dim);
    let norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        vector.iter_mut().for_each(|x| *x /= norm);
    }
}

#[async_trait]
impl MultimodalEngine for AneMultimodalEmbedder {
    async fn load(&self) -> Result<EngineInfo> {
        self.info().await
    }

    async fn embed(&self, inputs: Vec<MultimodalInput>) -> Result<Vec<Vec<f32>>> {
        self.vectors(inputs).await
    }

    async fn unload(&self) -> bool {
        self.ane.slot.unload().await
    }

    fn is_loaded(&self) -> bool {
        self.ane.slot.is_loaded()
    }
}

/// The image half of a loaded package: its compiled model, position table and
/// the vision functions loaded so far.
pub(crate) struct VisionRuntime {
    mlmodelc: PathBuf,
    manifest: VisionManifest,
    /// Function specs by budget.
    specs: BTreeMap<usize, FunctionSpec>,
    table: PositionTable,
    /// Vision functions loaded so far, by budget; each is created by the
    /// first image that needs it and kept only once its self-test passed.
    functions: Mutex<BTreeMap<usize, Function>>,
}

/// The vision inputs of a request's media: one per image, and per video one per
/// sampled frame.
#[derive(Default)]
pub(crate) struct PreparedMedia {
    images: Vec<VisionFeed>,
    videos: Vec<Vec<VisionFeed>>,
}

/// The inputs a vision function takes, by name.
const VISION_INPUTS: [&str; 5] = [
    "patches",
    "positions",
    "pool",
    "valid",
    "position_embeddings",
];

impl VisionRuntime {
    /// Validate the vision section against the package and the tokenizer, open
    /// the position table and compile the vision model. Loads no function.
    pub(crate) fn load(package: &Package, cache: &Path, tokenizer: &Tokenizer) -> Result<Self> {
        for (token, id) in [
            (IMAGE_PLACEHOLDER, IMAGE_PLACEHOLDER_ID),
            (IMAGE_OPEN, IMAGE_OPEN_ID),
            (IMAGE_CLOSE, IMAGE_CLOSE_ID),
        ] {
            match tokenizer.token_to_id(token) {
                Some(found) if found == id => {}
                other => {
                    return Err(InlError::Inference(format!(
                        "the package tokenizer maps {token} to {other:?}, expected id {id}"
                    )))
                }
            }
        }
        let manifest = package.vision()?.clone();
        let spec = package.vision_package()?;
        let mut specs = BTreeMap::new();
        for budget in manifest.budgets() {
            manifest.function(budget)?;
            let name = VisionManifest::function_name(budget);
            let function = spec.functions.get(&name).ok_or_else(|| {
                InlError::Inference(format!(
                    "package {} has no function {name}",
                    package.manifest.name
                ))
            })?;
            let mut names: Vec<&str> = function.inputs.iter().map(|i| i.name.as_str()).collect();
            names.sort_unstable();
            let mut expected = VISION_INPUTS.to_vec();
            expected.sort_unstable();
            if names != expected {
                return Err(InlError::Inference(format!(
                    "function {name} takes {names:?}, expected {expected:?}"
                )));
            }
            specs.insert(budget, function.clone());
        }
        let table = PositionTable::open(&package.path(POSITION_TABLE_FILE))?;
        let mlmodelc = compiled_part(package, Part::Vision, cache)?;
        Ok(Self {
            mlmodelc,
            manifest,
            specs,
            table,
            functions: Mutex::new(BTreeMap::new()),
        })
    }
}

impl Loaded {
    /// Whether vision function `budget` is already loaded.
    pub(crate) fn vision_function_loaded(&self, budget: usize) -> bool {
        self.vision
            .as_ref()
            .is_some_and(|vision| vision.functions.lock().contains_key(&budget))
    }

    fn vision(&self) -> Result<&VisionRuntime> {
        self.vision.as_ref().ok_or_else(|| {
            InlError::InvalidInput(
                "image input is not enabled: serve with the image modality".into(),
            )
        })
    }

    /// Decode, resize and patchify every image for `budget` and every frame of
    /// every video (sampled at `fps`, at most the reference cap, fewer when the
    /// frames would not fit the context) for `video_budget`, and build their
    /// vision inputs. Needs no device.
    pub(crate) fn prepare_media(
        &self,
        images: &[Vec<u8>],
        budget: usize,
        videos: &[Vec<u8>],
        video_budget: usize,
        fps: f64,
    ) -> Result<PreparedMedia> {
        let vision = self.vision()?;
        let max_frames = vision::video_frame_limit(self.max_length, video_budget);
        let mut prepared = PreparedMedia::default();
        if !images.is_empty() {
            vision.manifest.function(budget)?;
            for bytes in images {
                let image = inl_vision::preprocess::preprocess(bytes, budget)?;
                prepared
                    .images
                    .push(vision::feed(&image, budget, &vision.table)?);
            }
        }
        if !videos.is_empty() {
            vision.manifest.function(video_budget)?;
            for bytes in videos {
                let frames = inl_vision::video::extract_frames(bytes, fps, max_frames)?;
                if frames.is_empty() {
                    return Err(InlError::InvalidInput(
                        "the video decoded to zero frames".into(),
                    ));
                }
                let mut feeds = Vec::with_capacity(frames.len());
                for frame in &frames {
                    let image = inl_vision::preprocess_rgb(frame, video_budget)?;
                    feeds.push(vision::feed(&image, video_budget, &vision.table)?);
                }
                prepared.videos.push(feeds);
            }
        }
        Ok(prepared)
    }

    /// The `inputs_embeds` rows of one input: `text` with its placeholders
    /// expanded for images of `counts` soft tokens, tokenized, with the token
    /// rows and the images' `soft` rows (back to back, `[sum(counts), 512]`)
    /// in place. An input over the context is refused, not truncated: a cut
    /// would drop soft tokens the placeholders count on.
    pub(crate) fn input_rows(
        &self,
        text: &str,
        images: &[usize],
        videos: &[Vec<usize>],
        image_rows: &[f16],
        video_rows: &[f16],
    ) -> Result<Vec<f16>> {
        let expanded = vision::expand_placeholders(text, images, videos)?;
        let encoding = self
            .tokenizer
            .encode(expanded.as_str(), true)
            .map_err(|error| InlError::Inference(format!("ANE tokenizer: {error}")))?;
        let ids = encoding.get_ids();
        if ids.is_empty() {
            return Err(InlError::InvalidInput(
                "the input tokenized to nothing".into(),
            ));
        }
        if ids.len() > self.max_length {
            return Err(InlError::InvalidInput(format!(
                "input is {} tokens, over the {}-token context",
                ids.len(),
                self.max_length
            )));
        }
        vision::assemble_rows(&self.table, ids, image_rows, video_rows)
    }

    /// The soft tokens of one image: its first `feed.tokens` rows of the
    /// function's output, `[tokens, 512]`.
    pub(crate) fn run_image(&self, budget: usize, feed: &VisionFeed) -> Result<Vec<f16>> {
        self.ensure_vision_function(budget)?;
        let mut rows = self.run_vision_loaded(budget, feed)?;
        rows.truncate(feed.tokens * POSITION_ROW);
        Ok(rows)
    }

    /// Run function `budget`, which is already in the map: the whole `[B, 512]`
    /// output.
    fn run_vision_loaded(&self, budget: usize, feed: &VisionFeed) -> Result<Vec<f16>> {
        let vision = self.vision()?;
        let mut functions = vision.functions.lock();
        let function = functions
            .get_mut(&budget)
            .expect("the vision function is loaded");
        for (name, values) in [
            ("patches", &feed.patches),
            ("positions", &feed.positions),
            ("position_embeddings", &feed.position_embeddings),
            ("valid", &feed.valid),
            ("pool", &feed.pool),
        ] {
            let input = function.input(name);
            if input.len() != values.len() {
                return Err(InlError::Inference(format!(
                    "vision input {name} has {} values, the function takes {}",
                    values.len(),
                    input.len()
                )));
            }
            input.copy_from_slice(values);
        }
        let mut out = Vec::new();
        function.predict_f16(&mut out)?;
        Ok(out)
    }

    /// Load vision function `budget` if no image has used it yet, then check it
    /// against the package's reference tokens before it serves anything. A
    /// function that fails its check is not kept.
    fn ensure_vision_function(&self, budget: usize) -> Result<()> {
        let vision = self.vision()?;
        if vision.functions.lock().contains_key(&budget) {
            return Ok(());
        }
        let name = VisionManifest::function_name(budget);
        let spec = vision.specs.get(&budget).ok_or_else(|| {
            InlError::Inference(format!("function {name} is not part of this load"))
        })?;
        let started = std::time::Instant::now();
        let function = Function::load(&vision.mlmodelc, &name, spec)?;
        tracing::debug!(function = %name, seconds = started.elapsed().as_secs_f32(), "ANE function loaded");
        vision.functions.lock().insert(budget, function);
        if let Err(error) = self.self_test_vision(budget) {
            vision.functions.lock().remove(&budget);
            return Err(error);
        }
        Ok(())
    }

    /// The package's procedural image through function `budget`: the first
    /// `valid_tokens` rows, projected through the package's `[512, 8]` digest,
    /// must match the Hugging Face fp32 reference.
    fn self_test_vision(&self, budget: usize) -> Result<()> {
        let vision = self.vision()?;
        let data = &self.source.selftest;
        let name = VisionManifest::function_name(budget);
        let digest = data
            .spec
            .digest
            .as_ref()
            .ok_or_else(|| InlError::Inference("self-test has no vision digest".into()))?
            .read(&data.blob)?;
        let tolerance = data
            .spec
            .tolerance
            .get("vision")
            .ok_or_else(|| InlError::Inference("self-test has no vision tolerance".into()))?;
        let columns = digest.len() / POSITION_ROW;
        let mut tested = 0;
        let mut worst = f64::INFINITY;
        for test in data
            .spec
            .tests
            .iter()
            .filter(|t| t.function == name && t.kind == "vision")
        {
            let (Some([gx, gy]), Some(valid_tokens)) = (test.grid, test.valid_tokens) else {
                return Err(InlError::Inference(format!(
                    "self-test {name} has no grid or token count"
                )));
            };
            if gx * gy > budget * 9 {
                return Err(InlError::Inference(format!(
                    "self-test {name}: a {gx} x {gy} grid does not fit {budget} tokens"
                )));
            }
            let (pixels, positions) = vision::selftest_pattern(gx, gy, budget);
            let image = PreprocessedImage {
                max_patches: budget * 9,
                real_patches: gx * gy,
                num_soft_tokens: gx * gy / 9,
                resized_height: gy * 16,
                resized_width: gx * 16,
                pixel_values: pixels,
                position_ids: positions,
            };
            let feed = vision::feed(&image, budget, &vision.table)?;
            if feed.tokens != valid_tokens {
                return Err(InlError::Inference(format!(
                    "self-test {name}: the image has {} tokens, the test expects {valid_tokens}",
                    feed.tokens
                )));
            }
            let tokens = self.run_vision_loaded(budget, &feed)?;
            let mut projected = vec![0f32; valid_tokens * columns];
            for (token, row) in tokens
                .as_chunks::<POSITION_ROW>()
                .0
                .iter()
                .take(valid_tokens)
                .enumerate()
            {
                for column in 0..columns {
                    projected[token * columns + column] = row
                        .iter()
                        .enumerate()
                        .map(|(k, value)| value.to_f32() * digest[k * columns + column])
                        .sum();
                }
            }
            let expected = test.expected.read(&data.blob)?;
            let (cosine, relative) = vision::digest_metrics(&projected, &expected);
            worst = worst.min(cosine);
            if cosine < tolerance.min_cos
                || tolerance.max_rel_err.is_some_and(|limit| relative > limit)
            {
                return Err(InlError::Inference(format!(
                    "ANE self-test failed: {name} has cosine {cosine:.6} and relative error {relative:.4} to the reference (minimum {}, maximum {:?})",
                    tolerance.min_cos, tolerance.max_rel_err
                )));
            }
            tested += 1;
        }
        if tested == 0 {
            return Err(InlError::Inference(format!(
                "ANE self-test has no case for {name}"
            )));
        }
        tracing::info!(function = %name, worst_cosine = worst, "ANE self-test passed");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options() -> AneMultimodalOptions {
        AneMultimodalOptions::default()
    }

    #[test]
    fn the_default_serves_text_and_images_at_the_full_width() {
        let modalities = options().validate().unwrap();
        // A video is its frames through the image tower: it costs no extra weights.
        assert_eq!(
            modalities,
            [Modality::Text, Modality::Image, Modality::Video]
        );
        assert_eq!(options().max_soft_tokens, 280);
        assert_eq!(options().max_video_soft_tokens, 140);
        assert_eq!(options().video_fps, 1.0);
        assert_eq!(options().output_dim, 768);
        assert_eq!(options().max_length, 8192);
    }

    #[test]
    fn a_budget_the_package_has_no_function_for_is_refused_by_name() {
        for budget in [0, 100, 560, 1120] {
            let error = AneMultimodalOptions {
                max_soft_tokens: budget,
                ..options()
            }
            .validate()
            .unwrap_err()
            .to_string();
            assert!(error.contains("70, 140, 280"), "{budget}: {error}");
        }
        for budget in SUPPORTED_SOFT_TOKENS {
            assert!(AneMultimodalOptions {
                max_soft_tokens: budget,
                ..options()
            }
            .validate()
            .is_ok());
        }
    }

    #[test]
    fn only_the_matryoshka_widths_are_accepted() {
        for dim in [128, 256, 512, 768] {
            assert!(AneMultimodalOptions {
                output_dim: dim,
                ..options()
            }
            .validate()
            .is_ok());
        }
        for dim in [0, 100, 1024] {
            assert!(AneMultimodalOptions {
                output_dim: dim,
                ..options()
            }
            .validate()
            .is_err());
        }
    }

    #[test]
    fn the_audio_tower_is_refused_because_the_package_has_none() {
        let error = AneMultimodalOptions {
            modalities: Some(vec![Modality::Text, Modality::Audio]),
            ..options()
        }
        .validate()
        .unwrap_err()
        .to_string();
        assert!(error.contains("audio"), "{error}");
        assert!(error.contains("Neural Engine"), "{error}");
    }

    #[test]
    fn a_video_budget_is_one_of_the_package_budgets_and_the_rate_is_positive() {
        for budget in [0, 100, 560] {
            let error = AneMultimodalOptions {
                max_video_soft_tokens: budget,
                ..options()
            }
            .validate()
            .unwrap_err()
            .to_string();
            assert!(error.contains("70, 140, 280"), "{budget}: {error}");
        }
        for budget in SUPPORTED_SOFT_TOKENS {
            assert!(AneMultimodalOptions {
                max_video_soft_tokens: budget,
                ..options()
            }
            .validate()
            .is_ok());
        }
        for fps in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(
                AneMultimodalOptions {
                    video_fps: fps,
                    ..options()
                }
                .validate()
                .is_err(),
                "fps {fps}"
            );
        }
    }

    #[test]
    fn images_and_videos_both_need_the_vision_half_and_text_alone_does_not() {
        assert!(needs_vision(&[Modality::Text, Modality::Image]));
        assert!(needs_vision(&[Modality::Text, Modality::Video]));
        assert!(!needs_vision(&[Modality::Text]));
    }

    #[test]
    fn the_text_tower_is_required_and_duplicates_collapse() {
        let error = AneMultimodalOptions {
            modalities: Some(vec![Modality::Image]),
            ..options()
        }
        .validate()
        .unwrap_err()
        .to_string();
        assert!(error.contains("text"), "{error}");
        let modalities = AneMultimodalOptions {
            modalities: Some(vec![Modality::Text, Modality::Text]),
            ..options()
        }
        .validate()
        .unwrap();
        assert_eq!(modalities, [Modality::Text]);
    }

    #[test]
    fn building_an_embedder_reads_and_loads_nothing() {
        let embedder = AneMultimodalEmbedder::new(AneMultimodalOptions {
            id: "/does/not/exist".into(),
            ..options()
        })
        .unwrap();
        assert!(!embedder.is_loaded());
    }

    #[test]
    fn a_function_not_loaded_yet_gets_time_to_compile_for_the_neural_engine() {
        // Compiling a function for the Neural Engine takes minutes and is not a
        // hang: the first call of a function may take far longer than a warm one.
        let base = std::time::Duration::from_secs(120);
        assert_eq!(call_budget(base, false), base);
        assert!(call_budget(base, true) >= base + std::time::Duration::from_secs(300));
    }

    #[test]
    fn truncation_keeps_the_first_values_at_unit_length() {
        let mut vector = vec![0.6f32, 0.8, 0.0, 0.0];
        truncate_and_normalize(&mut vector, 2);
        assert_eq!(vector.len(), 2);
        assert!((vector.iter().map(|x| x * x).sum::<f32>() - 1.0).abs() < 1e-6);
        let mut full = vec![0.5f32; 4];
        truncate_and_normalize(&mut full, 8);
        assert_eq!(full, [0.5; 4]);
    }

    #[test]
    fn inputs_the_engine_cannot_serve_are_refused_before_loading() {
        let embedder = AneMultimodalEmbedder::new(options()).unwrap();
        let media = inl_core::MediaBytes {
            bytes: vec![1],
            mime: None,
        };
        let video = MultimodalInput {
            videos: vec![media.clone()],
            ..Default::default()
        };
        // Video is served by default (its frames go through the image tower) ...
        assert!(embedder.check(&video).is_ok());
        // ... and refused by name when the tower was left out.
        let no_video = AneMultimodalEmbedder::new(AneMultimodalOptions {
            modalities: Some(vec![Modality::Text, Modality::Image]),
            ..options()
        })
        .unwrap();
        assert!(no_video
            .check(&video)
            .unwrap_err()
            .to_string()
            .contains("video"));
        let audio = MultimodalInput {
            audios: vec![media.clone()],
            ..Default::default()
        };
        assert!(embedder
            .check(&audio)
            .unwrap_err()
            .to_string()
            .contains("audio"));
        assert!(embedder.check(&MultimodalInput::default()).is_err());
        let text_only = AneMultimodalEmbedder::new(AneMultimodalOptions {
            modalities: Some(vec![Modality::Text]),
            ..options()
        })
        .unwrap();
        let image = MultimodalInput {
            images: vec![media],
            ..Default::default()
        };
        assert!(text_only
            .check(&image)
            .unwrap_err()
            .to_string()
            .contains("image"));
        assert!(embedder.check(&image).is_ok());
    }
}
