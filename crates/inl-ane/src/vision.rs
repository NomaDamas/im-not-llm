//! The host half of the EmbeddingGemma 2 vision functions of an ANE package.
//!
//! The package's `EmbeddingGemma2Vision` model starts after patch extraction
//! and learned position lookup, and ends before the text tower: the host
//! turns a preprocessed image into the five fp16 inputs of `vision_{B}`
//! (budget `B` soft tokens, `9B` patches), reads back `B` soft-token rows of
//! the text tower's width, and places the first `valid / 9` of them in the
//! text sequence where the `<|image|>` placeholders are. Everything here is
//! plain Rust (no Core ML), so the contract is tested on any machine.

use crate::table::TokenTable;
use half::f16;
use inl_core::{InlError, Result};
use inl_vision::PreprocessedImage;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;

/// Values of one patch: 16 rows x 16 columns x RGB.
pub(crate) const PATCH_VALUES: usize = 16 * 16 * 3;
/// Side of the pooling window: patches per soft token side.
pub(crate) const POOL_KERNEL: usize = 3;
/// Rows of the learned position table per axis the package ships.
pub(crate) const TABLE_AXIS_ROWS: usize = 1024;
/// Width of a position embedding (the vision tower's hidden size).
pub(crate) const POSITION_WIDTH: usize = 768;
/// The package file holding the position table (`[2, 1024, 768]` fp16).
pub(crate) const POSITION_TABLE_FILE: &str = "position_embeddings.f16";

/// `<|image|>`: the placeholder a text puts where an image goes.
pub(crate) const IMAGE_PLACEHOLDER: &str = "<|image|>";
/// `<|image>`: opens an image's block of soft tokens.
pub(crate) const IMAGE_OPEN: &str = "<|image>";
/// `<image|>`: closes it.
pub(crate) const IMAGE_CLOSE: &str = "<image|>";
/// Token ids of the three, as `manifest.json` → `special_tokens` names them;
/// the tokenizer is checked against them at load.
pub(crate) const IMAGE_PLACEHOLDER_ID: u32 = 258880;
pub(crate) const IMAGE_OPEN_ID: u32 = 255999;
pub(crate) const IMAGE_CLOSE_ID: u32 = 258882;
/// `<|video|>`: the placeholder a text puts where a video goes; each frame of
/// the video is bracketed like an image and holds this token.
pub(crate) const VIDEO_PLACEHOLDER: &str = "<|video|>";
pub(crate) const VIDEO_PLACEHOLDER_ID: u32 = 258884;
/// Frames the reference processor keeps of a video at most.
pub(crate) const REFERENCE_MAX_FRAMES: usize = 32;
/// `<|audio|>`: the placeholder a text puts where an audio clip goes.
pub(crate) const AUDIO_PLACEHOLDER: &str = "<|audio|>";
/// `<|audio>` and `<audio|>` bracket a clip's block of soft tokens.
pub(crate) const AUDIO_OPEN: &str = "<|audio>";
pub(crate) const AUDIO_CLOSE: &str = "<audio|>";
/// Their token ids, as `manifest.json` → `special_tokens` names them.
pub(crate) const AUDIO_PLACEHOLDER_ID: u32 = 258881;
pub(crate) const AUDIO_OPEN_ID: u32 = 256000;
pub(crate) const AUDIO_CLOSE_ID: u32 = 258883;

/// `manifest.json` → `vision`.
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct VisionManifest {
    /// The `.mlpackage` family name in `packages` (`EmbeddingGemma2Vision`).
    pub package: String,
    /// Functions by name (`vision_70`, ...).
    pub functions: BTreeMap<String, VisionFunction>,
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
pub(crate) struct VisionFunction {
    /// Soft tokens the function returns rows for (the budget `B`).
    pub max_tokens: usize,
    /// Patches the function takes (`9 B`).
    pub patches: usize,
}

impl VisionManifest {
    /// Budgets the package has a function for, ascending.
    pub(crate) fn budgets(&self) -> Vec<usize> {
        let mut budgets: Vec<usize> = self.functions.values().map(|f| f.max_tokens).collect();
        budgets.sort_unstable();
        budgets
    }

    /// The function name of `budget`.
    pub(crate) fn function_name(budget: usize) -> String {
        format!("vision_{budget}")
    }

    /// The function serving `budget`, checked against the `9 B` patch contract.
    pub(crate) fn function(&self, budget: usize) -> Result<VisionFunction> {
        let function = self
            .functions
            .get(&Self::function_name(budget))
            .copied()
            .ok_or_else(|| {
                InlError::Config(format!(
                    "the package has no vision function for {budget} soft tokens (it has {})",
                    self.budgets()
                        .iter()
                        .map(usize::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                ))
            })?;
        if function.max_tokens != budget || function.patches != budget * POOL_KERNEL * POOL_KERNEL {
            return Err(InlError::Inference(format!(
                "vision function {} returns {} tokens from {} patches, not {budget} from {}",
                Self::function_name(budget),
                function.max_tokens,
                function.patches,
                budget * POOL_KERNEL * POOL_KERNEL
            )));
        }
        Ok(function)
    }
}

/// The learned position table: `[2, 1024, 768]` fp16, axis 0 for `x`, axis 1
/// for `y`.
pub(crate) struct PositionTable {
    values: Vec<f16>,
}

impl PositionTable {
    const VALUES: usize = 2 * TABLE_AXIS_ROWS * POSITION_WIDTH;

    pub(crate) fn from_values(values: Vec<f16>) -> Result<Self> {
        if values.len() != Self::VALUES {
            return Err(InlError::Inference(format!(
                "the position table has {} values, expected 2 x {TABLE_AXIS_ROWS} x {POSITION_WIDTH} = {}",
                values.len(),
                Self::VALUES
            )));
        }
        Ok(Self { values })
    }

    pub(crate) fn open(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        if bytes.len() != Self::VALUES * 2 {
            return Err(InlError::Inference(format!(
                "{}: {} bytes is not a [2, {TABLE_AXIS_ROWS}, {POSITION_WIDTH}] fp16 table ({} bytes)",
                path.display(),
                bytes.len(),
                Self::VALUES * 2
            )));
        }
        Self::from_values(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| f16::from_bits(u16::from_le_bytes(*pair)))
                .collect(),
        )
    }

    fn row(&self, axis: usize, index: usize) -> &[f16] {
        let start = (axis * TABLE_AXIS_ROWS + index) * POSITION_WIDTH;
        &self.values[start..start + POSITION_WIDTH]
    }

    /// `table[0][x] + table[1][y]` (summed in f32, rounded to fp16) into `out`.
    pub(crate) fn embedding(&self, x: usize, y: usize, out: &mut [f16]) -> Result<()> {
        if x >= TABLE_AXIS_ROWS || y >= TABLE_AXIS_ROWS {
            return Err(InlError::InvalidInput(format!(
                "patch position ({x}, {y}) is outside the {TABLE_AXIS_ROWS}-row position table"
            )));
        }
        let (along_x, along_y) = (self.row(0, x), self.row(1, y));
        for ((target, a), b) in out.iter_mut().zip(along_x).zip(along_y) {
            *target = f16::from_f32(a.to_f32() + b.to_f32());
        }
        Ok(())
    }
}

/// The five inputs of `vision_{B}` for one image.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct VisionFeed {
    /// `[9B, 768]`.
    pub patches: Vec<f16>,
    /// `[9B, 2]`: `(x, y)`, `-1` on padding.
    pub positions: Vec<f16>,
    /// `[9B, 768]`: `table[0][x] + table[1][y]`, zero on padding.
    pub position_embeddings: Vec<f16>,
    /// `[9B]`: 1 for a real patch.
    pub valid: Vec<f16>,
    /// `[B, 9B]`: `1/9` at `[(x/3) + (cols/3) * (y/3), p]` for a real patch p.
    pub pool: Vec<f16>,
    /// Soft tokens the image produces: real patches / 9.
    pub tokens: usize,
}

/// The inputs of the function of `budget` for `image` (preprocessed for that
/// budget).
pub(crate) fn feed(
    image: &PreprocessedImage,
    budget: usize,
    table: &PositionTable,
) -> Result<VisionFeed> {
    let patches_in_function = budget * POOL_KERNEL * POOL_KERNEL;
    if image.max_patches != patches_in_function {
        return Err(InlError::InvalidInput(format!(
            "the image was preprocessed to {} patches, the {budget}-token budget takes {patches_in_function}",
            image.max_patches
        )));
    }
    if image.pixel_values.len() != patches_in_function * PATCH_VALUES
        || image.position_ids.len() != patches_in_function * 2
    {
        return Err(InlError::InvalidInput(format!(
            "the preprocessed image has {} pixel values and {} positions for {patches_in_function} patches",
            image.pixel_values.len(),
            image.position_ids.len()
        )));
    }
    let position = |patch: usize| {
        (
            image.position_ids[patch * 2],
            image.position_ids[patch * 2 + 1],
        )
    };
    let valid_patches: Vec<usize> = (0..patches_in_function)
        .filter(|&patch| position(patch).0 >= 0)
        .collect();
    if valid_patches.is_empty() {
        return Err(InlError::InvalidInput("the image has no patches".into()));
    }
    let tokens = valid_patches.len() / (POOL_KERNEL * POOL_KERNEL);
    if tokens != image.num_soft_tokens {
        return Err(InlError::InvalidInput(format!(
            "the image has {} patches, which pool to {tokens} soft tokens, not {}",
            valid_patches.len(),
            image.num_soft_tokens
        )));
    }
    let columns = valid_patches
        .iter()
        .map(|&patch| position(patch).0 as usize + 1)
        .max()
        .expect("a non-empty patch list has a maximum");

    let mut pool = vec![f16::ZERO; budget * patches_in_function];
    let mut position_embeddings = vec![f16::ZERO; patches_in_function * POSITION_WIDTH];
    let mut valid = vec![f16::ZERO; patches_in_function];
    let weight = f16::from_f32(1.0 / (POOL_KERNEL * POOL_KERNEL) as f32);
    for &patch in &valid_patches {
        let (x, y) = position(patch);
        let (x, y) = (x as usize, y.max(0) as usize);
        let token = x / POOL_KERNEL + (columns / POOL_KERNEL) * (y / POOL_KERNEL);
        if token >= budget {
            return Err(InlError::InvalidInput(format!(
                "the image pools to more than the {budget} soft tokens of its budget"
            )));
        }
        pool[token * patches_in_function + patch] = weight;
        valid[patch] = f16::ONE;
        table.embedding(
            x,
            y,
            &mut position_embeddings[patch * POSITION_WIDTH..(patch + 1) * POSITION_WIDTH],
        )?;
    }
    Ok(VisionFeed {
        patches: image
            .pixel_values
            .iter()
            .map(|&v| f16::from_f32(v))
            .collect(),
        positions: image
            .position_ids
            .iter()
            .map(|&v| f16::from_f32(v as f32))
            .collect(),
        position_embeddings,
        valid,
        pool,
        tokens,
    })
}

/// An image's, a video frame's or an audio clip's block: its opening token, one
/// placeholder per soft token and its closing token.
fn block(open: &str, placeholder: &str, tokens: usize, close: &str) -> String {
    format!("{open}{}{close}", placeholder.repeat(tokens))
}

/// How many soft tokens each piece of media of one input produced: `images[i]`
/// for image i, `videos[v][f]` for frame f of video v, `audios[a]` for clip a.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    pub images: Vec<usize>,
    pub videos: Vec<Vec<usize>>,
    pub audios: Vec<usize>,
}

impl Counts {
    #[cfg(test)]
    pub(crate) fn images(images: &[usize]) -> Self {
        Self {
            images: images.to_vec(),
            ..Self::default()
        }
    }
}

/// The soft-token rows of one input's media, each kind back to back in placeholder
/// order (`[n, hidden]`, as the vision and audio functions produced them).
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Rows {
    pub images: Vec<f16>,
    pub videos: Vec<f16>,
    pub audios: Vec<f16>,
}

/// `text` with each `<|image|>` replaced by its image's block, each `<|video|>`
/// by the blocks of its frames (bracketed like images) and each `<|audio|>` by its
/// clip's block, the way the reference processor expands them; each kind is
/// consumed in text order.
pub(crate) fn expand_placeholders(text: &str, counts: &Counts) -> Result<String> {
    let mut out = String::with_capacity(text.len());
    let mut remaining = text;
    let (mut images, mut videos, mut audios) = (0, 0, 0);
    loop {
        let next = [
            (remaining.find(IMAGE_PLACEHOLDER), 0),
            (remaining.find(VIDEO_PLACEHOLDER), 1),
            (remaining.find(AUDIO_PLACEHOLDER), 2),
        ]
        .into_iter()
        .filter_map(|(position, kind)| position.map(|position| (position, kind)))
        .min();
        let Some((position, kind)) = next else {
            out.push_str(remaining);
            break;
        };
        out.push_str(&remaining[..position]);
        let too_many = |placeholder: &str, available: usize, what: &str| {
            InlError::InvalidInput(format!(
                "text has more {placeholder} placeholders than {what} ({available})"
            ))
        };
        match kind {
            0 => {
                let tokens = counts
                    .images
                    .get(images)
                    .ok_or_else(|| too_many(IMAGE_PLACEHOLDER, counts.images.len(), "images"))?;
                out.push_str(&block(IMAGE_OPEN, IMAGE_PLACEHOLDER, *tokens, IMAGE_CLOSE));
                images += 1;
                remaining = &remaining[position + IMAGE_PLACEHOLDER.len()..];
            }
            1 => {
                let frames = counts
                    .videos
                    .get(videos)
                    .ok_or_else(|| too_many(VIDEO_PLACEHOLDER, counts.videos.len(), "videos"))?;
                for &tokens in frames {
                    out.push_str(&block(IMAGE_OPEN, VIDEO_PLACEHOLDER, tokens, IMAGE_CLOSE));
                }
                videos += 1;
                remaining = &remaining[position + VIDEO_PLACEHOLDER.len()..];
            }
            _ => {
                let tokens = counts.audios.get(audios).ok_or_else(|| {
                    too_many(AUDIO_PLACEHOLDER, counts.audios.len(), "audio clips")
                })?;
                out.push_str(&block(AUDIO_OPEN, AUDIO_PLACEHOLDER, *tokens, AUDIO_CLOSE));
                audios += 1;
                remaining = &remaining[position + AUDIO_PLACEHOLDER.len()..];
            }
        }
    }
    for (placeholder, used, available, what) in [
        (IMAGE_PLACEHOLDER, images, counts.images.len(), "images"),
        (VIDEO_PLACEHOLDER, videos, counts.videos.len(), "videos"),
        (
            AUDIO_PLACEHOLDER,
            audios,
            counts.audios.len(),
            "audio clips",
        ),
    ] {
        if used != available {
            return Err(InlError::InvalidInput(format!(
                "text has {used} {placeholder} placeholders for {available} {what}"
            )));
        }
    }
    Ok(out)
}

/// The text of an input that has media and no text: one placeholder per image,
/// then per video, then per audio clip, joined with spaces (what the reference
/// joins).
pub(crate) fn placeholders_only(images: usize, videos: usize, audios: usize) -> String {
    std::iter::repeat_n(IMAGE_PLACEHOLDER, images)
        .chain(std::iter::repeat_n(VIDEO_PLACEHOLDER, videos))
        .chain(std::iter::repeat_n(AUDIO_PLACEHOLDER, audios))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Frames a video may contribute: the reference cap of 32, lowered when that
/// many blocks of `budget + 2` rows would not fit `max_length`; never zero.
pub(crate) fn video_frame_limit(max_length: usize, budget: usize) -> usize {
    (max_length / (budget + 2)).clamp(1, REFERENCE_MAX_FRAMES)
}

/// The `inputs_embeds` rows of `ids`: token rows from `table` (already scaled
/// by the package's `sqrt(512)`), and where an id is the image, video or audio
/// placeholder the next soft-token row of that kind in `rows`, used as the
/// vision and audio functions produced them (not scaled again).
pub(crate) fn assemble_rows(table: &TokenTable, ids: &[u32], rows: &Rows) -> Result<Vec<f16>> {
    let hidden = table.hidden();
    let check = |soft: &[f16], placeholder_id: u32, name: &str| -> Result<()> {
        if !soft.len().is_multiple_of(hidden) {
            return Err(InlError::InvalidInput(format!(
                "{} {name} soft-token values are not a whole number of {hidden}-wide rows",
                soft.len()
            )));
        }
        let available = soft.len() / hidden;
        let seen = ids.iter().filter(|&&id| id == placeholder_id).count();
        if seen != available {
            return Err(InlError::InvalidInput(format!(
                "text has {seen} {name} placeholders but the media produced {available} soft tokens"
            )));
        }
        Ok(())
    };
    check(&rows.images, IMAGE_PLACEHOLDER_ID, IMAGE_PLACEHOLDER)?;
    check(&rows.videos, VIDEO_PLACEHOLDER_ID, VIDEO_PLACEHOLDER)?;
    check(&rows.audios, AUDIO_PLACEHOLDER_ID, AUDIO_PLACEHOLDER)?;
    let mut out = vec![f16::ZERO; ids.len() * hidden];
    let (mut next_image, mut next_video, mut next_audio) = (0, 0, 0);
    for (&id, row) in ids.iter().zip(out.chunks_exact_mut(hidden)) {
        let take = |soft: &[f16], next: &mut usize, row: &mut [f16]| {
            row.copy_from_slice(&soft[*next * hidden..(*next + 1) * hidden]);
            *next += 1;
        };
        match id {
            IMAGE_PLACEHOLDER_ID => take(&rows.images, &mut next_image, row),
            VIDEO_PLACEHOLDER_ID => take(&rows.videos, &mut next_video, row),
            AUDIO_PLACEHOLDER_ID => take(&rows.audios, &mut next_audio, row),
            _ => table.gather(std::slice::from_ref(&id), row)?,
        }
    }
    Ok(out)
}

/// The package self-test's procedural image of `gx x gy` patches for
/// `budget`: pixels and `(x, y)` positions of the padded `[9B]` patch list.
/// (`gx * gy` must not exceed `9 * budget`; the caller checks.)
pub(crate) fn selftest_pattern(gx: usize, gy: usize, budget: usize) -> (Vec<f32>, Vec<i64>) {
    let patches = budget * POOL_KERNEL * POOL_KERNEL;
    let mut pixels = vec![0f32; patches * PATCH_VALUES];
    let mut positions = vec![-1i64; patches * 2];
    for py in 0..gy {
        for px in 0..gx {
            let patch = py * gx + px;
            if patch >= patches {
                return (pixels, positions);
            }
            for r in 0..16 {
                for c in 0..16 {
                    let (x, y) = (px * 16 + c, py * 16 + r);
                    for channel in 0..3 {
                        let value =
                            (5 * x + 3 * y + 70 * channel + 90 * ((x / 24 + y / 24) % 2)) % 256;
                        pixels[patch * PATCH_VALUES + (r * 16 + c) * 3 + channel] =
                            value as f32 / 255.0;
                    }
                }
            }
            positions[patch * 2] = px as i64;
            positions[patch * 2 + 1] = py as i64;
        }
    }
    (pixels, positions)
}

/// Cosine and relative Frobenius error of `actual` against `expected`.
pub(crate) fn digest_metrics(actual: &[f32], expected: &[f32]) -> (f64, f64) {
    let (mut dot, mut norm_a, mut norm_b, mut diff) = (0f64, 0f64, 0f64, 0f64);
    for (&a, &b) in actual.iter().zip(expected) {
        let (a, b) = (f64::from(a), f64::from(b));
        dot += a * b;
        norm_a += a * a;
        norm_b += b * b;
        diff += (a - b) * (a - b);
    }
    (
        dot / (norm_a.sqrt() * norm_b.sqrt()).max(f64::MIN_POSITIVE),
        diff.sqrt() / norm_b.sqrt().max(f64::MIN_POSITIVE),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::bf16;

    fn manifest() -> VisionManifest {
        serde_json::from_str(
            r#"{"package": "EmbeddingGemma2Vision", "default_budget": 280,
                "functions": {
                    "vision_70": {"max_tokens": 70, "patches": 630},
                    "vision_140": {"max_tokens": 140, "patches": 1260},
                    "vision_280": {"max_tokens": 280, "patches": 2520}}}"#,
        )
        .unwrap()
    }

    /// A position table whose entries say where they came from: axis 0 holds
    /// `x`, axis 1 holds `100 * y`, in the first channel only.
    fn labelled_table() -> PositionTable {
        let mut values = vec![f16::ZERO; 2 * TABLE_AXIS_ROWS * POSITION_WIDTH];
        for row in 0..TABLE_AXIS_ROWS {
            values[row * POSITION_WIDTH] = f16::from_f32(row as f32);
            values[(TABLE_AXIS_ROWS + row) * POSITION_WIDTH] = f16::from_f32(row as f32 * 0.5);
        }
        PositionTable::from_values(values).unwrap()
    }

    /// A budget-2 (18 patch) image of `cols x rows` real patches.
    fn image(cols: usize, rows: usize, budget: usize) -> PreprocessedImage {
        let max_patches = budget * 9;
        let mut pixel_values = vec![0f32; max_patches * PATCH_VALUES];
        let mut position_ids = vec![-1i64; max_patches * 2];
        for y in 0..rows {
            for x in 0..cols {
                let patch = y * cols + x;
                pixel_values[patch * PATCH_VALUES] = 0.5;
                position_ids[patch * 2] = x as i64;
                position_ids[patch * 2 + 1] = y as i64;
            }
        }
        PreprocessedImage {
            max_patches,
            real_patches: cols * rows,
            num_soft_tokens: cols * rows / 9,
            resized_height: rows * 16,
            resized_width: cols * 16,
            pixel_values,
            position_ids,
        }
    }

    fn pool_at(feed: &VisionFeed, budget: usize, token: usize, patch: usize) -> f32 {
        feed.pool[token * budget * 9 + patch].to_f32()
    }

    #[test]
    fn the_manifest_lists_the_budgets_and_the_function_of_each() {
        let manifest = manifest();
        assert_eq!(manifest.budgets(), [70, 140, 280]);
        assert_eq!(VisionManifest::function_name(140), "vision_140");
        let function = manifest.function(280).unwrap();
        assert_eq!((function.max_tokens, function.patches), (280, 2520));
    }

    #[test]
    fn a_budget_the_package_lacks_names_the_ones_it_has() {
        let error = manifest().function(560).unwrap_err().to_string();
        assert!(error.contains("560"), "{error}");
        assert!(error.contains("70, 140, 280"), "{error}");
    }

    #[test]
    fn a_function_that_breaks_the_nine_patches_per_token_contract_is_rejected() {
        let mut manifest = manifest();
        manifest.functions.get_mut("vision_70").unwrap().patches = 600;
        assert!(manifest.function(70).is_err());
    }

    #[test]
    fn the_position_table_is_exactly_two_axes_of_1024_rows() {
        assert!(PositionTable::from_values(vec![f16::ZERO; 10]).is_err());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(POSITION_TABLE_FILE);
        std::fs::write(&path, [0u8; 6]).unwrap();
        assert!(PositionTable::open(&path).is_err());
        let full = vec![0u8; 2 * TABLE_AXIS_ROWS * POSITION_WIDTH * 2];
        std::fs::write(&path, full).unwrap();
        assert!(PositionTable::open(&path).is_ok());
    }

    #[test]
    fn a_patch_embedding_is_the_x_row_plus_the_y_row() {
        let table = labelled_table();
        let mut out = vec![f16::ZERO; POSITION_WIDTH];
        table.embedding(7, 4, &mut out).unwrap();
        assert_eq!(out[0].to_f32(), 7.0 + 2.0);
        assert_eq!(out[1].to_f32(), 0.0);
        assert!(table.embedding(TABLE_AXIS_ROWS, 0, &mut out).is_err());
        assert!(table.embedding(0, TABLE_AXIS_ROWS, &mut out).is_err());
    }

    #[test]
    fn padding_patches_are_invalid_and_carry_no_position() {
        let table = labelled_table();
        let feed = feed(&image(3, 3, 2), 2, &table).unwrap();
        assert_eq!(feed.tokens, 1);
        let valid: Vec<f32> = feed.valid.iter().map(|v| v.to_f32()).collect();
        assert_eq!(&valid[..9], &[1.0; 9]);
        assert_eq!(&valid[9..], &[0.0; 9]);
        // Padding keeps -1 in `positions` and an all-zero position embedding.
        assert_eq!(feed.positions[9 * 2].to_f32(), -1.0);
        assert_eq!(feed.positions[9 * 2 + 1].to_f32(), -1.0);
        let padded = &feed.position_embeddings[9 * POSITION_WIDTH..10 * POSITION_WIDTH];
        assert!(padded.iter().all(|v| v.to_f32() == 0.0));
        // Real patches carry table[0][x] + table[1][y].
        let patch = 2 * 3 + 1; // x = 1, y = 2
        assert_eq!(
            feed.position_embeddings[patch * POSITION_WIDTH].to_f32(),
            1.0 + 1.0
        );
        assert_eq!(feed.patches[0].to_f32(), 0.5);
        assert_eq!(feed.patches.len(), 18 * PATCH_VALUES);
    }

    #[test]
    fn the_pool_averages_each_three_by_three_block_into_its_row_major_token() {
        let table = labelled_table();
        // Two blocks side by side: x 0..3 is token 0, x 3..6 is token 1.
        let wide = feed(&image(6, 3, 2), 2, &table).unwrap();
        assert_eq!(wide.tokens, 2);
        let third = f16::from_f32(1.0 / 9.0).to_f32();
        for patch in 0..18 {
            let x = patch % 6;
            let token = x / 3;
            assert_eq!(pool_at(&wide, 2, token, patch), third, "patch {patch}");
            assert_eq!(pool_at(&wide, 2, 1 - token, patch), 0.0, "patch {patch}");
        }
        // Two blocks one above the other: y 0..3 is token 0, y 3..6 token 1.
        let tall = feed(&image(3, 6, 2), 2, &table).unwrap();
        for patch in 0..18 {
            let token = (patch / 3) / 3;
            assert_eq!(pool_at(&tall, 2, token, patch), third, "patch {patch}");
        }
    }

    #[test]
    fn unused_pool_rows_and_padding_columns_stay_zero() {
        let table = labelled_table();
        let feed = feed(&image(3, 3, 2), 2, &table).unwrap();
        for patch in 0..18 {
            assert_eq!(pool_at(&feed, 2, 1, patch), 0.0);
            if patch >= 9 {
                assert_eq!(pool_at(&feed, 2, 0, patch), 0.0);
            }
        }
    }

    #[test]
    fn an_image_preprocessed_for_another_budget_is_rejected() {
        let error = feed(&image(3, 3, 2), 3, &labelled_table())
            .unwrap_err()
            .to_string();
        assert!(error.contains("budget"), "{error}");
    }

    #[test]
    fn a_patch_beyond_the_position_table_is_rejected() {
        let mut image = image(3, 3, 2);
        image.position_ids[0] = TABLE_AXIS_ROWS as i64;
        assert!(feed(&image, 2, &labelled_table()).is_err());
    }

    #[test]
    fn more_blocks_than_the_budget_has_tokens_is_rejected() {
        // 6 x 6 patches pool to 4 tokens: more than the 2 a budget-2 function returns.
        let mut image = image(6, 3, 2);
        image.position_ids[2 * 17 + 1] = 6;
        image.position_ids[2 * 17] = 5;
        assert!(feed(&image, 2, &labelled_table()).is_err());
    }

    #[test]
    fn each_placeholder_becomes_its_images_block_in_order() {
        let expanded =
            expand_placeholders("a <|image|> b <|image|> c", &Counts::images(&[2, 3])).unwrap();
        assert_eq!(
            expanded,
            "a <|image><|image|><|image|><image|> b <|image><|image|><|image|><|image|><image|> c"
        );
    }

    #[test]
    fn a_placeholder_without_an_image_or_an_image_without_one_is_an_error() {
        assert!(expand_placeholders("<|image|> <|image|>", &Counts::images(&[1])).is_err());
        assert!(expand_placeholders("no placeholder", &Counts::images(&[1])).is_err());
        assert_eq!(
            expand_placeholders("plain", &Counts::default()).unwrap(),
            "plain"
        );
    }

    #[test]
    fn an_input_with_images_and_no_text_is_its_placeholders_joined_by_spaces() {
        assert_eq!(placeholders_only(1, 0, 0), "<|image|>");
        assert_eq!(placeholders_only(3, 0, 0), "<|image|> <|image|> <|image|>");
    }

    fn token_table(dir: &Path, rows: usize, hidden: usize, scale: f32) -> TokenTable {
        let path = dir.join("embeddings.bf16");
        let bytes: Vec<u8> = (0..rows * hidden)
            .flat_map(|index| {
                bf16::from_f32((index / hidden) as f32 + 1.0)
                    .to_bits()
                    .to_le_bytes()
            })
            .collect();
        std::fs::write(&path, bytes).unwrap();
        TokenTable::open(&path, hidden, scale).unwrap()
    }

    #[test]
    fn soft_tokens_replace_the_placeholder_rows_and_nothing_else() {
        let dir = tempfile::tempdir().unwrap();
        let mut ids = vec![0u32, IMAGE_PLACEHOLDER_ID, IMAGE_PLACEHOLDER_ID, 2];
        // The table needs the placeholder id as a row too (the reference
        // tokenizer's id space), so make it big enough.
        let rows = IMAGE_PLACEHOLDER_ID as usize + 1;
        let table = token_table(dir.path(), rows, 2, 4.0);
        let soft: Vec<f16> = [10.0f32, 11.0, 20.0, 21.0]
            .iter()
            .map(|&v| f16::from_f32(v))
            .collect();
        let rows = assemble_rows(
            &table,
            &ids,
            &Rows {
                images: soft.clone(),
                ..Default::default()
            },
        )
        .unwrap();
        let got: Vec<f32> = rows.iter().map(|v| v.to_f32()).collect();
        // id 0 -> row value 1 * 4; id 2 -> row value 3 * 4; soft rows verbatim.
        assert_eq!(got, [4.0, 4.0, 10.0, 11.0, 20.0, 21.0, 12.0, 12.0]);
        // One soft row short, or one too many, is an error.
        assert!(assemble_rows(
            &table,
            &ids,
            &Rows {
                images: soft[..2].to_vec(),
                ..Default::default()
            }
        )
        .is_err());
        ids.push(IMAGE_PLACEHOLDER_ID);
        assert!(assemble_rows(
            &table,
            &ids,
            &Rows {
                images: soft.clone(),
                ..Default::default()
            }
        )
        .is_err());
    }

    #[test]
    fn a_video_placeholder_becomes_one_image_style_block_per_frame_in_order() {
        // Each frame is bracketed like an image but holds video placeholders.
        let expanded = expand_placeholders(
            "a <|video|> b",
            &Counts {
                videos: vec![vec![2, 1]],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            expanded,
            "a <|image><|video|><|video|><image|><|image><|video|><image|> b"
        );
    }

    #[test]
    fn images_and_videos_consume_their_own_lists_in_text_order() {
        let expanded = expand_placeholders(
            "<|video|> then <|image|> then <|video|>",
            &Counts {
                images: vec![1],
                videos: vec![vec![1], vec![2]],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            expanded,
            "<|image><|video|><image|> then <|image><|image|><image|> then <|image><|video|><|video|><image|>"
        );
    }

    #[test]
    fn video_placeholders_and_videos_must_match_each_other() {
        let one_video = Counts {
            videos: vec![vec![1]],
            ..Default::default()
        };
        assert!(expand_placeholders("<|video|>", &Counts::default()).is_err());
        assert!(expand_placeholders("no placeholder", &one_video).is_err());
        assert!(expand_placeholders("<|video|> <|video|>", &one_video).is_err());
    }

    #[test]
    fn an_input_with_media_and_no_text_lists_images_then_videos() {
        assert_eq!(placeholders_only(0, 1, 0), "<|video|>");
        assert_eq!(placeholders_only(1, 2, 0), "<|image|> <|video|> <|video|>");
    }

    #[test]
    fn image_and_video_soft_tokens_fill_their_own_placeholders() {
        let dir = tempfile::tempdir().unwrap();
        let rows = VIDEO_PLACEHOLDER_ID as usize + 1;
        let table = token_table(dir.path(), rows, 2, 4.0);
        let soft =
            |values: &[f32]| -> Vec<f16> { values.iter().map(|&v| f16::from_f32(v)).collect() };
        let ids = [
            0u32,
            VIDEO_PLACEHOLDER_ID,
            IMAGE_PLACEHOLDER_ID,
            VIDEO_PLACEHOLDER_ID,
            2,
        ];
        let both = Rows {
            images: soft(&[7.0, 7.5]),
            videos: soft(&[1.0, 1.5, 2.0, 2.5]),
            ..Default::default()
        };
        let got = assemble_rows(&table, &ids, &both).unwrap();
        let got: Vec<f32> = got.iter().map(|v| v.to_f32()).collect();
        // video rows in order around the image row; token rows scaled.
        assert_eq!(got, [4.0, 4.0, 1.0, 1.5, 7.0, 7.5, 2.0, 2.5, 12.0, 12.0]);
        // A short pool of either kind is an error, not a silent reuse.
        let short = Rows {
            images: soft(&[7.0, 7.5]),
            videos: soft(&[1.0, 1.5]),
            ..Default::default()
        };
        assert!(assemble_rows(&table, &ids, &short).is_err());
        let no_images = Rows {
            videos: soft(&[1.0, 1.5, 2.0, 2.5]),
            ..Default::default()
        };
        assert!(assemble_rows(&table, &ids, &no_images).is_err());
    }

    #[test]
    fn a_video_keeps_the_reference_frame_cap_unless_its_blocks_would_not_fit() {
        // 32 frames, the reference cap, when the context holds them.
        assert_eq!(video_frame_limit(8192, 140), 32);
        // Lowered when 32 blocks of (budget + 2) rows exceed the context.
        assert_eq!(video_frame_limit(8192, 280), 29);
        assert_eq!(video_frame_limit(300, 140), 2);
        // Never zero.
        assert_eq!(video_frame_limit(10, 280), 1);
    }

    #[test]
    fn an_audio_placeholder_becomes_one_audio_block() {
        // Audio is bracketed by its own start and end tokens.
        let expanded = expand_placeholders(
            "a <|audio|> b <|image|>",
            &Counts {
                images: vec![1],
                audios: vec![3],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            expanded,
            "a <|audio><|audio|><|audio|><|audio|><audio|> b <|image><|image|><image|>"
        );
        assert!(expand_placeholders("<|audio|>", &Counts::default()).is_err());
        assert!(expand_placeholders(
            "none",
            &Counts {
                audios: vec![1],
                ..Default::default()
            }
        )
        .is_err());
    }

    #[test]
    fn media_without_text_lists_images_then_videos_then_audio() {
        assert_eq!(placeholders_only(0, 0, 1), "<|audio|>");
        assert_eq!(
            placeholders_only(1, 1, 2),
            "<|image|> <|video|> <|audio|> <|audio|>"
        );
    }

    #[test]
    fn audio_soft_tokens_fill_the_audio_placeholders_beside_the_other_kinds() {
        let dir = tempfile::tempdir().unwrap();
        let rows = AUDIO_PLACEHOLDER_ID as usize + 1;
        let table = token_table(dir.path(), rows, 2, 4.0);
        let soft =
            |values: &[f32]| -> Vec<f16> { values.iter().map(|&v| f16::from_f32(v)).collect() };
        let ids = [
            0u32,
            AUDIO_PLACEHOLDER_ID,
            IMAGE_PLACEHOLDER_ID,
            AUDIO_PLACEHOLDER_ID,
            2,
        ];
        let all = Rows {
            images: soft(&[7.0, 7.5]),
            audios: soft(&[1.0, 1.5, 2.0, 2.5]),
            ..Default::default()
        };
        let got: Vec<f32> = assemble_rows(&table, &ids, &all)
            .unwrap()
            .iter()
            .map(|v| v.to_f32())
            .collect();
        assert_eq!(got, [4.0, 4.0, 1.0, 1.5, 7.0, 7.5, 2.0, 2.5, 12.0, 12.0]);
        // One audio row short is an error.
        let short = Rows {
            images: soft(&[7.0, 7.5]),
            audios: soft(&[1.0, 1.5]),
            ..Default::default()
        };
        assert!(assemble_rows(&table, &ids, &short).is_err());
    }

    #[test]
    fn the_selftest_image_follows_the_package_formula() {
        let (pixels, positions) = selftest_pattern(2, 1, 2);
        assert_eq!(pixels.len(), 18 * PATCH_VALUES);
        assert_eq!(positions.len(), 18 * 2);
        assert_eq!(&positions[..4], &[0, 0, 1, 0]);
        assert!(positions[4..].iter().all(|&p| p == -1));
        // r = 0, c = 0, ch = 0 at X = 0, Y = 0: 0. r = 0, c = 1, ch = 2 at
        // X = 1: (5 + 140) % 256 = 145 (no 24-pixel stripe yet).
        assert_eq!(pixels[0], 0.0);
        assert_eq!(pixels[3 + 2], 145.0 / 255.0);
        // The 24 px stripe flips parity: X = 24 (patch 1, c = 8), Y = 0, ch = 0:
        // (120 + 90) % 256 = 210.
        assert_eq!(pixels[PATCH_VALUES + 8 * 3], 210.0 / 255.0);
        // Padding patches are zero.
        assert!(pixels[2 * PATCH_VALUES..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn digest_metrics_are_cosine_and_relative_frobenius_error() {
        let (cos, rel) = digest_metrics(&[3.0, 4.0], &[3.0, 4.0]);
        assert!((cos - 1.0).abs() < 1e-12 && rel == 0.0);
        let (cos, rel) = digest_metrics(&[0.0, 5.0], &[5.0, 0.0]);
        assert!(cos.abs() < 1e-12);
        assert!((rel - 2f64.sqrt()).abs() < 1e-12);
    }
}
