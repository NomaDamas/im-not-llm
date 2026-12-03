//! The host half of the EmbeddingGemma 2 audio functions of an ANE audio package.
//!
//! `audio_{S}` takes a clip's log-mel frames (4 S of them, zero past the clip) and three masks the host builds,
//! and returns `S` soft tokens of the text tower's width, the first `tokens` of which are the clip's. The log-mel
//! features themselves are computed by `inl-vision` (the same code the Metal engine runs); everything here is plain
//! Rust, so the contract is tested on any machine.

use half::f16;
use inl_core::{InlError, Result};
use serde::Deserialize;
use std::collections::BTreeMap;

/// Log-mel bins of a frame.
pub(crate) const MEL_BINS: usize = 128;
/// Width of one soft token (the text tower's hidden size).
pub(crate) const TOKEN_WIDTH: usize = 512;
/// Frames each frame attends to: itself and the 11 before it.
pub(crate) const WINDOW: usize = 12;
/// The additive mask value of a hidden key (fp16 safe).
const HIDDEN: f32 = -1e4;

/// `manifest.json` → `audio`.
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct AudioManifest {
    /// The `.mlpackage` family name in `packages`.
    pub package: String,
    /// Functions by name (`audio_125`, ...).
    pub functions: BTreeMap<String, AudioFunction>,
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
pub(crate) struct AudioFunction {
    /// Soft tokens the function returns rows for (`S`).
    pub tokens: usize,
    /// Log-mel frames it takes (`4 S`).
    pub frames: usize,
}

/// One clip's log-mel frames, `[frames, 128]` row-major; rows from `valid` on are zero.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AudioInput<'a> {
    pub data: &'a [f32],
    pub frames: usize,
    pub valid: usize,
}

/// The inputs of `audio_{S}` for one clip (`band` is constant: see [`band`]).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AudioFeed {
    /// `[4 S, 128]`.
    pub features: Vec<f16>,
    /// `[2 S]`: 1 for the first `ceil(valid / 2)` rows.
    pub keep1: Vec<f16>,
    /// `[S, S]`: 0 where `0 <= t - s < 12` and `s < tokens`, else -10000.
    pub bias: Vec<f16>,
    /// Soft tokens the clip produces.
    pub tokens: usize,
}

/// Soft tokens a clip of `valid` real frames produces: two stride-2 convolutions.
pub(crate) fn tokens_of(valid: usize) -> usize {
    valid.div_ceil(2).div_ceil(2)
}

impl AudioManifest {
    pub(crate) fn function_name(tokens: usize) -> String {
        format!("audio_{tokens}")
    }

    /// The smallest function that holds `tokens` soft tokens, as `(name, function)`.
    pub(crate) fn function_for(&self, tokens: usize) -> Result<(String, AudioFunction)> {
        let by_size = self.functions_by_size();
        by_size
            .iter()
            .find(|(_, function)| function.tokens >= tokens)
            .cloned()
            .ok_or_else(|| {
                InlError::InvalidInput(format!(
                    "a clip of {tokens} soft tokens is longer than the longest audio function ({})",
                    by_size.last().map_or(0, |(_, function)| function.tokens)
                ))
            })
    }

    /// Every function, smallest first.
    pub(crate) fn functions_by_size(&self) -> Vec<(String, AudioFunction)> {
        let mut functions: Vec<_> = self
            .functions
            .iter()
            .map(|(name, function)| (name.clone(), *function))
            .collect();
        functions.sort_by_key(|(_, function)| function.tokens);
        functions
    }
}

/// `band[d, t, s] = 1` where `t - s == d`: the diagonals the relative-position term lands on
/// (`[12, S, S]` fp16, a constant of the function).
pub(crate) fn band(tokens: usize) -> Vec<f16> {
    let mut band = vec![f16::ZERO; WINDOW * tokens * tokens];
    for distance in 0..WINDOW.min(tokens) {
        for t in distance..tokens {
            band[(distance * tokens + t) * tokens + (t - distance)] = f16::ONE;
        }
    }
    band
}

/// The inputs of `function` for `input`.
pub(crate) fn feed(input: &AudioInput<'_>, function: &AudioFunction) -> Result<AudioFeed> {
    let AudioInput {
        data,
        frames,
        valid,
    } = *input;
    if data.len() != frames * MEL_BINS {
        return Err(InlError::InvalidInput(format!(
            "{} log-mel values are not {frames} frames of {MEL_BINS} bins",
            data.len()
        )));
    }
    if valid > frames || valid > function.frames {
        return Err(InlError::InvalidInput(format!(
            "a clip of {valid} real frames does not fit a function of {} frames",
            function.frames
        )));
    }
    // The extractor may end a clip with one more frame than it has real ones (zero, over the
    // end padding); a function of exactly the clip's length has no room for it.
    if data[function.frames.min(frames) * MEL_BINS..]
        .iter()
        .any(|&value| value != 0.0)
    {
        return Err(InlError::InvalidInput(format!(
            "frames past the clip's {valid} real ones are not zero, and the function holds {} frames",
            function.frames
        )));
    }
    let kept = frames.min(function.frames);
    let mut features = vec![f16::ZERO; function.frames * MEL_BINS];
    for (target, &value) in features.iter_mut().zip(&data[..kept * MEL_BINS]) {
        *target = f16::from_f32(value);
    }
    let tokens = tokens_of(valid);
    let mut keep1 = vec![f16::ZERO; function.frames / 2];
    keep1[..valid.div_ceil(2)].fill(f16::ONE);
    let size = function.tokens;
    let mut bias = vec![f16::from_f32(HIDDEN); size * size];
    for t in 0..size {
        for s in t.saturating_sub(WINDOW - 1)..=t {
            if s < tokens {
                bias[t * size + s] = f16::ZERO;
            }
        }
    }
    Ok(AudioFeed {
        features,
        keep1,
        bias,
        tokens,
    })
}

/// `tokens @ digest`: `[n, 512] x [512, 8] -> [n, 8]`, in f32.
pub(crate) fn project(tokens: &[f16], digest: &[f32]) -> Vec<f32> {
    let columns = digest.len() / TOKEN_WIDTH;
    let mut out = vec![0f32; tokens.len() / TOKEN_WIDTH * columns];
    for (row, token) in tokens.as_chunks::<TOKEN_WIDTH>().0.iter().enumerate() {
        for (k, value) in token.iter().enumerate() {
            let value = value.to_f32();
            for column in 0..columns {
                out[row * columns + column] += value * digest[k * columns + column];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest() -> AudioManifest {
        serde_json::from_str(
            r#"{"package": "EmbeddingGemma2Audio", "functions": {
                "audio_750": {"tokens": 750, "frames": 3000},
                "audio_125": {"tokens": 125, "frames": 500},
                "audio_500": {"tokens": 500, "frames": 2000},
                "audio_250": {"tokens": 250, "frames": 1000}}}"#,
        )
        .unwrap()
    }

    /// A function of `tokens` soft tokens (`4 * tokens` frames), for tests.
    fn function(tokens: usize) -> AudioFunction {
        AudioFunction {
            tokens,
            frames: 4 * tokens,
        }
    }

    /// `frames` rows of the value `v`, the first `valid` of them real.
    fn rows(frames: usize, valid: usize, v: f32) -> Vec<f32> {
        (0..frames * MEL_BINS)
            .map(|i| if i / MEL_BINS < valid { v } else { 0.0 })
            .collect()
    }

    fn f(values: &[f16]) -> Vec<f32> {
        values.iter().map(|v| v.to_f32()).collect()
    }

    #[test]
    fn tokens_follow_two_stride_two_convolutions() {
        // The fixture clip: 329 real frames give 83 tokens; a 30 s clip gives 750.
        assert_eq!(tokens_of(329), 83);
        assert_eq!(tokens_of(2999), 750);
        assert_eq!(tokens_of(3000), 750);
        assert_eq!((tokens_of(1), tokens_of(4), tokens_of(5)), (1, 1, 2));
    }

    #[test]
    fn the_smallest_function_that_holds_the_tokens_is_chosen() {
        let m = manifest();
        let name = |tokens| m.function_for(tokens).unwrap().0;
        assert_eq!(name(1), "audio_125");
        assert_eq!(name(83), "audio_125");
        assert_eq!(name(125), "audio_125");
        assert_eq!(name(126), "audio_250");
        assert_eq!(name(501), "audio_750");
        assert_eq!(name(750), "audio_750");
        assert_eq!(m.function_for(750).unwrap().1, function(750));
        let error = m.function_for(751).unwrap_err().to_string();
        assert!(error.contains("750"), "{error}");
        assert_eq!(AudioManifest::function_name(250), "audio_250");
    }

    #[test]
    fn the_functions_are_listed_smallest_first() {
        let sizes: Vec<usize> = manifest()
            .functions_by_size()
            .iter()
            .map(|(_, f)| f.tokens)
            .collect();
        assert_eq!(sizes, [125, 250, 500, 750]);
    }

    #[test]
    fn the_band_puts_each_distance_on_its_own_diagonal() {
        let s = 5;
        let band = band(s);
        assert_eq!(band.len(), WINDOW * s * s);
        for d in 0..WINDOW {
            for t in 0..s {
                for u in 0..s {
                    let want = if t >= u && t - u == d { 1.0 } else { 0.0 };
                    assert_eq!(
                        band[(d * s + t) * s + u].to_f32(),
                        want,
                        "d={d} t={t} s={u}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_bias_shows_only_the_window_and_only_real_keys() {
        // 16 tokens (64 frames); a clip of 50 real frames has ceil(25 / 2) = 13 tokens.
        let function = function(16);
        let data = rows(64, 50, 1.0);
        let feed = feed(
            &AudioInput {
                data: &data,
                frames: 64,
                valid: 50,
            },
            &function,
        )
        .unwrap();
        assert_eq!(feed.tokens, 13);
        let bias = f(&feed.bias);
        for t in 0..16 {
            for s in 0..16 {
                let visible = t >= s && t - s < WINDOW && s < 13;
                let want = if visible { 0.0 } else { HIDDEN };
                assert_eq!(bias[t * 16 + s], want, "t={t} s={s}");
            }
        }
    }

    #[test]
    fn keep1_marks_the_first_half_of_the_real_frames_rounded_up() {
        let function = function(16);
        let data = rows(64, 29, 1.0);
        let feed = feed(
            &AudioInput {
                data: &data,
                frames: 64,
                valid: 29,
            },
            &function,
        )
        .unwrap();
        let keep = f(&feed.keep1);
        assert_eq!(keep.len(), 32);
        assert_eq!(keep.iter().filter(|&&k| k == 1.0).count(), 15);
        assert!(keep[..15].iter().all(|&k| k == 1.0));
        assert!(keep[15..].iter().all(|&k| k == 0.0));
    }

    #[test]
    fn a_short_clip_is_padded_with_zero_frames_to_the_function_length() {
        let function = function(16);
        let data = rows(20, 19, 0.5);
        let feed = feed(
            &AudioInput {
                data: &data,
                frames: 20,
                valid: 19,
            },
            &function,
        )
        .unwrap();
        assert_eq!(feed.features.len(), 64 * MEL_BINS);
        let values = f(&feed.features);
        assert!(values[..19 * MEL_BINS].iter().all(|&v| v == 0.5));
        assert!(values[19 * MEL_BINS..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn a_trailing_zero_frame_past_the_function_is_dropped_but_a_real_one_is_not() {
        // 64 real frames fill a 16-token function; the extractor's extra padding frame is zero.
        let function = function(16);
        let data = rows(65, 64, 1.0);
        let input = AudioInput {
            data: &data,
            frames: 65,
            valid: 64,
        };
        assert_eq!(feed(&input, &function).unwrap().tokens, 16);
        // The same, but the frame past the function is not padding: an inconsistent input.
        let mut data = rows(65, 64, 1.0);
        data[64 * MEL_BINS] = 3.0;
        let input = AudioInput {
            data: &data,
            frames: 65,
            valid: 64,
        };
        assert!(feed(&input, &function).is_err());
    }

    #[test]
    fn a_clip_longer_than_the_function_is_refused() {
        let function = function(16);
        let data = rows(68, 68, 1.0);
        let input = AudioInput {
            data: &data,
            frames: 68,
            valid: 68,
        };
        assert!(feed(&input, &function).is_err());
        // And a buffer that does not match its stated frame count.
        let short = rows(10, 10, 1.0);
        assert!(feed(
            &AudioInput {
                data: &short,
                frames: 20,
                valid: 10
            },
            &function
        )
        .is_err());
    }

    #[test]
    fn the_projection_is_a_matrix_product_in_f32() {
        // Two tokens of width 512 with ones in the first two channels; a digest whose
        // first two rows are [1, 0, ...] and [0, 2, ...].
        let mut tokens = vec![f16::ZERO; 2 * TOKEN_WIDTH];
        tokens[0] = f16::from_f32(3.0);
        tokens[1] = f16::from_f32(5.0);
        tokens[TOKEN_WIDTH] = f16::from_f32(-1.0);
        let mut digest = vec![0f32; TOKEN_WIDTH * 8];
        digest[0] = 1.0;
        digest[8 + 1] = 2.0;
        let out = project(&tokens, &digest);
        assert_eq!(out.len(), 16);
        assert_eq!((out[0], out[1]), (3.0, 10.0));
        assert_eq!((out[8], out[9]), (-1.0, 0.0));
    }
}
