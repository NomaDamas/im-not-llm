use inl_core::{InlError, Result};
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use serde::Deserialize;
use std::f64::consts::PI;
use std::process::{Command, Stdio};
use std::sync::Arc;

pub const SAMPLE_RATE: usize = 16_000;
pub const N_FFT: usize = 400;
pub const HOP_LENGTH: usize = 160;
pub const CHUNK_SECONDS: usize = 30;
pub const CHUNK_SAMPLES: usize = CHUNK_SECONDS * SAMPLE_RATE;
pub const N_FRAMES: usize = CHUNK_SAMPLES / HOP_LENGTH;
pub const DEFAULT_N_MELS: usize = 80;
pub const SILENCE_RMS_THRESHOLD: f32 = 1e-4;

pub fn decode_audio(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.is_empty() {
        return Err(InlError::InvalidInput("audio payload is empty".to_string()));
    }
    if is_wav(bytes) {
        if let Ok(samples) = decode_wav_pcm(bytes) {
            return Ok(samples);
        }
    }
    decode_with_ffmpeg(bytes)
}

fn is_wav(bytes: &[u8]) -> bool {
    bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE"
}

fn read_u16_le(bytes: &[u8], offset: usize) -> Option<u16> {
    let slice = bytes.get(offset..offset + 2)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice = bytes.get(offset..offset + 4)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

pub fn decode_wav_pcm(bytes: &[u8]) -> Result<Vec<f32>> {
    if !is_wav(bytes) {
        return Err(InlError::InvalidInput("not a RIFF WAVE stream".to_string()));
    }
    let mut offset = 12usize;
    let mut audio_format = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while offset + 8 <= bytes.len() {
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_size = read_u32_le(bytes, offset + 4).unwrap_or(0) as usize;
        let payload_start = offset + 8;
        let payload_end = if chunk_id == b"data"
            && (chunk_size == 0 || payload_start + chunk_size > bytes.len())
        {
            bytes.len()
        } else {
            (payload_start + chunk_size).min(bytes.len())
        };
        let payload = &bytes[payload_start..payload_end];

        if chunk_id == b"fmt " && payload.len() >= 16 {
            audio_format = read_u16_le(payload, 0).unwrap_or(0);
            channels = read_u16_le(payload, 2).unwrap_or(0);
            sample_rate = read_u32_le(payload, 4).unwrap_or(0);
            bits_per_sample = read_u16_le(payload, 14).unwrap_or(0);
            if audio_format == 0xFFFE && payload.len() >= 40 {
                audio_format = read_u16_le(payload, 24).unwrap_or(0);
            }
        } else if chunk_id == b"data" {
            data_slice = Some(payload);
            break;
        }

        let padded = chunk_size + (chunk_size & 1);
        offset = match payload_start.checked_add(padded) {
            Some(next) if next > offset => next,
            _ => break,
        };
    }

    let raw =
        data_slice.ok_or_else(|| InlError::InvalidInput("WAV missing data chunk".to_string()))?;
    if channels == 0 || sample_rate == 0 {
        return Err(InlError::InvalidInput(
            "WAV missing valid fmt chunk".to_string(),
        ));
    }
    let ch = channels as usize;
    let mono: Vec<f32> = match (audio_format, bits_per_sample) {
        (1, 16) => {
            if ch == 1 {
                raw.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&b| i16::from_le_bytes(b) as f32 / 32768.0)
                    .collect()
            } else {
                let frame_bytes = 2 * ch;
                let inv = 1.0 / (32768.0 * ch as f32);
                raw.chunks_exact(frame_bytes)
                    .map(|frame| {
                        let sum: f32 = frame
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|&b| i16::from_le_bytes(b) as f32)
                            .sum();
                        sum * inv
                    })
                    .collect()
            }
        }
        (1, 24) => {
            let frame_bytes = 3 * ch;
            let inv = 1.0 / (8_388_608.0 * ch as f32);
            raw.chunks_exact(frame_bytes)
                .map(|frame| {
                    let sum: f32 = frame
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .map(|&b| {
                            let val = (i32::from(b[0])
                                | (i32::from(b[1]) << 8)
                                | (i32::from(b[2]) << 16))
                                << 8
                                >> 8;
                            val as f32
                        })
                        .sum();
                    sum * inv
                })
                .collect()
        }
        (1, 32) => {
            let frame_bytes = 4 * ch;
            let inv = 1.0 / (2_147_483_648.0 * ch as f32);
            raw.chunks_exact(frame_bytes)
                .map(|frame| {
                    let sum: f32 = frame
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&b| i32::from_le_bytes(b) as f32)
                        .sum();
                    sum * inv
                })
                .collect()
        }
        (1, 8) => {
            let inv = 1.0 / (128.0 * ch as f32);
            raw.chunks_exact(ch)
                .map(|frame| {
                    let sum: f32 = frame.iter().map(|&b| f32::from(b) - 128.0).sum();
                    sum * inv
                })
                .collect()
        }
        (3, 32) => {
            let frame_bytes = 4 * ch;
            let inv = 1.0 / ch as f32;
            raw.chunks_exact(frame_bytes)
                .map(|frame| {
                    let sum: f32 = frame
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&b| f32::from_le_bytes(b))
                        .sum();
                    (sum * inv).clamp(-1.0, 1.0)
                })
                .collect()
        }
        _ => {
            return Err(InlError::InvalidInput(format!(
                "unsupported WAV format {audio_format} / {bits_per_sample}-bit"
            )));
        }
    };

    if sample_rate as usize == SAMPLE_RATE {
        Ok(mono)
    } else {
        Ok(resample_linear(&mono, sample_rate as usize, SAMPLE_RATE))
    }
}

pub fn resample_linear(samples: &[f32], src_rate: usize, dst_rate: usize) -> Vec<f32> {
    if samples.is_empty() || src_rate == 0 || dst_rate == 0 {
        return Vec::new();
    }
    if src_rate == dst_rate {
        return samples.to_vec();
    }
    let out_len = ((samples.len() as u128 * dst_rate as u128) / src_rate as u128) as usize;
    if out_len == 0 {
        return Vec::new();
    }
    let ratio = src_rate as f64 / dst_rate as f64;
    let last = samples.len() - 1;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = (pos as usize).min(last);
        let next = (idx + 1).min(last);
        let frac = (pos - idx as f64) as f32;
        out.push(samples[idx] + (samples[next] - samples[idx]) * frac);
    }
    out
}

fn ffmpeg_binary() -> String {
    std::env::var("INL_FFMPEG")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| "ffmpeg".to_string())
}

fn decode_with_ffmpeg(bytes: &[u8]) -> Result<Vec<f32>> {
    let ffmpeg = ffmpeg_binary();
    let dir = tempfile::tempdir().map_err(InlError::Io)?;
    let input = dir.path().join("input");
    std::fs::write(&input, bytes)?;
    let output = Command::new(&ffmpeg)
        .args(["-v", "error", "-i"])
        .arg(&input)
        .args(["-vn", "-ac", "1", "-ar", &SAMPLE_RATE.to_string()])
        .args(["-f", "f32le", "-"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|error| InlError::Inference(format!("failed to run {ffmpeg}: {error}")))?;
    if !output.status.success() {
        return Err(InlError::InvalidInput(format!(
            "ffmpeg could not decode the audio: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    Ok(output
        .stdout
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect())
}

pub fn rms_energy(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

pub fn is_silent(samples: &[f32]) -> bool {
    rms_energy(samples) < SILENCE_RMS_THRESHOLD
}

pub fn duration_seconds(samples: &[f32]) -> f64 {
    samples.len() as f64 / SAMPLE_RATE as f64
}

#[derive(Deserialize)]
struct PreprocessorConfig {
    feature_size: Option<usize>,
    mel_filters: Option<Vec<Vec<f64>>>,
}

struct SparseMelBand {
    start: usize,
    weights: Vec<f32>,
}

pub struct MelSpectrogram {
    n_mels: usize,
    bands: Vec<SparseMelBand>,
    hann_window: Vec<f64>,
    fft: Arc<dyn Fft<f64>>,
}

impl MelSpectrogram {
    pub fn new(n_mels: usize) -> Self {
        let filters = slaney_mel_filters(SAMPLE_RATE, N_FFT, n_mels);
        Self::with_filters(n_mels, filters)
    }

    pub fn from_preprocessor_bytes(bytes: &[u8], fallback_n_mels: usize) -> Result<Self> {
        let parsed: PreprocessorConfig = serde_json::from_slice(bytes).map_err(|error| {
            InlError::Config(format!("preprocessor_config.json parse failed: {error}"))
        })?;
        let n_mels = parsed.feature_size.unwrap_or(fallback_n_mels);
        let n_freqs = N_FFT / 2 + 1;
        if let Some(matrix) = parsed.mel_filters {
            if matrix.len() == n_mels && matrix.iter().all(|row| row.len() == n_freqs) {
                let mut flat = Vec::with_capacity(n_mels * n_freqs);
                for row in matrix {
                    flat.extend(row.into_iter().map(|v| v as f32));
                }
                return Ok(Self::with_filters(n_mels, flat));
            }
        }
        Ok(Self::new(n_mels))
    }

    fn with_filters(n_mels: usize, filters: Vec<f32>) -> Self {
        let n_freqs = N_FFT / 2 + 1;
        let mut bands = Vec::with_capacity(n_mels);
        for m in 0..n_mels {
            let row = &filters[m * n_freqs..(m + 1) * n_freqs];
            let first = row.iter().position(|&w| w != 0.0).unwrap_or(0);
            let last = row.iter().rposition(|&w| w != 0.0).map_or(first, |i| i + 1);
            bands.push(SparseMelBand {
                start: first,
                weights: row[first..last].to_vec(),
            });
        }
        let hann_window: Vec<f64> = (0..N_FFT)
            .map(|n| 0.5 - 0.5 * (2.0 * PI * n as f64 / N_FFT as f64).cos())
            .collect();
        let fft = FftPlanner::<f64>::new().plan_fft_forward(N_FFT);
        Self {
            n_mels,
            bands,
            hann_window,
            fft,
        }
    }

    pub fn n_mels(&self) -> usize {
        self.n_mels
    }

    pub fn compute_chunk(&self, samples: &[f32]) -> Vec<f32> {
        let copy_len = samples.len().min(CHUNK_SAMPLES);
        let pad = N_FFT / 2;
        let active_frames = if copy_len == 0 {
            0
        } else {
            ((copy_len + pad) / HOP_LENGTH + 2).min(N_FRAMES)
        };
        let reflect_need = if active_frames == 0 {
            0
        } else {
            (active_frames - 1) * HOP_LENGTH + N_FFT
        };
        let mut reflected = vec![0.0f64; reflect_need];
        for (i, slot) in reflected.iter_mut().enumerate().take(pad.min(reflect_need)) {
            let src = pad - i;
            *slot = if src < copy_len {
                f64::from(samples[src])
            } else {
                0.0
            };
        }
        let body_end = (pad + copy_len).min(reflect_need);
        for pos in pad..body_end {
            reflected[pos] = f64::from(samples[pos - pad]);
        }
        if copy_len == CHUNK_SAMPLES && reflect_need > pad + CHUNK_SAMPLES {
            for i in 0..(reflect_need - pad - CHUNK_SAMPLES) {
                reflected[pad + CHUNK_SAMPLES + i] = f64::from(samples[CHUNK_SAMPLES - 2 - i]);
            }
        }

        let n_freqs = N_FFT / 2 + 1;
        let zero_log = 1e-10f32.log10();
        let mut log_spec = vec![zero_log; self.n_mels * N_FRAMES];
        let mut buffer = vec![Complex::new(0.0f64, 0.0f64); N_FFT];
        let mut power = vec![0.0f32; n_freqs];
        let mut max_val = zero_log;

        for frame in 0..active_frames {
            let start = frame * HOP_LENGTH;
            for n in 0..N_FFT {
                buffer[n] = Complex::new(reflected[start + n] * self.hann_window[n], 0.0);
            }
            self.fft.process(&mut buffer);
            for k in 0..n_freqs {
                let c = buffer[k];
                power[k] = (c.re * c.re + c.im * c.im) as f32;
            }
            for (mel, band) in self.bands.iter().enumerate() {
                let mut acc = 0.0f32;
                let p_slice = &power[band.start..band.start + band.weights.len()];
                for (&w, &p) in band.weights.iter().zip(p_slice.iter()) {
                    acc += w * p;
                }
                let val = acc.max(1e-10).log10();
                if val > max_val {
                    max_val = val;
                }
                log_spec[mel * N_FRAMES + frame] = val;
            }
        }

        let floor = max_val - 8.0;
        let scale = 0.25f32;
        for val in &mut log_spec {
            *val = (val.max(floor) + 4.0) * scale;
        }
        log_spec
    }
}

fn hz_to_mel_slaney(hz: f64) -> f64 {
    let f_min = 0.0;
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = (min_log_hz - f_min) / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if hz >= min_log_hz {
        min_log_mel + (hz / min_log_hz).ln() / logstep
    } else {
        (hz - f_min) / f_sp
    }
}

fn mel_to_hz_slaney(mel: f64) -> f64 {
    let f_min = 0.0;
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = (min_log_hz - f_min) / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if mel >= min_log_mel {
        min_log_hz * (logstep * (mel - min_log_mel)).exp()
    } else {
        f_min + f_sp * mel
    }
}

pub fn slaney_mel_filters(sample_rate: usize, n_fft: usize, n_mels: usize) -> Vec<f32> {
    let n_freqs = n_fft / 2 + 1;
    let f_max = sample_rate as f64 / 2.0;
    let min_mel = hz_to_mel_slaney(0.0);
    let max_mel = hz_to_mel_slaney(f_max);
    let mel_pts: Vec<f64> = (0..n_mels + 2)
        .map(|i| mel_to_hz_slaney(min_mel + (max_mel - min_mel) * i as f64 / (n_mels + 1) as f64))
        .collect();
    let fft_freqs: Vec<f64> = (0..n_freqs)
        .map(|k| f_max * k as f64 / (n_freqs - 1) as f64)
        .collect();
    let mut weights = vec![0.0f32; n_mels * n_freqs];
    for m in 0..n_mels {
        let f_left = mel_pts[m];
        let f_center = mel_pts[m + 1];
        let f_right = mel_pts[m + 2];
        let enorm = 2.0 / (f_right - f_left);
        for k in 0..n_freqs {
            let f = fft_freqs[k];
            let lower = (f - f_left) / (f_center - f_left);
            let upper = (f_right - f) / (f_right - f_center);
            let w = lower.min(upper).max(0.0) * enorm;
            weights[m * n_freqs + k] = w as f32;
        }
    }
    weights
}

pub fn encode_wav_pcm16(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let clamped = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&clamped.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_pcm16_roundtrip_decodes_without_ffmpeg() {
        let samples: Vec<f32> = (0..1600)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin() * 0.5)
            .collect();
        let wav = encode_wav_pcm16(&samples, 16000);
        let decoded = decode_audio(&wav).unwrap();
        assert_eq!(decoded.len(), samples.len());
        let max_err = samples
            .iter()
            .zip(decoded.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-3, "max_err={max_err}");
    }

    #[test]
    fn wav_resamples_stereo_48khz_to_mono_16khz() {
        let mut wav = Vec::new();
        let frames = 4800usize;
        let data_bytes = (frames * 4) as u32;
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&48000u32.to_le_bytes());
        wav.extend_from_slice(&(48000u32 * 4).to_le_bytes());
        wav.extend_from_slice(&4u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for _ in 0..frames {
            wav.extend_from_slice(&16384i16.to_le_bytes());
            wav.extend_from_slice(&16384i16.to_le_bytes());
        }
        let decoded = decode_wav_pcm(&wav).unwrap();
        assert_eq!(decoded.len(), 1600);
        assert!((decoded[800] - 0.5).abs() < 1e-3);
    }

    #[test]
    fn slaney_mel_filters_match_whisper_preprocessor_bins() {
        let filters = slaney_mel_filters(SAMPLE_RATE, N_FFT, DEFAULT_N_MELS);
        assert_eq!(filters.len(), 80 * 201);
        assert!(
            (filters[1] - 0.024862595).abs() < 1e-5,
            "bin[0,1]={}",
            filters[1]
        );
        assert!((filters[201 + 1] - 0.001990822).abs() < 1e-5);
        assert!((filters[201 + 2] - 0.022871772).abs() < 1e-5);
    }

    #[test]
    fn mel_spectrogram_produces_expected_shape_and_range() {
        let mel = MelSpectrogram::new(80);
        let tone: Vec<f32> = (0..16000)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin() * 0.25)
            .collect();
        let spec = mel.compute_chunk(&tone);
        assert_eq!(spec.len(), 80 * N_FRAMES);
        assert!(spec.iter().all(|v| v.is_finite()));
        let max_v = spec.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let min_v = spec.iter().copied().fold(f32::INFINITY, f32::min);
        assert!((max_v - min_v) <= 2.001, "dynamic range should be <= 2.0");
    }

    #[test]
    fn silence_detection_separates_zero_and_speech() {
        assert!(is_silent(&vec![0.0f32; 16000]));
        assert!(!is_silent(&vec![0.05f32; 16000]));
    }

    #[test]
    fn empty_audio_is_rejected() {
        let err = decode_audio(&[]).unwrap_err();
        assert_eq!(err.code(), "invalid_input");
    }
}
