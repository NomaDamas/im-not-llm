use inl_core::{InlError, Result};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use tokenizers::Tokenizer;

pub const MODEL_TYPE: &str = "whisper";

#[derive(Debug, Clone, Deserialize)]
pub struct WhisperConfig {
    #[serde(default)]
    pub model_type: String,
    pub vocab_size: usize,
    pub d_model: usize,
    pub encoder_layers: usize,
    pub encoder_attention_heads: usize,
    pub encoder_ffn_dim: usize,
    pub decoder_layers: usize,
    pub decoder_attention_heads: usize,
    pub decoder_ffn_dim: usize,
    pub max_source_positions: usize,
    pub max_target_positions: usize,
    #[serde(default = "default_num_mel_bins")]
    pub num_mel_bins: usize,
    #[serde(default)]
    pub scale_embedding: bool,
    #[serde(default = "default_decoder_start_token_id")]
    pub decoder_start_token_id: u32,
    #[serde(default = "default_eos_token_id")]
    pub eos_token_id: u32,
    #[serde(default = "default_eos_token_id")]
    pub pad_token_id: u32,
    #[serde(default)]
    pub suppress_tokens: Vec<u32>,
    #[serde(default)]
    pub begin_suppress_tokens: Vec<u32>,
}

fn default_num_mel_bins() -> usize {
    80
}

fn default_decoder_start_token_id() -> u32 {
    50258
}

fn default_eos_token_id() -> u32 {
    50257
}

impl WhisperConfig {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let cfg: Self = serde_json::from_slice(bytes)
            .map_err(|error| InlError::Config(format!("whisper config.json: {error}")))?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if !self.model_type.is_empty() && self.model_type != MODEL_TYPE {
            return Err(InlError::Config(format!(
                "expected model_type {MODEL_TYPE:?}, got {:?}",
                self.model_type
            )));
        }
        if self.d_model == 0
            || self.encoder_attention_heads == 0
            || self.decoder_attention_heads == 0
            || !self.d_model.is_multiple_of(self.encoder_attention_heads)
            || !self.d_model.is_multiple_of(self.decoder_attention_heads)
        {
            return Err(InlError::Config(
                "invalid whisper head dimensions".to_string(),
            ));
        }
        if self.vocab_size == 0 || self.num_mel_bins == 0 {
            return Err(InlError::Config(
                "invalid whisper vocab_size or num_mel_bins".to_string(),
            ));
        }
        Ok(())
    }

    pub fn encoder_head_dim(&self) -> usize {
        self.d_model / self.encoder_attention_heads
    }

    pub fn decoder_head_dim(&self) -> usize {
        self.d_model / self.decoder_attention_heads
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct GenerationConfig {
    #[serde(default)]
    pub is_multilingual: Option<bool>,
    #[serde(default)]
    pub lang_to_id: HashMap<String, u32>,
    #[serde(default)]
    pub task_to_id: HashMap<String, u32>,
    #[serde(default)]
    pub no_timestamps_token_id: Option<u32>,
    #[serde(default)]
    pub no_speech_id: Option<u32>,
    #[serde(default)]
    pub decoder_start_token_id: Option<u32>,
    #[serde(default)]
    pub eos_token_id: Option<u32>,
    #[serde(default)]
    pub suppress_tokens: Vec<u32>,
    #[serde(default)]
    pub begin_suppress_tokens: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct SpecialTokens {
    pub sot: u32,
    pub eot: u32,
    pub transcribe: Option<u32>,
    pub no_timestamps: Option<u32>,
    pub no_speech: Option<u32>,
    pub timestamp_begin: Option<u32>,
    pub is_multilingual: bool,
    pub lang_to_id: HashMap<String, u32>,
    pub id_to_lang: HashMap<u32, String>,
    pub suppress_tokens: Vec<u32>,
    pub begin_suppress_tokens: Vec<u32>,
}

impl SpecialTokens {
    pub fn resolve(
        config: &WhisperConfig,
        gen_cfg: Option<&GenerationConfig>,
        tokenizer: &Tokenizer,
    ) -> Self {
        let sot = gen_cfg
            .and_then(|g| g.decoder_start_token_id)
            .or_else(|| tokenizer.token_to_id("<|startoftranscript|>"))
            .unwrap_or(config.decoder_start_token_id);
        let eot = gen_cfg
            .and_then(|g| g.eos_token_id)
            .or_else(|| tokenizer.token_to_id("<|endoftext|>"))
            .unwrap_or(config.eos_token_id);
        let transcribe = gen_cfg
            .and_then(|g| g.task_to_id.get("transcribe").copied())
            .or_else(|| tokenizer.token_to_id("<|transcribe|>"));
        let no_timestamps = gen_cfg
            .and_then(|g| g.no_timestamps_token_id)
            .or_else(|| tokenizer.token_to_id("<|notimestamps|>"));
        let no_speech = gen_cfg
            .and_then(|g| g.no_speech_id)
            .or_else(|| tokenizer.token_to_id("<|nospeech|>"))
            .or_else(|| tokenizer.token_to_id("<|nocaptions|>"));
        let timestamp_begin = tokenizer.token_to_id("<|0.00|>");

        let mut lang_to_id = HashMap::new();
        let mut id_to_lang = HashMap::new();
        if let Some(gen) = gen_cfg {
            for (k, &v) in &gen.lang_to_id {
                let code = strip_lang_token(k);
                lang_to_id.insert(code.clone(), v);
                id_to_lang.insert(v, code);
            }
        }
        if lang_to_id.is_empty() {
            for code in COMMON_LANGUAGE_CODES {
                let token = format!("<|{code}|>");
                if let Some(id) = tokenizer.token_to_id(&token) {
                    lang_to_id.insert((*code).to_string(), id);
                    id_to_lang.insert(id, (*code).to_string());
                }
            }
        }

        let is_multilingual = gen_cfg
            .and_then(|g| g.is_multilingual)
            .unwrap_or(!lang_to_id.is_empty());

        let suppress_tokens = if let Some(gen) = gen_cfg.filter(|g| !g.suppress_tokens.is_empty()) {
            gen.suppress_tokens.clone()
        } else {
            config.suppress_tokens.clone()
        };
        let begin_suppress_tokens =
            if let Some(gen) = gen_cfg.filter(|g| !g.begin_suppress_tokens.is_empty()) {
                gen.begin_suppress_tokens.clone()
            } else {
                config.begin_suppress_tokens.clone()
            };

        Self {
            sot,
            eot,
            transcribe,
            no_timestamps,
            no_speech,
            timestamp_begin,
            is_multilingual,
            lang_to_id,
            id_to_lang,
            suppress_tokens,
            begin_suppress_tokens,
        }
    }

    pub fn language_token(&self, language: &str) -> Result<(String, u32)> {
        let code = normalize_language_code(language);
        self.lang_to_id
            .get(&code)
            .copied()
            .map(|id| (code.clone(), id))
            .ok_or_else(|| {
                InlError::InvalidInput(format!("unsupported whisper language {language:?}"))
            })
    }

    pub fn build_prompt(&self, lang_token: Option<u32>) -> Vec<u32> {
        let mut prompt = Vec::with_capacity(4);
        prompt.push(self.sot);
        if self.is_multilingual {
            if let Some(lang) = lang_token {
                prompt.push(lang);
            }
            if let Some(task) = self.transcribe {
                prompt.push(task);
            }
        }
        if let Some(no_ts) = self.no_timestamps {
            prompt.push(no_ts);
        }
        prompt
    }

    pub fn suppress_logits(&self, logits: &mut [f32], is_first_step: bool) {
        let vocab = logits.len();
        for &tok in &self.suppress_tokens {
            if (tok as usize) < vocab {
                logits[tok as usize] = f32::NEG_INFINITY;
            }
        }
        if is_first_step {
            for &tok in &self.begin_suppress_tokens {
                if (tok as usize) < vocab {
                    logits[tok as usize] = f32::NEG_INFINITY;
                }
            }
        }
        if let Some(ts_begin) = self.timestamp_begin {
            let start = (ts_begin as usize).min(vocab);
            for val in &mut logits[start..] {
                *val = f32::NEG_INFINITY;
            }
        }
        let special_floor = self.sot as usize;
        if special_floor < vocab {
            for (idx, val) in logits.iter_mut().enumerate().skip(special_floor) {
                if idx as u32 != self.eot {
                    *val = f32::NEG_INFINITY;
                }
            }
        }
    }

    pub fn detect_language_from_logits(&self, logits: &[f32]) -> Option<(String, u32)> {
        let mut best: Option<(u32, f32)> = None;
        for &id in self.id_to_lang.keys() {
            let Some(&score) = logits.get(id as usize) else {
                continue;
            };
            if score.is_finite() && best.is_none_or(|(_, s)| score > s) {
                best = Some((id, score));
            }
        }
        best.and_then(|(id, _)| self.id_to_lang.get(&id).cloned().map(|code| (code, id)))
    }
}

fn strip_lang_token(token: &str) -> String {
    token
        .trim()
        .trim_start_matches("<|")
        .trim_end_matches("|>")
        .to_ascii_lowercase()
}

pub fn normalize_language_code(input: &str) -> String {
    let raw = strip_lang_token(input);
    let lowered = raw.to_ascii_lowercase();
    match lowered.as_str() {
        "korean" | "kor" => return "ko".to_string(),
        "english" | "eng" => return "en".to_string(),
        "japanese" | "jpn" => return "ja".to_string(),
        "chinese" | "mandarin" | "zho" | "cmn" => return "zh".to_string(),
        "spanish" | "spa" => return "es".to_string(),
        "french" | "fra" | "fre" => return "fr".to_string(),
        "german" | "deu" | "ger" => return "de".to_string(),
        "italian" | "ita" => return "it".to_string(),
        "portuguese" | "por" => return "pt".to_string(),
        "russian" | "rus" => return "ru".to_string(),
        "arabic" | "ara" => return "ar".to_string(),
        "hindi" | "hin" => return "hi".to_string(),
        "vietnamese" | "vie" => return "vi".to_string(),
        "thai" | "tha" => return "th".to_string(),
        "indonesian" | "ind" => return "id".to_string(),
        _ => {}
    }
    lowered
        .split(['-', '_'])
        .next()
        .unwrap_or(&lowered)
        .to_string()
}

pub fn has_repetition_loop(tokens: &[u32]) -> bool {
    let len = tokens.len();
    if len >= 10 {
        let tail = tokens[len - 1];
        if tokens[len - 10..].iter().all(|&t| t == tail) {
            return true;
        }
    }
    for period in 2..=24 {
        let reps = if period <= 4 { 4 } else { 3 };
        let needed = period * reps;
        if len < needed {
            continue;
        }
        let window = &tokens[len - needed..];
        let pat = &window[0..period];
        if window.chunks_exact(period).all(|c| c == pat) {
            return true;
        }
    }
    false
}

pub fn trim_repetition_tail(tokens: &[u32]) -> Vec<u32> {
    let len = tokens.len();
    for period in 1..=24 {
        let reps = if period == 1 {
            8
        } else if period <= 4 {
            4
        } else {
            3
        };
        let needed = period * reps;
        if len >= needed {
            let window = &tokens[len - needed..];
            let pat = &window[0..period];
            if window.chunks_exact(period).all(|c| c == pat) {
                let keep = len - needed + period;
                return tokens[..keep].to_vec();
            }
        }
    }
    tokens.to_vec()
}

pub fn softmax_prob(logits: &[f32], index: usize) -> f32 {
    let Some(&target) = logits.get(index) else {
        return 0.0;
    };
    if !target.is_finite() {
        return 0.0;
    }
    let max = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    let denom: f64 = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(|v| f64::from(v - max).exp())
        .sum();
    if denom <= 0.0 {
        0.0
    } else {
        (f64::from(target - max).exp() / denom) as f32
    }
}

pub fn argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx as u32
}

pub fn filter_special_tokens(tokens: &[u32], special: &SpecialTokens) -> Vec<u32> {
    let mut skip: HashSet<u32> = HashSet::new();
    skip.insert(special.sot);
    skip.insert(special.eot);
    if let Some(t) = special.transcribe {
        skip.insert(t);
    }
    if let Some(t) = special.no_timestamps {
        skip.insert(t);
    }
    if let Some(t) = special.no_speech {
        skip.insert(t);
    }
    for &id in special.id_to_lang.keys() {
        skip.insert(id);
    }
    tokens
        .iter()
        .copied()
        .filter(|&id| !skip.contains(&id) && special.timestamp_begin.is_none_or(|ts| id < ts))
        .collect()
}

const COMMON_LANGUAGE_CODES: &[&str] = &[
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it",
    "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th", "ur",
    "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn",
    "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si",
    "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo",
    "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln",
    "ha", "ba", "jw", "su",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_normalization_handles_bcp47_and_names() {
        assert_eq!(normalize_language_code("ko-KR"), "ko");
        assert_eq!(normalize_language_code("en_US"), "en");
        assert_eq!(normalize_language_code("Korean"), "ko");
        assert_eq!(normalize_language_code("<|ja|>"), "ja");
    }

    #[test]
    fn repetition_loop_detector_catches_single_and_ngram_loops() {
        assert!(!has_repetition_loop(&[1, 2, 3, 4, 5, 6]));
        assert!(has_repetition_loop(&[9; 10]));
        assert!(has_repetition_loop(&[10, 20, 10, 20, 10, 20, 10, 20]));
        let trimmed = trim_repetition_tail(&[1, 2, 10, 20, 10, 20, 10, 20, 10, 20]);
        assert_eq!(trimmed, vec![1, 2, 10, 20]);
    }

    #[test]
    fn whisper_config_validates_dimensions() {
        let json = br#"{
            "model_type": "whisper",
            "vocab_size": 51865,
            "d_model": 512,
            "encoder_layers": 6,
            "encoder_attention_heads": 8,
            "encoder_ffn_dim": 2048,
            "decoder_layers": 6,
            "decoder_attention_heads": 8,
            "decoder_ffn_dim": 2048,
            "max_source_positions": 1500,
            "max_target_positions": 448,
            "num_mel_bins": 80
        }"#;
        let cfg = WhisperConfig::parse(json).unwrap();
        assert_eq!(cfg.encoder_head_dim(), 64);
        assert_eq!(cfg.decoder_head_dim(), 64);
    }
}
