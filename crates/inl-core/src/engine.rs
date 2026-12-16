use crate::error::{InlError, Result};
use async_trait::async_trait;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineInfo {
    pub model_id: String,
    pub dimension: usize,
    pub dtype: String,
    pub device: String,
    pub attention: String,
    pub max_length: usize,
    pub modalities: Vec<Modality>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Modality {
    Text,
    Image,
    Video,
    Audio,
}

impl Modality {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Image => "image",
            Self::Video => "video",
            Self::Audio => "audio",
        }
    }

    pub fn parse_list<S: AsRef<str>>(names: &[S]) -> Result<Vec<Self>> {
        names
            .iter()
            .map(|name| {
                let name = name.as_ref().trim();
                [Self::Text, Self::Image, Self::Video, Self::Audio]
                    .into_iter()
                    .find(|modality| modality.as_str() == name)
                    .ok_or_else(|| {
                        InlError::Config(format!(
                            "unknown modality {name:?}: expected text, image, video or audio"
                        ))
                    })
            })
            .collect()
    }
}

#[async_trait]
pub trait DenseEngine: Send + Sync {
    async fn load(&self) -> Result<EngineInfo>;

    async fn token_counts(&self, texts: &[String]) -> Result<Vec<usize>>;

    async fn embed(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>>;

    async fn unload(&self) -> bool;

    fn is_loaded(&self) -> bool;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaBytes {
    pub bytes: Vec<u8>,
    pub mime: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MultimodalInput {
    pub text: Option<String>,
    pub images: Vec<MediaBytes>,
    pub videos: Vec<MediaBytes>,
    pub audios: Vec<MediaBytes>,
}

#[async_trait]
pub trait MultimodalEngine: Send + Sync {
    async fn load(&self) -> Result<EngineInfo>;

    async fn embed(&self, inputs: Vec<MultimodalInput>) -> Result<Vec<Vec<f32>>>;

    async fn unload(&self) -> bool;

    fn is_loaded(&self) -> bool;

    fn loaded_modalities(&self) -> Vec<Modality> {
        if self.is_loaded() {
            vec![Modality::Text]
        } else {
            Vec::new()
        }
    }

    async fn unload_media(&self) -> bool {
        false
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct TranscribeRequest {
    pub audio: Vec<u8>,
    pub language: Option<String>,
    pub prompt: Option<String>,
    pub temperature: Option<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TranscribeSegment {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TranscribeOutput {
    pub text: String,
    pub language: Option<String>,
    pub duration: f64,
    pub segments: Vec<TranscribeSegment>,
}

#[async_trait]
pub trait TranscribeEngine: Send + Sync {
    async fn load(&self) -> Result<EngineInfo>;

    async fn transcribe(&self, request: TranscribeRequest) -> Result<TranscribeOutput>;

    async fn unload(&self) -> bool;

    fn is_loaded(&self) -> bool;
}
