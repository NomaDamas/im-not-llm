mod metal;
mod native;
pub mod qwen3_5;

pub use native::{LateEncoder, LateOptions, DEFAULT_MODEL_ID};

use async_trait::async_trait;
use inl_core::{EngineInfo, Result};

pub type MultiVector = Vec<Vec<f32>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Task {
    Query,
    Document,
}

impl Task {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Query => "query",
            Self::Document => "document",
        }
    }
}

#[async_trait]
pub trait LateEngine: Send + Sync {
    async fn load(&self) -> Result<EngineInfo>;

    async fn token_counts(&self, texts: &[String], task: Task) -> Result<Vec<usize>>;

    async fn encode(&self, texts: Vec<String>, task: Task) -> Result<Vec<MultiVector>>;

    async fn unload(&self) -> bool;

    fn is_loaded(&self) -> bool;
}
