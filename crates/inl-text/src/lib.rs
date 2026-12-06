pub mod gemma2;
mod native;
mod qwen3;
mod session;

pub use gemma2::{gemma2_document, Gemma2Embedder, Gemma2Task};
pub use native::{Architecture, TextEmbedder, TextIdentity, TextOptions};
pub use qwen3::LoadOptions;
pub use session::TextSession;

pub use inl_core::attention::AttentionRequest;
pub use inl_core::device::{DeviceSpec, DtypeSpec};
pub use inl_core::DenseEngine;
