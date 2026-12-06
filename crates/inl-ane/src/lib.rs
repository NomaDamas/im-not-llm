mod audio;
mod audio_package;
mod layout;
mod package;
mod table;
mod vision;

#[cfg(target_os = "macos")]
mod coreml;
#[cfg(target_os = "macos")]
mod embedder;
#[cfg(target_os = "macos")]
mod multimodal;

pub use layout::Family;
pub use package::{KnownPackage, KNOWN_PACKAGES};

#[cfg(target_os = "macos")]
pub use embedder::{
    AneEmbedder, AneOptions, AneSparseEncoder, DEFAULT_MAX_LENGTH, DEFAULT_TIMEOUT_SECONDS,
};
#[cfg(target_os = "macos")]
pub use multimodal::{
    AneMultimodalEmbedder, AneMultimodalOptions, DEFAULT_MAX_SOFT_TOKENS,
    DEFAULT_MAX_VIDEO_SOFT_TOKENS, DEFAULT_MULTIMODAL_MAX_LENGTH, SUPPORTED_SOFT_TOKENS,
};

pub fn known_package(model: &str) -> Option<&'static KnownPackage> {
    package::known(model)
}

pub fn package_family(model: &str) -> inl_core::Result<Option<Family>> {
    package::family_of(model)
}
