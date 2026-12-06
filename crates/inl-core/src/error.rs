use thiserror::Error;

#[derive(Debug, Error)]
pub enum InlError {
    #[error("config error: {0}")]
    Config(String),

    #[error("inference failed: {0}")]
    Inference(String),

    #[error("inference timeout: {0}")]
    Timeout(String),

    #[error("invalid input: {0}")]
    InvalidInput(String),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("{0}")]
    Other(String),
}

pub type Result<T> = std::result::Result<T, InlError>;

impl InlError {
    pub fn code(&self) -> &'static str {
        match self {
            Self::Config(_) => "config",
            Self::Inference(_) | Self::Io(_) | Self::Json(_) => "inference",
            Self::Timeout(_) => "timeout",
            Self::InvalidInput(_) => "invalid_input",
            Self::Other(_) => "other",
        }
    }
}
