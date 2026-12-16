mod encoder;
mod gemma2;
mod options;
mod pooling;

pub use encoder::OrtSparseEncoder;
pub use gemma2::{
    is_gemma2_ort_model, plan_gemma2_with_availability, resolve_gemma2_ort_model_id,
    OrtDenseEmbedder, OrtGemma2Options, OrtMultimodalEmbedder, DEFAULT_GEMMA2_MODEL_ID,
    DEFAULT_GEMMA2_ORT_REPO,
};
pub use options::{
    plan, plan_with_availability, ExecutionPlan, OrtDevice, OrtPrecision, OrtSparseOptions,
    Provider, ProviderAvailability,
};
pub use pooling::{build_inputs, pool_max_logits, restore_order, GraphInputs};
