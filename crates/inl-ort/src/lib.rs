//! Learned-sparse (SPLADE) encoding on ONNX Runtime: the same
//! `KURE-Sparse-nano` vectors as `inl-sparse`, from an exported graph that
//! runs FP16 on CUDA (`cuda` feature, servers/workstations) or DirectML
//! (`directml` feature, Windows WDDM GPUs), and FP32 / FP16 on the CPU
//! (INT8 is opt-in only and never selected by `Auto`). Export the graphs with
//! `scripts/ort/export_modernbert_splade_onnx.py`.

mod encoder;
mod options;
mod pooling;

pub use encoder::OrtSparseEncoder;
pub use options::{
    plan, plan_with_availability, ExecutionPlan, OrtDevice, OrtPrecision, OrtSparseOptions,
    Provider, ProviderAvailability,
};
pub use pooling::{build_inputs, pool_max_logits, restore_order, GraphInputs};
