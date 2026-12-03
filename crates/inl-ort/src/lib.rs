//! Learned-sparse (SPLADE) encoding on ONNX Runtime: the same
//! `KURE-Sparse-nano` vectors as `inl-sparse`, from an exported graph that
//! runs FP16 on DirectML (`directml` feature, Windows GPUs) or INT8 / FP16 /
//! FP32 on the CPU. Export the graphs with
//! `scripts/ort/export_modernbert_splade_onnx.py`.

mod encoder;
mod options;
mod pooling;

pub use encoder::OrtSparseEncoder;
pub use options::{plan, ExecutionPlan, OrtDevice, OrtPrecision, OrtSparseOptions, Provider};
pub use pooling::{build_inputs, pool_max_logits, restore_order, GraphInputs};
