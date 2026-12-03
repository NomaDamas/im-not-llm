#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "transformers>=4.50", "onnx", "onnxruntime", "onnxscript", "numpy", "tokenizers"]
# ///
"""Export a ModernBERT SPLADE checkpoint (default: nlpai-lab/KURE-Sparse-nano)
to ONNX for `inl-ort`: FP32, FP16 and INT8 (dynamic-quantized) graphs.

The graph covers everything that is heavy: ModernBERT + the MLM head, the
masked max over positions. Its output is `max_logits` `[batch, vocab]`
(decoder bias included, f32). The monotone tail of ShiftedTopKSpladePooling
(`ln(1 + relu(x - shift))`, vocabulary mask, canonical-term fold) runs in Rust,
exactly as `inl-sparse` does it, so every precision shares one pooling.

Inputs: `input_ids` i64 `[B,S]`, `attention_mask` i64 `[B,S]`,
`pool_mask` i64 `[B,S]` (1 where a position may speak: real and not a prefix).

Writes to --out:  model.fp32.onnx  model.fp16.onnx  model.int8.onnx
                  tokenizer.json  pooling.json  config.json

Then checks every graph against the PyTorch reference (full ShiftedTopK
pooling) on Korean / English / 10-K style texts and prints cosine similarity
and top-K overlap of the sparse vectors.

    uv run scripts/ort/export_modernbert_splade_onnx.py --out /tmp/kure-ort
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "nlpai-lab/KURE-Sparse-nano"
NEG = -1.0e4  # "no speaking position": below any shift, representable in fp16

CHECK_TEXTS = [
    "[D] 삼성전자는 2025년 반도체 부문에서 영업이익 개선을 발표했으며 HBM 수요 증가가 주요 요인이라고 밝혔다.",
    "[D] 계약 해지의 효력은 상대방에 대한 의사표시가 도달한 때 발생하며, 민법 제543조에 따라 소급효가 있다.",
    "[D] The quick brown fox jumps over the lazy dog while the committee reviews the quarterly budget.",
    "[D] Item 1A. Risk Factors. Our business, financial condition and results of operations could be materially "
    "and adversely affected by supply chain disruptions, inflationary pressures, and changes in interest rates. "
    "We depend on a limited number of suppliers for certain key components, and any interruption could delay "
    "product shipments and harm our revenue. " * 3,
    "[Q] 반도체 영업이익 전망",
    "[Q] what are the main risk factors for the company",
]


def resolve_snapshot(model: str) -> Path:
    path = Path(model)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model))


def pooling_dir(snapshot: Path) -> Path:
    modules = json.loads((snapshot / "modules.json").read_text())
    for module in modules:
        if "splade" in module.get("type", "").lower():
            return snapshot / module.get("path", "")
    raise SystemExit("modules.json has no SPLADE pooling module")


def build_wrapper(snapshot: Path):
    import torch
    from transformers import AutoModelForMaskedLM

    class SpladeMaxLogits(torch.nn.Module):
        def __init__(self, mlm):
            super().__init__()
            self.mlm = mlm

        def forward(self, input_ids, attention_mask, pool_mask):
            logits = self.mlm(input_ids=input_ids, attention_mask=attention_mask).logits
            logits = logits.masked_fill(pool_mask.unsqueeze(-1) == 0, NEG)
            return logits.max(dim=1).values.float()

    mlm = AutoModelForMaskedLM.from_pretrained(snapshot, torch_dtype=torch.float32, attn_implementation="eager")
    mlm.eval()
    return SpladeMaxLogits(mlm)


def export_fp32(wrapper, path: Path) -> None:
    import torch

    ids = torch.tensor([[0, 5, 6, 7, 8, 1], [0, 9, 10, 1, 4, 4]], dtype=torch.int64)
    mask = torch.tensor([[1] * 6, [1, 1, 1, 1, 0, 0]], dtype=torch.int64)
    pool = mask.clone()
    torch.onnx.export(
        wrapper,
        (ids, mask, pool),
        str(path),
        input_names=["input_ids", "attention_mask", "pool_mask"],
        output_names=["max_logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "pool_mask": {0: "batch", 1: "seq"},
            "max_logits": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )


def to_fp16(src: Path, dst: Path) -> None:
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    model = onnx.load(str(src), load_external_data=True)
    converted = convert_float_to_float16(model, keep_io_types=True, disable_shape_infer=True)
    del converted.graph.value_info[:]
    out_names = {o.name for o in converted.graph.output}
    for node in converted.graph.node:
        if node.op_type == "Cast" and not (set(node.output) & out_names):
            for attr in node.attribute:
                if attr.name == "to" and attr.i == 1:
                    attr.i = 10
    onnx.save(converted, str(dst), save_as_external_data=False)


def to_int8(src: Path, dst: Path, quantize_decoder: bool) -> None:
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    exclude: list[str] = []
    if not quantize_decoder:
        # The tied 768 x vocab decoder decides which terms clear the SPLADE
        # threshold; keep it in fp32 unless asked.
        graph = onnx.load(str(src), load_external_data=False).graph
        biggest = max(
            (n for n in graph.node if n.op_type in ("MatMul", "Gemm")),
            key=lambda n: _out_width(graph, n),
        )
        exclude = [biggest.name]
    quantize_dynamic(
        str(src),
        str(dst),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
        nodes_to_exclude=exclude,
    )


def _out_width(graph, node) -> int:
    inits = {i.name: i for i in graph.initializer}
    width = 0
    for name in node.input:
        if name in inits:
            width = max(width, int(np.prod(inits[name].dims)))
    return width


def torch_reference(wrapper, snapshot: Path, pooling: dict, texts: list[str], max_length: int):
    """Full-vocab ShiftedTopK SPLADE as the checkpoint's own pooling.py does it."""
    import torch
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(max_length)
    prefix = set(pooling.get("prefix_token_ids", []))
    rows = []
    for text in texts:
        ids = tok.encode(text).ids
        t = torch.tensor([ids], dtype=torch.int64)
        mask = torch.ones_like(t)
        pool = torch.tensor([[0 if i in prefix else 1 for i in ids]], dtype=torch.int64)
        with torch.no_grad():
            logits = wrapper.mlm(input_ids=t, attention_mask=mask).logits[0]
        keep = pool[0].bool()
        x = (logits[keep] - pooling["logit_shift"]).relu().log1p().max(dim=0).values.numpy()
        rows.append((ids, pool[0].numpy(), x))
    return rows


def fold(pooled: np.ndarray, pooling: dict) -> np.ndarray:
    for vid in pooling.get("masked_vocab_ids", []):
        pooled[vid] = 0.0
    canon = pooling.get("canonical_ids")
    if canon is None:
        return pooled
    canon = np.asarray(canon)
    out = np.zeros(int(canon.max()) + 1, dtype=np.float32)
    np.maximum.at(out, canon, pooled)
    return out


def ort_vectors(path: Path, pooling: dict, ref_rows) -> list[np.ndarray]:
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out = []
    for ids, pool, _ in ref_rows:
        feeds = {
            "input_ids": np.asarray([ids], dtype=np.int64),
            "attention_mask": np.ones((1, len(ids)), dtype=np.int64),
            "pool_mask": pool[None].astype(np.int64),
        }
        (max_logits,) = session.run(None, feeds)
        pooled = np.log1p(np.maximum(max_logits[0] - pooling["logit_shift"], 0.0)).astype(np.float32)
        out.append(fold(pooled, pooling))
    return out


def compare(label: str, got: list[np.ndarray], want: list[np.ndarray], top_k: int = 64) -> None:
    for i, (a, b) in enumerate(zip(got, want)):
        cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        ta = set(np.argsort(-a)[:top_k][a[np.argsort(-a)[:top_k]] > 0])
        tb = set(np.argsort(-b)[:top_k][b[np.argsort(-b)[:top_k]] > 0])
        overlap = len(ta & tb) / max(len(tb), 1)
        print(f"  {label} text{i}: cosine={cos:.5f} top{top_k}_overlap={overlap:.3f} nnz={int((a > 0).sum())}/{int((b > 0).sum())}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HF repo id or local snapshot directory")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--precisions", default="fp32,fp16")
    parser.add_argument("--quantize-decoder", action="store_true", help="also int8 the vocabulary decoder MatMul")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--skip-check", action="store_true")
    args = parser.parse_args()

    want = set(args.precisions.split(","))
    snapshot = resolve_snapshot(args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    pdir = pooling_dir(snapshot)
    pooling = json.loads((pdir / "config.json").read_text())
    shutil.copyfile(pdir / "config.json", args.out / "pooling.json")
    for name in ("tokenizer.json", "config.json"):
        shutil.copyfile(snapshot / name, args.out / name)

    fp32 = args.out / "model.fp32.onnx"
    wrapper = build_wrapper(snapshot)
    export_fp32(wrapper, fp32)
    print(f"wrote {fp32} ({fp32.stat().st_size / 1e6:.1f} MB)")
    if "fp16" in want:
        to_fp16(fp32, args.out / "model.fp16.onnx")
    if "int8" in want:
        to_int8(fp32, args.out / "model.int8.onnx", args.quantize_decoder)
    for p in sorted(args.out.glob("model.*.onnx")):
        print(f"wrote {p} ({p.stat().st_size / 1e6:.1f} MB)")

    if args.skip_check:
        return 0
    ref_rows = torch_reference(wrapper, snapshot, pooling, CHECK_TEXTS, args.max_length)
    want_vecs = [fold(r[2].astype(np.float32).copy(), pooling) for r in ref_rows]
    status = 0
    for prec in ("fp32", "fp16", "int8"):
        path = args.out / f"model.{prec}.onnx"
        if not path.exists():
            continue
        print(f"parity {prec} vs PyTorch:")
        got = ort_vectors(path, pooling, ref_rows)
        compare(prec, got, want_vecs)
        if prec == "fp32" and any(
            float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))) < 0.9999 for a, b in zip(got, want_vecs)
        ):
            print("FP32 graph does not match PyTorch", file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
