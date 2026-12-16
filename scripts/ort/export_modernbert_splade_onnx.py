#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "transformers>=4.50", "onnx", "onnx-ir", "onnxruntime", "onnxscript", "numpy", "tokenizers<1"]
# ///

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "nlpai-lab/KURE-Sparse-nano"
DEFAULT_DECODER_CHUNK_TOKENS = 64
NEG = -1.0e4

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


def build_wrapper(snapshot: Path, decoder_chunk_tokens: int = DEFAULT_DECODER_CHUNK_TOKENS):
    import torch
    from transformers import AutoModelForMaskedLM

    @torch.jit.script
    def chunked_decoder_max(
        h: torch.Tensor,
        pool_mask: torch.Tensor,
        weight_t: torch.Tensor,
        bias: torch.Tensor,
        chunk_tokens: int,
    ) -> torch.Tensor:
        b = h.shape[0]
        s = h.shape[1]
        v = weight_t.shape[1]
        step = chunk_tokens // b
        if step < 1:
            step = 1
        neg = torch.tensor(-1.0e4, dtype=h.dtype, device=h.device)
        acc = torch.full((b, v), -1.0e4, dtype=h.dtype, device=h.device)
        pos = 0
        while pos < s:
            end = pos + step
            if end > s:
                end = s
            h_slice = h[:, pos:end, :]
            m_slice = pool_mask[:, pos:end]
            proj = torch.matmul(h_slice, weight_t)
            proj = torch.where(m_slice.unsqueeze(-1) == 0, neg, proj)
            slice_max = proj.max(dim=1).values
            acc = torch.maximum(acc, slice_max)
            pos = end
        has_any = (pool_mask != 0).any(dim=1, keepdim=True)
        return torch.where(has_any, acc + bias, neg).float()

    class SpladeMaxLogits(torch.nn.Module):
        def __init__(self, mlm, chunk_tokens: int):
            super().__init__()
            self.mlm = mlm
            self.chunk_tokens = chunk_tokens
            if chunk_tokens > 0:
                self.register_buffer("decoder_weight_t", mlm.decoder.weight.detach().t().contiguous())
                if mlm.decoder.bias is not None:
                    self.register_buffer("decoder_bias", mlm.decoder.bias.detach().contiguous())
                else:
                    self.register_buffer(
                        "decoder_bias",
                        torch.zeros(mlm.decoder.weight.shape[0], dtype=torch.float32),
                    )

        def forward(self, input_ids, attention_mask, pool_mask):
            if self.chunk_tokens > 0:
                hidden = self.mlm.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
                h = self.mlm.head(hidden)
                return chunked_decoder_max(
                    h, pool_mask, self.decoder_weight_t, self.decoder_bias, self.chunk_tokens
                )
            logits = self.mlm(input_ids=input_ids, attention_mask=attention_mask).logits
            logits = logits.masked_fill(pool_mask.unsqueeze(-1) == 0, NEG)
            return logits.max(dim=1).values.float()

    mlm = AutoModelForMaskedLM.from_pretrained(snapshot, dtype=torch.float32, attn_implementation="eager")
    mlm.eval()
    return SpladeMaxLogits(mlm, decoder_chunk_tokens)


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
    from onnxruntime.transformers.float16 import DEFAULT_OP_BLOCK_LIST, convert_float_to_float16

    model = onnx.load(str(src), load_external_data=True)
    block_list = [op for op in DEFAULT_OP_BLOCK_LIST if op not in ("Max", "Min")]
    converted = convert_float_to_float16(
        model, keep_io_types=True, disable_shape_infer=True, op_block_list=block_list
    )
    del converted.graph.value_info[:]
    out_names = {o.name for o in converted.graph.output}

    def rewrite_casts(graph) -> None:
        for node in graph.node:
            if node.op_type == "Cast" and not (set(node.output) & out_names):
                for attr in node.attribute:
                    if attr.name == "to" and attr.i == 1:
                        attr.i = 10
            for attr in node.attribute:
                if attr.g.ByteSize() > 0:
                    rewrite_casts(attr.g)

    rewrite_casts(converted.graph)
    onnx.save(converted, str(dst), save_as_external_data=False)


def _iter_graphs(graph):
    yield graph
    for node in graph.node:
        for attr in node.attribute:
            if attr.g.ByteSize() > 0:
                yield from _iter_graphs(attr.g)


def _out_width(inits, node) -> int:
    width = 0
    for name in node.input:
        if name in inits:
            width = max(width, int(np.prod(inits[name].dims)))
    return width


def _find_decoder_location(graph):
    inits = {i.name: i for i in graph.initializer}
    candidates = []
    for sub in _iter_graphs(graph):
        for node in sub.node:
            if node.op_type in ("MatMul", "Gemm"):
                candidates.append((_out_width(inits, node), sub, node))
    _, owner, node = max(candidates, key=lambda item: item[0])
    return owner, node


def _find_decoder_node(graph):
    return _find_decoder_location(graph)[1]


def _quantize_decoder_int8(model, per_channel: bool):
    from onnx import TensorProto, helper, numpy_helper

    outer = model.graph
    outer_inits = {i.name: i for i in outer.initializer}
    owner, target = _find_decoder_location(outer)
    if target.op_type != "MatMul" or len(target.input) < 2:
        return model
    w_name = target.input[1]
    if w_name not in outer_inits or outer_inits[w_name].data_type != TensorProto.FLOAT:
        return model
    arr = numpy_helper.to_array(outer_inits[w_name]).astype(np.float32)
    if per_channel:
        scale = np.maximum(np.max(np.abs(arr), axis=0) / 127.0, 1e-8).astype(np.float32)
        quantized = np.clip(np.round(arr / scale[None, :]), -127, 127).astype(np.int8)
        zp = np.zeros(scale.shape, dtype=np.int8)
    else:
        scale = np.array(max(float(np.max(np.abs(arr))) / 127.0, 1e-8), dtype=np.float32)
        quantized = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
        zp = np.array(0, dtype=np.int8)
    q_name = w_name + "_quantized"
    s_name = w_name + "_scale"
    zp_name = w_name + "_zero_point"
    for idx, existing in enumerate(outer.initializer):
        if existing.name == w_name:
            outer.initializer[idx].CopyFrom(numpy_helper.from_array(quantized, name=q_name))
            break
    outer.initializer.append(numpy_helper.from_array(scale, name=s_name))
    outer.initializer.append(numpy_helper.from_array(zp, name=zp_name))
    a_name = target.input[0]
    out_name = target.output[0]
    a_q = a_name + "_quantized"
    a_s = a_name + "_scale"
    a_zp = a_name + "_zero_point"
    mm_i32 = out_name + "_i32"
    mm_f32 = out_name + "_f32"
    comb_s = out_name + "_comb_scale"
    new_nodes = [
        helper.make_node("DynamicQuantizeLinear", [a_name], [a_q, a_s, a_zp], name=target.name + "_dql"),
        helper.make_node("MatMulInteger", [a_q, q_name, a_zp, zp_name], [mm_i32], name=target.name + "_mmi"),
        helper.make_node("Cast", [mm_i32], [mm_f32], to=TensorProto.FLOAT, name=target.name + "_cast"),
        helper.make_node("Mul", [a_s, s_name], [comb_s], name=target.name + "_scale_mul"),
        helper.make_node("Mul", [mm_f32, comb_s], [out_name], name=target.name + "_out_mul"),
    ]
    idx = list(owner.node).index(target)
    del owner.node[idx]
    for offset, node in enumerate(new_nodes):
        owner.node.insert(idx + offset, node)
    return model


def _quantize_embedding_gather_int8(model):
    from onnx import TensorProto, helper, numpy_helper

    graph = model.graph
    inits = {i.name: i for i in graph.initializer}
    target = None
    for node in graph.node:
        if (
            node.op_type == "Gather"
            and node.input[0] in inits
            and int(np.prod(inits[node.input[0]].dims)) > 10_000_000
        ):
            target = node
            break
    if target is None:
        return model
    weight_name = target.input[0]
    init = inits[weight_name]
    if init.data_type != TensorProto.FLOAT:
        return model
    arr = numpy_helper.to_array(init).astype(np.float32)
    scales = np.maximum(np.max(np.abs(arr), axis=1, keepdims=True) / 127.0, 1e-8).astype(np.float32)
    quantized = np.clip(np.round(arr / scales), -127, 127).astype(np.int8)
    q_init = numpy_helper.from_array(quantized, name=weight_name + "_i8")
    s_init = numpy_helper.from_array(scales.astype(np.float16), name=weight_name + "_scale_f16")
    for idx, existing in enumerate(graph.initializer):
        if existing.name == weight_name:
            graph.initializer[idx].CopyFrom(q_init)
            break
    graph.initializer.append(s_init)
    orig_out = target.output[0]
    ids_name = target.input[1]
    q_out = orig_out + "_i8"
    qf_out = orig_out + "_qf32"
    sf16_out = orig_out + "_sf16"
    sf32_out = orig_out + "_sf32"
    target.input[0] = q_init.name
    target.output[0] = q_out
    idx = list(graph.node).index(target)
    nodes = [
        helper.make_node("Cast", [q_out], [qf_out], to=TensorProto.FLOAT, name="Cast_emb_i8_f32"),
        helper.make_node("Gather", [s_init.name, ids_name], [sf16_out], axis=0, name="Gather_emb_scale"),
        helper.make_node("Cast", [sf16_out], [sf32_out], to=TensorProto.FLOAT, name="Cast_emb_scale_f32"),
        helper.make_node("Mul", [qf_out, sf32_out], [orig_out], name="Mul_emb_dequant"),
    ]
    for offset, node in enumerate(nodes):
        graph.node.insert(idx + 1 + offset, node)
    return model


def _compress_decoder_fp16(model):
    from onnx import TensorProto, helper, numpy_helper

    graph = model.graph
    decoder = _find_decoder_node(graph)
    inits = {i.name: i for i in graph.initializer}
    target_names = {name for name in decoder.input if name in inits and inits[name].data_type == TensorProto.FLOAT}
    if not target_names:
        return model
    new_inits = []
    cast_map = {}
    for init in graph.initializer:
        if init.name in target_names:
            arr = numpy_helper.to_array(init).astype(np.float16)
            fp16_name = init.name + "_fp16"
            new_inits.append(numpy_helper.from_array(arr, name=fp16_name))
            cast_map[init.name] = fp16_name
        else:
            new_inits.append(init)
    del graph.initializer[:]
    graph.initializer.extend(new_inits)
    for idx, (orig, fp16_name) in enumerate(cast_map.items()):
        graph.node.insert(
            idx,
            helper.make_node("Cast", [fp16_name], [orig], to=TensorProto.FLOAT, name=f"Cast_{orig}_to_f32"),
        )
    return model


def to_int8(src: Path, dst: Path, keep_decoder_fp16: bool, per_channel: bool) -> None:
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    exclude: list[str] = []
    if keep_decoder_fp16:
        graph = onnx.load(str(src), load_external_data=False).graph
        exclude = [_find_decoder_node(graph).name]
    quantize_dynamic(
        str(src),
        str(dst),
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        op_types_to_quantize=["MatMul", "Gemm"],
        nodes_to_exclude=exclude,
    )
    model = onnx.load(str(dst), load_external_data=True)
    if not keep_decoder_fp16:
        model = _quantize_decoder_int8(model, per_channel=per_channel)
    model = _quantize_embedding_gather_int8(model)
    if keep_decoder_fp16:
        model = _compress_decoder_fp16(model)
    onnx.save(model, str(dst), save_as_external_data=False)


def to_nbits(src: Path, dst: Path, bits: int, block_size: int, keep_decoder_fp16: bool) -> None:
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import (
        DefaultWeightOnlyQuantConfig,
        MatMulNBitsQuantizer,
    )

    model = onnx.load(str(src), load_external_data=True)
    use_int8_decoder = bits == 8 and not keep_decoder_fp16
    exclude = [_find_decoder_node(model.graph).name] if (keep_decoder_fp16 or use_int8_decoder) else []
    cfg = DefaultWeightOnlyQuantConfig(block_size=block_size, is_symmetric=True, bits=bits)
    quantizer = MatMulNBitsQuantizer(model, nodes_to_exclude=exclude, algo_config=cfg)
    quantizer.process()
    out_model = quantizer.model.model
    if use_int8_decoder:
        out_model = _quantize_decoder_int8(out_model, per_channel=True)
    out_model = _quantize_embedding_gather_int8(out_model)
    if keep_decoder_fp16:
        out_model = _compress_decoder_fp16(out_model)
    onnx.save(out_model, str(dst), save_as_external_data=False)


def torch_reference(wrapper, snapshot: Path, pooling: dict, texts: list[str], max_length: int):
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--precisions", default="fp32,fp16,int8")
    parser.add_argument("--keep-decoder-fp16", action="store_true")
    parser.add_argument("--per-channel", action="store_true")
    parser.add_argument("--decoder-chunk-tokens", type=int, default=DEFAULT_DECODER_CHUNK_TOKENS)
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
    wrapper = build_wrapper(snapshot, decoder_chunk_tokens=args.decoder_chunk_tokens)
    export_fp32(wrapper, fp32)
    print(f"wrote {fp32} ({fp32.stat().st_size / 1e6:.1f} MB)")
    if "fp16" in want:
        to_fp16(fp32, args.out / "model.fp16.onnx")
    if "int8" in want:
        to_int8(fp32, args.out / "model.int8.onnx", args.keep_decoder_fp16, args.per_channel)
    if "w8" in want:
        to_nbits(fp32, args.out / "model.w8.onnx", 8, 128, args.keep_decoder_fp16)
    if "q4" in want:
        to_nbits(fp32, args.out / "model.q4.onnx", 4, 32, args.keep_decoder_fp16)
    for p in sorted(args.out.glob("model.*.onnx")):
        print(f"wrote {p} ({p.stat().st_size / 1e6:.1f} MB)")

    if args.skip_check:
        return 0
    ref_rows = torch_reference(wrapper, snapshot, pooling, CHECK_TEXTS, args.max_length)
    want_vecs = [fold(r[2].astype(np.float32).copy(), pooling) for r in ref_rows]
    status = 0
    for prec in ("fp32", "fp16", "int8", "w8", "q4"):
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
