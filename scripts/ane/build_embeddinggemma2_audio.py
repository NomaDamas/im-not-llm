#!/usr/bin/env python3
"""Build the Apple Neural Engine (Core ML) package of the EmbeddingGemma 2 audio tower for `inl-ane`.

    python build_embeddinggemma2_audio.py --hf-dir <google/embeddinggemma-2 snapshot> --out <package dir>

Stages (idempotent; --force redoes them):
  convert   one fp16 ML Program per function into <work>/fn: audio_S for S in BUCKETS (S soft tokens, 4 S log-mel frames)
  merge     multifunction package EmbeddingGemma2Audio.mlpackage (identical weights are stored once)
  assets    LICENSE, NOTICE
  selftest  selftest.json + selftest.bin: one test per function; the expectation is the Hugging Face fp32 model's tokens
            projected through a fixed [512, 8] digest matrix (the same digest the vision functions of the text/image
            package are checked with)
  verify    run every function of the built package on the Neural Engine and print its digest metrics against the
            expectation (how SELFTEST_TOLERANCE was chosen; exits 1 when a function misses it)
  manifest  manifest.json: function signatures, the host contract, every file with size + sha256

CPU only for the conversion. The .mlpackage is compiled on the Mac that runs it (inl-ane does that on first load).
This is a package of the audio half only; the text half and its token table come from the text package.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import embeddinggemma2_audio_ane as a  # noqa: E402

PKG = "EmbeddingGemma2Audio"
NAME = "embeddinggemma-2-audio-ane"
# Soft tokens per function: 5 s, 10 s, 20 s and the 30 s cap of the reference feature extractor (25 tokens a second).
BUCKETS = (125, 250, 500, 750)
DIGEST_DIMS = 8
DIGEST_SEED = 20261114
# The bar of the vision functions of the text/image package. `verify` on an M4 Max measured a digest cosine of at
# least 0.99984 and a relative error of at most 0.018 for every function; a miscompiled graph (ANERun saw 0.885 to
# 0.960 for one) is far outside it.
SELFTEST_TOLERANCE = {"audio": {"min_cos": 0.999, "max_rel_err": 0.05}}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def function_name(S):
    return f"audio_{S}"


def specs():
    out = []
    for S in BUCKETS:
        F = 4 * S
        out.append((function_name(S), S, [("features", (1, 1, F, a.MEL)), ("keep1", (1, F // 2, 1, 1)),
                                           ("band", (a.WIN, S, S)), ("bias", (S, S))]))
    return out


def stage_convert(args):
    import coremltools as ct
    import torch
    torch.set_num_threads(os.cpu_count() or 8)
    os.makedirs(f"{args.work}/fn", exist_ok=True)
    for name, S, ins in specs():
        path = f"{args.work}/fn/{name}.mlpackage"
        if os.path.exists(path) and not args.force:
            continue
        t = time.time()
        mod = a.Tower(args.hf_dir, 4 * S).eval()
        with torch.no_grad():
            tr = torch.jit.trace(mod, tuple(torch.zeros(*s) for _, s in ins), check_trace=False)
        ml = ct.convert(tr, inputs=[ct.TensorType(name=n, shape=s, dtype=np.float16) for n, s in ins],
                        outputs=[ct.TensorType(name="tokens", dtype=np.float32)], convert_to="mlprogram",
                        compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.macOS15,
                        compute_units=ct.ComputeUnit.CPU_AND_NE, skip_model_load=True)
        tmp = f"{args.work}/fn/_tmp_{name}.mlpackage"
        shutil.rmtree(tmp, ignore_errors=True)
        ml.save(tmp)
        shutil.rmtree(path, ignore_errors=True)
        os.replace(tmp, path)
        print(f"[convert] {name} {time.time() - t:.1f}s", flush=True)


def stage_merge(args):
    import coremltools as ct
    out = f"{args.out}/{PKG}.mlpackage"
    if os.path.exists(out) and not args.force:
        return
    t = time.time()
    desc = ct.utils.MultiFunctionDescriptor()
    for name, _, _ in specs():
        desc.add_function(f"{args.work}/fn/{name}.mlpackage", src_function_name="main", target_function_name=name)
    desc.default_function_name = function_name(BUCKETS[-1])
    tmp = f"{args.out}/_tmp_{PKG}.mlpackage"
    shutil.rmtree(tmp, ignore_errors=True)
    ct.utils.save_multifunction(desc, tmp)
    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)
    print(f"[merge] {out} {time.time() - t:.1f}s", flush=True)


NOTICE = """EmbeddingGemma 2 audio tower, converted for the Apple Neural Engine

This package is a Core ML conversion of the audio tower (audio_tower.* and embed_audio.*) of
google/embeddinggemma-2 by Google DeepMind (https://huggingface.co/google/embeddinggemma-2).
The original model is licensed under the Apache License 2.0 (LICENSE) and its use is subject to the
Gemma Prohibited Use Policy (https://ai.google.dev/gemma/prohibited_use_policy).

Changes: the weights are stored in fp16, the graph is re-expressed with fixed shapes and runtime masks
(scripts/ane/embeddinggemma2_audio_ane.py of https://github.com/NomaDamas/im-not-llm), and the normalization layers
divide by their row's maximum first so that fp16 does not overflow. Outputs match the original within the tolerance
of selftest.json.
"""


def stage_assets(args):
    shutil.copy2(os.path.join(HERE, "..", "..", "LICENSE-APACHE"), f"{args.out}/LICENSE")
    open(f"{args.out}/NOTICE", "w").write(NOTICE)
    print("[assets] done", flush=True)


def digest_matrix():
    rng = np.random.default_rng(DIGEST_SEED)
    return (rng.standard_normal((a.OUT, DIGEST_DIMS)) / np.sqrt(a.OUT)).astype(np.float32)


def selftest_features(S):
    """Deterministic log-mel-like frames for function S: smooth structure plus noise, a clip that is not a whole
    number of tokens long (so the padding paths run)."""
    frames = 4 * S - S // 2 - 3
    rng = np.random.default_rng(20261129 + S)
    t = np.arange(frames)[:, None]
    m = np.arange(a.MEL)[None, :]
    smooth = 2.5 * np.sin(0.031 * t + 0.11 * m) + 1.5 * np.cos(0.007 * t * (1 + m % 5))
    return (smooth + rng.standard_normal((frames, a.MEL)) * 0.7 - 1.0).astype(np.float32)


def stage_selftest(args):
    import torch
    from transformers import AutoModel
    hf = AutoModel.from_pretrained(args.hf_dir, dtype=torch.float32).eval()
    blob = bytearray()

    def put(arr):
        arr = np.ascontiguousarray(arr, "<f4")
        off = len(blob)
        blob.extend(arr.tobytes())
        return {"offset": off, "shape": list(arr.shape)}

    R = digest_matrix()
    digest = put(R)
    tests = []
    for name, S, _ in specs():
        feats = selftest_features(S)
        n = len(feats)
        tokens = a.tokens_of(n)
        with torch.no_grad():
            mask = torch.ones(1, n, dtype=torch.bool)
            tower = hf.audio_tower(torch.from_numpy(feats)[None], mask)
            ref = hf.embed_audio(tower.last_hidden_state)[0, :tokens].numpy()
            assert int(tower.attention_mask.sum()) == tokens, (int(tower.attention_mask.sum()), tokens)
            keep1, bias, _ = a.host_inputs(n, 4 * S)
            pad = torch.zeros(1, 1, 4 * S, a.MEL)
            pad[0, 0, :n] = torch.from_numpy(feats)
            got = a.Tower(args.hf_dir, 4 * S).eval()(pad, keep1, a.band_input(S), bias)[0, :tokens].numpy()
        c = (ref * got).sum(-1) / (np.linalg.norm(ref, axis=-1) * np.linalg.norm(got, axis=-1))
        assert c.min() > 0.9999, f"{name}: the fp32 graph differs from Hugging Face (min row cosine {c.min()})"
        tests.append({"function": name, "kind": "audio", "package": PKG, "budget": S, "frames": n,
                      "valid_tokens": tokens, "features": put(feats), "expected": put(ref @ R)})
        print(f"[selftest] {name} frames={n} tokens={tokens} fp32 graph min row cos {c.min():.7f}", flush=True)
    open(f"{args.out}/selftest.bin", "wb").write(bytes(blob))
    json.dump({"format": "aneembed-selftest/1", "bin": "selftest.bin", "dtype": "float32", "byte_order": "little",
               "digest": digest, "tolerance": SELFTEST_TOLERANCE,
               "procedure": "Each test pads `frames` log-mel frames (zero past the clip) to 4 S, builds keep1 and "
                            "bias as the host contract of manifest.json says, runs ONE function and compares "
                            "tokens[:valid_tokens] @ digest with `expected` (the Hugging Face fp32 tower and "
                            "embed_audio projected through the same digest): cosine of the flattened values and "
                            "relative Frobenius error.",
               "tests": tests}, open(f"{args.out}/selftest.json", "w"), indent=1)


def stage_verify(args):
    import coremltools as ct
    import torch
    st = json.load(open(f"{args.out}/selftest.json"))
    blob = open(f"{args.out}/{st['bin']}", "rb").read()
    read = lambda r: np.frombuffer(blob, "<f4", count=int(np.prod(r["shape"])), offset=r["offset"]).reshape(r["shape"])
    R = read(st["digest"])
    worst = {"cos": 1.0, "rel": 0.0}
    for t in st["tests"]:
        S = t["budget"]
        feats = read(t["features"])
        keep1, bias, n = a.host_inputs(t["frames"], 4 * S)
        pad = np.zeros((1, 1, 4 * S, a.MEL), np.float32)
        pad[0, 0, :t["frames"]] = feats
        feed = {"features": pad, "keep1": keep1.numpy(), "band": a.band_input(S).numpy(), "bias": bias.numpy()}
        feed = {k: v.astype(np.float16) for k, v in feed.items()}
        model = ct.models.MLModel(f"{args.out}/{PKG}.mlpackage", function_name=t["function"],
                                  compute_units=ct.ComputeUnit.CPU_AND_NE)
        y = model.predict(feed)["tokens"][0, :n].astype(np.float32) @ R
        e = read(t["expected"])
        cos = float((y * e).sum() / (np.linalg.norm(y) * np.linalg.norm(e)))
        rel = float(np.linalg.norm(y - e) / np.linalg.norm(e))
        worst = {"cos": min(worst["cos"], cos), "rel": max(worst["rel"], rel)}
        print(f"[verify] {t['function']} on the Neural Engine: digest cosine {cos:.6f} relative error {rel:.4f}", flush=True)
    tol = st["tolerance"]["audio"]
    ok = worst["cos"] >= tol["min_cos"] and worst["rel"] <= tol["max_rel_err"]
    print(f"[verify] worst cosine {worst['cos']:.6f} (minimum {tol['min_cos']}), worst relative error "
          f"{worst['rel']:.4f} (maximum {tol['max_rel_err']}): {'ok' if ok else 'FAILED'}", flush=True)
    if not ok:
        sys.exit(1)


def stage_manifest(args):
    functions = {name: {"inputs": [{"name": n, "shape": list(s), "dtype": "float16"} for n, s in ins],
                        "outputs": [{"name": "tokens", "shape": [1, S, a.OUT], "dtype": "float32"}]}
                 for name, S, ins in specs()}
    files = []
    for root, _, names in os.walk(args.out):
        for n in sorted(names):
            p = os.path.join(root, n)
            rel = os.path.relpath(p, args.out)
            if rel == "manifest.json" or ".mlmodelc" in rel:
                continue
            files.append({"path": rel, "size": os.path.getsize(p), "sha256": sha256(p)})
    files.sort(key=lambda f: f["path"])
    rev = os.path.basename(os.path.realpath(args.hf_dir)) if "/snapshots/" in os.path.realpath(args.hf_dir) else None
    import coremltools
    import torch
    manifest = {
        "name": NAME,
        "manifest_version": 1,
        "source_model": {"id": args.model_id, "revision": rev, "license": "Apache-2.0",
                         "model.safetensors_sha256": sha256(f"{args.hf_dir}/model.safetensors"),
                         "use_policy": "https://ai.google.dev/gemma/prohibited_use_policy",
                         "attribution": "EmbeddingGemma 2 by Google DeepMind"},
        "converter": {"script": "scripts/ane/build_embeddinggemma2_audio.py",
                      "python_packages": {"coremltools": coremltools.__version__, "torch": torch.__version__},
                      "precision": "fp16 ML Program (compute_precision FLOAT16), minimum macOS 15",
                      "compute_units": "cpuAndNeuralEngine"},
        "special_tokens": {"audio_start (<|audio>)": 256000, "audio_end (<audio|>)": 258883,
                           "audio_placeholder (<|audio|>)": 258881},
        "packages": {PKG: {"mlpackage": f"{PKG}.mlpackage", "compute_units": "cpuAndNeuralEngine",
                           "functions": functions}},
        "audio": {
            "package": PKG,
            "functions": {function_name(S): {"tokens": S, "frames": 4 * S} for S in BUCKETS},
            "sample_rate": 16000,
            "max_seconds": 30,
            "preprocessing": "any container ffmpeg reads -> 16 kHz mono f32, at most 30 s; "
                             "Gemma4AudioFeatureExtractor log-mel: 20 ms Hann frames every 10 ms, 512-point FFT "
                             "magnitude, 128 HTK mel bins, ln(mel + 1e-3); frames = padded samples / 160, the last "
                             "frame is padding when the extractor says so (valid frames <= frames)",
            "inputs": {
                "features": "[1,1,4S,128] fp16: the log-mel frames from row 0, zero rows after",
                "keep1": "[1,2S,1,1] fp16: 1 for the first ceil(valid/2) rows, else 0",
                "band": "[12,S,S] fp16: band[d,t,s] = 1 where t - s == d, else 0 (a constant)",
                "bias": "[S,S] fp16: 0 where 0 <= t - s < 12 and s < tokens, else -10000",
            },
            "tokens": "tokens = ceil(ceil(valid / 2) / 2) for `valid` real log-mel frames; pick the smallest function "
                      "with S >= tokens",
            "output": "tokens [1,S,512]; the first `tokens` rows are the audio soft tokens, used as they are",
            "sequence": "rows = [..., boa*sqrt(512), audio soft tokens (unscaled), eoa*sqrt(512), ...] inside a text "
                        "sequence of the text package, like an image's",
        },
        "selftest": {"files": ["selftest.json", "selftest.bin"], "tests": len(BUCKETS),
                     "tolerance": SELFTEST_TOLERANCE, "runner": "build_embeddinggemma2_audio.py --stages verify"},
        "files": files,
    }
    json.dump(manifest, open(f"{args.out}/manifest.json", "w"), indent=1)
    print(f"[manifest] {len(files)} files", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", required=True, help="local snapshot of google/embeddinggemma-2")
    ap.add_argument("--model-id", default="google/embeddinggemma-2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=None)
    ap.add_argument("--stages", default="convert,merge,assets,selftest,verify,manifest")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    args.work = args.work or os.path.join(os.path.dirname(os.path.abspath(args.out)), os.path.basename(args.out) + ".work")
    os.makedirs(args.out, exist_ok=True)
    stages = args.stages.split(",")
    for stage in ("convert", "merge", "assets", "selftest", "verify", "manifest"):
        if stage in stages:
            globals()[f"stage_{stage}"](args)


if __name__ == "__main__":
    main()
