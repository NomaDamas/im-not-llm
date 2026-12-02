# im-not-llm

On-device inference for models that are **not** LLMs: dense text embeddings,
learned-sparse (SPLADE) encoders, late-interaction (multi-vector) text
encoders, and multimodal (image / video / audio) embeddings.
Rust on [candle](https://github.com/huggingface/candle), CPU / Metal / CUDA.

Use it two ways, both backed by the same engines:

| | How |
|---|---|
| **In-process Rust** | depend on `inl-text`, `inl-sparse`, `inl-late`, `inl-vision` |
| **Daemon** | `inl serve` — loopback HTTP with `/health`, plus a programmatic lifecycle API |

## Install

```sh
cargo install inl-server --version 0.4.0 --locked
# NVIDIA host with the CUDA toolkit installed:
cargo install inl-server --version 0.4.0 --locked --features cuda
```

For Rust applications:

```toml
[dependencies]
inl-text = "0.1.1"
inl-sparse = "0.1.2"
inl-late = "0.1.0"
inl-vision = "0.1.1"
inl-server = { version = "0.3.4", default-features = false }
```

`inl-server` without default features exposes the daemon library without its
CLI or vision dependency. The crates use the registry release candle 0.11.1;
downstream applications do not need a candle git patch. `cuda`, `accelerate`
and `mkl` forward to the engine dependencies. Pascal CUDA builds need the
kernel compatibility patch described in `docs/DEVICES.md`.

## Models

| Model | Crate | Output | Notes |
|---|---|---|---|
| `Qwen/Qwen3-Embedding-0.6B` | `inl-text` | 1024-d dense | f16 on Metal and bf16 on CUDA (compute capability 8 or newer) by default, f32 elsewhere |
| `google/embeddinggemma-2` (text) | `inl-text` | 768-d dense | f32 or bf16 only (f16 overflows to NaN); Matryoshka 128/256/512/768 |
| `google/embeddinggemma-2` (text, `--device ane`) | `inl-ane` | 768-d dense | Apple Neural Engine, fp16 Core ML package (below) |
| `Qwen/Qwen3-Embedding-0.6B` (`--device ane`) | `inl-ane` | 1024-d dense | Apple Neural Engine, fp16 Core ML package (below) |
| `nlpai-lab/KURE-Sparse-nano` | `inl-sparse` | 36282-term sparse | f32 on every device (f16 changes which terms clear the threshold) |
| `nlpai-lab/KURE-Sparse-nano` (`--device ane`, the default on Apple silicon) | `inl-ane` | 36282-term sparse | Apple Neural Engine, fp16 Core ML package (below) |
| `google/embeddinggemma-2` (image, video, audio, interleaved) | `inl-vision` | 768-d dense, same space as the text tower | f32 or bf16 (bf16 on a GPU only); never f16 |
| `google/embeddinggemma-2` (text, image, video and audio, `--multimodal --device ane`) | `inl-ane` | 768-d dense, same space as the text tower | Apple Neural Engine, fp16 Core ML packages (below); audio from a package of its own (`--audio-package`) |
| `perplexity-ai/pplx-embed-v2-late-0.6b` | `inl-late` | one 128-d vector per token | f32 by default; bf16 is faster but less exact |

Every model is checked against its Hugging Face reference with golden tests
(`crates/*/tests`); the tolerances are the ones in the tests.

## Devices

| Device | Status |
|---|---|
| CPU | all models |
| Metal (Apple Silicon) | all models; fused attention for the vision tower |
| CUDA (NVIDIA) | `--features cuda`; Qwen3, EmbeddingGemma 2 text and KURE-Sparse-nano verified on a Blackwell GPU (sm_120). Needs CUDA ≥ 12.9 for Blackwell |
| Apple Neural Engine | `--device ane`, models with a Core ML package: Qwen3-Embedding-0.6B and KURE-Sparse-nano (text, the default on Apple silicon), EmbeddingGemma 2 (text, and with `--multimodal` text and images; opt-in) |

`docs/DEVICES.md` has the exact build commands, environment variables, measured
throughput and the known problems per machine.

### Apple Neural Engine

`--device ane` runs a model as a Core ML package on the Neural Engine
(`MLComputeUnits.cpuAndNeuralEngine`; the GPU stays free). On Apple silicon it is
the default, with no `--device`, for Qwen3-Embedding-0.6B and KURE-Sparse-nano;
`--device metal` / `cpu` or a dtype other than f16 opts out. EmbeddingGemma 2
stays opt-in (this project keeps it out of fp16 unless asked):

| Model | Package | Functions |
|---|---|---|
| `google/embeddinggemma-2` | [ANERun](https://github.com/junmo-kim/ANERun)'s [`junmo-k/embeddinggemma-2-ane`](https://huggingface.co/junmo-k/embeddinggemma-2-ane) | text: 64 to 8192 rows, bidirectional (sliding window above 1280), mean pooling; images: `vision_70`, `vision_140`, `vision_280` (70 / 140 / 280 soft tokens from 630 / 1260 / 2520 patches) |
| `Qwen/Qwen3-Embedding-0.6B` | [`NomaDamas/qwen3-embedding-0.6b-ane`](https://huggingface.co/NomaDamas/qwen3-embedding-0.6b-ane), built by `scripts/ane/build_qwen3.py` | 64 to 2048 rows, causal, last-token pooling |
| `nlpai-lab/KURE-Sparse-nano` | [`NomaDamas/kure-sparse-nano-ane`](https://huggingface.co/NomaDamas/kure-sparse-nano-ane), built by `scripts/ane/build_modernbert_splade.py` | 64 to 2048 rows, global and 128-token sliding-window attention, SPLADE max pooling (per-block maxima on the ANE, the rest on the host) |

Both are fp16 graphs rewritten so the model does not overflow (RMSNorm divides
by the row's max-abs first). `inl-ane` pins each package by commit and
manifest sha256, checks every file against the manifest, compiles it for the
Mac once into `<cache>/ane/`, and on every load runs the package's self-test
on each function it serves; a function that misses its reference embeddings
fails the load. Short texts are packed into shared calls (attention is masked
per text, so a packed text gets the same vector as alone); texts above 2048
tokens are truncated, as in `inl-text`.

The first load of an executable compiles every function for the Neural Engine
(about 5 minutes on an M4 Max); macOS caches that per executable and path, and
later loads (self-test included) take about 8-12 s. Measured on an M4 Max over
`inl serve` `/v1/embeddings`, warm:

| Request | Gemma ANE | Gemma Metal f32 | Qwen3 ANE | Qwen3 Metal f16 |
|---|---:|---:|---:|---:|
| one short query | 4.3 ms | 16 ms | 9.3 ms | 14.2 ms |
| 64 texts, 2800 tokens (one of 1.7k tokens) | 0.25 s | 0.56 s | | |
| BEIR SciFact corpus, 5183 passages, 1.71M tokens | | | 352 s | 266 s |

EmbeddingGemma 2 vectors are within cosine 0.99996 of the fp32
Sentence-Transformers reference and of the Metal f32 server. Qwen3 has 28
layers whose matmuls the Neural Engine rounds in fp16 (candle accumulates in
f32): its worst golden row is 0.99965, and 0.9985 over the SciFact passages,
with unchanged retrieval (SciFact nDCG@10 0.7016 on the ANE, 0.7011 on Metal).
Bulk Qwen3 embedding is faster on an M4 Max GPU; the ANE wins on latency and
leaves the GPU free. The tolerances are in `crates/inl-ane/tests/ane_live.rs`.

KURE-Sparse-nano on Ko-StrategyQA dev (592 queries, 9,251 passages, `inl serve /embed_sparse`,
`scripts/ane/bench/sparse.py`), M4 Max, warm:

| | ANE fp16 | Metal f32 | CPU f32 |
|---|---:|---:|---:|
| one query | 4.3 ms | 6.6 ms | 36.9 ms |
| 592 queries | 0.66 s | 1.32 s | 8.5 s |
| 9,251 passages | 137.6 s | 135.5 s | 1642 s |
| peak memory footprint | 359 MB | 1456 MB | 1164 MB |
| nDCG@10 / Recall@100 | 0.7905 / 0.9107 | 0.7915 / 0.9099 | 0.7915 / 0.9099 |

The ANE vectors are within cosine 0.9988 of the fp32 Sentence-Transformers
reference (the fp32 PyTorch port of the same graph: 1.000000). Query latency is
1.5x better than Metal, bulk throughput equal, memory 4x smaller.

### Images, video and audio on the Neural Engine

`inl serve --multimodal --device ane` serves EmbeddingGemma 2 text, **images and
video** from the same Core ML package: its vision functions turn an image into
soft tokens, the host puts them where the `<|image|>` placeholders are, and the
packed text functions pool the sequence into the same 768-d vector the Metal
engine returns. It is opt-in, like the text model. A video is its frames
(1 per second, at most 32, 140 soft tokens each, as the reference samples them)
through the same vision functions, so it costs no extra weights; it needs
`ffmpeg` and `ffprobe` on `PATH` (or `INL_FFMPEG`). Audio runs from a package of
its own (below), pinned like the other one and fetched (587 MB) when the first clip
comes, so an engine that never sees audio never downloads it; `--modalities text,image,video`
leaves the audio tower out and a request with audio is then refused with 422.

The package ships three vision functions, for 70, 140 and 280 soft tokens per
image (630, 1260 and 2520 patches); the default is 280, the reference budget
(`AneMultimodalOptions::max_soft_tokens` in Rust). The image half (about
290 MB) is fetched, hashed and compiled only when `image` is served, so a
text-only caller downloads nothing new. Each vision function is loaded by the
first image that needs it and runs the package's self-test before it serves:
a procedural image goes through the function and the projection of its tokens
must match the Hugging Face fp32 reference (cosine at least 0.999, relative
error at most 0.05).

Against the fp32 Hugging Face references checked in for `inl-vision`
(`crates/inl-vision/tests/fixtures/embeddinggemma2`), the Neural Engine
vectors have cosine 0.99999 for images, 0.99998 for a text with an image in it
and 0.99998 for the text query; against the Metal f32 engine they agree to
0.99999, and the query ranks the two images the same way. Measured on an M4
Max (macOS 26) over `inl serve` `/v1/embeddings`, warm, the text and image
towers loaded on each device:

| | Neural Engine | Metal f32 |
|---|---:|---:|
| one short query | 3.9 ms | 11.5 ms |
| one image (280 tokens) | 476 ms | 181 ms |
| 8 images in one request | 3.8 s | 1.4 s |
| process footprint after load / after the requests | 80 / 373 MB | 3.1 / 2.7 GB |
| Core ML working memory the process owns (`footprint -w`) | 1.4 GB | none |

Short queries are about 3x faster on the Neural Engine, but its images are
about 2.6x slower than the M4 Max GPU, so a bulk image index is faster on
Metal. What the Neural Engine buys is memory and a free GPU: the process
itself holds a few hundred MB, and the working memory Core ML keeps for the
functions is, by the package authors' measurements, wired only while they run
(and about 60 s after) and purgeable under memory pressure (not measured here),
where Metal keeps its 3 GB of weights resident. With
`--modalities text` the footprint is 76 / 166 MB (265 MB of working memory)
against 1.7 / 1.4 GB on Metal. A 3-frame video (3 x 140 soft tokens, ffmpeg
decode included) takes 559 ms warm on the Neural Engine against 335 ms on
Metal. One machine, one OS build: the Neural Engine
varies by chip, and the package's own self-test is the guard that a different
macOS build has not miscompiled a function.

Video vectors agree with the Metal engine on the same decoded frames to 0.99997
or better for every case of the checked-in video golden (default settings, 2 fps
with 70 tokens per frame, text around the video, and a 32-frame clip), and with
a Hugging Face fp32 run on the same frames to 0.99998. The checked-in video
golden itself is not reproducible on every machine: on one with ffmpeg 9.1 the
Metal engine and Hugging Face fp32 both score 0.9958 against it, because the
frames decode to different pixels, and `inl-vision`'s own video test fails there
for the same reason. The Neural Engine tests therefore hold it to the Metal
engine on identical frames always, and to the golden only where Metal itself
reproduces it.

The first call of each function compiles it for the Neural Engine, which takes
minutes for the long text functions a clip of more than about 20 frames needs.
That is not a hang, so the first call of a function not yet loaded gets 15
minutes more than the usual deadline; a call past its deadline cannot be
cancelled and fails every later call of the process.

#### Audio

The audio tower is 305 M parameters, so it is a package of its own rather than a
part of the text and image one: `scripts/ane/build_embeddinggemma2_audio.py` converts
it from the checkpoint (about 2.5 minutes on an M4 Max; `scripts/ane/requirements.txt`
plus `torch`, `coremltools`) into four fp16 functions for 5, 10, 20 and 30 s clips
(125, 250, 500 and 750 soft tokens), sharing one copy of the weights (587 MB). Pass its
directory as `--audio-package`, or leave it out: EmbeddingGemma 2 has a pinned package,
[NomaDamas/embeddinggemma-2-audio-ane](https://huggingface.co/NomaDamas/embeddinggemma-2-audio-ane)
(`KNOWN_AUDIO_PACKAGES` holds its commit and manifest sha256), fetched by the first clip. The
first clip hashes it, compiles it for this Mac and
checks each function on first use against Hugging Face fp32 tokens (digest cosine at
least 0.999, relative error at most 0.05; the build measured 0.99984 and 0.018 at worst).

The host decodes with `ffmpeg` (any container, 16 kHz mono, at most 30 s; a longer clip
is cut, not split) and computes the log-mel frames with the code of the Metal engine;
the function only runs the tower. Against the Hugging Face fp32 golden the reference
clip scores 0.99985 and, with text around it, 0.99995; an mp3 of it agrees with the Metal
engine on the same samples to 0.99999. The fp16 graph is less exact on tones than on
broadband sound: against fp32 a 30 s clip of noise scores 0.99997 (0.99992 at worst over ten
seeds), the reference clip looped 0.99996, a 440 Hz sine 0.99975 and a 200 to 4000 Hz chirp 0.99943, because the
frames of a tone are alike and the mean pooling has no variety to average the rounding
over. Warm, over `inl serve` with the text and audio towers, ffmpeg decode included:

| | Neural Engine | Metal f32 |
|---|---:|---:|
| 3.3 s clip | 160 ms | 112 ms |
| 30 s clip | 391 ms | 412 ms |
| process footprint idle / after | 80 / 437 MB | 2.5 / 2.9 GB |

#### Measured on real files

Real data over `inl serve --multimodal` on an M4 Max, ANE against Metal f32, run alternately
twice (the table is the second round, with the compile caches warm; the machine was busy, load
average 11 to 20): MIRACL ko passages (192 for indexing, 48 sentence-long queries) and
HippoCamp's personal files (24 images, 16 mp3, 8 mp4, whatever length they have). Query is one
item per request, p50; index is batches (text 32, images 8, audio 4) or one video at a time, in items
per second.

| | query ANE | query Metal | index ANE | index Metal | faster |
|---|---:|---:|---:|---:|---|
| text | 6 ms | 16 ms | 103 /s | 38 to 49 /s | ANE |
| audio (30 s cap) | 437 ms | 514 ms | 2.55 /s | 1.76 /s | ANE |
| image | 515 ms | 235 to 265 ms | 1.77 /s | 3.48 /s | Metal |
| video | 5.8 s | 3.6 s | 0.21 /s | 0.33 /s | Metal |

Process footprint (`footprint`) is about 0.6 GB on the Neural Engine against 5.65 GB on Metal. The
Neural Engine process shows a larger resident set (1.5 to 2.3 GB) because the model files are
mapped. Startup: the ANE server is up in 0.5 s and each tower's first call takes 2 to 3 s (video
8 s); the very first video on a Mac compiles its functions for the Neural Engine, which took 117 s
once. The same files on both engines agree to cosine >= 0.99997 (text), 0.99987 (image), 0.99962
(audio) and 0.99996 (video), and every item's nearest neighbour is the same. The Neural Engine is
therefore not faster across the board: text and audio are faster on it, images and video on Metal.
A request over `--max-request-bytes` (32 MB by default, after base64) is refused with 413.

## The daemon

```sh
cargo build --release -p inl-server --bin inl

inl serve                         # Qwen3-Embedding-0.6B, dense
inl serve --model nlpai-lab/KURE-Sparse-nano   # sparse: the kind follows the model
inl serve --sparse                # KURE-Sparse-nano, the sparse default (on the Neural Engine on Apple silicon)
inl serve --multimodal            # EmbeddingGemma 2: text + image + video + audio
inl serve --model perplexity-ai/pplx-embed-v2-late-0.6b   # late interaction: one vector per token
inl serve --multimodal --modalities text,audio   # load only the towers listed
inl serve --multimodal --device ane              # EmbeddingGemma 2 text + images + video + audio on the Neural Engine
inl serve --multimodal --device ane --audio-package <dir>   # ... audio from a package you built with scripts/ane/build_embeddinggemma2_audio.py
inl serve --model <repo-or-dir> --device cuda --dtype bf16
inl serve --model google/embeddinggemma-2 --device ane   # opt in: EmbeddingGemma 2 on the Apple Neural Engine

inl health --multimodal           # prints /health JSON; exit 0 only when status is "ok"
inl unload --multimodal           # drop the weights, keep the process
inl stop   --multimodal           # drain and exit
inl devices                       # cpu / metal / cuda / ane availability of this build
```

Without `--sparse` / `--multimodal` / `--late`, `serve` picks the kind from the
model's `config.json`: a ModernBERT checkpoint is a SPLADE encoder, a Qwen3.5
checkpoint a late-interaction encoder, anything else a dense text encoder.
Dense and sparse both serve OpenAI `POST /v1/embeddings` (sparse rows are
`[{index, value}]`) next to TEI's `/embed` / `/embed_sparse`, so switching
between dense and sparse is only a `--model` change.
Multimodal is always explicit, because EmbeddingGemma 2 also serves dense text.

Late-interaction inference defaults to f32 (including on Metal). Its Metal
delta-rule, convolution and normalization kernels are fused; bf16 is an
explicit speed/precision tradeoff, not the default. Run
`cargo run --release -p inl-late --example bench_late -- --device metal --dtype f32`
for warm latency/throughput; measured before/after results and precision
limits are in [the device guide](docs/DEVICES.md#late-interaction-pplx-embed-v2-late).
For Mac CPU deployments, enable `--features accelerate` at build time.

`health`, `stop` and `unload` find the running server by **model** (a kind
flag only narrows the search); they do not need the device or dtype it was
started with. If several servers match, they refuse and list them — pass
`--state-dir` to pick one.

One model instance is served once: a second `inl serve` for the same instance
adopts the running server instead of loading another copy. State lives in
`~/.cache/im-not-llm/serve/<instance>` (`%LOCALAPPDATA%\im-not-llm\serve` on
Windows). The server binds loopback only: it has no authentication.

A server stays up until `inl stop` or a signal: `--idle-timeout` defaults to 0.
Pass a number of seconds to have it exit and free the model after that long
without an embedding request. With `--port 0` (the default) an instance
returns to the port it served on last time (kept in `preferred_port` in its
state directory, so it survives a stop or a crash) and takes a free port only
if that one is gone, so a URL another tool wrote into its configuration keeps
working across restarts. A `--port` you give must be free.

### Routes

| Route | Engine | Body |
|---|---|---|
| `GET /health` | all | — |
| `POST /embed` | dense, multimodal (text only) | TEI: `{"inputs": [...], "input_type": "query"\|"passage"}` → `[[f32]]` |
| `POST /embed` | late | `{"model"?, "dimensions"?, "inputs": [{"kind": "text"\|"caption", "role": "query"\|"document", "value"}]}` → `{"model", "dimensions", "embeddings": [[[f32]]]}` (one L2-normalised vector per token; the ClawGallery VDR protocol). A `model`/`dimensions` other than the served one is a 400 |
| `POST /v1/embeddings` | dense, multimodal, sparse | OpenAI: `{"input": [...]}`; multimodal accepts items `{"type": "image", "data": "<base64>"}`; sparse returns each `embedding` as `[{"index", "value"}]` rows (no `base64` encoding) |
| `POST /embed_sparse` | sparse | TEI sparse: → `[[{"index", "value"}]]` |
| `POST /embed_multimodal` | multimodal | `{"inputs": [{"text"?, "images"?, "videos"?, "audios"?}]}` (media base64) → `{"embeddings", "model", "dimensions"}` |
| `POST /admin/unload`, `POST /admin/shutdown` | all | loopback only |

Errors are JSON `{"error", "error_type"}`: 400 for undecodable base64, 413 for
oversized requests, 422 for a modality the engine does not list (for example
one left out with `--modalities`) or an input with no text and no media.

`/health` reports `status` (`loading` · `ok` · `stopping`), `kind`, `model_id`,
`dimension`, `dtype`, `device`, `attention`, `max_length`, `modalities`,
`loaded`, `requests_total`, `uptime_seconds`, `pid`, `url` and
`build.features`.

### Multimodal input

EmbeddingGemma 2 puts text, images, video and audio in one 768-d space, so a
text query can be scored against image or audio embeddings. Media inside a
text input are placed by `<|image|>` / `<|video|>` / `<|audio|>`
placeholders, consumed in order:

```json
{"inputs": [{"text": "A gradient picture: <|image|> with a blue box.", "images": ["<base64 png>"]}]}
```

An input with media and no text is embedded as its items alone (one
placeholder per item, images then videos then audio, as the reference
processor joins them). Video is decoded with `ffmpeg` + `ffprobe` (on `PATH`, or
`INL_FFMPEG`) and sampled as the reference processor does: 1 frame per second
(`video_fps`), at most 32 frames per video (longer clips are resampled
uniformly), fewer if the frames would not fit the 8192-token context. Audio (WAV, MP3, FLAC, ... anything
`ffmpeg` reads) is resampled to 16 kHz mono and cut at 30 s (750 soft tokens,
one per 40 ms; everything after the first 30 s is dropped). Image token budget (70 / 140 / 280 / 560 / 1120) trades speed
for detail. `--modalities` skips loading the vision tower
(no `image`, no `video`) or the audio tower (no `audio`) and their memory.

### Long audio and video: window them in the client

One request is one vector, and the model reads a bounded slice: **audio only the first
30 s** (the rest is dropped, not an error), and **video at most 32 frames** taken
uniformly over the *whole* file, so a 1 h video is one frame per ~2 min and a 10 min one
about one per 19 s. Neither is a search index of a long recording. The `inl` API does
not window for you (it returns one vector per input); cut the file into time windows,
embed each window as its own input, and keep `(file, start, end)` next to each vector so
a hit can be opened at the right second. The shape that works with these limits is
windows of at most 30 s (audio: one `audio` input per window; video: one `video` input
per window, 1 frame per second, so at most 30 frames) with a few seconds of overlap, so
a sentence or an event on a boundary is whole in one window. MinSync does this when it
indexes audio and video files.

The vision tower keeps position lookup, padding masks and pooled hidden states
on the device. Axial RoPE uses fused rotary kernels; its frequency table is
cached per tower. Tiled attention uses 256 query rows by default; set
`MultimodalOptions::with_vision_attention_tile(n)` or
`INL_VISION_ATTENTION_TILE` to trade score-buffer memory for fewer matmuls.
Metal's automatic fused attention path ignores this tile setting.

## Programmatic lifecycle

Rust (`inl-server`):

```rust
let daemon = Daemon::spawn(Engine::multimodal(Arc::new(embedder)), options).await?;
daemon.health();                       // status, url, device, …
daemon.stop().await?;                  // drains in-flight requests

let client = DaemonClient::discover(&state_dir, &instance).unwrap();
client.wait_ready(Duration::from_secs(60)).await?;
client.unload().await?;
client.stop().await?;
let live = find_instances(&serve_root, "google/embeddinggemma-2", EngineKind::Multimodal).await;
```

From any other language, talk to `inl serve` over loopback HTTP (`/health`,
`/embed`, `/embed_sparse`, `/v1/embeddings`, `/admin/unload`, `/admin/shutdown`).

## Rust API

```rust
use inl_text::{TextEmbedder, TextOptions};

let embedder = TextEmbedder::new(TextOptions::default().with_id("Qwen/Qwen3-Embedding-0.6B"))?;
let vectors = embedder.embed(&["hello".to_string()]).await?;   // unit-length, input order
```

The model loads on first use and stays resident until `unload()`; a failed load
is not cached. A forward pass that exceeds its deadline cannot be cancelled, so
after a timeout every later call in that process fails fast: restart the process.

## Layout

```
crates/inl-core     device/dtype selection, Hugging Face hub client, attention, deadlines, engine traits
crates/inl-text     Qwen3-Embedding, EmbeddingGemma 2 text
crates/inl-ane      dense and sparse text, and EmbeddingGemma 2 images, on the Apple Neural Engine (Core ML packages)
crates/inl-sparse   ModernBERT + SPLADE pooling (KURE-Sparse-nano)
crates/inl-late     Qwen3.5 text tower + multi-vector heads (pplx-embed-v2-late)
crates/inl-vision   EmbeddingGemma 2 vision + audio towers, image/video/audio preprocessing, multimodal merge
crates/inl-server   daemon library, `inl` CLI, lifecycle client
```

## Environment

| Variable | Meaning |
|---|---|
| `HF_HOME`, `HF_ENDPOINT`, `HF_TOKEN` | Hugging Face cache, mirror and token |
| `INL_CACHE_DIR` | model cache when `HF_HOME` is unset (`~/.cache/im-not-llm/models`) |
| `INL_FFMPEG` | `ffmpeg` binary for video and audio |
| `INL_TEST_DEVICE` | `cpu` / `metal` / `cuda` for the ignored live tests |
| `INL_VISION_ATTENTION_TILE` | positive query tile size for vision tiled attention; default 256, overridden by the Rust option |

## Tests

```sh
cargo test --workspace                                     # offline
HF_HOME=… cargo test --release --workspace -- --ignored    # real checkpoints
cargo test --release -p inl-ane -- --ignored               # Apple Neural Engine (macOS)
```

## License

MIT OR Apache-2.0. `inl-text`'s Qwen3 code derives from
[fastembed-rs](https://github.com/Anush008/fastembed-rs) (Apache-2.0); see
`THIRD_PARTY_NOTICES.md`.
