"""EmbeddingGemma 2 audio tower re-expressed for Core ML / the Apple Neural Engine.

The tower is Gemma 4's audio encoder: two stride-2 3x3 convs over the log-mel frames, then 12 conformer layers
(half-step feed-forward, local self-attention over the current and 11 previous frames with a sinusoidal
relative-position term and a tanh logit cap, a causal depthwise light conv, half-step feed-forward), `output_proj`,
and `embed_audio` (a weight-free RMSNorm and the projection into the text tower's 512-wide space).

Tower(F): features [1,1,F,128] (log-mel frames, F a multiple of 4, zero past the clip), keep1 [1,F/2,1,1],
          band [12,S,S], bias [S,S]  ->  tokens [1,S,512]      (S = F / 4 soft tokens)

Differences from the reference that are numerically neutral and that the fp16 graph needs:
  * RMSNorm / LayerNorm divide each row by its max-abs first (fp16 overflow guard; exact in real arithmetic).
  * The reference blocks the attention into chunks; here each frame sees itself and the 11 before it, which is the
    same set, as a dense S x S attention with a runtime additive bias. The relative-position term q_t . r_d is
    placed on its diagonal by a runtime 0/1 `band` input (graph constants for masks and positions miscompiled on the
    Neural Engine in ANERun's tests, so every mask is an input).
  * The host zeroes the first conv's output past the clip (keep1) and builds the bias that hides keys past the clip.
Every frame sees only itself and earlier frames, so padding a clip at the end does not change its real rows.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

NEG = -1e4
HID, HEADS, HD, WIN, KER, EPS, CAP, RES = 1024, 8, 128, 12, 5, 1e-6, 50.0, 0.5
MEL = 128
OUT = 512
LN2 = math.log(2.0)


def _amax(x):
    return torch.maximum(x.abs().amax(-1, keepdim=True), torch.tensor(1e-4, dtype=x.dtype))


def rms(x, w, eps=EPS):
    s = _amax(x)
    y = x / s
    y = y * torch.rsqrt((y * y).mean(-1, keepdim=True) + eps / (s * s))
    return y if w is None else y * w


def layer_norm(x, w, eps=EPS):
    """LayerNorm without bias over the last dim."""
    s = _amax(x)
    y = x / s
    y = y - y.mean(-1, keepdim=True)
    return y * torch.rsqrt((y * y).mean(-1, keepdim=True) + eps / (s * s)) * w


class Clipped(nn.Module):
    """Gemma4ClippableLinear: clamp the input, bias-free linear, clamp the output."""

    def __init__(self, f, key):
        super().__init__()
        self.w = nn.Parameter(f.get_tensor(key + ".linear.weight").float(), requires_grad=False)
        sc = lambda n: float(f.get_tensor(f"{key}.{n}").float())
        self.imin, self.imax, self.omin, self.omax = sc("input_min"), sc("input_max"), sc("output_min"), sc("output_max")

    def forward(self, x):
        return F.linear(x.clamp(self.imin, self.imax), self.w).clamp(self.omin, self.omax)


def sinusoids():
    """Sinusoids of the relative distances 0..WIN-1, [sin..., cos...] (the reference's relative position encoding)."""
    half = HID // 2
    inc = math.log(10000.0) / (max(half, 2) - 1)
    t = torch.zeros(WIN, HID, dtype=torch.float64)
    for d in range(WIN):
        ang = torch.tensor([d * math.exp(-i * inc) for i in range(half)], dtype=torch.float64)
        t[d] = torch.cat((ang.sin(), ang.cos()))
    return t


def _p(f, key):
    return nn.Parameter(f.get_tensor(key).float(), requires_grad=False)


class FeedForward(nn.Module):
    def __init__(self, f, p):
        super().__init__()
        self.pre, self.post = _p(f, p + ".pre_layer_norm.weight"), _p(f, p + ".post_layer_norm.weight")
        self.up, self.down = Clipped(f, p + ".ffw_layer_1"), Clipped(f, p + ".ffw_layer_2")

    def forward(self, x):
        y = F.silu(self.up(rms(x, self.pre)))
        return rms(self.down(y), self.post) * RES + x


class Attention(nn.Module):
    def __init__(self, f, p, pos):
        super().__init__()
        self.q, self.k, self.v, self.post = (Clipped(f, p + f".{n}") for n in ("q_proj", "k_proj", "v_proj", "post"))
        rel = F.linear(pos.float(), f.get_tensor(p + ".relative_k_proj.weight").float())  # [WIN, HID]
        self.rel = nn.Parameter(rel.reshape(WIN, HEADS, HD).permute(1, 2, 0).contiguous(), requires_grad=False)  # [H,HD,WIN]
        per_dim = f.get_tensor(p + ".per_dim_scale").float()
        self.qscale = nn.Parameter(F.softplus(per_dim) * (HD ** -0.5) / LN2, requires_grad=False)
        self.kscale = math.log(1.0 + math.e) / LN2

    def forward(self, x, band, bias, S):
        sp = lambda t: t.reshape(1, S, HEADS, HD).transpose(1, 2)[0]  # [H,S,HD]
        q = sp(self.q(x)) * self.qscale
        k = sp(self.k(x)) * self.kscale
        v = sp(self.v(x))
        content = torch.matmul(q, k.transpose(-1, -2))                       # [H,S,S]
        p = torch.matmul(q, self.rel)                                        # [H,S,WIN]
        pos = p[:, :, 0:1] * band[0]
        for d in range(1, WIN):
            pos = pos + p[:, :, d:d + 1] * band[d]
        logits = torch.tanh((content + pos) / CAP) * CAP + bias
        out = torch.matmul(torch.softmax(logits, dim=-1), v)                 # [H,S,HD]
        return self.post(out.transpose(0, 1).reshape(1, S, HID))


class LightConv(nn.Module):
    def __init__(self, f, p):
        super().__init__()
        self.pre, self.norm = _p(f, p + ".pre_layer_norm.weight"), _p(f, p + ".conv_norm.weight")
        self.start, self.end = Clipped(f, p + ".linear_start"), Clipped(f, p + ".linear_end")
        taps = f.get_tensor(p + ".depthwise_conv1d.weight").float().squeeze(1).t().contiguous()  # [KER, HID]
        self.taps = nn.Parameter(taps, requires_grad=False)

    def forward(self, x, S):
        y = self.start(rms(x, self.pre))
        y = y[..., :HID] * torch.sigmoid(y[..., HID:])
        padded = F.pad(y, (0, 0, KER - 1, 0))
        conv = padded[:, 0:S] * self.taps[0]
        for t in range(1, KER):
            conv = conv + padded[:, t:t + S] * self.taps[t]
        return self.end(F.silu(rms(conv, self.norm))) + x


class Layer(nn.Module):
    def __init__(self, f, p, pos):
        super().__init__()
        self.ff1, self.ff2 = FeedForward(f, p + ".feed_forward1"), FeedForward(f, p + ".feed_forward2")
        self.attn, self.conv = Attention(f, p + ".self_attn", pos), LightConv(f, p + ".lconv1d")
        self.norm_pre_attn, self.norm_post_attn, self.norm_out = (
            _p(f, f"{p}.{n}.weight") for n in ("norm_pre_attn", "norm_post_attn", "norm_out"))

    def forward(self, x, band, bias, S):
        x = self.ff1(x)
        x = rms(self.attn(rms(x, self.norm_pre_attn), band, bias, S), self.norm_post_attn) + x
        x = self.conv(x, S)
        x = self.ff2(x)
        return rms(x, self.norm_out)


class Tower(nn.Module):
    def __init__(self, hf_dir, frames):
        super().__init__()
        assert frames % 4 == 0, frames
        self.frames, self.S = frames, frames // 4
        f = safe_open(f"{hf_dir}/model.safetensors", "pt")
        a = "audio_tower."
        pos = sinusoids()
        sub = a + "subsample_conv_projection."
        self.c0, self.n0 = _p(f, sub + "layer0.conv.weight"), _p(f, sub + "layer0.norm.weight")
        self.c1, self.n1 = _p(f, sub + "layer1.conv.weight"), _p(f, sub + "layer1.norm.weight")
        self.inp = _p(f, sub + "input_proj_linear.weight")
        self.layers = nn.ModuleList(Layer(f, f"{a}layers.{i}", pos) for i in range(12))
        self.out_w, self.out_b = _p(f, a + "output_proj.weight"), _p(f, a + "output_proj.bias")
        self.proj = _p(f, "embed_audio.embedding_projection.weight")

    def forward(self, features, keep1, band, bias):
        S = self.S
        y = F.conv2d(features, self.c0, stride=2, padding=1)                    # [1,128,F/2,64]
        y = F.relu(layer_norm(y.permute(0, 2, 3, 1), self.n0)) * keep1          # [1,T1,64,128]
        y = F.conv2d(y.permute(0, 3, 1, 2), self.c1, stride=2, padding=1)       # [1,32,T2,32]
        y = F.relu(layer_norm(y.permute(0, 2, 3, 1), self.n1))                  # [1,T2,32,32]
        x = F.linear(y.reshape(1, S, -1), self.inp)
        for layer in self.layers:
            x = layer(x, band, bias, S)
        x = F.linear(x, self.out_w, self.out_b)
        return F.linear(rms(x, None), self.proj)                                # [1,S,512]


def band_input(S):
    """band[d,t,s] = 1 where t - s == d (the diagonals the relative-position term lands on)."""
    b = torch.zeros(WIN, S, S)
    for d in range(WIN):
        idx = torch.arange(d, S)
        b[d, idx, idx - d] = 1.0
    return b


def tokens_of(valid_frames):
    """Soft tokens a clip of `valid_frames` real log-mel frames gives: two stride-2 convs."""
    return -(-(-(-valid_frames // 2)) // 2)


def host_inputs(valid_frames, frames):
    """keep1 and bias for a clip of `valid_frames` real frames padded to `frames` (the host contract)."""
    S = frames // 4
    valid1 = -(-valid_frames // 2)
    n = tokens_of(valid_frames)
    keep1 = torch.zeros(1, frames // 2, 1, 1)
    keep1[:, :valid1] = 1.0
    t = torch.arange(S)[:, None]
    s = torch.arange(S)[None, :]
    ok = (t - s >= 0) & (t - s < WIN) & (s < n)
    bias = torch.where(ok, torch.zeros(S, S), torch.full((S, S), NEG))
    return keep1, bias, n
