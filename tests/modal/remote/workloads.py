# SPDX-License-Identifier: Apache-2.0
"""Workloads run twice: on the reFLOP device from this workstation, and natively on the same GPU.

`python workloads.py reference --out ref.pt` runs in the Owner container with
the runtime's PyTorch on CUDA (no reFLOP involved) and saves every result.
`python workloads.py guest --ref ref.pt --out cases.json` runs here, in the
throwaway client venv, against the paired reflopd, and compares each result
with the native one. Inputs come from seeded CPU generators, so both sides
start from the same bytes, and both use the same numerics (TF32 off).

Only torch is imported at module level: the reference side has no reflop.
Each case gets one status: pass, fail, xfail (reFLOP refused it with a
documented error while native CUDA ran it), or skip (native CUDA could not
run it either: a hardware limit).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

NUMERICS = {"tf32_matmul": False, "tf32_cudnn": False}
TOL = {  # (rtol, atol)
    "exact": (0.0, 0.0),
    "f32": (1e-5, 1e-6),
    "f32mm": (1e-4, 1e-4),
    "loose": (1e-3, 1e-3),
    "f16": (1e-2, 1e-2),
    "bf16": (2e-2, 2e-2),
    "train": (1e-3, 2e-3),   # Adam turns last-bit gradient differences into lr-sized steps
    "amp": (5e-2, 5e-2),
}
OPS: dict[str, tuple] = {}
TRAIN: dict[str, tuple] = {}


def gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def rn(*shape, seed=0, dtype=torch.float32, dev="cpu"):
    return torch.randn(*shape, generator=gen(seed)).to(dtype).to(dev)


def ri(lo, hi, *shape, seed=0, dtype=torch.int64, dev="cpu"):
    return torch.randint(lo, hi, shape, generator=gen(seed)).to(dtype).to(dev)


def op(name, tol="f32", group="misc"):
    def deco(fn):
        OPS[name] = (fn, tol, group)
        return fn
    return deco


# --------------------------------------------------------------------------- creation and transfers
@op("zeros_ones_full", "exact", "creation")
def _(d):
    return torch.zeros(3, 4, device=d), torch.ones(2, 5, dtype=torch.int32, device=d), torch.full((4,), 2.5, device=d)


@op("arange_linspace_eye", "f32", "creation")
def _(d):
    return torch.arange(0, 17, 3, device=d), torch.linspace(-1, 1, 9, device=d), torch.eye(4, 3, device=d)


@op("empty_then_fill", "exact", "creation")
def _(d):
    return torch.empty(5, 5, device=d).fill_(7.0), torch.zeros_like(rn(3, 3, dev=d), dtype=torch.int16)


@op("roundtrip_dtypes", "exact", "transfer")
def _(d):
    xs = [rn(7, 3, seed=1), rn(5, seed=2, dtype=torch.float16), rn(5, seed=3, dtype=torch.bfloat16),
          rn(4, seed=4, dtype=torch.float64), ri(-50, 50, 6, seed=5), ri(0, 255, 6, seed=6, dtype=torch.uint8),
          ri(-100, 100, 6, seed=7, dtype=torch.int8), ri(0, 2, 6, seed=8, dtype=torch.bool)]
    return tuple(x.to(d) for x in xs)


@op("noncontiguous_upload", "exact", "transfer")
def _(d):
    x = rn(6, 8, seed=9)
    return x.t().to(d), x[:, ::3].to(d), x.to(d).t().contiguous()


@op("copy_into_device_tensor", "exact", "transfer")
def _(d):
    y = torch.zeros(4, 4, device=d)
    y.copy_(rn(4, 4, seed=10))
    y[1:3, :2].copy_(torch.ones(2, 2))
    return y


@op("dtype_casts_on_device", "f16", "transfer")
def _(d):
    x = rn(32, seed=11, dev=d) * 100
    return x.half(), x.bfloat16().float(), x.to(torch.int32), (x > 0).to(torch.uint8)


# --------------------------------------------------------------------------- arithmetic
@op("binary_broadcast", "f32", "arith")
def _(d):
    a, b = rn(4, 1, 5, seed=12, dev=d), rn(3, 1, seed=13, dev=d)
    return a + b, a - b, a * b, a / (b.abs() + 1), torch.maximum(a, b)


@op("unary_float", "loose", "arith")
def _(d):
    x = rn(64, seed=14, dev=d)
    return (x.exp(), (x.abs() + 1e-3).log(), x.abs().sqrt(), x.tanh(), x.sigmoid(), F.gelu(x), F.relu(x),
            x.clamp(-0.5, 0.5), x.pow(3), torch.sin(x), torch.erf(x))


@op("where_compare", "exact", "arith")
def _(d):
    a, b = rn(10, seed=15, dev=d), rn(10, seed=16, dev=d)
    return torch.where(a > b, a, b), a.ge(b), a.eq(a), torch.isfinite(a / (b - b))


@op("integer_arith", "exact", "arith")
def _(d):
    a, b = ri(-1000, 1000, 50, seed=17, dev=d), ri(1, 37, 50, seed=18, dev=d)
    return (a + b, a * b, torch.floor_divide(a, b), torch.remainder(a, b), a & b, a | b, a ^ b, a << 2, a >> 1,
            a.abs(), (a % 7).to(torch.int32))


@op("small_int_dtypes", "exact", "arith")
def _(d):
    a = ri(-100, 100, 40, seed=19, dtype=torch.int8, dev=d)
    b = ri(0, 200, 40, seed=20, dtype=torch.uint8, dev=d)
    c = ri(-30000, 30000, 40, seed=21, dtype=torch.int16, dev=d)
    return a + a, b // 3, c * 2, a.to(torch.int32) * b.to(torch.int32), ~(a > 0)


@op("half_arith", "f16", "arith")
def _(d):
    a, b = rn(64, seed=22, dtype=torch.float16, dev=d), rn(64, seed=23, dtype=torch.float16, dev=d)
    return a + b, a * b, (a * b).sum(), F.silu(a)


@op("bf16_arith", "bf16", "arith")
def _(d):
    a, b = rn(64, seed=24, dtype=torch.bfloat16, dev=d), rn(64, seed=25, dtype=torch.bfloat16, dev=d)
    return a + b, a * b, (a * b).sum(), F.silu(a)


@op("float64_arith", "f32", "arith")
def _(d):
    a = rn(32, seed=26, dtype=torch.float64, dev=d)
    return a.exp(), a.cumsum(0), a @ a, a.var()


# --------------------------------------------------------------------------- matrix
@op("mm_family", "f32mm", "matrix")
def _(d):
    a, b = rn(33, 17, seed=27, dev=d), rn(17, 9, seed=28, dev=d)
    bt = rn(4, 8, 5, seed=29, dev=d)
    return (a @ b, torch.addmm(rn(9, seed=30, dev=d), a, b), torch.bmm(bt, bt.transpose(1, 2)),
            torch.matmul(rn(2, 3, 4, 5, seed=31, dev=d), rn(5, 6, seed=32, dev=d)),
            torch.einsum("bij,bkj->bik", bt, bt), torch.baddbmm(rn(4, 8, 8, seed=33, dev=d), bt, bt.mT))


@op("linear_noncontig_weight", "f32mm", "matrix")
def _(d):
    w = rn(12, 20, seed=34, dev=d)
    return F.linear(rn(5, 12, seed=35, dev=d), w.t(), None), rn(20, 12, seed=36, dev=d)[::2] @ w[:, ::2]


@op("mm_half", "f16", "matrix")
def _(d):
    return rn(64, 32, seed=37, dtype=torch.float16, dev=d) @ rn(32, 16, seed=38, dtype=torch.float16, dev=d)


@op("mm_bf16", "bf16", "matrix")
def _(d):
    return rn(64, 32, seed=39, dtype=torch.bfloat16, dev=d) @ rn(32, 16, seed=40, dtype=torch.bfloat16, dev=d)


@op("conv_family", "f32mm", "matrix")
def _(d):
    x = rn(2, 3, 16, 16, seed=41, dev=d)
    w = rn(8, 3, 3, 3, seed=42, dev=d)
    return (F.conv2d(x, w, padding=1), F.conv2d(x, w, stride=2, dilation=2),
            F.conv1d(rn(2, 4, 30, seed=43, dev=d), rn(6, 4, 5, seed=44, dev=d)),
            F.conv_transpose2d(rn(1, 8, 7, 7, seed=45, dev=d), rn(8, 4, 3, 3, seed=46, dev=d), stride=2),
            F.conv2d(x.to(memory_format=torch.channels_last), w, padding=1))


@op("conv_half", "f16", "matrix")
def _(d):
    return F.conv2d(rn(2, 4, 12, 12, seed=47, dtype=torch.float16, dev=d),
                    rn(8, 4, 3, 3, seed=48, dtype=torch.float16, dev=d), padding=1)


@op("linalg", "loose", "matrix")
def _(d):
    a = rn(6, 6, seed=49, dtype=torch.float64, dev=d)
    spd = a @ a.mT + 6 * torch.eye(6, dtype=torch.float64, device=d)
    b = rn(6, 2, seed=50, dtype=torch.float64, dev=d)
    return torch.linalg.solve(spd, b), torch.linalg.cholesky(spd), torch.linalg.inv(spd), torch.linalg.det(spd)


@op("fp8_scaled_mm", "f16", "matrix")
def _(d):
    # Hardware-specific: FP8 matmul needs compute capability 8.9 or newer.
    a = rn(32, 64, seed=51, dev=d).to(torch.float8_e4m3fn)
    b = rn(16, 64, seed=52, dev=d).to(torch.float8_e4m3fn).t()
    one = torch.ones((), device=d)
    return torch._scaled_mm(a, b, scale_a=one, scale_b=one, out_dtype=torch.bfloat16).float()


# --------------------------------------------------------------------------- reductions
@op("reductions", "loose", "reduce")
def _(d):
    x = rn(8, 33, seed=53, dev=d)
    return (x.sum(1), x.mean(0), x.var(1), x.std(), x.amax(1), x.max(1).values, x.argmax(1), x.min(),
            x.prod(1), x.cumsum(1), torch.logsumexp(x, 1), F.softmax(x, 1), F.log_softmax(x, 0), x.norm(dim=1),
            x.abs().sum(dtype=torch.float64))


@op("sort_topk", "exact", "reduce")
def _(d):
    x = rn(5, 40, seed=54, dev=d)
    v, i = torch.topk(x, 5, dim=1)
    s, si = torch.sort(x, dim=1)
    return v, i, s, si, (x > 0).any(1), (x > -5).all()


@op("int_reductions", "exact", "reduce")
def _(d):
    x = ri(-9, 9, 6, 20, seed=55, dev=d)
    return x.sum(1), x.max(), x.cumsum(0), x.to(torch.int32).sum(), x.amin(0)


@op("sort_stable", "exact", "opset_gap")
def _(d):
    return torch.sort(ri(0, 5, 40, seed=90, dev=d), stable=True)


@op("bincount", "exact", "opset_gap")
def _(d):
    return torch.bincount(ri(0, 9, 100, seed=91, dev=d))


# --------------------------------------------------------------------------- indexing
@op("index_gather_scatter", "exact", "index")
def _(d):
    x = rn(10, 6, seed=56, dev=d)
    idx = ri(0, 10, 7, seed=57, dev=d)
    gi = ri(0, 6, 10, 3, seed=58, dev=d)
    # integer-valued addends: CUDA's atomic scatter_add order varies, so only exact sums compare exactly
    sa = torch.zeros(4, 6, device=d).scatter_add_(0, ri(0, 4, 10, 6, seed=59, dev=d), (x * 4).round())
    return (x.index_select(0, idx), x[idx], x.gather(1, gi), sa, x[idx, gi[:7, 0]],
            torch.take_along_dim(x, gi, 1))


@op("scatter_add_float", "f32mm", "index")
def _(d):
    # Float addends: atomics may reorder the sums (last-bit noise), never change them.
    x = rn(10, 6, seed=56, dev=d)
    return torch.zeros(4, 6, device=d).scatter_add_(0, ri(0, 4, 10, 6, seed=59, dev=d), x)


@op("masks_and_puts", "exact", "index")
def _(d):
    x = rn(8, 8, seed=60, dev=d)
    y = x.clone()
    y[x > 0.5] = -1.0
    y.index_put_((ri(0, 8, 5, seed=61, dev=d), ri(0, 8, 5, seed=62, dev=d)), torch.zeros(5, device=d))
    return x[x > 0], x.masked_fill(x < 0, 0.0), y, torch.nonzero(x > 1.0), (x > 0).sum()


@op("embedding_slicing", "exact", "index")
def _(d):
    w = rn(20, 4, seed=63, dev=d)
    x = rn(10, 12, seed=64, dev=d)
    return F.embedding(ri(0, 20, 3, 5, seed=65, dev=d), w), x[::3, 1::4], x.narrow(1, 2, 5), x[-1], x[..., None, 3]


@op("unique_large", "exact", "index")
def _(d):
    x = ri(0, 1000, 20000, seed=66, dev=d)
    u, c = torch.unique(x, return_counts=True)
    return u, c


# --------------------------------------------------------------------------- shapes and strides
@op("shape_ops", "exact", "shape")
def _(d):
    x = rn(2, 3, 4, seed=67, dev=d)
    a, b = x.split([1, 2], 1)
    return (x.view(6, 4), x.reshape(4, 6), x.permute(2, 0, 1).contiguous(), torch.cat([x, x], 1),
            torch.stack([x, x]), a, b, *x.chunk(2, 2), x.flatten(1), x.unsqueeze(0).squeeze(), x.flip(1),
            x.roll(1, 2), x.repeat(1, 2, 1), x.tile(2), x.tril(), x.triu(1), F.pad(x, (1, 2)),
            x[:, :1].expand(2, 3, 4) + 0)


@op("strided_views", "f32", "shape")
def _(d):
    x = rn(6, 8, seed=68, dev=d)
    t = x.t()
    s = x[::2, 1::3]
    e = torch.empty_strided((2, 3), (1, 4), device=d).fill_(1.5)
    return (t + 1, t.exp(), s * 2, s.sum(0), x.as_strided((3, 3), (8, 2), 1) + 0, e + 1, e.clone(), -e,
            x.unfold(1, 3, 2).sum(-1), x.diagonal() * 1)


@op("inplace_views", "f32", "shape")
def _(d):
    x = rn(5, 5, seed=69, dev=d)
    x[:, 1].add_(1.0)
    x.t()[0].mul_(2.0)
    x.diagonal().zero_()
    v = x.view(25)
    v[::7] = 3.0
    return x


# --------------------------------------------------------------------------- nn functional
@op("norms_pools_losses", "loose", "nn")
def _(d):
    x = rn(4, 6, 8, 8, seed=70, dev=d)
    t = ri(0, 6, 4, seed=71, dev=d)
    return (F.layer_norm(x, (8, 8)), F.batch_norm(x, None, None, training=True), F.group_norm(x, 3),
            F.max_pool2d(x, 2), F.avg_pool2d(x, 3, 1), F.adaptive_avg_pool2d(x, 1),
            F.interpolate(x, scale_factor=2, mode="bilinear"), F.cross_entropy(x.mean((2, 3)), t),
            F.mse_loss(x, x.flip(0)), F.binary_cross_entropy_with_logits(x, x.sigmoid()))


@op("sdpa_f32", "loose", "nn")
def _(d):
    q, k, v = (rn(2, 4, 16, 8, seed=s, dev=d) for s in (72, 73, 74))
    return F.scaled_dot_product_attention(q, k, v), F.scaled_dot_product_attention(q, k, v, is_causal=True)


@op("sdpa_f16", "f16", "nn")
def _(d):
    q, k, v = (rn(2, 4, 16, 8, seed=s, dtype=torch.float16, dev=d) for s in (75, 76, 77))
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)


@op("autograd_grads", "loose", "nn")
def _(d):
    w1 = rn(10, 16, seed=78, dev=d).requires_grad_()
    w2 = rn(16, 3, seed=79, dev=d).requires_grad_()
    x = rn(8, 10, seed=80, dev=d)
    out = (torch.tanh(x @ w1) @ w2).log_softmax(1)
    loss = F.nll_loss(out, ri(0, 3, 8, seed=81, dev=d))
    g1, g2 = torch.autograd.grad(loss, (w1, w2))
    return loss.detach(), g1, g2


@op("double_backward", "loose", "nn")
def _(d):
    x = rn(6, seed=82, dev=d).requires_grad_()
    y = (x.sin() * x).sum()
    (g,) = torch.autograd.grad(y, x, create_graph=True)
    (gg,) = torch.autograd.grad(g.sum(), x)
    return g.detach(), gg


# --------------------------------------------------------------------------- training workloads
class Tiny(nn.Module):
    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        if kind == "mlp":
            self.net = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 10))
        elif kind == "cnn":
            self.net = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
                                     nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
                                     nn.Flatten(), nn.Linear(32, 10))
        elif kind in ("lstm", "gru"):
            self.rnn = (nn.LSTM if kind == "lstm" else nn.GRU)(16, 32, num_layers=2, batch_first=True)
            self.head = nn.Linear(32, 10)
        elif kind == "transformer":
            self.emb = nn.Embedding(50, 32)
            layer = nn.TransformerEncoderLayer(32, 4, 64, dropout=0.0, batch_first=True)
            self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.head = nn.Linear(32, 10)

    def forward(self, x):
        if self.kind in ("mlp", "cnn"):
            return self.net(x)
        if self.kind in ("lstm", "gru"):
            return self.head(self.rnn(x)[0][:, -1])
        return self.head(self.enc(self.emb(x)).mean(1))


def batch(kind: str, step: int, bs: int = 8, seq: int = 12):
    s = 1000 + step
    if kind == "mlp":
        return rn(bs, 32, seed=s), ri(0, 10, bs, seed=s + 500)
    if kind == "cnn":
        return rn(bs, 3, 16, 16, seed=s), ri(0, 10, bs, seed=s + 500)
    if kind in ("lstm", "gru"):
        return rn(bs, seq, 16, seed=s), ri(0, 10, bs, seed=s + 500)
    return ri(0, 50, bs, seq, seed=s), ri(0, 10, bs, seed=s + 500)


def make_opt(kind, params, dev):
    cap = torch.device(dev).type != "cpu"    # native capturable needs a non-CPU device
    if kind in ("mlp", "lstm"):
        return torch.optim.SGD(params, lr=0.05, momentum=0.9)
    if kind == "cnn":
        return torch.optim.Adam(params, lr=1e-3, capturable=cap)
    return torch.optim.AdamW(params, lr=1e-3, capturable=cap)


def train(kind: str, dev, mode: str = "eager", steps: int = 6, wrap=None, amp: str | None = None,
          shapes: tuple[int, ...] | None = None) -> dict:
    torch.manual_seed(0)
    model = Tiny(kind).to(dev)
    opt = make_opt(kind, model.parameters(), dev)
    scaler = torch.amp.GradScaler(dev.type if hasattr(dev, "type") else "cuda") if amp == "fp16" else None

    def step(x, y):
        opt.zero_grad(set_to_none=True)
        if amp:
            dt = torch.float16 if amp == "fp16" else torch.bfloat16
            with torch.autocast(dev.type, dtype=dt):
                loss = F.cross_entropy(model(x), y)
        else:
            loss = F.cross_entropy(model(x), y)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
        return loss

    fn = wrap(step) if wrap else step
    losses = []
    for i in range(steps):
        seq = shapes[i % len(shapes)] if shapes else 12
        x, y = batch(kind, i, seq=seq)
        losses.append(fn(x.to(dev), y.to(dev)).detach().clone())
    out = {"losses": torch.stack([v.float() for v in losses]).cpu(),
           "params": torch.cat([p.detach().float().flatten() for p in model.parameters()]).cpu()}
    for attr in ("replays", "guard_failures"):
        if hasattr(fn, attr):
            out[attr] = getattr(fn, attr)
    return out


def train_case(name, tol="train"):
    def deco(fn):
        TRAIN[name] = (fn, tol)
        return fn
    return deco


for _k in ("mlp", "cnn", "lstm", "gru", "transformer"):
    train_case(f"train_{_k}")(lambda dev, wrap=None, _k=_k: train(_k, dev, wrap=wrap))

train_case("train_mlp_amp_bf16", "amp")(lambda dev, wrap=None: train("mlp", dev, amp="bf16", wrap=wrap))
train_case("train_mlp_amp_fp16_scaler", "amp")(lambda dev, wrap=None: train("mlp", dev, amp="fp16", wrap=wrap))
train_case("train_gru_shapes")(lambda dev, wrap=None: train("gru", dev, steps=9, shapes=(8, 12, 16), wrap=wrap))


@train_case("activation_checkpointing")
def _(dev, wrap=None):
    from torch.utils.checkpoint import checkpoint
    torch.manual_seed(0)
    m = Tiny("mlp").to(dev)
    x, y = batch("mlp", 0)
    x, y = x.to(dev), y.to(dev)
    h = checkpoint(lambda t: m.net[:4](t), x, use_reentrant=False)
    loss = F.cross_entropy(m.net[4:](h), y)
    loss.backward()
    return {"losses": loss.detach().float().reshape(1).cpu(),
            "params": torch.cat([p.grad.flatten() for p in m.parameters()]).cpu()}


@train_case("hf_tiny_gpt2")
def _(dev, wrap=None):
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=64, n_positions=32, n_embd=32, n_layer=2, n_head=4, resid_pdrop=0.0,
                     embd_pdrop=0.0, attn_pdrop=0.0)
    model = GPT2LMHeadModel(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, capturable=torch.device(dev).type != "cpu")

    def step(ids):
        opt.zero_grad(set_to_none=True)
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        opt.step()
        return loss

    fn = wrap(step) if wrap else step
    losses = [fn(ri(0, 64, 4, 16, seed=2000 + i).to(dev)).detach().clone() for i in range(5)]
    with torch.no_grad():
        model.eval()
        gen_ids = model.generate(ri(0, 64, 1, 4, seed=7).to(dev), max_new_tokens=6, do_sample=False,
                                 pad_token_id=0)
    out = {"losses": torch.stack(losses).float().cpu(),
           "params": torch.cat([p.detach().float().flatten() for p in model.parameters()]).cpu(),
           "generate": gen_ids.cpu()}
    if hasattr(fn, "replays"):
        out["replays"] = fn.replays
    return out


# --------------------------------------------------------------------------- comparison helpers
def to_cpu(v):
    if isinstance(v, torch.Tensor):
        return v.detach().cpu()
    if isinstance(v, (tuple, list)):
        return [to_cpu(x) for x in v]
    if isinstance(v, dict):
        return {k: to_cpu(x) for k, x in v.items()}
    return v


def flat(v):
    if isinstance(v, torch.Tensor):
        return [v]
    if isinstance(v, (list, tuple)):
        return [t for x in v for t in flat(x)]
    if isinstance(v, dict):
        return [t for k in sorted(v) if k not in ("replays", "guard_failures") for t in flat(v[k])]
    return []


def compare(got, want, tol: str) -> tuple[str | None, float]:
    """(None, max abs diff) when equal within tolerance, else (the first difference, max abs diff)."""
    g, w = flat(got), flat(want)
    if len(g) != len(w):
        return f"{len(g)} outputs, native has {len(w)}", math.inf
    rtol, atol = TOL[tol]
    worst = 0.0
    for i, (a, b) in enumerate(zip(g, w)):
        if a.shape != b.shape or a.dtype != b.dtype:
            return f"output {i}: {a.dtype}{list(a.shape)} vs native {b.dtype}{list(b.shape)}", math.inf
        if a.dtype == torch.bool or not (a.is_floating_point() or a.is_complex()):
            if not torch.equal(a, b):
                return f"output {i}: {(a != b).sum().item()} of {a.numel()} elements differ", math.inf
            continue
        diff = (a.double() - b.double()).abs().nan_to_num(0.0)
        if diff.numel():
            worst = max(worst, diff.max().item())
        if not torch.allclose(a.double(), b.double(), rtol=rtol, atol=atol, equal_nan=True):
            return f"output {i}: max abs diff {diff.max().item():.3g} (rtol {rtol}, atol {atol})", worst
    return None, worst


def run_all(dev, cases: dict, wrap=None) -> dict:
    out = {}
    for name, (fn, *_rest) in cases.items():
        t = time.time()
        try:
            r = fn(dev) if wrap is None else fn(dev, wrap=wrap)
            out[name] = {"ok": True, "value": to_cpu(r), "seconds": time.time() - t}
        except Exception as e:  # noqa: BLE001 - every failure is a result
            out[name] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:2000], "type": type(e).__name__,
                         "seconds": time.time() - t}
    return out


# --------------------------------------------------------------------------- entry points
def reference(args) -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device(args.device)
    res = {"ops": run_all(dev, OPS), "train": run_all(dev, TRAIN), "meta": {"torch": torch.__version__}}
    if dev.type == "cuda":
        res["meta"].update(device=torch.cuda.get_device_name(0), capability=torch.cuda.get_device_capability(0))
    try:
        import transformers
        res["meta"]["transformers"] = transformers.__version__
    except ImportError:
        pass
    torch.save(res, args.out)
    bad = [k for g in ("ops", "train") for k, v in res[g].items() if not v["ok"]]
    print(json.dumps({"saved": args.out, "native_errors": bad}))


def classify(name, mine, ref, tol, refusal_types) -> dict:
    case = {"id": name, "seconds": round(mine.get("seconds", 0), 3)}
    if ref is None:
        case.update(status="skip", detail="no native reference")
    elif not ref["ok"] and not mine["ok"]:
        case.update(status="skip", detail=f"hardware/native limit: native {ref['error'][:300]}; "
                                          f"reFLOP {mine['error'][:300]}")
    elif not ref["ok"]:
        case.update(status="fail", detail=f"native failed but reFLOP ran: {ref['error'][:300]}")
    elif not mine["ok"]:
        status = "xfail" if mine["type"] in refusal_types else "fail"
        case.update(status=status, detail=mine["error"])
    else:
        diff, worst = compare(mine["value"], ref["value"], tol)
        case.update(status="fail" if diff else "pass", max_abs_diff=worst,
                    detail=diff or f"matches native ({tol}, max abs diff {worst:.3g})")
    return case


def _usage(reflop) -> dict:
    try:
        return reflop.usage()
    except Exception as e:  # noqa: BLE001 - an in-process session has no usage
        return {"error": f"{type(e).__name__}: {e}"}


def guest(args) -> None:
    import reflop

    refusals = {"UnsupportedOperatorError", "CaptureError"}
    warnings.filterwarnings("error", message=".*running it on the client CPU.*")
    ref = torch.load(args.ref, weights_only=False) if args.ref else {"ops": {}, "train": {}}
    t = time.time()
    dev = reflop.device(allow_local_fallback=False, numerics=NUMERICS, kind=args.kind, local=args.local)
    cases = [{"id": "session_open", "status": "pass", "seconds": round(time.time() - t, 3),
              "detail": f"numerics {reflop.numerics(dev)}"}]
    usage0 = _usage(reflop)
    only = set(args.only.split(",")) if args.only else None
    def sel(d):
        return ({k: v for k, v in d.items() if only is None or k in only})
    mine = run_all(dev, sel(OPS))
    for name, r in mine.items():
        cases.append({**classify(name, r, ref["ops"].get(name), OPS[name][1], refusals), "group": OPS[name][2]})
    mine = run_all(dev, sel(TRAIN))
    for name, r in mine.items():
        cases.append({**classify(name, r, ref["train"].get(name), TRAIN[name][1], refusals), "group": "train"})
    # The same training steps under reflop.capture / gcapture, against native eager.
    for wrapname, wrap in (("capture", reflop.capture), ("gcapture", reflop.gcapture)):
        names = ["train_mlp", "train_cnn", "train_lstm", "train_transformer"] if wrapname == "capture" else \
            ["train_gru_shapes", "train_mlp", "hf_tiny_gpt2"]
        for name in names:
            if only is not None and name not in only:
                continue
            r = run_all(dev, {name: TRAIN[name]}, wrap=wrap)[name]
            c = classify(f"{name}[{wrapname}]", r, ref["train"].get(name), TRAIN[name][1], refusals)
            replays = r.get("value", {}).get("replays") if r["ok"] else None
            if c["status"] == "pass":
                if not replays:
                    c.update(status="fail", detail=f"{c['detail']}; but no call was replayed")
                else:
                    c["detail"] += f"; {replays} replays"
            cases.append({**c, "group": wrapname})
    reflop.synchronize()
    usage1 = _usage(reflop)
    b0, b1 = usage0.get("by_device") or {}, usage1.get("by_device") or {}
    dev_s = {k: round(b1.get(k, 0) - b0.get(k, 0), 3) for k in b1}
    gpu = {k: v for k, v in dev_s.items() if v > 0 and k != "cpu"}
    cases.append({"id": "work_ran_on_remote_gpu", "group": "remote",
                  "status": "pass" if gpu and dev_s.get("cpu", 0) == 0 else "fail",
                  "detail": f"device seconds added by this run: {dev_s}", "data": {"usage": str(usage1)}})
    cases.append({"id": "client_stats", "group": "remote", "status": "pass",
                  "detail": json.dumps({str(k): v for k, v in reflop.stats().items()}, default=str)[:1500]})
    reflop.close()
    out = {"cases": cases, "seconds": round(time.time() - t, 1), "reflop": reflop.__version__,
           "torch": torch.__version__}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(json.dumps({k: sum(c["status"] == k for c in cases) for k in ("pass", "fail", "xfail", "skip")}))


def _small(v):
    """Tensors of up to 64 elements as lists, others as their shape and sum, for a mismatch report."""
    out = []
    for t in flat(v):
        t = t.detach().cpu()
        if t.numel() <= 64:
            out.append({"dtype": str(t.dtype), "shape": list(t.shape), "values": t.flatten().tolist()})
        else:
            out.append({"dtype": str(t.dtype), "shape": list(t.shape), "sum": t.double().sum().item()})
    return out


def loop(args) -> None:
    """Run the op workloads over and over against the native reference and record every mismatch
    with its values (GH#238). Phase 1: each pass in a new session, every op in order, as the guest
    stage runs them. Phase 2: one session repeating the target op, the op run before it and --also."""
    import reflop

    refusals = {"UnsupportedOperatorError", "CaptureError"}
    ref = torch.load(args.ref, weights_only=False)["ops"]
    names = list(OPS)
    events: list[dict] = []
    counts = {"passes": 0, "op_runs": 0, "tight_rounds": 0}

    def check(name, r, phase, n):
        counts["op_runs"] += 1
        c = classify(name, r, ref.get(name), OPS[name][1], refusals)
        if c["status"] != "fail":
            return
        ev = {**c, "phase": phase, "round": n, "at_seconds": round(time.time() - t0, 1)}
        if r["ok"] and ref.get(name, {}).get("ok"):
            ev["got"], ev["want"] = _small(r["value"]), _small(ref[name]["value"])
        events.append(ev)
        print(json.dumps({"mismatch": name, "phase": phase, "round": n, "detail": c["detail"]}), flush=True)

    def session():
        return reflop.device(allow_local_fallback=False, numerics=NUMERICS, kind=args.kind, local=args.local)

    t0 = time.time()
    while time.time() - t0 < args.minutes * 60:
        dev = session()
        for name, r in run_all(dev, OPS).items():
            check(name, r, "full", counts["passes"])
        reflop.close()
        counts["passes"] += 1
    k = names.index(args.target)
    tight = list(dict.fromkeys([names[k - 1], args.target, *filter(None, (args.also or "").split(","))]))
    dev = session()
    t1 = time.time()
    while time.time() - t1 < args.tight_minutes * 60:
        for name, r in run_all(dev, {n: OPS[n] for n in tight}).items():
            check(name, r, "tight", counts["tight_rounds"])
        counts["tight_rounds"] += 1
    reflop.close()
    out = {**counts, "tight_ops": tight, "seconds": round(time.time() - t0, 1), "events": events,
           "reflop": reflop.__version__, "torch": torch.__version__}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k != "events"} | {"mismatches": len(events)}))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reference")
    r.add_argument("--out", required=True)
    r.add_argument("--device", default="cuda")
    g = sub.add_parser("guest")
    g.add_argument("--ref")
    g.add_argument("--out", required=True)
    g.add_argument("--only", help="comma-separated case names")
    g.add_argument("--kind", default="cuda", help="session kind: cuda, cpu or auto")
    g.add_argument("--local", help="in-process worker (cpu/cuda), to try this script without a reflopd")
    lp = sub.add_parser("loop")
    lp.add_argument("--ref", required=True)
    lp.add_argument("--out", required=True)
    lp.add_argument("--minutes", type=float, default=3, help="phase 1: full passes, a new session each")
    lp.add_argument("--tight-minutes", type=float, default=1.5, help="phase 2: the target op in one session")
    lp.add_argument("--target", default="index_gather_scatter")
    lp.add_argument("--also", default="scatter_add_float", help="comma-separated ops to add to phase 2")
    lp.add_argument("--kind", default="cuda")
    lp.add_argument("--local", help="in-process worker (cpu/cuda), to try this script without a reflopd")
    a = p.parse_args()
    {"reference": reference, "guest": guest, "loop": loop}[a.cmd](a)


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)
