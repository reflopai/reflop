# SPDX-License-Identifier: Apache-2.0
"""Trusted server implementations of reflop-native operators (PLAN.md §8.5).

The table below maps literal names to functions defined in this file. The
generated op table refers to these names; nothing is looked up from client
data.
"""

from __future__ import annotations

import math

import torch

aten = torch.ops.aten


def is_native(op) -> bool:
    return isinstance(op.fn, tuple) and op.fn[0] == "native"


def _short(name: str) -> str:
    return name.split(".")[1]


def _clone_list(ts):
    return [t.clone() for t in ts]


# ---------------------------------------------------------------- implementations


def dataset_gather(dataset, indices):
    return dataset.gather(indices)


def bounds_check(index, size, sentinel=None):
    return index  # the check itself runs in validators (E2)


def nonzero_count(t):
    return torch.count_nonzero(t).to(torch.int64)


def mask_count(mask):
    return mask.to(torch.bool).sum(dtype=torch.int64)


def randperm_seeded(n, seed, dtype=torch.int64, *, device=None):
    g = torch.Generator(device=device or "cpu")
    g.manual_seed(seed)
    return torch.randperm(n, generator=g, dtype=dtype, device=device or "cpu")


def _scalar_tensor(v, like):
    return torch.tensor(v, dtype=torch.float32, device=like.device)


def fused_adam(params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, lr, beta1, beta2,
               weight_decay, eps, amsgrad, maximize, grad_scale=None, found_inf=None, *, _adamw=False):
    p, m, v, mx, st = (_clone_list(params), _clone_list(exp_avgs), _clone_list(exp_avg_sqs),
                       _clone_list(max_exp_avg_sqs), _clone_list(state_steps))
    if not p:
        return p, m, v, mx, st
    f = torch._fused_adamw_ if _adamw else torch._fused_adam_
    f(p, list(grads), m, v, mx, st, lr=lr, beta1=beta1, beta2=beta2, weight_decay=weight_decay, eps=eps,
      amsgrad=amsgrad, maximize=maximize, grad_scale=grad_scale, found_inf=found_inf)
    return p, m, v, mx, st


def fused_adamw(*args, **kwargs):
    return fused_adam(*args, _adamw=True, **kwargs)


def fused_sgd(params, grads, momentum_buffers, weight_decay, momentum, lr, dampening, nesterov, maximize,
              is_first_step, grad_scale=None, found_inf=None):
    p, mb = _clone_list(params), _clone_list(momentum_buffers)
    if p:
        torch._fused_sgd_(p, list(grads), mb, weight_decay=weight_decay, momentum=momentum, lr=lr,
                          dampening=dampening, nesterov=nesterov, maximize=maximize, is_first_step=is_first_step,
                          grad_scale=grad_scale, found_inf=found_inf)
    return p, mb


def fused_adagrad(params, grads, state_sums, state_steps, lr, lr_decay, weight_decay, eps, maximize,
                  grad_scale=None, found_inf=None):
    p, ss, st = _clone_list(params), _clone_list(state_sums), _clone_list(state_steps)
    if p:
        torch._fused_adagrad_(p, list(grads), ss, st, lr=lr, lr_decay=lr_decay, weight_decay=weight_decay,
                              eps=eps, maximize=maximize, grad_scale=grad_scale, found_inf=found_inf)
    return p, ss, st


def amp_unscale_and_check(grads, found_inf, inv_scale):
    g = _clone_list(grads)
    fi = found_inf.clone()
    if g:
        torch._amp_foreach_non_finite_check_and_unscale_(g, fi, inv_scale)
    return g, fi


def amp_update_scale(scale, growth_tracker, found_inf, growth_factor, backoff_factor, growth_interval):
    s, gt = scale.clone(), growth_tracker.clone()
    torch._amp_update_scale_(s, gt, found_inf, growth_factor, backoff_factor, growth_interval)
    return s, gt


# ---------------------------------------------------------------- attention (ADR-070, ADR-071)
#
# reflop.sdpa is F.scaled_dot_product_attention without a mask, dropout or
# GQA, and the worker picks the kernel. The backward takes only grad_out and
# the inputs, never an out or logsumexp from the Guest: a kernel that needs
# them gets them from a forward the worker runs again itself. The math path
# is PyTorch's _scaled_dot_product_attention_math written out (bit-identical
# forward and gradients, tests/security/corpus/test_sdpa_native.py), because
# the worker runs without autograd (PLAN.md §9.3).
#
# The choice depends on shapes, dtypes, is_causal (a constant), the device and
# the session's numerics only, never on the runtime scale, so V5 sizes the
# kernel that runs (cost._sdpa_workspace).

_LOW = (torch.float16, torch.bfloat16)
FUSED_OPS = ("reflop.sdpa.default", "reflop.sdpa_backward.default")
# What PyTorch's own checks allow on this worker's GPU (core.detect_capabilities
# probes it once, before any Guest input): {"flash": bool, "efficient": bool}.
CUDA_FUSED: dict = {}
# The CUDA allowlist (ADR-071): head dims a multiple of 8 and at most 256.
MAX_HEAD_DIM = 256


def _sdpa_scale(e: int, scale) -> float:
    if scale is not None:
        return float(scale)
    return 1.0 / math.sqrt(e) if e else math.inf  # PyTorch's calculate_scale divides in C++ floats


def kernel(q, k, v, is_causal, device_type: str) -> str:
    """"flash", "efficient", "cpu_flash" or "math" for these shapes (meta or
    real tensors)."""
    if torch.are_deterministic_algorithms_enabled():
        return "math"
    if not all(n > 0 for n in (*q.shape, *k.shape, *v.shape)):
        return "math"  # empty sequences: SIGFPE in the CPU flash kernel (BUGS.md #37)
    e, ev = q.shape[-1], v.shape[-1]
    if device_type == "cpu":
        return "cpu_flash" if e == ev else "math"
    if device_type != "cuda" or q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return "math"
    if e % 8 or ev % 8 or e > MAX_HEAD_DIM or ev > MAX_HEAD_DIM:
        return "math"
    b, h, l_ = q.shape[:3]
    if max(q.numel(), k.numel(), v.numel(), b * h * l_ * ev) >= 1 << 31:
        return "math"  # PyTorch refuses these strides; never rely on it (V5 refuses math this big)
    # Flash's causal mask is aligned bottom-right when L != S; is_causal means
    # top-left, so that call takes efficient (as PyTorch's own choice does).
    # Flash's grid puts batch and heads in CUDA grid dims y and z, at most
    # 65535 ("invalid argument" at 65536); efficient takes them.
    if (CUDA_FUSED.get("flash") and q.dtype in _LOW and e == ev and b <= 65535 and h <= 65535
            and (not is_causal or q.shape[-2] == k.shape[-2])):
        return "flash"
    return "efficient" if CUDA_FUSED.get("efficient") else "math"


def _positive_scale(q, scale):
    """(q', scale', sign): the fused kernels need scale > 0 (CUDA flash gives
    NaN otherwise, CPU flash with is_causal too). softmax(s q kᵀ) equals
    softmax(|s| (-q) kᵀ) for s < 0, and softmax(1 (0 q) kᵀ) for s = 0;
    dq = sign · dq'. A non-finite scale is passed on as it is."""
    s = _sdpa_scale(q.shape[-1], scale)
    if s > 0 or not math.isfinite(s):
        return q, scale, 1.0
    if s < 0:
        return -q, -s, -1.0
    return torch.zeros_like(q), 1.0, 0.0


def _fused_forward(kind, q, k, v, is_causal, scale):
    """The kernel's forward on worker-made contiguous inputs: (out, state)."""
    if kind == "cpu_flash":
        out, lse = aten._scaled_dot_product_flash_attention_for_cpu(q, k, v, 0.0, is_causal, scale=scale)
        return out, (lse,)
    if kind == "flash":
        out, lse, cq, ck, mq, mk, seed, offset, _ = aten._scaled_dot_product_flash_attention(
            q, k, v, 0.0, is_causal, False, scale=scale)
        return out, (lse, cq, ck, mq, mk, seed, offset)
    out, lse, seed, offset = aten._scaled_dot_product_efficient_attention(q, k, v, None, True, 0.0, is_causal,
                                                                          scale=scale)
    return out, (lse, seed, offset)


def _fused_backward(kind, g, q, k, v, out, st, is_causal, scale):
    if kind == "cpu_flash":
        return aten._scaled_dot_product_flash_attention_for_cpu_backward(g, q, k, v, out, st[0], 0.0, is_causal,
                                                                         scale=scale)
    if kind == "flash":
        lse, cq, ck, mq, mk, seed, offset = st
        return aten._scaled_dot_product_flash_attention_backward(g, q, k, v, out, lse, cq, ck, mq, mk, 0.0, is_causal,
                                                                 seed, offset, scale=scale)
    lse, seed, offset = st
    return aten._scaled_dot_product_efficient_attention_backward(g, q, k, v, None, out, lse, seed, offset, 0.0,
                                                                 [True, True, True, False], is_causal,
                                                                 scale=scale)[:3]


def _math_probs(q, k, v, is_causal, scale):
    acc = torch.float32 if q.dtype in _LOW else q.dtype
    if acc != q.dtype:
        q, k, v = q.to(acc), k.to(acc), v.to(acc)
    s = _sdpa_scale(q.shape[-1], scale)
    sf = math.sqrt(abs(s))
    qs = q * (-sf if s < 0 else sf)
    kt = k.transpose(-2, -1) * sf
    attn = torch.matmul(qs, kt)
    if is_causal:
        L, S = q.shape[-2], k.shape[-2]
        keep = torch.ones(L, S, dtype=torch.bool, device=q.device).tril()
        mask = torch.where(keep, torch.scalar_tensor(0.0, dtype=acc, device=q.device),
                           torch.scalar_tensor(-math.inf, dtype=acc, device=q.device))
        attn = attn.add(mask)
    return qs, kt, v, aten._safe_softmax(attn, -1), -sf if s < 0 else sf, sf


def sdpa(query, key, value, is_causal=False, scale=None):
    kind = kernel(query, key, value, is_causal, query.device.type)
    if kind != "math":
        q, scale, _ = _positive_scale(query, scale)
        out, _ = _fused_forward(kind, q.contiguous(), key.contiguous(), value.contiguous(), is_causal, scale)
        return out.contiguous()
    _, _, v, p, _, _ = _math_probs(query, key, value, is_causal, scale)
    return torch.matmul(p, v).to(query.dtype).contiguous()


def sdpa_backward(grad_out, query, key, value, is_causal=False, scale=None):
    kind = kernel(query, key, value, is_causal, query.device.type)
    if kind != "math":
        q, scale, sign = _positive_scale(query, scale)
        q, k, v = q.contiguous(), key.contiguous(), value.contiguous()
        out, st = _fused_forward(kind, q, k, v, is_causal, scale)
        dq, dk, dv = _fused_backward(kind, grad_out.contiguous(), q, k, v, out, st, is_causal, scale)
        if sign != 1.0:
            dq = dq * sign
        return dq.contiguous(), dk.contiguous(), dv.contiguous()
    qs, kt, v, p, qf, kf = _math_probs(query, key, value, is_causal, scale)
    g = grad_out.to(p.dtype)
    dp = torch.matmul(g, v.transpose(-2, -1))
    dv = torch.matmul(p.transpose(-2, -1), g)
    ds = aten._softmax_backward_data(dp, p, -1, p.dtype)
    dq = torch.matmul(ds, kt.transpose(-2, -1)) * qf
    dk = (torch.matmul(qs.transpose(-2, -1), ds) * kf).transpose(-2, -1)
    dt = query.dtype
    return dq.to(dt).contiguous(), dk.to(dt).contiguous(), dv.to(dt).contiguous()

IMPL = {
    "dataset_gather": dataset_gather, "bounds_check": bounds_check, "nonzero_count": nonzero_count,
    "mask_count": mask_count, "randperm_seeded": randperm_seeded, "fused_adam": fused_adam,
    "fused_adamw": fused_adamw, "fused_sgd": fused_sgd, "fused_adagrad": fused_adagrad,
    "amp_unscale_and_check": amp_unscale_and_check, "amp_update_scale": amp_update_scale,
    "sdpa": sdpa, "sdpa_backward": sdpa_backward,
}


def call(name: str, pos, kw, device):
    short = _short(name)
    f = IMPL[short]
    if short == "randperm_seeded":
        kw = dict(kw, device=device)
    return f(*pos, **kw)


# ---------------------------------------------------------------- meta


def _meta_like(ts):
    return [torch.empty_like(t, device="meta") for t in ts]


def meta(name: str, pos, kw):
    short = _short(name)
    a = list(pos)
    if short == "dataset_gather":
        ds, idx = a
        if idx.dim() != 1:
            raise ValueError("indices must be 1-D")
        return torch.empty((idx.shape[0], *ds.shape[1:]), dtype=ds.dtype, device="meta")
    if short == "bounds_check":
        return torch.empty_like(a[0], device="meta")
    if short in ("nonzero_count", "mask_count"):
        return torch.empty((), dtype=torch.int64, device="meta")
    if short == "randperm_seeded":
        n, _seed = a[0], a[1]
        dt = a[2] if len(a) > 2 else torch.int64
        if n < 0:
            raise ValueError("n must be non-negative")
        return torch.empty((n,), dtype=dt, device="meta")
    if short in ("fused_adam", "fused_adamw"):
        params, grads, m, v, mx, st = a[:6]
        amsgrad = a[11]
        _like_params(params, grads, m, v, *((mx,) if amsgrad else ()))
        if not amsgrad and mx:
            raise ValueError("max_exp_avg_sqs must be empty without amsgrad")
        _steps(params, st)
        _scales(a[13:15])
        return _meta_like(params), _meta_like(m), _meta_like(v), _meta_like(mx), _meta_like(st)
    if short == "fused_sgd":
        params, grads, mb = a[:3]
        _like_params(params, grads, *((mb,) if mb else ()))
        _scales(a[10:12])
        return _meta_like(params), _meta_like(mb)
    if short == "fused_adagrad":
        params, grads, ss, st = a[:4]
        _like_params(params, grads, ss)
        _steps(params, st)
        _scales(a[9:11])
        return _meta_like(params), _meta_like(ss), _meta_like(st)
    if short == "amp_unscale_and_check":
        grads, fi, inv = a
        _one_float(fi, "found_inf")
        _one_float(inv, "inv_scale")
        return _meta_like(grads), torch.empty_like(fi, device="meta")
    if short == "amp_update_scale":
        scale, tracker, fi = a[:3]
        _one_float(scale, "scale")
        _one_float(fi, "found_inf")
        if tracker.numel() != 1 or tracker.dtype != torch.int32:
            raise ValueError("growth_tracker must be one int32 element")
        return torch.empty_like(a[0], device="meta"), torch.empty_like(a[1], device="meta")
    # Shapes and dtypes are checked by validators.sdpa_static first.
    if short == "sdpa":
        q, v = a[0], a[2]
        return torch.empty((*q.shape[:-1], v.shape[-1]), dtype=q.dtype, device="meta")
    if short == "sdpa_backward":
        return tuple(torch.empty(t.shape, dtype=t.dtype, device="meta") for t in a[1:4])
    raise NotImplementedError(name)


# The fused kernels walk every list with params[i]'s size and dtype; PyTorch
# checks the lists' lengths only (ADR-043).


def _like_params(params, *lists):
    for lst in lists:
        if len(lst) != len(params):
            raise ValueError("tensor lists must have equal lengths")
    for i, p in enumerate(params):
        for lst in lists:
            if tuple(lst[i].shape) != tuple(p.shape) or lst[i].dtype != p.dtype:
                raise ValueError(f"tensor {i} is {lst[i].dtype}{list(lst[i].shape)}; its param is "
                                 f"{p.dtype}{list(p.shape)}")


def _steps(params, steps):
    if len(steps) != len(params):
        raise ValueError("state_steps must have one tensor per param")
    for t in steps:
        if t.numel() != 1:
            raise ValueError("each state step must have one element")


def _scales(ts):
    for t in ts:
        if t is not None:
            _one_float(t, "grad_scale and found_inf")


def _one_float(t, what):
    if t.numel() != 1 or t.dtype != torch.float32:
        raise ValueError(f"{what} must be one float32 element, got {t.dtype}{list(t.shape)}")
