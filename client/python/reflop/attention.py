# SPDX-License-Identifier: Apache-2.0
"""F.scaled_dot_product_attention on reflop tensors as one node (ADR-070).

PyTorch runs attention on a PrivateUse1 device through its math
decomposition, about 25 recorded ops forward and 25 backward, with the
(B, H, L, S) scores as node outputs. When the call fits reflop.sdpa (no mask,
no dropout, no GQA, 4-D inputs of one floating dtype), the client records
one reflop.sdpa node instead, and its backward one reflop.sdpa_backward
node, and the worker picks the kernel. The backward sends grad_out and the
inputs only; the worker recomputes what its kernel needs.

Anything else, a server without the ops, or a program that limited SDPA to
the math backend (torch.nn.attention.sdpa_kernel(SDPBackend.MATH)) keeps the
decomposition, as before. Inside reflop.capture's recording the op is used
only where it was measured faster than the decomposition's replay
(_worth_it, ADR-071).
"""

from __future__ import annotations

import math

import torch

from .natives import op

SDPA = torch._C._nn.scaled_dot_product_attention  # F.scaled_dot_product_attention
_OPS = ("reflop.sdpa.default", "reflop.sdpa_backward.default")
_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_ARGS = ("query", "key", "value", "attn_mask", "dropout_p", "is_causal", "scale", "enable_gqa")
_DEFAULTS = (None, 0.0, False, None, False)


def _bind(args, kwargs):
    if len(args) > len(_ARGS) or any(k not in _ARGS for k in kwargs):
        return None
    vals = dict(zip(_ARGS, args))
    for name, default in zip(_ARGS[3:], _DEFAULTS):
        vals.setdefault(name, kwargs.get(name, default))
    for name in _ARGS[:3]:
        if name not in vals:
            if name not in kwargs:
                return None
            vals[name] = kwargs[name]
    return vals


def _fits(q, k, v) -> bool:
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        return False
    if q.dtype not in _DTYPES or k.dtype != q.dtype or v.dtype != q.dtype:
        return False
    b, h, _, e = q.shape
    s = k.shape[2]
    return tuple(k.shape) == (b, h, s, e) and tuple(v.shape[:3]) == (b, h, s)


def _worth_it(sess, q, k, v) -> bool:
    """Whether recording reflop.sdpa beats the decomposition here (ADR-070,
    ADR-071, measured on the Owner's workstation, 2026-11-29).

    Eager: always, on every session: the client records 2 ops instead of
    ~49, which outweighs any kernel (0.21-0.82x on a CPU session).

    Captured (reflop.capture is recording the step): only where the kernel
    the worker will pick beats the decomposition's replay. The worker's math
    path recomputes the forward in the backward and lost everywhere (1.04-
    1.95x), so deterministic sessions and calls no fused kernel takes keep
    the decomposition. On a GPU: float16/bfloat16 (flash) always; float32
    (efficient) from 128 tokens on. On a CPU session (CPU flash): bfloat16
    from 128 tokens, other dtypes from 256."""
    from ._pb import graph_pb2 as gpb

    if sess.upload_log is None:  # not inside reflop.capture's recording
        return True
    n = sess.conn.numerics
    if n is not None and n.deterministic:
        return False
    if not all(x > 0 for x in (*q.shape, *k.shape, *v.shape)):
        return False
    e, ev = q.shape[-1], v.shape[-1]
    seq = min(q.shape[-2], k.shape[-2])
    if sess.gdevice.kind != gpb.DEVICE_CUDA:
        return e == ev and seq >= (CPU_BF16_MIN_SEQ if q.dtype == torch.bfloat16 else CPU_MIN_SEQ)
    if not (q.dtype in (torch.float16, torch.bfloat16, torch.float32) and not e % 8 and not ev % 8
            and e <= 256 and ev <= 256):
        return False
    return q.dtype != torch.float32 or seq >= GPU_FP32_MIN_SEQ


GPU_FP32_MIN_SEQ = 128
CPU_BF16_MIN_SEQ = 128
CPU_MIN_SEQ = 256


def _math_only() -> bool:
    """sdpa_kernel(SDPBackend.MATH) (or the matching torch.backends.cuda
    switches) asks for the math backend: keep its exact decomposition."""
    b = torch.backends.cuda
    return not (b.flash_sdp_enabled() or b.mem_efficient_sdp_enabled())


def sdpa(sess, args, kwargs):
    """The result of F.scaled_dot_product_attention through reflop.sdpa, or
    NotImplemented to take the decomposition."""
    from .tensor import RemoteTensor

    a = _bind(args, kwargs or {})
    if a is None:
        return NotImplemented
    q, k, v, scale = a["query"], a["key"], a["value"], a["scale"]
    if not all(isinstance(t, RemoteTensor) and t._rf_storage.session is sess for t in (q, k, v)):
        return NotImplemented
    if a["attn_mask"] is not None or a["enable_gqa"] is not False or isinstance(a["is_causal"], torch.Tensor):
        return NotImplemented
    p = a["dropout_p"]
    if isinstance(p, torch.Tensor) or p != 0.0:
        return NotImplemented
    if scale is not None and (isinstance(scale, (bool, torch.Tensor)) or not isinstance(scale, (int, float))):
        return NotImplemented
    if not all(sess.op_enabled(n) for n in _OPS) or _math_only():
        return NotImplemented
    if torch.is_autocast_enabled("reflop"):
        # The decomposition would meet the autocast kernel registered for
        # aten.scaled_dot_product_attention (autocast.LOWER); this call does
        # not reach the dispatcher, so cast as that kernel does.
        from .autocast import _cast

        dt = torch.get_autocast_dtype("reflop")
        q, k, v = (_cast(t, dt) for t in (q, k, v))
    if not _fits(q, k, v) or not _worth_it(sess, q, k, v):
        return NotImplemented
    causal = bool(a["is_causal"])
    scale = None if scale is None else float(scale)
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
        return _Sdpa.apply(q, k, v, causal, scale)
    return op("sdpa")(q, k, v, causal, scale)


class _Sdpa(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, is_causal, scale):
        ctx.save_for_backward(q, k, v)
        ctx.is_causal, ctx.scale = is_causal, scale
        return op("sdpa")(q, k, v, is_causal, scale)

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v = ctx.saved_tensors
        if torch.is_grad_enabled():
            # create_graph=True: the gradients must be differentiable, so
            # compute them with recorded ops, as the decomposition would.
            return (*math_grads(grad_out, q, k, v, ctx.is_causal, ctx.scale), None, None)
        dq, dk, dv = op("sdpa_backward")(grad_out, q, k, v, ctx.is_causal, ctx.scale)
        return dq, dk, dv, None, None


_LOW = (torch.float16, torch.bfloat16)


def math_grads(grad_out, q, k, v, is_causal, scale):
    """The gradients of PyTorch's math attention, as differentiable ops (the
    worker's math backward in reflop_worker/natives.py, op for op)."""
    dt = q.dtype
    acc = torch.float32 if dt in _LOW else dt
    if acc != dt:
        q, k, v = q.to(acc), k.to(acc), v.to(acc)
    e = q.shape[-1]
    s = float(scale) if scale is not None else (1.0 / math.sqrt(e) if e else math.inf)
    sf = math.sqrt(abs(s))
    qf = -sf if s < 0 else sf
    qs = q * qf
    kt = k.transpose(-2, -1) * sf
    attn = torch.matmul(qs, kt)
    if is_causal:
        L, S = q.shape[-2], k.shape[-2]
        keep = torch.ones(L, S, dtype=torch.bool, device=q.device).tril()
        mask = torch.where(keep, torch.scalar_tensor(0.0, dtype=acc, device=q.device),
                           torch.scalar_tensor(-math.inf, dtype=acc, device=q.device))
        attn = attn.add(mask)
    p = torch.ops.aten._safe_softmax(attn, -1)
    g = grad_out.to(acc)
    dp = torch.matmul(g, v.transpose(-2, -1))
    dv = torch.matmul(p.transpose(-2, -1), g)
    ds = torch.ops.aten._softmax_backward_data(dp, p, -1, acc)
    dq = torch.matmul(ds, kt.transpose(-2, -1)) * qf
    dk = (torch.matmul(qs.transpose(-2, -1), ds) * sf).transpose(-2, -1)
    return dq.to(dt), dk.to(dt), dv.to(dt)


def reference(q, k, v, is_causal, scale):
    """CPU reference of reflop.sdpa (natives.py's CPU kernel)."""
    return SDPA(q, k, v, is_causal=is_causal, scale=scale).contiguous()


def reference_backward(g, q, k, v, is_causal, scale):
    with torch.enable_grad():
        q2, k2, v2 = (t.detach().requires_grad_() for t in (q, k, v))
        y = SDPA(q2, k2, v2, is_causal=is_causal, scale=scale)
        return tuple(t.contiguous() for t in torch.autograd.grad(y, (q2, k2, v2), g))

