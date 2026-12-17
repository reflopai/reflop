# SPDX-License-Identifier: Apache-2.0
"""F.scaled_dot_product_attention on reflop tensors as one node (ADR-070).

PyTorch runs attention on a PrivateUse1 device through its math
decomposition, about 25 recorded ops forward and 25 backward, with the
(B, H, L, S) scores as node outputs. When the call fits reflop.sdpa (no mask,
no dropout, 4-D inputs of one floating dtype), the client records one
reflop.sdpa node instead, and its backward one reflop.sdpa_backward node,
and the worker picks the kernel. The backward sends grad_out and the inputs
only; the worker recomputes what its kernel needs. With enable_gqa, key and
value are first repeated to the query's heads, as PyTorch's own GQA does
(GH#254; torch >= 2.13, see _backward._call).

Anything else, a server without the ops, or a program that limited SDPA to
the math backend (torch.nn.attention.sdpa_kernel(SDPBackend.MATH)) keeps the
decomposition, as before. Inside reflop.capture, which of the two replays
faster is measured on the session's device (capture.Captured, ADR-072).
"""

from __future__ import annotations

import math

import torch

from . import _backward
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


def _causal_variant():
    from torch.nn.attention.bias import CausalVariant

    return CausalVariant


def _graph_pb2():
    from ._pb import graph_pb2

    return graph_pb2


def _is_causal_bias(mask) -> bool:
    try:
        from torch.nn.attention.bias import CausalBias
    except ImportError:  # pragma: no cover - every supported PyTorch has it
        return False
    return isinstance(mask, CausalBias)


def _fits(q, k, v, gqa: bool = False) -> bool:
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        return False
    if q.dtype not in _DTYPES or k.dtype != q.dtype or v.dtype != q.dtype:
        return False
    b, h, _, e = q.shape
    hk, s = k.shape[1], k.shape[2]
    if gqa:
        if hk == 0 or h % hk:
            return False
    elif hk != h:
        return False
    return tuple(k.shape) == (b, hk, s, e) and tuple(v.shape[:3]) == (b, hk, s)


def _repeat_heads(t, n: int):
    """t's heads each repeated n times in place, torch.repeat_interleave(t,
    n, dim=1), which is what enable_gqa means (PyTorch's math attention does
    the same). As expand and reshape: repeat_interleave on a reflop tensor
    would read its repeats back."""
    if n == 1:
        return t
    b, h, s, e = t.shape
    return t[:, :, None].expand(b, h, n, s, e).reshape(b, h * n, s, e)


def signature(q, k, v, causal) -> tuple:
    """What a capture decision is cached under (ADR-072): the attention
    call's dtype, shapes and is_causal; the scale does not change its speed."""
    return (str(q.dtype), tuple(q.shape), tuple(k.shape), tuple(v.shape), bool(causal))


def _use_op(sess, q, k, v, causal) -> bool:
    """Eager calls always record reflop.sdpa: 2 ops instead of ~49 outweigh
    any kernel (ADR-071). Inside reflop.capture's recording, the graph that
    replays faster is measured instead of guessed (ADR-072): the call follows
    the variant a trial is recording, else what an earlier trial found for
    its signature, else reflop.sdpa, and its signature is counted so the
    capture knows to run a trial. A signature already measured keeps its
    result, even while a trial for another one forces a variant."""
    if sess.upload_log is None:  # not inside reflop.capture's recording
        return True
    if sess.attention_force is not None:  # reflop.capture(attention="op"|"decomp")
        return sess.attention_force == "op"
    sig = signature(q, k, v, causal)
    if sess.attention_seen is not None:
        sess.attention_seen[sig] += 1
    mode = sess.attention_choice.get(sig) or sess.attention_mode or "op"
    return mode == "op"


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
    gqa = a["enable_gqa"]
    mask = a["attn_mask"]
    if mask is not None and _is_causal_bias(mask):
        # torch.nn.attention.bias.CausalBias: an uninitialized tensor whose
        # own dispatch picks fused kernels by name. Its meaning, here:
        # is_causal for the upper-left variant (or square), else its mask.
        from torch.nn.attention.bias import CausalVariant

        if a["is_causal"]:
            raise ValueError("CausalBias should not be used with causal=True")  # as CausalBias._dispatch
        kw = {k: a[k] for k in ("dropout_p", "scale", "enable_gqa")}
        if mask.variant == CausalVariant.UPPER_LEFT or mask.seq_len_q == mask.seq_len_kv:
            return SDPA(q, k, v, attn_mask=None, is_causal=True, **kw)
        return SDPA(q, k, v, attn_mask=mask._materialize(q.device), is_causal=False, **kw)
    if mask is not None or not isinstance(gqa, bool) or isinstance(a["is_causal"], torch.Tensor):
        return NotImplemented
    if gqa and not _backward.TORCH_FUNCTION_IN_BACKWARD:
        # Before torch 2.13 a checkpoint's recompute decomposes what the
        # forward ran here, and checkpointing fails. GQA models are often
        # checkpointed: keep their decomposition there.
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
    causal = bool(a["is_causal"])
    if not _fits(q, k, v, gqa) or not _use_op(sess, q, k, v, causal):
        return NotImplemented
    if gqa:
        n = q.shape[1] // k.shape[1]
        k, v = _repeat_heads(k, n), _repeat_heads(v, n)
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



# ---------------------------------------------------------------- can_use_*_attention (ADR-172)

_LOW = (torch.float16, torch.bfloat16)
MAX_HEAD_DIM = 256  # natives.MAX_HEAD_DIM
_NAMES = {torch.float16: "float16", torch.bfloat16: "bfloat16", torch.float32: "float32"}


def _numel(shape) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def kernel(qs, ks, vs, dtype, causal: bool, caps, deterministic: bool) -> tuple[str, str]:
    """The kernel the worker's reflop.sdpa runs (natives.kernel) for query,
    key and value of these shapes (key and value with the query's heads, as
    sdpa() repeats them for GQA), with the reason it is not a fused one.
    caps: the session's capabilities, which carry the worker's probe."""
    if deterministic:
        return "math", "the session runs deterministic algorithms"
    if not all(n > 0 for n in (*qs, *ks, *vs)):
        return "math", "a dimension is empty"
    e, ev = qs[-1], vs[-1]
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return "math", f"the dtype is {dtype}"
    if e % 8 or ev % 8 or e > MAX_HEAD_DIM or ev > MAX_HEAD_DIM:
        return "math", "the head dims are not multiples of 8 up to 256"
    b, h, l_ = qs[:3]
    if max(_numel(qs), _numel(ks), _numel(vs), b * h * l_ * ev) >= 1 << 31:
        return "math", "a tensor has 2**31 elements or more"
    if ("sdpa_flash" in caps and dtype in _LOW and e == ev and b <= 65535 and h <= 65535
            and (not causal or qs[-2] == ks[-2])):
        return "flash", ""
    if "sdpa_efficient_" + _NAMES[dtype] in caps:
        return "efficient", "flash needs float16 or bfloat16, equal head dims, a GPU that has it, and for "\
            "is_causal equal sequence lengths"
    if "fused_attention" in caps and not any(c == "sdpa_flash" or c.startswith("sdpa_efficient_") for c in caps):
        return "math", "the Owner's reflopd does not report its attention kernels (needs reflopd 0.8.10 or newer)"
    if not any(c == "sdpa_flash" or c.startswith("sdpa_efficient_") for c in caps):
        return "math", "the Owner's device runs no fused attention kernel"
    return "math", "the Owner's GPU has no fused kernel for this dtype"


def can_use(params, which: str, debug: bool, sess, deterministic: bool):
    """torch.backends.cuda.can_use_{flash,efficient,cudnn}_attention for
    reflop tensors: whether reFLOP's worker runs that kernel for these
    params (the user's call, W8 decision 2), or NotImplemented for other
    tensors. With debug, each reason it does not is a warning."""
    from .tensor import RemoteTensor

    q, k, v = params.query, params.key, params.value
    if not all(isinstance(t, RemoteTensor) and t._rf_storage.session is sess for t in (q, k, v)):
        return NotImplemented
    gqa = bool(params.enable_gqa)
    mask, causal = params.attn_mask, bool(params.is_causal)
    if mask is not None and _is_causal_bias(mask) and not causal and (
            mask.variant == _causal_variant().UPPER_LEFT or mask.seq_len_q == mask.seq_len_kv):
        mask, causal = None, True  # as sdpa() runs it
    why = []
    if which == "cudnn":
        why.append("reFLOP runs no cuDNN attention kernel")
    elif sess.gdevice.kind != _graph_pb2().DEVICE_CUDA:
        why.append("the session runs on the Owner's CPU, which has no CUDA attention kernels")
    elif mask is not None:
        why.append("with an attn_mask reFLOP computes attention with separate ops")
    elif params.dropout != 0.0:
        why.append("with dropout reFLOP computes attention with separate ops")
    elif not _fits(q, k, v, gqa):
        why.append("the query, key and value shapes or dtypes do not fit reflop.sdpa")
    elif gqa and not _backward.TORCH_FUNCTION_IN_BACKWARD:
        why.append("before PyTorch 2.13 reFLOP computes enable_gqa attention with separate ops")
    elif not all(sess.op_enabled(n) for n in _OPS):
        why.append("the Owner does not enable reflop.sdpa")
    elif _math_only():
        why.append("the flash and memory-efficient backends are turned off")
    else:
        h = q.shape[1]
        ks = (k.shape[0], h, *k.shape[2:])
        vs = (v.shape[0], h, *v.shape[2:])
        kind, reason = kernel(tuple(q.shape), ks, vs, q.dtype, causal, set(sess.caps.capabilities), deterministic)
        if kind != which:
            why.append(f"reFLOP's worker runs the {kind} kernel for these inputs" + (f": {reason}" if reason else ""))
    if debug:
        import warnings

        for w in why:
            warnings.warn(f"{which} attention is not used: {w}", UserWarning, stacklevel=3)
    return not why
