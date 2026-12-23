# SPDX-License-Identifier: Apache-2.0
"""Output shapes, dtypes and strides the device kernels give where
PyTorch's meta kernels say otherwise (#25 E, GH#123).

A meta kernel gives one answer for every device; for the ops below the CPU or
the CUDA kernel returns another shape, dtype or memory layout. fixup() turns the meta output
into what the kernel on the session's device returns. The worker applies it
in V4, so E3 compares each kernel output with the right meta, and the client
applies it to the metas it records, so a later graph that binds the output
as a handle declares the same shape and dtype the worker holds (E1), and
the strides Guest code sees are the ones the worker's tensor has. Where a
layout rule here mispredicts, the worker copies the output into the declared
layout, or refuses the node where no copy was budgeted (ADR-088).

This file is the only copy that is edited: server/worker/reflop_worker/
outmeta.py. codegen/gen.py copies it to client/python/reflop/
_outmeta_generated.py, and `gen.py --check` keeps the two equal. It imports
only torch.

Arguments are passed by schema name. A Tensor argument may be a Python
number (a wrapped number, or a scalar graph input); every rule here reads
only tensors that the ops require to be tensors."""

from __future__ import annotations

import torch

_FAST_EMBEDDING_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def _fix(t, shape=None, dtype=None):
    """t when it already has `shape` and `dtype`, else a meta tensor that
    has them (t's strides when only the dtype changes)."""
    shape = tuple(t.shape) if shape is None else tuple(shape)
    dtype = t.dtype if dtype is None else dtype
    if tuple(t.shape) == shape and t.dtype == dtype:
        return t
    if tuple(t.shape) == shape:
        return torch.empty_like(t, dtype=dtype, device="meta")
    return torch.empty(shape, dtype=dtype, device="meta")


_CF = torch.contiguous_format


def _smf(t):
    from torch._prims_common import suggest_memory_format

    return suggest_memory_format(t)


def _laid_out(t, fmt, exact=False):
    """t in memory format fmt (t when it already is). With exact, t only
    when it has the strides of a new tensor in fmt: is_contiguous ignores
    the strides of size-1 dims, which kernels allocating in fmt also set
    (GH#340)."""
    if t.dim() not in (4, 5):
        return t
    if exact:
        new = torch.empty(t.shape, dtype=t.dtype, device="meta", memory_format=fmt)
        return t if t.stride() == new.stride() else new
    if t.is_contiguous(memory_format=fmt):
        return t
    return torch.empty(t.shape, dtype=t.dtype, device="meta", memory_format=fmt)


def _follow_input_cpu(out, a, cuda):
    # The CPU kernels give the output input's suggested memory format; the
    # meta kernels (and CUDA) say contiguous (GH#123).
    return out if cuda else _laid_out(out, _smf(a["self"]))


def _depthwise(a):
    # ConvParams::is_depthwise in PyTorch's Convolution.cpp.
    x, w, g = a["input"], a["weight"], a["groups"]
    return not a["transposed"] and g > 1 and x.shape[1] == g and w.shape[0] % g == 0


def _conv_format(a, cuda):
    """The memory format the convolution kernels write their output (and
    gradients) in: channels-last when input or weight suggests it and the
    backend picked by dtype keeps it (cuDNN, or on the CPU mkldnn, whose
    3-D float32 path is taken by Convolution.cpp's size heuristic); the meta
    kernel says contiguous in places (GH#123)."""
    x, w = a["input"], a["weight"]
    k = w.dim()
    if x.dim() != k or k not in (4, 5) or (_smf(x) == _CF and _smf(w) == _CF):
        return _CF
    cl = torch.channels_last if k == 4 else torch.channels_last_3d
    if cuda:
        if torch.float64 in (x.dtype, w.dtype):
            return _CF
        if torch.bfloat16 in (x.dtype, w.dtype) and not _depthwise(a) and cuda < (8, 0):
            # Before sm_80 PyTorch keeps bfloat16 off cuDNN (use_cudnn), and
            # the native CUDA kernels it falls back to write contiguous
            # outputs. Depthwise channels-last stays on cuDNN (GH#237).
            return _CF
        return cl
    if k == 4 or x.dtype == torch.bfloat16:
        return cl
    if x.dtype != torch.float32:
        return _CF
    n, c, d, h = x.shape[:4]
    big = a["groups"] > 1 or (w.shape[-1] > 3 and w.shape[-2] > 3) or n > 1 or n * c * d * h > 20480
    return cl if big else _CF


def _convolution(out, a, cuda):
    return _laid_out(out, _conv_format(a, cuda), True)


def _convolution_backward(out, a, cuda):
    """grad_input and grad_weight in the forward's memory format, except
    that cuDNN's grad_weight follows the format input's channels-last copy
    suggests: contiguous when input's strides already pass as channels-last
    but suggest contiguous (one channel, or 1x1 spatial)."""
    fmt = _conv_format(a, cuda)
    gi, gw, gb = out
    gwf = fmt
    if cuda and fmt != _CF:
        gwf = _smf(a["input"].contiguous(memory_format=fmt))
    return (None if gi is None else _laid_out(gi, fmt, True), None if gw is None else _laid_out(gw, gwf, True),
            gb)


def _hardswish_backward(out, a, cuda):
    # The kernels run a binary TensorIterator over grad_output and self (the
    # meta kernel says contiguous).
    g, x = a["grad_output"], a["self"]
    if tuple(g.shape) != tuple(out.shape) or tuple(x.shape) != tuple(out.shape):
        return out
    m = torch.ops.aten.mul.Tensor(g, x)
    return torch.empty_strided(out.shape, m.stride(), dtype=out.dtype, device="meta")


def _linalg_svd(out, a, cuda):
    # LAPACK (CPU) writes Vh column-major; the meta kernel says row-major,
    # as cuSOLVER gives.
    U, S, Vh = out
    if cuda or not a["compute_uv"] or Vh.dim() < 2:
        return out
    return U, S, torch.empty(Vh.shape[:-2] + Vh.shape[-2:][::-1], dtype=Vh.dtype, device="meta").mT


def _nonzero_static(out, a, cuda):
    # Contiguous on the CPU; the meta kernel says column-major, as CUDA gives.
    return out if cuda else torch.empty(out.shape, dtype=out.dtype, device="meta")


def _fft_r2c(out, a, cuda):
    """MKL's CPU kernel (_exec_fft) lays the output out contiguously with
    the batch dims first and the transformed ones last, each group in
    input's stride order (the last dim last); the meta kernel and cuFFT keep
    input's order. A pocketfft build (no MKL) gives contiguous outputs,
    which is why cost.relayouts budgets a relayout for the FFT ops."""
    x, dims = a["self"], list(a["dim"])  # distinct and non-negative (meta._fft)
    if cuda or not dims:
        return out
    key = lambda d: -x.stride(d)  # noqa: E731
    batch = sorted((d for d in range(x.dim()) if d not in dims), key=key)
    perm = batch + sorted(dims[:-1], key=key) + [dims[-1]]
    t = torch.empty([out.shape[d] for d in perm], dtype=out.dtype, device="meta")
    return t.permute([perm.index(d) for d in range(len(perm))])


def _self_dtype(out, a, cuda):
    # The kernels compute in self's dtype; the meta kernels promote self with
    # target (and weight).
    return _fix(out, dtype=a["self"].dtype)


def _threshold_backward(out, a, cuda):
    # A binary op of grad_output and self; the meta kernel keeps grad_output's dtype.
    return _fix(out, dtype=torch.result_type(a["grad_output"], a["self"]))


def _log_sigmoid_forward(out, a, cuda):
    # The CUDA kernel computes no buffer and returns it empty.
    output, buffer = out
    return (output, _fix(buffer, (0,))) if cuda else out


def _prelu_kernel_backward(out, a, cuda):
    # Both gradients have the broadcast shape of grad_output, self and weight
    # (autograd reduces grad_weight afterwards); the meta kernel gives
    # weight's shape when weight has more dims than self.
    shape = torch.broadcast_shapes(a["grad_output"].shape, a["self"].shape, a["weight"].shape)
    return (_fix(out[0], shape, a["self"].dtype), _fix(out[1], shape, a["weight"].dtype))


def _embedding_bag(out, a, cuda):
    """offset2bag, bag_size and max_indices are in the promoted dtype of
    indices and offsets on both devices (the meta kernel keeps indices').
    Their shapes differ on the CPU: bag_size and (outside max mode)
    max_indices have one entry per bag, and offset2bag is empty in sum mode
    on the fast path, which the worker makes depend on dtype and
    padding_idx alone (it passes contiguous weight and per_sample_weights)."""
    output, offset2bag, bag_size, max_indices = out
    dt = torch.promote_types(a["indices"].dtype, a["offsets"].dtype)
    if cuda:
        return output, _fix(offset2bag, dtype=dt), _fix(bag_size, dtype=dt), _fix(max_indices, dtype=dt)
    weight, mode = a["weight"], a["mode"]
    bags = output.shape[0]
    fast = weight.dtype in _FAST_EMBEDDING_DTYPES and a["padding_idx"] < 0
    o2b = (0,) if mode == 0 and fast else (a["indices"].shape[0],)
    mi = (bags, weight.shape[1]) if mode == 2 else (bags,)
    return output, _fix(offset2bag, o2b, dt), _fix(bag_size, (bags,), dt), _fix(max_indices, mi, dt)


def _bn_cpu_dtype(a, names):
    """The dtype the CPU batch norm kernels save statistics and compute
    parameter gradients in: float32 when the first defined parameter's
    dtype is not input's ("mixed", mixed_data_type.h), else input's."""
    x = a["input"].dtype
    p = next((a[n].dtype for n in names if isinstance(a.get(n), torch.Tensor)), x)
    return torch.float32 if p != x else x


def _batch_norm_stats(training_arg):
    """On the CPU the saved statistics are in _bn_cpu_dtype (the meta
    kernels say the accumulate type, as on CUDA) and empty in eval mode
    (the meta kernels and CUDA give them per channel)."""

    def fix(out, a, cuda):
        out = tuple(out)
        if len(out) == 5:
            # _native_batch_norm_legit_functional's updated running statistics
            # keep their dtypes (the meta kernel says the accumulate type).
            out = out[:3] + (_fix(out[3], dtype=a["running_mean"].dtype), _fix(out[4], dtype=a["running_var"].dtype))
        if cuda:
            return out
        training = a[training_arg] if training_arg else False
        shape = None if training else (0,)
        dt = _bn_cpu_dtype(a, ("weight", "bias", "running_mean", "running_var"))
        return out[0], _fix(out[1], shape, dt), _fix(out[2], shape, dt), *out[3:]

    return fix


def _batch_norm_backward(out, a, cuda):
    """Both kernels skip grad_input unless output_mask asks for it. On the
    CPU the parameter gradients are in _bn_cpu_dtype (the meta kernel says
    weight's dtype, or input's without weight). grad_input follows input's
    memory format, except in CUDA's eval-mode kernel (GH#123; the meta
    kernel says contiguous)."""
    out = tuple(out)
    if not cuda:
        dt = _bn_cpu_dtype(a, ("weight", "running_mean", "running_var", "save_mean", "save_invstd"))
        out = (out[0],) + tuple(None if t is None else _fix(t, dtype=dt) for t in out[1:])
    if not a["output_mask"][0]:
        return (None,) + out[1:]
    fmt = _smf(a["input"]) if a["train"] or not cuda else _CF
    return (_laid_out(out[0], fmt),) + out[1:]


def _log_sigmoid_backward(out, a, cuda):
    # The CUDA kernel ignores buffer, which its forward returns empty. The
    # CPU kernel broadcasts buffer with grad_output and self, where the meta
    # kernel broadcasts only the two (GH#372).
    if not cuda:
        if not all(isinstance(a.get(n), torch.Tensor) for n in ("grad_output", "self", "buffer")):
            return out
        full = torch.broadcast_shapes(a["grad_output"].shape, a["self"].shape, a["buffer"].shape)
        return out if full == out.shape else torch.empty(full, dtype=out.dtype, device="meta")
    shape = torch.broadcast_shapes(a["grad_output"].shape, a["self"].shape)
    return _fix(out, shape, a["self"].dtype)


_LOW = (torch.float16, torch.bfloat16)


def _mixed(a):
    """The CPU norm kernels take float32 weight or bias for a half or
    bfloat16 input, and then compute the statistics in float32."""
    return a["input"].dtype in _LOW and any(
        isinstance(a.get(n), torch.Tensor) and a[n].dtype == torch.float32 for n in ("weight", "bias"))


def _norm_stats(out, a, cuda):
    """native_layer_norm and native_group_norm: on the CPU, mean and rstd
    are float32 only when the parameters are (the meta kernels say float32
    for every half or bfloat16 input to layer_norm, input's dtype for every
    input to group_norm)."""
    x = a["input"]
    if cuda or x.dtype not in _LOW:
        return out
    dt = torch.float32 if _mixed(a) else x.dtype
    return out[0], _fix(out[1], dtype=dt), _fix(out[2], dtype=dt)


def _group_norm_backward(out, a, cuda):
    # The CPU kernel gives grad_input in input's dtype and the parameter
    # gradients in weight's; the meta kernel follows mean's.
    if cuda:
        return out
    x, w = a["input"], a["weight"]
    pd = x.dtype if w is None else w.dtype
    return tuple(None if t is None else _fix(t, dtype=x.dtype if i == 0 else pd) for i, t in enumerate(out))


def _pixel_unshuffle(out, a, cuda):
    # The CPU kernel returns a clone of an empty input as it is; the CUDA
    # kernel's output is contiguous (the meta kernel follows input's memory
    # format, as the CPU kernel does; GH#123).
    x = a["self"]
    if cuda:
        return _laid_out(out, _CF)
    return _fix(out, x.shape) if x.numel() == 0 else out


def _softmax_backward(out, a, cuda):
    # Gradients in grad_output's dtype, half for float32 gradients of a half
    # input; the meta kernel says input_dtype.
    g = a["grad_output"].dtype
    half = g == torch.float32 and a["input_dtype"] == torch.float16
    return _fix(out, dtype=torch.float16 if half else g)


def _native_dropout(out, a, cuda):
    # The CPU kernel returns an empty input with a mask in input's dtype.
    # The kernels' output is empty_like(input), contiguous for an expanded
    # or sliced input; with train=False the meta kernel keeps input's
    # strides instead (found by the graph fuzzer).
    x = a["input"]
    if x.numel() == 0:
        return (out[0], _fix(out[1], dtype=x.dtype)) if not cuda else out
    return (_like_self(out[0], {"self": x}, cuda), out[1])


def _native_dropout_backward(out, a, cuda):
    # The CPU kernel computes grad_output * mask * scale (a double), so an
    # integer or bool product becomes float32; the meta kernel keeps
    # grad_output's dtype, as CUDA does.
    if cuda:
        return out
    dt = torch.result_type(a["grad_output"], a["mask"])
    return _fix(out, dtype=dt if dt.is_floating_point or dt.is_complex else torch.float32)


def _addmv(out, a, cuda):
    # With an empty mat there is nothing to add: the kernels return beta *
    # self in self's own shape, not broadcast to mat's rows.
    return _fix(out, shape=a["self"].shape) if a["mat"].numel() == 0 and a["beta"] != 0 else out


def _like_self(out, a, cuda):
    # The kernels fill empty_like(self): contiguous for an expanded or
    # strided self, where the meta kernel keeps self's strides (found by
    # the graph fuzzer).
    return torch.empty_like(a["self"], dtype=out.dtype, device="meta")


def _randperm(out, a, cuda):
    # The kernels default to int64, the meta kernel to float32.
    return _fix(out, dtype=torch.int64) if a["dtype"] is None else out


def _bool_pow(x, e):
    return isinstance(x, torch.Tensor) and x.dtype == torch.bool and isinstance(e, bool)


def _pow_tensor_scalar(out, a, cuda):
    # The kernels raise a bool tensor to a bool exponent in bool; the meta
    # kernel says int64 (GH#105).
    return _fix(out, dtype=torch.bool) if _bool_pow(a["self"], a["exponent"]) else out


def _foreach_pow_scalar(out, a, cuda):
    # As pow.Tensor_Scalar, for each tensor and its exponent (ScalarList) or
    # the shared one (Scalar).
    xs, e = a["self"], a["exponent"]
    es = e if isinstance(e, (list, tuple)) else [e] * len(xs)
    return [_fix(o, dtype=torch.bool) if _bool_pow(x, s) else o for o, x, s in zip(out, xs, es)]


FIXUPS = {
    "aten.huber_loss.default": _self_dtype,
    "aten.soft_margin_loss.default": _self_dtype,
    "aten.soft_margin_loss_backward.default": _self_dtype,
    "aten.mse_loss_backward.default": _self_dtype,
    "aten.smooth_l1_loss_backward.default": _self_dtype,
    "aten.binary_cross_entropy.default": _self_dtype,
    "aten.binary_cross_entropy_backward.default": _self_dtype,
    "aten.mish_backward.default": _self_dtype,
    "aten.threshold_backward.default": _threshold_backward,
    "aten.log_sigmoid_forward.default": _log_sigmoid_forward,
    "aten._prelu_kernel_backward.default": _prelu_kernel_backward,
    "aten._embedding_bag.default": _embedding_bag,
    "aten.native_batch_norm.default": _batch_norm_stats("training"),
    "aten._native_batch_norm_legit.default": _batch_norm_stats("training"),
    "aten._native_batch_norm_legit.no_stats": _batch_norm_stats("training"),
    "aten._native_batch_norm_legit_functional.default": _batch_norm_stats("training"),
    "aten._native_batch_norm_legit_no_training.default": _batch_norm_stats(None),
    "aten.pixel_unshuffle.default": _pixel_unshuffle,
    "aten.native_batch_norm_backward.default": _batch_norm_backward,
    "aten.log_sigmoid_backward.default": _log_sigmoid_backward,
    "aten.native_layer_norm.default": _norm_stats,
    "aten.native_group_norm.default": _norm_stats,
    "aten.native_group_norm_backward.default": _group_norm_backward,
    "aten._softmax_backward_data.default": _softmax_backward,
    "aten._log_softmax_backward_data.default": _softmax_backward,
    "aten.native_dropout.default": _native_dropout,
    "aten.native_dropout_backward.default": _native_dropout_backward,
    "aten.addmv.default": _addmv,
    "aten.randperm.default": _randperm,
    "aten.uniform.default": _like_self,
    "aten.pow.Tensor_Scalar": _pow_tensor_scalar,
    "aten._foreach_pow.Scalar": _foreach_pow_scalar,
    "aten._foreach_pow.ScalarList": _foreach_pow_scalar,
    "aten.convolution.default": _convolution,
    "aten.convolution_backward.default": _convolution_backward,
    "aten.hardswish_backward.default": _hardswish_backward,
    "aten._linalg_svd.default": _linalg_svd,
    "aten.nonzero_static.default": _nonzero_static,
    "aten._fft_r2c.default": _fft_r2c,
    "aten.reflection_pad2d.default": _follow_input_cpu,
    "aten.reflection_pad3d.default": _follow_input_cpu,
    "aten.replication_pad2d.default": _follow_input_cpu,
    "aten.replication_pad3d.default": _follow_input_cpu,
    "aten.channel_shuffle.default": _follow_input_cpu,
    "aten.max_unpool2d.default": _follow_input_cpu,
}


def _affine_grid_generator(a):
    # The meta kernel refuses an empty grid, which the kernels return, and
    # gives a negative size the shape of another grid.
    theta, size = a["theta"], list(a["size"])
    # The kernels ignore size[1] (channels).
    if len(size) not in (4, 5) or any(n < 0 for n in size[:1] + size[2:]):
        raise RuntimeError(f"size {size} must have 4 or 5 entries, the batch and spatial ones non-negative")
    k = len(size) - 2
    if theta.dim() != 3 or tuple(theta.shape) != (size[0], k, k + 1):
        raise RuntimeError(f"theta has shape {list(theta.shape)}; size {size} needs {[size[0], k, k + 1]}")
    if all(size[2:]):
        return torch.ops.aten.affine_grid_generator.default(theta, size, a["align_corners"])
    return torch.empty(size[:1] + size[2:] + [k], dtype=theta.dtype, device="meta")


def _view_copy(a):
    # The kernels copy with reshape semantics; the meta kernel takes a view
    # and refuses a size that needs a copy.
    x = a["self"]
    return torch.empty(tuple(x.reshape(a["size"]).shape), dtype=x.dtype, device="meta")


# Rules that read the compute capability, and what clients that predate
# that (OpenSession.capability_metas unset) assume of every GPU (GH#237).
BY_CAPABILITY = frozenset({"aten.convolution.default", "aten.convolution_backward.default"})
NO_CAPABILITY = (8, 0)


# Ops whose meta kernel refuses calls the kernels run: the meta output,
# from arguments by schema name (meta tensors).
META = {
    "aten.affine_grid_generator.default": _affine_grid_generator,
    "aten.view_copy.default": _view_copy,
}


def fixup(name: str, out, a: dict, cuda: tuple[int, int] | None):
    """`out`, the meta output of op `name` with arguments `a` (by schema
    name), as the kernel on the session's device returns it. `cuda` is the
    session GPU's compute capability, None on a CPU session."""
    f = FIXUPS.get(name)
    return out if f is None else f(out, a, cuda)
