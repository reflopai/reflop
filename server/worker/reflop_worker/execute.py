# SPDX-License-Identifier: Apache-2.0
"""Stages E1–E3 (PLAN.md §9.2–9.3): bind, check, execute.

Dispatch is through the static table only (I2): node.op.fn is a PyTorch
OpOverload referenced by literal name in generated code, or a native
implementation from natives.IMPL.
"""

from __future__ import annotations

import hashlib
import math
import sys
import time

import torch
from torch.utils._pytree import tree_flatten

from . import cost, cudnn_search, dtypes, memdebug, meta, natives, rewrites, validators, writes
from ._pb import compute_pb2 as cpb
from ._pb import graph_pb2 as gpb
from .errors import FatalError, ReflopError
from .graph import GenRef, Program, Ref, ScalarRef
from .handles import RECOVER_HINT, check_new
from .ops_generated import FLAG_UNINIT, INPLACE

E1 = cpb.STAGE_E1_BINDINGS
E3 = cpb.STAGE_E3_EXECUTE


def binding_error(msg: str) -> ReflopError:
    return ReflopError(cpb.ERROR_BINDING, msg, E1)


def tensor_from_bytes(data, dt: torch.dtype, shape, device, owned: bool = False) -> torch.Tensor:
    """owned: data is a bytearray nobody else uses; it becomes the tensor's
    memory instead of being copied."""
    n = dtypes.numel_checked(shape, 1 << 62)
    need = n * dtypes.itemsize(dt)
    if len(data) != need:
        raise binding_error(f"tensor data has {len(data)} bytes, expected {need}")
    if need == 0:
        return torch.empty(shape, dtype=dt, device=device)
    buf = data if owned and isinstance(data, bytearray) else bytearray(data)
    t = dtypes.canonical_bool_(torch.frombuffer(buf, dtype=torch.uint8).view(dt).reshape(shape))
    r = validators.measure_host(t) if dt in validators.INT_DTYPES else None  # on the host: no device sync later
    out = t.to(device)
    if out is t:
        # On the CPU the buffer stays the tensor's memory. t is a view (the
        # reshape) and would keep its base alive: a second tensor on the
        # storage, so buffer donation (ADR-120) would never write it.
        # detach() is the same memory without that base.
        out = t.detach()
    validators.set_range(out, r)
    return out


# Ops whose integer output takes values from their first input only, so a
# verified range carries over (no device synchronization needed).
RANGE_PRESERVING = {
    "aten.view.default", "aten._unsafe_view.default", "aten.reshape.default", "aten.clone.default",
    "aten.contiguous.default", "aten.alias.default", "aten.detach.default", "aten.expand.default",
    "aten.permute.default", "aten.t.default", "aten.transpose.int", "aten.squeeze.dim", "aten.squeeze.dims",
    "aten.unsqueeze.default", "aten.select.int", "aten.slice.Tensor", "aten.flatten.using_ints",
    "aten.index_select.default", "aten.gather.default", "aten.repeat.default", "aten.cat.default",
    "aten.split_with_sizes.default", "aten.split.Tensor", "aten.unbind.int", "aten.flip.default",
    "aten.roll.default", "aten.lift_fresh_copy.default", "aten.diagonal.default", "aten.narrow.default",
    "reflop.dataset_gather.default",
}

# Max pools whose second output (indices) holds flat positions in the
# input's spatial dims: name -> number of spatial dims.
MAX_POOL = {"aten.max_pool2d_with_indices.default": 2, "aten.max_pool3d_with_indices.default": 3}
ADAPTIVE_MAX_POOL = {"aten.adaptive_max_pool2d.default": 2, "aten.adaptive_max_pool3d.default": 3}

# arange with integer arguments: its values follow from the arguments alone.
ARANGE = {"aten.arange.default", "aten.arange.start", "aten.arange.start_step"}

# An integer tensor plus or minus a Python int: its range shifts.
SHIFT = {"aten.add.Tensor": 1, "aten.sub.Tensor": -1}

# Every op propagate_range can give a range to; it is not called for others.
RANGE_SOURCES = RANGE_PRESERVING | {"aten._to_copy.default", "aten.randperm.default", "reflop.randperm_seeded.default",
                                    "aten.argmax.default", "aten.argmin.default", "aten.constant_pad_nd.default"} \
    | set(MAX_POOL) | set(ADAPTIVE_MAX_POOL) | ARANGE | set(SHIFT)


def _spatial(v, n: int, default=None) -> list | None:
    """An int[n] pooling argument as n values (PyTorch also takes one value,
    and an empty stride means the kernel size)."""
    v = list(v) if isinstance(v, (list, tuple)) else [v]
    if not v and default is not None:
        return default
    if len(v) == 1:
        v = v * n
    return v if len(v) == n and all(isinstance(x, int) for x in v) else None


def windows_cover_input(size: int, out: int, k: int, s: int, p: int, d: int) -> bool:
    """True if every one of the `out` pooling windows along one dim holds an
    input element. A window that lies entirely in the padding (possible with
    dilation) leaves its index at the kernels' start value, which can be past
    the input: max_pool2d_with_indices(1x1 input, kernel 2, padding 1,
    dilation 2) returns index 2. The CPU and CUDA kernels both start at the
    window's first element at or after 0, stepping by the dilation."""
    if out <= 0:
        return True
    if k <= 0 or s <= 0 or d <= 0 or p < 0 or (out - 1) * s - p >= size:
        return False
    for o in range(out):  # only windows that start in the padding can be empty
        start = o * s - p
        if start >= 0:
            break
        first = start + (-start + d - 1) // d * d
        if first >= min(start + d * (k - 1) + 1, size):
            return False
    return True


def pool_index_range(node, pos: list, outs: list):
    """(0, n - 1), n the input's spatial numel, for a max pool's indices when
    every index is provably a position in the input, else None (the indices
    are then measured where they are used). ADR-065."""
    name = node.op.name
    spatial = MAX_POOL.get(name) or ADAPTIVE_MAX_POOL.get(name)
    if len(outs) != 2 or not pos or not isinstance(pos[0], torch.Tensor):
        return None
    x, o = pos[0], outs[0]
    if x.dim() < spatial or o.dim() < spatial:
        return None
    sizes, osizes = tuple(x.shape[-spatial:]), tuple(o.shape[-spatial:])
    n = math.prod(sizes)
    if n == 0:
        return None
    if name in MAX_POOL:
        a = validators._named(node, pos, {})
        k = _spatial(a["kernel_size"], spatial)
        if k is None:
            return None
        s = _spatial(a["stride"], spatial, default=k)
        p, d = _spatial(a["padding"], spatial), _spatial(a["dilation"], spatial)
        if s is None or p is None or d is None:
            return None
        if not all(windows_cover_input(sizes[i], osizes[i], k[i], s[i], p[i], d[i]) for i in range(spatial)):
            return None
    # Adaptive windows run from floor(i * size / out) to ceil((i + 1) * size / out): never empty.
    return 0, n - 1


def arange_range(pos: list, out: torch.Tensor):
    """(min, max) of an integer arange output, from its arguments: end, or
    start and end, or start, end and step. None unless every argument is a
    Python int, the output holds exactly the values range(start, end, step)
    gives, and they all fit its dtype (an explicit narrow dtype could wrap)."""
    args = list(pos[:3])
    if not args or not all(type(v) is int for v in args):
        return None
    start, end, step = (0, args[0], 1) if len(args) == 1 else (args[0], args[1], args[2] if len(args) == 3 else 1)
    if step == 0 or out.dtype not in validators.INT_DTYPES or out.dtype == torch.bool:
        return None
    r = range(start, end, step)
    if len(r) == 0 or len(r) != out.numel():
        return None
    lo, hi = min(r[0], r[-1]), max(r[0], r[-1])
    info = torch.iinfo(out.dtype)
    if lo < info.min or hi > info.max:
        return None
    return lo, hi


def pad_range(pos: list, out: torch.Tensor):
    """The range of constant_pad_nd(self, pad, value): self's values and,
    where it pads, value. None unless self's range is known and value is a
    whole number that the output's integer dtype holds: an int, or a float
    with an integer value (F.pad's value is a float; the kernel fills an
    integer tensor with it converted, exactly, to that integer)."""
    r = validators.known_range(pos[0])
    if r is None or out.dtype != pos[0].dtype or out.dtype == torch.bool:
        return None
    pad = pos[1] if len(pos) > 1 else []
    v = pos[2] if len(pos) > 2 else 0
    if not isinstance(pad, (list, tuple)) or not all(type(p) is int for p in pad):
        return None
    if not any(p > 0 for p in pad):
        return r  # crops only
    if type(v) is float and math.isfinite(v) and v.is_integer():
        v = int(v)
    info = torch.iinfo(out.dtype)
    if type(v) is not int or not info.min <= v <= info.max:
        return None
    return validators.range_union([r, (v, v)])


def shift_range(node, pos: list, kw: dict, out: torch.Tensor):
    """The range of add/sub(self, other, alpha=alpha) for an integer self and
    Python ints other and alpha: self's range moved by +-other * alpha. None
    unless self's range is known, the output keeps self's dtype and nothing
    can wrap (integer kernels wrap on overflow)."""
    try:
        a = validators._named(node, pos, kw)
    except (KeyError, StopIteration):
        return None
    x, other, alpha = a.get("self"), a.get("other"), a.get("alpha", 1)
    if not isinstance(x, torch.Tensor) or type(other) is not int or type(alpha) is not int:
        return None
    r = validators.known_range(x)
    if r is None or out.dtype != x.dtype or out.dtype == torch.bool:
        return None
    v = SHIFT[node.op.name] * other * alpha
    info = torch.iinfo(out.dtype)
    if not all(info.min <= u <= info.max for u in (other, alpha, other * alpha, r[0] + v, r[1] + v)):
        return None
    return tuple(u + v for u in r)  # (lo, hi) or (lo, hi, nxt): every bound moves


def propagate_range(node, pos: list, outs: list, kw: dict | None = None) -> None:
    name = node.op.name
    src = None
    if name in RANGE_PRESERVING and pos:
        a = pos[0]
        if isinstance(a, list):  # cat
            rs = [validators.known_range(x) for x in a if isinstance(x, torch.Tensor)]
            if rs and all(r is not None for r in rs):
                src = validators.range_union(rs)
        elif isinstance(a, torch.Tensor) or hasattr(a, "value_range"):
            src = a.value_range if hasattr(a, "value_range") else validators.known_range(a)
            if isinstance(a, torch.Tensor) and outs and outs[0].dtype != a.dtype:
                src = None
    elif name == "aten._to_copy.default" and pos and isinstance(pos[0], torch.Tensor) and outs:
        r = validators.known_range(pos[0])
        o = outs[0]
        if r is not None and o.dtype in validators.INT_DTYPES and o.dtype != torch.bool:
            info = torch.iinfo(o.dtype)
            if info.min <= r[0] and r[1] <= info.max:
                src = r
    elif name == "aten.constant_pad_nd.default" and pos and isinstance(pos[0], torch.Tensor) and outs:
        src = pad_range(pos, outs[0])
    elif name in SHIFT and outs:
        src = shift_range(node, pos, kw or {}, outs[0])
    elif name in ("aten.randperm.default", "reflop.randperm_seeded.default") and pos:
        src = (0, max(int(pos[0]) - 1, 0))
    elif name in ("aten.argmax.default", "aten.argmin.default") and pos:
        src = (0, max(pos[0].numel() - 1, 0))
    elif name in ARANGE and outs:
        src = arange_range(pos, outs[0])
    elif name in MAX_POOL or name in ADAPTIVE_MAX_POOL:
        # Only the indices: the values output is the input's dtype, which
        # can be an integer type with any values.
        r = pool_index_range(node, pos, outs)
        if r is not None:
            validators.set_range(outs[1], r)
        return
    if src is not None:
        for o in outs:
            validators.set_range(o, src)


def oom_message(e: BaseException) -> str:
    """Keep only the failed allocation: PyTorch's full OOM text names other
    processes and their memory use, which would leak across tenants."""
    import re

    m = re.search(r"Tried to allocate [0-9.]+ [KMGT]?i?B", str(e))
    msg = (m.group(0) if m else "allocation failed") + "; the device is shared with other sessions"
    if torch.cuda.is_initialized():
        f = torch.cuda.get_per_process_memory_fraction(0)
        if f < 1.0:  # the Guest's own limit (ADR-167)
            msg += f"; this session limited its allocator to {f:g} of the GPU's memory (set_per_process_memory_fraction)"
    return msg


def _ctc_log_alpha(node, pos, kw, flat) -> None:
    """_ctc_loss leaves log_alpha unwritten past each input length and past
    2 * target_length + 1 (the CUDA kernel skips an empty input entirely),
    so those entries hold stale memory (I13). Fill them with -inf, the value
    both kernels write outside the lattice; the backward reads only the
    written region."""
    a = validators._named(node, pos, kw)
    la = flat[1]
    dev = la.device

    def lengths(x):
        if isinstance(x, torch.Tensor):
            return x.to(device=dev, dtype=torch.long).reshape(-1, 1, 1)
        return torch.tensor(x, dtype=torch.long, device=dev).reshape(-1, 1, 1)

    il, tl = lengths(a["input_lengths"]), lengths(a["target_lengths"])
    _, t, s = la.shape
    la.masked_fill_(torch.arange(t, device=dev).reshape(1, t, 1) >= il, float("-inf"))
    la.masked_fill_(torch.arange(s, device=dev).reshape(1, 1, s) > 2 * tl, float("-inf"))


# Kernel outputs fixed up after the kernel, before anything reads them.
POST = {"aten._ctc_loss.default": _ctc_log_alpha, "aten._ctc_loss.Tensor": _ctc_log_alpha}


def _contiguous(node, pos, kw, names) -> None:
    """Pass the named tensor arguments contiguous."""
    args = [s.name for s in node.op.args if not s.kwarg_only]
    for name in names:
        if name in args:
            i = args.index(name)
            if isinstance(pos[i], torch.Tensor):
                pos[i] = pos[i].contiguous()
        elif isinstance(kw.get(name), torch.Tensor):
            kw[name] = kw[name].contiguous()


# Arguments these kernels read as if they were contiguous, on the CPU, CUDA
# or both: an expanded or sliced view of one paired the wrong elements and
# gave wrong results (found by the graph fuzzer, ADR-095). The validators
# check the view; the kernel gets a copy with exactly those elements. The
# copy is budgeted (cost.input_copy_bytes) and costs nothing for a
# contiguous argument. tests/security/corpus/test_strided_inputs.py runs
# every seed with strided views of each argument, so a new op or a PyTorch
# upgrade that needs an entry here fails it.
CONTIGUOUS = {
    "aten.adaptive_max_pool3d_backward.default": ("indices",),
    "aten.max_unpool3d.default": ("indices",),
    "aten._embedding_bag.default": ("indices", "offsets"),
    # It calls _embedding_bag_dense_backward inside ATen, below PRE, so it
    # needs every argument that one reads as contiguous (BUGS #136).
    "aten._embedding_bag_backward.default": ("bag_size", "maximum_indices"),
    # The CUDA kernel reads offset2bag as contiguous; _embedding_bag_backward
    # refuses a strided one, called directly nothing checks it (BUGS #154).
    "aten._embedding_bag_dense_backward.default": ("offset2bag", "bag_size", "maximum_indices"),
    "aten.native_layer_norm_backward.default": ("mean", "rstd"),
    "aten._fused_rms_norm_backward.default": ("rstd",),
    "aten._weight_norm_interface.default": ("v", "g"),
    "aten._weight_norm_interface_backward.default": ("grad_w",),
    "aten._ctc_loss_backward.default": ("neg_log_likelihood",),
    "aten._ctc_loss_backward.Tensor": ("neg_log_likelihood",),
    # CPU kernels that read past a view expanded along the reduced or head
    # dimension: worker heap memory came back as values (BUGS #136).
    "aten.median.dim": ("self",),
    "aten.nanmedian.dim": ("self",),
    "aten._scaled_dot_product_flash_attention_for_cpu_backward.default": ("grad_out", "query", "key", "value", "out"),
    # The forward allocates its output with the query's strides and writes
    # each row as head_dim contiguous elements: with a query whose head dim
    # is not innermost most of the output was never written (ADR-179).
    "aten._scaled_dot_product_flash_attention_for_cpu.default": ("query", "key", "value"),
}


def _contiguous_args(names):
    def pre(node, pos, kw, cuda) -> None:
        _contiguous(node, pos, kw, names)
    return pre


def _embedding_bag_contiguous(node, pos, kw, cuda) -> None:
    """The CPU kernel's sum-mode fast path, which returns an empty
    offset2bag, also depends on the strides of weight and
    per_sample_weights. Metas carry no strides the worker checks (E1), so
    pass both contiguous: then outmeta.py predicts the shape from the
    dtype and padding_idx alone."""
    _contiguous(node, pos, kw, CONTIGUOUS["aten._embedding_bag.default"])
    if not cuda:
        _contiguous(node, pos, kw, ("weight", "per_sample_weights"))


def _scaled_mm_compact(node, pos, kw, cuda) -> None:
    """On some GPUs (L4, H100) the FP8 kernels read a sliced self or a
    sliced or expanded bias as if it were compact: they gave another
    result, and an expanded bias was read past its storage (BUGS #152).
    self, bias and the scales go contiguous. mat2 must stay column-major
    (V4's meta kernel refuses any other layout), so it gets a compact
    column-major copy when its leading dimension is padded. A compact
    argument is not copied."""
    _contiguous(node, pos, kw, ("self", "scale_a", "scale_b", "bias", "scale_result"))
    w = pos[1]
    if isinstance(w, torch.Tensor) and w.dim() == 2 and not w.t().is_contiguous():
        pos[1] = w.t().contiguous().t()


def _histc_edge(v: float, kind, up: bool) -> float:
    """PyTorch's CPU bins_edges_correction for float and double: the next
    value of kind past v, or v -/+ 1 if that is further out."""
    fi = torch.finfo(kind)
    nxt = float(torch.nextafter(torch.tensor(v, dtype=kind), torch.tensor(fi.max if up else fi.min, dtype=kind)))
    return max(nxt, v + 1.0) if up else min(nxt, v - 1.0)


def _histc_range(node, pos, kw, cuda) -> None:
    """histc with min == max takes its range from the data, which V4 could
    not check: measure it (one sync, as PyTorch's own .item() does), widen
    an empty range as the CPU kernel does, and pass it explicitly, so both
    devices bin with the same edges. Every call's range is checked again
    here (validators.histc_range), before the kernel."""
    a = validators._named(node, pos, kw)
    self_, bins, lo, hi = a["self"], a["bins"], a["min"], a["max"]
    kind = validators.histc_kind(self_.dtype)
    if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and lo == hi:
        lo = hi = float(lo)
        if self_.numel() > 0:
            mn, mx = torch.aminmax(self_)
            lo, hi = float(mn), float(mx)
        if lo == hi and math.isfinite(lo):
            lo, hi = _histc_edge(lo, kind, False), _histc_edge(hi, kind, True)
        names = [s.name for s in node.op.args]
        pos[names.index("min")], pos[names.index("max")] = lo, hi
    why = validators.histc_range(lo, hi, bins, kind)
    if why is not None:
        raise ReflopError(cpb.ERROR_RUNTIME_CHECK, f"{node.op.name}: {why}", cpb.STAGE_E2_RUNTIME,
                          getattr(node, "index", None), node.op.id)


# Kernel arguments adjusted before the kernel runs.
PRE = {**{op: _contiguous_args(names) for op, names in CONTIGUOUS.items()},
       "aten._embedding_bag.default": _embedding_bag_contiguous,
       "aten._scaled_mm.default": _scaled_mm_compact,
       "aten.histc.default": _histc_range}


def _foreach_pow_scalar_and_tensor(base, exponent):
    """CUDA's _foreach_pow fast path (one dtype on one device) raises a
    float base to integer exponents in the integer dtype; pow, the CPU and
    the meta kernel give the promoted float dtype that V4 validated (BUGS
    #127). That case runs as one pow per tensor; every other call keeps the
    fused kernel (torch.optim's foreach Adam raises betas to float steps)."""
    floating = (isinstance(base, (float, complex)) or isinstance(base, torch.Tensor)
                and (base.is_floating_point() or base.is_complex()))
    if floating and any(not (e.is_floating_point() or e.is_complex()) for e in exponent):
        return [torch.pow(base, e) for e in exponent]
    return torch.ops.aten._foreach_pow.ScalarAndTensor(base, exponent)


def _aminmax(self, *, dim=None, keepdim=False):
    """CUDA's aminmax over every element (dim=None) drops the dims keepdim
    keeps and returns 0-d results; the CPU and the meta kernel give
    [1] * self.dim(), which V4 validated (BUGS #137). That case runs
    without keepdim and is reshaped to the kept shape."""
    if dim is None and keepdim and self.dim() > 0:
        lo, hi = torch.ops.aten.aminmax.default(self)
        kept = (1,) * self.dim()
        return lo.reshape(kept), hi.reshape(kept)
    return torch.ops.aten.aminmax.default(self, dim=dim, keepdim=keepdim)


def _histc(self, bins=100, lo=0, hi=0):
    """float16 and bfloat16 histograms are computed in float32 and rounded
    back: the CPU kernel bins them in their own precision, and with more
    than 256 bins wrote past the histogram (GH#240); the CUDA kernel takes
    neither."""
    if self.dtype in (torch.float16, torch.bfloat16):
        x = self.to(torch.float32, memory_format=torch.contiguous_format)
        return torch.ops.aten.histc.default(x, bins, lo, hi).to(self.dtype)
    return torch.ops.aten.histc.default(self, bins, lo, hi)


def _safe_grid(input, grid, interpolation_mode, padding_mode, align_corners):
    """The grid the CUDA kernels may read (ADR-179). Under zeros padding they
    take a coordinate that unnormalizes, in float32, to exactly 2^31 as a
    valid one and index outside the input. Each coordinate
    past every tap of the last pixel is clamped down to a value still past
    it (cost.grid_clamp), so the results are the same and no coordinate
    reaches 2^31. Everything else is the grid as it is."""
    c = cost.grid_clamp(input, grid, padding_mode, align_corners, input.device.type)
    if c is None:
        return grid
    if interpolation_mode == 2:
        # Bicubic weights from a coordinate that unnormalizes to infinity are
        # NaN in PyTorch, so only the band that can reach 2^31 is moved.
        sizes = tuple(reversed(input.shape[2:]))
        one = cost.grid_band_one(sizes, grid.dtype, bool(align_corners))
        if one is not None:
            b, top = one
            return torch.where(grid > top, grid, grid.clamp(max=b))
        out = grid.clone()
        for i, (b, top) in enumerate(cost.grid_band(sizes, grid.dtype, bool(align_corners))):
            if b != math.inf:
                v = out[..., i]
                v.masked_fill_((v > b) & (v <= top), b)
        return out
    # Bilinear and nearest sample nothing for any coordinate past the input,
    # infinite ones included, so a plain clamp gives the same results.
    if isinstance(c, float):
        return grid.clamp(max=c)
    out = grid.clone()
    for i, b in enumerate(c):
        if b != math.inf:
            out[..., i].clamp_(max=b)
    return out


def _grid_sampler_3d(input, grid, interpolation_mode, padding_mode, align_corners):
    grid = _safe_grid(input, grid, interpolation_mode, padding_mode, align_corners)
    return torch.ops.aten.grid_sampler_3d.default(input, grid, interpolation_mode, padding_mode, align_corners)


def _grid_sampler_3d_backward(grad_output, input, grid, interpolation_mode, padding_mode, align_corners,
                              output_mask):
    grid = _safe_grid(input, grid, interpolation_mode, padding_mode, align_corners)
    return torch.ops.aten.grid_sampler_3d_backward.default(grad_output, input, grid, interpolation_mode,
                                                           padding_mode, align_corners, output_mask)


def _grid_sampler_2d(input, grid, interpolation_mode, padding_mode, align_corners):
    """Run in a wider dtype where the CPU kernel would index past the input
    (cost.grid_sampler_dtype), and round back."""
    grid = _safe_grid(input, grid, interpolation_mode, padding_mode, align_corners)
    dt = cost.grid_sampler_dtype(input, grid, padding_mode, input.device.type)
    if dt is None:
        return torch.ops.aten.grid_sampler_2d.default(input, grid, interpolation_mode, padding_mode, align_corners)
    c = torch.contiguous_format
    out = torch.ops.aten.grid_sampler_2d.default(input.to(dt, memory_format=c), grid.to(dt, memory_format=c),
                                                 interpolation_mode, padding_mode, align_corners)
    return out.to(input.dtype)


def _grid_sampler_2d_backward(grad_output, input, grid, interpolation_mode, padding_mode, align_corners,
                              output_mask):
    grid = _safe_grid(input, grid, interpolation_mode, padding_mode, align_corners)
    dt = cost.grid_sampler_dtype(input, grid, padding_mode, input.device.type)
    if dt is None:
        return torch.ops.aten.grid_sampler_2d_backward.default(grad_output, input, grid, interpolation_mode,
                                                               padding_mode, align_corners, output_mask)
    c = torch.contiguous_format
    gi, gg = torch.ops.aten.grid_sampler_2d_backward.default(
        grad_output.to(dt, memory_format=c), input.to(dt, memory_format=c), grid.to(dt, memory_format=c),
        interpolation_mode, padding_mode, align_corners, output_mask)
    return (None if gi is None else gi.to(input.dtype)), gg.to(grid.dtype)


# Kernels replaced by a function with the same arguments and results.
KERNELS = {
    "aten._foreach_pow.ScalarAndTensor": _foreach_pow_scalar_and_tensor,
    "aten.aminmax.default": _aminmax,
    "aten.histc.default": _histc,
    "aten.grid_sampler_2d.default": _grid_sampler_2d,
    "aten.grid_sampler_2d_backward.default": _grid_sampler_2d_backward,
    "aten.grid_sampler_3d.default": _grid_sampler_3d,
    "aten.grid_sampler_3d_backward.default": _grid_sampler_3d_backward,
}


Tensor = torch.Tensor


def _tensors(out) -> list | tuple:
    """The tensors a kernel returned, in order: what tree_flatten gives,
    without its cost for a tensor or a flat tuple or list of tensors."""
    if isinstance(out, Tensor):
        return (out,)
    if type(out) is tuple or type(out) is list:
        for x in out:
            if not isinstance(x, Tensor):
                break
        else:
            return out
    return [x for x in tree_flatten(out)[0] if isinstance(x, Tensor)]


def _dense(m) -> bool:
    """Whether m's elements fill its extent once (any dim order)."""
    step = 1
    for st, n in sorted((st, n) for n, st in zip(m.shape, m.stride()) if n != 1):
        if st != step:
            return False
        step *= n
    return True


def _contiguous_strides(shape) -> tuple:
    """The strides torch.empty(shape) has."""
    st, step = [], 1
    for n in reversed(shape):
        st.append(step)
        step *= max(n, 1)
    return tuple(reversed(st))


def _relayout(node, t, lay):
    """t, an output whose strides differ from the ones V4 inferred, in those
    strides (GH#123). Strides of size-1 dims address nothing, so those are
    set on a view, as are an empty tensor's. Otherwise t is copied, where V5 counted the copy
    (cost.relayouts), or the execute fails."""
    st, copy = lay
    if not t.numel() or all(a == b for n, a, b in zip(t.shape, t.stride(), st) if n != 1):
        return t.as_strided(t.shape, st, t.storage_offset())
    if copy:
        return torch.empty_strided(t.shape, st, dtype=t.dtype, device=t.device).copy_(t)
    raise ReflopError(cpb.ERROR_INTERNAL, f"{node.op.name}: output has strides {list(t.stride())}, validated "
                      f"{list(st)}", E3, node.index, node.op.id)


def _is_default(spec, val) -> bool:
    """Whether a constant argument is the schema's default, so that leaving
    it out of the call changes nothing. The type must match too: 1 and 1.0
    can select different kernels."""
    return spec.has_default and type(val) is type(spec.default) and val == spec.default


# Bounds on the protobuf framing around returned tensors (Executor.bind): per
# TensorData its tags, length prefixes and dtype, plus a varint per dimension;
# per frame the envelopes, request id and the result's counters.
RETURN_ENTRY_BYTES, MAX_VARINT_BYTES, RESULT_FRAME_BYTES = 64, 10, 4096

# Binding and output kinds, read once (Executor.bind runs per execute).
_IN_TENSOR, _IN_SCALAR, _IN_DATASET = (gpb.GraphInput.KIND_TENSOR, gpb.GraphInput.KIND_SCALAR,
                                       gpb.GraphInput.KIND_DATASET_REF)
_OUT_STORE, _OUT_REBIND, _OUT_RETURN, _OUT_DISCARD = (cpb.OutputSpec.KIND_STORE, cpb.OutputSpec.KIND_REBIND,
                                                      cpb.OutputSpec.KIND_RETURN, cpb.OutputSpec.KIND_DISCARD)

# Plan kinds (Executor.compile).
SIMPLE, SIMPLE_MULTI, FULL = 0, 1, 2


# ------------------------------------------------------------ buffer donation
#
# ADR-120 (PLAN.md §9.3): a node whose op has an in-place twin (INPLACE,
# generated from `inplace: true` in opset.yaml) may write its result into the
# buffer of its `self` argument instead of a new tensor, when nothing can see
# that buffer afterwards. Static conditions, per program (_donation): `self` is
# read for the last time by this node, is not a program output and no other
# argument of it, has the output's dtype, shape and layout, is floating point
# or complex (integer tensors carry verified value ranges, validators.set_range,
# which an in-place write would make stale) and holds at least
# DONATE_MIN_BYTES. Conditions per execute (_donate): its storage is used by
# this tensor alone (no view of it exists), it starts at offset 0 with the
# strides expected, and no other live value of its alias class
# (_alias_classes) is the same tensor object; a graph input also needs its
# handle rebound by this execute, bound to no other input, held by no other
# handle, and no snapshot or checkpoint being written (Executor.donatable).
# Values come out the same as without donation (test_donation.py checks every
# twin); only memory and, when an execute fails after writing a handle's
# buffer, the failure differ: those handles are lost.


_storage_use_count = torch._C._storage_Use_Count

# A node donates only when the tensors it would write hold at least this many
# bytes in all: the check costs about 0.3 us per node and execute, and
# smaller buffers save no memory worth it.
DONATE_MIN_BYTES = 1 << 20

# Executor.release_overwritten lets go of tensors under DONATE_MIN_BYTES too,
# but only when that costs at most 0.1 % of the program's previous execute:
# about 0.4 us each, net of the commit's own work (GH#210), times 1000.
SMALL_RELEASE_US = 400


def _alone_refs() -> int:
    """sys.getrefcount of an object held by one dict value and one local,
    as release_overwritten reads it (the count differs across CPython
    versions)."""
    d = {0: object()}
    t = d[0]
    return sys.getrefcount(t)


_ALONE_REFS = _alone_refs()


def _use_count(t: torch.Tensor) -> int:
    """Tensors sharing t's storage, plus one for the storage object made here."""
    return _storage_use_count(t.untyped_storage()._cdata)


def _refs(a):
    if isinstance(a, Ref):
        yield a
    elif isinstance(a, list):
        for x in a:
            if isinstance(x, Ref):
                yield x


# Ops whose schema declares no alias but whose kernel returns an argument
# itself: conj_physical of a real tensor (GH#261). A scan of the parity
# corpus found no other (an empty native_dropout aside, which holds nothing).
RETURNS_ARGUMENT = frozenset({"aten.conj_physical.default"})


def _fresh(op) -> bool:
    """The op returns new tensors only: an OpOverload with no alias in its
    returns, and not in RETURNS_ARGUMENT."""
    fn = op.fn
    return (isinstance(fn, torch._ops.OpOverload) and op.name not in RETURNS_ARGUMENT
            and not any(r.alias_info is not None for r in fn._schema.returns))


# A value whose alias class is larger is never donated: each donation compares
# the tensor with every member, and a class's tuple is shared by its members.
MAX_ALIAS_CLASS = 64


def _alias_classes(prog: Program, slot) -> dict:
    """slot -> the slots of its alias class (itself included), or None for a
    class above MAX_ALIAS_CLASS: values joined by a node that
    may return an argument as the same tensor object (an aliasing schema, such
    as contiguous or to; a native op; an op that writes its arguments). Views
    are new tensor objects and share storage, which _use_count sees; a value
    passed through as itself is seen only by comparing objects."""
    parent: dict = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for node in prog.nodes:
        if _fresh(node.op) and not natives.is_native(node.op) and writes.plan(node.op) is None:
            continue
        group = [slot(r) for a in node.args for r in _refs(a)]
        group += [slot(Ref(node.index, k)) for k in range(node.outputs)]
        for x in group:
            parent.setdefault(x, x)
        for x in group[1:]:
            a, b = find(group[0]), find(x)
            if a != b:
                parent[b] = a
    classes: dict = {}
    for x in parent:
        classes.setdefault(find(x), []).append(x)
    out = {}
    for members in classes.values():
        shared = tuple(members) if len(members) <= MAX_ALIAS_CLASS else None
        for x in members:
            out[x] = shared
    return out


def _donation(node, prog: Program, outputs: set, peers: dict, outs, slot):
    """(twin, self is a list, ((slot, graph input index or -1, strides, alias
    class), ...), graph inputs written) when node may run in place on its
    `self` argument, else None."""
    twin = INPLACE.get(node.op.id)
    if twin is None or not node.args or not node.op.args or node.op.args[0].name != "self":
        return None
    a0 = node.args[0]
    lst = isinstance(a0, list)
    refs = a0 if lst else [a0]
    if not refs or len(refs) != len(outs) or not all(isinstance(r, Ref) for r in refs) or len(set(refs)) != len(refs):
        return None
    if sum(prog.metas[r].numel() * prog.metas[r].element_size() for r in refs
           if isinstance(prog.metas.get(r), torch.Tensor)) < DONATE_MIN_BYTES:
        return None
    others = set()
    for a in node.args[1:]:
        others.update(_refs(a))
    cands = []
    for r, (_s, dt, shape, _used, lay) in zip(refs, outs):
        m = prog.metas.get(r)
        if (not isinstance(m, torch.Tensor) or r in outputs or r in others or prog.last_use.get(r) != node.index
                or not (m.dtype.is_floating_point or m.dtype.is_complex) or m.dtype != dt or tuple(m.shape) != shape):
            return None
        if r.node < 0 and prog.inputs[r.index].kind != _IN_TENSOR:
            return None
        stride = tuple(m.stride())
        if lay is not None and tuple(lay[0]) != stride:
            return None
        if lay is None and torch._debug_has_internal_overlap(m) != 0:
            # An unread output has no validated layout to compare with: an
            # overlapping self (an expand) would make the in-place twin
            # refuse to write (WORKER-EXECUTE-2).
            return None
        s = slot(r)
        cls = peers.get(s, ())
        if cls is None:
            return None
        cands.append((s, r.index if r.node < 0 else -1, stride, cls))
    return twin._op, lst, tuple(cands), tuple(c[1] for c in cands if c[1] >= 0)


class _Elide:
    """A clone that may return its argument (rewrites.py): the argument's
    slot, and the other slots of its alias class (_alias_classes)."""

    __slots__ = ("slot", "peers")

    def __init__(self, slot: int, peers: tuple) -> None:
        self.slot, self.peers = slot, peers


def _elided(x, out, env: list, peers: tuple) -> bool:
    """Whether a clone can hand on its argument x instead of copying it
    (ADR-122): x has the dtype, shape and strides V4 gave the clone, starts
    at offset 0, fills its storage exactly, is the only tensor on that
    storage, and no other live value of its alias class is x itself
    (contiguous() and to() return their argument, so x can be the very
    tensor a handle holds; the use count counts tensors, not references to
    one). A copy would then hold the same bytes in the same layout, and
    nothing else can see x's memory. out is the clone's (slot, dtype, shape,
    used, lay)."""
    _s, dt, shape, _used, lay = out
    if not (isinstance(x, torch.Tensor) and x.dtype == dt and x.shape == shape and x.stride() == lay[0]
            and x.storage_offset() == 0 and x.untyped_storage().nbytes() == x.numel() * x.element_size()
            and _use_count(x) == 2):
        return False
    for s in peers:
        if env[s] is x:
            return False
    return True


_AS_STRIDED = "aten.as_strided.default"


def _input_reads(prog: Program) -> tuple[frozenset, frozenset]:
    """(direct, viewed): the graph inputs some node reads as a value, and
    those read as the self argument of as_strided, which addresses the
    storage in the layout the client gives it (GH#218, ADR-126)."""
    direct, viewed = set(), set()
    for node in prog.nodes:
        strided = node.op.name == _AS_STRIDED
        for k, a in enumerate(node.args):
            for x in (a if isinstance(a, list) else (a,)):
                if isinstance(x, Ref) and x.node < 0:
                    (viewed if strided and k == 0 else direct).add(x.index)
    return frozenset(direct), frozenset(viewed)


def is_cuda_fatal(e: BaseException) -> bool:
    s = str(e)
    return any(k in s for k in ("device-side assert", "CUDA error: an illegal", "CUDA error: unspecified launch",
                                "CUBLAS_STATUS_EXECUTION_FAILED", "cudaErrorLaunchFailure",
                                "an illegal memory access", "CUDA error: misaligned"))


class Executor:
    def __init__(self, device: torch.device, handles, datasets: dict, limits: cpb.Limits,
                 flops_quota: int = 0, device_memory_quota: int = 0, cuda_graphs: bool = False,
                 host_wait=None) -> None:
        self.device = device
        self.host_wait = host_wait  # HostWait for the values an execute returns (ADR-119)
        self.handles = handles
        self.datasets = datasets
        self.limits = limits
        self.flops_quota = flops_quota
        self.device_memory_quota = device_memory_quota
        self.searches = cudnn_search.Searches(device)
        self.graphs = None  # cudagraphs.GraphCache (ADR-076)
        self.memory = None  # memdebug.MemoryDebug of a CUDA session (ADR-169)
        self.generators = None  # the session's explicit generators: id -> torch.Generator (ADR-171)
        self.cut_active = None  # callable: True while a snapshot or checkpoint holds the handles' tensors
        # Guarded programs (ADR-124): on_guards() is called once a program's
        # last reflop.guard has held; _released counts the handles let go of
        # by this execute (release_overwritten).
        self.on_guards = None
        self._released = 0
        self._guard_last_us = 0  # prog.last_us for _guards_held
        self._bound: dict = {}  # the last bind(): graph input -> handle, and the handles it rebinds
        self._rebound: set = set()
        self._copies: dict = {}  # the last bind(): id(contiguous copy or view) -> the tensor bound
        if cuda_graphs and device.type == "cuda":
            from .cudagraphs import GraphCache

            self.graphs = GraphCache(self)

    # -------------------------------------------------------------- E1

    def bind(self, prog: Program, ex: cpb.Execute, nslots: int) -> tuple[list, list]:
        """E1. Returns (env, scalars): env holds one slot per value of the
        program (graph input i is slot i, see compile), scalars one entry per
        graph input."""
        if len(ex.bindings) != len(prog.inputs):
            raise binding_error(f"graph has {len(prog.inputs)} inputs, got {len(ex.bindings)} bindings")
        if len(ex.outputs) != len(prog.outputs):
            raise binding_error(f"graph has {len(prog.outputs)} outputs, got {len(ex.outputs)} output specs")
        env: list = [None] * nslots
        scalars: list = [None] * prog.nscalars
        table = self.handles.t
        hs: dict = {}  # graph input -> the handle bound to it (Executor.donatable)
        copies: dict = {}  # id(bound tensor) -> its contiguous copy or view (_contiguous, _canonical)
        size1 = prog._size1
        canon: dict = {}  # id(bound tensor) -> its view with new-tensor strides (_canonical)
        for i, (spec, b) in enumerate(zip(prog.inputs, ex.bindings)):
            which = b.WhichOneof("value")
            kind = spec.kind
            if kind == _IN_TENSOR:
                if which == "handle":
                    h = b.handle
                    hs[i] = h
                    t = table.get(h)
                    if t is None:
                        t = self.handles.get(h)  # raises ERROR_UNKNOWN_HANDLE
                elif which == "inline":
                    if len(b.inline.data) > self.limits.max_inline_tensor_bytes:
                        raise ReflopError(cpb.ERROR_RESOURCE_LIMIT, "inline tensor exceeds the limit", E1)
                    if b.inline.meta.dtype != dtypes.TORCH_TO_PB[spec.dtype] or tuple(b.inline.meta.shape) != spec.shape:
                        raise binding_error(f"input {i}: inline tensor meta does not match the graph")
                    t = tensor_from_bytes(b.inline.data, spec.dtype, spec.shape, self.device)
                else:
                    raise binding_error(f"input {i}: expected a tensor binding")
                # torch.Size is a tuple: it compares with spec.shape as is.
                if t.dtype != spec.dtype or t.shape != spec.shape:
                    raise binding_error(f"input {i}: bound tensor is {t.dtype}{list(t.shape)}, the graph expects "
                                        f"{spec.dtype}{list(spec.shape)}")
                if not t.is_contiguous():
                    if i in prog._direct:
                        t = self._contiguous(prog, i, t, copies)
                elif size1 and i in size1 and t.stride() != size1[i]:
                    v = canon[id(t)] = self._canonical(t, size1[i], copies)
                    t = v
                env[i] = t
            elif kind == _IN_SCALAR:
                if which != "scalar":
                    raise binding_error(f"input {i}: expected a scalar binding")
                sw = b.scalar.WhichOneof("value")
                want = {"bool": "b", "int": "i", "float": "f", "complex": "c"}[spec.scalar_kind]
                if sw != want:
                    raise binding_error(f"input {i}: expected a {spec.scalar_kind} scalar")
                if sw == "b":
                    scalars[i] = bool(b.scalar.b)
                elif sw == "i":
                    scalars[i] = int(b.scalar.i)
                elif sw == "f":
                    scalars[i] = float(b.scalar.f)
                else:
                    scalars[i] = complex(b.scalar.c.real, b.scalar.c.imag)
            elif kind == _IN_DATASET:
                if which != "dataset":
                    raise binding_error(f"input {i}: expected a dataset binding")
                ds = self.datasets.get(b.dataset.dataset_id)
                if ds is None:
                    raise ReflopError(cpb.ERROR_UNKNOWN_DATASET, "dataset is not open in this session", E1)
                t = ds.tensors.get(b.dataset.tensor)
                if t is None:
                    raise binding_error(f"dataset has no tensor {b.dataset.tensor!r}")
                if t.dtype != spec.dtype or tuple(t.shape) != spec.shape:
                    raise binding_error(f"input {i}: dataset tensor does not match the graph")
                env[i] = t
        if canon:
            # An input read only through as_strided and bound to the same
            # tensor reads the view too: it addresses the same storage, and
            # a kernel that writes the view (writes.adopt) then updates
            # every slot that reads it.
            for k in prog._viewed:
                v = canon.get(id(env[k]))
                if v is not None:
                    env[k] = v
        if copies:
            # An input read only through as_strided, bound to a tensor
            # another input reads as a contiguous copy, would keep reading
            # the tensor as bound after a node writes the copy (GH#345,
            # ADR-176). The copy has another layout, so the view cannot
            # move to it.
            for k in prog._viewed:
                got = copies.get(id(env[k]))
                if got is not None and got[0] is env[k]:
                    raise binding_error(f"input {k}: a tensor that is not contiguous is read through as_strided "
                                        "here and directly by another input")
        seen = set()
        rebound = set()
        returned = 0
        new = 0
        for o, spec in enumerate(ex.outputs):
            kind = spec.kind
            if kind == _OUT_STORE:
                h = spec.handle
                check_new(h)
                if h in table or h in seen:
                    raise ReflopError(cpb.ERROR_HANDLE_EXISTS, f"output {o}: handle already exists", E1)
                seen.add(h)
                new += 1
            elif kind == _OUT_REBIND:
                h = spec.handle
                old = table.get(h)
                if old is None:
                    old = self.handles.get(h)  # raises ERROR_UNKNOWN_HANDLE
                dt, shape = prog.output_meta[o]
                if old.dtype != dt or tuple(old.shape) != tuple(shape):
                    raise binding_error(f"output {o}: rebind changes the tensor's dtype or shape")
                if h in seen:
                    raise binding_error(f"output {o}: handle used twice")
                seen.add(h)
                rebound.add(h)
            elif kind == _OUT_RETURN:
                dt, shape = prog.output_meta[o]
                n = dtypes.nbytes_checked(shape, dt, self.limits.max_tensor_numel)
                if n > self.limits.max_fetch_bytes:
                    raise ReflopError(cpb.ERROR_RESOURCE_LIMIT, f"output {o} is too large to return", E1)
                returned += n + RETURN_ENTRY_BYTES + MAX_VARINT_BYTES * len(shape)
            elif kind != _OUT_DISCARD:
                raise binding_error(f"output {o}: unknown output kind")
        # Every returned tensor goes back in the one ExecuteResult frame, which
        # is built after the commit: a frame too large to send would fail an
        # execute whose handles were already rebound.
        limit = int(self.limits.max_frame_bytes)
        if limit and returned + RESULT_FRAME_BYTES > limit:
            raise ReflopError(cpb.ERROR_RESOURCE_LIMIT, f"returned outputs total about {returned} bytes, more than "
                              f"one {limit}-byte frame holds; store them and fetch them instead", E1)
        # Counted here, or the commit would store some outputs and then fail (#25).
        if new and len(self.handles) + new > self.handles.max:
            raise ReflopError(cpb.ERROR_RESOURCE_LIMIT, f"storing {new} outputs would exceed "
                              f"{self.handles.max} live handles", E1)
        self._bound, self._rebound = hs, rebound
        self._copies = {id(c): t for t, c in copies.values()}
        return env, scalars

    def _contiguous(self, prog: Program, i: int, t: torch.Tensor, copies: dict) -> torch.Tensor:
        """Graph input i, bound to a tensor that is not contiguous, as V4
        validated it: a contiguous copy (GH#218, ADR-126). Validation has
        no strides for a graph input, so kernels given t itself could lay
        out their outputs, or as_strided address their views, other than
        V4 inferred. V5 counts every tensor input as live for the whole
        execute and t is already allocated, so the copy is within the
        execute's counted peak. A tensor bound to several inputs gets one
        copy, which keeps the aliasing the kernels would have seen. An
        input also read through as_strided, which addresses t's own
        storage, cannot be both, and t cannot also be bound to another
        input read only through as_strided (bind, GH#345)."""
        if i in prog._viewed:
            raise binding_error(f"input {i}: a tensor that is not contiguous is read both through as_strided "
                                "and directly")
        got = copies.get(id(t))
        if got is not None:
            return got[1]
        try:
            c = t.contiguous()
        except torch.OutOfMemoryError as e:
            if t.device.type == "cuda":
                torch.cuda.empty_cache()
            raise memdebug.caught(ReflopError(cpb.ERROR_OUT_OF_MEMORY, f"out of device memory: {oom_message(e)}",
                                              E1)) from None
        validators.set_range(c, validators.known_range(t))
        copies[id(t)] = (t, c)
        return c

    @staticmethod
    def _canonical(t: torch.Tensor, strides: tuple, copies: dict) -> torch.Tensor:
        """A contiguous tensor whose size-1 or empty dims have other strides
        than a new contiguous tensor's, as a view with those (GH#340,
        ADR-165). is_contiguous ignores such strides and nothing is read
        through them, but kernels pick their output's memory format from
        them (a [2, 8, 1, 1] weight with strides [8, 1, 8, 8] reads as
        channels-last to a convolution), while V4 validated the strides of
        a new tensor. The view is free; bound like a contiguous copy, so a
        written input commits to the tensor the handles hold."""
        got = copies.get(id(t))
        if got is not None:
            return got[1]
        v = t.as_strided(t.shape, strides, t.storage_offset())
        validators.set_range(v, validators.known_range(t))
        copies[id(t)] = (t, v)
        return v

    # -------------------------------------------------------------- E2 + E3

    def compile(self, prog: Program) -> tuple:
        """Flatten a validated program into per-node plans (once per graph).

        Every value of the program gets a slot in a list: graph input i is
        slot i, and output k of node n is slot base[n] + k. Constant
        arguments are placed once here; each execute copies the templates
        and fills in only the arguments that come from slots. Only
        bookkeeping moves here: every check still runs on every execute.

        A plan is (SIMPLE, node, fn, ptmpl, ktmpl, dyn, pairs, out, free,
        don) for a simple node (one output, and no runtime check, pre or
        post fix-up, written-argument copy, UNINIT zeroing, range
        propagation or native implementation), run by a shorter path in
        run(); (SIMPLE_MULTI, node, fn, ptmpl, ktmpl, dyn, pairs, outs,
        free, None) for a node that is simple but for having several
        outputs (and no possible donation); and (FULL, node, fn, native, ptmpl, ktmpl,
        dyn, outs, check, uninit, free, pre, post, wplan, ranged, don, att)
        for every other node. don is _donation's answer, an _Elide (a clone
        rewrites.py lets return its argument), or None; att is the plan
        natives.attention takes, or None. Each entry of out/outs is
        (slot, dtype, shape, used, lay): lay is None, or the strides V4
        inferred and whether a kernel's other layout may be copied into
        them (_relayout).

        fn is the OpOverload's own C++ entry point (OpOverload._op), the
        call OpOverload.__call__ makes after a check for Python dispatch
        modes, which the worker never enables. Keyword-only constants equal
        to the schema's default are left out: the schema fills them in with
        the same value."""
        if getattr(prog, "_compiled", None) is not None:
            return prog._compiled
        base, nslots = [], len(prog.inputs)
        for node in prog.nodes:
            base.append(nslots)
            nslots += node.outputs

        def slot(r: Ref) -> int:
            return r.index if r.node < 0 else base[r.node] + r.index

        outputs = set(prog.outputs)
        rw = prog.rewrites or rewrites.NONE
        peers = None  # _alias_classes, made when a node may donate
        donors: set = set()  # graph inputs some node may write in place
        expiring: dict[int, list] = {}
        for r, last in prog.last_use.items():
            if r.node >= 0 and r not in outputs:
                expiring.setdefault(last, []).append(slot(r))
        plans = []
        for node in prog.nodes:
            ptmpl, ktmpl, dyn = [], {}, []
            for spec, a in zip(node.op.args, node.args):
                if isinstance(a, Ref):
                    kind, val = 0, slot(a)
                elif isinstance(a, ScalarRef):
                    kind, val = 1, a.input
                elif isinstance(a, GenRef):
                    # The session generator, bound before each execute (run).
                    kind, val = 1, len(prog.inputs) + prog.generators.index(a.id)
                elif isinstance(a, list) and any(isinstance(x, ScalarRef) for x in a):
                    # Scalar[] of scalar inputs: all ScalarRef (graph.py).
                    kind, val = 5, tuple(x.input for x in a)
                elif isinstance(a, list) and any(isinstance(x, Ref) for x in a):
                    # Tensor lists: Ref or None (graph.py).
                    kind, val = 2, [None if x is None else slot(x) for x in a]
                elif isinstance(a, str) and a == "session-device":
                    kind, val = 3, None
                else:
                    kind, val = 4, a
                if spec.kwarg_only:
                    key = spec.name
                    if kind == 4:
                        ktmpl[key] = val
                    else:
                        ktmpl[key] = None  # keeps the schema's keyword order
                        dyn.append((True, key, kind, val))
                else:
                    key = len(ptmpl)
                    ptmpl.append(val if kind == 4 else None)
                    if kind != 4:
                        dyn.append((False, key, kind, val))
            outs = []
            # Kernels can lay out new tensors other than the meta kernels
            # (GH#123): each used output of an op that returns new tensors is
            # held in the layout V4 inferred, which the client shares.
            # lay = (strides, whether the executor may copy into them).
            fresh = (isinstance(node.op.fn, torch._ops.OpOverload)
                     and not any(r.alias_info is not None for r in node.op.fn._schema.returns))
            relayout = cost.relayouts(node, prog.metas)
            for k in range(node.outputs):
                r = Ref(node.index, k)
                m = prog.metas[r]
                used = r in prog.last_use
                lay = None
                if fresh and used:
                    lay = (m.stride(), relayout and _dense(m))
                outs.append((slot(r), m.dtype, tuple(m.shape), used, lay))
            native, check = natives.is_native(node.op), validators.has_runtime(node.op, self.device)
            uninit, wplan = bool(node.op.flags & FLAG_UNINIT), writes.plan(node.op)
            pre, post = PRE.get(node.op.name), POST.get(node.op.name)
            # Outputs nobody reads (native_dropout's mask under activation
            # checkpointing) go as soon as their node has run, as cost.analyze
            # charges them (GH#254).
            free = tuple(expiring.get(node.index, ())) + tuple(o[0] for o in outs if not o[3])
            if node.index == prog.last_guard:
                post = self._guards_held
            fn = node.op.fn._op if isinstance(node.op.fn, torch._ops.OpOverload) else node.op.fn
            fn = KERNELS.get(node.op.name, fn)
            # propagate_range sets ranges on integer outputs only (set_range),
            # so a float view or reshape has nothing to propagate.
            ranged = node.op.name in RANGE_SOURCES and any(o[1] in validators.INT_DTYPES for o in outs)
            don = None
            # Up to the last guard, nothing may write a buffer the session
            # can still see: if a guard fails, the session stays as it was.
            if (not (native or uninit or ranged) and wplan is None and pre is None and post is None
                    and node.index > prog.last_guard):
                if node.op.id in INPLACE and peers is None:
                    peers = _alias_classes(prog, slot)
                don = _donation(node, prog, outputs, peers, outs, slot) if peers is not None else None
                if don is not None:
                    donors.update(don[3])
            if (outs and not (native or check or uninit or ranged)
                    and wplan is None and pre is None and post is None and (don is None or len(outs) == 1)):
                # A simple node: nothing to do around the kernel but the
                # output check. `pairs` is set when every argument that comes
                # from a slot is positional and a tensor.
                # Runtime checks and fix-ups read arguments by name, so only
                # a simple node's call leaves out default-valued constants.
                specs = {spec.name: spec for spec in node.op.args}
                ktmpl = {k: v for k, v in ktmpl.items()
                         if any(k == key for is_kw, key, _, _ in dyn if is_kw) or not _is_default(specs[k], v)}
                pairs = None
                if all(not is_kw and kind == 0 for is_kw, _, kind, _ in dyn):
                    pairs = tuple((key, val) for _, key, _, val in dyn)
                if len(outs) == 1:
                    if don is None and node.index in rw.elide and outs[0][4] is not None:
                        if peers is None:
                            peers = _alias_classes(prog, slot)
                        arg = slot(node.args[0])
                        cls = peers.get(arg, (arg,))
                        if cls is not None:
                            don = _Elide(arg, tuple(s for s in cls if s != arg))
                    plans.append((SIMPLE, node, fn, ptmpl, ktmpl, tuple(dyn), pairs, outs[0], free, don))
                else:
                    plans.append((SIMPLE_MULTI, node, fn, ptmpl, ktmpl, tuple(dyn), pairs, tuple(outs), free, None))
            else:
                att = None
                if native and (node.index in rw.raw or node.index in rw.keep or node.index in rw.reuse):
                    att = (rw.raw.get(node.index, frozenset()),
                           node.index if node.index in rw.keep else rw.reuse.get(node.index, -1),
                           node.index in rw.keep)
                plans.append((FULL, node, fn, native, ptmpl, ktmpl, tuple(dyn), tuple(outs), check,
                              uninit, free, pre, post, wplan, ranged, don, att))
        _batch_precopies(prog, plans, donors)
        if self.device.type == "cuda" and torch.backends.cudnn.benchmark:  # set once, when the session starts
            self.searches.bound(prog, plans)
        prog._donors = tuple(sorted(donors))
        prog._direct, prog._viewed = _input_reads(prog)
        # Direct inputs with a size-1 or empty dim, whose strides
        # is_contiguous partly ignores, and the strides V4 gave them (_canonical).
        prog._size1 = {i: _contiguous_strides(prog.inputs[i].shape) for i in sorted(prog._direct)
                       if 1 in prog.inputs[i].shape or 0 in prog.inputs[i].shape}
        prog._compiled = (plans, nslots, [slot(r) for r in prog.outputs])
        return prog._compiled

    def run(self, prog: Program, ex: cpb.Execute, tags: tuple | None = None) -> cpb.ExecuteResult:
        """tags: (sites, pools, streams) of the nodes (memdebug.check_tags,
        ADR-169, ADR-170): the plan runs with them, never a recorded CUDA
        graph, whose allocations come from its own pool."""
        if self.flops_quota and prog.flops > self.flops_quota:
            raise ReflopError(cpb.ERROR_QUOTA, f"graph needs ~{prog.flops} FLOPs; the per-execute quota is "
                              f"{self.flops_quota}", cpb.STAGE_V5_SAFETY)
        plans, nslots, out_slots = self.compile(prog)
        e2 = prog.e2
        # The session's generators the program names, before bind allocates
        # anything (ADR-171).
        gens = self.generators_of(prog) if e2 and prog.generators else None
        env, scalars = self.bind(prog, ex, nslots)
        if e2:
            if gens:
                scalars[len(prog.inputs):] = gens
            if prog.rechecks:
                meta.recheck_scalars(prog, scalars)
        # A guarded program lets go of them once its last guard has held
        # (_guards_held), so a failed guard loses nothing.
        self._released = 0
        if self._rebound:
            if prog.last_guard < 0:
                self._released = self.release_overwritten(prog.last_us)
            else:
                self._guard_last_us = prog.last_us
        try:
            # A timed execute (ADR-072) measures the plan itself, never a graph.
            if tags is not None:
                return self.run_plan_tagged(prog, ex, env, scalars, tags)
            if self.graphs is not None and not ex.timed:
                res = self.graphs.run(self, prog, ex, env, scalars)
                if res is not None:
                    return res
            return self.run_plan(prog, ex, env, scalars)
        except ReflopError as e:
            released = self._released
            if released and self.handles.released:
                n = len(self.handles.lose_released())
                e.message = (f"{e.message}; {n} stored tensor(s) it was replacing are lost: {RECOVER_HINT}")
                e.args = (e.message,)
            raise
        finally:
            if self._released:
                self.handles.lose_released()  # anything a commit did not give back (none after a commit)
            self._released = 0
            self._copies = {}

    def generators_of(self, prog: Program) -> list:
        """The session generators the program names, for their scalar slots
        (after the inputs'), looked up at every execute before bind
        allocates: a generator the session no longer holds fails the execute
        before anything runs (ADR-171)."""
        table = self.generators
        out = []
        for gid in prog.generators:
            g = table.get(gid) if table is not None else None
            if g is None:
                raise ReflopError(cpb.ERROR_BINDING, f"generator {gid:#x} is not in this session", E1)
            out.append(g)
        return out

    def _guards_held(self, node, pos, kw, flat) -> None:
        """The post hook of a program's last reflop.guard (ADR-124)."""
        if self._rebound:
            self._released = self.release_overwritten(self._guard_last_us)
        if self.on_guards is not None:
            self.on_guards()

    def release_overwritten(self, last_us: int) -> int:
        """Let go, before the program runs, of the tensors of handles this
        execute rebinds without reading them (ADR-123): a captured step's
        replay replaces its gradients this way, and they stayed on the
        device next to the new ones until the commit. Only a tensor that is
        alone on its storage and held by no other handle, and none while a
        snapshot or checkpoint is being written. A tensor under
        DONATE_MIN_BYTES only when the program's previous execute took
        last_us >= SMALL_RELEASE_US per such tensor (GH#210), and only if
        nothing else in the worker refers to it. If the execute fails,
        those handles are lost, as the handles a donated node wrote are
        (ADR-120). Returns how many."""
        if self.cut_active is not None and self.cut_active():
            return 0
        read = set(self._bound.values())
        cand, small = {}, []
        for h in self._rebound:
            if h in read:
                continue
            t = self.handles.t.get(h)
            if not isinstance(t, torch.Tensor):
                continue
            if t.untyped_storage().nbytes() >= DONATE_MIN_BYTES:
                if _use_count(t) == 2:
                    cand[id(t)] = h
            else:
                small.append(h)
        old = []
        if small and len(small) * SMALL_RELEASE_US <= last_us:
            for h in small:
                t = self.handles.t[h]
                # Referred to only by handles.t and t: any other holder
                # (another handle, a CUDA graph) keeps it.
                if sys.getrefcount(t) == _ALONE_REFS and _use_count(t) == 2:
                    old.append(self.handles.release(h))
                del t
        if cand:
            held = dict.fromkeys(cand, 0)
            for t in self.handles.t.values():
                k = id(t)
                if k in held:
                    held[k] += 1
            old += [self.handles.release(h) for k, h in cand.items() if held[k] == 1]
        if old and self.graphs is not None:
            self.graphs.released(old)
        return len(old)

    def donatable(self, prog: Program, ex: cpb.Execute, env: list) -> frozenset:
        """The graph inputs whose buffers this execute may write (ADR-120): bound
        by a handle that this execute rebinds, that binds no other input, and
        whose tensor no other handle holds; none while a snapshot or checkpoint
        is being written, which holds the handles' tensors as they are."""
        donors = prog._donors
        if not donors or (self.cut_active is not None and self.cut_active()):
            return frozenset()
        rebound, hs = self._rebound, self._bound  # from this execute's bind()
        if not rebound:
            return frozenset()
        cand = [i for i in donors if hs.get(i) in rebound]
        if not cand:
            return frozenset()
        bound: dict = {}
        for h in hs.values():
            bound[h] = bound.get(h, 0) + 1
        held = dict.fromkeys([id(env[i]) for i in cand], 0)
        for t in self.handles.t.values():
            k = id(t)
            if k in held:
                held[k] += 1
        return frozenset(i for i in cand if bound[hs[i]] == 1 and held[id(env[i])] == 1)

    def run_plan(self, prog: Program, ex: cpb.Execute, env: list, scalars: list) -> cpb.ExecuteResult:
        """E2 + E3 on bound inputs, then the commit."""
        plans, _nslots, out_slots = prog._compiled
        # A timed execute (ADR-072) measures this graph's device time alone:
        # earlier work is finished first, and this graph's before the clock stops.
        if ex.timed and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        moved: dict = {}  # tensors written by a kernel: their copies (writes.py)
        written: list = []  # graph inputs whose buffers a donated node wrote
        try:
            self.nodes(plans, env, scalars, moved, self.donatable(prog, ex, env), written)
            # In the try: finish fails (out of memory) before it changes any
            # handle, and the handles a donated node wrote are lost then too.
            return self.finish(prog, ex, [env[s] for s in out_slots], moved, t0)
        except ReflopError as e:
            if written:
                self.lose(ex, written, e)
            raise

    def run_plan_tagged(self, prog: Program, ex: cpb.Execute, env: list, scalars: list,
                        tags: tuple) -> cpb.ExecuteResult:
        """run_plan with the nodes' sites, pools and green context streams
        (ADR-169, ADR-170): each node runs while its site is the thread's
        memory metadata, its pool takes the thread's allocations and its
        stream is current, and the outputs it leaves to resolve get the same
        site and pool. With pools, no node reuses another buffer (donation,
        clone elision): it would keep another pool's memory."""
        sites, pools, streams = tags
        plans, _nslots, out_slots = prog._compiled
        gen = self.memory.run_tagged(plans, sites, pools, streams)
        if ex.timed and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        moved: dict = {}
        written: list = []
        try:
            try:
                self.nodes(gen, env, scalars, moved, None if pools else self.donatable(prog, ex, env), written)
            finally:
                gen.close()  # the thread's pool and metadata end here, also on an error
            try:
                outs = self.memory.resolve_outputs(prog, [env[s] for s in out_slots], sites, pools)
            except torch.OutOfMemoryError as e:
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                raise memdebug.caught(ReflopError(cpb.ERROR_OUT_OF_MEMORY, f"out of memory: {oom_message(e)}",
                                                  E3)) from None
            return self.finish(prog, ex, outs, moved, t0)
        except ReflopError as e:
            if written:
                self.lose(ex, written, e)
            raise

    def lose(self, ex: cpb.Execute, written: list, e: ReflopError) -> None:
        """The execute failed after writing these inputs' buffers in place: their
        handles hold neither the old value nor the new one, so they are dropped
        (a later binding of one says why) and the error says so (ADR-120)."""
        hs = {ex.bindings[i].handle for i in written}
        gone = [self.handles.t.get(h) for h in hs]
        for h in hs:
            self.handles.lose(h)
        if self.graphs is not None:
            self.graphs.released(gone)
        e.message = f"{e.message}; {len(hs)} stored tensor(s) it was updating in place are lost: {RECOVER_HINT}"
        e.args = (e.message,)

    def nodes(self, plans: list, env: list, scalars: list, moved: dict, donate: frozenset | None = None,
              written: list | None = None, held: dict | None = None) -> None:
        """Run every node of a compiled plan on env (in place). Kernel errors
        become structured errors; the CUDA graph path (cudagraphs.py) records
        this same loop, without donation (donate None). donate: the graph
        inputs whose buffers a node may write (Executor.donatable); written
        collects those it wrote. held: attention state from a forward node
        for its backward (rewrites.py), shared when a program's plans run in
        several calls."""
        dev = self.device
        cuda = dev.type == "cuda"
        node = None
        Tensor = torch.Tensor
        ready = None  # writes.precopy's copies
        if held is None:
            held = {}
        try:
            with torch.inference_mode():
                for plan in plans:
                    kind_ = plan[0]
                    if kind_ != FULL:
                        _, node, fn, ptmpl, ktmpl, dyn, pairs, outs, free, don = plan
                        if don is not None:
                            # Earlier nodes' locals must not hold tensors here:
                            # _elided and _donate count who shares the storage
                            # (pos can hold the base of the view this node reads).
                            pos = kw = out = flat = t = v = r = wr = None
                            if isinstance(don, _Elide):
                                if id(env[don.slot]) not in moved and _elided(env[don.slot], outs, env, don.peers):
                                    env[outs[0]] = env[don.slot]
                                    for f in free:
                                        env[f] = None
                                    continue
                            elif donate is not None and _donate(don, env, donate, moved):
                                fn = don[0]
                                if don[3]:
                                    written.extend(don[3])
                        pos = ptmpl.copy()
                        if pairs is not None:
                            for key, val in pairs:
                                pos[key] = env[val]
                            # ktmpl holds constants only here; ** unpacks it into a new dict.
                            out = fn(*pos, **ktmpl) if ktmpl else fn(*pos)
                        else:
                            kw = ktmpl.copy() if ktmpl else {}
                            for is_kw, key, kind, val in dyn:
                                if kind == 0:
                                    v = env[val]
                                elif kind == 1:
                                    v = scalars[val]
                                elif kind == 3:
                                    v = dev
                                elif kind == 5:
                                    v = [scalars[i] for i in val]
                                else:
                                    v = [None if x is None else env[x] for x in val]
                                if is_kw:
                                    kw[key] = v
                                else:
                                    pos[key] = v
                            out = fn(*pos, **kw)
                        if kind_ == SIMPLE:
                            s, dt, shape, used, lay = outs
                            if not isinstance(out, Tensor):
                                flat = [x for x in tree_flatten(out)[0] if isinstance(x, Tensor)]
                                if len(flat) != 1:
                                    raise ReflopError(cpb.ERROR_INTERNAL, f"{node.op.name}: produced {len(flat)} "
                                                      "outputs, validated 1", E3, node.index, node.op.id)
                                out = flat[0]
                            # The same output check as below (V4, outmeta.py).
                            if used and (out.dtype != dt or out.shape != shape):
                                raise ReflopError(cpb.ERROR_INTERNAL, f"{node.op.name}: output is {out.dtype}"
                                                  f"{list(out.shape)}, validated {dt}{list(shape)}", E3,
                                                  node.index, node.op.id)
                            if lay is not None and out.stride() != lay[0]:
                                out = _relayout(node, out, lay)
                            env[s] = out
                        else:
                            flat = _tensors(out)
                            if len(flat) != len(outs):
                                raise ReflopError(cpb.ERROR_INTERNAL, f"{node.op.name}: produced {len(flat)} "
                                                  f"outputs, validated {len(outs)}", E3, node.index, node.op.id)
                            for t, (s, dt, shape, used, lay) in zip(flat, outs):
                                if used and (t.dtype != dt or t.shape != shape):
                                    raise ReflopError(cpb.ERROR_INTERNAL, f"{node.op.name}: output is {t.dtype}"
                                                      f"{list(t.shape)}, validated {dt}{list(shape)}", E3,
                                                      node.index, node.op.id)
                                if lay is not None and t.stride() != lay[0]:
                                    t = _relayout(node, t, lay)
                                env[s] = t
                        for f in free:
                            env[f] = None
                        # V5 counts an unused output as freed here; locals
                        # must not keep it (or an older node's arguments in
                        # kw) alive through the next kernel (ADR-189).
                        out = flat = t = kw = v = None
                        continue
                    (_, node, fn, native, ptmpl, ktmpl, dyn, outs, check, uninit, free, pre, post, wplan,
                     ranged, don, att) = plan
                    pos = ptmpl.copy()
                    kw = ktmpl.copy() if ktmpl else {}
                    for is_kw, key, kind, val in dyn:
                        if kind == 0:
                            v = env[val]
                        elif kind == 1:
                            v = scalars[val]
                        elif kind == 3:
                            v = dev
                        elif kind == 5:
                            v = [scalars[i] for i in val]
                        else:
                            v = [None if x is None else env[x] for x in val]
                        if is_kw:
                            kw[key] = v
                        else:
                            pos[key] = v
                    if check:
                        validators.check_runtime(node, pos, kw)
                    if pre is not None:
                        pre(node, pos, kw, cuda)
                    if wplan is not None:
                        if wplan[2]:
                            ready = writes.precopy(wplan[2], env, ready)
                        wr = writes.copy_written(wplan, pos, kw, ready)
                    else:
                        wr = None
                    if don is not None and donate is not None:
                        out = flat = t = r = None  # the previous node's (see the simple path)
                    if don is not None and donate is not None and _donate(don, env, donate, moved):
                        twin, lst = don[0], don[1]
                        r = twin(*pos, **kw)
                        out = pos[0] if lst else r
                        if don[3]:
                            written.extend(don[3])
                    else:
                        if not native:
                            out = fn(*pos, **kw)
                        elif att is None:
                            out = natives.call(node.op.name, pos, kw, dev)
                        else:
                            out = natives.attention(node.op.name, pos, kw, att, held)
                    flat = _tensors(out)
                    if len(flat) != len(outs):
                        raise ReflopError(cpb.ERROR_INTERNAL, f"{node.op.name}: produced {len(flat)} outputs, "
                                          f"validated {len(outs)}", E3, node.index, node.op.id)
                    if ranged:
                        propagate_range(node, pos, flat, kw)
                    if post is not None:
                        post(node, pos, kw, flat)
                    for t, (s, dt, shape, used, lay) in zip(flat, outs):
                        # V4 gives every output the shape and dtype the device's
                        # kernel returns (outmeta.py). Anything consumed must
                        # match; an unused output that does not is never read.
                        if used and (t.dtype != dt or t.shape != shape):  # torch.Size is a tuple
                            raise ReflopError(cpb.ERROR_INTERNAL, f"{node.op.name}: output is {t.dtype}"
                                              f"{list(t.shape)}, validated {dt}{list(shape)}", E3,
                                              node.index, node.op.id)
                        if lay is not None and t.stride() != lay[0]:
                            t = _relayout(node, t, lay)
                        if uninit:
                            t.zero_()  # never return stale memory (I13)
                        env[s] = t
                    if wr:
                        writes.adopt(node, wr, env, moved, E3)
                    for s in free:
                        env[s] = None
                    out = flat = t = r = kw = v = wr = None  # as in the simple path
                # No device sync here: the next execute's Python dispatch overlaps
                # with this one's kernels. RETURN outputs sync when copied out;
                # asynchronous kernel faults surface on the next sync and are
                # treated as fatal (SESSION_LOST).
        except ReflopError:
            raise
        except torch.OutOfMemoryError as e:
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            raise memdebug.caught(ReflopError(cpb.ERROR_OUT_OF_MEMORY, f"out of device memory: {oom_message(e)}",
                                              E3)) from None
        except Exception as e:  # noqa: BLE001 - every kernel error becomes a structured error
            if is_cuda_fatal(e):
                raise FatalError(f"CUDA context lost: {e}") from None
            idx = node.index if node is not None else None
            op_id = node.op.id if node is not None else 0
            raise ReflopError(cpb.ERROR_EXECUTION, f"{str(e)[:500]}", E3, idx, op_id) from None

    def finish(self, prog: Program, ex: cpb.Execute, outs: list, moved: dict, t0: float) -> cpb.ExecuteResult:
        """Commit: point handles at the written copies, then store, rebind or
        return the outputs (outs[k] is the value of program output k)."""
        res = cpb.ExecuteResult()
        from .safetensors import resolved

        # Before the outputs, so that an output stored or rebound to the
        # same handle replaces the written copy. A kernel that wrote an
        # input bound through a contiguous copy (_contiguous) wrote for the
        # tensor the handles hold.
        # Everything that allocates comes first, so that a failure (an OOM
        # resolving a lazy conj or neg bit, or copying a returned tensor to
        # the host) changes no handle; the commit below only rebinds
        # (WORKER-EXECUTE-1, "a failed execute changes no handle").
        try:
            # Handles hold plain values: a conj() or _neg_view() output would
            # keep its lazy bit, and later raw copies (reads, snapshots) drop it.
            # Returned outputs first, each serialized and let go of (with any
            # temporary copy) before the next; then the kept ones resolved,
            # so the two never add up (V5 counts each, not their sum).
            wait, t_wait = self.host_wait, 0.0
            for spec, v in zip(ex.outputs, outs):
                if spec.kind != _OUT_RETURN:
                    continue
                from .safetensors import tensor_bytes

                t = resolved(v)
                first = wait is not None and t.is_cuda
                if first:
                    t_wait = time.perf_counter()
                    wait.before()
                res.returned.append(cpb.TensorData(
                    meta=gpb.TensorMeta(dtype=dtypes.TORCH_TO_PB[t.dtype], shape=list(t.shape)),
                    data=tensor_bytes(t)))
                if first:
                    wait.after(time.perf_counter() - t_wait)
                    wait = None
            t = None
            vals = [resolved(v) if spec.kind in (_OUT_STORE, _OUT_REBIND) else None
                    for spec, v in zip(ex.outputs, outs)]
        except torch.OutOfMemoryError as e:
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            raise memdebug.caught(ReflopError(cpb.ERROR_OUT_OF_MEMORY, f"out of memory: {oom_message(e)}",
                                              E3)) from None
        if moved and self._copies:
            for entry in moved.values():
                entry[0] = self._copies.get(id(entry[0]), entry[0])
        old = writes.commit(moved, self.handles)
        for spec, t in zip(ex.outputs, vals):
            kind = spec.kind
            if kind == _OUT_STORE:
                self.handles.put_new(spec.handle, t)
            elif kind == _OUT_REBIND:
                prev = self.handles.replace(spec.handle, t)
                if prev is not None and prev is not t:  # a donated buffer stays where it is; a released one is gone
                    old.append(prev)
        if old and self.graphs is not None:
            # A graph that reads a rebound tensor in place would keep it alive.
            self.graphs.released(old)
        if ex.timed and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        res.duration_us = prog.last_us = int((time.perf_counter() - t0) * 1e6)
        res.flops = prog.flops
        res.peak_memory_bytes = prog.peak_bytes
        return res


def _batch_precopies(prog: Program, plans: list, donors: set) -> None:
    """Give the first batch norm node of each run of plans without a runtime
    check the graph inputs whose running statistics the run's batch norm
    nodes write (writes.precopied, GH#209). A runtime check ends a run: a
    recorded program is cut only there (cudagraphs.groups), so a run never
    spans two graphs. An input some node may donate is copied at its node."""
    pre = writes.precopied(prog)
    if not pre:
        return
    lead, run = None, []

    def close():
        if lead is not None:
            p = plans[lead]
            plans[lead] = p[:13] + ((p[13][0], p[13][1], tuple(run)),) + p[14:]

    for k, p in enumerate(plans):
        if p[0] != FULL:
            continue
        if p[8]:
            close()
            lead, run = None, []
        ins = [i for i in pre.get(p[1].index, ()) if i not in donors]
        if ins:
            if lead is None:
                lead = k
            run.extend(ins)
    close()


def _donate(don, env: list, donate: frozenset, moved: dict) -> bool:
    """Whether a node may run in place now (the conditions per execute, ADR-120)."""
    for s, i, stride, peers in don[2]:
        if i >= 0 and i not in donate:
            return False
        t = env[s]
        if (not isinstance(t, torch.Tensor) or t.storage_offset() or t.stride() != stride
                or _storage_use_count(t.untyped_storage()._cdata) != 2 or (moved and id(t) in moved)):
            return False
        if len(peers) > 1:
            for q in peers:
                if q != s and env[q] is t:
                    return False
    return True


def graph_hash(g: gpb.Graph) -> tuple[bytes, bytes]:
    """Server-computed hash; a client-claimed hash is never trusted (§7.3).
    With it, the encoded graph it is the hash of."""
    data = g.SerializeToString(deterministic=True)
    return hashlib.sha256(b"reflop-graph-v1\x00" + g.opset_version.to_bytes(4, "big") + data).digest(), data
