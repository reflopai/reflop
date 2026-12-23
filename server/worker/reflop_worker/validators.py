# SPDX-License-Identifier: Apache-2.0
"""Per-operator validators (PLAN.md §8.3, invariants I4, I13).

Two hooks per validator name (from the generated op table):

  static(node, args, kwargs)   during V4, on meta tensors and constants
  runtime(node, args, kwargs)  during E2, on the real tensors, right before
                               the kernel launches

Runtime checks that read tensor values (index bounds, zero divisors,
offsets) synchronize with the device once per check. They are mandatory;
caching a graph's validation never skips them (rule R7).
"""

from __future__ import annotations

import math
import struct

import torch

from ._pb import compute_pb2 as cpb
from .errors import ReflopError, invalid

S = cpb.STAGE_V4_META
R = cpb.STAGE_E2_RUNTIME
INT_DTYPES = {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64, torch.bool}
INDEX_DTYPES = {torch.int32, torch.int64}


def _named(node, args, kwargs) -> dict:
    """Map argument names (static schema) to values."""
    out = {}
    pos = iter(args)
    for spec in node.op.args:
        out[spec.name] = kwargs[spec.name] if spec.kwarg_only else next(pos)
    return out


def _bad(node, msg, stage=S, code=cpb.ERROR_INVALID_GRAPH) -> ReflopError:
    return ReflopError(code, f"{node.op.name}: {msg}", stage, node.index, node.op.id)


def _oob(node, msg) -> ReflopError:
    return ReflopError(cpb.ERROR_INDEX_OUT_OF_BOUNDS, f"{node.op.name}: {msg}", R, node.index, node.op.id)


def _is_t(x) -> bool:
    return isinstance(x, torch.Tensor)


def _check_index_dtype(node, idx, what="index") -> None:
    if _is_t(idx) and idx.dtype not in INDEX_DTYPES:
        raise _bad(node, f"{what} must be int32 or int64, got {idx.dtype}")


RANGE_ATTR = "_rf_range"  # the value range of an immutable server tensor, verified

# A value range is (lo, hi): every value is in [lo, hi]; or (lo, hi, nxt) with
# lo < nxt <= hi: every value is lo or in [nxt, hi]. The second form keeps a
# sentinel apart from the values it stands next to (labels padded with -100
# for nll_loss's ignore_index), so a check that allows the sentinel is
# decided without reading the device (ADR-125).

# Host tensors up to this many elements get the second form at upload.
NEXT_MAX_NUMEL = 1 << 24


def known_range(t: torch.Tensor):
    return getattr(t, "_rf_range", None)


def set_range(t: torch.Tensor, r) -> None:
    if r is not None and _is_t(t) and t.dtype in INT_DTYPES:
        try:
            t._rf_range = r
        except (AttributeError, RuntimeError):
            pass


def clear_range(t) -> None:
    try:
        del t._rf_range
    except AttributeError:
        pass


def measure(t: torch.Tensor):
    """Exact (min, max) of an integer tensor (one sync if on the device)."""
    if t.numel() == 0:
        return None
    if t.dtype == torch.bool:
        # As its bytes: a cast would allocate memory V5 does not count. Any
        # byte but 0 is True.
        mn, mx = torch.aminmax(t.reshape(-1).view(torch.uint8))
        return min(int(mn), 1), min(int(mx), 1)
    mn, mx = torch.aminmax(t.reshape(-1))
    return int(mn), int(mx)


def measure_host(t: torch.Tensor):
    """measure() for a tensor on the host, with the smallest value above a
    negative minimum when there is one: (lo, hi, nxt)."""
    r = measure(t)
    if r is None or r[0] >= 0 or r[0] == r[1] or t.dtype == torch.bool or t.numel() > NEXT_MAX_NUMEL:
        return r
    flat = t.reshape(-1)
    nxt = int(torch.where(flat == r[0], r[1], flat).min())
    return (r[0], r[1], nxt) if nxt > r[0] + 1 else r


def _parts(r):
    """(lo, nxt, hi): every value is lo or in [nxt, hi]; nxt is None when
    every value is lo."""
    if len(r) == 3:
        return r[0], r[2], r[1]
    return r[0], (None if r[0] == r[1] else r[0]), r[1]


def range_union(rs):
    """The range of values drawn from tensors with ranges rs (all known)."""
    ps = [_parts(r) for r in rs]
    lo = min(p[0] for p in ps)
    hi = max(p[2] for p in ps)
    rest = [p[0] for p in ps if p[0] > lo] + [p[1] for p in ps if p[1] is not None]
    if not rest:
        return lo, hi
    nxt = min(rest)
    return (lo, hi, nxt) if nxt > lo + 1 else (lo, hi)


def fits(r, lo: int, hi: int, sentinel: int | None = None) -> bool:
    """Every value of a tensor with range r is in [lo, hi) or equals sentinel."""
    if r[0] >= lo and r[1] < hi:
        return True
    if sentinel is None or r[0] != sentinel:
        return False
    _lo, nxt, top = _parts(r)
    return nxt is None or (nxt >= lo and top < hi)


def bounds(node, idx: torch.Tensor, lo: int, hi: int, sentinel: int | None = None, what: str = "index") -> None:
    """Fail unless every element is in [lo, hi) (or equals sentinel).

    Integer server tensors are never mutated in place (buffer donation,
    ADR-120, writes floating-point tensors only), so a tensor's value range,
    once known (measured on the host at upload, scanned for datasets,
    inherited through gathers and views, or measured here), stays valid and
    is reused instead of synchronizing with the device again. That holds
    only while no kernel writes outside its outputs: every op that takes an
    integer tensor has a runtime validator or a reviewed reason why its
    integers are not positions (test_integer_ranges.py, ADR-178). A known range
    may be a bound rather than the exact span (argmax, pooling indices), so
    one that does not fit is measured before the index is refused. A range
    that keeps a sentinel apart (lo, hi, nxt) passes when lo is the sentinel
    and [nxt, hi] fits."""
    if not _is_t(idx) or idx.numel() == 0:
        return
    if idx.dtype not in INDEX_DTYPES and idx.dtype not in INT_DTYPES:
        raise _oob(node, f"{what} has non-integer dtype {idx.dtype}")
    r = known_range(idx)
    if r is not None and fits(r, lo, hi, sentinel):
        return
    if sentinel is None:
        r = measure(idx)
        set_range(idx, r)
        mn, mx = r
        if mn < lo or mx >= hi:
            raise _oob(node, f"{what} out of range: values span [{mn}, {mx}], valid range is [{lo}, {hi})")
        return
    # Every value under lo, or from hi up, must be the sentinel: from the
    # bounds, and if needed one bool test for a value between the sentinel
    # and the range (two masks and their conjunction at most, fewer than
    # before, no int64 copy; ADR-189).
    mn, mx = measure(idx)
    bad = False
    if mn < lo:
        bad = sentinel >= lo or mn < sentinel or bool(((idx > sentinel) & (idx < lo)).any())
    if not bad and mx >= hi:
        bad = sentinel < hi or mx > sentinel or bool(((idx >= hi) & (idx < sentinel)).any())
    if bad:
        raise _oob(node, f"{what} out of range: valid range is [{lo}, {hi}) or {sentinel}")


def _dim(d: int, rank: int) -> int:
    r = max(rank, 1)
    if not -r <= d < r:
        raise IndexError(f"dimension {d} out of range for rank {rank}")
    return d % r


# ---------------------------------------------------------------- validators


def dim_index_static(node, a):
    _check_index_dtype(node, a["index"])
    _dim(a["dim"], a["self"].dim())


def dim_index_runtime(node, a):
    self_ = a["self"]
    d = _dim(a["dim"], self_.dim())
    size = self_.shape[d] if self_.dim() > 0 else 1
    bounds(node, a["index"], 0, size)


def advanced_index_static(node, a):
    for i in a["indices"]:
        if i is None:
            continue
        if i.dtype in (torch.bool, torch.uint8):
            raise _bad(node, "boolean mask indices have a data-dependent shape; the client must convert them "
                             "(nonzero_count + nonzero_static)")
        _check_index_dtype(node, i)


def advanced_index_runtime(node, a):
    self_ = a["self"]
    for d, i in enumerate(a["indices"]):
        if i is None:
            continue
        if d >= self_.dim():
            raise _oob(node, "too many indices")
        n = self_.shape[d]
        bounds(node, i, -n, n)


def embedding_static(node, a):
    _check_index_dtype(node, a["indices"])
    if a.get("sparse"):
        raise _bad(node, "sparse gradients are not supported")


def embedding_runtime(node, a):
    bounds(node, a["indices"], 0, a["weight"].shape[0])


def embedding_backward_static(node, a):
    _check_index_dtype(node, a["indices"])
    if a["num_weights"] < 0:
        raise _bad(node, "num_weights must be non-negative")


def embedding_backward_runtime(node, a):
    bounds(node, a["indices"], 0, a["num_weights"])


def embedding_bag_static(node, a):
    _check_index_dtype(node, a["indices"])
    _check_index_dtype(node, a["offsets"], "offsets")
    if a["mode"] not in (0, 1, 2):
        raise _bad(node, "mode must be 0 (sum), 1 (mean) or 2 (max)")
    if a.get("sparse"):
        raise _bad(node, "sparse gradients are not supported")
    if a["indices"].dim() != 1 or a["offsets"].dim() != 1:
        raise _bad(node, "indices and offsets must be 1-D (flatten 2-D input on the client)")
    if a["weight"].dim() != 2 or a["weight"].shape[1] == 0:
        raise _bad(node, "weight must be 2-D with a non-empty embedding dimension")
    if a["offsets"].shape[0] == 0 and a["indices"].shape[0] != 0:
        # No bags to put the indices in; the CPU kernel writes out of bounds
        # (ADR-042).
        raise _bad(node, "offsets is empty but indices is not")
    psw = a.get("per_sample_weights")
    if psw is not None and tuple(psw.shape) != tuple(a["indices"].shape):
        raise _bad(node, "per_sample_weights must have the same shape as indices")


def _offsets(node, off, n, include_last_offset=False):
    if off.numel() == 0:
        return
    if int(off[0]) != 0:
        raise _oob(node, "the first offset must be 0")
    if off.numel() > 1 and bool((off[1:] < off[:-1]).any()):
        raise _oob(node, "offsets must be non-decreasing")
    last = int(off[-1])
    if last > n or (include_last_offset and last != n):
        raise _oob(node, f"offsets exceed the number of indices ({n})")


def embedding_bag_runtime(node, a):
    idx = a["indices"]
    bounds(node, idx, 0, a["weight"].shape[0])
    _offsets(node, a["offsets"], idx.numel(), a.get("include_last_offset"))


def embedding_bag_backward_runtime(node, a):
    bounds(node, a["indices"], 0, a["num_weights"])
    if "offsets" in a:
        # With an empty offset2bag the kernels derive the bags from offsets
        # (ADR-042). With one offset per bag plus one (include_last_offset),
        # the last must be the number of indices: a smaller one puts the
        # indices after it in a bag grad does not have, and the CPU kernel
        # reads past grad's end (ADR-056).
        off = a["offsets"]
        _offsets(node, off, a["indices"].numel(), include_last_offset=off.numel() == a["grad"].shape[0] + 1)
    o2b = a.get("offset2bag")
    if o2b is not None:
        bounds(node, o2b, 0, max(a["grad"].shape[0], 1), what="offset2bag")
    mi = a.get("maximum_indices")
    if mi is not None:
        bounds(node, mi, -1, a["num_weights"], what="maximum_indices")


def embedding_bag_backward_static(node, a):
    _check_index_dtype(node, a["indices"])
    if a.get("sparse"):
        raise _bad(node, "sparse gradients are not supported")


def embedding_renorm_runtime(node, a):
    bounds(node, a["indices"], 0, a["self"].shape[0])


def pool_indices_runtime(node, a):
    self_ = a["self"]
    spatial = 3 if "3d" in node.op.name else 2
    n = math.prod(self_.shape[-spatial:]) if self_.dim() >= spatial else 0
    bounds(node, a["indices"], 0, n)


def pool_indices_static(node, a):
    if a["indices"].dtype != torch.int64:
        raise _bad(node, "pooling indices must be int64")


def max_unpool_runtime(node, a):
    n = math.prod(a["output_size"])
    bounds(node, a["indices"], 0, n)


def nll_loss_static(node, a):
    if a["reduction"] not in (0, 1, 2):
        raise _bad(node, "reduction must be 0 (none), 1 (mean) or 2 (sum)")
    _check_index_dtype(node, a["target"], "target")


def nll_loss_runtime(node, a):
    x = a["self"]
    c = x.shape[0] if x.dim() == 1 else x.shape[1]
    bounds(node, a["target"], 0, c, sentinel=a["ignore_index"], what="target")


def take_runtime(node, a):
    n = a["self"].numel()
    bounds(node, a["index"], -n, n)


def take_static(node, a):
    _check_index_dtype(node, a["index"])


def _divisor(node, a):
    for k in ("other", "divisor"):
        if k in a:
            return a[k]
    raise _bad(node, "no divisor argument")


def _int_operand(v):
    return _is_t(v) or (isinstance(v, int) and not isinstance(v, bool))


def _wrap_int(v: int, dt) -> int:
    """A Python int converted to the integer dtype dt the way PyTorch does (two's complement)."""
    info = torch.iinfo(dt)
    span = info.max - info.min + 1
    return (v - info.min) % span + info.min


def _as_dtype(v, dt):
    if not _is_t(v):
        return _wrap_int(v, dt)
    return v if v.dtype == dt else v.to(dt)


def int_divisor_nonzero_runtime(node, a):
    x = a.get("self")
    d = _divisor(node, a)
    # self may be a wrapped Python number (V3 allows it for scalar promotion).
    if not _int_operand(x) or not _int_operand(d):
        return  # floating division is defined for zero divisors
    xd = x.dtype if _is_t(x) else torch.int64
    dd = d.dtype if _is_t(d) else torch.int64
    if xd not in INT_DTYPES or dd not in INT_DTYPES:
        return
    mode = a.get("rounding_mode")
    if node.op.name.startswith("aten.div.") and mode is None:
        return  # true division returns float
    if _is_t(d):
        if d.numel() and bool((d == 0).any()):
            raise ReflopError(cpb.ERROR_RUNTIME_CHECK, f"{node.op.name}: integer division by zero", R,
                              node.index, node.op.id)
    elif d == 0:
        raise ReflopError(cpb.ERROR_RUNTIME_CHECK, f"{node.op.name}: integer division by zero", R, node.index,
                          node.op.id)
    if mode == "trunc" and _trunc_div_overflows(x, d):
        raise ReflopError(cpb.ERROR_RUNTIME_CHECK, f"{node.op.name}: integer division overflows (the dtype's "
                          "minimum divided by -1)", R, node.index, node.op.id)


def _trunc_div_overflows(x, d) -> bool:
    """Whether trunc division would compute the int32 or int64 minimum / -1.

    The CPU kernel divides with a plain machine division, which raises SIGFPE on
    x86 for that overflow and kills the worker. The floor kernels, remainder and fmod
    special-case it, and CUDA wraps, so only CPU trunc division is checked."""
    tensors = [v for v in (x, d) if _is_t(v)]
    if any(t.device.type != "cpu" for t in tensors):
        return False
    dt = torch.result_type(x, d) if tensors else torch.int64
    if dt not in (torch.int32, torch.int64):
        return False  # int8 and int16 are divided as C ints, which cannot overflow
    mn = torch.iinfo(dt).min
    # A tensor operand computed in a wider dtype than its own never holds that minimum.
    if _is_t(x) and x.dtype != dt and x.dim() > 0:
        return False
    xc, dc = _as_dtype(x, dt), _as_dtype(d, dt)
    xm = xc == mn
    dm = dc == -1
    if not (bool(xm.any()) if _is_t(xm) else xm) or not (bool(dm.any()) if _is_t(dm) else dm):
        return False
    if _is_t(xm) and _is_t(dm):
        return bool((xm & dm).any())  # the operands broadcast; only a matching pair overflows
    return True


def shift_amount_runtime(node, a):
    x = a.get("self")
    s = a.get("other")
    dt = x.dtype if _is_t(x) else None
    if dt is None or dt not in INT_DTYPES or dt == torch.bool:
        return
    bits = torch.iinfo(dt).bits
    if _is_t(s):
        if s.numel():
            mn, mx = int(s.min()), int(s.max())
            if mn < 0 or mx >= bits:
                raise ReflopError(cpb.ERROR_RUNTIME_CHECK, f"{node.op.name}: shift amount outside [0, {bits})",
                                  R, node.index, node.op.id)
    elif isinstance(s, int) and not 0 <= s < bits:
        raise ReflopError(cpb.ERROR_RUNTIME_CHECK, f"{node.op.name}: shift amount outside [0, {bits})", R,
                          node.index, node.op.id)


def masked_scatter_runtime(node, a):
    self_, mask, src = a["self"], a["mask"], a["source"]
    # self and mask broadcast together (the meta kernel checked that they do).
    shape = torch.broadcast_shapes(self_.shape, mask.shape)
    need = int(mask.expand(shape).sum()) if mask.numel() else 0
    if src.numel() < need:
        raise ReflopError(cpb.ERROR_RUNTIME_CHECK,
                          f"{node.op.name}: source has {src.numel()} elements but the mask selects {need}", R,
                          node.index, node.op.id)


def multinomial_static(node, a):
    p = a["self"]
    if p.dim() not in (1, 2):
        raise _bad(node, "probabilities must be 1-D or 2-D")
    n = a["num_samples"]
    if n <= 0 or (not a["replacement"] and n > p.shape[-1]):
        raise _bad(node, "invalid num_samples")


def multinomial_runtime(node, a):
    p = a["self"]
    if p.numel() == 0:
        return
    # Bounds by one reduction (an infinity or NaN shows in them), not
    # full-size masks (ADR-189).
    lo, hi = torch.aminmax(p)
    # The row sums in p's dtype, as the kernel normalizes: finite entries
    # whose sum overflows make the CUDA kernel's device assert fire.
    s = p.sum(-1)
    ok = bool(torch.isfinite(lo) & torch.isfinite(hi) & (lo >= 0)) and bool(((s > 0) & torch.isfinite(s)).all())
    if not ok:
        raise ReflopError(cpb.ERROR_RUNTIME_CHECK, f"{node.op.name}: probabilities must be finite, non-negative "
                          "and not all zero", R, node.index, node.op.id)


def matrix_exp_runtime(node, a):
    # Scaling and squaring takes ceil(log2(||A||_1 / theta)) squarings: for
    # an infinite 1-norm the CUDA kernel's count saturates and its loop of
    # matmuls never ends (the CPU kernel returns at once). The 1-norm in
    # the input's dtype, as the kernel computes it: the largest column sum.
    x = a["self"]
    if x.numel() == 0:
        return
    # vector_norm fuses the abs into the reduction: its only temporary is
    # the column sums, within the output V5 already counts.
    if not bool(torch.isfinite(torch.linalg.vector_norm(x, 1, dim=-2).amax())):
        raise ReflopError(cpb.ERROR_RUNTIME_CHECK, f"{node.op.name}: the matrix's 1-norm is not finite (an "
                          "infinite or NaN entry, or columns whose sum overflows)", R, node.index, node.op.id)


def _reach(size, stride, offset) -> int:
    """Largest reachable element index, checked arithmetic."""
    if any(s < 0 for s in stride) or any(n < 0 for n in size) or offset < 0:
        raise ValueError("sizes, strides and offset must be non-negative")
    if len(size) != len(stride):
        raise ValueError("size and stride must have the same length")
    if any(n == 0 for n in size):
        return offset - 1
    top = offset
    for n, s in zip(size, stride):
        top += (n - 1) * s
        if top > (1 << 62):
            raise OverflowError("as_strided reaches beyond 2^62 elements")
    return top


def _storage_numel(t: torch.Tensor) -> int:
    return t.untyped_storage().nbytes() // t.element_size()


def as_strided_static(node, a):
    t = a["self"]
    off = a.get("storage_offset")
    try:
        top = _reach(a["size"], a["stride"], t.storage_offset() if off is None else off)
    except (ValueError, OverflowError) as e:
        raise _bad(node, str(e)) from None
    if top >= _storage_numel(t):
        raise _bad(node, "view reaches past the end of the input's storage")


def as_strided_runtime(node, a):
    t = a["self"]
    off = a.get("storage_offset")
    try:
        top = _reach(a["size"], a["stride"], t.storage_offset() if off is None else off)
    except (ValueError, OverflowError) as e:
        raise _oob(node, str(e)) from None
    # Checked against the server-side storage of the actual tensor, never a
    # client claim (§8.4).
    if top >= _storage_numel(t):
        raise _oob(node, "view reaches past the end of the input's storage")


def empty_strided_static(node, a):
    size, stride = a["size"], a["stride"]
    if len(size) != len(stride):
        raise _bad(node, "size and stride must have the same length")
    # A size of 0 counts as 1, as in the strides PyTorch gives an empty
    # tensor ((2, 0) is (1, 1)); other strides of an empty tensor stay
    # rejected, so every stride stays within V2's element bound.
    dims = sorted((s, max(n, 1)) for n, s in zip(size, stride) if max(n, 1) != 1)
    expect = 1
    for s, n in dims:
        if s != expect:
            raise _bad(node, "strides must describe a dense, non-overlapping layout")
        expect *= n


def to_copy_static(node, a):
    if a.get("layout") not in (None, torch.strided):
        raise _bad(node, "only strided layout")


def cdist_static(node, a):
    p = a.get("p")
    if isinstance(p, float) and (p < 0 or math.isnan(p)):
        raise _bad(node, "p must be non-negative")
    cm = a.get("compute_mode")
    if cm is not None and cm not in (0, 1, 2):
        raise _bad(node, "invalid compute_mode")


def reduction_static(node, a):
    r = a.get("reduction")
    if r is not None and r not in (0, 1, 2):
        raise _bad(node, "reduction must be 0, 1 or 2")


def bce_runtime(node, a):
    # The CUDA kernel asserts 0 <= x <= 1 for input and target on the
    # device: one value outside (or NaN) ends the CUDA context and the
    # session. The CPU kernel raises for the same values (ADR-043).
    for name in ("self", "target"):
        x = a[name]
        if x.numel() and not _in_unit(x):
            raise ReflopError(cpb.ERROR_RUNTIME_CHECK, f"{node.op.name}: every {name} value must be in [0, 1]", R,
                              node.index, node.op.id)


def _comparable(x):
    # float8 tensors have no comparison kernels.
    return x.float() if x.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) else x


def _in_unit(x) -> bool:
    """Every value of x is in [0, 1]. One reduction (aminmax), no full-size
    temporaries, which V5 would not count (ADR-189); a NaN makes the bounds
    NaN and fails."""
    lo, hi = torch.aminmax(_comparable(x))
    return bool((lo >= 0) & (hi <= 1))


def probability_runtime(node, a):
    # bernoulli draws with probabilities self (default) or p (Tensor). The
    # CUDA kernel asserts 0 <= p <= 1 on the device, which ends the CUDA
    # context; the CPU kernel raises after allocating. Neither reads p for an
    # empty self. V4 has refused complex p (prechecks._bernoulli).
    name = "p" if "p" in a else "self"
    p = a[name]
    if a["self"].numel() and p.numel() and not _in_unit(p):
        raise ReflopError(cpb.ERROR_RUNTIME_CHECK, f"{node.op.name}: every {name} value must be in [0, 1]", R,
                          node.index, node.op.id)


def normal_std_runtime(node, a):
    # CHECK_NORMAL_TENSOR_STD: std.min() >= 0. The CUDA kernels check it with
    # _assert_async, which ends the CUDA context. NaN fails it too.
    std = _comparable(a["std"])
    if std.numel() and not bool(std.amin() >= 0):  # NaN fails too
        raise ReflopError(cpb.ERROR_RUNTIME_CHECK, f"{node.op.name}: every std value must be >= 0", R,
                          node.index, node.op.id)


def grid_sampler_backward_runtime(node, a):
    # The CPU bilinear backward clips grid coordinates with maximum/minimum,
    # which keep NaN; on x86 NaN then converts to INT_MIN, and with border or
    # reflection padding (which skip the bounds mask) the kernel adds into
    # grad_input at that wrapped offset: an out-of-bounds write. Reflection
    # turns +-inf into NaN, so reflection checks the coordinates the kernel
    # reflects: a finite grid value can overflow to inf when scaled to the
    # input size. CUDA bounds-checks every write, so it is not checked there
    # (has_runtime). Nearest and bicubic clip NaN to 0 today; every
    # interpolation mode is checked so that does not have to hold.
    g = a["grid"]
    if g.device.type != "cpu" or a["padding_mode"] == 0 or not g.numel():
        return
    if a["padding_mode"] == 1:
        bad = not bool(torch.isfinite(g).all())
    else:
        # The kernel's unnormalize: x scales by the input's width, y by its
        # height. float16 and bfloat16 run it in the grid dtype, rounding the
        # scale and every step to that dtype, so it is mirrored step by step.
        h, w = a["input"].shape[-2:]
        bad = False
        for k, size in ((0, w), (1, h)):
            if g.dtype in (torch.float32, torch.float64):
                c = g[..., k] + 1
                u = c * ((size - 1) / 2) if a["align_corners"] else c * (size / 2) - 0.5
            else:
                c = g[..., k] + torch.ones((), dtype=g.dtype)
                n = size - 1 if a["align_corners"] else size
                u = c * (torch.tensor(n, dtype=g.dtype) / 2)
                if not a["align_corners"]:
                    u = u - torch.tensor(0.5, dtype=g.dtype)
            bad = bad or not bool(torch.isfinite(u).all())
    if bad:
        raise ReflopError(cpb.ERROR_RUNTIME_CHECK, f"{node.op.name}: the grid has NaN or infinite values (for "
                          "reflection, after scaling to the input size), which border and reflection padding "
                          "cannot sample", R, node.index, node.op.id)


def attention_static(node, a):
    p = a.get("dropout_p")
    if isinstance(p, float) and not 0.0 <= p < 1.0:
        raise _bad(node, "dropout_p must be in [0, 1)")


def int_mm_static(node, a):
    if a["self"].dtype != torch.int8 or a["mat2"].dtype != torch.int8:
        raise _bad(node, "_int_mm takes int8 matrices")


def linalg_static(node, a):
    for v in a.values():
        if _is_t(v) and v.dim() >= 2 and max(v.shape[-1], v.shape[-2]) > 32768:
            raise _bad(node, "matrix dimension exceeds 32768", code=cpb.ERROR_RESOURCE_LIMIT)


def lu_solve_static(node, a):
    linalg_static(node, a)
    lu, piv = a["LU"], a["pivots"]
    if _is_t(piv) and piv.dtype != torch.int32:
        raise _bad(node, f"pivots must be int32, got {piv.dtype}")
    if _is_t(lu) and _is_t(piv) and (lu.dim() < 2 or tuple(piv.shape) != tuple(lu.shape[:-1])):
        raise _bad(node, "pivots must have the shape LU.shape[:-1]")


def lu_solve_runtime(node, a):
    """Each pivot names the row that row i was swapped with: [1, n]. Only the
    CPU kernel checks them; both CUDA paths (cuBLAS getrsBatched and the
    triangular path through unpack_pivots) swap at whatever row a pivot names
    (ADR-178)."""
    bounds(node, a["pivots"], 1, a["LU"].shape[-2] + 1, what="pivots")


def scaled_mm_static(node, a):
    for k in ("scale_a", "scale_b"):
        s = a.get(k)
        if _is_t(s) and s.dtype != torch.float32:
            raise _bad(node, f"{k} must be float32")


def ctc_static(node, a):
    _check_index_dtype(node, a["targets"], "targets")
    lp = a["log_probs"]
    if lp.dim() != 3:
        raise _bad(node, "log_probs must be (T, N, C)")
    if not 0 <= a["blank"] < lp.shape[2]:
        raise _bad(node, "blank index out of range")
    if "log_alpha" in a:
        ctc_backward_static(node, a)


def ctc_backward_static(node, a):
    """_ctc_loss_backward's kernels do not check their inputs: a short
    log_alpha, grad or neg_log_likelihood is read out of bounds (a short
    log_alpha crashes the CPU kernel). Every shape must be exactly what the
    forward produces for these lengths."""
    lp, tg, il, tl = a["log_probs"], a["targets"], a["input_lengths"], a["target_lengths"]
    if lp.dim() != 3:
        raise _bad(node, "log_probs must be (T, N, C)")
    t, n, _ = lp.shape
    if lp.dtype not in (torch.float32, torch.float64):
        raise _bad(node, f"log_probs must be float32 or float64, got {lp.dtype}")
    if _is_t(il) or _is_t(tl):
        raise _bad(node, "the backward takes lengths as int lists")
    if len(il) != n or len(tl) != n:
        raise _bad(node, f"input_lengths and target_lengths must have {n} entries (the batch size)")
    if any(not 0 <= x <= t for x in il):
        raise _bad(node, "input_lengths out of range")
    if any(x < 0 for x in tl):
        raise _bad(node, "target_lengths out of range")
    if tg.dim() == 2:
        if tg.shape[0] != n or any(x > tg.shape[1] for x in tl):
            raise _bad(node, "targets must be (N, S) with every target_length <= S")
    elif tg.dim() == 1:
        if sum(tl) > tg.numel():
            raise _bad(node, "target_lengths add up to more than the targets")
    else:
        raise _bad(node, "targets must be 1-D or 2-D")
    s = 2 * max(tl, default=0) + 1
    for name, want in (("grad", (n,)), ("neg_log_likelihood", (n,)), ("log_alpha", (n, t, s))):
        x = a[name]
        if not _is_t(x) or x.dtype != lp.dtype or tuple(x.shape) != want:
            got = f"{x.dtype}{list(x.shape)}" if _is_t(x) else type(x).__name__
            raise _bad(node, f"{name} must be {lp.dtype}{list(want)}, got {got}")


def ctc_runtime(node, a):
    lp, tg = a["log_probs"], a["targets"]
    t_len, c = lp.shape[0], lp.shape[2]
    bounds(node, tg, 0, c, what="targets")
    il, tl = a["input_lengths"], a["target_lengths"]
    s = tg.shape[-1] if tg.dim() == 2 else tg.numel()
    if _is_t(il):
        bounds(node, il, 0, t_len + 1, what="input_lengths")
    elif any(not 0 <= x <= t_len for x in il):
        raise _oob(node, "input_lengths out of range")
    if _is_t(tl):
        bounds(node, tl, 0, s + 1, what="target_lengths")
    elif any(not 0 <= x <= s for x in tl):
        raise _oob(node, "target_lengths out of range")


def foreach_lengths_static(node, a):
    lens = {len(v) for v in a.values() if isinstance(v, list) and v and (_is_t(v[0]) or v[0] is None)}
    if len(lens) > 1:
        raise _bad(node, "tensor lists must have equal lengths")


def fused_optim_static(node, a):
    foreach_lengths_static(node, a)


SDPA_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def sdpa_static(node, a):
    """reflop.sdpa(_backward) (ADR-070): (B, H, L, E) queries, (B, H, S, E)
    keys and (B, H, S, Ev) values of one floating dtype, with no
    broadcasting; the backward's grad_out is (B, H, L, Ev). The worker picks
    the kernel, so these are the only shapes any of them sees."""
    q, k, v = a["query"], a["key"], a["value"]
    ts = [("query", q), ("key", k), ("value", v)]
    if "grad_out" in a:
        ts.insert(0, ("grad_out", a["grad_out"]))
    for n, t in ts:
        if not _is_t(t):
            raise _bad(node, f"{n} must be a tensor")
        if t.dim() != 4:
            raise _bad(node, f"{n} must have 4 dims (batch, heads, sequence, head dim), got {t.dim()}")
        if t.dtype not in SDPA_DTYPES:
            raise _bad(node, f"{n} must be float16, bfloat16, float32 or float64, got {t.dtype}")
        if t.dtype != q.dtype:
            raise _bad(node, f"{n} is {t.dtype}, query is {q.dtype}")
    b, h, l_, e = q.shape
    _, _, s, ev = v.shape
    if tuple(k.shape) != (b, h, s, e):
        raise _bad(node, f"key must be {[b, h, s, e]} for query {list(q.shape)} and value {list(v.shape)}, "
                         f"got {list(k.shape)}")
    if tuple(v.shape[:2]) != (b, h):
        raise _bad(node, f"value {list(v.shape)} must have the batch and heads of query {list(q.shape)}")
    if "grad_out" in a and tuple(a["grad_out"].shape) != (b, h, l_, ev):
        raise _bad(node, f"grad_out must be {[b, h, l_, ev]}, got {list(a['grad_out'].shape)}")


def _rnn_tensor(node, n, t, dtype, shape):
    if not _is_t(t):
        raise _bad(node, f"{n} must be a tensor")
    if t.dtype != dtype:
        raise _bad(node, f"{n} is {t.dtype}, input is {dtype}")
    if tuple(t.shape) != tuple(shape):
        raise _bad(node, f"{n} must be {list(shape)}, got {list(t.shape)}")


def rnn_sequence_static(node, a):
    """reflop.lstm, reflop.gru and their backwards (ADR-077): one (T, B, I)
    input with T, B, I, H >= 1 and T <= natives.MAX_STEPS, everything of the
    input's floating dtype and of exactly the shapes one layer of nn.LSTM or
    nn.GRU has. The worker's loop and the cell kernels read every argument
    with these shapes only."""
    from . import natives

    name = node.op.name
    lstm = name.startswith("reflop.lstm")
    x, hx = a["input"], a["hx"]
    if not _is_t(x) or x.dim() != 3:
        raise _bad(node, "input must be a 3-D tensor (sequence, batch, features)")
    if x.dtype not in natives.RNN_DTYPES:
        raise _bad(node, f"input must be float16, bfloat16, float32 or float64, got {x.dtype}")
    if not _is_t(hx) or hx.dim() != 2:
        raise _bad(node, "hx must be a 2-D tensor (batch, hidden)")
    T, B, i = x.shape
    H = hx.shape[1]
    if min(T, B, i, H) < 1:
        raise _bad(node, f"every dim must be at least 1: input {list(x.shape)}, hx {list(hx.shape)}")
    if T > natives.MAX_STEPS:
        raise _bad(node, f"{T} timesteps; the limit is {natives.MAX_STEPS}")
    G = (4 if lstm else 3) * H
    dt = x.dtype
    shapes = {"hx": (B, H), "w_ih": (G, i), "w_hh": (G, H)}
    if lstm:
        shapes["cx"] = (B, H)
    if name.endswith("_backward.default"):
        shapes.update(output=(T, B, H), workspace=(T, B, G if lstm else 5 * H))
        if lstm:
            shapes["cs"] = (T, B, H)
        optional = {"grad_output": (T, B, H), "grad_hy": (B, H)}
        if lstm:
            optional["grad_cy"] = (B, H)
    else:
        if (a["b_ih"] is None) != (a["b_hh"] is None):
            raise _bad(node, "b_ih and b_hh must both be given or both be None")
        optional = {"b_ih": (G,), "b_hh": (G,)}
    for n, shape in shapes.items():
        _rnn_tensor(node, n, a[n], dt, shape)
    for n, shape in optional.items():
        if a[n] is not None:
            _rnn_tensor(node, n, a[n], dt, shape)


def rnn_bidir_static(node, a):
    """reflop.lstm_bidir, reflop.gru_bidir and their backwards (GH#107): one
    bidirectional layer of nn.LSTM/GRU, its two directions with every shape
    fixed as for one layer (rnn_sequence_static), hx (and cx) (2, B, H), the
    weights in nn.Module order (w_ih, w_hh[, b_ih, b_hh] forward, then the
    same reversed), and the output and its gradient (T, B, 2H), the two
    directions side by side."""
    from . import natives

    name = node.op.name
    lstm = name.startswith("reflop.lstm")
    x, hx = a["input"], a["hx"]
    if not _is_t(x) or x.dim() != 3:
        raise _bad(node, "input must be a 3-D tensor (sequence, batch, features)")
    if x.dtype not in natives.RNN_DTYPES:
        raise _bad(node, f"input must be float16, bfloat16, float32 or float64, got {x.dtype}")
    if not _is_t(hx) or hx.dim() != 3:
        raise _bad(node, "hx must be a 3-D tensor (directions, batch, hidden)")
    T, B, i = x.shape
    D, _, H = hx.shape
    if D != 2:
        raise _bad(node, f"hx must hold 2 directions, got {D}")
    if min(T, B, i, H) < 1:
        raise _bad(node, f"every dim must be at least 1: input {list(x.shape)}, hx {list(hx.shape)}")
    if T > natives.MAX_STEPS:
        raise _bad(node, f"{T} timesteps; the limit is {natives.MAX_STEPS}")
    G = (4 if lstm else 3) * H
    dt = x.dtype
    _rnn_tensor(node, "hx", hx, dt, (2, B, H))
    if lstm:
        _rnn_tensor(node, "cx", a["cx"], dt, (2, B, H))
    bias = a["has_biases"]
    if not isinstance(bias, bool):
        raise _bad(node, "has_biases must be a constant bool")
    weights = a["weights"]
    per = 4 if bias else 2
    if not isinstance(weights, list) or len(weights) != 2 * per:
        raise _bad(node, f"weights must hold {2 * per} tensors for 2 directions, has_biases={bias}")
    for d, which in enumerate(("forward", "reverse")):
        w = weights[d * per:(d + 1) * per]
        _rnn_tensor(node, f"{which} w_ih", w[0], dt, (G, i))
        _rnn_tensor(node, f"{which} w_hh", w[1], dt, (G, H))
        if bias:
            _rnn_tensor(node, f"{which} b_ih", w[2], dt, (G,))
            _rnn_tensor(node, f"{which} b_hh", w[3], dt, (G,))
    if name.endswith("_backward.default"):
        shapes = {"output": (T, B, 2 * H), "workspace": (2, T, B, G if lstm else 5 * H)}
        if lstm:
            shapes["cs"] = (2, T, B, H)
        for n, shape in shapes.items():
            _rnn_tensor(node, n, a[n], dt, shape)
        optional = {"grad_output": (T, B, 2 * H), "grad_hy": (2, B, H)}
        if lstm:
            optional["grad_cy"] = (2, B, H)
        for n, shape in optional.items():
            if a[n] is not None:
                _rnn_tensor(node, n, a[n], dt, shape)


def rnn_stack_static(node, a):
    """reflop.lstm_stack, reflop.gru_stack and their backwards (ADR-078): a
    unidirectional nn.LSTM/GRU of L layers, 2 <= L <= natives.MAX_LAYERS,
    with every shape fixed as for one layer (rnn_sequence_static), the
    weights in nn.Module order (w_ih, w_hh[, b_ih, b_hh] per layer), and
    either no dropout masks or one bool (T, B, H) mask per gap between
    layers."""
    from . import natives

    name = node.op.name
    lstm = name.startswith("reflop.lstm")
    x, hx = a["input"], a["hx"]
    if not _is_t(x) or x.dim() != 3:
        raise _bad(node, "input must be a 3-D tensor (sequence, batch, features)")
    if x.dtype not in natives.RNN_DTYPES:
        raise _bad(node, f"input must be float16, bfloat16, float32 or float64, got {x.dtype}")
    if not _is_t(hx) or hx.dim() != 3:
        raise _bad(node, "hx must be a 3-D tensor (layers, batch, hidden)")
    T, B, i = x.shape
    L, _, H = hx.shape
    if not 2 <= L <= natives.MAX_LAYERS:
        raise _bad(node, f"{L} layers; a stack has 2 to {natives.MAX_LAYERS}")
    if min(T, B, i, H) < 1:
        raise _bad(node, f"every dim must be at least 1: input {list(x.shape)}, hx {list(hx.shape)}")
    if T > natives.MAX_STEPS:
        raise _bad(node, f"{T} timesteps; the limit is {natives.MAX_STEPS}")
    G = (4 if lstm else 3) * H
    dt = x.dtype
    _rnn_tensor(node, "hx", hx, dt, (L, B, H))
    if lstm:
        _rnn_tensor(node, "cx", a["cx"], dt, (L, B, H))
    bias = a["has_biases"]
    if not isinstance(bias, bool):
        raise _bad(node, "has_biases must be a constant bool")
    weights = a["weights"]
    per = 4 if bias else 2
    if not isinstance(weights, list) or len(weights) != L * per:
        raise _bad(node, f"weights must hold {L * per} tensors for {L} layers, has_biases={bias}")
    for k in range(L):
        w = weights[k * per:(k + 1) * per]
        _rnn_tensor(node, f"layer {k} w_ih", w[0], dt, (G, i if k == 0 else H))
        _rnn_tensor(node, f"layer {k} w_hh", w[1], dt, (G, H))
        if bias:
            _rnn_tensor(node, f"layer {k} b_ih", w[2], dt, (G,))
            _rnn_tensor(node, f"layer {k} b_hh", w[3], dt, (G,))
    masks = a["masks"]
    if not isinstance(masks, list) or len(masks) not in (0, L - 1):
        raise _bad(node, f"masks must be empty or hold {L - 1} tensors")
    for k, m in enumerate(masks):
        _rnn_tensor(node, f"mask {k}", m, torch.bool, (T, B, H))
    # dropout may be a runtime scalar, which V4 sees as a placeholder: the
    # loop checks it (natives._scale) before using it.
    if name.endswith("_backward.default"):
        shapes = {"output": (T, B, H), "ys": (L - 1, T, B, H), "workspace": (L, T, B, G if lstm else 5 * H)}
        if lstm:
            shapes["cs"] = (L, T, B, H)
        for n, shape in shapes.items():
            _rnn_tensor(node, n, a[n], dt, shape)
        optional = {"grad_output": (T, B, H), "grad_hy": (L, B, H)}
        if lstm:
            optional["grad_cy"] = (L, B, H)
        for n, shape in optional.items():
            if a[n] is not None:
                _rnn_tensor(node, n, a[n], dt, shape)


def dataset_gather_static(node, a):
    _check_index_dtype(node, a["indices"])
    if a["indices"].dim() != 1:
        raise _bad(node, "indices must be 1-D")


def dataset_gather_runtime(node, a):
    bounds(node, a["indices"], 0, a["dataset"].shape[0])


def bounds_check_runtime(node, a):
    bounds(node, a["index"], 0, a["size"], sentinel=a.get("sentinel"))


def alloc_static(node, a):
    # Output sizes are computed by meta inference and checked against the
    # protocol limits there and the rails in V5; nothing extra here.
    return


GUARD_MAX_BYTES = 4096  # a guard compares a small value the client read (ADR-124)


def guard_static(node, a):
    s, e = a["self"], a["expected"]
    if not (_is_t(s) and _is_t(e)):
        raise _bad(node, "both arguments must be tensors")
    if s.dtype != e.dtype or tuple(s.shape) != tuple(e.shape):
        raise _bad(node, f"expected value has {e.dtype} {tuple(e.shape)}, the guarded value {s.dtype} {tuple(s.shape)}")
    if s.numel() * s.element_size() > GUARD_MAX_BYTES:
        raise _bad(node, f"a guarded value may hold at most {GUARD_MAX_BYTES} bytes")


def guard_runtime(node, a):
    """Bitwise comparison, so NaN equals the same NaN and -0.0 differs from
    0.0: the guard holds exactly when the eager read would have seen the
    same bytes. One sync, like every check that reads a value."""
    s, e = a["self"], a["expected"]
    sb = s.reshape(-1).contiguous().view(torch.uint8)
    eb = e.to(s.device).reshape(-1).contiguous().view(torch.uint8)
    if not torch.equal(sb, eb):
        raise ReflopError(cpb.ERROR_GUARD_FAILED, f"{node.op.name}: the value differs from the recorded one", R,
                          node.index, node.op.id)


BINCOUNT_DTYPES = {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}
INT64_MAX = 2**63 - 1


def _bincount_input(node, x):
    if not _is_t(x) or x.dim() != 1:
        raise _bad(node, "self must be a 1-D tensor")
    if x.dtype not in BINCOUNT_DTYPES:
        raise _bad(node, f"self must be an integer tensor, got {x.dtype}")


def bincount_size_static(node, a):
    _bincount_input(node, a["self"])
    if a["minlength"] < 0:
        raise _bad(node, "minlength must be non-negative")


def bincount_size_runtime(node, a):
    # PyTorch's CPU kernel refuses a maximum of INT64_MAX (max + 1 overflows).
    bounds(node, a["self"], 0, INT64_MAX, what="value")


def bincount_static(node, a):
    x, w, size = a["self"], a["weights"], a["size"]
    _bincount_input(node, x)
    if size < 0:
        raise _bad(node, "size must be non-negative")
    if w is not None:
        if not _is_t(w) or w.dim() != 1 or w.shape[0] != x.shape[0]:
            raise _bad(node, "weights must be a 1-D tensor as long as self")
        if w.is_complex():
            raise _bad(node, "weights must be real")


def bincount_runtime(node, a):
    bounds(node, a["self"], 0, a["size"], what="value")


# histc bins an element x with L <= x <= R as (x - L) * bins / (R - L) in
# the input's dtype (on CUDA its accumulate type) and clamps only bin ==
# bins. The worker runs float16 and bfloat16 in float32 (execute._histc), so
# K below is float32 or float64. With L = K(min), R = K(max) and D = K(R - L)
# normal and D * bins finite, every rounding is monotonic and relative, so
# the quotient is at most K(bins * (1 + u)) <= bins + ulp(bins) < bins + 1
# while bins < 2**23 (float32) or 2**52 (float64): no element lands past the
# last bin (GH#240). PyTorch checks none of this; float16 and bfloat16 bins
# above 256 wrote past the histogram on the CPU.
HISTC_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
HISTC_MAX_BINS = {torch.float32: 1 << 20, torch.float64: 1 << 40}
_F32 = torch.finfo(torch.float32)
_F64 = torch.finfo(torch.float64)


def histc_kind(dtype):
    return torch.float64 if dtype == torch.float64 else torch.float32


def _fl32(x: float) -> float:
    try:
        return struct.unpack("f", struct.pack("f", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def histc_range(lo, hi, bins: int, kind) -> str | None:
    """Why histc over [lo, hi] with bins bins, computed in kind, could
    place an element outside the histogram, or None when it cannot."""
    cap = HISTC_MAX_BINS[kind]
    if not 1 <= bins <= cap:
        return f"bins must be in [1, {cap}], got {bins}"
    for v in (lo, hi):
        if isinstance(v, complex) or not isinstance(v, (int, float)):
            return f"min and max must be real numbers, got {type(v).__name__}"
    try:
        lo, hi = float(lo), float(hi)
    except OverflowError:
        return "the range is not finite"
    f, fi = (_fl32, _F32) if kind == torch.float32 else (float, _F64)
    left, right = f(lo), f(hi)
    if not (math.isfinite(left) and math.isfinite(right)):
        return f"the range [{lo}, {hi}] is not finite in {kind}"
    if not left < right:
        return f"max must be larger than min in {kind}, got [{lo}, {hi}]"
    # In double, the difference of two float32 values rounds to the float32 result.
    width = f(right - left)
    if not (math.isfinite(width) and width >= fi.smallest_normal and width * bins <= fi.max / 2):
        return f"the range [{lo}, {hi}] with {bins} bins cannot be binned exactly in {kind}"
    return None


def histc_static(node, a):
    x = a["self"]
    if not _is_t(x) or x.dtype not in HISTC_DTYPES:
        raise _bad(node, f"self must be a float16, bfloat16, float32 or float64 tensor, got "
                         f"{getattr(x, 'dtype', type(x).__name__)}")
    kind = histc_kind(x.dtype)
    lo, hi, bins = a["min"], a["max"], a["bins"]
    if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and lo == hi:
        # The range comes from the data, at E2 (execute._histc_range).
        lo, hi = 0.0, 1.0
    why = histc_range(lo, hi, bins, kind)
    if why is not None:
        raise _bad(node, why)


STATIC = {
    "dim_index": dim_index_static, "advanced_index": advanced_index_static, "embedding": embedding_static,
    "embedding_backward": embedding_backward_static, "embedding_bag": embedding_bag_static,
    "embedding_bag_backward": embedding_bag_backward_static, "pool_indices": pool_indices_static,
    "nll_loss": nll_loss_static, "take": take_static, "multinomial": multinomial_static,
    "as_strided": as_strided_static, "empty_strided": empty_strided_static, "to_copy": to_copy_static,
    "cdist": cdist_static, "reduction": reduction_static, "bce": reduction_static, "attention": attention_static,
    "int_mm": int_mm_static, "linalg": linalg_static, "matrix_exp": linalg_static, "lu_solve": lu_solve_static, "scaled_mm": scaled_mm_static,
    "ctc": ctc_static, "foreach_lengths": foreach_lengths_static,
    "fused_optim": fused_optim_static, "dataset_gather": dataset_gather_static, "alloc": alloc_static,
    "sdpa": sdpa_static, "rnn_sequence": rnn_sequence_static, "rnn_stack": rnn_stack_static,
    "rnn_bidir": rnn_bidir_static, "guard": guard_static, "bincount_size": bincount_size_static,
    "bincount": bincount_static, "histc": histc_static, "grid_sampler_backward": alloc_static,
}

RUNTIME = {
    "dim_index": dim_index_runtime, "advanced_index": advanced_index_runtime, "embedding": embedding_runtime,
    "embedding_backward": embedding_backward_runtime, "embedding_bag": embedding_bag_runtime,
    "embedding_bag_backward": embedding_bag_backward_runtime, "embedding_renorm": embedding_renorm_runtime,
    "pool_indices": pool_indices_runtime, "max_unpool": max_unpool_runtime, "nll_loss": nll_loss_runtime,
    "take": take_runtime, "int_divisor_nonzero": int_divisor_nonzero_runtime,
    "shift_amount": shift_amount_runtime, "masked_scatter": masked_scatter_runtime,
    "multinomial": multinomial_runtime, "as_strided": as_strided_runtime, "ctc": ctc_runtime,
    "dataset_gather": dataset_gather_runtime, "bounds_check": bounds_check_runtime, "bce": bce_runtime,
    "probability": probability_runtime, "normal_std": normal_std_runtime, "guard": guard_runtime,
    "bincount_size": bincount_size_runtime, "bincount": bincount_runtime,
    "grid_sampler_backward": grid_sampler_backward_runtime, "lu_solve": lu_solve_runtime,
    "matrix_exp": matrix_exp_runtime,
}

# Runtime validators that guard a CPU kernel only. A CUDA plan leaves them
# out (has_runtime), so the node stays a simple node and no CUDA graph is cut
# there (cudagraphs.cut_nodes).
CPU_ONLY = frozenset({"grid_sampler_backward"})

# Every validator named in the opset must exist: checked below at import, and
# by codegen/gen.py, which reads the keys of the two tables above.
KNOWN = set(STATIC) | set(RUNTIME)

# Static validators that read no scalar argument's value, only tensors and
# list lengths. When a node takes a scalar graph input, every other static
# validator and every precheck runs again at E2 with the bound value
# (meta.recheck_scalars), because V4 saw only a placeholder.
SCALAR_FREE = {"foreach_lengths", "fused_optim", "rnn_stack", "rnn_bidir"}


def _check_opset() -> None:
    from .ops_generated import OPS

    unknown = sorted({op.validator for op in OPS.values() if op.validator and op.validator not in KNOWN})
    if unknown:
        raise ImportError(f"the opset names validators that do not exist: {unknown}")


_check_opset()


DIM_ARGS = {"dim", "dim0", "dim1", "dim2", "start_dim", "end_dim", "dims", "source", "destination"}
# Ops whose dim may address one past the input's last dim (they add a dim).
DIM_PLUS_ONE = ("aten.unsqueeze", "aten.stack", "aten.unsqueeze_copy", "aten.diag_embed")
# Arguments named like dims that are not: tile's dims are repeat counts.
NOT_DIMS = {("aten.tile.default", "dims")}


def check_dims(node, args, kwargs) -> None:
    """V3 for every op: dim-like arguments must address a real dimension of
    the first tensor input (§9.2: "dim within rank"). For ops that take an
    input_sizes list, the dims address that input instead."""
    named = _named(node, args, kwargs)
    first = next((v for v in named.values() if isinstance(v, torch.Tensor)), None)
    if first is None:
        lst = next((v for v in named.values() if isinstance(v, list) and v and isinstance(v[0], torch.Tensor)), None)
        first = lst[0] if lst else None
        if lst and node.op.name == "aten.cat.default":
            # cat skips legacy empty tensors (shape [0]) when it checks shapes
            # and wraps dim, as PyTorch's cat meta does: take the rank from
            # the first other input (Hugging Face's KV cache starts as one).
            first = next((v for v in lst if isinstance(v, torch.Tensor) and tuple(v.shape) != (0,)), first)
    if first is None:
        return
    ndim = first.dim()
    sizes = named.get("input_sizes")
    if isinstance(sizes, list):
        # select_backward, diagonal_backward and slice_backward: grad_output
        # can have fewer dims than the input it is the gradient of. The meta
        # kernel (V4) still checks index, offset and shapes against
        # input_sizes before anything is allocated.
        ndim = len(sizes)
    rank = max(ndim, 1)
    if node.op.name.startswith(DIM_PLUS_ONE):
        rank += 1
    for spec in node.op.args:
        if spec.name not in DIM_ARGS or (node.op.name, spec.name) in NOT_DIMS:
            continue
        v = named.get(spec.name)
        vals = v if isinstance(v, list) else [v]
        for d in vals:
            if isinstance(d, int) and not isinstance(d, bool) and not -rank <= d < rank:
                raise invalid(f"{node.op.name}: {spec.name}={d} is out of range for a {ndim}-d input",
                              cpb.STAGE_V3_SCHEMA, node.index, node.op.id)


def _unknown(node, name):
    return ReflopError(cpb.ERROR_INTERNAL, f"{node.op.name}: unknown validator {name!r}", S, node.index,
                       node.op.id)


def check_static(node, args, kwargs) -> None:
    check_dims(node, args, kwargs)
    name = node.op.validator
    if name is None:
        return
    if name not in KNOWN:
        raise _unknown(node, name)
    f = STATIC.get(name)
    if f is not None:
        try:
            f(node, _named(node, args, kwargs))
        except ReflopError:
            raise
        # AttributeError: a Tensor argument may be a wrapped Python number
        # (V3 allows it for scalar promotion), which has no .dim() (GH#4).
        except (IndexError, ValueError, TypeError, KeyError, AttributeError) as e:
            raise invalid(f"{node.op.name}: {e}", S, node.index, node.op.id) from None


def check_runtime(node, args, kwargs) -> None:
    name = node.op.validator
    if name is None:
        return
    if name not in KNOWN:
        raise _unknown(node, name)
    f = RUNTIME.get(name)
    if f is not None:
        try:
            f(node, _named(node, args, kwargs))
        except ReflopError:
            raise
        except (IndexError, ValueError, TypeError, KeyError, AttributeError) as e:
            raise ReflopError(cpb.ERROR_RUNTIME_CHECK, f"{node.op.name}: {e}", R, node.index,
                              node.op.id) from None


def has_runtime(op, device=None) -> bool:
    if device is not None and device.type != "cpu" and op.validator in CPU_ONLY:
        return False
    return op.validator in RUNTIME
