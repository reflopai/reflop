# SPDX-License-Identifier: Apache-2.0
"""Every kernel gives the same result for a strided argument as for the same
values passed contiguous.

Some kernels read an argument as if it were contiguous, so an expanded or
sliced view paired the wrong elements and gave wrong results (ADR-095).
The worker passes those arguments contiguous (execute.PRE). This
test runs each seed once per tensor argument, with that argument as a
slice view (other elements set to garbage) and as an expand view, and
compares with the contiguous call, both with the PRE and POST hooks the
worker runs; a slice view's other elements must stay untouched. A new op
or a PyTorch upgrade that reads an argument this way fails here."""

from __future__ import annotations

import types

import pytest
import torch
from parity import _kw, native_args, seeds
from reflop_worker import execute, natives
from reflop_worker.ops_generated import OPS
from torch.utils._pytree import tree_flatten

BY_NAME = {o.name: o for o in OPS.values()}

# Ops whose result depends on the layout by definition, reviewed one by one.
LAYOUT_DEPENDENT = {
    "aten.as_strided.default": "reads the storage at explicit strides",
    "aten.as_strided_scatter.default": "writes the storage at explicit strides",
    "aten.new_empty_strided.default": "uninitialized",
    "aten.new_empty.default": "uninitialized",
    "aten.empty_like.default": "uninitialized",
    "aten.native_dropout.default": "CUDA draws random numbers in memory order",
    "aten._linalg_det.default": "factors A^T for a strided A: the same det, another LU",
    "aten._linalg_slogdet.default": "factors A^T for a strided A: the same det, another LU",
}

# Kernels that scatter through an index argument in parallel: an expanded
# index repeats indices, and which write wins is a race. The index's expand
# views are not compared; the slice view, whose other elements are out-of-range
# garbage, still catches a kernel that reads past the view.
RACY_WITH_REPEATS = {"aten.max_unpool2d.default", "aten.max_unpool3d.default",
                     "aten.adaptive_max_pool3d_backward.default"}


def _garbage(t):
    if t.dtype == torch.bool:
        return True
    if t.dtype.is_floating_point or t.dtype.is_complex:
        return float("nan")
    return {torch.int64: 2**40, torch.int32: 2**30}.get(t.dtype, 1)


def _other(t):
    """A value t does not hold, in range for an index or a size: 0, 1, ...;
    NaN for floats."""
    if t.dtype == torch.bool:
        return not bool(t.reshape(-1)[0]) if t.numel() else True
    if t.dtype.is_floating_point or t.dtype.is_complex:
        return float("nan")
    held = set(t.reshape(-1).tolist())
    return next(v for v in range(len(held) + 1) if v not in held)


def _views(t):
    """(the values passed contiguous, the strided view, the storage the view
    is part of, and the view's index into that storage)."""
    d = next(i for i, s in enumerate(t.shape) if s > 1)
    sl = [slice(None)] * t.dim()
    sl[d] = slice(0, None, 2)
    shape = list(t.shape)
    shape[d] *= 2
    big = torch.full(shape, _garbage(t), dtype=t.dtype, device=t.device)
    big[tuple(sl)] = t
    yield "slice", t, big[tuple(sl)], big, tuple(sl)
    # An expand along each dimension: kernels that handle a stride-0 first
    # dimension can still read a stride-0 last one as contiguous (BUGS #136).
    # The view's storage goes on with other values, in range, so such a read
    # gives a different result and does not fault the device; a storage of
    # exactly the view's elements let it land on stale copies of the same
    # values.
    for e in (i for i, s in enumerate(t.shape) if s > 1):
        sl = [slice(None)] * t.dim()
        sl[e] = slice(0, 1)
        base = t[tuple(sl)].contiguous()
        store = torch.full((t.numel(),), _other(base), dtype=t.dtype, device=t.device)
        store[:base.numel()] = base.reshape(-1)
        view = store[:base.numel()].view(base.shape).expand(t.shape)
        yield f"expand dim {e}", base.expand(t.shape).contiguous(), view, store, (slice(0, base.numel()),)


def _arg_views(c, k, t):
    """_views, keeping a seed's transposed argument column-major: the
    kernel refuses a row-major mat2 for _scaled_mm, so only views in its
    own layout (a padded leading dimension) reach the kernel."""
    if k != c.transposed:
        yield from _views(t)
        return
    for how, contig, view, storage, index in _views(t.transpose(0, -1)):
        yield how, contig.transpose(0, -1), view.transpose(0, -1), storage, index


def _call(c, vals, dev):
    op = BY_NAME[c.op]
    pos, kw = _kw(c, vals)
    pre = execute.PRE.get(c.op)
    if pre is not None:
        pre(types.SimpleNamespace(op=op), pos, kw, dev.type == "cuda")
    torch.manual_seed(0)
    out = natives.call(c.op, pos, kw, dev) if natives.is_native(op) else op.fn(*pos, **kw)
    flat = [x for x in tree_flatten(out)[0] if isinstance(x, torch.Tensor)]
    post = execute.POST.get(c.op)
    if post is not None:
        post(types.SimpleNamespace(op=op), pos, kw, flat)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return [x.detach().clone() for x in flat]


def _same(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.is_complex():
        return torch.allclose(a, b, rtol=1e-4, atol=1e-5, equal_nan=True)
    if a.dtype.is_floating_point:
        return torch.allclose(a.double(), b.double(), rtol=1e-4, atol=1e-5, equal_nan=True)
    return torch.equal(a, b)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_strided_arguments_read_only_their_elements(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    dev = torch.device(device)
    differ = []
    for c in seeds(refused=False, cuda=device == "cuda"):
        if c.op in LAYOUT_DEPENDENT:
            continue
        for k, t in enumerate(c.args):
            if not isinstance(t, torch.Tensor) or t.numel() == 0 or all(s <= 1 for s in t.shape):
                continue
            for how, contig, view, storage, index in _arg_views(c, k, native_args(c, dev)[k]):
                a = native_args(c, dev)
                a[k] = contig
                try:
                    want = _call(c, a, dev)
                    again = _call(c, [x.clone() if isinstance(x, torch.Tensor) else x for x in a], dev)
                except Exception:  # noqa: BLE001 - PyTorch refuses the seed's values here: nothing to compare
                    continue
                # Repeated indices (an expanded index tensor) make scatter-like
                # kernels race: the contiguous call differs from itself.
                repeats = how.startswith("expand") and not t.dtype.is_floating_point
                racy = (repeats and c.op in RACY_WITH_REPEATS) or len(again) != len(want) or not all(_same(x, y) for x, y in zip(again, want))
                before = storage.clone()
                b = native_args(c, dev)
                b[k] = view
                try:
                    got = _call(c, b, dev)
                except torch.AcceleratorError:
                    raise
                except Exception:  # noqa: BLE001 - refusing a strided argument is safe
                    continue
                if not racy and (len(got) != len(want) or not all(_same(x, y) for x, y in zip(got, want))):
                    differ.append(f"{c.op} ({c.label}) argument {k}, {how}: another result")
                if index is not None:
                    after = storage.clone()
                    after[index] = before[index]
                    if not _same(after, before):
                        differ.append(f"{c.op} ({c.label}) argument {k}, {how}: wrote outside the view")
    assert not differ, differ


def _meta(x):
    if isinstance(x, torch.Tensor):
        return torch.empty_strided(x.shape, x.stride(), dtype=x.dtype, device="meta")
    if isinstance(x, list):
        return [_meta(y) for y in x]
    return torch.device("meta") if isinstance(x, torch.device) else x


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_strided_arguments_give_the_layout_v4_infers(device):
    # V4 infers each output's strides from the meta kernel and outmeta.py.
    # Where the kernel returns other strides, the executor copies into the
    # inferred ones if they are dense, and refuses the node otherwise.
    # uniform and native_dropout kept an expanded or sliced input's strides
    # on meta, so the node was refused (found by the graph fuzzer).
    from reflop_worker import outmeta
    from reflop_worker.execute import _dense

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    dev = torch.device(device)
    differ = []
    for c in seeds(refused=False, cuda=device == "cuda"):
        op = BY_NAME[c.op]
        if natives.is_native(op) or any(r.alias_info is not None for r in op.fn._schema.returns):
            continue
        for k, t in enumerate(c.args):
            if not isinstance(t, torch.Tensor) or t.numel() == 0 or all(s <= 1 for s in t.shape):
                continue
            for how, _, view, _, _ in _arg_views(c, k, native_args(c, dev)[k]):
                a = native_args(c, dev)
                a[k] = view
                try:
                    pos, kw = _kw(c, a)
                    pre = execute.PRE.get(c.op)
                    if pre is not None:
                        pre(types.SimpleNamespace(op=op), pos, kw, device == "cuda")
                    torch.manual_seed(0)
                    got = [x for x in tree_flatten(op.fn(*pos, **kw))[0] if isinstance(x, torch.Tensor)]
                    mpos, mkw = _kw(c, [_meta(x) for x in a])
                    m = outmeta.fixup(c.op, op.fn(*mpos, **mkw), {s.name: x for s, x in zip(op.args, a)},
                                      torch.cuda.get_device_capability() if device == "cuda" else None)
                except Exception:  # noqa: BLE001 - refused on the device or on meta: nothing to compare
                    continue
                m = [x for x in tree_flatten(m)[0] if isinstance(x, torch.Tensor)]
                for i, (x, y) in enumerate(zip(got, m)):
                    if x.numel() == 0 or x.shape != y.shape or _dense(y):
                        continue
                    if any(p != q for n, p, q in zip(x.shape, x.stride(), y.stride()) if n != 1):
                        differ.append(f"{c.op} ({c.label}) argument {k}, {how}: output {i} has strides "
                                      f"{tuple(x.stride())}, V4 infers {tuple(y.stride())}")
    assert not differ, differ


def test_scaled_mm_gets_compact_arguments():
    # The FP8 kernels on L4 and H100 read a sliced self and a sliced or
    # expanded bias as compact, past an expanded bias's storage (BUGS #152);
    # the RTX 5070 refuses or handles them, so the test above misses it
    # there. The layouts the kernel gets do not depend on the GPU.
    op = BY_NAME["aten._scaled_mm.default"]
    x = torch.ones(16, 64)[:, :32]
    w = torch.ones(64, 48).t()[:, :32].t()      # column-major, leading dimension 64
    w_compact = torch.ones(48, 32).t()
    sa, sb = torch.ones(32, 1)[::2], torch.ones(1, 1).expand(1, 48)
    bias = torch.ones(1).expand(48)
    for mat2 in (w, w_compact):
        pos = [x, mat2, sa, sb, bias, None, torch.bfloat16, True]
        execute.PRE[op.name](types.SimpleNamespace(op=op), pos, {}, True)
        assert all(t.is_contiguous() for t in (pos[0], *pos[2:5]))
        assert pos[1].stride() == (1, 32) and torch.equal(pos[1], mat2)
    assert pos[1] is w_compact  # already compact: not copied
