# SPDX-License-Identifier: Apache-2.0
"""Out-of-range values in every integer tensor argument (ADR-178).

The parity mutations (parity.py) redraw an integer tensor inside its seed's
own range, so they never send an index past its bound. Here every parity
seed with an integer tensor argument, flagged IDX or not, gets that tensor
(whole, its first element, or its last) set to the dtype's limits, the
int32 edges, -1, the operands' size and a little past it. The worker must
refuse the call before the kernel runs, or PyTorch's CPU kernel must accept
it too: a CUDA kernel trusts its indices more than the CPU kernel does, so a
call the worker runs that the CPU kernel refuses is one the worker should
have checked. On CUDA the values must also match the CPU kernel's.

A CUDA kernel that reads or writes out of bounds without a device fault is
seen here only when its values differ from the CPU kernel's; one that faults
ends the CUDA context, which ok_after then reports."""

from __future__ import annotations

import collections
import re

import pytest
import torch
from helpers import make_session
from parity import (
    BEFORE_KERNEL,
    MAX_NATIVE_NUMEL,
    NATIVE_REJECTS,
    SPEC,
    TOO_BIG,
    Call,
    _extent,
    infer_outputs,
    native,
    seeds,
    worker,
)
from reflop_worker import validators
from reflop_worker.dtypes import TORCH_TO_PB
from reflop_worker.ops_generated import FLAG_BANNED, FLAG_CLIENT, FLAG_IDX, FLAG_RNG, FLAG_UNINIT, OPS
from test_corpus import ok_after

INTS = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)

# Calls the worker runs on purpose although the CPU kernel refuses them,
# by op and the label of the value: the CUDA kernel takes them safely.
ALLOWED_RUN = {
    # maximum_indices of an empty bag is -1; the CUDA max backward skips
    # negative indices, the CPU kernel refuses them
    # (validators.embedding_bag_backward_runtime allows -1).
    "aten._embedding_bag_backward.default": ("maximum_indices",),
    "aten._embedding_bag_dense_backward.default": ("maximum_indices",),
}

# Ops whose CUDA values may differ from the CPU kernel's for in-range
# indices. max_unpool with repeated indices races (the result depends on
# which write lands last). The CUDA pooling backward gathers per window where
# the CPU one scatters, so with every index equal the float sums are ordered
# differently. _embedding_bag's auxiliary outputs (offset2bag, bag_size,
# max_indices) are laid out differently by the CPU and CUDA kernels; an
# offset equal to the number of indices (an empty last bag) shows it.
RACY = {"aten.max_unpool2d.default", "aten.max_unpool3d.default", "aten.max_pool2d_with_indices_backward.default",
        "aten.adaptive_max_pool3d_backward.default", "aten._embedding_bag.default"}


def _values(dt: torch.dtype, size: int) -> list[int]:
    info = torch.iinfo(dt)
    vals = {info.min, info.max, -1, -2, (1 << 31) - 1, 1 << 31, -(1 << 31), -(1 << 31) - 1, 1 << 32, 1 << 62,
            size, size + 1, -size - 1, 2 * size}
    return sorted(v for v in vals if info.min <= v <= info.max)


def _variants(t: torch.Tensor, size: int):
    for v in _values(t.dtype, size):
        yield torch.full_like(t, v), f"all={v}"
        for where, i in (("first", 0), ("last", -1)):
            u = t.clone()
            u.view(-1)[i] = v
            yield u, f"{where}={v}"


def _size(call: Call) -> int:
    ts = [t for a in call.args for t in (a if isinstance(a, list) else [a]) if isinstance(t, torch.Tensor)]
    return max((max(t.shape, default=1) for t in ts), default=1)


def cases(seed: Call) -> list[Call]:
    size, out = _size(seed), []
    spec = SPEC[seed.op]
    for k, (sa, v) in enumerate(zip(spec.args, seed.args)):
        items = [(None, v)] if isinstance(v, torch.Tensor) else list(enumerate(v)) if isinstance(v, list) else []
        for i, t in items:
            if not isinstance(t, torch.Tensor) or t.dtype not in INTS or not t.numel():
                continue
            name = sa.name if i is None else f"{sa.name}[{i}]"
            for u, label in _variants(t, size):
                args = list(seed.args)
                args[k] = u if i is None else v[:i] + [u] + v[i + 1:]
                out.append(Call(seed.op, args, f"{name} {label}"))
    return out


def decide(sess, call: Call, device: str) -> str | None:
    """None when the worker refuses the call before a kernel runs, runs it
    and PyTorch's CPU kernel accepts it with the same values, or fails it in
    PyTorch's own check on a call the CPU kernel also refuses; else why."""
    outs, err = infer_outputs(sess, call)
    if err is not None or not outs:
        return None
    if any(dt not in TORCH_TO_PB for dt, _ in outs) or any(_extent(s) > MAX_NATIVE_NUMEL for _, s in outs):
        return None
    kind, got = worker(sess, call, outs)
    if kind == "failed" and got.stage in BEFORE_KERNEL:
        return None
    want = native(call, "cpu")
    if want is TOO_BIG:
        return None
    if want is NATIVE_REJECTS:
        # A failure after validation here is PyTorch's own host-side check
        # (searchsorted's sorter, embedding_bag's indices), which raises
        # before its kernel reads anything.
        if kind == "ran" and not any(call.label.startswith(p) for p in ALLOWED_RUN.get(call.op, ())):
            return "the worker ran a call PyTorch's CPU kernel refuses"
        return None
    if kind == "failed":
        return f"PyTorch's CPU kernel accepts it; the worker failed after validation: {got.message[:200]}"
    if device == "cpu" or call.op in RACY or SPEC[call.op].flags & (FLAG_RNG | FLAG_UNINIT):
        return None
    for w, g in zip(want, got, strict=True):
        if w.dtype.is_floating_point or w.dtype.is_complex:
            if not torch.allclose(g.to(w.dtype), w, rtol=1e-3, atol=1e-4, equal_nan=True):
                return "values differ from the CPU kernel's"
        elif not torch.equal(g, w):
            return "values differ from the CPU kernel's"
    return None


def _by_op(cuda: bool):
    out = collections.defaultdict(list)
    for s in seeds(refused=False, cuda=cuda):
        for c in cases(s):
            out[c.op].append(c)
    return out


BY_OP = _by_op(torch.cuda.is_available())


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    return request.param


@pytest.fixture(scope="module")
def sess(device):
    return make_session(device)


# Ops that take an integer tensor (in a parity seed, or by an argument name
# that reads like an index) and have no runtime validator. Each was reviewed:
# its integer inputs are data the kernel computes with, not positions it
# reads or writes at, or PyTorch checks them before the kernel on every
# device. An op that newly takes an integer tensor without a runtime check
# fails test_integer_inputs_reviewed until it is added here with a reason,
# or given a validator.
_DATA = "integer values are data, not positions"
_TARGET = "target is a floating-point operand"
REVIEWED = {
    **dict.fromkeys(["aten.bitwise_and.Scalar", "aten.bitwise_and.Tensor", "aten.bitwise_or.Scalar",
                     "aten.bitwise_or.Tensor", "aten.bitwise_xor.Scalar", "aten.bitwise_xor.Tensor",
                     "aten.clamp_min.default", "aten.div.Tensor", "aten.eq.Scalar", "aten.gt.Scalar",
                     "aten.ne.Scalar", "aten.sub.Scalar", "aten.fill.Scalar", "aten.full_like.default",
                     "aten.select.int", "aten.slice.Tensor", "aten.view.default", "aten._int_mm.default"], _DATA),
    "reflop.amp_update_scale.default": "growth_tracker is a step counter",
    "aten.searchsorted.Tensor": "PyTorch checks sorter's range on the host before the kernel, on CPU and CUDA",
    **dict.fromkeys(["aten.binary_cross_entropy_backward.default", "aten.binary_cross_entropy_with_logits.default",
                     "aten.huber_loss.default", "aten.huber_loss_backward.default", "aten.mse_loss.default",
                     "aten.mse_loss_backward.default", "aten.smooth_l1_loss.default",
                     "aten.smooth_l1_loss_backward.default", "aten.soft_margin_loss.default",
                     "aten.soft_margin_loss_backward.default"], _TARGET),
}
INDEX_NAME = re.compile(r"(^|_)(index|indices|idx|pivots|sorter|offsets?|offset2bag|targets?|lengths|bag_size|"
                        r"perm|permutation|labels?|tracker|counts?|repeats|batch_sizes|crow|col|row|ccol)($|_)")


def test_integer_inputs_reviewed():
    unchecked = {op for op in BY_OP if not validators.has_runtime(SPEC[op])}
    for o in OPS.values():
        if o.flags & (FLAG_CLIENT | FLAG_BANNED) or validators.has_runtime(o):
            continue
        if any(a.type.rstrip("?").startswith("Tensor") and INDEX_NAME.search(a.name) for a in o.args):
            unchecked.add(o.name)
    assert not unchecked - set(REVIEWED), "integer tensor inputs with no runtime check; give the op a " \
        f"validator or review it into REVIEWED: {sorted(unchecked - set(REVIEWED))}"
    assert set(REVIEWED) <= set(SPEC), sorted(set(REVIEWED) - set(SPEC))
    # Every op flagged IDX checks its indices when it runs, on every device.
    idx = [o.name for o in OPS.values() if o.flags & FLAG_IDX and not o.flags & FLAG_CLIENT]
    assert all(validators.RUNTIME.get(SPEC[n].validator) for n in idx), \
        [n for n in idx if not validators.RUNTIME.get(SPEC[n].validator)]


def test_every_integer_tensor_op_has_cases():
    # lu_solve's pivots are the case this test was written for.
    assert "aten.linalg_lu_solve.default" in BY_OP
    assert len(BY_OP) >= 40, sorted(BY_OP)


@pytest.mark.parametrize("op", sorted(BY_OP))
def test_out_of_range_integers(sess, device, op):
    bad = []
    for c in BY_OP[op]:
        why = decide(sess, c, device)
        if why:
            bad.append(f"{c.label}: {why}")
    assert not bad, f"{len(bad)} of {len(BY_OP[op])} cases:\n" + "\n".join(bad[:10])
    ok_after(sess)


def test_a_bool_is_measured_as_true_or_false():
    # Whatever byte stands for True: measure() reads the bytes.
    for raw, want in (([0, 255], (0, 1)), ([255, 2], (1, 1)), ([0, 0], (0, 0)), ([1, 0, 1], (0, 1))):
        assert validators.measure(torch.frombuffer(bytearray(raw), dtype=torch.bool)) == want, raw
