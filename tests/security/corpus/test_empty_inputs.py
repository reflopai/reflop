# SPDX-License-Identifier: Apache-2.0
"""Kernels must not read outside an empty input (ADR-179).

`_pdist_forward` read size(0) * size(1) elements of an input with a later
dimension of 0, that is past an input with no elements at all. This sweep
gives every parity seed's tensor arguments, one at a time, each zero-size
variant of their shape (a 0 inserted at every position, or put in place of
each dimension), as an empty view at offset 256 of a 4,096-element storage
filled with a sentinel pattern. The call runs twice, with two patterns: any
difference in its outputs is a value the kernel read outside its empty
input."""

from __future__ import annotations

import collections

import pytest
import torch
from helpers import INTS, I, make_session, tin, tnode
from parity import SPEC, Call, Unencodable, encode, graph_of, infer_outputs, seeds
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker._pb import graph_pb2 as gpb
from reflop_worker.dtypes import TORCH_TO_PB
from reflop_worker.ops_generated import FLAG_RNG, FLAG_UNINIT
from test_corpus import ok_after

STORAGE, OFFSET = 4096, 256
# as_strided addresses its input's storage by design, and its runtime check
# keeps it inside that storage (ADR-126): reading the pattern is its job.
SKIP = {"aten.as_strided.default", "aten.as_strided_copy.default"}


def _shapes(shape):
    out = set()
    for i in range(len(shape) + 1):
        out.add(tuple(shape[:i]) + (0,) + tuple(shape[i:]))
    for i, n in enumerate(shape):
        if n:
            out.add(tuple(shape[:i]) + (0,) + tuple(shape[i + 1:]))
    return sorted(out)


def cases(seed: Call):
    """(call with the empty tensor in place, argument index)."""
    if seed.op in SKIP or SPEC[seed.op].flags & (FLAG_RNG | FLAG_UNINIT):
        return []
    out = []
    for k, v in enumerate(seed.args):
        if isinstance(v, torch.Tensor) and v.dtype in TORCH_TO_PB:
            for s in _shapes(list(v.shape)):
                args = list(seed.args)
                args[k] = torch.empty(s, dtype=v.dtype)
                out.append((Call(seed.op, args, f"arg {k} {list(v.shape)} -> {list(s)}"), k))
    return out


def _pattern(dt, b: bool) -> torch.Tensor:
    # The second pattern differs in offset and in spacing, so a kernel that
    # takes differences (pdist) sees it too.
    i = torch.arange(STORAGE, dtype=torch.float64)
    x = (i * 7 % 89) * 3 + 100 if b else i % 97 + 1
    if dt == torch.bool:
        return torch.full((STORAGE,), b)
    if dt.is_complex:
        return x.to(dt) * (1 + 1j)
    if not dt.is_floating_point:
        x = x % 120
    return x.to(dt)


def _graph(sess, call: Call, k: int, outs):
    inputs, nodes = encode(sess, call)
    t = call.args[k]
    j = next(i for i, x in enumerate(inputs) if x is t)
    inputs.append(_pattern(t.dtype, False))
    s = len(inputs) - 1
    pre = [gpb.Node(op_id=SPEC["aten.slice.Tensor"].id, args=[tin(s), I(0), I(OFFSET), I(OFFSET), I(1)]),
           gpb.Node(op_id=SPEC["aten.view.default"].id, args=[tnode(0), INTS(*t.shape)])]
    for a in nodes[-1].args:
        if a.WhichOneof("value") == "tensor" and a.tensor.WhichOneof("ref") == "graph_input" \
                and a.tensor.graph_input == j:
            a.CopyFrom(tnode(1))
    return graph_of(sess, inputs, pre + list(nodes), outs), inputs, s


def _run(sess, g, inputs, s, pattern):
    from helpers import call, tensor_binding

    r = call(sess, cpb.Envelope(request_id=1, register_graph=cpb.RegisterGraph(graph=g)))[0]
    if r.WhichOneof("body") != "graph_registered":
        return None
    ex = cpb.Execute(graph_hash=r.graph_registered.graph_hash)
    for i, x in enumerate(inputs):
        if isinstance(x, float):
            b = cpb.Binding()
            b.scalar.f = x
            ex.bindings.append(b)
        else:
            ex.bindings.append(tensor_binding(pattern if i == s else x))
    for _ in g.outputs:
        ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN))
    e = call(sess, cpb.Envelope(request_id=2, execute=ex))[0]
    if e.WhichOneof("body") != "execute_result":
        return None
    return [bytes(t.data) for t in e.execute_result.returned]


def decide(sess, call: Call, k: int) -> str | None:
    outs, err = infer_outputs(sess, call)
    if err is not None or not outs or any(dt not in TORCH_TO_PB for dt, _ in outs):
        return None
    try:
        g, inputs, s = _graph(sess, call, k, outs)
    except (Unencodable, StopIteration):
        return None
    dt = call.args[k].dtype
    a = _run(sess, g, inputs, s, _pattern(dt, False))
    b = _run(sess, g, inputs, s, _pattern(dt, True))
    if a is None or b is None:
        return None
    return "outputs depend on memory outside the empty input" if a != b else None


def _by_op(cuda):
    out = collections.defaultdict(list)
    for seed in seeds(refused=False, cuda=cuda):
        for c, k in cases(seed):
            out[c.op].append((c, k))
    return out


BY_OP = _by_op(torch.cuda.is_available())


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def sess(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    return make_session(request.param)


def test_sweep_covers_pdist():
    assert "aten._pdist_forward.default" in BY_OP
    assert len(BY_OP) >= 400, len(BY_OP)


@pytest.mark.parametrize("op", sorted(BY_OP))
def test_no_read_outside_an_empty_input(sess, op):
    bad = [f"{c.label}: {why}" for c, k in BY_OP[op] if (why := decide(sess, c, k))]
    assert not bad, f"{len(bad)} of {len(BY_OP[op])} cases:\n" + "\n".join(bad[:10])
    ok_after(sess)
