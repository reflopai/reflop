# SPDX-License-Identifier: Apache-2.0
"""Kernels that read an argument as if it were contiguous get a contiguous
copy (execute.CONTIGUOUS, ADR-095), also where a graph passes them a view
expanded along its last dimension (BUGS #136).

Regression: the CUDA backward of embedding_bag in max mode read
maximum_indices past an expanded view and wrote the gradient at the rows
it found there: an illegal memory access, or a silent write out of bounds.
In mean and sum mode, _embedding_bag_dense_backward read offset2bag the
same way and indexed grad and bag_size with what it found (BUGS #154).
_embedding_bag_backward calls the dense kernel inside ATen, so the entry
for _embedding_bag_dense_backward did not cover it. On the CPU, median.dim
and nanmedian.dim over an expanded dimension, and the CPU flash-attention
backward's `out`, read past the view too, and returned the worker's heap
memory as values.

Each graph takes a larger input and views its first elements, so what lies
past the view is known: NaN, or values in range that give another result
(never a fault, which would end the test process's CUDA context).
"""

from __future__ import annotations

import pytest
import torch
from helpers import INTS, NONE, B, F, I, decode, graph, make_session, run, tin, tnode

F32, I64 = torch.float32, torch.int64


def _view(i, n, shape, expanded):
    """Nodes viewing the first n elements of input i as `shape`, expanded."""
    return [("aten.slice.Tensor", [tin(i), I(0), I(0), I(n), I(1)]),
            ("aten.view.default", [tnode(0), INTS(*shape)]),
            ("aten.expand.default", [tnode(1), INTS(*expanded), B(False)])]


def _out(r):
    return [decode(t) for t in r.returned]


@pytest.mark.parametrize("op", ["aten.median.dim", "aten.nanmedian.dim"])
def test_median_over_an_expanded_dim_reads_the_view(op):
    s = make_session("cpu")
    x = torch.full((12,), float("nan"))
    x[:3] = torch.tensor([3.0, 1.0, 2.0])
    if op == "aten.nanmedian.dim":
        x[3:] = 100.0  # nanmedian skips NaN: give it wrong numbers instead
    g = graph(s, [(F32, (12,))], _view(0, 3, (3, 1), (3, 4)) + [(op, [tnode(2), I(1), B(False)])],
              [(F32, (3,)), (I64, (3,))], outputs=[(3, 0), (3, 1)])
    values, _indices = _out(run(s, g, [x]))
    assert torch.equal(values, torch.tensor([3.0, 1.0, 2.0])), values


def test_cpu_flash_attention_backward_reads_out_as_a_view():
    s = make_session("cpu")
    torch.manual_seed(0)
    q, k, v = torch.randn(2, 3, 4, 8), torch.randn(2, 3, 6, 8), torch.randn(2, 3, 6, 8)
    A = torch.ops.aten
    o, lse = A._scaled_dot_product_flash_attention_for_cpu.default(q, k, v, 0.0, False)
    g_out = torch.randn_like(o)
    base = o[..., :1].contiguous()
    store = torch.full((o.numel(),), float("nan"))
    store[:base.numel()] = base.reshape(-1)
    want = A._scaled_dot_product_flash_attention_for_cpu_backward.default(
        g_out, q, k, v, base.expand(o.shape).contiguous(), lse, 0.0, False)
    nodes = _view(4, base.numel(), base.shape, o.shape) + [
        ("aten._scaled_dot_product_flash_attention_for_cpu_backward.default",
         [tin(0), tin(1), tin(2), tin(3), tnode(2), tin(5), F(0.0), B(False), NONE, NONE])]
    g = graph(s, [(F32, g_out.shape), (F32, q.shape), (F32, k.shape), (F32, v.shape), (F32, store.shape),
                  (F32, lse.shape)], nodes, [(F32, q.shape), (F32, k.shape), (F32, v.shape)],
              outputs=[(3, 0), (3, 1), (3, 2)])
    got = _out(run(s, g, [g_out, q, k, v, store, lse]))
    for w, x in zip(want, got, strict=True):
        assert not x.isnan().any()
        torch.testing.assert_close(x, w)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_embedding_bag_max_backward_reads_maximum_indices_as_a_view():
    s = make_session("cuda")
    grad = torch.ones(3, 4)
    indices, offsets = torch.tensor([1, 2, 4, 5, 4, 3]), torch.tensor([0, 2, 4])
    offset2bag, bag_size = torch.tensor([0, 0, 1, 1, 2, 2]), torch.tensor([2, 2, 2])
    store = torch.zeros(12, dtype=I64)  # row 0: in range, and another result than the view's
    store[:3] = torch.tensor([2, 5, 3])
    want = torch.zeros(6, 4)
    want[[2, 5, 3]] = 1.0
    nodes = _view(5, 3, (3, 1), (3, 4)) + [
        ("aten._embedding_bag_backward.default",
         [tin(0), tin(1), tin(2), tin(3), tin(4), tnode(2), I(6), B(False), I(2), B(False), NONE, I(-1)])]
    g = graph(s, [(F32, (3, 4)), (I64, (6,)), (I64, (3,)), (I64, (6,)), (I64, (3,)), (I64, (12,))], nodes,
              [(F32, (6, 4))], outputs=[(3, 0)])
    (got,) = _out(run(s, g, [grad, indices, offsets, offset2bag, bag_size, store]))
    assert torch.equal(got, want), got


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_embedding_bag_dense_backward_reads_offset2bag_as_a_view(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    s = make_session(device)
    grad = torch.arange(12, dtype=F32).reshape(3, 4)  # rows differ, so a wrong bag gives another result
    indices, bag_size, maxi = torch.tensor([1, 2, 4, 5, 4, 3]), torch.tensor([6, 2, 3]), torch.zeros(3, dtype=I64)
    store = torch.full((6,), 2, dtype=I64)  # past the view: bag 2, in range
    store[0] = 0
    want = torch.ops.aten._embedding_bag_dense_backward.default(
        grad, indices, torch.zeros(6, dtype=I64), bag_size, maxi, 6, False, 1, None, -1)
    nodes = _view(4, 1, (1,), (6,)) + [
        ("aten._embedding_bag_dense_backward.default",
         [tin(0), tin(1), tnode(2), tin(2), tin(3), I(6), B(False), I(1), NONE, I(-1)])]
    g = graph(s, [(F32, (3, 4)), (I64, (6,)), (I64, (3,)), (I64, (3,)), (I64, (6,))], nodes,
              [(F32, (6, 4))], outputs=[(3, 0)])
    (got,) = _out(run(s, g, [grad, indices, bag_size, maxi, store]))
    assert torch.equal(got, want), got
