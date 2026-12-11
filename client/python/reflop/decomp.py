# SPDX-License-Identifier: Apache-2.0
"""reflop's own decompositions (PLAN.md §11.2 step 2), tried before
PyTorch's table. They express ops that PyTorch only implements as fused
device kernels in terms of opset operators, keeping each op's exact output
layout so autograd formulas that consume them still work."""

from __future__ import annotations

import torch

aten = torch.ops.aten


def _thnn_fused_lstm_cell(input_gates, hidden_gates, cx, input_bias=None, hidden_bias=None):
    # Same math and workspace layout as aten/src/ATen/native/cuda/RNN.cu.
    gates = input_gates + hidden_gates
    if input_bias is not None:
        gates = gates + input_bias + hidden_bias
    i, f, g, o = gates.chunk(4, 1)
    i, f, g, o = i.sigmoid(), f.sigmoid(), g.tanh(), o.sigmoid()
    cy = f * cx + i * g
    hy = o * cy.tanh()
    return hy, cy, torch.cat([i, f, g, o], 1)


def _thnn_fused_lstm_cell_backward_impl(grad_hy, grad_cy, cx, cy, workspace, has_bias):
    i, f, g, o = workspace.chunk(4, 1)
    tcy = cy.tanh()
    gcy = torch.zeros_like(cy) if grad_cy is None else grad_cy
    if grad_hy is not None:
        gcy = gcy + grad_hy * o * (1 - tcy * tcy)
        go = grad_hy * tcy * o * (1 - o)
    else:
        go = torch.zeros_like(o)
    gi = gcy * g * i * (1 - i)
    gf = gcy * cx * f * (1 - f)
    gg = gcy * i * (1 - g * g)
    grad_gates = torch.cat([gi, gf, gg, go], 1)
    grad_cx = gcy * f
    grad_bias = grad_gates.sum(0) if has_bias else None
    return grad_gates, grad_cx, grad_bias


def _thnn_fused_gru_cell(input_gates, hidden_gates, hx, input_bias=None, hidden_bias=None):
    if input_bias is not None:
        input_gates = input_gates + input_bias
        hidden_gates = hidden_gates + hidden_bias
    ir, iz, inn = input_gates.chunk(3, 1)
    hr, hz, hn = hidden_gates.chunk(3, 1)
    r = (ir + hr).sigmoid()
    z = (iz + hz).sigmoid()
    n = (inn + r * hn).tanh()
    hy = n + z * (hx - n)
    return hy, torch.cat([r, z, n, hx, hn], 1)


def _thnn_fused_gru_cell_backward(grad_hy, workspace, has_bias):
    r, z, n, hx, hn = workspace.chunk(5, 1)
    ghx = grad_hy * z
    gn = grad_hy * (1 - z)
    gz = grad_hy * (hx - n)
    gin = gn * (1 - n * n)
    ghn = gin * r
    gr = gin * hn
    gir = gr * r * (1 - r)
    giz = gz * z * (1 - z)
    grad_input_gates = torch.cat([gir, giz, gin], 1)
    grad_hidden_gates = torch.cat([gir, giz, ghn], 1)
    gib = grad_input_gates.sum(0) if has_bias else None
    ghb = grad_hidden_gates.sum(0) if has_bias else None
    return grad_input_gates, grad_hidden_gates, ghx, gib, ghb


def _conj_physical(x):
    # torch.conj_physical calls this, and it is not in the opset. A conj()
    # view on the reflop device is already materialized (tensor._view_step);
    # the clone gives the result storage of its own, as _conj_physical does.
    return aten.clone.default(aten._conj.default(x))


def _bool_reduce(name, op):
    def f(x):
        # torch.distributions validates every argument and sample with
        # bool(torch._is_all_true(valid)). Not in the opset, it ran on the
        # client: a fetch, an upload of the 0-dim result, and a second fetch
        # for bool(). all/any give the same 0-dim bool on the server, so the
        # check is one round trip (PERFORMANCE.md L2).
        if x.dtype != torch.bool:
            raise RuntimeError(f"{name}: expected a bool tensor, got {x.dtype}")
        return op(x)
    return f


# Below this many elements the old client fallback (fetch the input, upload
# the outputs) is faster than the decomposition's extra ops; above it the
# decomposition wins, more so on a slow link (ADR-129).
UNIQUE_SERVER_MIN = 16384


def _runs(vals, perm, shape, return_inverse, return_counts):
    """unique's outputs from vals, a 1-D tensor whose equal values are
    adjacent; perm[i] is where vals[i] was in the input (None: in place).
    unique is not in the opset, so it ran on the client: a fetch of the input
    and an upload of every output (GH#199). Here the server finds the runs,
    and the one read is nonzero's count (the two-phase rewrite, ADR-012)."""
    n = vals.numel()
    empty = vals.new_zeros(0, dtype=torch.int64)
    if n == 0:
        return vals, vals.new_zeros(shape, dtype=torch.int64) if return_inverse else empty, empty
    # NaN != NaN, so each NaN is a run of its own, as in PyTorch.
    first = torch.cat([vals.new_ones(1, dtype=torch.bool), vals[1:] != vals[:-1]])
    starts = first.nonzero().view(-1)
    inverse = counts = empty
    if return_inverse:
        group = first.cumsum(0) - 1
        inverse = (group if perm is None else group.new_zeros(n).scatter(0, perm, group)).view(shape)
    if return_counts:
        counts = torch.cat([starts[1:], starts.new_full((1,), n)]) - starts
    return vals.index_select(0, starts), inverse, counts


def _unique2(x, sorted=True, return_inverse=False, return_counts=False):
    # PyTorch sorts whatever `sorted` says, on the CPU and on CUDA. Which of
    # -0.0 and 0.0 stands for their run follows the server's sort.
    if x.is_complex() or x.numel() < UNIQUE_SERVER_MIN:
        return NotImplemented
    vals, perm = torch.sort(x.reshape(-1))
    if vals.is_floating_point():
        # Every NaN is a run of its own, numbered in input order as PyTorch's
        # stable sort does; the server's sort need not be stable. NaNs sort as
        # blocks (on CUDA a negative NaN first, a positive one last), and
        # this key orders each block by input position, leaving the rest.
        num = vals == vals
        key = num.cumsum(0) * (vals.numel() + 1) + torch.where(num, -1, perm)
        perm = perm.index_select(0, key.sort()[1])
    return _runs(vals, perm, x.shape, return_inverse, return_counts)


def _unique_consecutive(x, return_inverse=False, return_counts=False, dim=None):
    if dim is not None or x.is_complex() or x.numel() < UNIQUE_SERVER_MIN:
        return NotImplemented
    return _runs(x.reshape(-1), None, x.shape, return_inverse, return_counts)


TABLE = {
    aten._is_all_true.default: _bool_reduce("_is_all_true", aten.all.default),
    aten._is_any_true.default: _bool_reduce("_is_any_true", aten.any.default),
    aten._unique2.default: _unique2,
    aten.unique_consecutive.default: _unique_consecutive,
    aten._conj_physical.default: _conj_physical,
    aten._thnn_fused_lstm_cell.default: _thnn_fused_lstm_cell,
    aten._thnn_fused_lstm_cell_backward_impl.default: _thnn_fused_lstm_cell_backward_impl,
    aten._thnn_fused_gru_cell.default: _thnn_fused_gru_cell,
    aten._thnn_fused_gru_cell_backward.default: _thnn_fused_gru_cell_backward,
}
