# SPDX-License-Identifier: Apache-2.0
"""linalg_lu_solve's pivots are row indices (ADR-178). PyTorch's CPU kernel
checks them; its CUDA paths (cuBLAS getrsBatched and the triangular path
through unpack_pivots) swap rows at whatever a pivot names. The worker checks
every pivot against [1, n] on every device before the kernel, so a value out
of range is refused and no stored tensor changes."""

from __future__ import annotations

import pytest
import torch
from helpers import B, call, decode, graph, make_session, meta, register, run, tensor_binding, tin, tnode
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker._pb import graph_pb2 as gpb
from test_corpus import expect, ok_after

E = cpb
SOLVE, FACTOR = "aten.linalg_lu_solve.default", "aten.linalg_lu_factor_ex.default"
I32 = torch.int32
INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def sess(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    return make_session(request.param)


def _factor(n, batch=(), dtype=torch.float64, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(*batch, n, n, generator=g, dtype=torch.float64) + n * torch.eye(n, dtype=torch.float64)
    if dtype.is_complex:
        a = a.to(dtype) + 1j * torch.randn(*batch, n, n, generator=g, dtype=torch.float64).to(dtype)
    lu, piv = torch.linalg.lu_factor(a.to(dtype))
    return lu, piv


def _rhs(n, k, left, batch=(), dtype=torch.float64):
    shape = (*batch, n, k) if left else (*batch, k, n)
    return torch.randn(shape, generator=torch.Generator().manual_seed(1), dtype=torch.float64).to(dtype)


def _solve_graph(sess, lu, piv, b, left, adjoint):
    return graph(sess, [(lu.dtype, lu.shape), (piv.dtype, piv.shape), (b.dtype, b.shape)],
                 [(SOLVE, [tin(0), tin(1), tin(2), B(left), B(adjoint)])], [(b.dtype, b.shape)])


def _solve(sess, lu, piv, b, left=True, adjoint=False):
    return run(sess, _solve_graph(sess, lu, piv, b, left, adjoint), [lu, piv, b])


# (n, k, batch): shapes that take each CUDA path (measured with the profiler
# on PyTorch 2.15): cuBLAS getrsBatched with its row-swap kernel for small
# systems and batches, the triangular path through unpack_pivots for the rest.
SHAPES = [(4, 2, ()), (20, 20, ()), (64, 1, ()), (128, 4, (2,)), (4, 2, (8,)), (20, 4, (5,))]
FORMS = [(True, False), (True, True), (False, False), (False, True)]


@pytest.mark.parametrize("n,k,batch", SHAPES)
@pytest.mark.parametrize("left,adjoint", FORMS)
def test_valid_pivots_match_native(sess, n, k, batch, left, adjoint):
    lu, piv = _factor(n, batch)
    b = _rhs(n, k, left, batch)
    r = _solve(sess, lu, piv, b, left, adjoint)
    assert isinstance(r, cpb.ExecuteResult), r
    want = torch.linalg.lu_solve(lu, piv, b, left=left, adjoint=adjoint)
    torch.testing.assert_close(decode(r.returned[0]), want)


def _bad_values(n):
    return [0, n + 1, -1, -n, n + 1000, INT32_MIN, INT32_MAX]


@pytest.mark.parametrize("n,k,batch", SHAPES)
@pytest.mark.parametrize("left,adjoint", FORMS)
def test_out_of_range_pivot_refused(sess, n, k, batch, left, adjoint):
    lu, piv = _factor(n, batch)
    b = _rhs(n, k, left, batch)
    for bad in _bad_values(n):
        for where in (0, -1):  # the first row of the first system, the last row of the last
            p = piv.clone()
            p.view(-1)[where] = bad
            err = _solve(sess, lu, p, b, left, adjoint)
            expect(err, E.ERROR_INDEX_OUT_OF_BOUNDS, E.STAGE_E2_RUNTIME)
            assert "pivots" in err.message
    ok_after(sess)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128])
def test_every_dtype_checked(sess, dtype):
    for n, k, batch in ((4, 2, ()), (20, 20, ())):
        lu, piv = _factor(n, batch, dtype)
        b = _rhs(n, k, True, batch, dtype)
        r = _solve(sess, lu, piv, b)
        assert isinstance(r, cpb.ExecuteResult), r
        torch.testing.assert_close(decode(r.returned[0]), torch.linalg.lu_solve(lu, piv, b))
        piv[..., 0] = n + 1
        expect(_solve(sess, lu, piv, b), E.ERROR_INDEX_OUT_OF_BOUNDS, E.STAGE_E2_RUNTIME)


def test_int64_pivots_refused_at_validation(sess):
    lu, piv = _factor(4)
    b = _rhs(4, 2, True)
    err = register(sess, _solve_graph(sess, lu, piv.to(torch.int64), b, True, False)).error
    assert err.code in (E.ERROR_INVALID_GRAPH, E.ERROR_SHAPE_MISMATCH), err


def test_empty_system_ok(sess):
    lu, piv = torch.zeros(0, 0, dtype=torch.float64), torch.zeros(0, dtype=I32)
    r = _solve(sess, lu, piv, torch.zeros(0, 3, dtype=torch.float64))
    assert isinstance(r, cpb.ExecuteResult), r


def _upload(sess, h, t, rid):
    u = cpb.UploadTensor(handle=h, meta=meta(t.dtype, t.shape), data=t.numpy().tobytes(), final=True)
    assert call(sess, cpb.Envelope(request_id=rid, upload_tensor=u))[0].WhichOneof("body") == "uploaded"


def _fetch(sess, h):
    from reflop_worker.dtypes import PB_TO_TORCH
    from reflop_worker.execute import tensor_from_bytes

    t = sess.handles.t[h]
    return tensor_from_bytes(bytes(t.cpu().contiguous().view(torch.uint8).reshape(-1).numpy()),
                             PB_TO_TORCH[meta(t.dtype, t.shape).dtype], tuple(t.shape), "cpu")


def test_stored_handles_unchanged(sess):
    """Pivots bound as a stored handle, next to a stored float64 and a stored
    int64 tensor the graph never names: refused, and nothing changes."""
    n = 4
    lu, piv = _factor(n)
    b = _rhs(n, 1, True)
    victims = {b"\x11" * 16: torch.full((1 << 16,), 3.0, dtype=torch.float64),
               b"\x12" * 16: torch.arange(1 << 16, dtype=torch.int64)}
    for i, (h, t) in enumerate(victims.items()):
        _upload(sess, h, t, 10 + i)
    for i, bad in enumerate(_bad_values(n)):
        p = piv.clone()
        p[0] = bad
        hp = bytes([0x20 + i]) * 16
        _upload(sess, hp, p, 20 + i)
        g = _solve_graph(sess, lu, p, b, True, False)
        r = register(sess, g)
        ex = cpb.Execute(graph_hash=r.graph_registered.graph_hash,
                         bindings=[tensor_binding(lu), cpb.Binding(handle=hp), tensor_binding(b)],
                         outputs=[cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN)])
        e = call(sess, cpb.Envelope(request_id=21, execute=ex))[0]
        expect(e.error, E.ERROR_INDEX_OUT_OF_BOUNDS, E.STAGE_E2_RUNTIME)
    if sess.device.type == "cuda":
        torch.cuda.synchronize()
    for h, t in victims.items():
        assert torch.equal(_fetch(sess, h), t)
    ok_after(sess)


def test_pivots_computed_in_the_graph(sess):
    """Pivots that are a node's output have no stored range: the check
    measures them on the device. lu_factor's own pivots pass; shifted ones
    (an add the graph makes) are refused."""
    n = 6
    a = torch.randn(n, n, generator=torch.Generator().manual_seed(2), dtype=torch.float64) + n * torch.eye(n)
    b = _rhs(n, 2, True)
    for shift, ok in ((0, True), (n, False), (-n, False)):
        nodes = [(FACTOR, [tin(0), B(True), B(False)]),
                 ("aten.add.Tensor", [tnode(0, 1), gpb.Arg(i=shift), gpb.Arg(i=1)]),
                 (SOLVE, [tnode(0, 0), tnode(1), tin(1), B(True), B(False)])]
        g = graph(sess, [(a.dtype, a.shape), (b.dtype, b.shape)], nodes, [(b.dtype, b.shape)])
        r = run(sess, g, [a, b])
        if ok:
            assert isinstance(r, cpb.ExecuteResult), r
            torch.testing.assert_close(decode(r.returned[0]), torch.linalg.solve(a, b))
        else:
            expect(r, E.ERROR_INDEX_OUT_OF_BOUNDS, E.STAGE_E2_RUNTIME)
    ok_after(sess)
