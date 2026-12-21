# SPDX-License-Identifier: Apache-2.0
"""reflop.sdpa and reflop.sdpa_backward on the worker (ADR-070, GH#74 stage 1).

The worker picks the kernel: PyTorch's CPU flash kernel on a CPU session
when it applies, else the math path written out in natives.py, which must
give PyTorch's math results bit for bit. The backward takes grad_out and the
inputs only. V3/V4 accept only the shapes every kernel handles, and V5
counts the (B, H, L, S) scores the node keeps inside it.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from helpers import NONE, B, decode, graph, make_session, register, run, tin
from helpers import F as FL
from reflop_worker import cost, natives
from reflop_worker._pb import compute_pb2 as cpb
from torch.nn.attention import SDPBackend, sdpa_kernel

FWD, BWD = "reflop.sdpa.default", "reflop.sdpa_backward.default"
TOL = {torch.float32: 2e-5, torch.float64: 1e-12, torch.bfloat16: 3e-2, torch.float16: 3e-3}


@pytest.fixture
def deterministic():
    prev, warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    yield
    torch.use_deterministic_algorithms(prev, warn_only=warn)


@pytest.fixture
def nondeterministic():
    prev, warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(False)
    yield
    torch.use_deterministic_algorithms(prev, warn_only=warn)


def _inputs(dt, L, S, E, Ev, seed=0):
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(*shape, generator=g).to(dt) for shape in ((2, 3, L, E), (2, 3, S, E), (2, 3, S, Ev),
                                                                         (2, 3, L, Ev)))


def _native_math(q, k, v, grad, causal, scale):
    q, k, v = (t.clone().requires_grad_() for t in (q, k, v))
    with sdpa_kernel(SDPBackend.MATH):
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale)
    return (y.detach(), *torch.autograd.grad(y, (q, k, v), grad)) if y.numel() else (y.detach(), None, None, None)


SHAPES = [(5, 5, 8, 8), (3, 7, 8, 4), (7, 3, 16, 16), (1, 1, 1, 1)]


@pytest.mark.parametrize("dt", list(TOL), ids=str)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("scale", [None, 0.3, -0.5])
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_math_path_is_pytorch_math(deterministic, dt, causal, scale, shape):
    q, k, v, g = _inputs(dt, *shape)
    assert natives.kernel(q, k, v, causal, "cpu") == "math"
    want = _native_math(q, k, v, g, causal, scale)
    got = (natives.sdpa(q, k, v, causal, scale), *natives.sdpa_backward(g, q, k, v, causal, scale))
    for w, x, what in zip(want, got, ("out", "dq", "dk", "dv")):
        assert torch.equal(w, x), what
        assert x.is_contiguous()


@pytest.mark.parametrize("dt", list(TOL), ids=str)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("shape", [s for s in SHAPES if s[2] == s[3]], ids=str)
def test_cpu_flash_path_close_to_math(nondeterministic, dt, causal, shape):
    q, k, v, g = _inputs(dt, *shape)
    assert natives.kernel(q, k, v, causal, "cpu") == "cpu_flash"
    want = _native_math(q, k, v, g, causal, None)
    got = (natives.sdpa(q, k, v, causal), *natives.sdpa_backward(g, q, k, v, causal))
    for w, x, what in zip(want, got, ("out", "dq", "dk", "dv")):
        assert x.dtype == w.dtype and x.shape == w.shape and x.is_contiguous(), what
        torch.testing.assert_close(x, w, atol=TOL[dt], rtol=TOL[dt], msg=what)


@pytest.mark.parametrize("shape", [(0, 7, 8, 8), (5, 0, 8, 8), (5, 7, 0, 0), (3, 4, 8, 4)], ids=str)
def test_cpu_flash_left_out_where_it_fails(nondeterministic, shape):
    """An empty sequence raises SIGFPE in the CPU flash kernel (BUGS.md
    #37), and it refuses a value head dim unlike the query's: math."""
    q, k, v, g = _inputs(torch.float32, *shape)
    assert natives.kernel(q, k, v, True, "cpu") == "math"
    out = natives.sdpa(q, k, v, True)
    dq, dk, dv = natives.sdpa_backward(g, q, k, v, True)
    assert out.shape == g.shape and (dq.shape, dk.shape, dv.shape) == (q.shape, k.shape, v.shape)
    with sdpa_kernel(SDPBackend.MATH):
        assert torch.equal(out, F.scaled_dot_product_attention(q, k, v, is_causal=True))


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("scale", [float("inf"), float("nan"), 0.3])
def test_math_path_without_keys_gives_zero_query_gradients(deterministic, causal, scale):
    # GH#263: the empty product times an inf or NaN scale made dq NaN.
    q, k, v, g = _inputs(torch.float32, 2, 0, 4, 4)
    assert natives.kernel(q, k, v, causal, "cpu") == "math"
    want = _native_math(q, k, v, g, causal, scale)
    got = (natives.sdpa(q, k, v, causal, scale), *natives.sdpa_backward(g, q, k, v, causal, scale))
    for w, x, what in zip(want, got, ("out", "dq", "dk", "dv")):
        assert torch.equal(w, x), what
    assert torch.equal(got[1], torch.zeros_like(q))


@pytest.mark.parametrize("causal", [False, True])
def test_cuda_rule_takes_efficient_only_for_probed_dtypes(nondeterministic, monkeypatch, causal):
    """A T4 (sm_75) has the efficient kernel for float32 and float16 but not
    bfloat16, and no flash: bfloat16 takes math there, not a kernel that
    fails with "cutlassF: no kernel found to launch" (GH#235)."""
    monkeypatch.setattr(natives, "CUDA_FUSED", {"flash": False, "efficient": frozenset({torch.float32, torch.float16})})
    for dt, want in ((torch.float32, "efficient"), (torch.float16, "efficient"), (torch.bfloat16, "math")):
        q, k, v = (torch.empty(2, 3, 16, 64, dtype=dt, device="meta") for _ in range(3))
        assert natives.kernel(q, k, v, causal, "cuda") == want, dt


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("scale", [-0.7, 0.0, 1e-30])
def test_cpu_flash_takes_any_scale(nondeterministic, causal, scale):
    """The kernel does not depend on the runtime scale (V5 sized it before
    the scale was known). CPU flash gives NaN for a causal call with a scale
    <= 0 (PyTorch 2.15), so the worker passes it a positive scale: -q with
    |s|, or 0·q with 1 (natives._positive_scale)."""
    q, k, v, g = _inputs(torch.float32, 4, 6, 8, 8)
    assert natives.kernel(q, k, v, causal, "cpu") == "cpu_flash"
    want = _native_math(q, k, v, g, causal, scale)
    got = (natives.sdpa(q, k, v, causal, scale), *natives.sdpa_backward(g, q, k, v, causal, scale))
    for w, x, what in zip(want, got, ("out", "dq", "dk", "dv")):
        torch.testing.assert_close(x, w, atol=2e-5, rtol=2e-5, equal_nan=True, msg=what)


@pytest.mark.parametrize("scale", [float("inf"), float("-inf"), float("nan")])
def test_non_finite_scales_run(nondeterministic, scale):
    """No meaningful result exists; the kernels must only not fail."""
    q, k, v, g = _inputs(torch.float32, 4, 6, 8, 8)
    for causal in (False, True):
        assert natives.sdpa(q, k, v, causal, scale).shape == g.shape
        assert [t.shape for t in natives.sdpa_backward(g, q, k, v, causal, scale)] == [q.shape, k.shape, v.shape]


# ---------------------------------------------------------------- through the worker


def _fwd_graph(s, dt, q, k, v, causal=False, scale=NONE):
    out = (*q[:-1], v[-1])
    return graph(s, [(dt, q), (dt, k), (dt, v)], [(FWD, [tin(0), tin(1), tin(2), B(causal), scale])], [(dt, out)])


def _bwd_graph(s, dt, q, k, v, g, causal=False, scale=NONE):
    return graph(s, [(dt, g), (dt, q), (dt, k), (dt, v)],
                 [(BWD, [tin(0), tin(1), tin(2), tin(3), B(causal), scale])],
                 [(dt, q), (dt, k), (dt, v)], outputs=[(0, 0), (0, 1), (0, 2)])


@pytest.mark.parametrize("causal", [False, True])
def test_runs_through_the_worker(causal):
    s = make_session("cpu")
    q, k, v, g = _inputs(torch.float32, 6, 9, 8, 8)
    r = run(s, _fwd_graph(s, torch.float32, q.shape, k.shape, v.shape, causal, FL(0.4)), [q, k, v])
    assert isinstance(r, cpb.ExecuteResult), r
    torch.testing.assert_close(decode(r.returned[0]), natives.sdpa(q, k, v, causal, 0.4))
    r = run(s, _bwd_graph(s, torch.float32, q.shape, k.shape, v.shape, g.shape, causal), [g, q, k, v])
    assert isinstance(r, cpb.ExecuteResult), r
    for got, want in zip(r.returned, natives.sdpa_backward(g, q, k, v, causal)):
        torch.testing.assert_close(decode(got), want)


def test_empty_sequence_runs_through_the_worker():
    s = make_session("cpu")
    q, k, v, g = _inputs(torch.float32, 0, 9, 8, 8)
    r = run(s, _fwd_graph(s, torch.float32, q.shape, k.shape, v.shape, True), [q, k, v])
    assert isinstance(r, cpb.ExecuteResult), r
    assert decode(r.returned[0]).shape == (2, 3, 0, 8)
    r = run(s, _bwd_graph(s, torch.float32, q.shape, k.shape, v.shape, g.shape, True), [g, q, k, v])
    assert isinstance(r, cpb.ExecuteResult), r
    assert [tuple(decode(t).shape) for t in r.returned] == [q.shape, k.shape, v.shape]


f32, i64 = torch.float32, torch.int64
BAD_FWD = {
    "3-d query": ((f32, (3, 4, 8)), (f32, (2, 3, 4, 8)), (f32, (2, 3, 4, 8))),
    "5-d key": ((f32, (2, 3, 4, 8)), (f32, (1, 2, 3, 4, 8)), (f32, (2, 3, 4, 8))),
    "int dtype": ((i64, (2, 3, 4, 8)), (i64, (2, 3, 4, 8)), (i64, (2, 3, 4, 8))),
    "mixed dtype": ((f32, (2, 3, 4, 8)), (torch.float16, (2, 3, 4, 8)), (f32, (2, 3, 4, 8))),
    "key head dim": ((f32, (2, 3, 4, 8)), (f32, (2, 3, 4, 7)), (f32, (2, 3, 4, 8))),
    "value sequence": ((f32, (2, 3, 4, 8)), (f32, (2, 3, 5, 8)), (f32, (2, 3, 4, 8))),
    "broadcast batch": ((f32, (2, 3, 4, 8)), (f32, (1, 3, 4, 8)), (f32, (1, 3, 4, 8))),
    "value heads": ((f32, (2, 3, 4, 8)), (f32, (2, 3, 4, 8)), (f32, (2, 1, 4, 8))),
}


@pytest.mark.parametrize("case", list(BAD_FWD))
def test_bad_shapes_rejected_before_any_kernel(case):
    s = make_session("cpu")
    (dq, q), (dk, k), (dv, v) = BAD_FWD[case]
    g = graph(s, [(dq, q), (dk, k), (dv, v)], [(FWD, [tin(0), tin(1), tin(2), B(False), NONE])],
              [(dq, (*q[:-1], v[-1]))])
    err = register(s, g).error
    assert err.code in (cpb.ERROR_INVALID_GRAPH, cpb.ERROR_SHAPE_MISMATCH), err.message
    assert err.stage in (cpb.STAGE_V3_SCHEMA, cpb.STAGE_V4_META), cpb.ValidationStage.Name(err.stage)


@pytest.mark.parametrize("gshape", [(2, 3, 4, 7), (2, 3, 5, 8), (2, 3, 4, 8, 1)], ids=str)
def test_bad_grad_out_rejected(gshape):
    s = make_session("cpu")
    q = k = v = (2, 3, 4, 8)
    err = register(s, _bwd_graph(s, f32, q, k, v, gshape)).error
    assert err.code in (cpb.ERROR_INVALID_GRAPH, cpb.ERROR_SHAPE_MISMATCH), err.message


@pytest.mark.parametrize("name", [FWD, BWD])
def test_v5_counts_the_scores(name):
    """The scores never leave the node, so V5 counts them (cost.WORKSPACE):
    a (1, 1, 512, 512) float32 score matrix is 1 MiB, and the math path
    keeps four or five of them, over a 2 MiB quota; the inputs and outputs
    are 16 KiB each."""
    s = make_session("cpu")
    s.init.device_memory_quota_bytes = 2 << 20
    t = (1, 1, 512, 8)
    g = _fwd_graph(s, f32, t, t, t) if name == FWD else _bwd_graph(s, f32, t, t, t, t)
    err = register(s, g).error
    assert err.code == cpb.ERROR_QUOTA and err.stage == cpb.STAGE_V5_SAFETY, err.message
    small = (1, 1, 64, 8)
    g = _fwd_graph(s, f32, small, small, small) if name == FWD else _bwd_graph(s, f32, small, small, small, small)
    assert register(s, g).WhichOneof("body") == "graph_registered"


def test_flops_use_the_key_length_and_the_recompute():
    class Op:
        cost = "attention"

    class Node:
        op = Op()

    q, k, g = (torch.empty(2, 3, n, 8, device="meta") for n in (5, 9, 5))
    Node.op.name = FWD
    fwd = cost.node_flops(Node, [q, k, k, False, None], [g])
    Node.op.name = BWD
    bwd = cost.node_flops(Node, [g, q, k, k, False, None], [q, k, k])
    assert fwd == 4 * 2 * 3 * 5 * 9 * 8
    assert bwd == 3 * fwd


def test_cuda_workers_enable_it_only_with_fused_attention():
    """On a GPU the math path is slower than the decomposition (ADR-070), so
    a CUDA worker enables the ops only with the fused_attention capability
    (ADR-071); a CPU worker always does."""
    from helpers import NAME
    from reflop_worker.core import enabled_ops

    ids = {NAME[FWD], NAME[BWD]}
    assert ids <= set(enabled_ops(torch.device("cpu"), [], None))
    assert not ids & set(enabled_ops(torch.device("cuda"), [], None))
    assert ids <= set(enabled_ops(torch.device("cuda"), ["fused_attention"], None))
