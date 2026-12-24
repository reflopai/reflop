# SPDX-License-Identifier: Apache-2.0
"""Kernels that read outside their inputs or return memory they never wrote
on inputs V4 accepted (ADR-179). Each case used to run; now it is refused
before the kernel, or runs on inputs the kernel handles and matches
PyTorch."""

from __future__ import annotations

import itertools
import math

import pytest
import torch
from helpers import INTS, NONE, B, F, I, decode, graph, make_session, register, run, tin, tnode
from parity import Call, infer_outputs, native, worker
from reflop_worker import cost
from reflop_worker._pb import compute_pb2 as cpb
from test_corpus import ok_after

A = torch.ops.aten
DEVICES = ["cpu", "cuda"]


@pytest.fixture(scope="module", params=DEVICES)
def sess(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    return make_session(request.param)


def _refused_v4(sess, call: Call):
    outs, err = infer_outputs(sess, call)
    assert err is not None and outs is None, f"{call.op} {call.label}: accepted"
    assert err.stage == cpb.STAGE_V4_META, err


def _runs_like_native(sess, call: Call, atol=1e-5):
    outs, err = infer_outputs(sess, call)
    assert err is None, err.message
    kind, got = worker(sess, call, outs)
    assert kind == "ran", got
    want = native(call, sess.device.type)  # the same device's kernel: CPU and CUDA differ on some calls
    assert isinstance(want, list), want
    for g, w in zip(got, want, strict=True):
        torch.testing.assert_close(g, w, atol=atol, rtol=1e-4)


# ------------------------------------------------------------ _pdist_forward


@pytest.mark.parametrize("shape", [(3, 2, 0), (4, 3, 0), (4, 1, 5, 0), (2, 1, 0, 3)])
def test_pdist_empty_later_dim_refused(sess, shape):
    _refused_v4(sess, Call("aten._pdist_forward.default", [torch.empty(shape), 1.0]))


def test_pdist_empty_view_at_the_end_of_a_storage_refused(sess):
    # A 0-element view placed at the end of a real storage: the kernel read
    # the memory after it.
    n = 33
    nodes = [("aten.slice.Tensor", [tin(0), I(0), I(15), I(15), I(1)]),
             ("aten.view.default", [tnode(0), INTS(n, 1, 0)]),
             ("aten._pdist_forward.default", [tnode(1), F(1.0)])]
    g = graph(sess, [(torch.float32, (16,))], nodes, [(torch.float32, (n * (n - 1) // 2,))])
    r = register(sess, g)
    assert r.WhichOneof("body") == "error" and r.error.stage == cpb.STAGE_V4_META, r
    ok_after(sess)


@pytest.mark.parametrize("shape", [(4, 3), (3, 2, 1), (4, 2, 3), (4, 0), (1, 2, 0), (0, 3, 0), (3, 0, 0)])
def test_pdist_shapes_the_kernel_reads_inside_still_run(sess, shape):
    x = torch.randn(shape, generator=torch.Generator().manual_seed(0))
    if sess.device.type == "cuda" and x.numel() == 0:
        pytest.skip("the CUDA kernel takes no empty input with rows")
    _runs_like_native(sess, Call("aten._pdist_forward.default", [x, 2.0]))


# ---------------------------------------------------- binary_cross_entropy


@pytest.mark.parametrize("target", [(0, 4, 5), (2, 4, 5), (3, 1, 5)])
@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_bce_target_broadcast_past_self_refused(sess, target, reduction):
    # The CPU forward wrote only the loss elements target broadcast to and
    # returned (or reduced) the rest unwritten.
    x = torch.rand(4, 5)
    _refused_v4(sess, Call("aten.binary_cross_entropy.default", [x, torch.rand(target), None, reduction]))


@pytest.mark.parametrize("target", [(4, 5), (5,), (1, 5)])
def test_bce_target_that_broadcasts_to_self_runs(sess, target):
    x = torch.rand(4, 5, generator=torch.Generator().manual_seed(1)) * 0.8 + 0.1
    t = torch.rand(target, generator=torch.Generator().manual_seed(2))
    _runs_like_native(sess, Call("aten.binary_cross_entropy.default", [x, t, None, 0]))


# ------------------------------------------------- CPU flash attention layout


FWD = "aten._scaled_dot_product_flash_attention_for_cpu.default"
BWD = "aten._scaled_dot_product_flash_attention_for_cpu_backward.default"
NB, H, L, S, E = 2, 2, 8, 4, 16


def _permuted(which: int, perm):
    """Graph inputs (q, k, v) where input `which` is stored with its dims in
    `perm` order and a permute node turns it back into (NB, H, len, E)."""
    shapes = [(NB, H, L, E), (NB, H, S, E), (NB, H, S, E)]
    ts = [torch.randn(s, generator=torch.Generator().manual_seed(i)) for i, s in enumerate(shapes)]
    stored = ts[which].permute(perm).contiguous()
    inv = [perm.index(d) for d in range(4)]
    return ts, stored, inv


@pytest.mark.parametrize("which", [0, 1, 2])
@pytest.mark.parametrize("perm", list(itertools.permutations(range(4))))
def test_cpu_flash_permuted_inputs_match_native(which, perm):
    sess = make_session("cpu")
    ts, stored, inv = _permuted(which, list(perm))
    ins = [(torch.float32, t.shape) for t in ts]
    ins[which] = (torch.float32, stored.shape)
    args = [tin(0), tin(1), tin(2)]
    args[which] = tnode(0)
    nodes = [("aten.permute.default", [tin(which), INTS(*inv)]), (FWD, args + [F(0.0), B(False), NONE, NONE])]
    g = graph(sess, ins, nodes, [(torch.float32, (NB, H, L, E)), (torch.float32, (NB, H, L))],
              outputs=[(1, 0), (1, 1)])
    binds = list(ts)
    binds[which] = stored
    r = run(sess, g, binds)
    assert isinstance(r, cpb.ExecuteResult), r
    out, lse = A._scaled_dot_product_flash_attention_for_cpu.default(*ts)
    torch.testing.assert_close(decode(r.returned[0]), out)
    torch.testing.assert_close(decode(r.returned[1]), lse)


def test_cpu_flash_backward_permuted_grad_matches_native():
    sess = make_session("cpu")
    q, k, v = (torch.randn(s, generator=torch.Generator().manual_seed(i))
               for i, s in enumerate([(NB, H, L, E), (NB, H, S, E), (NB, H, S, E)]))
    out, lse = A._scaled_dot_product_flash_attention_for_cpu.default(q, k, v)
    go = torch.randn(NB, H, L, E, generator=torch.Generator().manual_seed(7))
    stored = go.permute(3, 1, 2, 0).contiguous()
    ins = [(torch.float32, t.shape) for t in (stored, q, k, v, out, lse)]
    nodes = [("aten.permute.default", [tin(0), INTS(3, 1, 2, 0)]),
             (BWD, [tnode(0), tin(1), tin(2), tin(3), tin(4), tin(5), F(0.0), B(False), NONE, NONE])]
    g = graph(sess, ins, nodes, [(torch.float32, q.shape), (torch.float32, k.shape), (torch.float32, v.shape)],
              outputs=[(1, 0), (1, 1), (1, 2)])
    r = run(sess, g, [stored, q, k, v, out, lse])
    assert isinstance(r, cpb.ExecuteResult), r
    want = A._scaled_dot_product_flash_attention_for_cpu_backward.default(go, q, k, v, out, lse, 0.0, False)
    for got, w in zip(r.returned, want, strict=True):
        torch.testing.assert_close(decode(got), w)


# --------------------------------------------------- fused optimizer steps


@pytest.mark.parametrize("op", ["reflop.fused_adam.default", "reflop.fused_adamw.default",
                                "reflop.fused_adagrad.default"])
@pytest.mark.parametrize("dtype", [torch.int8, torch.bool, torch.float16, torch.float64, torch.int64])
def test_fused_optim_steps_must_be_float32(sess, op, dtype):
    # The CUDA kernels read a step as one float32 whatever its dtype.
    p, g = [torch.ones(8)], [torch.full((8,), 0.5)]
    st = [torch.ones((), dtype=dtype)]
    if "adagrad" in op:
        args = [p, g, [torch.zeros(8)], st, 0.1, 0.0, 0.0, 1e-10, False, None, None]
    else:
        args = [p, g, [torch.zeros(8)], [torch.zeros(8)], [], st, 0.1, 0.9, 0.999, 0.0, 1e-8, False, False,
                None, None]
    _refused_v4(sess, Call(op, args))
    args[3 if "adagrad" in op else 5] = [torch.ones(())]
    outs, err = infer_outputs(sess, Call(op, args))
    assert err is None, err.message


# ------------------------------------------------------------ grid sampler

GS2, GS2B = "aten.grid_sampler_2d.default", "aten.grid_sampler_2d_backward.default"
GS3, GS3B = "aten.grid_sampler_3d.default", "aten.grid_sampler_3d_backward.default"


def _grids(dt, spatial, align):
    """Grids holding a coordinate that unnormalizes to exactly 2^31 in
    float32 along x, next to ordinary, huge, infinite and NaN ones."""
    w = spatial[-1]
    top = 2.0 ** 31 * 2 / (w - 1) - 1 if align else (2 * 2.0 ** 31 + 1) / w - 1
    # 3e38 unnormalizes past float32's range: bicubic gives NaN there.
    xs = [top, 2.0 ** 31, 0.3, -0.7, 1.0, 1e10, -1e10, math.inf, -math.inf, math.nan, 1.02, 3.0, 3e38, 2.0 ** 33]
    g = torch.zeros(1, *([1] * (len(spatial) - 1)), len(xs), len(spatial))
    g[..., 0] = torch.tensor(xs)
    g[..., 1:] = 0.25
    return g.to(dt)


# (3, 3) takes one clamp; (3, 50) under bicubic one band per coordinate.
SPATIAL = {2: [(3, 3), (3, 50)], 3: [(2, 3, 3), (2, 3, 40)]}


@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("dims,shape", [(2, 0), (2, 1), (3, 0), (3, 1)])
@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("align", [True, False])
def test_grid_sampler_at_2_31_matches_native(sess, dt, dims, shape, mode, align):
    if dims == 3 and mode == 2:
        pytest.skip("3-d has no bicubic")
    spatial = SPATIAL[dims][shape]
    inp = (torch.arange(math.prod(spatial), dtype=torch.float32).reshape(1, 1, *spatial) + 1).to(dt)
    grid = _grids(dt, spatial, align)
    fwd, bwd = (GS2, GS2B) if dims == 2 else (GS3, GS3B)
    outs, err = infer_outputs(sess, Call(fwd, [inp, grid, mode, 0, align]))
    assert err is None, err.message
    kind, got = worker(sess, Call(fwd, [inp, grid, mode, 0, align]), outs)
    assert kind == "ran", got
    go = torch.ones(outs[0][1], dtype=dt)
    bcall = Call(bwd, [go, inp, grid, mode, 0, align, [True, True]])
    bouts, err = infer_outputs(sess, bcall)
    assert err is None, err.message
    kind, bgot = worker(sess, bcall, bouts)
    assert kind == "ran", bgot
    if sess.device.type == "cpu":
        # The CPU kernels are not clamped: the worker runs PyTorch's (whose
        # float16 and bfloat16 path wraps huge coordinates inside the input).
        want, bwant = native(Call(fwd, [inp, grid, mode, 0, align])), native(bcall)
        for g, w in zip(got + bgot, want + bwant, strict=True):
            torch.testing.assert_close(g, w, equal_nan=True, atol=0, rtol=0)
        return
    # On CUDA the reference is PyTorch's CUDA kernel with the two
    # coordinates that reach 2^31 moved to 1e10, as far outside and safe
    # for it: the clamp changes no value, so the results are the same bits,
    # except the input's gradient: the kernel adds the points' shares with
    # atomics, and on an L4 and an A100 the clamped grid changes their order,
    # so a bfloat16 sum rounds differently.
    safe = grid.clone()
    x = safe[..., :2, 0]  # in float16 they are already inf, which the kernel handles
    x[torch.isfinite(x)] = min(1e10, torch.finfo(dt).max)
    d = sess.device
    want = getattr(A, fwd.split(".")[1]).default(inp.to(d), safe.to(d), mode, 0, align)
    bwant = getattr(A, bwd.split(".")[1]).default(go.to(d), inp.to(d), safe.to(d), mode, 0, align, [True, True])
    for k, (g, w) in enumerate(zip(got + bgot, [want, *bwant], strict=True)):
        tol = 2 * torch.finfo(dt).eps if k == 1 else 0
        torch.testing.assert_close(g, w.cpu(), equal_nan=True, atol=tol, rtol=tol)
    ok_after(sess)


@pytest.mark.parametrize("dt", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("align", [True, False])
def test_bicubic_band_ends_past_2_31(dt, align):
    for n in [2, 3, 7, 100, 1023, 65504, 1 << 20, 1 << 30]:
        b, c = cost.grid_band((n,), dt, align)[0]
        assert c >= b and float(torch.tensor(c, dtype=dt)) == c
        if c < torch.finfo(dt).max:
            assert cost._unnormalize(c, n, align) > 2**31 + 2**12, (n, c)


@pytest.mark.parametrize("dt", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("align", [True, False])
def test_grid_bounds_stay_past_the_input_and_below_2_31(dt, align):
    for n in [1, 2, 3, 7, 100, 1023, 65504, 1 << 20, (1 << 24) + 1, 1 << 30, 2 ** 31 - (1 << 24)]:
        b = cost.grid_bounds([n], dt, align)[0]
        if align and n == 1:
            assert b == math.inf
            continue
        u = cost._unnormalize(b, n, align)
        assert u >= n + 2, (n, b, u)
        assert u <= cost._GRID_TOP, (n, b, u)
        # b is a value of the grid's dtype: the kernel sees exactly it.
        assert float(torch.tensor(b, dtype=dt)) == b


def test_grid_clamp_copy_is_charged_on_cuda():
    grid = torch.empty(2, 8, 8, 2, device="meta")
    inp = torch.empty(2, 3, 8, 8, device="meta")
    node = type("N", (), {"op": type("O", (), {"name": GS2})()})()
    assert cost._grid_sampler_workspace(node, [inp, grid, 0, 0, True], [], "cuda") == grid.numel() * 4
    assert cost._grid_sampler_workspace(node, [inp, grid, 2, 0, True], [], "cuda") == grid.numel() * 10
    assert cost._grid_sampler_workspace(node, [inp, grid, 0, 1, True], [], "cuda") == 0
    assert cost._grid_sampler_workspace(node, [inp, grid.double(), 0, 0, True], [], "cuda") == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_grid_clamp_one_bound_per_coordinate(monkeypatch):
    # Inputs with one extent small and another near 2^30 get a bound per
    # coordinate; forced here on a small input with the same bounds. Both
    # coordinates hold the large values, so a bound applied to the wrong
    # coordinate shows.
    from reflop_worker import execute

    inp = torch.arange(15.0, device="cuda").reshape(1, 1, 3, 5)
    grid = _grids(torch.float32, (3, 5), True)
    grid[..., 1] = grid[..., 0]
    grid = grid.cuda()
    bounds = cost.grid_bounds((5, 3), torch.float32, True)
    assert bounds[0] != bounds[1]
    monkeypatch.setattr(cost, "grid_clamp", lambda *a: list(bounds))
    out = execute._safe_grid(inp, grid, 0, 0, True)
    for i, b in enumerate(bounds):
        v = out[..., i]
        assert bool(((v <= b) | v.isnan()).all()), (i, b, v)
        g = grid[..., i]
        unchanged = (g <= b) | g.isnan()
        assert torch.equal(v[unchanged].nan_to_num(), g[unchanged].nan_to_num())
    safe = grid.clone()
    safe[safe.isfinite() & (safe >= 2.0 ** 29) & (safe < 1e10)] = 1e10
    torch.testing.assert_close(A.grid_sampler_2d(inp, out, 0, 0, True), A.grid_sampler_2d(inp, safe, 0, 0, True),
                               equal_nan=True, atol=0, rtol=0)


@pytest.mark.parametrize("dt", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("align", [True, False])
def test_grid_bounds_for_extents_past_2_31(dt, align):
    # Past about 2^31 (align_corners=False) a bound is negative; stepping it
    # down used to raise it, and the loop never ended.
    for n in (2**31 - 100, 2**31 + 5, 2**33, 2**40, 2**62):
        sizes = (n, 3)
        for m, b in zip(sizes, cost.grid_bounds(sizes, dt, align), strict=True):
            assert cost._unnormalize(b, m, align) <= cost._GRID_TOP, (m, b)
        cost.grid_band(sizes, dt, align)
        cost.grid_band_one(sizes, dt, align)


def test_held_input_copies_are_charged_with_the_relayout():
    # A permuted query is copied contiguous before the CPU flash attention
    # kernel and still held when the output is copied into the query's
    # strides: V5 charges both together.
    from reflop_worker import meta

    sess = make_session("cpu")
    nodes = [("aten.permute.default", [tin(0), INTS(0, 2, 1, 3)]), (FWD, [tnode(0), tin(1), tin(2), F(0.0), B(False), NONE, NONE])]
    g = graph(sess, [(torch.float32, (NB, L, H, E)), (torch.float32, (NB, H, S, E)), (torch.float32, (NB, H, S, E))],
              nodes, [(torch.float32, (NB, H, L, E)), (torch.float32, (NB, H, L))], outputs=[(1, 0), (1, 1)])
    prog = sess.builder.build(g)
    meta.infer(prog, sess.limits)
    node = prog.nodes[1]
    assert cost.relayouts(node, prog.metas)
    assert cost.held_copy_bytes(node, prog.metas) == NB * H * L * E * 4
    r = register(sess, g)
    assert r.WhichOneof("body") == "graph_registered", r
    # The inputs, the query's copy, then both outputs and their relaid-out copy.
    assert r.graph_registered.peak_memory_bytes >= 4 * (NB * L * H * E + 2 * NB * H * S * E + NB * H * L * E
                                                        + 2 * (NB * H * L * E + NB * H * L))


# ---------------------------------------- _fft_r2c of bfloat16 on the CPU


@pytest.mark.parametrize("shape", [(1, 3, 0), (0, 4), (2, 4)])
def test_cpu_fft_of_bfloat16_refused(shape):
    _refused_v4(make_session("cpu"), Call("aten._fft_r2c.default", [torch.zeros(shape, dtype=torch.bfloat16), [1], 0, False]))
