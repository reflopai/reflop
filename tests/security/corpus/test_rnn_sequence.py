# SPDX-License-Identifier: Apache-2.0
"""reflop.lstm / reflop.gru and their backwards on the worker (ADR-077).

One node runs one layer and one direction of nn.LSTM or nn.GRU over a whole
sequence in a fixed worker loop. The forward returns each step's cell state
and gate workspace and the backward takes them back from the Guest, as the
unrolled layer's _thnn_fused_*_backward nodes did (ADR-067). V3/V4 fix every
shape and dtype; a forged state gives wrong gradients only. V5 counts what
the loop holds besides its outputs.
"""

from __future__ import annotations

import itertools

import pytest
import torch
from helpers import INTS, NAME, NONE, B, decode, graph, make_session, register, run, tin, tnode
from reflop_worker import cost, natives
from reflop_worker._pb import compute_pb2 as cpb

f32, f64, i64 = torch.float32, torch.float64, torch.int64
OPS = ("reflop.lstm.default", "reflop.lstm_backward.default", "reflop.gru.default", "reflop.gru_backward.default")


def _layer(cell, T, B_, i, H, bias=True, dt=f64, seed=0):
    g = torch.Generator().manual_seed(seed)
    G = (4 if cell == "lstm" else 3) * H

    def r(*s):
        return torch.randn(*s, generator=g).to(dt)

    x, h0, c0 = r(T, B_, i), r(B_, H), r(B_, H)
    w = [r(G, i) * 0.5, r(G, H) * 0.5] + ([r(G), r(G)] if bias else [None, None])
    return x, h0, c0, w


def _pytorch(cell, x, h0, c0, w, reverse, grads):
    """One layer through PyTorch's own RNN (autograd), reversed in time for
    reverse=True: outputs and the gradients of every input."""
    bias = w[2] is not None
    ins = [t.clone().requires_grad_() for t in (x, h0, c0, *w[:2], *(w[2:] if bias else []))]
    xx, hh, cc, *ps = ins
    xin = xx.flip(0) if reverse else xx
    if cell == "lstm":
        y, hn, cn = torch._VF.lstm(xin, (hh[None], cc[None]), ps, bias, 1, 0.0, True, False, False)
        outs = (y.flip(0) if reverse else y, hn[0], cn[0])
    else:
        y, hn = torch._VF.gru(xin, hh[None], ps, bias, 1, 0.0, True, False, False)
        outs = (y.flip(0) if reverse else y, hn[0])
        ins.pop(2)  # no cx
    gs = torch.autograd.grad(outs, ins, grads[:len(outs)], allow_unused=True)
    return [o.detach() for o in outs], list(gs)


CASES = list(itertools.product(("lstm", "gru"), [(5, 3, 4, 6), (1, 2, 3, 4), (4, 1, 1, 1)], (False, True),
                               (True, False)))


@pytest.mark.parametrize("cell,shape,reverse,bias", CASES, ids=str)
def test_matches_pytorch(cell, shape, reverse, bias):
    T, B_, i, H = shape
    x, h0, c0, w = _layer(cell, T, B_, i, H, bias)
    gy, gh, gc = torch.randn(T, B_, H, dtype=f64), torch.randn(B_, H, dtype=f64), torch.randn(B_, H, dtype=f64)
    want, wgrads = _pytorch(cell, x, h0, c0, w, reverse, (gy, gh, gc))
    if cell == "lstm":
        y, hy, cy, cs, ws = natives.lstm(x, h0, c0, *w, reverse)
        got = [y, hy, cy]
        g = natives.lstm_backward(gy, gh, gc, x, h0, c0, w[0], w[1], y, cs, ws, reverse)
        ggot = list(g[:5]) + (list(g[5:]) if bias else [])
        assert (cs.shape, ws.shape) == ((T, B_, H), (T, B_, 4 * H))
    else:
        y, hy, ws = natives.gru(x, h0, *w, reverse)
        got = [y, hy]
        g = natives.gru_backward(gy, gh, x, h0, w[0], w[1], y, ws, reverse)
        ggot = list(g[:4]) + (list(g[4:]) if bias else [])
        assert ws.shape == (T, B_, 5 * H)
    for a, b in zip(got + ggot, want + wgrads, strict=True):
        assert a.is_contiguous() and a.dtype == b.dtype
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_missing_output_gradients_count_as_zero(cell):
    """The client passes None for outputs autograd did not reach."""
    x, h0, c0, w = _layer(cell, 4, 2, 3, 5)
    T, B_, H = 4, 2, 5
    z = torch.zeros(T, B_, H, dtype=f64)
    zh = torch.zeros(B_, H, dtype=f64)
    if cell == "lstm":
        y, _, _, cs, ws = natives.lstm(x, h0, c0, *w)
        for gy, gh, gc in itertools.product((None, z + 1), (None, zh + 1), (None, zh + 1)):
            a = natives.lstm_backward(gy, gh, gc, x, h0, c0, w[0], w[1], y, cs, ws)
            b = natives.lstm_backward(z + 1 if gy is not None else z, zh + 1 if gh is not None else zh,
                                      zh + 1 if gc is not None else zh, x, h0, c0, w[0], w[1], y, cs, ws)
            for u, v in zip(a, b):
                torch.testing.assert_close(u, v, atol=1e-14, rtol=0)
    else:
        y, _, ws = natives.gru(x, h0, *w)
        for gy, gh in itertools.product((None, z + 1), (None, zh + 1)):
            a = natives.gru_backward(gy, gh, x, h0, w[0], w[1], y, ws)
            b = natives.gru_backward(z + 1 if gy is not None else z, zh + 1 if gh is not None else zh, x, h0, w[0],
                                     w[1], y, ws)
            for u, v in zip(a, b):
                torch.testing.assert_close(u, v, atol=1e-14, rtol=0)


def test_backward_leaves_the_guests_tensors_alone():
    """The loop adds into a copy of grad_output, never the Guest's tensor."""
    x, h0, c0, w = _layer("gru", 4, 2, 3, 5)
    y, _, ws = natives.gru(x, h0, *w)
    gy = torch.randn(4, 2, 5, dtype=f64)
    keep = [t.clone() for t in (gy, x, h0, y, ws)]
    natives.gru_backward(gy, None, x, h0, w[0], w[1], y, ws)
    x2, h2, c2, w2 = _layer("lstm", 4, 2, 3, 5)
    y2, _, _, cs, ws2 = natives.lstm(x2, h2, c2, *w2)
    gy2 = torch.randn(4, 2, 5, dtype=f64)
    keep2 = [t.clone() for t in (gy2, cs, ws2)]
    natives.lstm_backward(gy2, None, None, x2, h2, c2, w2[0], w2[1], y2, cs, ws2)
    for a, b in zip((gy, x, h0, y, ws, gy2, cs, ws2), keep + keep2):
        assert torch.equal(a, b)


# ---------------------------------------------------------------- through the worker


def _lstm_graph(s, dt, T, B_, i, H, reverse=False, bias=True):
    G = 4 * H
    ins = [(dt, (T, B_, i)), (dt, (B_, H)), (dt, (B_, H)), (dt, (G, i)), (dt, (G, H))]
    if bias:
        ins += [(dt, (G,)), (dt, (G,))]
    args = [tin(k) for k in range(5)] + ([tin(5), tin(6)] if bias else [NONE, NONE]) + [B(reverse)]
    outs = [(dt, (T, B_, H)), (dt, (B_, H)), (dt, (B_, H)), (dt, (T, B_, H)), (dt, (T, B_, G))]
    return graph(s, ins, [("reflop.lstm.default", args)], outs, outputs=[(0, k) for k in range(5)])


def _lstm_bwd_graph(s, dt, T, B_, i, H, reverse=False, ws_shape=None, grads=True):
    G = 4 * H
    ins = [(dt, (T, B_, H)), (dt, (B_, H)), (dt, (B_, H)), (dt, (T, B_, i)), (dt, (B_, H)), (dt, (B_, H)),
           (dt, (G, i)), (dt, (G, H)), (dt, (T, B_, H)), (dt, (T, B_, H)), (dt, ws_shape or (T, B_, G))]
    args = ([tin(0), tin(1), tin(2)] if grads else [NONE, NONE, NONE]) + [tin(k) for k in range(3, 11)] + [B(reverse)]
    outs = [(dt, (T, B_, i)), (dt, (B_, H)), (dt, (B_, H)), (dt, (G, i)), (dt, (G, H)), (dt, (G,)), (dt, (G,))]
    return graph(s, ins, [("reflop.lstm_backward.default", args)], outs, outputs=[(0, k) for k in range(7)])


def _gru_graph(s, dt, T, B_, i, H, reverse=False):
    G = 3 * H
    ins = [(dt, (T, B_, i)), (dt, (B_, H)), (dt, (G, i)), (dt, (G, H)), (dt, (G,)), (dt, (G,))]
    outs = [(dt, (T, B_, H)), (dt, (B_, H)), (dt, (T, B_, 5 * H))]
    return graph(s, ins, [("reflop.gru.default", [tin(k) for k in range(6)] + [B(reverse)])], outs,
                 outputs=[(0, k) for k in range(3)])


def _gru_bwd_graph(s, dt, T, B_, i, H, reverse=False):
    G = 3 * H
    ins = [(dt, (T, B_, H)), (dt, (B_, H)), (dt, (T, B_, i)), (dt, (B_, H)), (dt, (G, i)), (dt, (G, H)),
           (dt, (T, B_, H)), (dt, (T, B_, 5 * H))]
    outs = [(dt, (T, B_, i)), (dt, (B_, H)), (dt, (G, i)), (dt, (G, H)), (dt, (G,)), (dt, (G,))]
    return graph(s, ins, [("reflop.gru_backward.default", [tin(k) for k in range(8)] + [B(reverse)])], outs,
                 outputs=[(0, k) for k in range(6)])


@pytest.mark.parametrize("reverse", [False, True])
def test_lstm_runs_through_the_worker(reverse):
    s = make_session("cpu")
    T, B_, i, H = 6, 3, 4, 5
    x, h0, c0, w = _layer("lstm", T, B_, i, H, dt=f32)
    r = run(s, _lstm_graph(s, f32, T, B_, i, H, reverse), [x, h0, c0, *w])
    assert isinstance(r, cpb.ExecuteResult), r
    want = natives.lstm(x, h0, c0, *w, reverse)
    for got, w_ in zip(r.returned, want):
        torch.testing.assert_close(decode(got), w_)
    y, _, _, cs, ws = want
    gy, gh, gc = torch.randn(T, B_, H), torch.randn(B_, H), torch.randn(B_, H)
    r = run(s, _lstm_bwd_graph(s, f32, T, B_, i, H, reverse), [gy, gh, gc, x, h0, c0, w[0], w[1], y, cs, ws])
    assert isinstance(r, cpb.ExecuteResult), r
    for got, w_ in zip(r.returned, natives.lstm_backward(gy, gh, gc, x, h0, c0, w[0], w[1], y, cs, ws, reverse)):
        torch.testing.assert_close(decode(got), w_)


def test_lstm_backward_with_no_output_gradients_through_the_worker():
    s = make_session("cpu")
    T, B_, i, H = 3, 2, 4, 5
    x, h0, c0, w = _layer("lstm", T, B_, i, H, dt=f32)
    y, _, _, cs, ws = natives.lstm(x, h0, c0, *w)
    r = run(s, _lstm_bwd_graph(s, f32, T, B_, i, H, grads=False),
            [torch.zeros(T, B_, H), torch.zeros(B_, H), torch.zeros(B_, H), x, h0, c0, w[0], w[1], y, cs, ws])
    assert isinstance(r, cpb.ExecuteResult), r
    assert all(not decode(t).any() for t in r.returned)


@pytest.mark.parametrize("reverse", [False, True])
def test_gru_runs_through_the_worker(reverse):
    s = make_session("cpu")
    T, B_, i, H = 5, 2, 3, 4
    x, h0, _, w = _layer("gru", T, B_, i, H, dt=f32)
    r = run(s, _gru_graph(s, f32, T, B_, i, H, reverse), [x, h0, *w])
    assert isinstance(r, cpb.ExecuteResult), r
    want = natives.gru(x, h0, *w, reverse)
    for got, w_ in zip(r.returned, want):
        torch.testing.assert_close(decode(got), w_)
    y, _, ws = want
    gy, gh = torch.randn(T, B_, H), torch.randn(B_, H)
    r = run(s, _gru_bwd_graph(s, f32, T, B_, i, H, reverse), [gy, gh, x, h0, w[0], w[1], y, ws])
    assert isinstance(r, cpb.ExecuteResult), r
    for got, w_ in zip(r.returned, natives.gru_backward(gy, gh, x, h0, w[0], w[1], y, ws, reverse)):
        torch.testing.assert_close(decode(got), w_)


def test_forged_state_gives_wrong_gradients_only():
    """cs and workspace come back from the Guest (ADR-077, like ADR-067's
    cell workspace): any values of the right shape run, and the worker keeps
    serving."""
    s = make_session("cpu")
    T, B_, i, H = 4, 2, 3, 5
    x, h0, c0, w = _layer("lstm", T, B_, i, H, dt=f32)
    y = torch.randn(T, B_, H)
    for v in (float("inf"), float("-inf"), float("nan"), 3e38, -0.0, 1e-45):
        cs, ws = torch.full((T, B_, H), v), torch.full((T, B_, 4 * H), v)
        r = run(s, _lstm_bwd_graph(s, f32, T, B_, i, H), [y, y[0], y[0], x, h0, c0, w[0], w[1], y, cs, ws])
        assert isinstance(r, cpb.ExecuteResult), (v, r)
    x, h0, _, w = _layer("gru", T, B_, i, H, dt=f32)
    for v in (float("inf"), float("nan"), -3e38):
        r = run(s, _gru_bwd_graph(s, f32, T, B_, i, H),
                [y, y[0], x, h0, w[0], w[1], torch.full((T, B_, H), v), torch.full((T, B_, 5 * H), v)])
        assert isinstance(r, cpb.ExecuteResult), (v, r)
    assert isinstance(run(s, _gru_graph(s, f32, T, B_, i, H), [x, h0, *w]), cpb.ExecuteResult)


def test_expanded_workspace_is_copied_not_trusted():
    """A Guest can pass a stride-0 expand of one row as the workspace; the
    loop works on a contiguous copy, and V5 counts that copy."""
    s = make_session("cpu")
    T, B_, i, H = 4, 2, 3, 5
    G = 4 * H
    ins = [(f32, (T, B_, H)), (f32, (T, B_, i)), (f32, (B_, H)), (f32, (B_, H)), (f32, (G, i)), (f32, (G, H)),
           (f32, (T, B_, H)), (f32, (T, B_, H)), (f32, (1, 1, G))]
    nodes = [("aten.expand.default", [tin(8), INTS(T, B_, G), B(False)]),
             ("reflop.lstm_backward.default", [tin(0), NONE, NONE] + [tin(k) for k in range(1, 8)] + [tnode(0),
                                                                                                    B(False)])]
    outs = [(f32, (T, B_, i))]
    x, h0, c0, w = _layer("lstm", T, B_, i, H, dt=f32)
    y = torch.randn(T, B_, H)
    row = torch.rand(1, 1, G)
    r = run(s, graph(s, ins, nodes, outs, outputs=[(1, 0)]), [y, x, h0, c0, w[0], w[1], y, y.abs(), row])
    assert isinstance(r, cpb.ExecuteResult), r
    want = natives.lstm_backward(y, None, None, x, h0, c0, w[0], w[1], y, y.abs(), row.expand(T, B_, G).contiguous())
    torch.testing.assert_close(decode(r.returned[0]), want[0])


def _lstm_args(T=4, B_=2, i=3, H=5, dt=f32):
    G = 4 * H
    return {"x": (dt, (T, B_, i)), "hx": (dt, (B_, H)), "cx": (dt, (B_, H)), "w_ih": (dt, (G, i)),
            "w_hh": (dt, (G, H)), "b_ih": (dt, (G,)), "b_hh": (dt, (G,))}


BAD_LSTM = {
    "2-d input": {"x": (f32, (4, 3))},
    "4-d input": {"x": (f32, (4, 2, 3, 1))},
    "int input": {k: (i64, v[1]) for k, v in _lstm_args().items()},
    "mixed dtype": {"w_hh": (f64, (20, 5))},
    "w_ih features": {"w_ih": (f32, (20, 4))},
    "w_ih gates": {"w_ih": (f32, (15, 3))},
    "w_hh hidden": {"w_hh": (f32, (20, 6))},
    "hx batch": {"hx": (f32, (3, 5))},
    "hx 3-d": {"hx": (f32, (1, 2, 5))},
    "cx shape": {"cx": (f32, (2, 6))},
    "bias shape": {"b_ih": (f32, (21,))},
    "bias 2-d": {"b_hh": (f32, (1, 20))},
    "empty sequence": {"x": (f32, (0, 2, 3))},
    "empty batch": {"x": (f32, (4, 0, 3)), "hx": (f32, (0, 5)), "cx": (f32, (0, 5))},
    "no features": {"x": (f32, (4, 2, 0)), "w_ih": (f32, (20, 0))},
    "no hidden": {"hx": (f32, (2, 0)), "cx": (f32, (2, 0)), "w_ih": (f32, (0, 3)), "w_hh": (f32, (0, 0)),
                  "b_ih": (f32, (0,)), "b_hh": (f32, (0,))},
    "too many steps": {"x": (f32, (natives.MAX_STEPS + 1, 1, 1)), "w_ih": (f32, (20, 1))},
}


@pytest.mark.parametrize("case", list(BAD_LSTM))
def test_bad_lstm_rejected_before_any_kernel(case):
    s = make_session("cpu")
    a = dict(_lstm_args(), **BAD_LSTM[case])
    ins = list(a.values())
    g = graph(s, ins, [("reflop.lstm.default", [tin(k) for k in range(7)] + [B(False)])], [(f32, (4, 2, 5))])
    err = register(s, g).error
    assert err.code in (cpb.ERROR_INVALID_GRAPH, cpb.ERROR_SHAPE_MISMATCH), err.message
    assert err.stage in (cpb.STAGE_V3_SCHEMA, cpb.STAGE_V4_META), cpb.ValidationStage.Name(err.stage)


def test_one_bias_rejected():
    s = make_session("cpu")
    a = list(_lstm_args().values())
    g = graph(s, a, [("reflop.lstm.default", [tin(k) for k in range(6)] + [NONE, B(False)])], [(f32, (4, 2, 5))])
    err = register(s, g).error
    assert err.code == cpb.ERROR_INVALID_GRAPH and "both" in err.message, err.message


@pytest.mark.parametrize("ws", [(4, 2, 21), (4, 2, 25), (3, 2, 20), (4, 1, 20), (4, 2, 20, 1)], ids=str)
def test_bad_workspace_rejected(ws):
    s = make_session("cpu")
    err = register(s, _lstm_bwd_graph(s, f32, 4, 2, 3, 5, ws_shape=ws)).error
    assert err.code in (cpb.ERROR_INVALID_GRAPH, cpb.ERROR_SHAPE_MISMATCH), err.message
    assert err.stage == cpb.STAGE_V4_META


def test_bad_backward_shapes_rejected():
    s = make_session("cpu")
    T, B_, i, H = 4, 2, 3, 5
    G = 3 * H
    good = [(f32, (T, B_, H)), (f32, (B_, H)), (f32, (T, B_, i)), (f32, (B_, H)), (f32, (G, i)), (f32, (G, H)),
            (f32, (T, B_, H)), (f32, (T, B_, 5 * H))]
    outs = [(f32, (T, B_, i))]
    for k, bad in [(0, (T, B_, H + 1)), (1, (B_ + 1, H)), (6, (T + 1, B_, H)), (7, (T, B_, 4 * H)), (7, (T, B_, 5 * H + 1))]:
        ins = list(good)
        ins[k] = (f32, bad)
        g = graph(s, ins, [("reflop.gru_backward.default", [tin(n) for n in range(8)] + [B(False)])], outs)
        err = register(s, g).error
        assert err.code in (cpb.ERROR_INVALID_GRAPH, cpb.ERROR_SHAPE_MISMATCH), (k, err.message)


@pytest.mark.parametrize("which", ["fwd", "bwd"])
def test_v5_counts_the_loop(which):
    """The input projection and the per-step outputs before stacking (or the
    gate gradients) never leave the node: (64, 64, 512) float32 is 8 MiB
    each, over a 40 MiB quota with the outputs; a short sequence fits."""
    def g(s, T):
        return _lstm_graph(s, f32, T, 64, 8, 128) if which == "fwd" else _lstm_bwd_graph(s, f32, T, 64, 8, 128)

    s = make_session("cpu")
    s.init.device_memory_quota_bytes = 40 << 20
    err = register(s, g(s, 64)).error
    assert err.code == cpb.ERROR_QUOTA and err.stage == cpb.STAGE_V5_SAFETY, err.message
    assert register(s, g(s, 4)).WhichOneof("body") == "graph_registered"


def test_workspace_estimate_covers_the_loop():
    """V5's estimate covers the tensors natives.py's loop keeps besides its
    outputs (the CUDA test measures the real peak against it)."""
    T, B_, i, H = 16, 8, 4, 32

    class Op:
        pass

    class Node:
        op = Op()

    for name in OPS:
        lstm = "lstm" in name
        G = (4 if lstm else 3) * H
        x = torch.empty(T, B_, i, device="meta")
        hx = torch.empty(B_, H, device="meta")
        w = [torch.empty(G, i, device="meta"), torch.empty(G, H, device="meta")]
        if name.endswith("_backward.default"):
            y = torch.empty(T, B_, H, device="meta")
            ws = torch.empty(T, B_, G if lstm else 5 * H, device="meta")
            ins = [y, hx, hx, x, hx, hx, *w, y, y, ws, False] if lstm else [y, hx, x, hx, *w, y, ws, False]
        else:
            ins = [x, hx, hx, *w, None, None, False] if lstm else [x, hx, *w, None, None, False]
        Node.op.name = name
        n = cost.WORKSPACE[name](Node, ins, [], "cpu")
        # Forward: (T, B, G) projection + the step lists; backward: grad copy, gate grads twice, h stack.
        floor = 4 * T * B_ * (G + (2 * H + G if lstm else 6 * H)) if "backward" not in name else \
            4 * T * B_ * (2 * H + (2 if lstm else 4) * G)
        assert n >= floor + (16 << 20), name
        assert cost.WORKSPACE[name](Node, ins, [], "cuda") == n + cost.GEMM_WORKSPACE


def test_flops():
    class Op:
        cost = "rnn"

    class Node:
        op = Op()

    T, B_, i, H = 7, 3, 5, 4
    x, hx = torch.empty(T, B_, i, device="meta"), torch.empty(B_, H, device="meta")
    Node.op.name = "reflop.lstm.default"
    fwd = cost.node_flops(Node, [x, hx, hx], [])
    Node.op.name = "reflop.lstm_backward.default"
    bwd = cost.node_flops(Node, [x, hx, hx, x, hx], [])
    mm = 2 * T * B_ * 4 * H * (i + H)
    assert fwd == mm + 10 * T * B_ * 4 * H
    assert bwd == 2 * mm + 12 * T * B_ * 4 * H


def test_capability_gates_both_devices():
    from reflop_worker.core import enabled_ops

    ids = {NAME[n] for n in OPS}
    assert ids <= set(enabled_ops(torch.device("cpu"), ["rnn_sequence"], None))
    assert not ids & set(enabled_ops(torch.device("cpu"), [], None))
    assert ids <= set(enabled_ops(torch.device("cuda"), ["rnn_sequence"], None))


def test_cpu_workers_write_the_cells_out():
    """The fused cells exist only as CUDA kernels; a CPU tensor never takes
    them, whatever a CUDA session in the same process set."""
    prev = natives.RNN_FUSED
    try:
        natives.RNN_FUSED = True
        x, h0, c0, w = _layer("lstm", 3, 2, 3, 4)
        assert not natives._cells_fused(x)
        natives.lstm(x, h0, c0, *w)
    finally:
        natives.RNN_FUSED = prev
