# SPDX-License-Identifier: Apache-2.0
"""reflop.lstm_bidir / reflop.gru_bidir and their backwards (GH#107).

One node runs both directions of one bidirectional nn.LSTM/GRU layer, each
exactly as reflop.lstm/gru runs it, and returns the two outputs side by
side. Inside a CUDA graph's capture the reverse direction runs on a side
stream (test_rnn_bidir_cuda.py); elsewhere the two run one after the other
with the same kernels. V3/V4 fix every shape.
"""

from __future__ import annotations

import itertools

import pytest
import torch
from helpers import NAME, NONE, B, decode, graph, make_session, register, run, tin
from reflop_worker import cost, natives
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker._pb import graph_pb2 as gpb

f32, f64 = torch.float32, torch.float64
OPS = ("reflop.lstm_bidir.default", "reflop.lstm_bidir_backward.default", "reflop.gru_bidir.default",
       "reflop.gru_bidir_backward.default")


def _layer(cell, T, B_, i, H, bias=True, dt=f64, seed=0):
    g = torch.Generator().manual_seed(seed)
    G = (4 if cell == "lstm" else 3) * H

    def r(*s, scale=1.0):
        return (torch.randn(*s, generator=g, dtype=f64) * scale).to(dt)

    x, hx, cx = r(T, B_, i), r(2, B_, H), r(2, B_, H)
    ws = []
    for _ in range(2):
        ws += [r(G, i, scale=0.4), r(G, H, scale=0.4)]
        if bias:
            ws += [r(G, scale=0.4), r(G, scale=0.4)]
    return x, hx, cx, ws


def _ops(cell, x, hx, cx, ws, bias, grads):
    lstm = cell == "lstm"
    if lstm:
        out = natives.lstm_bidir(x, hx, cx, ws, bias)
        back = natives.lstm_bidir_backward(*grads, x, hx, cx, ws, bias, out[0], out[3], out[4])
        return list(out[:3]), [back[0], back[1], back[2], *back[3]]
    out = natives.gru_bidir(x, hx, ws, bias)
    back = natives.gru_bidir_backward(*grads[:2], x, hx, ws, bias, out[0], out[2])
    return list(out[:2]), [back[0], back[1], *back[2]]


def _pytorch(cell, x, hx, cx, ws, bias, grads):
    ins = [t.clone().requires_grad_() for t in (x, hx, cx, *ws)]
    xx, hh, cc, *ps = ins
    if cell == "lstm":
        y, h, c = torch._VF.lstm(xx, (hh, cc), ps, bias, 1, 0.0, True, True, False)
        outs = [y, h, c]
    else:
        y, h = torch._VF.gru(xx, hh, ps, bias, 1, 0.0, True, True, False)
        outs = [y, h]
        ins.pop(2)
    got = torch.autograd.grad(outs, ins, list(grads[:len(outs)]))
    return [o.detach() for o in outs], list(got)


CASES = list(itertools.product(("lstm", "gru"), (1, 5, 17, 64), (True, False)))


@pytest.mark.parametrize("cell,T,bias", CASES, ids=str)
def test_matches_pytorch(cell, T, bias):
    B_, i, H = 3, 4, 5
    x, hx, cx, ws = _layer(cell, T, B_, i, H, bias)
    g = torch.Generator().manual_seed(9)
    grads = [torch.randn(T, B_, 2 * H, generator=g, dtype=f64), torch.randn(2, B_, H, generator=g, dtype=f64),
             torch.randn(2, B_, H, generator=g, dtype=f64)]
    outs, got = _ops(cell, x, hx, cx, ws, bias, grads)
    ref_outs, ref_got = _pytorch(cell, x, hx, cx, ws, bias, grads)
    for a, b in zip(outs, ref_outs):
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)
    for a, b in zip(got, ref_got):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("cell", ["lstm", "gru"])
@pytest.mark.parametrize("bias", [True, False])
def test_same_as_one_node_per_direction_bit_for_bit(cell, bias):
    """The client recorded reflop.lstm/gru per direction and a cat before;
    the bidirectional node gives exactly those results."""
    T, B_, i, H = 9, 3, 4, 5
    x, hx, cx, ws = _layer(cell, T, B_, i, H, bias, dt=f32)
    per = 4 if bias else 2
    g = torch.Generator().manual_seed(3)
    go, gh, gc = torch.randn(T, B_, 2 * H, generator=g), torch.randn(2, B_, H, generator=g), torch.randn(2, B_, H,
                                                                                                        generator=g)
    outs, got = _ops(cell, x, hx, cx, ws, bias, [go, gh, gc])

    def w(d):
        v = ws[d * per:(d + 1) * per]
        return v if bias else v + [None, None]

    if cell == "lstm":
        f = [natives.lstm(x, hx[d], cx[d], *w(d), reverse=d == 1) for d in range(2)]
        b = [natives.lstm_backward(go[..., d * H:(d + 1) * H], gh[d], gc[d], x, hx[d], cx[d], w(d)[0], w(d)[1],
                                   f[d][0], f[d][3], f[d][4], reverse=d == 1) for d in range(2)]
        want = [torch.cat([f[0][0], f[1][0]], 2), torch.stack([f[0][1], f[1][1]]), torch.stack([f[0][2], f[1][2]])]
        wg = [b[0][0] + b[1][0], torch.stack([b[0][1], b[1][1]]), torch.stack([b[0][2], b[1][2]])]
        wg += [t for d in range(2) for t in (b[d][3:] if bias else b[d][3:5])]
    else:
        f = [natives.gru(x, hx[d], *w(d), reverse=d == 1) for d in range(2)]
        b = [natives.gru_backward(go[..., d * H:(d + 1) * H], gh[d], x, hx[d], w(d)[0], w(d)[1], f[d][0], f[d][2],
                                  reverse=d == 1) for d in range(2)]
        want = [torch.cat([f[0][0], f[1][0]], 2), torch.stack([f[0][1], f[1][1]])]
        wg = [b[0][0] + b[1][0], torch.stack([b[0][1], b[1][1]])]
        wg += [t for d in range(2) for t in (b[d][2:] if bias else b[d][2:4])]
    assert len(got) == len(wg)
    for a, b_ in zip(outs + got, want + wg):
        assert torch.equal(a, b_)


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_missing_output_gradients_count_as_zero(cell):
    T, B_, i, H = 6, 2, 3, 4
    x, hx, cx, ws = _layer(cell, T, B_, i, H)
    z, zh = torch.zeros(T, B_, 2 * H, dtype=f64), torch.zeros(2, B_, H, dtype=f64)
    _, a = _ops(cell, x, hx, cx, ws, True, [z, None, None])
    _, b = _ops(cell, x, hx, cx, ws, True, [z, zh, zh])
    for p, q in zip(a, b):
        assert torch.equal(p, q)


def test_cpu_never_uses_a_side_stream(monkeypatch):
    monkeypatch.setattr(natives, "OVERLAP", True)
    x, hx, cx, ws = _layer("lstm", 5, 2, 3, 4, dt=f32)
    a = natives.lstm_bidir(x, hx, cx, ws, True)
    monkeypatch.setattr(natives, "OVERLAP", False)
    b = natives.lstm_bidir(x, hx, cx, ws, True)
    assert all(torch.equal(p, q) for p, q in zip(a, b))


def _tl(*idx):
    return gpb.Arg(tensors=gpb.TensorList(items=[gpb.ValueRef(graph_input=i) for i in idx]))


def _lstm_bidir_graph(s, dt, T, B_, i, H, bias=True, shapes=None, D=2):
    G, per = 4 * H, (4 if bias else 2)
    ins = [(dt, (T, B_, i)), (dt, (D, B_, H)), (dt, (D, B_, H))]
    for _ in range(2):
        ins += [(dt, (G, i)), (dt, (G, H))] + ([(dt, (G,)), (dt, (G,))] if bias else [])
    for k, shape in (shapes or {}).items():
        ins[k] = (ins[k][0], shape)
    args = [tin(0), tin(1), tin(2), _tl(*range(3, 3 + 2 * per)), B(bias)]
    outs = [(dt, (T, B_, 2 * H)), (dt, (D, B_, H)), (dt, (D, B_, H)), (dt, (D, T, B_, H)), (dt, (D, T, B_, G))]
    return graph(s, ins, [("reflop.lstm_bidir.default", args)], outs, outputs=[(0, k) for k in range(5)])


def test_lstm_bidir_runs_through_the_worker():
    s = make_session("cpu")
    T, B_, i, H = 11, 2, 4, 5
    x, hx, cx, ws = _layer("lstm", T, B_, i, H, dt=f32)
    r = run(s, _lstm_bidir_graph(s, f32, T, B_, i, H), [x, hx, cx, *ws])
    assert isinstance(r, cpb.ExecuteResult), r
    for got, want in zip(r.returned, natives.lstm_bidir(x, hx, cx, ws, True)):
        assert torch.equal(decode(got), want)


def test_gru_bidir_backward_runs_through_the_worker():
    s = make_session("cpu")
    T, B_, i, H = 9, 3, 4, 5
    x, hx, _, ws = _layer("gru", T, B_, i, H, dt=f32)
    out, hy, wsp = natives.gru_bidir(x, hx, ws, True)
    go = torch.randn(T, B_, 2 * H)
    ins = [(f32, (T, B_, 2 * H)), (f32, (T, B_, i)), (f32, (2, B_, H))]
    ins += [(f32, tuple(w.shape)) for w in ws] + [(f32, (T, B_, 2 * H)), (f32, (2, T, B_, 5 * H))]
    nw = len(ws)
    args = [tin(0), NONE, tin(1), tin(2), _tl(*range(3, 3 + nw)), B(True), tin(3 + nw), tin(4 + nw)]
    outs = [(f32, (T, B_, i)), (f32, (2, B_, H))] + [(f32, tuple(w.shape)) for w in ws]
    g = graph(s, ins, [("reflop.gru_bidir_backward.default", args)], outs, outputs=[(0, k) for k in range(2 + nw)])
    r = run(s, g, [go, x, hx, *ws, out, wsp])
    assert isinstance(r, cpb.ExecuteResult), r
    gx, ghx, gw = natives.gru_bidir_backward(go, None, x, hx, ws, True, out, wsp)
    for got, want in zip(r.returned, [gx, ghx, *gw]):
        assert torch.equal(decode(got), want)


def test_forged_states_give_wrong_gradients_only():
    s = make_session("cpu")
    T, B_, i, H = 6, 2, 3, 4
    x, hx, cx, ws = _layer("lstm", T, B_, i, H, dt=f32)
    for v in (float("nan"), float("inf"), -3e38, 0.0):
        y = torch.full((T, B_, 2 * H), v)
        out = natives.lstm_bidir_backward(y, None, None, x, hx, cx, ws, True, y, torch.full((2, T, B_, H), v),
                                          torch.full((2, T, B_, 4 * H), v))
        assert out[0].shape == (T, B_, i)
    assert isinstance(run(s, _lstm_bidir_graph(s, f32, T, B_, i, H), [x, hx, cx, *ws]), cpb.ExecuteResult)


BAD = {
    "one direction": {"D": 1},
    "three directions": {"D": 3},
    "reverse w_ih takes the input's width": {"shapes": {7: (20, 4)}},
    "w_hh hidden": {"shapes": {4: (20, 6)}},
    "cx batch": {"shapes": {2: (2, 3, 5)}},
    "bias shape": {"shapes": {5: (21,)}},
    "reverse bias shape": {"shapes": {10: (19,)}},
    "empty sequence": {"T": 0},
    "empty hidden": {"H": 0},
}


@pytest.mark.parametrize("case", list(BAD))
def test_bad_layers_rejected_before_any_kernel(case):
    s = make_session("cpu")
    kw = dict(T=4, B_=2, i=3, H=5)
    kw.update({k: v for k, v in BAD[case].items() if k in kw})
    rest = {k: v for k, v in BAD[case].items() if k not in kw}
    err = register(s, _lstm_bidir_graph(s, f32, **kw, **rest)).error
    assert err.code in (cpb.ERROR_INVALID_GRAPH, cpb.ERROR_SHAPE_MISMATCH), err.message
    assert err.stage in (cpb.STAGE_V3_SCHEMA, cpb.STAGE_V4_META), cpb.ValidationStage.Name(err.stage)


def test_weights_count_checked():
    s = make_session("cpu")
    g = _lstm_bidir_graph(s, f32, 4, 2, 3, 5)
    g.nodes[0].args[4].CopyFrom(B(False))  # 8 weights but has_biases false
    assert "weights must hold 4" in register(s, g).error.message
    g = _lstm_bidir_graph(s, f32, 4, 2, 3, 5)
    del g.nodes[0].args[3].tensors.items[7]
    assert "weights must hold 8" in register(s, g).error.message


def test_backward_output_must_hold_both_directions():
    s = make_session("cpu")
    T, B_, i, H = 4, 2, 3, 5
    ins = [(f32, (T, B_, 2 * H)), (f32, (T, B_, i)), (f32, (2, B_, H))]
    ins += [(f32, (15, i)), (f32, (15, H)), (f32, (15, i)), (f32, (15, H))]
    ins += [(f32, (T, B_, H)), (f32, (2, T, B_, 5 * H))]  # output of one direction only
    args = [tin(0), NONE, tin(1), tin(2), _tl(3, 4, 5, 6), B(False), tin(7), tin(8)]
    outs = [(f32, (T, B_, i)), (f32, (2, B_, H))] + [(f32, (15, i)), (f32, (15, H))] * 2
    g = graph(s, ins, [("reflop.gru_bidir_backward.default", args)], outs, outputs=[(0, k) for k in range(6)])
    err = register(s, g).error
    assert "output must be" in err.message, err


def test_flops_and_workspace_count_both_directions():
    class Op:
        cost = "rnn"

    class Node:
        op = Op()

    T, B_, i, H = 7, 3, 5, 4
    G = 4 * H
    x, hx = torch.empty(T, B_, i, device="meta"), torch.empty(2, B_, H, device="meta")
    Node.op.name = "reflop.lstm_bidir.default"
    assert cost.node_flops(Node, [x, hx, hx], []) == 2 * (2 * T * B_ * G * (i + H) + 10 * T * B_ * G)
    w = cost.WORKSPACE[Node.op.name](Node, [x, hx, hx], [], "cuda")
    Node.op.name = "reflop.lstm.default"
    one = cost.WORKSPACE[Node.op.name](Node, [x, hx[0], hx[0]], [], "cuda")
    # Both directions at once (a capture overlaps them), each with its own stream's cuBLAS workspace.
    assert w >= 2 * one


def test_stack_layers_of_a_program():
    s = make_session("cpu")
    r = register(s, _lstm_bidir_graph(s, f32, 4, 2, 3, 5))
    prog = s.programs[r.graph_registered.graph_hash]
    s.executor.compile(prog)
    assert natives.stack_layers(prog) == 2


def test_capability_gates_both_devices():
    from reflop_worker.core import enabled_ops

    ids = {NAME[n] for n in OPS}
    assert ids <= set(enabled_ops(torch.device("cpu"), ["rnn_sequence"], None))
    assert not ids & set(enabled_ops(torch.device("cpu"), [], None))
