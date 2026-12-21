# SPDX-License-Identifier: Apache-2.0
"""reflop.lstm_stack / reflop.gru_stack and their backwards (ADR-078).

One node runs every layer of a unidirectional nn.LSTM/GRU. Dropout between
layers comes as masks the Guest drew, so the node draws no random numbers.
On a GPU the layers run in chunks of timesteps; inside a CUDA graph's
capture they overlap on streams of their own (test_rnn_stack_cuda.py),
elsewhere they run one after another with the same kernels. A CPU stack
runs each layer whole. V3/V4 fix every shape.
"""

from __future__ import annotations

import itertools

import pytest
import torch
from helpers import NAME, NONE, B, F, decode, graph, make_session, register, run, tin
from reflop_worker import cost, natives
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker._pb import graph_pb2 as gpb

f32, f64 = torch.float32, torch.float64
OPS = ("reflop.lstm_stack.default", "reflop.lstm_stack_backward.default", "reflop.gru_stack.default",
       "reflop.gru_stack_backward.default")


def _stack(cell, L, T, B_, i, H, bias=True, p=0.0, dt=f64, seed=0):
    g = torch.Generator().manual_seed(seed)
    G = (4 if cell == "lstm" else 3) * H

    def r(*s, scale=1.0):
        return (torch.randn(*s, generator=g, dtype=f64) * scale).to(dt)

    x, hx, cx = r(T, B_, i), r(L, B_, H), r(L, B_, H)
    ws = []
    for k in range(L):
        ws += [r(G, i if k == 0 else H, scale=0.4), r(G, H, scale=0.4)]
        if bias:
            ws += [r(G, scale=0.4), r(G, scale=0.4)]
    masks = [torch.rand(T, B_, H, generator=g) >= p for _ in range(L - 1)] if p else []
    return x, hx, cx, ws, masks


def _pytorch(cell, x, hx, cx, ws, bias, p, masks, grads):
    """The stack layer by layer through PyTorch's RNN (autograd), with the
    masks applied as dropout applies them."""
    L = hx.shape[0]
    per = 4 if bias else 2
    ins = [t.clone().requires_grad_() for t in (x, hx, cx, *ws)]
    xx, hh, cc, *ps = ins
    inp, hs, cs = xx, [], []
    for k in range(L):
        w = ps[k * per:(k + 1) * per]
        if cell == "lstm":
            y, h, c = torch._VF.lstm(inp, (hh[k:k + 1], cc[k:k + 1]), w, bias, 1, 0.0, True, False, False)
            cs.append(c[0])
        else:
            y, h = torch._VF.gru(inp, hh[k:k + 1], w, bias, 1, 0.0, True, False, False)
        hs.append(h[0])
        inp = y * masks[k] / (1 - p) if masks and k < L - 1 else y
    outs = [y, torch.stack(hs)] + ([torch.stack(cs)] if cell == "lstm" else [])
    if cell != "lstm":
        ins.pop(2)
    got = torch.autograd.grad(outs, ins, [g for g in grads[:len(outs)]], allow_unused=True)
    return [o.detach() for o in outs], list(got)


CASES = list(itertools.product(("lstm", "gru"), (2, 3), (1, 5, 17, 64), (True, False), (0.0, 0.4)))


@pytest.mark.parametrize("cell,L,T,bias,p", CASES, ids=str)
def test_matches_pytorch(cell, L, T, bias, p):
    B_, i, H = 3, 4, 5
    x, hx, cx, ws, masks = _stack(cell, L, T, B_, i, H, bias, p)
    go, gh, gc = torch.randn(T, B_, H, dtype=f64), torch.randn(L, B_, H, dtype=f64), torch.randn(L, B_, H, dtype=f64)
    want, wgrads = _pytorch(cell, x, hx, cx, ws, bias, p, masks, (go, gh, gc))
    if cell == "lstm":
        out, hy, cy, ys, cs, wsp = natives.lstm_stack(x, hx, cx, ws, bias, p, masks)
        got = [out, hy, cy]
        gx, ghx, gcx, gw = natives.lstm_stack_backward(go, gh, gc, x, hx, cx, ws, bias, p, masks, out, ys, cs, wsp)
        ggot = [gx, ghx, gcx, *gw]
        assert cs.shape == (L, T, B_, H) and wsp.shape == (L, T, B_, 4 * H)
    else:
        out, hy, ys, wsp = natives.gru_stack(x, hx, ws, bias, p, masks)
        got = [out, hy]
        gx, ghx, gw = natives.gru_stack_backward(go, gh, x, hx, ws, bias, p, masks, out, ys, wsp)
        ggot = [gx, ghx, *gw]
        assert wsp.shape == (L, T, B_, 5 * H)
    assert ys.shape == (L - 1, T, B_, H)
    for a, b in zip(got + ggot, want + wgrads, strict=True):
        assert a.is_contiguous() and a.dtype == b.dtype and a.shape == b.shape
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_missing_output_gradients_count_as_zero(cell):
    L, T, B_, i, H = 3, 9, 2, 3, 4
    x, hx, cx, ws, masks = _stack(cell, L, T, B_, i, H, p=0.3)
    z, zh = torch.zeros(T, B_, H, dtype=f64), torch.zeros(L, B_, H, dtype=f64)
    if cell == "lstm":
        out, _, _, ys, cs, wsp = natives.lstm_stack(x, hx, cx, ws, True, 0.3, masks)
        a = natives.lstm_stack_backward(None, None, None, x, hx, cx, ws, True, 0.3, masks, out, ys, cs, wsp)
        b = natives.lstm_stack_backward(z, zh, zh, x, hx, cx, ws, True, 0.3, masks, out, ys, cs, wsp)
    else:
        out, _, ys, wsp = natives.gru_stack(x, hx, ws, True, 0.3, masks)
        a = natives.gru_stack_backward(None, None, x, hx, ws, True, 0.3, masks, out, ys, wsp)
        b = natives.gru_stack_backward(z, zh, x, hx, ws, True, 0.3, masks, out, ys, wsp)
    for u, v in zip(a[:-1], b[:-1]):
        assert not u.any() and not v.any()
    assert all(not t.any() for t in a[-1] + b[-1])


def test_same_as_one_layer_at_a_time_for_the_first_layer():
    """Layer 0 projects its whole input at once, as reflop.lstm does: its
    results are reflop.lstm's bit for bit (on a GPU the layers above project
    chunk by chunk, which rounds differently in the last bits)."""
    x, hx, cx, ws, _ = _stack("lstm", 2, 40, 3, 4, 5, dt=f32)
    st = natives.lstm_stack(x, hx, cx, ws, True, 0.0, [])
    one = natives.lstm(x, hx[0], cx[0], *ws[:4])
    assert torch.equal(st[3][0], one[0]) and torch.equal(st[4][0], one[3]) and torch.equal(st[5][0], one[4])


def test_bad_runtime_dropout_is_refused_not_used():
    """dropout can be a runtime scalar, which V4 sees as a placeholder: the
    loop refuses a value outside (0, 1) before using it."""
    x, hx, cx, ws, masks = _stack("lstm", 2, 4, 2, 3, 5, dt=f32, p=0.5)
    for p in (1.0, 0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="dropout"):
            natives.lstm_stack(x, hx, cx, ws, True, p, masks)
    natives.lstm_stack(x, hx, cx, ws, True, 0.5, masks)


def test_cpu_stacks_never_overlap():
    prev = natives.OVERLAP
    natives.OVERLAP = True
    try:
        assert natives._streams(torch.zeros(1), 3) is None
    finally:
        natives.OVERLAP = prev


# ---------------------------------------------------------------- through the worker


def _tl(*idx):
    return gpb.Arg(tensors=gpb.TensorList(items=[gpb.ValueRef(graph_input=i) for i in idx]))


def _lstm_stack_graph(s, dt, L, T, B_, i, H, bias=True, p=0.0, dropout=None, shapes=None, mask_dt=torch.bool):
    G, per = 4 * H, (4 if bias else 2)
    ins = [(dt, (T, B_, i)), (dt, (L, B_, H)), (dt, (L, B_, H))]
    for k in range(L):
        ins += [(dt, (G, i if k == 0 else H)), (dt, (G, H))] + ([(dt, (G,)), (dt, (G,))] if bias else [])
    nm = (L - 1) if p else 0
    ins += [(mask_dt, (T, B_, H))] * nm
    for k, shape in (shapes or {}).items():
        ins[k] = (ins[k][0], shape)
    w = _tl(*range(3, 3 + L * per))
    m = _tl(*range(3 + L * per, 3 + L * per + nm))
    args = [tin(0), tin(1), tin(2), w, B(bias), dropout if dropout is not None else F(p), m]
    outs = [(dt, (T, B_, H)), (dt, (L, B_, H)), (dt, (L, B_, H)), (dt, (L - 1, T, B_, H)), (dt, (L, T, B_, H)),
            (dt, (L, T, B_, G))]
    return graph(s, ins, [("reflop.lstm_stack.default", args)], outs, outputs=[(0, k) for k in range(6)])


def test_lstm_stack_runs_through_the_worker():
    s = make_session("cpu")
    L, T, B_, i, H, p = 3, 11, 2, 4, 5, 0.25
    x, hx, cx, ws, masks = _stack("lstm", L, T, B_, i, H, dt=f32, p=p)
    r = run(s, _lstm_stack_graph(s, f32, L, T, B_, i, H, p=p), [x, hx, cx, *ws, *masks])
    assert isinstance(r, cpb.ExecuteResult), r
    for got, want in zip(r.returned, natives.lstm_stack(x, hx, cx, ws, True, p, masks)):
        assert torch.equal(decode(got), want)


def test_gru_stack_backward_runs_through_the_worker():
    s = make_session("cpu")
    L, T, B_, i, H = 2, 9, 3, 4, 5
    x, hx, _, ws, _ = _stack("gru", L, T, B_, i, H, dt=f32)
    out, hy, ys, wsp = natives.gru_stack(x, hx, ws, True, 0.0, [])
    go = torch.randn(T, B_, H)
    ins = [(f32, (T, B_, H)), (f32, (T, B_, i)), (f32, (L, B_, H))]
    ins += [(f32, tuple(w.shape)) for w in ws] + [(f32, (T, B_, H)), (f32, (L - 1, T, B_, H)), (f32, (L, T, B_, 5 * H))]
    nw = len(ws)
    args = [tin(0), NONE, tin(1), tin(2), _tl(*range(3, 3 + nw)), B(True), F(0.0), _tl(), tin(3 + nw), tin(4 + nw),
            tin(5 + nw)]
    outs = [(f32, (T, B_, i)), (f32, (L, B_, H))] + [(f32, tuple(w.shape)) for w in ws]
    g = graph(s, ins, [("reflop.gru_stack_backward.default", args)], outs, outputs=[(0, k) for k in range(2 + nw)])
    r = run(s, g, [go, x, hx, *ws, out, ys, wsp])
    assert isinstance(r, cpb.ExecuteResult), r
    gx, ghx, gw = natives.gru_stack_backward(go, None, x, hx, ws, True, 0.0, [], out, ys, wsp)
    for got, want in zip(r.returned, [gx, ghx, *gw]):
        assert torch.equal(decode(got), want)


def test_runtime_dropout_scalar_checked_in_the_loop():
    """A graph whose dropout is a runtime scalar passes V4 (it sees a
    placeholder); a bad value fails that execute and the worker serves on."""
    s = make_session("cpu")
    L, T, B_, i, H = 2, 4, 2, 3, 5
    x, hx, cx, ws, masks = _stack("lstm", L, T, B_, i, H, dt=f32, p=0.5)
    g = _lstm_stack_graph(s, f32, L, T, B_, i, H, p=0.5, dropout=gpb.Arg(tensor=gpb.ValueRef(graph_input=3 + 4 * L + 1)))
    g.inputs.append(gpb.GraphInput(kind=gpb.GraphInput.KIND_SCALAR, meta=gpb.TensorMeta(dtype=gpb.DTYPE_FLOAT64)))
    h = register(s, g).graph_registered.graph_hash
    from helpers import call, tensor_binding

    def ex(p):
        e = cpb.Execute(graph_hash=h)
        for t in (x, hx, cx, *ws, *masks):
            e.bindings.append(tensor_binding(t))
        e.bindings.append(cpb.Binding(scalar=cpb.InlineScalar(f=p)))
        for _ in g.outputs:
            e.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN))
        return call(s, cpb.Envelope(request_id=2, execute=e))[0]

    bad = ex(1.0)
    assert bad.WhichOneof("body") == "error" and "dropout" in bad.error.message, bad
    assert ex(0.5).WhichOneof("body") == "execute_result"


def test_forged_states_give_wrong_gradients_only():
    s = make_session("cpu")
    L, T, B_, i, H = 2, 6, 2, 3, 4
    x, hx, cx, ws, _ = _stack("lstm", L, T, B_, i, H, dt=f32)
    for v in (float("nan"), float("inf"), -3e38, 0.0):
        y = torch.full((T, B_, H), v)
        out = natives.lstm_stack_backward(y, None, None, x, hx, cx, ws, True, 0.0, [], y, torch.full((L - 1, T, B_, H), v),
                                          torch.full((L, T, B_, H), v), torch.full((L, T, B_, 4 * H), v))
        assert out[0].shape == (T, B_, i)
    assert isinstance(run(s, _lstm_stack_graph(s, f32, L, T, B_, i, H), [x, hx, cx, *ws]), cpb.ExecuteResult)


BAD = {
    "one layer": {"L": 1},
    "17 layers": {"L": 17},
    "layer 1 takes the input's width": {"shapes": {7: (20, 3)}},
    "w_hh hidden": {"shapes": {4: (20, 6)}},
    "hx layers": {"shapes": {1: (3, 2, 5)}},
    "cx batch": {"shapes": {2: (2, 3, 5)}},
    "bias shape": {"shapes": {5: (21,)}},
    "mask shape": {"p": 0.5, "shapes": {11: (4, 2, 6)}},
    "mask dtype": {"p": 0.5, "mask_dt": f32},
    "empty sequence": {"T": 0},
}


@pytest.mark.parametrize("case", list(BAD))
def test_bad_stacks_rejected_before_any_kernel(case):
    s = make_session("cpu")
    kw = dict(L=2, T=4, B_=2, i=3, H=5)
    kw.update({k: v for k, v in BAD[case].items() if k in kw})
    rest = {k: v for k, v in BAD[case].items() if k not in kw}
    err = register(s, _lstm_stack_graph(s, f32, **kw, **rest)).error
    assert err.code in (cpb.ERROR_INVALID_GRAPH, cpb.ERROR_SHAPE_MISMATCH), err.message
    assert err.stage in (cpb.STAGE_V3_SCHEMA, cpb.STAGE_V4_META), cpb.ValidationStage.Name(err.stage)


def test_weights_and_masks_counts_checked():
    s = make_session("cpu")
    g = _lstm_stack_graph(s, f32, 2, 4, 2, 3, 5)
    g.nodes[0].args[4].CopyFrom(B(False))  # 8 weights but has_biases false
    assert "weights must hold 4" in register(s, g).error.message
    g = _lstm_stack_graph(s, f32, 3, 4, 2, 3, 5, p=0.5)
    del g.nodes[0].args[6].tensors.items[1]  # one mask for three layers
    assert "masks must be empty or hold 2" in register(s, g).error.message


def test_flops_and_workspace_count_every_layer():
    class Op:
        cost = "rnn"

    class Node:
        op = Op()

    T, B_, i, H, L = 7, 3, 5, 4, 3
    G = 4 * H
    x, hx = torch.empty(T, B_, i, device="meta"), torch.empty(L, B_, H, device="meta")
    Node.op.name = "reflop.lstm_stack.default"
    f = cost.node_flops(Node, [x, hx, hx], [])
    want = sum(2 * T * B_ * G * ((i if k == 0 else H) + H) + 10 * T * B_ * G for k in range(L))
    assert f == want
    w3 = cost.WORKSPACE[Node.op.name](Node, [x, hx, hx], [], "cuda")
    w2 = cost.WORKSPACE[Node.op.name](Node, [x, hx[:2], hx[:2]], [], "cuda")
    assert w3 - w2 >= (16 << 20) + cost.GEMM_WORKSPACE  # one more layer: its own stream's cuBLAS workspace
    assert cost.WORKSPACE[Node.op.name](Node, [x, hx, hx], [], "cpu") == w3 - L * cost.GEMM_WORKSPACE


def test_stack_layers_of_a_program():
    s = make_session("cpu")
    r = register(s, _lstm_stack_graph(s, f32, 3, 4, 2, 3, 5))
    prog = s.programs[r.graph_registered.graph_hash]
    s.executor.compile(prog)
    assert natives.stack_layers(prog) == 3


def test_capability_gates_both_devices():
    from reflop_worker.core import enabled_ops

    ids = {NAME[n] for n in OPS}
    assert ids <= set(enabled_ops(torch.device("cpu"), ["rnn_sequence"], None))
    assert not ids & set(enabled_ops(torch.device("cpu"), [], None))
