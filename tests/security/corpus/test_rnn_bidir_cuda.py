# SPDX-License-Identifier: Apache-2.0
"""reflop.lstm_bidir / reflop.gru_bidir on a GPU (GH#107).

- Inside a CUDA graph's capture (natives.OVERLAP) the reverse direction runs
  on a side stream next to the forward one; everywhere else one after the
  other. Both give the same results bit for bit, eager or replayed.
- V5's estimate covers the memory the layer uses, overlapped or not.
- The client records one node per layer each way on a GPU session, and
  captured training replays it as a CUDA graph (ADR-076) with the
  directions overlapped, bit for bit like without a graph.

Needs CUDA.
"""

from __future__ import annotations

import pytest
import torch
from test_rnn_stack_cuda import DEV, _flat, _graph, _measure, _Ops

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture
def n():
    from reflop_worker import natives

    prev = natives.RNN_FUSED, natives.OVERLAP
    natives.RNN_FUSED = True
    yield natives
    natives.RNN_FUSED, natives.OVERLAP = prev


def _setup(cell, T, B, i, H, dt=torch.float32, seed=0, bias=True):
    g = torch.Generator(device=DEV).manual_seed(seed)
    G = (4 if cell == "lstm" else 3) * H

    def r(*s, scale=1.0):
        return (torch.randn(*s, generator=g, device=DEV) * scale).to(dt)

    x, hx, cx = r(T, B, i), r(2, B, H), r(2, B, H)
    ws = []
    for _ in range(2):
        ws += [r(G, i, scale=0.2), r(G, H, scale=0.2)] + ([r(G, scale=0.2), r(G, scale=0.2)] if bias else [])
    return x, hx, cx, ws, r(T, B, 2 * H), r(2, B, H)


def _step(n, cell, x, hx, cx, ws, go, gh, bias=True):
    if cell == "lstm":
        o = n.lstm_bidir(x, hx, cx, ws, bias)
        return list(o) + [*n.lstm_bidir_backward(go, gh, gh, x, hx, cx, ws, bias, o[0], o[3], o[4])]
    o = n.gru_bidir(x, hx, ws, bias)
    return list(o) + [*n.gru_bidir_backward(go, gh, x, hx, ws, bias, o[0], o[2])]


@pytest.mark.parametrize("cell", ["lstm", "gru"])
@pytest.mark.parametrize("T,B,bias", [(64, 8, True), (17, 32, False), (1, 3, True), (5, 128, True)], ids=str)
def test_overlap_changes_nothing_but_the_streams(n, cell, T, B, bias):
    args = _setup(cell, T, B, 16, 32, bias=bias)
    n.OVERLAP = False
    ref = _flat(_step(n, cell, *args, bias=bias))
    plain, s = _graph(lambda: _step(n, cell, *args, bias=bias))
    n.prepare_streams(DEV, 1, avoid=[s])
    n.OVERLAP = True
    eager = _flat(_step(n, cell, *args, bias=bias))
    over, _ = _graph(lambda: _step(n, cell, *args, bias=bias))
    n.OVERLAP = False
    for name, got in (("graph", plain), ("overlapped eager", eager), ("overlapped graph", over)):
        assert len(got) == len(ref)
        assert all(torch.equal(a, b) for a, b in zip(got, ref)), name


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_same_as_one_node_per_direction_on_the_gpu(n, cell):
    """What the client recorded before (one node per direction and a cat)."""
    T, B, i, H = 33, 8, 16, 32
    x, hx, cx, ws, go, gh = _setup(cell, T, B, i, H)
    n.OVERLAP = False
    got = _flat(_step(n, cell, x, hx, cx, ws, go, gh))
    if cell == "lstm":
        f = [n.lstm(x, hx[d], cx[d], *ws[4 * d:4 * d + 4], reverse=d == 1) for d in range(2)]
        assert torch.equal(got[0], torch.cat([f[0][0], f[1][0]], 2))
        assert torch.equal(got[3], torch.stack([f[0][3], f[1][3]])) and torch.equal(got[4], torch.stack([f[0][4],
                                                                                                         f[1][4]]))
    else:
        f = [n.gru(x, hx[d], *ws[4 * d:4 * d + 4], reverse=d == 1) for d in range(2)]
        assert torch.equal(got[0], torch.cat([f[0][0], f[1][0]], 2))
        assert torch.equal(got[2], torch.stack([f[0][2], f[1][2]]))


@pytest.mark.parametrize("cell", ["lstm", "gru"])
@pytest.mark.parametrize("shape", [(64, 128, 32, 128), (64, 8, 32, 128), (16, 256, 64, 64)], ids=str)
@pytest.mark.parametrize("overlap", [False, True], ids=str)
def test_v5_estimate_covers_the_layer(n, cell, shape, overlap):
    T, B, i, H = shape
    n.prepare_streams(DEV, 1, avoid=[torch.cuda.current_stream()])
    x, hx, cx, ws, go, gh = _setup(cell, T, B, i, H)
    n.OVERLAP = overlap
    if cell == "lstm":
        o = n.lstm_bidir(x, hx, cx, ws, True)
        cases = [("reflop.lstm_bidir.default", lambda: n.lstm_bidir(x, hx, cx, ws, True), [x, hx, cx]),
                 ("reflop.lstm_bidir_backward.default",
                  lambda: n.lstm_bidir_backward(go, gh, gh, x, hx, cx, ws, True, o[0], o[3], o[4]),
                  [go, gh, gh, x, hx, cx])]
    else:
        o = n.gru_bidir(x, hx, ws, True)
        cases = [("reflop.gru_bidir.default", lambda: n.gru_bidir(x, hx, ws, True), [x, hx]),
                 ("reflop.gru_bidir_backward.default",
                  lambda: n.gru_bidir_backward(go, gh, x, hx, ws, True, o[0], o[2]), [go, gh, x, hx])]
    for name, f, ins in cases:
        used, est = _measure(name, f, ins)
        assert used <= est, f"{name}: {used} > {est}"


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_client_records_one_node_per_layer(cell):
    import reflop

    dev = reflop.device(index=94, local="cuda")
    try:
        torch.manual_seed(0)
        mk = torch.nn.LSTM if cell == "lstm" else torch.nn.GRU
        m = mk(32, 64, num_layers=2, bidirectional=True, batch_first=True)
        r = mk(32, 64, num_layers=2, bidirectional=True, batch_first=True)
        r.load_state_dict(m.state_dict())
        r.to(dev)
        x = torch.randn(8, 40, 32)
        ops = _Ops()
        with ops:
            y = r(x.to(dev))[0]
            y.pow(2).mean().backward()
        assert ops.n.get(f"reflop.{cell}_bidir.default") == 2, ops.n
        assert ops.n.get(f"reflop.{cell}_bidir_backward.default") == 2, ops.n
        assert not ops.n.get(f"reflop.{cell}.default"), ops.n
        m.double()
        yn = m(x.double())[0]
        yn.pow(2).mean().backward()
        assert float((y.cpu().double() - yn.detach()).abs().max()) < 1e-5
        for p, q in zip(m.parameters(), r.parameters()):
            assert float((q.grad.cpu().double() - p.grad).abs().max() / p.grad.abs().max()) < 1e-4
    finally:
        reflop.close()


def _train(index, graphs, cell, monkeypatch):
    import reflop
    from reflop import session
    from reflop_worker import cudagraphs, natives

    monkeypatch.setenv("REFLOP_LOCAL_CUDA_GRAPHS", "1" if graphs else "0")
    dev = reflop.device(index=index, local="cuda")
    torch.manual_seed(0)
    mk = torch.nn.LSTM if cell == "lstm" else torch.nn.GRU
    net = torch.nn.ModuleDict({"rnn": mk(8, 16, num_layers=2, dropout=0.3, bidirectional=True, batch_first=True),
                               "out": torch.nn.Linear(32, 5)}).to(dev)
    opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9)
    x, y = torch.randn(4, 12, 8).to(dev), torch.randint(0, 5, (4,)).to(dev)

    def step(x, y):
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(net["out"](net["rnn"](x)[0][:, -1]), y)
        loss.backward()
        opt.step()
        return loss

    f = reflop.capture(step)
    losses = [f(x, y).item() for _ in range(25)]
    params = [p.detach().cpu() for p in net.parameters()]
    w = session.by_index(index).conn.worker
    used = w.graphs is not None and any(e.state == cudagraphs.GRAPH for e in w.graphs.e.values())
    assert not natives.OVERLAP  # only during warm-up and capture
    return losses, params, used


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_captured_training_overlaps_directions_bit_for_bit(cell, monkeypatch):
    """Two bidirectional layers with dropout between them: recorded as a CUDA
    graph with the directions overlapped, trains exactly like without one."""
    import reflop

    try:
        l0, p0, used0 = _train(95, False, cell, monkeypatch)
        l1, p1, used1 = _train(96, True, cell, monkeypatch)
    finally:
        reflop.close()
    assert used1 and not used0
    assert l0 == l1
    assert all(torch.equal(a, b) for a, b in zip(p0, p1))


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_replays_race_nothing(n, cell):
    """Zero states made inside the graph just before the layer, then 150
    replays with new input, each checked against the layer run eagerly: a
    tensor one stream made and another dropped while still in use would
    show up as a replay that differs."""
    T, B, i, H = 12, 4, 8, 16
    x, _, _, ws, _, _ = _setup(cell, T, B, i, H)
    lstm = cell == "lstm"

    def layer(x, hx, cx):
        if lstm:
            o = n.lstm_bidir(x, hx, cx, ws, True)
            g = n.lstm_bidir_backward(o[0] * 1.5, None, None, x, hx, cx, ws, True, o[0], o[3], o[4])
        else:
            o = n.gru_bidir(x, hx, ws, True)
            g = n.gru_bidir_backward(o[0] * 1.5, None, x, hx, ws, True, o[0], o[2])
        return _flat([o, g])

    def f():
        return layer(x * 1.0, torch.zeros(2, B, H, device=DEV), torch.zeros(2, B, H, device=DEV))

    s = torch.cuda.Stream()
    n.prepare_streams(DEV, 1, avoid=[s, torch.cuda.current_stream()])
    n.OVERLAP = True
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            f()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        res = f()
    n.OVERLAP = False
    for it in range(150):
        with torch.no_grad():
            x.copy_(torch.randn_like(x))
        g.replay()
        torch.cuda.synchronize()
        zs = torch.zeros(2, B, H, device=DEV)
        ref = layer(x, zs, zs.clone())
        assert all(torch.equal(a, b) for a, b in zip(res, ref)), f"replay {it}"
