# SPDX-License-Identifier: Apache-2.0
"""reflop.lstm_stack / reflop.gru_stack on a GPU (ADR-078).

- Inside a CUDA graph's capture (natives.OVERLAP) the layers run on streams
  of their own, a chunk behind the layer below; everywhere else one after
  another. Both give the same results bit for bit, eager or replayed.
- V5's estimate covers the memory the stack uses, overlapped or not.
- The side streams are made before a capture and are never the capture's.
- The client records one node each way on a GPU session, and captured
  training replays it as a CUDA graph (ADR-076) with the layers overlapped,
  bit for bit like without a graph.

Needs CUDA.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

DEV = torch.device("cuda", 0)
aten = torch.ops.aten


@pytest.fixture
def n():
    from reflop_worker import natives

    prev = natives.RNN_FUSED, natives.OVERLAP
    natives.RNN_FUSED = True
    yield natives
    natives.RNN_FUSED, natives.OVERLAP = prev


def _setup(cell, L, T, B, i, H, p, dt=torch.float32, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    G = (4 if cell == "lstm" else 3) * H

    def r(*s, scale=1.0):
        return (torch.randn(*s, generator=g, device=DEV) * scale).to(dt)

    x, hx, cx = r(T, B, i), r(L, B, H), r(L, B, H)
    ws = []
    for k in range(L):
        ws += [r(G, i if k == 0 else H, scale=0.2), r(G, H, scale=0.2), r(G, scale=0.2), r(G, scale=0.2)]
    masks = [torch.rand(T, B, H, generator=g, device=DEV) >= p for _ in range(L - 1)] if p else []
    return x, hx, cx, ws, masks, r(T, B, H), r(L, B, H)


def _step(n, cell, x, hx, cx, ws, masks, go, gh, p):
    if cell == "lstm":
        o = n.lstm_stack(x, hx, cx, ws, True, p, masks)
        return list(o) + [*n.lstm_stack_backward(go, gh, gh, x, hx, cx, ws, True, p, masks, o[0], o[3], o[4], o[5])]
    o = n.gru_stack(x, hx, ws, True, p, masks)
    return list(o) + [*n.gru_stack_backward(go, gh, x, hx, ws, True, p, masks, o[0], o[2], o[3])]


def _flat(r):
    out = []
    for t in r:
        out += _flat(t) if isinstance(t, (list, tuple)) else [t]
    return out


def _graph(f):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            f()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        res = f()
    g.replay()
    torch.cuda.synchronize()
    return _flat(res), s


@pytest.mark.parametrize("cell", ["lstm", "gru"])
@pytest.mark.parametrize("L,T,p", [(2, 64, 0.0), (3, 17, 0.3), (4, 5, 0.5), (2, 1, 0.0)], ids=str)
def test_overlap_changes_nothing_but_the_streams(n, cell, L, T, p):
    args = _setup(cell, L, T, 8, 16, 32, p)
    n.OVERLAP = False
    ref = _flat(_step(n, cell, *args, p))
    plain, s = _graph(lambda: _step(n, cell, *args, p))
    n.prepare_streams(DEV, L - 1, avoid=[s])
    n.OVERLAP = True
    eager = _flat(_step(n, cell, *args, p))
    over, _ = _graph(lambda: _step(n, cell, *args, p))
    n.OVERLAP = False
    for name, got in (("graph", plain), ("overlapped eager", eager), ("overlapped graph", over)):
        assert len(got) == len(ref)
        assert all(torch.equal(a, b) for a, b in zip(got, ref)), name


def test_side_streams_are_made_once_and_never_the_avoided_ones(n):
    cap = torch.cuda.Stream()
    n.prepare_streams(DEV, 3, avoid=[cap, torch.cuda.current_stream()])
    have = list(n.SIDE[0])
    handles = {s.cuda_stream for s in have}
    assert len(handles) == len(have) >= 3
    assert cap.cuda_stream not in handles and torch.cuda.current_stream().cuda_stream not in handles
    n.prepare_streams(torch.device("cuda"), 2)  # an index-less device is the current one
    assert n.SIDE[0][:len(have)] == have


def _measure(name, f, ins):
    """Bytes f allocates beyond its outputs, and V5's estimate for it."""
    from reflop_worker import cost

    f()  # warm: each stream's first use
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    outs = _flat(f())
    torch.cuda.synchronize()
    used = torch.cuda.max_memory_allocated() - base - sum(t.numel() * t.element_size() for t in outs)

    class Node:
        class op:  # noqa: N801
            pass

    Node.op.name = name
    return used, cost.WORKSPACE[name](Node, [t.to("meta") for t in ins], [], "cuda")


@pytest.mark.parametrize("cell", ["lstm", "gru"])
@pytest.mark.parametrize("shape", [(64, 128, 32, 128, 2), (64, 8, 32, 128, 3), (16, 256, 64, 64, 2)], ids=str)
@pytest.mark.parametrize("overlap,p", [(False, 0.0), (True, 0.0), (True, 0.3)], ids=str)
def test_v5_estimate_covers_the_stack(n, cell, shape, overlap, p):
    T, B, i, H, L = shape
    n.prepare_streams(DEV, L - 1, avoid=[torch.cuda.current_stream()])
    x, hx, cx, ws, masks, go, gh = _setup(cell, L, T, B, i, H, p)
    n.OVERLAP = overlap
    if cell == "lstm":
        o = n.lstm_stack(x, hx, cx, ws, True, p, masks)
        cases = [("reflop.lstm_stack.default", lambda: n.lstm_stack(x, hx, cx, ws, True, p, masks), [x, hx, cx]),
                 ("reflop.lstm_stack_backward.default",
                  lambda: n.lstm_stack_backward(go, gh, gh, x, hx, cx, ws, True, p, masks, o[0], o[3], o[4], o[5]),
                  [go, gh, gh, x, hx, cx])]
    else:
        o = n.gru_stack(x, hx, ws, True, p, masks)
        cases = [("reflop.gru_stack.default", lambda: n.gru_stack(x, hx, ws, True, p, masks), [x, hx]),
                 ("reflop.gru_stack_backward.default",
                  lambda: n.gru_stack_backward(go, gh, x, hx, ws, True, p, masks, o[0], o[2], o[3]), [go, gh, x, hx])]
    for name, f, ins in cases:
        used, est = _measure(name, f, ins)
        assert used <= est, f"{name}: {used} > {est}"


# ---------------------------------------------------------------- the client on a GPU session


class _Ops(torch.utils._python_dispatch.TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.n: dict = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.n[str(func)] = self.n.get(str(func), 0) + 1
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_client_records_one_stack_node(cell):
    import reflop

    dev = reflop.device(index=91, local="cuda")
    try:
        torch.manual_seed(0)
        mk = torch.nn.LSTM if cell == "lstm" else torch.nn.GRU
        m = mk(32, 64, num_layers=3, batch_first=True)
        r = mk(32, 64, num_layers=3, batch_first=True)
        r.load_state_dict(m.state_dict())
        r.to(dev)
        x = torch.randn(8, 40, 32)
        ops = _Ops()
        with ops:
            y = r(x.to(dev))[0]
            y.pow(2).mean().backward()
        assert ops.n.get(f"reflop.{cell}_stack.default") == 1, ops.n
        assert ops.n.get(f"reflop.{cell}_stack_backward.default") == 1, ops.n
        # A float64 CPU reference (a local CUDA backward fails once the reflop
        # device is registered, BUGS.md #28).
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
    net = torch.nn.ModuleDict({"rnn": mk(8, 16, num_layers=3, dropout=0.3, batch_first=True),
                               "out": torch.nn.Linear(16, 5)}).to(dev)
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
def test_captured_training_overlaps_layers_bit_for_bit(cell, monkeypatch):
    """A 3-layer stack with dropout between layers: the program is recorded
    as a CUDA graph with the layers overlapped, and trains exactly like the
    same program without a graph."""
    import reflop

    try:
        l0, p0, used0 = _train(92, False, cell, monkeypatch)
        l1, p1, used1 = _train(93, True, cell, monkeypatch)
    finally:
        reflop.close()
    assert used1 and not used0
    assert l0 == l1
    assert all(torch.equal(a, b) for a, b in zip(p0, p1))


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_replays_race_nothing(n, cell):
    """The masks and zero states made inside the graph just before the
    stack, then 150 replays with new input, each checked against the loop
    run eagerly on that replay's masks. A tensor made on one stream and
    dropped while another still read it (the LSTM backward's zero cell
    gradient, made on the current stream) let the current stream overwrite
    it under the side stream: about 1 replay in 4 differed."""
    L, T, B, i, H, p = 3, 12, 4, 8, 16, 0.3
    x, _, _, ws, _, _, _ = _setup(cell, L, T, B, i, H, p)
    lstm = cell == "lstm"

    def stack(x, hx, cx, masks):
        if lstm:
            o = n.lstm_stack(x, hx, cx, ws, True, p, masks)
            g = n.lstm_stack_backward(o[0] * 1.5, None, None, x, hx, cx, ws, True, p, masks, o[0], o[3], o[4], o[5])
        else:
            o = n.gru_stack(x, hx, ws, True, p, masks)
            g = n.gru_stack_backward(o[0] * 1.5, None, x, hx, ws, True, p, masks, o[0], o[2], o[3])
        return _flat([o, g])

    def f():
        z = torch.zeros(T, B, H, device=DEV)
        masks = [aten.native_dropout(z, p, True)[1] for _ in range(L - 1)]
        zs = torch.zeros(L, B, H, device=DEV)
        return masks, stack(x * 1.0, zs, torch.zeros(L, B, H, device=DEV), masks)

    s = torch.cuda.Stream()
    n.prepare_streams(DEV, L - 1, avoid=[s, torch.cuda.current_stream()])
    n.OVERLAP = True
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            f()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        masks, res = f()
    n.OVERLAP = False
    for it in range(150):
        with torch.no_grad():
            x.copy_(torch.randn_like(x))
        g.replay()
        torch.cuda.synchronize()
        zs = torch.zeros(L, B, H, device=DEV)
        ref = stack(x, zs, zs.clone(), [m.clone() for m in masks])
        assert all(torch.equal(a, b) for a, b in zip(res, ref)), f"replay {it}"
