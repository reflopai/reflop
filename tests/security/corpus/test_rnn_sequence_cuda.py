# SPDX-License-Identifier: Apache-2.0
"""reflop.lstm / reflop.gru on a GPU (ADR-077).

- The loop takes PyTorch's fused cell kernels when the session has them and
  writes the cells out otherwise (the Owner's rnn_fused off); both agree
  with a float64 CPU reference for every dtype.
- V5's estimate covers the memory the loop really uses, fused or not, with
  contiguous and strided arguments.
- Raw graphs run through a CUDA worker, forged states included, and the
  device stays healthy.
- The client records one node per layer on a GPU session; captured training
  replays the step as a CUDA graph (ADR-076) bit for bit like without one.

Needs CUDA.
"""

from __future__ import annotations

import itertools

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

DEV = torch.device("cuda")
TOL = {torch.float16: 2e-2, torch.bfloat16: 6e-2, torch.float32: 2e-5, torch.float64: 1e-12}


@pytest.fixture
def fused():
    from reflop_worker import natives

    prev = natives.RNN_FUSED
    yield natives
    natives.RNN_FUSED = prev


def _layer(cell, T, B, i, H, dt, seed=0, device=DEV):
    g = torch.Generator().manual_seed(seed)
    G = (4 if cell == "lstm" else 3) * H

    def r(*s, scale=1.0):
        return (torch.randn(*s, generator=g, dtype=torch.float64) * scale).to(device, dt)

    return r(T, B, i), r(B, H), r(B, H), [r(G, i, scale=0.3), r(G, H, scale=0.3), r(G, scale=0.3), r(G, scale=0.3)]


def _both(n, cell, x, h, c, w, reverse, grads):
    if cell == "lstm":
        y, hy, cy, cs, ws = n.lstm(x, h, c, *w, reverse)
        return (y, hy, cy, *n.lstm_backward(*grads, x, h, c, w[0], w[1], y, cs, ws, reverse))
    y, hy, ws = n.gru(x, h, *w, reverse)
    return (y, hy, *n.gru_backward(*grads[:2], x, h, w[0], w[1], y, ws, reverse))


@pytest.mark.parametrize("dt", list(TOL), ids=str)
@pytest.mark.parametrize("cell", ["lstm", "gru"])
@pytest.mark.parametrize("fused_cells", [True, False])
def test_matches_a_float64_reference(fused, dt, cell, fused_cells):
    fused.RNN_FUSED = fused_cells
    T, B, i, H = 7, 5, 6, 16
    for reverse in (False, True):
        x, h, c, w = _layer(cell, T, B, i, H, dt)
        gr = [torch.randn(T, B, H, dtype=torch.float64).to(DEV, dt), torch.randn(B, H).to(DEV, dt),
              torch.randn(B, H).to(DEV, dt)]
        got = _both(fused, cell, x, h, c, w, reverse, gr)
        fused.RNN_FUSED = False
        want = _both(fused, cell, *(t.cpu().double() for t in (x, h, c)), [t.cpu().double() for t in w], reverse,
                     [t.cpu().double() for t in gr])
        fused.RNN_FUSED = fused_cells
        for k, (a, b) in enumerate(zip(got, want)):
            assert a.dtype == dt and a.is_contiguous() and a.shape == b.shape, k
            err = float((a.cpu().double() - b).abs().max() / b.abs().max().clamp_min(1e-30))
            assert err < TOL[dt], (k, err)


WS_SHAPES = [(64, 128, 32, 128), (64, 8, 32, 128), (1, 64, 16, 256), (200, 4, 64, 64), (16, 512, 3, 32)]


@pytest.mark.parametrize("cell", ["lstm", "gru"])
@pytest.mark.parametrize("shape", WS_SHAPES, ids=str)
def test_v5_estimate_covers_the_loop(fused, cell, shape):
    from reflop_worker import cost

    T, B, i, H = shape
    for fused_cells, strided, dt in itertools.product((True, False), (False, True), (torch.float32, torch.float16)):
        fused.RNN_FUSED = fused_cells
        x, h, c, w = _layer(cell, T, B, i, H, dt)
        if strided:
            x = x.transpose(0, 1).contiguous().transpose(0, 1)
        fwd = fused.lstm if cell == "lstm" else fused.gru
        args = (x, h, c, *w) if cell == "lstm" else (x, h, *w)
        names = (f"reflop.{cell}.default", f"reflop.{cell}_backward.default")
        y = fwd(*args)
        gy = torch.ones_like(y[0])
        if strided:
            gy = gy.transpose(0, 1).contiguous().transpose(0, 1)
        bargs = ((gy, None, None, x, h, c, w[0], w[1], y[0], y[3], y[4]) if cell == "lstm"
                 else (gy, None, x, h, w[0], w[1], y[0], y[2]))
        for name, f, a in ((names[0], fwd, args), (names[1], getattr(fused, f"{cell}_backward"), bargs)):
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            outs = f(*a)
            torch.cuda.synchronize()
            used = torch.cuda.max_memory_allocated() - base - sum(t.numel() * t.element_size() for t in outs)
            metas = [t.to("meta") if isinstance(t, torch.Tensor) else t for t in (*a, False)]

            class Node:
                class op:  # noqa: N801
                    pass
            Node.op.name = name
            est = cost.WORKSPACE[name](Node, metas, [t.to("meta") for t in outs], "cuda")
            assert used <= est, f"{name} fused={fused_cells} strided={strided} {dt}: {used} > {est}"
            del outs


# ---------------------------------------------------------------- through a CUDA worker


def _session(without=()):
    from helpers import NAME
    from reflop.connection import default_limits
    from reflop_worker._pb import capabilities_pb2 as kpb
    from reflop_worker._pb import graph_pb2 as gpb
    from reflop_worker._pb import worker_pb2 as wpb
    from reflop_worker.core import Session

    init = wpb.WorkerInit(seed=0)
    init.device.kind = gpb.DEVICE_CUDA
    init.limits.CopyFrom(default_limits(kpb))
    if without:
        init.enabled_op_ids.extend(i for n, i in NAME.items() if n not in without)
    return Session(init)


@pytest.mark.parametrize("cells", ["fused", "off"])
def test_raw_graphs_run_on_a_cuda_worker(cells):
    from helpers import B, decode, graph, run, tin
    from reflop_worker import natives
    from reflop_worker._pb import compute_pb2 as cpb

    s = _session(natives.RNN_CELL_OPS if cells == "off" else ())
    assert natives.RNN_FUSED == (cells == "fused")
    T, B_, i, H = 9, 4, 6, 8
    dt = torch.float32
    x, h, c, w = (t.cpu() if isinstance(t, torch.Tensor) else [u.cpu() for u in t] for t in _layer("lstm", T, B_, i, H, dt))
    G = 4 * H
    ins = [(dt, (T, B_, i)), (dt, (B_, H)), (dt, (B_, H)), (dt, (G, i)), (dt, (G, H)), (dt, (G,)), (dt, (G,))]
    outs = [(dt, (T, B_, H)), (dt, (B_, H)), (dt, (B_, H)), (dt, (T, B_, H)), (dt, (T, B_, G))]
    g = graph(s, ins, [("reflop.lstm.default", [tin(k) for k in range(7)] + [B(True)])], outs,
              outputs=[(0, k) for k in range(5)])
    r = run(s, g, [x, h, c, *w])
    assert isinstance(r, cpb.ExecuteResult), r
    want = natives.lstm(*(t.cuda() for t in (x, h, c, *w)), True)
    for got, wt in zip(r.returned, want):
        assert torch.equal(decode(got), wt.cpu())
    # Forged states: wrong gradients, nothing else; the device stays healthy.
    bins = [(dt, (T, B_, H)), *ins[:5], (dt, (T, B_, H)), (dt, (T, B_, H)), (dt, (T, B_, G))]
    bouts = [(dt, (T, B_, i)), (dt, (B_, H)), (dt, (B_, H)), (dt, (G, i)), (dt, (G, H)), (dt, (G,)), (dt, (G,))]
    bg = graph(s, bins, [("reflop.lstm_backward.default", [tin(0), *[gpb_none()] * 2, *[tin(k) for k in range(1, 9)],
                                                           B(False)])], bouts, outputs=[(0, k) for k in range(7)])
    for v in (float("nan"), float("inf"), -3e38, 0.0):
        r = run(s, bg, [torch.randn(T, B_, H), x, h, c, w[0], w[1], torch.randn(T, B_, H), torch.full((T, B_, H), v),
                        torch.full((T, B_, G), v)])
        assert isinstance(r, cpb.ExecuteResult), (v, r)
        torch.cuda.synchronize()
    assert isinstance(run(s, g, [x, h, c, *w]), cpb.ExecuteResult)


def gpb_none():
    from helpers import NONE

    return NONE


# ---------------------------------------------------------------- the client on a GPU session


class _Ops(torch.utils._python_dispatch.TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.n: dict = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.n[str(func)] = self.n.get(str(func), 0) + 1
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_client_records_one_node_per_layer(cell):
    import reflop

    dev = reflop.device(index=81, local="cuda")
    try:
        torch.manual_seed(0)
        # Bidirectional: one reflop.lstm_bidir node per layer, both directions
        # in it (ADR-098; a unidirectional stack is one reflop.lstm_stack
        # node, test_rnn_stack_cuda.py).
        m = (torch.nn.LSTM if cell == "lstm" else torch.nn.GRU)(32, 128, num_layers=2, batch_first=True,
                                                                  bidirectional=True)
        r = (torch.nn.LSTM if cell == "lstm" else torch.nn.GRU)(32, 128, num_layers=2, batch_first=True,
                                                                  bidirectional=True)
        r.load_state_dict(m.state_dict())
        r.to(dev)
        x = torch.randn(16, 64, 32)
        ops = _Ops()
        with ops:
            y = r(x.to(dev))[0]
            y.pow(2).mean().backward()
        assert ops.n.get(f"reflop.{cell}_bidir.default") == 2, ops.n
        assert ops.n.get(f"reflop.{cell}_bidir_backward.default") == 2, ops.n
        assert f"reflop.{cell}.default" not in ops.n, ops.n  # no per-direction nodes
        # A float64 CPU reference: a local CUDA backward fails once the reflop
        # device is registered (BUGS.md #28, GH#55).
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
    from reflop_worker import cudagraphs

    monkeypatch.setenv("REFLOP_LOCAL_CUDA_GRAPHS", "1" if graphs else "0")
    dev = reflop.device(index=index, local="cuda")
    torch.manual_seed(0)
    net = torch.nn.ModuleDict({"rnn": (torch.nn.LSTM if cell == "lstm" else torch.nn.GRU)(8, 16, batch_first=True),
                               "out": torch.nn.Linear(16, 5)}).to(dev)
    opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9)
    x, y = torch.randn(4, 6, 8).to(dev), torch.randint(0, 5, (4,)).to(dev)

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
    return losses, params, used


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_captured_training_replays_as_a_cuda_graph(cell, monkeypatch):
    """A program with a reflop.lstm/gru node is launch-bound however few
    nodes it has, so E2 records it (cudagraphs.eligible), bit for bit."""
    import reflop

    try:
        l0, p0, used0 = _train(82, False, cell, monkeypatch)
        l1, p1, used1 = _train(83, True, cell, monkeypatch)
    finally:
        reflop.close()
    assert used1 and not used0
    assert l0 == l1
    assert all(torch.equal(a, b) for a, b in zip(p0, p1))
