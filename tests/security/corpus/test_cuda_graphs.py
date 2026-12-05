# SPDX-License-Identifier: Apache-2.0
"""CUDA graph replay of captured programs (ADR-076).

The graph path must give the normal path's results bit for bit, consume the
random streams the same way, and run every per-execute check before every
replay (R7, I4): an index that is out of range on the hundredth execute is
refused exactly as on the first.
"""

from __future__ import annotations

import pytest
import torch
from helpers import NAME, B, I, call, graph, make_session, meta, register, tensor_binding, tin, tnode
from reflop_worker import cudagraphs
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker._pb import graph_pb2 as gpb
from test_corpus import expect, ok_after

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")

F32, I64 = torch.float32, torch.int64


@pytest.fixture
def keep(monkeypatch):
    """Record small programs, keep every graph whatever the timing says."""
    monkeypatch.setattr(cudagraphs, "MIN_NODES", 1)
    monkeypatch.setattr(cudagraphs, "TRIAL", 2)
    monkeypatch.setattr(cudagraphs, "MARGIN", float("inf"))
    monkeypatch.setattr(cudagraphs, "BUSY", 0.0)


def gsess():
    s = make_session("cuda")
    s.executor.graphs = s.graphs = cudagraphs.GraphCache(s.executor)
    s.graphs.busy = s.writer.busy
    return s


def ints(*v):
    return gpb.Arg(ints=gpb.Int64List(values=list(v)))


def execute(sess, h, inputs, nout=1):
    ex = cpb.Execute(graph_hash=h)
    for t in inputs:
        ex.bindings.append(tensor_binding(t))
    for _ in range(nout):
        ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN))
    e = call(sess, cpb.Envelope(request_id=2, execute=ex))[0]
    return e.error if e.WhichOneof("body") == "error" else e.execute_result


def decode(td):
    from reflop_worker.dtypes import PB_TO_TORCH
    from reflop_worker.execute import tensor_from_bytes

    return tensor_from_bytes(td.data, PB_TO_TORCH[td.meta.dtype], tuple(td.meta.shape), "cpu")


def _embedding_program(sess):
    """indices (a graph input, through a view) index a (10, 4) table."""
    g = graph(sess, [(F32, (10, 4)), (I64, (6,))],
              [("aten.view.default", [tin(1), ints(6)]),
               ("aten.embedding.default", [tin(0), tnode(0), I(-1), B(False), B(False)]),
               ("aten.mul.Scalar", [tnode(1), gpb.Arg(f=2.0)])],
              [(F32, (6, 4))])
    return register(sess, g).graph_registered.graph_hash


def _spy(monkeypatch):
    n = {"replays": 0}
    real = cudagraphs.GraphCache.replay

    def replay(self, *a, **k):
        r = real(self, *a, **k)
        if r is not None:
            n["replays"] += 1
        return r

    monkeypatch.setattr(cudagraphs.GraphCache, "replay", replay)
    return n


def test_every_replay_checks_its_indices(keep, monkeypatch):
    sess = gsess()
    h = _embedding_program(sess)
    n = _spy(monkeypatch)
    table = torch.randn(10, 4)
    for k in range(12):
        idx = torch.tensor([k % 10, 1, 2, 3, 4, 9])
        r = execute(sess, h, [table, idx])
        assert isinstance(r, cpb.ExecuteResult), r
        assert torch.equal(decode(r.returned[0]), table[idx] * 2)
    assert sess.graphs.e[h].state == cudagraphs.GRAPH and n["replays"] >= 6
    before = n["replays"]
    # Out of range on a replay: refused like the normal path refuses it,
    # and no replay ran.
    for bad in ([0, 1, 2, 3, 4, 10], [-1, 0, 0, 0, 0, 0]):
        err = execute(sess, h, [table, torch.tensor(bad)])
        expect(err, cpb.ERROR_INDEX_OUT_OF_BOUNDS, cpb.STAGE_E2_RUNTIME)
    assert n["replays"] == before
    # The graph is still used for valid indices afterwards.
    r = execute(sess, h, [table, torch.tensor([5, 5, 5, 5, 5, 5])])
    assert torch.equal(decode(r.returned[0]), table[[5] * 6] * 2)
    assert n["replays"] == before + 1
    ok_after(sess)


def test_changed_scalars_take_the_normal_path(keep):
    sess = gsess()
    g = graph(sess, [(F32, (4, 4))], [("aten.mul.Scalar", [tin(0), gpb.Arg(f=3.0)])], [(F32, (4, 4))])
    g.inputs.append(gpb.GraphInput(kind=gpb.GraphInput.KIND_SCALAR, meta=meta(torch.float64, ())))
    g.nodes[0].args[1].CopyFrom(gpb.Arg(tensor=gpb.ValueRef(graph_input=1)))
    h = register(sess, g).graph_registered.graph_hash
    x = torch.randn(4, 4)

    def run(s):
        ex = cpb.Execute(graph_hash=h)
        ex.bindings.append(tensor_binding(x))
        ex.bindings.append(cpb.Binding(scalar=cpb.InlineScalar(f=s)))
        ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN))
        return decode(call(sess, cpb.Envelope(request_id=2, execute=ex))[0].execute_result.returned[0])

    for _ in range(10):
        assert torch.equal(run(2.0), x * 2.0)
    assert sess.graphs.e[h].state == cudagraphs.GRAPH
    assert torch.equal(run(5.0), x * 5.0)
    assert sess.graphs.e[h].graph is None


def test_scalar_lists_replay_and_change(keep):
    # Scalar[] of scalar inputs (GH#126): the graph replays the
    # recorded values, and a changed element takes the normal path.
    sess = gsess()
    g = gpb.Graph(opset_version=1, device=sess.gdevice)
    g.inputs.append(gpb.GraphInput(kind=gpb.GraphInput.KIND_TENSOR, meta=meta(F32, (4, 4))))
    g.inputs.append(gpb.GraphInput(kind=gpb.GraphInput.KIND_TENSOR, meta=meta(F32, (4, 4))))
    for _ in range(2):
        g.inputs.append(gpb.GraphInput(kind=gpb.GraphInput.KIND_SCALAR, meta=meta(torch.float64, ())))
    tl = gpb.Arg(tensors=gpb.TensorList(items=[tin(0).tensor, tin(1).tensor]))
    sl = gpb.Arg(tensors=gpb.TensorList(items=[tin(2).tensor, tin(3).tensor]))
    g.nodes.append(gpb.Node(op_id=NAME["aten._foreach_mul.ScalarList"], args=[tl, sl]))
    for k in range(2):
        g.outputs.append(gpb.ValueRef(node_output=gpb.NodeOutput(node=0, output=k)))
        g.output_meta.append(meta(F32, (4, 4)))
    h = register(sess, g).graph_registered.graph_hash
    x, y = torch.randn(4, 4), torch.randn(4, 4)

    def run(a, b):
        ex = cpb.Execute(graph_hash=h)
        ex.bindings.append(tensor_binding(x))
        ex.bindings.append(tensor_binding(y))
        ex.bindings.append(cpb.Binding(scalar=cpb.InlineScalar(f=a)))
        ex.bindings.append(cpb.Binding(scalar=cpb.InlineScalar(f=b)))
        for _ in range(2):
            ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN))
        r = call(sess, cpb.Envelope(request_id=2, execute=ex))[0].execute_result
        return [decode(t) for t in r.returned]

    for _ in range(10):
        p, q = run(2.0, 3.0)
        assert torch.equal(p, x * 2.0) and torch.equal(q, y * 3.0)
    assert sess.graphs.e[h].state == cudagraphs.GRAPH
    p, q = run(2.0, 5.0)
    assert torch.equal(p, x * 2.0) and torch.equal(q, y * 5.0)
    assert sess.graphs.e[h].graph is None
    ok_after(sess)


def test_programs_with_value_checks_are_never_recorded(keep):
    # binary_cross_entropy reads its inputs' values (all in [0, 1]): not
    # decidable from ranges, so the program keeps the normal path.
    sess = gsess()
    g = graph(sess, [(F32, (8,)), (F32, (8,))],
              [("aten.binary_cross_entropy.default", [tin(0), tin(1), gpb.Arg(none=True), I(1)])], [(F32, ())])
    h = register(sess, g).graph_registered.graph_hash
    for _ in range(10):
        r = execute(sess, h, [torch.rand(8), torch.rand(8)])
        assert isinstance(r, cpb.ExecuteResult), r
    assert h not in sess.graphs.e
    expect(execute(sess, h, [torch.full((8,), 2.0), torch.rand(8)]), cpb.ERROR_RUNTIME_CHECK)


def test_freeing_an_input_read_in_place_drops_the_graph(keep):
    sess = gsess()
    h = _embedding_program(sess)
    table = torch.randn(10, 4)
    up = cpb.UploadTensor(handle=b"\x01" * 16, meta=meta(F32, (10, 4)), final=True)
    from reflop_worker.safetensors import tensor_bytes

    up.data = tensor_bytes(table)
    call(sess, cpb.Envelope(request_id=3, upload_tensor=up))
    for k in range(10):
        ex = cpb.Execute(graph_hash=h)
        ex.bindings.append(cpb.Binding(handle=b"\x01" * 16))
        ex.bindings.append(tensor_binding(torch.tensor([k % 10, 1, 2, 3, 4, 5])))
        ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN))
        r = call(sess, cpb.Envelope(request_id=2, execute=ex))[0].execute_result
        assert torch.equal(decode(r.returned[0]), table[[k % 10, 1, 2, 3, 4, 5]] * 2)
    e = sess.graphs.e[h]
    assert e.state == cudagraphs.GRAPH and 0 in e.stable
    call(sess, cpb.Envelope(request_id=4, free=cpb.Free(handles=[b"\x01" * 16])))
    assert e.graph is None and not e.stable


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = torch.nn.LSTM(8, 16, batch_first=True)
        self.drop = torch.nn.Dropout(0.3)
        self.out = torch.nn.Linear(16, 5)

    def forward(self, x):
        return self.out(self.drop(self.rnn(x)[0][:, -1]))


def _train(index, graphs, monkeypatch):
    import reflop
    from reflop import session

    monkeypatch.setenv("REFLOP_LOCAL_CUDA_GRAPHS", "1" if graphs else "0")
    dev = reflop.device(index=index, local="cuda")
    torch.manual_seed(0)
    net = _Net().to(dev)
    opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9)
    x, y = torch.randn(4, 6, 8).to(dev), torch.randint(0, 5, (4,)).to(dev)

    def step(x, y):
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(net(x), y)
        loss.backward()
        opt.step()
        return loss

    f = reflop.capture(step)
    losses = [f(x, y).item() for _ in range(25)]
    params = [p.detach().cpu() for p in net.parameters()]
    w = session.by_index(index).conn.worker
    used = w.graphs is not None and any(e.state == cudagraphs.GRAPH for e in w.graphs.e.values())
    return losses, params, used


def test_training_with_graphs_matches_bit_for_bit(keep, monkeypatch):
    # An LSTM with dropout and SGD momentum: same losses, same parameters,
    # so the graph also draws the same dropout masks.
    import reflop

    try:
        l0, p0, used0 = _train(71, False, monkeypatch)
        l1, p1, used1 = _train(72, True, monkeypatch)
    finally:
        reflop.close()
    assert used1 and not used0
    assert l0 == l1
    assert all(torch.equal(a, b) for a, b in zip(p0, p1))


def test_device_bound_programs_are_not_recorded(keep, monkeypatch):
    # The host queued every execute long before the device finished (here:
    # forced by an impossible threshold): no capture, and no capture stream,
    # whose pool costs memory for the worker's lifetime.
    monkeypatch.setattr(cudagraphs, "BUSY", 1.01)
    sess = gsess()
    h = _embedding_program(sess)
    table = torch.randn(10, 4)
    for k in range(10):
        r = execute(sess, h, [table, torch.tensor([k % 10, 1, 2, 3, 4, 5])])
        assert torch.equal(decode(r.returned[0]), table[[k % 10, 1, 2, 3, 4, 5]] * 2)
    assert sess.graphs.e[h].state == cudagraphs.OFF and sess.graphs.stream is None
