# SPDX-License-Identifier: Apache-2.0
"""CUDA graph replay of captured programs (ADR-076).

The graph path must give the normal path's results bit for bit, consume the
random streams the same way, and run every per-execute check before every
replay (R7, I4): an index that is out of range on the hundredth execute is
refused exactly as on the first.
"""

from __future__ import annotations

import weakref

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


def test_an_inline_input_whose_id_comes_back_is_copied_in(keep, monkeypatch):
    # GH#228, GH#215: a value sent inline is decoded into a new tensor each
    # execute, and CPython can give it the id of the one freed after the
    # last. Give every decoded inline input the same id, as that reuse would.
    from reflop_worker import execute as xmod

    decoded = {}
    real = xmod.tensor_from_bytes

    def tagged(*a):
        t = real(*a)
        decoded[id(t)] = weakref.ref(t)
        return t

    def same_id(o):
        r = decoded.get(id(o))
        return -1 if r is not None and r() is o else id(o)

    monkeypatch.setattr(xmod, "tensor_from_bytes", tagged)
    monkeypatch.setattr(cudagraphs, "id", same_id, raising=False)
    sess = gsess()
    h = _scaled(sess, 2.0)
    for _ in range(10):
        x = torch.randn(4, 4)
        assert torch.equal(decode(execute(sess, h, [x]).returned[0]), x * 2.0)
    e = sess.graphs.e[h]
    assert e.state == cudagraphs.GRAPH and not e.stable
    ok_after(sess)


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


def test_rebinding_an_input_read_in_place_drops_the_graph(keep):
    # KIND_REBIND points the handle at a new tensor: the graph must not keep
    # the old one alive until its program happens to run again.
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
        call(sess, cpb.Envelope(request_id=2, execute=ex))
    e = sess.graphs.e[h]
    assert e.state == cudagraphs.GRAPH and 0 in e.stable
    old = sess.handles.t[b"\x01" * 16]
    # From a value sent inline: a new tensor (one computed from the handle's
    # own would be written in place, ADR-120, and keep the graph valid).
    g = graph(sess, [(F32, (10, 4))], [("aten.mul.Scalar", [tin(0), gpb.Arg(f=0.5)])], [(F32, (10, 4))])
    h2 = register(sess, g).graph_registered.graph_hash
    ex = cpb.Execute(graph_hash=h2)
    ex.bindings.append(tensor_binding(table))
    ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_REBIND, handle=b"\x01" * 16))
    r = call(sess, cpb.Envelope(request_id=5, execute=ex))[0]
    assert r.WhichOneof("body") == "execute_result", r
    assert sess.handles.t[b"\x01" * 16] is not old
    assert e.graph is None and not e.stable
    # The program still runs, on the new table.
    ex = cpb.Execute(graph_hash=h)
    ex.bindings.append(cpb.Binding(handle=b"\x01" * 16))
    ex.bindings.append(tensor_binding(torch.tensor([0, 1, 2, 3, 4, 5])))
    ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN))
    r = call(sess, cpb.Envelope(request_id=6, execute=ex))[0].execute_result
    assert torch.equal(decode(r.returned[0]), table[[0, 1, 2, 3, 4, 5]] * 0.5 * 2)
    ok_after(sess)


def test_an_input_updated_in_place_keeps_the_graph_that_reads_it(keep, monkeypatch):
    from reflop_worker import execute

    monkeypatch.setattr(execute, "DONATE_MIN_BYTES", 0)  # a small table
    # Buffer donation (ADR-120): the rebind writes the table's own buffer, so
    # the graph that reads it in place stays, and reads the new values.
    sess = gsess()
    h = _embedding_program(sess)
    table = torch.randn(10, 4)
    sess.handles.put_new(b"\x01" * 16, table.cuda())
    for k in range(10):
        ex = cpb.Execute(graph_hash=h)
        ex.bindings.append(cpb.Binding(handle=b"\x01" * 16))
        ex.bindings.append(tensor_binding(torch.tensor([k % 10, 1, 2, 3, 4, 5])))
        ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN))
        call(sess, cpb.Envelope(request_id=2, execute=ex))
    e = sess.graphs.e[h]
    assert e.state == cudagraphs.GRAPH and 0 in e.stable
    old = sess.handles.t[b"\x01" * 16]
    g = graph(sess, [(F32, (10, 4))], [("aten.mul.Scalar", [tin(0), gpb.Arg(f=0.5)])], [(F32, (10, 4))])
    ex = cpb.Execute(graph_hash=register(sess, g).graph_registered.graph_hash)
    ex.bindings.append(cpb.Binding(handle=b"\x01" * 16))
    ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_REBIND, handle=b"\x01" * 16))
    r = call(sess, cpb.Envelope(request_id=5, execute=ex))[0]
    assert r.WhichOneof("body") == "execute_result", r
    assert sess.handles.t[b"\x01" * 16] is old and e.graph is not None
    ex = cpb.Execute(graph_hash=h)
    ex.bindings.append(cpb.Binding(handle=b"\x01" * 16))
    ex.bindings.append(tensor_binding(torch.tensor([0, 1, 2, 3, 4, 5])))
    ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN))
    r = call(sess, cpb.Envelope(request_id=6, execute=ex))[0].execute_result
    assert torch.equal(decode(r.returned[0]), table[[0, 1, 2, 3, 4, 5]] * 0.5 * 2)
    ok_after(sess)


def test_an_input_the_program_rebinds_is_copied_in(keep, monkeypatch):
    from reflop_worker import execute

    monkeypatch.setattr(execute, "DONATE_MIN_BYTES", 0)
    # w <- w * 0.5 + x every execute. Donation keeps w the same tensor object,
    # but its value changes each time: the graph copies it in instead of
    # reading it in place, and is recorded once, not dropped and recorded again.
    sess = gsess()
    n = _spy(monkeypatch)
    g = graph(sess, [(F32, (8,)), (F32, (8,))],
              [("aten.mul.Scalar", [tin(0), gpb.Arg(f=0.5)]), ("aten.add.Tensor", [tnode(0), tin(1), I(1)])],
              [(F32, (8,))])
    h = register(sess, g).graph_registered.graph_hash
    w = torch.ones(8)
    sess.handles.put_new(b"\x01" * 16, w.cuda())
    captures = []
    real = cudagraphs.GraphCache.capture
    monkeypatch.setattr(cudagraphs.GraphCache, "capture", lambda self, *a: captures.append(1) or real(self, *a))
    for k in range(12):
        x = torch.full((8,), float(k))
        ex = cpb.Execute(graph_hash=h)
        ex.bindings.append(cpb.Binding(handle=b"\x01" * 16))
        ex.bindings.append(tensor_binding(x))
        ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_REBIND, handle=b"\x01" * 16))
        r = call(sess, cpb.Envelope(request_id=2, execute=ex))[0]
        assert r.WhichOneof("body") == "execute_result", r
        w = w * 0.5 + x
    e = sess.graphs.e[h]
    assert e.state == cudagraphs.GRAPH and 0 not in e.stable and len(captures) == 1 and n["replays"] > 0
    assert torch.equal(sess.handles.t[b"\x01" * 16].cpu(), w)


def test_an_input_bound_through_a_contiguous_copy_is_copied_in(keep, monkeypatch):
    # GH#218: a handle that is not contiguous is bound as a new contiguous
    # copy each execute (ADR-126). The graph copies it in instead of reading
    # it in place, and is recorded once.
    sess = gsess()
    n = _spy(monkeypatch)
    g = graph(sess, [(F32, (4, 8)), (F32, (4, 8))], [("aten.add.Tensor", [tin(0), tin(1), I(1)])], [(F32, (4, 8))])
    h = register(sess, g).graph_registered.graph_hash
    w = torch.randn(8, 4)
    sess.handles.put_new(b"\x01" * 16, w.cuda().t())
    captures = []
    real = cudagraphs.GraphCache.capture
    monkeypatch.setattr(cudagraphs.GraphCache, "capture", lambda self, *a: captures.append(1) or real(self, *a))
    for k in range(12):
        x = torch.full((4, 8), float(k))
        ex = cpb.Execute(graph_hash=h)
        ex.bindings.append(cpb.Binding(handle=b"\x01" * 16))
        ex.bindings.append(tensor_binding(x))
        ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN))
        r = call(sess, cpb.Envelope(request_id=2, execute=ex))[0]
        assert r.WhichOneof("body") == "execute_result", r
        assert torch.equal(decode(r.execute_result.returned[0]), w.t() + x)
    e = sess.graphs.e[h]
    assert e.state == cudagraphs.GRAPH and 0 not in e.stable and len(captures) == 1 and n["replays"] > 0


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


DS = b"\x0d" * 16


def _open_dataset(sess, tmp_path, x, y, ds=DS):
    import os

    from reflop_worker._pb import worker_pb2 as wpb
    from safetensors.torch import save_file

    p = tmp_path / f"{ds.hex()}.safetensors"
    save_file({"x": x, "y": y}, str(p))
    msg = wpb.DatasetOpen(dataset_id=ds)
    for n, t in (("x", x), ("y", y)):
        msg.tensors.append(wpb.DatasetTensor(name=n, meta=meta(t.dtype, tuple(t.shape))))
    msg.shards.append(wpb.DatasetShard(index=0, num_samples=x.shape[0]))
    sess.open_dataset(msg, [os.open(p, os.O_RDONLY)])


def _dataset_program(sess, n, b):
    """A batch read from a dataset: rows of x and labels y at the indices, then the labels index a table."""
    g = graph(sess, [(F32, (n, 8)), (I64, (n,)), (I64, (b,)), (F32, (5, 3))],
              [("reflop.dataset_gather.default", [tin(0), tin(2)]),
               ("reflop.dataset_gather.default", [tin(1), tin(2)]),
               ("aten.mul.Scalar", [tnode(0), gpb.Arg(f=2.0)]),
               ("aten.embedding.default", [tin(3), tnode(1), I(-1), B(False), B(False)])],
              [(F32, (b, 8)), (F32, (b, 3))], outputs=[(2, 0), (3, 0)])
    for i in (0, 1):
        g.inputs[i].kind = gpb.GraphInput.KIND_DATASET_REF
    return register(sess, g).graph_registered.graph_hash


def _execute_ds(sess, h, name_x, name_y, idx, table, ds=DS):
    ex = cpb.Execute(graph_hash=h)
    for name in (name_x, name_y):
        ex.bindings.append(cpb.Binding(dataset=cpb.DatasetBinding(dataset_id=ds, tensor=name)))
    ex.bindings.append(tensor_binding(idx))
    ex.bindings.append(tensor_binding(table))
    for _ in range(2):
        ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN))
    e = call(sess, cpb.Envelope(request_id=2, execute=ex))[0]
    return e.error if e.WhichOneof("body") == "error" else e.execute_result


def test_programs_that_read_a_dataset_are_recorded(keep, monkeypatch, tmp_path):
    # ADR-076: datasets are read in place by the graph. Every replay still
    # checks the batch indices against the dataset's length.
    sess = gsess()
    x, y = torch.randn(20, 8), torch.randint(0, 5, (20,))
    _open_dataset(sess, tmp_path, x, y)
    h = _dataset_program(sess, 20, 6)
    n = _spy(monkeypatch)
    table = torch.randn(5, 3)
    for k in range(12):
        idx = torch.tensor([k % 20, 1, 2, 3, 4, 19])
        r = _execute_ds(sess, h, "x", "y", idx, table)
        assert isinstance(r, cpb.ExecuteResult), r
        assert torch.equal(decode(r.returned[0]), x[idx] * 2)
        assert torch.equal(decode(r.returned[1]), table[y[idx]])
    e = sess.graphs.e[h]
    assert e.state == cudagraphs.GRAPH and n["replays"] >= 6
    assert {0, 1} <= set(e.stable)
    before = n["replays"]
    err = _execute_ds(sess, h, "x", "y", torch.tensor([0, 1, 2, 3, 4, 20]), table)
    expect(err, cpb.ERROR_INDEX_OUT_OF_BOUNDS, cpb.STAGE_E2_RUNTIME)
    assert n["replays"] == before
    # Closing the dataset drops the graph that reads it in place.
    sess.close_dataset(DS)
    assert e.graph is None and not e.stable
    ok_after(sess)


def test_a_dataset_kept_on_the_host_is_never_recorded(keep, monkeypatch, tmp_path):
    # Its gather goes through a host buffer that a replay would not refill:
    # a graph would return stale rows. The normal path runs every time.
    from reflop_worker import datasets

    monkeypatch.setattr(datasets.DatasetTensor, "make_resident", lambda self: None)
    # Pinning is beside the point here, and fails in a process where an earlier
    # test imported the client (its PrivateUse1 device has no pinned allocator).
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    sess = gsess()
    x, y = torch.randn(20, 8), torch.randint(0, 5, (20,))
    _open_dataset(sess, tmp_path, x, y)
    h = _dataset_program(sess, 20, 6)
    n = _spy(monkeypatch)
    table = torch.randn(5, 3)
    for k in range(12):
        idx = torch.tensor([k % 20, 7, 2, 3, 4, 19])
        r = _execute_ds(sess, h, "x", "y", idx, table)
        assert isinstance(r, cpb.ExecuteResult), r
        assert torch.equal(decode(r.returned[0]), x[idx] * 2)
        assert torch.equal(decode(r.returned[1]), table[y[idx]])
    assert sess.graphs.e[h].state == cudagraphs.OFF and n["replays"] == 0
    ok_after(sess)


def test_a_different_dataset_each_time_is_never_recorded(keep, monkeypatch, tmp_path):
    sess = gsess()
    x, y = torch.randn(20, 8), torch.randint(0, 5, (20,))
    x2, y2 = torch.randn(20, 8), torch.randint(0, 5, (20,))
    _open_dataset(sess, tmp_path, x, y)
    _open_dataset(sess, tmp_path, x2, y2, ds=b"\x0e" * 16)
    h = _dataset_program(sess, 20, 6)
    n = _spy(monkeypatch)
    table = torch.randn(5, 3)
    for k in range(12):
        ds, (xs, ys) = (DS, (x, y)) if k % 2 else (b"\x0e" * 16, (x2, y2))
        idx = torch.tensor([k % 20, 7, 2, 3, 4, 19])
        r = _execute_ds(sess, h, "x", "y", idx, table, ds=ds)
        assert torch.equal(decode(r.returned[0]), xs[idx] * 2)
        assert torch.equal(decode(r.returned[1]), table[ys[idx]])
    assert n["replays"] == 0
    ok_after(sess)


def test_a_written_intermediate_is_recorded(keep, monkeypatch):
    # atan2.out writes a copy of its `out` (ADR-058). When `out` is a node
    # output, not a graph input, capture had no input for the copy to stand
    # for: it raised KeyError after setting the graph, left the program in
    # CAPTURE, and every later execute of it failed with ERROR_INTERNAL.
    # A written input (here a stored handle) must still be committed.
    sess = gsess()
    HO = b"\x03" * 16
    g = graph(sess, [(F32, (4,)), (F32, (4,)), (F32, (4,))],
              [("aten.mul.Scalar", [tin(0), gpb.Arg(f=2.0)]),
               ("aten.atan2.out", [tin(0), tin(1), tnode(0)]),
               ("aten.atan2.out", [tin(1), tin(0), tin(2)])],
              [(F32, (4,))], outputs=[(1, 0)])
    h = register(sess, g).graph_registered.graph_hash
    n = _spy(monkeypatch)
    sess.handles.put_new(HO, torch.zeros(4, device="cuda"))
    b = torch.randn(4)
    for k in range(12):
        a = torch.randn(4)
        old = sess.handles.get(HO)
        was = old.clone()
        ex = cpb.Execute(graph_hash=h)
        ex.bindings.append(tensor_binding(a))
        ex.bindings.append(tensor_binding(b))
        ex.bindings.append(cpb.Binding(handle=HO))
        ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN))
        r = call(sess, cpb.Envelope(request_id=2, execute=ex))[0]
        assert r.WhichOneof("body") == "execute_result", (k, r)
        torch.testing.assert_close(decode(r.execute_result.returned[0]), torch.atan2(a, b))
        torch.testing.assert_close(sess.handles.get(HO).cpu(), torch.atan2(b, a))
        assert sess.handles.get(HO) is not old and torch.equal(old, was)
    assert sess.graphs.e[h].graph is not None and n["replays"] >= 6
    ok_after(sess)



# ------------------------------------------------ cuts (ADR-125)

H2 = b"\x02" * 16


def _frames(sess, h, inputs, outputs):
    ex = cpb.Execute(graph_hash=h)
    for t in inputs:
        ex.bindings.append(tensor_binding(t))
    for kind, handle in outputs:
        ex.outputs.append(cpb.OutputSpec(kind=kind, handle=handle or b""))
    return call(sess, cpb.Envelope(request_id=2, execute=ex))


def _guarded_program(sess):
    """x * 2, the guard, then * 3; the * 3 result is returned, the * 2 one
    rebinds a handle the program never reads."""
    nodes = [("aten.mul.Scalar", [tin(0), gpb.Arg(f=2.0)])]
    nodes += [("aten.mul.Scalar", [tnode(k), gpb.Arg(f=1.0)]) for k in range(3)]
    nodes += [("reflop.guard.default", [tin(1), tin(2)]), ("aten.mul.Scalar", [tnode(3), gpb.Arg(f=3.0)])]
    g = graph(sess, [(F32, (4, 3)), (F32, (2,)), (F32, (2,))], nodes, [(F32, (4, 3)), (F32, (4, 3))],
              outputs=[(5, 0), (3, 0)])
    return register(sess, g).graph_registered.graph_hash


def test_guarded_programs_are_recorded_around_their_guards(keep, monkeypatch):
    from reflop_worker import execute as ex_mod

    monkeypatch.setattr(ex_mod, "DONATE_MIN_BYTES", 0)
    sess = gsess()
    h = _guarded_program(sess)
    n = _spy(monkeypatch)
    sess.handles.put_new(H2, torch.zeros(4, 3, device="cuda"))
    RET, REB = cpb.OutputSpec.KIND_RETURN, cpb.OutputSpec.KIND_REBIND
    for k in range(12):
        x = torch.full((4, 3), float(k))
        f = _frames(sess, h, [x, torch.ones(2), torch.ones(2)], [(RET, None), (REB, H2)])
        # GuardsPassed before the result, from the replay's cut too.
        assert [fr.WhichOneof("body") for fr in f] == ["guards_passed", "execute_result"], f
        assert torch.equal(decode(f[1].execute_result.returned[0]), x * 6)
        assert torch.equal(sess.handles.t[H2].cpu(), x * 2)
    e = sess.graphs.e[h]
    assert e.state == cudagraphs.GRAPH and n["replays"] >= 6 and e.cuts == {4}
    assert sum(1 for p in e.graph if len(p) == 1) == 2
    before = n["replays"]
    # A guard that fails on a replay: the same error, the session fenced,
    # the handle neither replaced nor let go of.
    f = _frames(sess, h, [torch.full((4, 3), 50.0), torch.ones(2), torch.zeros(2)], [(RET, None), (REB, H2)])
    assert len(f) == 1
    expect(f[0].error, cpb.ERROR_GUARD_FAILED, cpb.STAGE_E2_RUNTIME)
    assert sess.fenced and not sess.handles.released
    assert torch.equal(sess.handles.t[H2].cpu(), torch.full((4, 3), 22.0))
    call(sess, cpb.Envelope(request_id=3, clear_guard_fence=cpb.ClearGuardFence()))
    f = _frames(sess, h, [torch.full((4, 3), 7.0), torch.ones(2), torch.ones(2)], [(RET, None), (REB, H2)])
    assert torch.equal(decode(f[-1].execute_result.returned[0]), torch.full((4, 3), 42.0))
    assert n["replays"] == before + 1 and e.state == cudagraphs.GRAPH  # the failed one raised in its cut
    ok_after(sess)


def _computed_index_program(sess):
    """An index computed on the device (a + b, no known range) indexes a table."""
    g = graph(sess, [(F32, (10, 4)), (I64, (6,)), (I64, (6,))],
              [("aten.mul.Scalar", [tin(0), gpb.Arg(f=1.0)]),
               ("aten.add.Tensor", [tin(1), tin(2), I(1)]),
               ("aten.embedding.default", [tnode(0), tnode(1), I(-1), B(False), B(False)]),
               ("aten.mul.Scalar", [tnode(2), gpb.Arg(f=2.0)])],
              [(F32, (6, 4))])
    return register(sess, g).graph_registered.graph_hash


def test_an_index_check_that_needs_the_device_is_a_cut(keep, monkeypatch):
    # The check cannot be decided before a replay, so the embedding runs
    # between two graphs with its real check. The range its index had at
    # the capture (measured there) must not be trusted on a replay.
    sess = gsess()
    h = _computed_index_program(sess)
    n = _spy(monkeypatch)
    table = torch.randn(10, 4)
    zero = torch.zeros(6, dtype=torch.int64)
    for k in range(12):
        idx = torch.tensor([k % 5, 1, 2, 3, 4, 0])
        r = execute(sess, h, [table, idx, zero])
        assert isinstance(r, cpb.ExecuteResult), r
        assert torch.equal(decode(r.returned[0]), table[idx] * 2)
    e = sess.graphs.e[h]
    assert e.state == cudagraphs.GRAPH and n["replays"] >= 6 and e.cuts == {2}
    before = n["replays"]
    for bad in ([0, 1, 2, 3, 4, 10], [-1, 0, 0, 0, 0, 0]):
        err = execute(sess, h, [table, torch.tensor(bad), zero])
        expect(err, cpb.ERROR_INDEX_OUT_OF_BOUNDS, cpb.STAGE_E2_RUNTIME)
    r = execute(sess, h, [table, torch.tensor([9, 9, 9, 9, 9, 9]), zero])
    assert torch.equal(decode(r.returned[0]), table[[9] * 6] * 2)
    assert n["replays"] == before + 1 and e.state == cudagraphs.GRAPH  # the refused ones raised in their cut
    ok_after(sess)


def _scaled(sess, c):
    g = graph(sess, [(F32, (4, 4))], [("aten.mul.Scalar", [tin(0), gpb.Arg(f=c)])], [(F32, (4, 4))])
    return register(sess, g).graph_registered.graph_hash


def _by_handle(sess, h, x):
    # Bound by handle, the input is the same tensor object every time. A
    # value sent inline is decoded into a new one, whose id() can repeat.
    if b"\x02" * 16 not in sess.handles.t:
        sess.handles.put_new(b"\x02" * 16, x.cuda())
    ex = cpb.Execute(graph_hash=h, bindings=[cpb.Binding(handle=b"\x02" * 16)])
    ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN))
    return decode(call(sess, cpb.Envelope(request_id=2, execute=ex))[0].execute_result.returned[0])


def test_four_programs_that_alternate_keep_their_graphs(keep, monkeypatch):
    # GH#203: a step that cycles through a few shapes (multi-scale images,
    # length buckets) has a program per shape. With 2 graphs per session
    # the LRU dropped one each cycle and recorded it again.
    sess = gsess()
    hs = [_scaled(sess, c) for c in (2.0, 3.0, 4.0, 5.0)]
    captures = []
    real = cudagraphs.GraphCache.capture
    monkeypatch.setattr(cudagraphs.GraphCache, "capture", lambda self, *a: captures.append(1) or real(self, *a))
    x = torch.randn(4, 4)
    for _ in range(12):
        for h, c in zip(hs, (2.0, 3.0, 4.0, 5.0), strict=True):
            assert torch.equal(_by_handle(sess, h, x), x * c)
    assert all(sess.graphs.e[h].state == cudagraphs.GRAPH for h in hs)
    assert len(captures) == 4
    ok_after(sess)


@pytest.mark.parametrize("quota", [False, True])
def test_graphs_past_two_count_held_pools_toward_the_quota(keep, monkeypatch, quota):
    # A pool is reserved, not allocated, so the quota check does not see it.
    # The first two graphs are recorded as before; a third must fit in the
    # quota with every held pool counted, or the least recently used goes.
    sess = gsess()
    if quota:
        sess.executor.device_memory_quota = torch.cuda.memory_allocated() + (1 << 30)
    hs = [_scaled(sess, c) for c in (2.0, 3.0, 4.0)]
    x = torch.randn(4, 4)
    for h, c in zip(hs, (2.0, 3.0, 4.0), strict=True):
        for _ in range(8):
            assert torch.equal(_by_handle(sess, h, x), x * c)
        assert sess.graphs.e[h].graph is not None
        sess.graphs.e[h].held = 1 << 30  # as if each pool were 1 GiB
    held = [h for h in hs if sess.graphs.e[h].graph is not None]
    assert held == (hs[1:] if quota else hs)
    ok_after(sess)


def test_an_unloaded_program_drops_its_graph_and_records_again(keep, monkeypatch):
    """ADR-202: the CUDA graph goes with the program, and the program that is
    validated again replays with every check."""
    n = _spy(monkeypatch)
    sess = gsess()
    h = _embedding_program(sess)
    w, ix = torch.randn(10, 4), torch.tensor([1, 2, 3, 0, 9, 5])
    for _ in range(8):
        r = execute(sess, h, [w, ix])
    assert n["replays"] and sess.graphs.e[h].graph is not None
    sess.program_budget = sess.program_bytes
    g = graph(sess, [(F32, (2,))], [("aten.neg.default", [tin(0)])], [(F32, (2,))])
    register(sess, g)
    assert h in sess.unloaded and h not in sess.graphs.e
    before = n["replays"]
    for _ in range(8):
        r = execute(sess, h, [w, ix])
        assert torch.equal(decode(r.returned[0]), w[ix] * 2)
    assert n["replays"] > before
    expect(execute(sess, h, [w, torch.tensor([1, 2, 3, 0, 10, 5])]), cpb.ERROR_INDEX_OUT_OF_BOUNDS)
