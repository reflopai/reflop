# SPDX-License-Identifier: Apache-2.0
"""Validated rewrites of how a program runs (E7, ADR-122, rewrites.py).

A rewrite may change how the worker runs a validated program, never what any
node, handle or the Guest sees. Copy elision hands a clone its argument only
when nothing else can see that memory and the layout already matches;
attention outputs stay in the kernel's layout only when their one reader is
a view feeding such a clone; a backward takes the attention state its own
forward computed in the same execute, and V5 counts that state.
"""

from __future__ import annotations

import pytest
import torch
from helpers import INTS, NONE, B, F, I, call, graph, make_session, register, tensor_binding, tin, tnode
from reflop_worker import execute, natives, rewrites
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker._pb import graph_pb2 as gpb

F32 = torch.float32
CONTIG = gpb.Arg(memory_format=gpb.MEMORY_FORMAT_CONTIGUOUS)
PRESERVE = gpb.Arg(memory_format=gpb.MEMORY_FORMAT_PRESERVE)
FWD, BWD = "reflop.sdpa.default", "reflop.sdpa_backward.default"
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
RETURN, STORE = cpb.OutputSpec.KIND_RETURN, cpb.OutputSpec.KIND_STORE


def _prog(sess, g):
    r = register(sess, g)
    assert r.WhichOneof("body") == "graph_registered", r
    return sess.programs[r.graph_registered.graph_hash]


def _execute(sess, g, inputs, outputs=None):
    prog = _prog(sess, g)
    ex = cpb.Execute(graph_hash=prog.graph_hash)
    for t in inputs:
        ex.bindings.append(tensor_binding(t))
    for kind, h in outputs or [(RETURN, None)] * len(prog.outputs):
        ex.outputs.append(cpb.OutputSpec(kind=kind, handle=h or b""))
    e = call(sess, cpb.Envelope(request_id=2, execute=ex))[0]
    assert e.WhichOneof("body") == "execute_result", e
    return [_decode(t) for t in e.execute_result.returned]


def _decode(td):
    from reflop_worker.dtypes import PB_TO_TORCH

    return execute.tensor_from_bytes(td.data, PB_TO_TORCH[td.meta.dtype], tuple(td.meta.shape), "cpu")


@pytest.fixture
def decisions(monkeypatch):
    """Every runtime elision decision, in order."""
    seen = []
    real = execute._elided

    def spy(x, out, env, peers):
        r = real(x, out, env, peers)
        seen.append(r)
        return r

    monkeypatch.setattr(execute, "_elided", spy)
    return seen


@pytest.fixture
def no_rewrites(monkeypatch):
    def off():
        monkeypatch.setattr(rewrites, "plan", lambda prog, device_type: rewrites.NONE)
    return off


# ---------------------------------------------------------------- copy elision: the plan


def _mul_clone(sess, fmt=CONTIG, out_also=False, read_later=False):
    """%0 = in0 * 2; %1 = clone(%0); [%2 = %0 + %1]."""
    nodes = [("aten.mul.Scalar", [tin(0), F(2.0)]), ("aten.clone.default", [tnode(0), fmt])]
    outs = [(1, 0)]
    if read_later:
        nodes.append(("aten.add.Tensor", [tnode(0), tnode(1), I(1)]))
        outs = [(2, 0)]
    if out_also:
        outs = [(0, 0), (1, 0)]
    return graph(sess, [(F32, (4, 3))], nodes, [(F32, (4, 3))] * len(outs), outputs=outs)


def test_a_clone_whose_argument_dies_there_is_elidable():
    s = make_session()
    assert _prog(s, _mul_clone(s)).rewrites.elide == {1}
    assert _prog(s, _mul_clone(s, fmt=PRESERVE)).rewrites.elide == {1}  # strides are checked when it runs


def test_clones_that_must_copy_are_not_elidable():
    s = make_session()
    assert 1 not in _prog(s, _mul_clone(s, read_later=True)).rewrites.elide  # argument read after the clone
    assert 1 not in _prog(s, _mul_clone(s, out_also=True)).rewrites.elide    # argument is a program output
    g = graph(s, [(F32, (4, 3))], [("aten.clone.default", [tin(0), CONTIG])], [(F32, (4, 3))])
    assert _prog(s, g).rewrites is rewrites.NONE                             # a graph input: a handle holds it
    g = graph(s, [(torch.int64, (4, 3))], [("aten.mul.Scalar", [tin(0), I(2)]),
                                           ("aten.clone.default", [tnode(0), CONTIG])], [(torch.int64, (4, 3))])
    assert _prog(s, g).rewrites is rewrites.NONE                             # integer: keeps its verified range path


# ---------------------------------------------------------------- copy elision: running it


@pytest.mark.parametrize("dev", DEVICES)
def test_elision_returns_the_same_values(dev, decisions):
    s = make_session(dev)
    x = torch.randn(4, 3)
    assert torch.equal(_execute(s, _mul_clone(s), [x])[0], x * 2)
    assert decisions == [True]


@pytest.mark.parametrize("dev", DEVICES)
def test_no_elision_while_another_tensor_shares_the_storage(dev, decisions):
    """%1 = view(%0) dies at the clone but %0 is still alive: the clone copies,
    and the stored results do not share memory."""
    s = make_session(dev)
    g = graph(s, [(F32, (4, 3))], [("aten.mul.Scalar", [tin(0), F(2.0)]),
                                   ("aten.view.default", [tnode(0), INTS(12)]),
                                   ("aten.clone.default", [tnode(1), CONTIG]),
                                   ("aten.add.Scalar", [tnode(0), F(1.0), I(1)])],
              [(F32, (12,)), (F32, (4, 3))], outputs=[(2, 0), (3, 0)])
    assert 2 in s.programs.get(register(s, g).graph_registered.graph_hash).rewrites.elide
    h1, h2 = b"\x01" * 16, b"\x02" * 16
    x = torch.randn(4, 3)
    _execute(s, g, [x], outputs=[(STORE, h1), (STORE, h2)])
    assert decisions == [False]
    a, b = s.handles.t[h1], s.handles.t[h2]
    assert a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr()
    assert torch.equal(a.cpu(), (x * 2).reshape(12)) and torch.equal(b.cpu(), x * 2 + 1)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("start,end", [(2, 8), (0, 6)], ids=["offset", "part-of-storage"])
def test_no_elision_of_part_of_a_storage(dev, start, end, decisions):
    """A slice that is the only tensor left on its storage still pins all of
    it (V5 counted only the slice's bytes alive): the clone copies."""
    s = make_session(dev)
    g = graph(s, [(F32, (8,))], [("aten.mul.Scalar", [tin(0), F(2.0)]),
                                 ("aten.slice.Tensor", [tnode(0), I(0), I(start), I(end), I(1)]),
                                 ("aten.clone.default", [tnode(1), CONTIG])], [(F32, (end - start,))])
    x = torch.randn(8)
    assert torch.equal(_execute(s, g, [x])[0], (x * 2)[start:end])
    assert decisions == [False]


@pytest.mark.parametrize("dev", DEVICES)
def test_no_elision_when_the_layout_differs(dev, decisions):
    s = make_session(dev)
    g = graph(s, [(F32, (4, 3))], [("aten.mul.Scalar", [tin(0), F(2.0)]),
                                   ("aten.t.default", [tnode(0)]),
                                   ("aten.clone.default", [tnode(1), CONTIG])], [(F32, (3, 4))])
    x = torch.randn(4, 3)
    got = _execute(s, g, [x])[0]
    assert torch.equal(got, (x * 2).t()) and decisions == [False]


# ---------------------------------------------------------------- attention


def _attn_graphs(s, dt, shape, causal=True, scale=NONE, bwd_scale=None, split=False):
    """A transformer block's attention: q, k, v from one (B, L, 3*H*E) input,
    out = sdpa(q, k, v).transpose(1, 2).clone(contiguous); with a grad
    input, sdpa_backward(grad, q, k, v) and each gradient back to (B, L, H*E)
    through transpose + clone. One program, or two when split."""
    b, h, l_, e = shape
    c = h * e
    pre = []
    for j in range(3):
        pre.append(("aten.slice.Tensor", [tin(0), I(2), I(j * c), I((j + 1) * c), I(1)]))
        pre.append(("aten.view.default", [tnode(3 * j), INTS(b, l_, h, e)]))
        pre.append(("aten.transpose.int", [tnode(3 * j + 1), I(1), I(2)]))
    q, k, v = tnode(2), tnode(5), tnode(8)
    fwd = [(FWD, [q, k, v, B(causal), scale]),
           ("aten.transpose.int", [tnode(9), I(1), I(2)]),
           ("aten.clone.default", [tnode(10), CONTIG]),
           ("aten.view.default", [tnode(11), INTS(b, l_, c)])]
    bnodes = [("aten.view.default", [tin(1), INTS(b, l_, h, e)]),
              ("aten.transpose.int", [tnode(13), I(1), I(2)]),
              (BWD, [tnode(14), q, k, v, B(causal), scale if bwd_scale is None else bwd_scale])]
    for j in range(3):
        bnodes += [("aten.transpose.int", [gpb.Arg(tensor=gpb.ValueRef(node_output=gpb.NodeOutput(node=15, output=j))),
                                           I(1), I(2)]),
                   ("aten.clone.default", [tnode(16 + 3 * j), CONTIG]),
                   ("aten.view.default", [tnode(17 + 3 * j), INTS(b, l_, c)])]
    ins = [(dt, (b, l_, 3 * c)), (dt, (b, l_, c))]
    om = [(dt, (b, l_, c))] * 4
    return graph(s, ins, pre + fwd + bnodes, om, outputs=[(12, 0), (18, 0), (21, 0), (24, 0)])


def _attn_inputs(dt, shape, dev="cpu", seed=0):
    b, h, l_, e = shape
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(b, l_, 3 * h * e, generator=g).to(dt), torch.randn(b, l_, h * e, generator=g).to(dt)]


def _reference(xs, shape, causal, scale, dev):
    """The same block through natives on fresh contiguous tensors, no rewrite."""
    b, h, l_, e = shape
    x, gr = (t.to(dev) for t in xs)
    q, k, v = (x[..., j * h * e:(j + 1) * h * e].reshape(b, l_, h, e).transpose(1, 2).contiguous() for j in range(3))
    g = gr.reshape(b, l_, h, e).transpose(1, 2).contiguous()
    out = natives.sdpa(q, k, v, causal, scale)
    grads = natives.sdpa_backward(g, q, k, v, causal, scale)
    return [t.transpose(1, 2).reshape(b, l_, h * e).cpu() for t in (out, *grads)]


CASES = [("cpu", torch.float32, (2, 3, 16, 8)), ("cpu", torch.bfloat16, (2, 2, 32, 16))]
if torch.cuda.is_available():
    CASES += [("cuda", torch.float32, (2, 4, 64, 32)), ("cuda", torch.bfloat16, (2, 4, 64, 32)),
              ("cuda", torch.float16, (1, 2, 33, 64))]


@pytest.fixture(scope="module", autouse=True)
def fused():
    if torch.cuda.is_available():
        from reflop_worker import core

        natives.CUDA_FUSED.update(core.probe_fused_attention(torch.device("cuda")))
    prev, warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(False)
    yield
    torch.use_deterministic_algorithms(prev, warn_only=warn)


def _fused(dev, dt, shape):
    """Whether this device runs a fused kernel for the block (a T4 has no
    efficient bfloat16 build and runs bf16 on math, GH#235)."""
    q = torch.empty(shape, dtype=dt, device="meta")
    return natives.kernel(q, q, q, True, dev) != "math"


@pytest.mark.parametrize("dev,dt,shape", CASES, ids=str)
def test_attention_plan(dev, dt, shape):
    s = make_session(dev)
    rw = _prog(s, _attn_graphs(s, dt, shape)).rewrites
    assert rw.raw == {9: frozenset({0}), 15: frozenset({0, 1, 2})}
    if _fused(dev, dt, shape):
        assert rw.keep == {9: 15} and rw.reuse == {15: 9}
    else:
        assert not rw.keep and not rw.reuse  # the math path keeps no state
    assert {11, 17, 20, 23} <= rw.elide


@pytest.mark.parametrize("dev,dt,shape", CASES, ids=str)
def test_attention_block_gives_the_values_of_the_plain_path(dev, dt, shape, monkeypatch):
    """Forward and the three gradients equal the plain natives on fresh
    contiguous inputs (where the forward runs twice), and the forward kernel
    runs once per execute."""
    calls = []
    real = natives._fused_forward
    monkeypatch.setattr(natives, "_fused_forward", lambda *a: calls.append(1) or real(*a))
    s = make_session(dev)
    xs = _attn_inputs(dt, shape)
    got = _execute(s, _attn_graphs(s, dt, shape), xs)
    assert len(calls) == (1 if _fused(dev, dt, shape) else 0)
    want = _reference(xs, shape, True, None, dev)
    for w, x_, what in zip(want, got, ("out", "dq", "dk", "dv")):
        assert torch.equal(w, x_), what


@pytest.mark.parametrize("dev,dt,shape", CASES, ids=str)
def test_without_rewrites_the_same_values(dev, dt, shape, no_rewrites):
    s1 = make_session(dev)
    xs = _attn_inputs(dt, shape, seed=1)
    with_rw = _execute(s1, _attn_graphs(s1, dt, shape), xs)
    no_rewrites()
    s2 = make_session(dev)
    assert _prog(s2, _attn_graphs(s2, dt, shape)).rewrites is rewrites.NONE
    plain = _execute(s2, _attn_graphs(s2, dt, shape), xs)
    for a, b_ in zip(with_rw, plain):
        assert torch.equal(a, b_)


def test_a_backward_with_other_constants_runs_its_own_forward():
    s = make_session()
    dt, shape = torch.float32, (2, 3, 16, 8)
    rw = _prog(s, _attn_graphs(s, dt, shape, scale=F(0.5), bwd_scale=F(0.25))).rewrites
    assert not rw.keep and not rw.reuse
    rw = _prog(s, _attn_graphs(s, dt, shape, scale=F(0.5), bwd_scale=F(0.5))).rewrites
    assert rw.keep == {9: 15}


def test_the_math_path_keeps_no_state():
    """E != Ev on the CPU takes the math path, which has no state to keep."""
    s = make_session()
    b, h, l_, e = 2, 2, 8, 8
    g = graph(s, [(F32, (b, h, l_, e)), (F32, (b, h, l_, e)), (F32, (b, h, l_, 4)), (F32, (b, h, l_, 4))],
              [(FWD, [tin(0), tin(1), tin(2), B(False), NONE]),
               (BWD, [tin(3), tin(0), tin(1), tin(2), B(False), NONE])],
              [(F32, (b, h, l_, 4)), (F32, (b, h, l_, e))], outputs=[(0, 0), (1, 0)])
    assert not _prog(s, g).rewrites.keep


def test_kept_state_of_other_tensors_is_not_used(monkeypatch):
    """A held entry for different tensor objects (never planned, but the
    backward checks) is ignored: the forward runs again."""
    calls = []
    real = natives._fused_forward
    monkeypatch.setattr(natives, "_fused_forward", lambda *a: calls.append(1) or real(*a))
    g = torch.Generator().manual_seed(0)
    q, k, v, go = (torch.randn(2, 2, 16, 8, generator=g) for _ in range(4))
    held: dict = {}
    natives.sdpa(q.clone(), k, v, False, None, held=held, slot=3)
    want = natives.sdpa_backward(go, q, k, v, False, None)
    calls.clear()
    got = natives.sdpa_backward(go, q, k, v, False, None, held=held, slot=3)
    assert len(calls) == 1 and not held
    for a, b_ in zip(want, got):
        assert torch.equal(a, b_)


@pytest.mark.parametrize("dev,dt,shape", CASES, ids=str)
def test_v5_counts_the_kept_state(dev, dt, shape, no_rewrites):
    if not _fused(dev, dt, shape):
        pytest.skip("this GPU runs the block on math, which keeps no state")
    s = make_session(dev)
    p = _prog(s, _attn_graphs(s, dt, shape))
    fwd, (bwd, held) = next(iter(p.rewrites.held.items()))
    assert (fwd, bwd) == (9, 15) and held >= rewrites.held_bytes(p, p.nodes[9]) > 0
    with_state = p.peak_bytes
    no_rewrites()
    s2 = make_session(dev)
    plain = _prog(s2, _attn_graphs(s2, dt, shape)).peak_bytes
    assert plain < with_state <= plain + held


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16], ids=str)
def test_v5_covers_what_the_block_uses(dt):
    s = make_session("cuda")
    shape = (2, 4, 96, 64)
    g = _attn_graphs(s, dt, shape)
    p = _prog(s, g)
    xs = _attn_inputs(dt, shape)
    _execute(s, g, xs)  # warm: cuBLAS and kernel set-up allocate once
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    _execute(s, g, xs)
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - base <= p.peak_bytes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_attention_block_in_a_cuda_graph(monkeypatch):
    """The rewrites run inside a recorded CUDA graph too: every replay gives
    the plain path's values."""
    from reflop_worker import cudagraphs

    monkeypatch.setattr(cudagraphs, "MIN_NODES", 1)
    monkeypatch.setattr(cudagraphs, "TRIAL", 2)
    monkeypatch.setattr(cudagraphs, "MARGIN", float("inf"))
    monkeypatch.setattr(cudagraphs, "BUSY", 0.0)
    s = make_session("cuda")
    s.executor.graphs = s.graphs = cudagraphs.GraphCache(s.executor)
    s.graphs.busy = s.writer.busy
    dt, shape = torch.bfloat16, (2, 4, 64, 32)
    g = _attn_graphs(s, dt, shape)
    p = _prog(s, g)
    for seed in range(12):
        xs = _attn_inputs(dt, shape, seed=seed)
        got = _execute(s, g, xs)
        want = _reference(xs, shape, True, None, "cuda")
        for w, x_ in zip(want, got):
            assert torch.equal(w, x_), seed
    assert s.graphs.e[p.graph_hash].state == cudagraphs.GRAPH


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("through_clone", [False, True], ids=["donation", "elision-then-donation"])
def test_kept_state_blocks_donation_and_elision(monkeypatch, through_clone):
    """The fused forward's output can be contiguous, so `.contiguous()` is
    the very tensor kept for the backward. A later in-place update of that
    output (buffer donation, ADR-120) must not write the kept state: the
    kept reference counts on the storage like any other holder."""
    monkeypatch.setattr(execute, "DONATE_MIN_BYTES", 0)
    s = make_session("cuda")
    b, h, l_, e = shp = (2, 4, 64, 32)
    dt = torch.bfloat16 if _fused("cuda", torch.bfloat16, shp) else torch.float16  # a T4 has no fused bf16
    n = 3 if through_clone else 2  # the backward node
    g = graph(s, [(dt, shp)] * 5,
              [(FWD, [tin(0), tin(1), tin(2), B(True), NONE])]
              + ([("aten.clone.default", [tnode(0), CONTIG])] if through_clone else [])  # may hand on out itself
              + [("aten.add.Tensor", [tnode(1 if through_clone else 0), tin(4), I(1)]),  # may run in place
                 (BWD, [tin(3), tin(0), tin(1), tin(2), B(True), NONE])],
              [(dt, shp)] * 4, outputs=[(n - 1, 0)] + [(n, j) for j in range(3)])
    p = _prog(s, g)
    assert p.rewrites.keep == {0: n}
    gen = torch.Generator().manual_seed(3)
    q, k, v, go, x = (torch.randn(*shp, generator=gen).to(dt) for _ in range(5))
    got = _execute(s, g, [q, k, v, go, x])
    cq, ck, cv, cgo = (t.cuda() for t in (q, k, v, go))
    assert natives.kernel(cq, ck, cv, True, "cuda") != "math"
    out = natives.sdpa(cq, ck, cv, True)
    want = [(out + x.cuda()).cpu(), *(t.cpu() for t in natives.sdpa_backward(cgo, cq, ck, cv, True))]
    for w, y, what in zip(want, got, ("out + x", "dq", "dk", "dv")):
        assert torch.equal(w, y), what


@pytest.mark.parametrize("dev", DEVICES)
def test_no_elision_of_a_tensor_another_value_is(dev, monkeypatch, decisions):
    """contiguous() returns its argument itself, so the clone's argument is
    the very tensor the handle holds; the storage use count cannot tell. The
    clone must copy, or the in-place add after it (buffer donation) would
    write the stored tensor."""
    monkeypatch.setattr(execute, "DONATE_MIN_BYTES", 0)
    s = make_session(dev)
    g = graph(s, [(F32, (4, 3)), (F32, (4, 3))], [("aten.contiguous.default", [tin(0), CONTIG]),
                                                  ("aten.clone.default", [tnode(0), CONTIG]),
                                                  ("aten.add.Tensor", [tnode(1), tin(1), I(1)])],
              [(F32, (4, 3))])
    h = b"\x07" * 16
    x, y = torch.randn(4, 3), torch.randn(4, 3)
    s.handles.put_new(h, x.to(s.device))
    p = _prog(s, g)
    ex = cpb.Execute(graph_hash=p.graph_hash)
    ex.bindings.append(cpb.Binding(handle=h))
    ex.bindings.append(tensor_binding(y))
    ex.outputs.append(cpb.OutputSpec(kind=RETURN))
    e = call(s, cpb.Envelope(request_id=2, execute=ex))[0]
    assert e.WhichOneof("body") == "execute_result", e
    assert torch.equal(_decode(e.execute_result.returned[0]), x + y)
    assert torch.equal(s.handles.t[h].cpu(), x), "the stored tensor was written"
    assert decisions == [False]
