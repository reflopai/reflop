# SPDX-License-Identifier: Apache-2.0
"""Explicit generators of a session's worker (ADR-171) are Guest-chosen ids:
a graph names them, the worker checks before each execute that the session
holds every one, a bad state never reaches a generator, the table is
bounded, and a recorded CUDA graph never keeps one."""

from __future__ import annotations

import pytest
import torch
from helpers import NONE, call, graph, make_session, register, tensor_binding, tin
from reflop_worker import generators
from reflop_worker import graph as wgraph
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker._pb import graph_pb2 as gpb
from reflop_worker.cudagraphs import GraphCache

S = cpb.SessionRuntime
A = cpb.GeneratorRequest
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _rt(sess, **kw):
    out = call(sess, cpb.Envelope(request_id=1, session_runtime=S(**kw)))
    assert len(out) == 1
    return out[0]


def _gen(sess, **kw):
    r = _rt(sess, op=S.OP_GENERATOR, generator=A(**kw))
    return r


def _ok(sess, **kw):
    r = _gen(sess, **kw)
    assert r.WhichOneof("body") == "session_runtime_reply", r.error
    return r.session_runtime_reply


def _refused(r, code=cpb.ERROR_BINDING):
    assert r.WhichOneof("body") == "error" and r.error.code == code, r
    return r.error


def _bernoulli(sess, *gens, n=8):
    """A graph of one bernoulli per generator (0: the default one)."""
    nodes = [("aten.bernoulli.default", [tin(0), gpb.Arg(generator=g) if g else NONE]) for g in gens]
    outs = [(i, 0) for i in range(len(gens))]
    g = graph(sess, [(torch.float32, (n,))], nodes, [(torch.float32, (n,))] * len(gens), outputs=outs)
    return register(sess, g)


def _execute(sess, h, handle=b"\x01" * 16, n=8, outputs=1):
    ex = cpb.Execute(graph_hash=h)
    ex.bindings.append(tensor_binding(torch.full((n,), 0.5)))
    ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_STORE, handle=handle))
    for _ in range(outputs - 1):
        ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_DISCARD))
    return call(sess, cpb.Envelope(request_id=2, execute=ex))[0]


@pytest.mark.parametrize("device", DEVICES)
def test_a_graph_draws_from_the_generator_it_names(device):
    sess = make_session(device)
    _ok(sess, action=A.ACTION_CREATE, id=5, seed=1234)
    r = _bernoulli(sess, 5)
    assert r.WhichOneof("body") == "graph_registered", r
    out = _execute(sess, r.graph_registered.graph_hash)
    assert out.WhichOneof("body") == "execute_result", out
    ref = torch.Generator(device).manual_seed(1234)
    want = torch.bernoulli(torch.full((8,), 0.5, device=device), generator=ref).cpu()
    assert torch.equal(sess.handles.t[b"\x01" * 16].cpu(), want)
    st = _ok(sess, action=A.ACTION_GET_STATE, id=5).generator_state
    assert st == ref.get_state().numpy().tobytes()


@pytest.mark.parametrize("device", DEVICES)
def test_an_execute_without_its_generator_runs_nothing(device):
    sess = make_session(device)
    _ok(sess, action=A.ACTION_CREATE, id=5, seed=1)
    h = _bernoulli(sess, 0, 5).graph_registered.graph_hash
    _rt(sess, op=S.OP_GENERATOR, released_generators=[5])  # a release only
    real_bind = sess.executor.bind

    def bind(*a, **k):
        raise AssertionError("bind allocated before the generator lookup")

    sess.executor.bind = bind  # the lookup comes first, before any allocation
    e = _refused(_execute(sess, h, outputs=2))
    sess.executor.bind = real_bind
    assert "not in this session" in e.message and b"\x01" * 16 not in sess.handles.t
    _ok(sess, action=A.ACTION_CREATE, id=5, seed=1)  # checked again at every execute
    assert _execute(sess, h, outputs=2).WhichOneof("body") == "execute_result"


def test_graph_generator_arguments_are_checked():
    sess = make_session("cpu")
    for arg in (gpb.Arg(generator=0), gpb.Arg(i=5)):
        g = graph(sess, [(torch.float32, (4,))], [("aten.bernoulli.default", [tin(0), arg])], [(torch.float32, (4,))])
        assert register(sess, g).WhichOneof("body") == "error"
    gens = list(range(1, wgraph.GENERATORS_PER_GRAPH + 2))
    r = _bernoulli(sess, *gens, n=4)
    assert r.WhichOneof("body") == "error" and "at most" in r.error.message


def test_the_table_is_checked_and_bounded(monkeypatch):
    sess = make_session("cpu")
    _ok(sess, action=A.ACTION_CREATE, id=7, seed=1)
    for kw in ({"action": A.ACTION_CREATE, "id": 7}, {"action": A.ACTION_CREATE, "id": 0},
               {"action": A.ACTION_MANUAL_SEED, "id": 8}, {"action": A.ACTION_GET_STATE, "id": 8},
               {"action": A.ACTION_GRAPHSAFE_SET_STATE, "id": 7, "other": 9},
               {"action": A.ACTION_SYNC, "live": [1, 2], "live_seeds": [1]}):
        _refused(_gen(sess, **kw))
    _refused(_gen(sess, action=A.ACTION_INVALID), cpb.ERROR_PROTOCOL)
    monkeypatch.setattr(generators, "GENERATORS_MAX", 2)
    _ok(sess, action=A.ACTION_CLONE_STATE, id=7, other=8)
    _refused(_gen(sess, action=A.ACTION_CREATE, id=9), cpb.ERROR_RESOURCE_LIMIT)
    _refused(_rt(sess, op=S.OP_GENERATOR, released_generators=[1, 2, 3]), cpb.ERROR_RESOURCE_LIMIT)


@pytest.mark.parametrize("device", DEVICES)
def test_a_bad_state_never_reaches_the_generator(device):
    sess = make_session(device)
    _ok(sess, action=A.ACTION_CREATE, id=3, seed=9)
    before = _ok(sess, action=A.ACTION_GET_STATE, id=3).generator_state
    for state in (b"", b"\x00" * 3, b"\x00" * (generators.STATE_MAX + 1)):
        _refused(_gen(sess, action=A.ACTION_SET_STATE, id=3, state=state))
    if device == "cuda":
        bad = bytearray(before)
        bad[8] = 3  # a Philox offset that is not a multiple of 4
        _refused(_gen(sess, action=A.ACTION_SET_STATE, id=3, state=bytes(bad)))
        _refused(_gen(sess, action=A.ACTION_SET_OFFSET, id=3, offset=3))
    assert _ok(sess, action=A.ACTION_GET_STATE, id=3).generator_state == before


def test_sync_keeps_live_generators_and_drops_others():
    sess = make_session("cpu")
    for gid in (1, 2):
        _ok(sess, action=A.ACTION_CREATE, id=gid, seed=gid)
    _ok(sess, action=A.ACTION_MANUAL_SEED, id=2, seed=50)
    _ok(sess, action=A.ACTION_SYNC, live=[2, 3], live_seeds=[2, 30])
    t = sess.generators.t
    assert set(t) == {2, 3} and t[2].initial_seed() == 50 and t[3].initial_seed() == 30


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_worker_cuda_graph_never_keeps_a_generator():
    sess = make_session("cuda")
    _ok(sess, action=A.ACTION_CREATE, id=5, seed=1)
    h = _bernoulli(sess, 5).graph_registered.graph_hash
    prog = sess.programs[h]
    sess.executor.compile(prog)
    assert prog.generators == (5,) and not GraphCache.eligible(prog)
    draws = set()
    for k in range(4):
        assert _execute(sess, h, bytes([k + 2]) * 16).WhichOneof("body") == "execute_result"
        draws.add(tuple(sess.handles.t[bytes([k + 2]) * 16].cpu().tolist()))
    assert len(draws) == 4  # each execute drew anew


def test_the_worker_needs_no_numpy(monkeypatch):
    """The worker runtime has no numpy: the state crosses as bytes."""
    sess = make_session("cpu")
    _ok(sess, action=A.ACTION_CREATE, id=6, seed=2)

    def refuse(self, *a, **k):
        raise RuntimeError("Numpy is not available")

    monkeypatch.setattr(torch.Tensor, "numpy", refuse)
    st = _ok(sess, action=A.ACTION_GET_STATE, id=6).generator_state
    assert st == bytes(torch.Generator().manual_seed(2).get_state().tolist())
