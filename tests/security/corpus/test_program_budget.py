# SPDX-License-Identifier: Apache-2.0
"""The programs a session keeps are bounded by host RAM, not only by count
(ADR-202). Past the budget the oldest are unloaded to their encoded graph;
an execute of one validates it again and runs."""

from __future__ import annotations

import gc
import os
from types import SimpleNamespace

import pytest
import torch
from helpers import F, I, call, decode, graph, make_session, register, tensor_binding, tin, tnode
from reflop_worker import core
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker._pb import graph_pb2 as gpb
from test_corpus import expect

F32 = torch.float32
NODES = 50


def _graph(sess, k, nodes=NODES):
    """x * (k + 1), then relu again and again."""
    ns = [("aten.mul.Scalar", [tin(0), F(k + 1.0)])] + [("aten.relu.default", [tnode(i)]) for i in range(nodes - 1)]
    return graph(sess, [(F32, (3,))], ns, [(F32, (3,))])


def _register(sess, k):
    r = register(sess, _graph(sess, k))
    assert r.WhichOneof("body") == "graph_registered", r
    return r.graph_registered.graph_hash


def _execute(sess, h):
    ex = cpb.Execute(graph_hash=h)
    ex.bindings.append(tensor_binding(torch.ones(3)))
    ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN))
    return call(sess, cpb.Envelope(request_id=2, execute=ex))[0]


def _value(sess, h):
    e = _execute(sess, h)
    assert e.WhichOneof("body") == "execute_result", e
    return decode(e.execute_result.returned[0])[0].item()


def _budget(sess, programs):
    """Room for this many of the test's programs."""
    h = _register(sess, 0)
    sess.program_budget = sess.programs[h].host_bytes * programs + 1
    return h


def _consistent(sess):
    assert not set(sess.programs) & set(sess.unloaded)
    assert sess.program_bytes == sum(p.host_bytes for p in sess.programs.values())
    assert sess.unloaded_bytes == sum(map(len, sess.unloaded.values()))


@pytest.mark.parametrize("tagged", [False, True])
def test_an_unloaded_program_runs_as_before(tagged):
    sess = make_session()
    hs = [_budget(sess, 3)] + [_register(sess, k) for k in range(1, 8)]
    assert list(sess.programs) == hs[-3:] and list(sess.unloaded) == hs[:-3]
    assert sess.stats().graphs == 8
    _consistent(sess)
    if tagged:  # the path for memory sites and pools reads the cache itself
        sess.memory = SimpleNamespace(check_tags=lambda tags, n: None)
        sess.execute = lambda ex, rid=0, send=None: sess._execute_tagged(ex, rid, send, cpb.Tags())
    for k in (0, 7, 1, 0, 3):
        assert _value(sess, hs[k]) == k + 1.0
        assert hs[k] in sess.programs and len(sess.programs) == 3
        _consistent(sess)


def test_registering_an_unloaded_graph_again():
    sess = make_session()
    hs = [_budget(sess, 2)] + [_register(sess, k) for k in range(1, 5)]
    assert _register(sess, 0) == hs[0] and hs[0] in sess.programs
    _consistent(sess)


def test_a_reload_checks_the_quota_of_now():
    """An execute of an unloaded program is validated, not trusted."""
    sess = make_session()
    hs = [_budget(sess, 1), _register(sess, 1)]
    sess.init.device_memory_quota_bytes = 1
    err = _execute(sess, hs[0])
    expect(err.error, cpb.ERROR_QUOTA, cpb.STAGE_V5_SAFETY)
    assert hs[0] in sess.unloaded  # still there when the quota is raised
    _consistent(sess)
    sess.init.device_memory_quota_bytes = 0
    assert _value(sess, hs[0]) == 1.0


def test_one_program_larger_than_the_budget_stays():
    sess = make_session()
    _budget(sess, 0)
    h = _register(sess, 1)
    assert list(sess.programs) == [h] and _value(sess, h) == 2.0


def test_the_encoded_graphs_are_bounded_too():
    sess = make_session()
    hs = [_budget(sess, 1)]
    hs += [_register(sess, k) for k in range(1, 200)]
    _consistent(sess)
    assert sess.unloaded_bytes <= sess.program_budget // 4 and sess.unloaded
    expect(_execute(sess, hs[0]).error, cpb.ERROR_UNKNOWN_GRAPH)
    assert _value(sess, hs[-1]) == 200.0


def test_the_count_limit_covers_unloaded_programs():
    sess = make_session(max_graphs_per_session=5)
    hs = [_budget(sess, 2)] + [_register(sess, k) for k in range(1, 9)]
    assert len(sess.programs) + len(sess.unloaded) == 5
    _consistent(sess)
    expect(_execute(sess, hs[3]).error, cpb.ERROR_UNKNOWN_GRAPH)
    assert _value(sess, hs[4]) == 5.0
    one = make_session(max_graphs_per_session=1)
    hs = [_register(one, k) for k in range(3)]
    assert list(one.programs) == hs[-1:] and not one.unloaded and _value(one, hs[-1]) == 3.0


def test_the_budget_follows_the_worker_s_host_ram():
    assert make_session(host_budget=8 << 30).program_budget == 2 << 30
    assert make_session(host_budget=64 << 20).program_budget == core.MIN_PROGRAM_BUDGET
    assert make_session().program_budget == 4 << 30


def _rss():
    gc.collect()
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


@pytest.mark.skipif(not os.path.exists("/proc/self/statm"), reason="needs /proc")
@pytest.mark.parametrize("kind", ["relu", "unbind", "cat"])
def test_the_estimate_covers_what_a_program_keeps(kind):
    """host_bytes stands for real memory: long outputs and argument lists too."""
    sess = make_session()

    def make(k):
        if kind == "relu":
            return _graph(sess, k, 8000)
        if kind == "unbind":
            return graph(sess, [(F32, (64, 2 + k))], [("aten.unbind.int", [tin(0), I(0)])] * 500, [(F32, (2 + k,))])
        refs = gpb.Arg(tensors=gpb.TensorList(items=[gpb.ValueRef(graph_input=0)] * 64))
        return graph(sess, [(F32, (1 + k, 2))], [("aten.cat.default", [refs, I(0)])] * 1500, [(F32, (64 + 64 * k, 2))])
    graphs = [make(k) for k in range(4)]
    register(sess, graphs[0])  # one-time allocations
    before, counted = _rss(), sess.program_bytes
    for g in graphs[1:]:
        assert register(sess, g).WhichOneof("body") == "graph_registered"
    kept, counted = _rss() - before, sess.program_bytes - counted
    assert kept < 1.5 * counted, (kept, counted)
