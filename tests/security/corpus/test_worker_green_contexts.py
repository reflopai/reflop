# SPDX-License-Identifier: Apache-2.0
"""CUDA green contexts of a session's worker (ADR-170) are Guest-chosen
requests: contexts and SM partitions are checked before anything is made,
an execute's contexts before anything runs, the session's stream is current
again after a tagged execute, the native contexts a session makes are
bounded and never destroyed while it lasts (the driver keeps a destroyed
context's memory), and a CPU worker refuses them."""

from __future__ import annotations

import pytest
import torch
from helpers import F, call, graph, make_session, register, tensor_binding, tin, tnode
from reflop_worker import green, memdebug
from reflop_worker._pb import compute_pb2 as cpb

S = cpb.SessionRuntime
G = cpb.GreenContextSpec
STEP = cpb.SmStep
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _rt(sess, **kw):
    out = call(sess, cpb.Envelope(request_id=1, session_runtime=S(**kw)))
    assert len(out) == 1
    return out[0]


def _ok(sess, **kw):
    r = _rt(sess, **kw)
    assert r.WhichOneof("body") == "session_runtime_reply", r.error
    return r.session_runtime_reply


def _refused(sess, code=cpb.ERROR_BINDING, **kw):
    r = _rt(sess, **kw)
    assert r.WhichOneof("body") == "error" and r.error.code == code, (kw, r)
    return r.error


def _count(n):
    return STEP(kind=STEP.KIND_COUNT, num_sms=n)


def _create(sess, n, **kw):
    return _ok(sess, op=S.OP_CREATE_GREEN_CONTEXT, green_context=G(id=n, **kw))


def _graph(sess, n=64):
    g = graph(sess, [(torch.float32, (n, n))],
              [("aten.mul.Scalar", [tin(0), F(2.0)]), ("aten.add.Scalar", [tnode(0), F(1.0), F(1.0)])],
              [(torch.float32, (n, n))])
    return register(sess, g).graph_registered.graph_hash


def _execute(sess, h, handle, contexts, n=64, nonce=91):
    ex = cpb.Execute(graph_hash=h, tag_nonce=nonce)
    ex.bindings.append(tensor_binding(torch.ones(n, n)))
    ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_STORE, handle=handle))
    r = _rt(sess, op=S.OP_TAG_NEXT_EXECUTE, tags=cpb.Tags(contexts=contexts, nonce=nonce))
    if r.WhichOneof("body") == "error":
        return r
    return call(sess, cpb.Envelope(request_id=2, execute=ex))[0]


def _version(sess):
    return _ok(sess, op=S.OP_GREEN_CONTEXT_INFO).green_info.version


def _need_green(sess, version=12080, sms=24):
    if _version(sess) < version:
        pytest.skip(f"the CUDA driver or cuda.bindings is older than {version}")
    if torch.cuda.get_device_properties(0).multi_processor_count < sms:
        pytest.skip(f"these cases split {sms} SMs")


def test_a_cpu_worker_has_no_green_contexts():
    sess = make_session("cpu")
    assert _ok(sess, op=S.OP_GREEN_CONTEXT_INFO).green_info.version == 0
    _refused(sess, op=S.OP_CREATE_GREEN_CONTEXT, green_context=G(id=1, has_sm=True, sm=[_count(8)]))
    _refused(sess, op=S.OP_SM_PARTITIONS)
    _refused(sess, op=S.OP_RELEASE_GREEN_CONTEXTS, released_green_contexts=[1])
    _refused(sess, op=S.OP_TAG_NEXT_EXECUTE, tags=cpb.Tags(contexts=[0, 1], nonce=3))


@cuda
def test_info_describes_the_device():
    sess = make_session("cuda")
    info = _ok(sess, op=S.OP_GREEN_CONTEXT_INFO).green_info
    if info.version < 12080:
        pytest.skip("no green contexts here")
    assert info.device.sm_count == torch.cuda.get_device_properties(0).multi_processor_count
    assert info.locality_domains >= 1
    if info.version >= 13010:
        assert info.max_workqueue_concurrency > 0


@cuda
def test_specs_are_checked_before_a_context_is_made():
    sess = make_session("cuda")
    _need_green(sess, 13010)
    total = torch.cuda.get_device_properties(0).multi_processor_count
    for spec in (G(id=0, has_sm=True, sm=[_count(8)]),  # no number
                 G(id=2),  # no SMs, no workqueue
                 G(id=3, sm=[_count(8)]),  # steps without has_sm
                 G(id=4, has_sm=True, sm=[_count(8)], workqueue_concurrency_limit=2),  # a limit needs a scope
                 G(id=5, has_sm=True, sm=[STEP(kind=STEP.KIND_INVALID)]),
                 G(id=6, has_sm=True, sm=[_count(8)] * (green.STEPS_MAX + 1)),
                 G(id=7, has_sm=True, sm=[STEP(kind=STEP.KIND_CONTEXT, context=99)]),  # not the session's
                 G(id=8, has_sm=True, sm=[STEP(kind=STEP.KIND_SPLIT, groups=[cpb.SmGroup(num_sms=8)], take=5)]),
                 G(id=9, has_sm=True, sm=[STEP(kind=STEP.KIND_SPLIT, take=0)]),  # no groups
                 G(id=10, has_sm=True, sm=[STEP(kind=STEP.KIND_SPLIT, groups=[cpb.SmGroup(backfill=True),
                                                                             cpb.SmGroup(num_sms=8)], take=1)])):
        _refused(sess, op=S.OP_CREATE_GREEN_CONTEXT, green_context=spec)
    assert not sess.green.natives and not sess.green.guest
    # What CUDA refuses comes back as PyTorch's RuntimeError text.
    for n in (0, total + 1):
        r = _create(sess, 11, has_sm=True, sm=[_count(n)])
        assert r.green_error == f"Invalid number of SMs requested for green context: {n} (device has {total} SMs)"
        assert not r.sm_partitions
    assert not sess.green.guest
    assert _create(sess, 12, has_sm=True, sm=[_count(8)]).sm_partitions[0].sm_count == 8
    _refused(sess, op=S.OP_CREATE_GREEN_CONTEXT, green_context=G(id=12, has_sm=True, sm=[_count(8)]))


@cuda
def test_partitions_split_and_name_contexts():
    sess = make_session("cuda")
    _need_green(sess, 13010)
    groups = [cpb.SmGroup(num_sms=8), cpb.SmGroup(num_sms=16)]
    parts = _ok(sess, op=S.OP_SM_PARTITIONS, sm_steps=[STEP(kind=STEP.KIND_SPLIT, groups=groups)]).sm_partitions
    assert [(p.sm_count, p.remainder) for p in parts][:2] == [(8, False), (16, False)]
    total = torch.cuda.get_device_properties(0).multi_processor_count
    if total > 24:
        assert parts[2].remainder and parts[2].sm_count == total - 24
    second = [STEP(kind=STEP.KIND_SPLIT, groups=groups, take=1)]
    _create(sess, 1, has_sm=True, sm=second)
    own = _ok(sess, op=S.OP_SM_PARTITIONS, sm_steps=[STEP(kind=STEP.KIND_CONTEXT, context=1)]).sm_partitions
    assert [p.sm_count for p in own] == [16]
    sub = [STEP(kind=STEP.KIND_CONTEXT, context=1), STEP(kind=STEP.KIND_SPLIT, groups=[cpb.SmGroup(num_sms=8)])]
    assert _ok(sess, op=S.OP_SM_PARTITIONS, sm_steps=sub).sm_partitions[0].sm_count == 8
    _refused(sess, op=S.OP_SM_PARTITIONS,
             sm_steps=[STEP(kind=STEP.KIND_SPLIT, groups=[cpb.SmGroup(num_sms=8)] * (green.GROUPS_MAX + 1))])


@cuda
def test_native_contexts_are_shared_bounded_and_kept(monkeypatch):
    sess = make_session("cuda")
    _need_green(sess)
    gc = sess.green
    _create(sess, 1, has_sm=True, sm=[_count(8)])
    _create(sess, 2, has_sm=True, sm=[_count(8)])  # the same settings: one native context
    assert len(gc.natives) == 1 and gc.guest[1] is gc.guest[2]
    monkeypatch.setattr(green, "CONTEXTS_MAX", 2)
    _create(sess, 3, has_sm=True, sm=[_count(16)])
    e = _refused(sess, cpb.ERROR_RESOURCE_LIMIT, op=S.OP_CREATE_GREEN_CONTEXT,
                 green_context=G(id=4, has_sm=True, sm=[_count(24)]))
    assert "at most 2" in e.message
    # Released contexts keep their native one, which serves the same settings again.
    _ok(sess, op=S.OP_RELEASE_GREEN_CONTEXTS, released_green_contexts=[1, 2, 3])
    assert not gc.guest and len(gc.natives) == 2
    _create(sess, 5, has_sm=True, sm=[_count(16)])
    _refused(sess, cpb.ERROR_RESOURCE_LIMIT, op=S.OP_CREATE_GREEN_CONTEXT,
             green_context=G(id=6, has_sm=True, sm=[_count(24)]))
    monkeypatch.setattr(green, "GUEST_CONTEXTS_MAX", 1)
    _refused(sess, cpb.ERROR_RESOURCE_LIMIT, op=S.OP_CREATE_GREEN_CONTEXT,
             green_context=G(id=7, has_sm=True, sm=[_count(16)]))
    _refused(sess, cpb.ERROR_RESOURCE_LIMIT, op=S.OP_RELEASE_GREEN_CONTEXTS, released_green_contexts=[8, 9])


@cuda
def test_a_tagged_execute_runs_on_the_context_stream_in_order(monkeypatch):
    sess = make_session("cuda")
    _need_green(sess)
    _create(sess, 1, has_sm=True, sm=[_count(8)])
    stream = sess.green.stream(1)
    base = torch.cuda.current_stream()
    seen = []
    real = torch.cuda.set_stream

    def set_stream(s):
        seen.append(s)
        real(s)

    monkeypatch.setattr(memdebug.torch.cuda, "set_stream", set_stream)
    h = _graph(sess)
    r = _execute(sess, h, b"\x01" * 16, [0, 1])
    assert r.WhichOneof("body") == "execute_result", r
    assert seen == [stream, base]  # the second node on the context's stream, then back
    assert torch.cuda.current_stream() == base
    assert torch.equal(sess.handles.t[b"\x01" * 16].cpu(), torch.full((64, 64), 3.0))
    seen.clear()
    r = _execute(sess, h, b"\x02" * 16, [1, 0], nonce=92)
    assert r.WhichOneof("body") == "execute_result" and seen == [stream, base]
    assert torch.equal(sess.handles.t[b"\x02" * 16].cpu(), torch.full((64, 64), 3.0))
    # An execute whose context is unknown, or whose contexts do not match
    # its nodes, runs nothing.
    assert _execute(sess, h, b"\x03" * 16, [0, 7], nonce=93).error.code == cpb.ERROR_BINDING
    r = _execute(sess, h, b"\x04" * 16, [1], nonce=94)
    assert r.error.code == cpb.ERROR_BINDING and b"\x04" * 16 not in sess.handles.t
    _ok(sess, op=S.OP_RELEASE_GREEN_CONTEXTS, released_green_contexts=[1])
    assert _execute(sess, h, b"\x05" * 16, [1, 1], nonce=95).error.code == cpb.ERROR_BINDING
    assert torch.cuda.current_stream() == base


@cuda
def test_uploads_and_frees_carry_no_contexts():
    sess = make_session("cuda")
    _refused(sess, op=S.OP_TAG_NEXT_UPLOAD, tags=cpb.Tags(contexts=[1], handle=b"\x01" * 16))
    _refused(sess, op=S.OP_FREE_TAGGED, free_handles=[b"\x01" * 16], tags=cpb.Tags(sites=[1], contexts=[1]))


@cuda
def test_each_switch_waits_for_the_stream_before_it(monkeypatch):
    """A node on another stream waits for everything queued before it, and
    the session's stream waits for a context's work when the plan ends, an
    error included: without these waits the caching allocator could reuse
    a block one stream freed while the other still uses it."""
    from types import SimpleNamespace

    sess = make_session("cuda")
    _need_green(sess)
    _create(sess, 1, has_sm=True, sm=[_count(8)])
    _create(sess, 2, has_sm=True, sm=[_count(16)])
    g1, g2 = sess.green.stream(1), sess.green.stream(2)
    base = torch.cuda.current_stream()
    waits = []
    real = torch.cuda.Stream.wait_stream

    def wait_stream(self, other):
        waits.append((self, other))
        return real(self, other)

    monkeypatch.setattr(torch.cuda.Stream, "wait_stream", wait_stream)

    def plans(n):
        return [(0, SimpleNamespace(index=i)) for i in range(n)]

    for got in sess.memory.run_tagged(plans(4), None, None, [g1, g1, None, g2]):
        assert torch.cuda.current_stream() == [g1, g1, base, g2][got[1].index]
    assert waits == [(g1, base), (base, g1), (g2, base), (base, g2)]
    assert torch.cuda.current_stream() == base
    waits.clear()
    gen = sess.memory.run_tagged(plans(3), None, None, [None, g2, g1])
    next(gen)
    next(gen)  # on g2 when the plan fails
    gen.close()
    assert waits == [(g2, base), (base, g2)] and torch.cuda.current_stream() == base


@cuda
def test_a_context_destroyed_after_a_failure_still_counts(monkeypatch):
    """The driver keeps a destroyed context's memory, so every context CUDA
    made counts toward the session's limit, also one the worker had to
    destroy because a later call failed."""
    sess = make_session("cuda")
    _need_green(sess)
    monkeypatch.setattr(green, "CONTEXTS_MAX", 2)
    fail = [True]
    real = green.drv.cuGreenCtxStreamCreate

    class Drv:
        def __getattr__(self, name):
            if name == "cuGreenCtxStreamCreate" and fail[0]:
                return lambda *a: (green.drv.CUresult.CUDA_ERROR_INVALID_VALUE, None)
            return real if name == "cuGreenCtxStreamCreate" else getattr(green.drv_module, name)

    monkeypatch.setattr(green, "drv_module", green.drv, raising=False)
    monkeypatch.setattr(green, "drv", Drv())
    for n in (1, 2):
        assert "CUDA_ERROR_INVALID_VALUE" in _create(sess, n, has_sm=True, sm=[_count(8 * n)]).green_error
    assert sess.green.made == 2 and not sess.green.natives
    fail[0] = False
    _refused(sess, cpb.ERROR_RESOURCE_LIMIT, op=S.OP_CREATE_GREEN_CONTEXT,
             green_context=G(id=3, has_sm=True, sm=[_count(24)]))


@cuda
def test_a_context_from_another_shares_its_native_context():
    """A context made from another's resource (ctx.sm_partition) has that
    one's settings, so a chain of them never uses up the session's limit."""
    sess = make_session("cuda")
    _need_green(sess)
    _create(sess, 1, has_sm=True, sm=[_count(8)])
    for n in range(2, 6):
        _create(sess, n, has_sm=True, sm=[STEP(kind=STEP.KIND_CONTEXT, context=n - 1)])
    assert len(sess.green.natives) == 1 and sess.green.made == 1


@cuda
def test_releases_come_before_any_op():
    """released_green_contexts is applied whatever the request's op is,
    also one the worker answers early (RNG state, events)."""
    sess = make_session("cuda")
    _need_green(sess)
    _create(sess, 1, has_sm=True, sm=[_count(8)])
    _ok(sess, op=S.OP_GET_RNG_STATE, released_green_contexts=[1])
    assert 1 not in sess.green.guest
    _create(sess, 1, has_sm=True, sm=[_count(8)])  # the number is free again
    _ok(sess, op=S.OP_FREE_EVENTS, free_events=[5], released_green_contexts=[1])
    assert 1 not in sess.green.guest


@cuda
def test_an_execute_whose_tags_were_dropped_is_refused(monkeypatch):
    """More tags waiting than reflopd can hold requests drops the oldest;
    if that execute arrives anyway it is refused, not run outside its
    green context."""
    from reflop_worker import core

    sess = make_session("cuda")
    _need_green(sess)
    _create(sess, 1, has_sm=True, sm=[_count(8)])
    h = _graph(sess)
    monkeypatch.setattr(core, "TAGS_PENDING", 1)
    for nonce in (11, 12):
        _ok(sess, op=S.OP_TAG_NEXT_EXECUTE, tags=cpb.Tags(contexts=[0, 1], nonce=nonce))
    ex = cpb.Execute(graph_hash=h, tag_nonce=11)
    ex.bindings.append(tensor_binding(torch.ones(64, 64)))
    ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_STORE, handle=b"\x21" * 16))
    r = call(sess, cpb.Envelope(request_id=3, execute=ex))[0]
    assert r.WhichOneof("body") == "error" and r.error.code == cpb.ERROR_RESOURCE_LIMIT
    assert b"\x21" * 16 not in sess.handles.t
    ex.tag_nonce = 12
    ex.outputs[0].handle = b"\x22" * 16
    assert call(sess, cpb.Envelope(request_id=4, execute=ex))[0].WhichOneof("body") == "execute_result"
    assert "execute" not in vars(sess)  # nothing waits: the plain path again


@cuda
def test_an_execute_whose_tags_were_refused_is_refused():
    """The Guest sends an execute without waiting for its tags' answer: if
    the worker refused the tags (an unknown context), it refuses the
    execute too, instead of running it untagged."""
    sess = make_session("cuda")
    _need_green(sess)
    h = _graph(sess)
    _refused(sess, op=S.OP_TAG_NEXT_EXECUTE, tags=cpb.Tags(contexts=[0, 7], nonce=41))
    ex = cpb.Execute(graph_hash=h, tag_nonce=41)
    ex.bindings.append(tensor_binding(torch.ones(64, 64)))
    ex.outputs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_STORE, handle=b"\x31" * 16))
    r = call(sess, cpb.Envelope(request_id=5, execute=ex))[0]
    assert r.WhichOneof("body") == "error" and r.error.code == cpb.ERROR_RESOURCE_LIMIT
    assert b"\x31" * 16 not in sess.handles.t and "execute" not in vars(sess)
