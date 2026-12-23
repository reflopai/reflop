# SPDX-License-Identifier: Apache-2.0
"""The Owner's execute_wall_ms on the GPU (ADR-184): an execute is answered
when its kernels are queued, so the worker times each execute's GPU work
itself and ends the worker past the limit."""
from __future__ import annotations

import threading
import time

import pytest
import torch
from helpers import INTS, NONE, F, graph, make_session, register, tnode
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker._pb import graph_pb2 as gpb
from reflop_worker._pb import worker_pb2 as wpb
from reflop_worker.gpuwatch import STEP_CAP, GpuWatch


class FakeEvent:
    """Done once the fake clock reaches done_at; at is its GPU timestamp
    (done_at unless given)."""

    def __init__(self, clock, done_at, at=None):
        self.clock, self.done_at = clock, done_at
        self.at = done_at if at is None else at

    def synchronize(self):
        while self.clock.t < self.done_at:
            self.clock.advance(0.001)

    def query(self):
        return self.clock.t >= self.done_at

    def elapsed_time(self, end):
        return (end.at - self.at) * 1000.0


class FakeClock:
    def __init__(self):
        self.t = 0.0
        self.lock = threading.Lock()

    def __call__(self):
        return self.t

    def advance(self, dt):
        with self.lock:
            self.t += dt


def watch(limit_ms, clock, sleep=None):
    over = []
    done = threading.Event()

    def on_over(what, spent):
        over.append((what, spent))
        done.set()

    w = GpuWatch(limit_ms, on_over, clock=clock, sleep=sleep or (lambda dt: clock.advance(dt)), detect_stops=False)
    return w, over, done


def test_an_execute_past_the_limit_is_reported():
    clock = FakeClock()
    w, over, done = watch(200, clock)
    w.watch(FakeEvent(clock, 0.0), FakeEvent(clock, 0.5), "execute 1")
    assert done.wait(5) and over[0][0] == "execute 1" and over[0][1] > 0.2


def test_queued_executes_are_timed_from_their_own_start():
    # Ten 100 ms executes queued at once: the last finishes 1 s after it was
    # queued, but each ran 100 ms, under a 200 ms limit.
    clock = FakeClock()
    w, over, done = watch(200, clock)
    for i in range(10):
        w.watch(FakeEvent(clock, 0.1 * i), FakeEvent(clock, 0.1 * (i + 1)), f"execute {i}")
    assert w.wait_checked(10, 5), w.checked
    w.stop()
    assert not done.is_set(), over


def test_a_suspension_is_not_charged():
    # The process stopped (pause --now) for an hour in the middle of a 50 ms
    # execute, under a limit shorter than STEP_CAP: the stopped hour adds
    # nothing, and the GPU timestamps show 50 ms.
    clock = FakeClock()
    jumped = []

    def sleep(dt):
        clock.advance(3600 if not jumped else dt)
        jumped.append(1)

    w, over, done = watch(int(STEP_CAP * 1000) // 2, clock, sleep)
    w.watch(FakeEvent(clock, 0.0), FakeEvent(clock, 3600.05, at=0.05), "execute 1")
    assert w.wait_checked(1, 5)
    assert not done.is_set(), over
    w.stop()


def test_a_fast_execute_is_not_charged_the_polling():
    # A 1 ms execute under a 2 ms limit: the thread's 5 ms poll would pass
    # the limit; the events' own time decides.
    clock = FakeClock()
    w, over, done = watch(2, clock)
    w.watch(FakeEvent(clock, 0.0), FakeEvent(clock, 0.001), "execute 1")
    assert w.wait_checked(1, 5)
    assert not done.is_set(), over
    w.stop()


def test_an_execute_seen_late_is_still_timed():
    # The thread looks only after a 500 ms execute has finished (it was
    # busy): the events' own time catches it.
    clock = FakeClock()
    clock.t = 0.6
    w, over, done = watch(200, clock)
    w.watch(FakeEvent(clock, 0.0, at=0.0), FakeEvent(clock, 0.5, at=0.5), "execute 1")
    assert done.wait(5) and over[0][1] > 0.2


def test_no_limit_watches_nothing():
    clock = FakeClock()
    w, over, done = watch(0, clock)
    w.watch(FakeEvent(clock, 0.0), FakeEvent(clock, 0.5), "execute 1")
    assert w.wait_checked(1, 5)
    assert not done.is_set()
    w.stop()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gpu_work_past_the_wall_limit_ends_the_worker():
    """A chain of large matmuls with a stored output: the ExecuteResult comes
    back as soon as the kernels are queued, and the watch reports the GPU
    work past the limit. The same execute under a long limit is not."""
    for limit_ms, want in ((150, True), (60_000, False)):
        s = make_session("cuda")
        s.limits.quota_execute_wall_ms = limit_ms
        over = threading.Event()
        s.on_gpu_over = lambda what, spent, over=over: over.set()
        n = 4096
        nodes = [("aten.full.default", [INTS(n, n), F(1e-4), NONE, NONE, gpb.Arg(device=s.gdevice), NONE])]
        for i in range(120):
            nodes.append(("aten.mm.default", [tnode(i), tnode(i)]))
        g = graph(s, [], nodes, [(torch.float32, (n, n))])
        h = register(s, g).graph_registered.graph_hash
        ex = cpb.Execute(graph_hash=h, outputs=[cpb.OutputSpec(kind=cpb.OutputSpec.KIND_STORE, handle=b"o" * 16)])
        out = []
        start = time.monotonic()
        s.handle(cpb.Envelope(request_id=5, execute=ex), out.append)
        answered = time.monotonic() - start
        assert out and out[0].HasField("execute_result"), out
        torch.cuda.synchronize()
        gpu = time.monotonic() - start
        assert gpu > 4 * answered, (answered, gpu)  # answered before the GPU work finished
        assert s.gpuwatch.wait_checked(1, 30)  # decided, not merely waited for
        assert over.is_set() == want, (limit_ms, gpu)
        s.gpuwatch.stop()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_validating_an_unloaded_program_is_not_gpu_time(monkeypatch):
    """An execute of a program the session unloaded (ADR-202) validates it
    again first. That is host work, however long, and the limit is on the GPU."""
    s = make_session("cuda")
    s.limits.quota_execute_wall_ms = 300
    over = threading.Event()
    s.on_gpu_over = lambda what, spent: over.set()
    hs = []
    for k in range(2):
        g = graph(s, [], [("aten.full.default", [INTS(4), F(k), NONE, NONE, gpb.Arg(device=s.gdevice), NONE])],
                  [(torch.float32, (4,))])
        hs.append(register(s, g).graph_registered.graph_hash)
        s.program_budget = s.program_bytes
    assert list(s.unloaded) == hs[:1]
    load = s._load
    loads = []
    monkeypatch.setattr(s, "_load", lambda *a: (loads.append(a[0]), time.sleep(0.8), load(*a))[2])
    out = []
    s.handle(cpb.Envelope(request_id=5, execute=cpb.Execute(
        graph_hash=hs[0], outputs=[cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN)])), out.append)
    assert out[0].HasField("execute_result"), out
    assert s.gpuwatch.wait_checked(1, 30) and not over.is_set()
    # One that fails is not validated twice, and the session goes on.
    s.init.device_memory_quota_bytes = 1
    s.handle(cpb.Envelope(request_id=7, execute=cpb.Execute(
        graph_hash=hs[1], outputs=[cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN)])), out.append)
    assert out.pop().error.code == cpb.ERROR_QUOTA and loads == hs[:2]
    assert s.gpuwatch.wait_checked(2, 30) and not over.is_set() and s._reload_error is None
    s.gpuwatch.stop()
    # A graph the session never had is still a refusal, and takes its tags along.
    s.tag_next_execute(cpb.Tags(nonce=9, sites=[1]))
    s.handle(cpb.Envelope(request_id=6, execute=cpb.Execute(graph_hash=b"?" * 32, tag_nonce=9)), out.append)
    assert out[1].error.code == cpb.ERROR_UNKNOWN_GRAPH
    assert not s._exec_tags and not s._tag_entries


def test_wall_limit_reaches_a_running_session():
    s = make_session("cpu")
    s.set_quotas(wpb.OwnerAllowed(execute_wall_ms=1234))
    assert s.limits.quota_execute_wall_ms == 1234


def test_a_watch_failure_ends_the_worker():
    """A CUDA error on an event stops the watch thread: on_error ends the
    worker, so the limit never silently stops applying."""
    class Broken:
        def synchronize(self):
            raise RuntimeError("CUDA error: an illegal memory access")

    failed = threading.Event()
    w = GpuWatch(200, lambda *a: None, on_error=lambda e: failed.set())
    w.watch(Broken(), Broken(), "execute 1")
    assert failed.wait(5)


def test_a_pause_during_an_execute_is_not_charged():
    """pause --now blocks CUDA calls, so an end event recorded after it
    carries the stop in its timestamp; once the thread has seen the stop,
    its polled time decides."""
    clock = FakeClock()
    jumped = []

    def sleep(dt):
        clock.advance(3600 if not jumped else dt)
        jumped.append(1)

    w, over, done = watch(200, clock, sleep)
    w.watch(FakeEvent(clock, 0.0, at=0.0), FakeEvent(clock, 3600.05, at=3600.05), "execute 1")
    assert w.wait_checked(1, 5)
    assert not done.is_set(), over
    w.stop()


def test_a_stop_before_the_watch_saw_the_execute():
    """The process stopped between the start event and the end event's
    record, before the thread had the execute: the stop detector marks it,
    and the execute, never polled, is not charged."""
    clock = FakeClock()
    w, over, done = watch(200, clock)
    w.last_stop = 5.0  # the detector saw a stop after the execute began
    clock.t = 10.0
    w.watch(FakeEvent(clock, 0.0, at=0.0), FakeEvent(clock, 9.0, at=9.0), "execute 1", began=1.0)
    assert w.wait_checked(1, 5)
    assert not done.is_set(), over
    w.stop()


def test_a_short_execute_after_a_stop_gets_one_poll_of_slack():
    """A 1 ms execute under a 2 ms limit, polled across a stop: its polled
    time is one 5 ms step, within the limit plus one poll."""
    clock = FakeClock()
    steps = []

    def sleep(dt):
        clock.advance(3600 if not steps else dt)
        steps.append(1)

    w, over, done = watch(2, clock, sleep)
    w.watch(FakeEvent(clock, 0.0, at=0.0), FakeEvent(clock, 3600.001, at=3600.001), "execute 1")
    assert w.wait_checked(1, 5)
    assert not done.is_set(), over
    w.stop()


def test_a_stop_just_before_the_decision_is_seen():
    """The Owner stops the process inside an execute, and the end event is
    recorded right after resume, before the stop detector's next tick. The
    decision waits for that tick (simulated here 60 ms later), sees the
    stop, and does not charge the execute its event time."""
    class HostEvent:
        def __init__(self, t):
            self.t = t

        def synchronize(self):
            pass

        def query(self):
            return True

        def elapsed_time(self, end):
            return (end.t - self.t) * 1000.0

    over = threading.Event()
    w = GpuWatch(100, lambda *a: over.set(), detect_stops=False)
    w.last_tick = 0.0  # the detector has not ticked since the stop

    def detector_tick():
        time.sleep(0.06)
        w.last_stop = time.monotonic()
        w.last_tick = time.monotonic()

    began = time.monotonic()
    threading.Thread(target=detector_tick, daemon=True).start()
    w.watch(HostEvent(0.0), HostEvent(0.3), "execute 1", began)  # 300 ms of event time, a stop inside
    assert w.wait_checked(1, 5)
    assert not over.is_set()
    w.stop()


def test_no_detector_tick_means_no_event_time():
    """The stop detector does not tick at all within the bound: a stop
    cannot be ruled out, so an execute never polled is not charged its
    event time."""
    class HostEvent:
        def __init__(self, t):
            self.t = t

        def synchronize(self):
            pass

        def query(self):
            return True

        def elapsed_time(self, end):
            return (end.t - self.t) * 1000.0

    over = threading.Event()
    w = GpuWatch(100, lambda *a: over.set(), detect_stops=False)
    w.last_tick = 0.0  # and it never ticks again
    w.watch(HostEvent(0.0), HostEvent(0.3), "execute 1", time.monotonic())
    assert w.wait_checked(1, 5)
    assert not over.is_set()
    w.stop()
