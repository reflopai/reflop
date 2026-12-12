# SPDX-License-Identifier: Apache-2.0
"""How a read waits for the GPU in the worker (GH#178, ADR-119).

Regression: the host copy of a read (a fetch, or a value an execute returns) waited for the GPU with CUDA's default
spin, so a worker kept a CPU core busy for as long as the GPU was behind
(0.97 cores on a GPU-bound CNN step read every 5 steps, about half of it
spinning). A read whose previous wait was long now waits on a blocking
event first; short waits keep the spin, whose wake-up a small step needs.
"""

from __future__ import annotations

import pytest
import torch
from reflop_worker.hostwait import HostWait


class FakeEvent:
    def __init__(self, log):
        self.log = log

    def record(self):
        self.log.append("record")

    def synchronize(self):
        self.log.append("synchronize")


def wait_with_log():
    log = []
    made = []

    def new_event():
        made.append(1)
        return FakeEvent(log)

    return HostWait(new_event), log, made


def test_the_first_read_spins():
    w, log, made = wait_with_log()
    w.before()
    assert log == [] and made == []


def test_short_waits_keep_spinning():
    w, log, _ = wait_with_log()
    for _ in range(5):
        w.before()
        w.after(HostWait.LONG_S / 2)
    assert log == []


def test_a_long_wait_makes_the_next_read_block():
    w, log, made = wait_with_log()
    w.before()
    w.after(HostWait.LONG_S * 4)
    w.before()
    assert log == ["record", "synchronize"]
    w.after(HostWait.LONG_S * 4)
    w.before()
    assert log == ["record", "synchronize"] * 2
    assert made == [1]  # one event, reused


def test_it_goes_back_to_spinning_when_waits_get_short():
    w, log, _ = wait_with_log()
    w.after(HostWait.LONG_S * 4)
    w.before()
    w.after(HostWait.LONG_S / 10)  # the blocking wait was short: the GPU caught up
    w.before()
    assert log == ["record", "synchronize"]


def test_threshold():
    assert HostWait.LONG_S == 500e-6


CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _session(index):
    import reflop
    from reflop import session as rsession

    dev = reflop.device(index=index, local="cuda")
    worker = rsession._sessions[index].conn.worker
    assert worker.host_wait is not None and worker.executor.host_wait is worker.host_wait
    a_cpu = torch.randn(1024, 1024, generator=torch.Generator().manual_seed(178))
    return dev, worker, a_cpu, a_cpu.to(dev)


_KEEP = []


def _busy(a):
    """Tens of milliseconds of GPU work, queued before the read. Its result is kept: the client sends only work
    whose result something holds."""
    b = a
    for _ in range(60):
        b = torch.tanh(b @ a)
    _KEEP[:] = [b.sum()]


def _check_path(worker, read, want, monkeypatch, path):
    from reflop_worker import core

    used = []
    orig = core.Session.fetch

    def fetch(self, *args):
        used.append(1)
        return orig(self, *args)

    monkeypatch.setattr(core.Session, "fetch", fetch)
    wait = worker.host_wait
    read()                                          # warm-up: the first execute sets up cuBLAS and waits there
    wait.last_s = 0.0
    assert torch.equal(read(), want)               # spins, and is timed as long
    assert wait.last_s > HostWait.LONG_S and wait._event is None
    for _ in range(3):
        assert torch.equal(read(), want)           # waits on the blocking event first
        assert wait._event is not None and wait.last_s > HostWait.LONG_S
    assert bool(used) == (path == "fetch")


@CUDA
def test_a_value_returned_by_an_execute(monkeypatch):
    dev, worker, a_cpu, a = _session(119)

    def read():
        _busy(a)
        return (a[0] * 2).cpu()       # computed and returned by the same execute
    _check_path(worker, read, a_cpu[0] * 2, monkeypatch, "inline")


@CUDA
def test_a_fetched_value(monkeypatch):
    import reflop

    dev, worker, a_cpu, a = _session(120)
    y = a[0] * 2
    reflop.synchronize()              # y is stored on the server: reading it later is a fetch

    def read():
        _busy(a)
        return y.cpu()
    _check_path(worker, read, a_cpu[0] * 2, monkeypatch, "fetch")


@CUDA
def test_a_checkpoint_write_sleeps_while_the_gpu_catches_up(tmp_path):
    """GH#207: the snapshot and checkpoint writer's first wait lasts as long as the GPU is behind the cut. It spun
    there; now its thread sleeps, so its CPU time is the copy and write alone."""
    import os
    import threading
    import time
    from types import SimpleNamespace

    from reflop_worker.checkpoint import Ring, Writer

    dev = torch.device("cuda")
    w = Writer(SimpleNamespace(device=dev))
    w.ring = Ring(dev)
    a = torch.randn(2048, 2048, device=dev) * 1e-3
    item = torch.randn(1 << 20, device=dev)
    torch.cuda.synchronize()
    took = {}
    try:
        for warm in (True, False):
            b = a
            for _ in range(1 if warm else 200):
                b = b @ a                                     # GPU work queued before the cut
            ev = torch.cuda.Event()
            ev.record()
            fd = os.open(tmp_path / "ck", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)

            def run(fd=fd, ev=ev):
                t0, c0 = time.perf_counter(), time.thread_time()
                w._write(fd, [("x", item)], b"h", ev)
                took.update(wall=time.perf_counter() - t0, cpu=time.thread_time() - c0)

            th = threading.Thread(target=run)
            th.start()
            th.join()
            os.close(fd)
    finally:
        w.ring.close()
    assert took["wall"] > 0.02, took                          # the writer did wait for the GPU
    assert took["cpu"] < took["wall"] / 4, took
    assert (tmp_path / "ck").read_bytes()[1:] == item.cpu().numpy().tobytes()
