# SPDX-License-Identifier: Apache-2.0
"""The Owner's execute_wall_ms on the GPU (ADR-184).

An execute is answered once its kernels are queued; unless the client asked
for a value back, nothing waits for the device, so reflopd's watchdog,
which times requests, never saw the GPU work. With a wall limit set, the
worker records a CUDA event before and after each execute and a thread
measures, for each execute in order, the time from its first kernel's start
(its start event completing) to its end event. An execute past the limit
calls on_over, which reports ERROR_TIMEOUT to reflopd and ends the worker:
CUDA kernels cannot be preempted, so ending the process is what stops them.

Time is counted in short steps, and a step longer than STEP_CAP (the process
was stopped: pause --now, a frozen cgroup) counts as STEP_CAP, so a
suspension is not charged to the execute.
"""
from __future__ import annotations

import collections
import threading
import time

POLL = 0.005  # seconds between queries of an end event
STEP_CAP = 0.25  # the most one poll step may add


class GpuWatch:
    def __init__(self, limit_ms: int, on_over, clock=time.monotonic, sleep=time.sleep) -> None:
        self.limit = limit_ms / 1000.0
        self.on_over = on_over
        self._clock, self._sleep = clock, sleep
        self._queue: collections.deque = collections.deque()
        self._cv = threading.Condition()
        self._stopped = False
        self._thread = threading.Thread(target=self._run, name="reflop-gpuwatch", daemon=True)
        self._thread.start()

    def set_limit(self, limit_ms: int) -> None:
        """A new limit (OwnerAllowed); 0 leaves executes unwatched."""
        self.limit = limit_ms / 1000.0

    def watch(self, start, end, what: str) -> None:
        """start and end are events recorded before and after an execute's
        kernels (anything with synchronize() and query())."""
        with self._cv:
            self._queue.append((start, end, what))
            self._cv.notify()

    def stop(self) -> None:
        with self._cv:
            self._stopped = True
            self._cv.notify()

    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._queue and not self._stopped:
                    self._cv.wait()
                if self._stopped:
                    return
                start, end, what = self._queue.popleft()
            start.synchronize()  # the execute's first kernel can start now
            spent = 0.0
            last = self._clock()
            while not end.query():
                self._sleep(POLL)
                now = self._clock()
                spent += min(now - last, STEP_CAP)
                last = now
                if self.limit and spent > self.limit:
                    self.on_over(what, spent)
                    return
