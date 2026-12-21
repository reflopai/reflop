# SPDX-License-Identifier: Apache-2.0
"""The Owner's execute_wall_ms on the GPU (ADR-184).

An execute is answered once its kernels are queued; unless the client asked
for a value back, nothing waits for the device, so reflopd's watchdog,
which times requests, never saw the GPU work. With a wall limit set, the
worker records timing events before and after each execute, and a thread
takes them in order:

- once an execute has finished, its GPU time is the events' own elapsed
  time, which counts neither the thread's polling nor a late look;
- while it still runs, the thread counts time from its start event in short
  steps, so an execute that never finishes is caught too. A step longer
  than STEP_CAP (the process was stopped: pause --now, a frozen cgroup)
  counts as nothing, and a step that would pass the limit is checked
  against the events again first.

An execute past the limit calls on_over, which reports ERROR_TIMEOUT to
reflopd and ends the worker: CUDA kernels cannot be preempted, so ending the
process is what stops them.
"""
from __future__ import annotations

import collections
import threading
import time

POLL = 0.005  # seconds between queries of an end event
STEP_CAP = 0.25  # a longer step means the process was stopped: not counted
TICK = 0.05  # the stop detector's period


class GpuWatch:
    def __init__(self, limit_ms: int, on_over, on_error=None, clock=time.monotonic, sleep=time.sleep,
                 detect_stops: bool = True) -> None:
        self.limit = limit_ms / 1000.0
        self.on_over = on_over
        # A failure of this thread (a CUDA error on an event) ends the worker
        # too: otherwise the limit would silently stop applying.
        self.on_error = on_error
        self._clock, self._sleep = clock, sleep
        self._queue: collections.deque = collections.deque()
        self._cv = threading.Condition()
        self._stopped = False
        self.checked = 0  # executes decided so far (tests wait on it)
        # When the process was last seen stopped (pause --now, a frozen
        # cgroup): an execute that overlapped it is judged on time that
        # leaves the stop out, or not at all. Only the Owner stops a worker.
        self.last_stop = float("-inf")
        self.last_tick = float("inf") if not detect_stops else time.monotonic()
        self._thread = threading.Thread(target=self._run, name="reflop-gpuwatch", daemon=True)
        self._thread.start()
        if detect_stops:
            threading.Thread(target=self._detect_stops, name="reflop-gpuwatch-stops", daemon=True).start()

    def _detect_stops(self) -> None:
        last = time.monotonic()
        while not self._stopped:
            time.sleep(TICK)
            now = time.monotonic()
            if now - last > STEP_CAP:
                self.last_stop = now
            last = self.last_tick = now

    def set_limit(self, limit_ms: int) -> None:
        """A new limit (OwnerAllowed); 0 leaves executes unwatched."""
        self.limit = limit_ms / 1000.0

    def watch(self, start, end, what: str, began: float | None = None) -> None:
        """start and end are timing events recorded before and after an
        execute's kernels (synchronize(), query() and elapsed_time() in ms,
        as torch.cuda.Event); began is the clock when start was recorded."""
        if began is None:
            began = self._clock()
        with self._cv:
            self._queue.append((start, end, what, began))
            self._cv.notify()

    def stop(self) -> None:
        with self._cv:
            self._stopped = True
            self._cv.notify()

    def wait_checked(self, n: int, timeout: float) -> bool:
        """Wait until n executes have been decided (for tests)."""
        with self._cv:
            return self._cv.wait_for(lambda: self.checked >= n, timeout)

    def _decided(self) -> None:
        with self._cv:
            self.checked += 1
            self._cv.notify_all()

    def _run(self) -> None:
        try:
            self._loop()
        except Exception as e:  # noqa: BLE001 - any failure ends the watch, and so the worker
            if self.on_error is not None:
                self.on_error(e)

    def _loop(self) -> None:
        while True:
            with self._cv:
                while not self._queue and not self._stopped:
                    self._cv.wait()
                if self._stopped:
                    return
                start, end, what, began = self._queue.popleft()
            start.synchronize()  # the execute's first kernel can start now
            spent = 0.0
            last = self._clock()
            over = stopped = polled = False
            while not end.query():
                polled = True
                self._sleep(POLL)
                now = self._clock()
                step = now - last
                last = now
                if step <= STEP_CAP:
                    spent += step
                else:
                    stopped = True
                limit = self.limit  # one read per comparison: set_limit may change it
                if limit and spent > limit and not end.query():
                    over = True
                    break
            if not over:
                # Finished: its own GPU time decides, unless the process was
                # stopped while it ran (pause --now blocks CUDA calls, so an
                # end event recorded after the stop carries it). Then the
                # polled time decides, which leaves the stop out, with one
                # poll step of slack; an execute never polled is not charged.
                limit = self.limit
                # A stop that ended just before this decision is seen only
                # at the detector's next tick: wait for a tick after now.
                now = time.monotonic()
                for _ in range(int(4 * TICK / 0.01)):
                    if self.last_tick >= now:
                        break
                    time.sleep(0.01)
                # No tick within the bound: a stop cannot be ruled out, so
                # the event time is not trusted either.
                unsure = self.last_tick < now
                if not (stopped or unsure or self.last_stop >= began):
                    spent = start.elapsed_time(end) / 1000.0
                    over = bool(limit) and spent > limit
                else:
                    over = polled and bool(limit) and spent > limit + POLL
            if over:
                self.on_over(what, spent)  # ends the worker in production
                self._decided()
                return
            self._decided()
