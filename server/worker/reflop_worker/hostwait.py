# SPDX-License-Identifier: Apache-2.0
"""How the worker waits for the GPU before it copies a value to the host (GH#178, ADR-119)."""

from __future__ import annotations

import torch


class HostWait:
    """A read (a fetch, or a value an execute returns) copies a device tensor
    to the host, and that copy waits for the work queued before it with
    CUDA's default spin, which keeps a CPU core busy for as long as the GPU is
    behind: about half of a worker's CPU time on a GPU-bound step. A read whose
    previous wait was long first waits on an event made with blocking sync,
    which puts the thread to sleep; the copy after it is then quick. A
    blocking wait wakes up about 45 us late, which a short wait cannot afford
    (a small step read every step lost 13 %), so short waits keep the spin.
    The copy itself, and what it returns, do not change."""

    LONG_S = 500e-6

    def __init__(self, new_event=None) -> None:
        self._new_event = new_event or (lambda: torch.cuda.Event(blocking=True))
        self._event = None
        self.last_s = 0.0

    def before(self) -> None:
        """Before the first host copy of a device tensor in a read."""
        if self.last_s > self.LONG_S:
            if self._event is None:
                self._event = self._new_event()
            self._event.record()
            self._event.synchronize()

    def after(self, seconds: float) -> None:
        """The time from before() to the end of that first copy."""
        self.last_s = seconds
