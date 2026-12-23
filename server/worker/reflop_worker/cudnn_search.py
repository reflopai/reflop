# SPDX-License-Identifier: Apache-2.0
"""Bound the memory of cuDNN's convolution search (ADR-203).

With the Guest's cudnn_benchmark on, PyTorch times cuDNN's algorithms the
first time it sees a convolution. For that it takes the largest workspace any
of them can use and the GPU can still give: most of the free memory, for a
moment, which other sessions and the Owner's programs then miss. Nothing in
V5 counts it, since only cuDNN knows the size.

The search runs under a lower limit on this worker's allocator: what it
reserves now, twice the convolution's own tensors, and ROOM. Algorithms that
need more are left out. When the convolution does not fit that way, it runs
again with more room, and last with no limit but the session's own, so nothing
that ran before fails.

A program's shapes are fixed, so its searches happen in its first execute: a
wrapper around the kernel sets the limit and, once the kernel ran, takes itself
out of the plan.
Later executes run the plan as compiled, and find cuDNN's choice in PyTorch's
cache. That cache drops the least recently used of 10,000 convolutions, so
the wrappers go back in after REARM calls of them: a convolution without its
wrapper ran since then, and no more than 2 * REARM others did (a backward is
two).
"""

from __future__ import annotations

import weakref

import torch

from .graph import Program, Ref

SEARCHED = frozenset({"aten.convolution.default", "aten.convolution_backward.default"})
ROOM = 512 << 20
REARM = 4000
# What PyTorch raises, as a RuntimeError, when no algorithm could run: each
# one's out-of-memory error is dropped on the way (Conv_v8.cpp, Conv_v7.cpp).
NONE_RAN = ("FIND was unable to find an engine", "Unable to find a valid cuDNN algorithm")


class Searches:
    """The convolutions of one worker that ran their first call."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.done: list[tuple] = []  # (weak reference to the program, node's place in the plan, room)

    def bound(self, prog: Program, plans: list) -> None:
        """Wrap the convolutions of a program just compiled (plan[1] is the
        node, plan[2] its kernel). For sessions with cudnn_benchmark on."""
        for i, p in enumerate(plans):
            node = p[1]
            if node.op.name in SEARCHED:
                refs = {a for a in node.args if isinstance(a, Ref)} | {Ref(node.index, k) for k in range(node.outputs)}
                own = sum(m.numel() * m.element_size() for m in map(prog.metas.get, refs) if m is not None)
                self._wrap(weakref.ref(prog), plans, i, 2 * own + ROOM)

    def _wrap(self, prog, plans: list, i: int, room: int) -> None:
        p = plans[i]
        plans[i] = (*p[:2], _FirstCall(p[2], self, prog, i, room), *p[3:])

    def ran(self, prog, i: int, room: int) -> None:
        self.done.append((prog, i, room))
        if len(self.done) >= REARM:
            done, self.done = self.done, []
            for ref, k, r in done:
                live = ref()
                if live is not None:
                    self._wrap(ref, live._compiled[0], k, r)


class _FirstCall:
    def __init__(self, fn, searches: Searches, prog, index: int, room: int) -> None:
        self.fn, self.searches, self.prog, self.index, self.room = fn, searches, prog, index, room

    def __call__(self, *args, **kw):
        out = self._search(args, kw)
        # Only now: a call that failed may search again the next time.
        plans = self.prog()._compiled[0]  # the program that is running
        p = plans[self.index]
        plans[self.index] = (*p[:2], self.fn, *p[3:])
        self.searches.ran(self.prog, self.index, self.room)
        return out

    def _search(self, args, kw):
        dev = self.searches.device
        total = torch.cuda.get_device_properties(dev).total_memory
        own = torch.cuda.get_per_process_memory_fraction(dev)  # the Guest's limit, or 1.0
        for room in (self.room, 4 * self.room):
            limit = (torch.cuda.memory_reserved(dev) + room) / total
            if limit >= own:
                break
            torch.cuda.set_per_process_memory_fraction(limit, dev)
            try:
                return self.fn(*args, **kw)
            except torch.OutOfMemoryError:
                pass
            except RuntimeError as e:
                if not any(s in str(e) for s in NONE_RAN):
                    raise
            finally:
                torch.cuda.set_per_process_memory_fraction(own, dev)
        return self.fn(*args, **kw)
