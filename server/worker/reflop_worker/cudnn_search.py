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

PyTorch keeps cuDNN's choice for the shapes, which a program fixes, and for how
the tensors are aligned (up to 32 bytes), which it does not: a stored slice of
a tensor can start anywhere. So a wrapper around the kernel looks at the
addresses, and sets the limit for an alignment that has not run yet. PyTorch
drops the least recently used of 10,000 choices, so after REARM such calls the
wrappers forget what ran: a call without the limit follows one of the same
convolution, with no more than 2 * REARM others in between (a backward is two).
"""

from __future__ import annotations

import torch

from .graph import Program, Ref

SEARCHED = {"aten.convolution.default": 2, "aten.convolution_backward.default": 3}  # -> its leading tensors
ROOM = 512 << 20
REARM = 4000
# What PyTorch raises, as a RuntimeError, when no algorithm could run: each
# one's out-of-memory error is dropped on the way (Conv_v8.cpp, Conv_v7.cpp).
NONE_RAN = ("FIND was unable to find an engine", "Unable to find a valid cuDNN algorithm")


class Searches:
    """The convolutions of one worker that run without the limit."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.ran: list[set] = []  # the wrappers' alignments, one entry per limited call

    def bound(self, prog: Program, plans: list) -> None:
        """Wrap the convolutions of a program just compiled (plan[1] is the
        node, plan[2] its kernel). For sessions with cudnn_benchmark on."""
        for i, p in enumerate(plans):
            node = p[1]
            tensors = SEARCHED.get(node.op.name)
            if tensors:
                refs = {a for a in node.args if isinstance(a, Ref)} | {Ref(node.index, k) for k in range(node.outputs)}
                own = sum(m.numel() * m.element_size() for m in map(prog.metas.get, refs) if m is not None)
                plans[i] = (*p[:2], self.wrap(p[2], tensors, 2 * own + ROOM), *p[3:])

    def wrap(self, fn, tensors: int, room: int):
        """fn, limited for an alignment of its leading tensors (2 or 3) that
        did not run yet. The outputs are new, so always aligned."""
        seen: set[int] = set()
        if tensors == 2:
            def run(a, b, *rest):
                key = (a.data_ptr() & 31) << 5 | b.data_ptr() & 31
                if key in seen:
                    return fn(a, b, *rest)
                return self._first(seen, key, fn, room, (a, b, *rest))
        else:
            def run(a, b, c, *rest):
                key = ((a.data_ptr() & 31) << 5 | b.data_ptr() & 31) << 5 | c.data_ptr() & 31
                if key in seen:
                    return fn(a, b, c, *rest)
                return self._first(seen, key, fn, room, (a, b, c, *rest))
        return run

    def _first(self, seen: set, key: int, fn, room: int, args: tuple):
        if len(self.ran) >= REARM:
            for s in self.ran:
                s.clear()
            self.ran = []
        self.ran.append(seen)  # a call that fails counts: half of a backward can have been cached
        out = self._search(fn, room, args)
        seen.add(key)  # only now: a call that failed may search again the next time
        return out

    def _search(self, fn, room: int, args: tuple):
        dev = self.device
        total = torch.cuda.get_device_properties(dev).total_memory
        # The Guest's limit. Without one it is 1.0, or more with cudaMallocAsync, which the setter refuses.
        own = min(torch.cuda.get_per_process_memory_fraction(dev), 1.0)
        for r in (room, 4 * room):
            limit = (torch.cuda.memory_reserved(dev) + r) / total
            if limit >= own:
                break
            torch.cuda.set_per_process_memory_fraction(limit, dev)
            try:
                return fn(*args)
            except torch.OutOfMemoryError:
                pass
            except RuntimeError as e:
                if not any(s in str(e) for s in NONE_RAN):
                    raise
            finally:
                torch.cuda.set_per_process_memory_fraction(own, dev)
        return fn(*args)
