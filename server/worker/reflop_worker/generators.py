# SPDX-License-Identifier: Apache-2.0
"""A session's explicit generators (ADR-171).

Under reflop run, torch.Generator(device="cuda") is a real generator of the
session's worker, on its device: the Guest names it by an id it chose, a
random 63-bit number, and a graph node's generator argument carries that id
(graph.GenRef). The worker binds the generator before each execute that
names it (Executor.generators_of), so random ops draw from it exactly as
they would from the same generator on a GPU of the Guest's own.

Generators hold a few bytes each (16 for CUDA, about 5 KB for a CPU
generator); a session holds at most GENERATORS_MAX. A checkpoint keeps their
states with the default generators' (checkpoint.RNG_GEN_PREFIX).
"""

from __future__ import annotations

import torch

from ._pb import compute_pb2 as cpb
from .errors import ReflopError

GENERATORS_MAX = 1024
STATE_MAX = 1 << 16  # core.RNG_STATE_MAX
_A = cpb.GeneratorRequest
_U64 = (1 << 64) - 1


def _refused(e: Exception) -> ReflopError:
    """PyTorch refused a value: the Guest raises its RuntimeError text."""
    return ReflopError(cpb.ERROR_BINDING, str(e)[:500])


class Generators:
    """A session's explicit generators: id -> torch.Generator."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.t: dict[int, torch.Generator] = {}

    def get(self, gid: int):
        return self.t.get(gid)

    def _of(self, gid: int) -> torch.Generator:
        g = self.t.get(gid)
        if g is None:
            raise ReflopError(cpb.ERROR_BINDING, f"generator {gid:#x} is not in this session")
        return g

    def _add(self, gid: int, g: torch.Generator) -> None:
        if gid == 0 or gid in self.t:
            raise ReflopError(cpb.ERROR_BINDING, f"generator {gid:#x} cannot be made")
        if len(self.t) >= GENERATORS_MAX:
            raise ReflopError(cpb.ERROR_RESOURCE_LIMIT, f"a session holds at most {GENERATORS_MAX} generators")
        self.t[gid] = g

    def _new(self, seed: int) -> torch.Generator:
        g = torch.Generator(self.device)
        g.manual_seed(seed)
        return g

    def state_numel(self) -> int:
        return torch.Generator(self.device).get_state().numel()

    def check_state(self, state: torch.Tensor) -> None:
        """set_state refuses some states (a Philox offset not a multiple of
        4): try a scratch generator first, so the session's is never left
        half set."""
        try:
            torch.Generator(self.device).set_state(state)
        except RuntimeError as e:
            raise _refused(e) from None

    def handle(self, m: cpb.GeneratorRequest, r: cpb.SessionRuntimeReply) -> None:
        a = m.action
        if a == _A.ACTION_CREATE:
            self._add(m.id, self._new(m.seed))
        elif a == _A.ACTION_SYNC:
            # Each one's seed now: a restored state's own, not the Guest's.
            r.live_seeds.extend(self.sync(m.live, m.live_seeds))
        elif a == _A.ACTION_MANUAL_SEED:
            self._of(m.id).manual_seed(m.seed)
        elif a == _A.ACTION_GET_STATE:
            r.generator_state = bytes(self._of(m.id).get_state().tolist())  # no numpy in the runtime
        elif a == _A.ACTION_SET_STATE:
            g = self._of(m.id)
            if not 0 < len(m.state) <= STATE_MAX:
                raise ReflopError(cpb.ERROR_BINDING, f"a generator state of {len(m.state)} bytes is not valid here")
            state = torch.frombuffer(bytearray(m.state), dtype=torch.uint8)
            self.check_state(state)
            g.set_state(state)
        elif a == _A.ACTION_GET_OFFSET:
            g = self._of(m.id)
            try:
                r.generator_offset = int(g.get_offset()) & _U64
            except RuntimeError as e:  # a CPU generator has no offset
                raise _refused(e) from None
        elif a == _A.ACTION_SET_OFFSET:
            g = self._of(m.id)
            try:
                g.set_offset(m.offset)
            except RuntimeError as e:
                raise _refused(e) from None
        elif a == _A.ACTION_CLONE_STATE:
            g = self._of(m.id)
            try:
                made = g.clone_state()
            except RuntimeError as e:
                raise _refused(e) from None
            self._add(m.other, made)
        elif a == _A.ACTION_GRAPHSAFE_GET_STATE:
            g = self._of(m.id)
            try:
                made = g.graphsafe_get_state()
            except RuntimeError as e:
                raise _refused(e) from None
            self._add(m.other, made)
        elif a == _A.ACTION_GRAPHSAFE_SET_STATE:
            g, other = self._of(m.id), self._of(m.other)
            try:
                g.graphsafe_set_state(other)
            except RuntimeError as e:
                raise _refused(e) from None
        elif a == _A.ACTION_PHILOX_STATE:
            g = self._of(m.id)
            try:
                seed, offset, _intra = g.philox_state(m.offset)
            except AttributeError:
                raise ReflopError(cpb.ERROR_BINDING, "the Owner's PyTorch has no Generator.philox_state") from None
            except RuntimeError as e:
                raise _refused(e) from None
            r.generator_seed = int(seed.item()) & _U64
            r.generator_offset = int(offset.item()) & _U64
        else:
            raise ReflopError(cpb.ERROR_PROTOCOL, f"unknown generator action {a}")

    def sync(self, live, seeds) -> list[int]:
        """A new worker took over (recover, resume): keep the live generators
        a checkpoint restored, make the missing ones with their seed, drop
        the rest. Returns each live one's seed, in order."""
        if len(live) != len(seeds) or len(live) > GENERATORS_MAX:
            raise ReflopError(cpb.ERROR_BINDING, "a generator sync names each live generator with its seed")
        want = dict(zip(live, seeds, strict=True))
        for gid in [g for g in self.t if g not in want]:
            del self.t[gid]
        for gid, seed in want.items():
            if gid not in self.t:
                self._add(gid, self._new(seed))
        return [int(self.t[gid].initial_seed()) & _U64 for gid in live]

    def release(self, ids) -> None:
        if len(ids) > GENERATORS_MAX:
            raise ReflopError(cpb.ERROR_RESOURCE_LIMIT, f"{len(ids)} generators released at once")
        for gid in ids:
            self.t.pop(gid, None)
