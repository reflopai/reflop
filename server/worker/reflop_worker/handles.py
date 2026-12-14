# SPDX-License-Identifier: Apache-2.0
"""Session-scoped tensor handles (invariant I8).

A worker serves exactly one (identity, session), so this table is the
whole namespace an identity can reach: handles of other identities or
sessions do not exist in this process.
"""

from __future__ import annotations

import torch

from ._pb import compute_pb2 as cpb
from .errors import ReflopError

HANDLE_LEN = 16


def check_new(h: bytes) -> None:
    if len(h) != HANDLE_LEN:
        raise ReflopError(cpb.ERROR_BINDING, "handles are 16 bytes", cpb.STAGE_E1_BINDINGS)
    if h == bytes(HANDLE_LEN) or h[0] == 0xFF:
        raise ReflopError(cpb.ERROR_BINDING, "handle is in a reserved range", cpb.STAGE_E1_BINDINGS)


# What a Guest can do about handles a failed execute lost (ADR-120, ADR-152).
RECOVER_HINT = ("go back to the last checkpoint with reflop.recover() (if the Owner has checkpoints on), load them "
                "from a saved state (reflop.load) or create them again")


class HandleTable:
    def __init__(self, max_handles: int) -> None:
        self.max = max_handles
        self.t: dict[bytes, torch.Tensor] = {}
        # Handles dropped because an execute failed while it was updating
        # their buffers in place (ADR-120): a later use says why.
        self.lost: dict[bytes, None] = {}
        # Handles whose old tensor the running execute let go of because it
        # replaces them without reading them (Executor.release_overwritten):
        # the commit puts them back with their new tensor.
        self.released: set[bytes] = set()

    def __len__(self) -> int:
        return len(self.t)

    def get(self, h: bytes) -> torch.Tensor:
        try:
            return self.t[h]
        except KeyError:
            if h in self.lost:
                raise ReflopError(cpb.ERROR_UNKNOWN_HANDLE, f"handle {h.hex()[:8]}… is lost: an execute that was "
                                  f"updating or replacing it failed; {RECOVER_HINT}", cpb.STAGE_E1_BINDINGS) from None
            raise ReflopError(cpb.ERROR_UNKNOWN_HANDLE, f"unknown handle {h.hex()[:8]}…",
                              cpb.STAGE_E1_BINDINGS) from None

    def put_new(self, h: bytes, t: torch.Tensor) -> None:
        check_new(h)
        if h in self.t:
            raise ReflopError(cpb.ERROR_HANDLE_EXISTS, f"handle {h.hex()[:8]}… already exists", cpb.STAGE_E1_BINDINGS)
        if len(self.t) >= self.max:
            raise ReflopError(cpb.ERROR_RESOURCE_LIMIT, f"more than {self.max} live handles", cpb.STAGE_E1_BINDINGS)
        self.t[h] = t
        self.lost.pop(h, None)

    def replace(self, h: bytes, t: torch.Tensor) -> torch.Tensor | None:
        """Point h at t; returns the tensor it held (None if it was released)."""
        old = self.t.get(h)
        if old is None and h in self.released:
            self.released.discard(h)
            self.t[h] = t
            return None
        if old is None:
            raise ReflopError(cpb.ERROR_UNKNOWN_HANDLE, f"unknown handle {h.hex()[:8]}…", cpb.STAGE_E1_BINDINGS)
        self.t[h] = t
        return old

    def release(self, h: bytes) -> torch.Tensor:
        """Let go of h's tensor until replace() gives h its new one."""
        self.released.add(h)
        return self.t.pop(h)

    def lose_released(self) -> list[bytes]:
        """The execute failed: every handle still released is lost."""
        hs = list(self.released)
        self.released.clear()
        for h in hs:
            if len(self.lost) >= self.max:
                self.lost.clear()
            self.lost[h] = None
        return hs

    def free(self, h: bytes) -> bool:
        self.released.discard(h)
        self.lost.pop(h, None)
        return self.t.pop(h, None) is not None

    def lose(self, h: bytes) -> None:
        """Drop h and remember why, until the client frees or reuses it. The
        record is bounded by the handle limit."""
        if self.t.pop(h, None) is not None:
            if len(self.lost) >= self.max:
                self.lost.clear()
            self.lost[h] = None

    def bytes(self) -> int:
        seen, n = set(), 0
        for t in self.t.values():
            k = t.untyped_storage().data_ptr()
            if k not in seen:
                seen.add(k)
                n += t.untyped_storage().nbytes()
        return n
