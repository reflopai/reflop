# SPDX-License-Identifier: Apache-2.0
"""Client-side errors. Every server-provided string is sanitized before it
can reach a terminal (invariant I9)."""

from __future__ import annotations

import re

import torch

# C0 controls except \t and \n, DEL, C1 controls, and complete ANSI/OSC
# escape sequences.
_ESC = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)?|\x1b[@-Z\\-_]")
_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f\x80-\x9f]")
# Unicode bidirectional controls: they reorder how the rest of a line is
# displayed, so a message could show text in another order than it has.
_BIDI = re.compile("[\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]")


def sanitize(s: str, limit: int = 4000, lines: bool = False) -> str:
    """Strip terminal control sequences from untrusted text, and put it on
    one line: a line of its own could pass for the client's output. lines
    keeps the newlines, for text the client wrote itself (ADR-193)."""
    if not isinstance(s, str):
        s = str(s)
    s = _ESC.sub("", s)
    s = _CTRL.sub("", s)
    s = _BIDI.sub("", s)
    if not lines:
        s = s.replace("\n", " ")
    return s[:limit]


def server_time(unix: int):
    """A time the server sent, in seconds since 1970, as a UTC datetime."""
    from datetime import datetime, timezone

    try:
        return datetime.fromtimestamp(unix, timezone.utc)
    except (OverflowError, OSError, ValueError):
        raise ReflopError("the server sent a time that is no date") from None


class ReflopError(RuntimeError):
    """Base class for reflop client errors."""


class ReflopRemoteError(ReflopError):
    """The server rejected or failed a request."""

    oom = None  # compute_pb2.OutOfMemory of an allocator OOM in the worker (ADR-169)
    oom_observed = False  # the OOM observers have seen it (_shim_memory.observe)

    def __init__(self, code: int, message: str, stage: int = 0, node: int | None = None,
                 op_name: str | None = None) -> None:
        from ._pb import compute_pb2 as cpb

        self.code = code
        self.message = sanitize(message)
        self.stage = stage
        self.node = node
        self.op_name = op_name
        try:
            cname = cpb.ErrorCode.Name(code).removeprefix("ERROR_")
        except ValueError:
            cname = str(code)
        try:
            sname = cpb.ValidationStage.Name(stage).removeprefix("STAGE_") if stage else ""
        except ValueError:
            sname = ""
        where = f" at node {node} ({op_name})" if node is not None and op_name else (
            f" at node {node}" if node is not None else "")
        super().__init__(f"[{cname}{'/' + sname if sname else ''}]{where}: {self.message}")

    @classmethod
    def from_pb(cls, e) -> ReflopRemoteError:
        from . import _opset_generated as opset

        op_name = None
        if e.has_node:
            for name, entry in opset.OPS.items():
                if entry[0] == e.op_id:
                    op_name = name
                    break
        r = cls(e.code, e.message, e.stage, e.node_index if e.has_node else None, op_name)
        if e.HasField("oom"):
            r.oom = e.oom  # what the worker's allocator saw (ADR-169)
        return r


class OutOfMemoryError(ReflopRemoteError, torch.OutOfMemoryError):
    """The server's device (or host) ran out of memory, or a graph needs more
    device memory than the device has. Also a torch.OutOfMemoryError, so code
    that catches that to shrink the batch works unchanged. The session keeps
    working."""


class SessionLostError(ReflopRemoteError):
    pass


class ForkedSessionError(ReflopError):
    """A forked child used a session its parent opened (GH#325)."""

    def __init__(self) -> None:
        super().__init__(
            "this process was forked while a reFLOP session was open: a forked child cannot use the parent's "
            "session or its tensors. Open a new session in the child with reflop.device(), or start child "
            "processes with the 'spawn' method (multiprocessing.set_start_method('spawn'), or "
            "DataLoader(multiprocessing_context='spawn')).")


class ServerKeyMismatch(ReflopError):
    """The server presented a different key than the pinned one."""


class NotPairedError(ReflopRemoteError):
    """The server (its pinned key matched) no longer accepts this machine's
    key: the Owner revoked or unpaired this identity. `reflop unpair` forgets
    the server on this side (ADR-025)."""
