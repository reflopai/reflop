# SPDX-License-Identifier: Apache-2.0
"""Backward on PyTorch's autograd thread (ADR-053).

PyTorch runs this device's backward on a thread of its own (`Dummy-N`, C++
`pt_autograd_0`) while the thread that called `.backward()` waits. That
thread sees none of the caller's thread-local state, and an exception that
leaves reFLOP's `__torch_dispatch__` there aborts the process inside
PyTorch's device guard.

- `carried()`: `backward()` and `autograd.grad()` on a reflop tensor carry the
  caller's placement mode and the root's session to the autograd thread
  while they run. Two calls in progress at once share that thread: the most
  recent one's context applies.
- `keep()` / `claim()`: an op that fails on the autograd thread keeps its
  error in its session and returns placeholders (see tensor._failed_in_backward).
  The backward call raises the error when it returns; otherwise the next
  read in that session does.
"""

from __future__ import annotations

import contextlib
import inspect
import threading

import torch

from .errors import ReflopError

# PyTorch's autograd engine sized its device queues at the process's first
# backward, before the reflop device existed (#38; device.register_early).
ENGINE_STARTED = ("backward on reflop tensors cannot run in this process: PyTorch's autograd engine started "
                  "before the reflop device was registered (a backward ran before `import reflop`). "
                  "Import reflop before the first backward.")

_lock = threading.Lock()
_active: list[Context] = []  # backward calls in progress, most recent last


class Context:
    __slots__ = ("mode", "session")

    def __init__(self, mode: str, session) -> None:
        self.mode = mode
        self.session = session


current_node = torch._C._current_autograd_node


def in_backward() -> bool:
    """True while this thread runs an autograd node."""
    return current_node() is not None


def context() -> Context | None:
    """The context of the backward call this thread runs nodes for, if any."""
    if not _active or current_node() is None:
        return None
    try:
        return _active[-1]
    except IndexError:  # the last call ended meanwhile
        return None


@contextlib.contextmanager
def carried(mode: str, session):
    c = Context(mode, session)
    with _lock:
        _active.append(c)
    try:
        yield
    finally:
        with _lock:
            _active.remove(c)


def keep(sess, e: BaseException) -> None:
    """Keep an error raised on the autograd thread until the backward call
    returns (or the session's next read)."""
    if sess.backward_error is None:
        sess.backward_error = e


def claim() -> BaseException | None:
    """Take a kept backward error, if any session has one."""
    from . import session

    for s in list(session._sessions.values()):
        e = s.backward_error
        if e is not None:
            s.backward_error = None
            return e
    return None


# torch >= 2.13. Without it, backward runs under _disabled_torch_function_impl,
# and the autograd engine copies that state to its thread: Python code there
# (torch.utils.checkpoint's recompute, custom Function backwards, hooks) then
# skips RemoteTensor.__torch_function__ and its forward-only paths
# (reflop.sdpa, ...), so a recompute saves other tensors than the forward did
# (GH#254).
_skip_one_hop = getattr(torch._C, "_skip_one_hop_torch_function", None)
TORCH_FUNCTION_IN_BACKWARD = _skip_one_hop is not None
_backward_signature = None  # inspect.signature(torch.Tensor.backward), built once: 6 µs a step otherwise


def _backward_arguments(args, kwargs) -> dict:
    global _backward_signature
    if _backward_signature is None:
        _backward_signature = inspect.signature(torch.Tensor.backward)
    a = _backward_signature.bind(*args, **kwargs)
    a.apply_defaults()
    return a.arguments


def _call(func, types, args, kwargs):
    """func(*args, **kwargs) past reFLOP's __torch_function__, which stays
    enabled for what it calls, autograd thread included."""
    if _skip_one_hop is None:
        return torch._C._disabled_torch_function_impl(func, types, args, kwargs)
    kwargs = kwargs or {}
    if func is torch.Tensor.backward:
        # Its body calls torch.autograd.backward, a second hop: call it here.
        v = _backward_arguments(args, kwargs)
        func = torch.autograd.backward
        args, kwargs = (v["self"], v["gradient"], v["retain_graph"], v["create_graph"]), {"inputs": v["inputs"]}
    return _skip_one_hop(func, types, tuple(args), kwargs)


def run(func, types, args, kwargs, sess):
    """Run backward() or autograd.grad() for a reflop root in session sess."""
    from . import _placement

    with carried(_placement.mode(), sess):
        try:
            out = _call(func, types, args, kwargs)
        except Exception as raised:
            e = claim()
            if e is not None:
                raise e from None
            if "device_ready_queues_" in str(raised):
                raise ReflopError(ENGINE_STARTED) from raised
            raise
    e = claim()
    if e is not None:
        raise e
    return out
