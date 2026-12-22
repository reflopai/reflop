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
- `source()`: C++ calls every session reflop:0. When a gradient comes back
  from the client, or a formula makes a tensor, this names the session the
  tensor belongs to (ADR-197).
"""

from __future__ import annotations

import collections
import contextlib
import inspect
import threading
import weakref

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
    __slots__ = ("mode", "session", "thread")

    def __init__(self, mode: str, session) -> None:
        self.mode = mode
        self.session = session
        self.thread = threading.get_ident()


current_node = torch._C._current_autograd_node
_graph_task = torch._C._current_graph_task_id  # -1 outside a backward; also set between nodes


def in_backward() -> bool:
    """True while this thread runs an autograd node."""
    return current_node() is not None


def context() -> Context | None:
    """The context of the backward call this thread works for, if any."""
    if not _active:
        return None
    if current_node() is None:
        # Before the first node and between two, the engine still makes
        # tensors: it moves a gradient that is on the client to the reflop
        # device. That is on the thread that called backward, which waits
        # for it, or on the engine's own.
        me = threading.get_ident()
        for c in reversed(tuple(_active)):
            if c.thread == me:
                return c
        if _graph_task() == -1:
            return None
    try:
        return _active[-1]
    except IndexError:  # the last call ended meanwhile
        return None


_SOURCE = "reflop_session"
_entered: dict[int, set] = {}  # graph task -> the sessions gradients came to from the client or another session
_WALK = 100_000  # nodes


def left(out, args, kwargs) -> None:
    """A call on reflop tensors gave the client tensor `out` (or wrote to
    one): keep the session on its autograd node, for the gradient."""
    from .tensor import RemoteTensor

    if out is None:
        out = args[0] if args else None  # __setitem__
    if not isinstance(out, torch.Tensor) or isinstance(out, RemoteTensor):
        return
    # After a write to a view, the base has the node that copies.
    node = (out._base if out._is_view() else out).grad_fn
    if node is None:
        return
    for x in (*args, *kwargs.values()):
        if isinstance(x, RemoteTensor):
            node.metadata[_SOURCE] = weakref.ref(x._rf_storage.session)
            return


def entered(sess) -> None:
    """A gradient of the running backward came to this session (None: to one
    that is not known) from outside it."""
    with _lock:
        _entered.setdefault(_graph_task(), set()).add(sess and weakref.ref(sess))
        while len(_entered) > 64:
            del _entered[next(iter(_entered))]


def _on_reflop(node, i: int = 0) -> bool:
    """Whether the node takes its i-th gradient on the reflop device."""
    meta = node._input_metadata
    return i < len(meta) and meta[i].device.type == "reflop"


def source():
    """The session that C++ means by reflop:0 on this thread, if it is
    running a backward and that is known; else None."""
    from . import session

    node = current_node()
    ctx = context()
    known = ctx.session if ctx is not None else None
    if node is None or len(session._sessions) < 2:
        return known
    into = any(n is not None and _on_reflop(n, i) for n, i in node.next_functions)
    if into and not _on_reflop(node):  # a gradient comes back from the client
        ref = node.metadata.get(_SOURCE)
        s = ref() if ref is not None else _walk(node)
        entered(s)
        return s or known
    if not _on_reflop(node):
        return known
    # The root's session (a root on the client has none) and those that
    # gradients came to since. With several, find the one of this node.
    with _lock:
        came = {ref and ref() for ref in _entered.get(_graph_task(), ())}
    if known is not None:
        came.add(known)
    if len(came) == 1 and None not in came:
        return came.pop()
    return (_walk(node) if came else None) or known


def _walk(node):
    """The session of the nearest leaf that a gradient reaches from this node
    without leaving the reflop device. One session holds all of that part of
    a graph, up to a move to another one."""
    from .tensor import RemoteTensor, _MoveSession

    seen, queue = {node}, collections.deque([node])
    while queue and len(seen) < _WALK:
        for n, i in queue.popleft().next_functions:
            if n is None or n in seen or not _on_reflop(n, i):
                continue
            if isinstance(n, _MoveSession._backward_cls):
                return n.dst
            leaf = getattr(n, "variable", None)
            if isinstance(leaf, RemoteTensor):
                return leaf._rf_storage.session
            seen.add(n)
            queue.append(n)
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
