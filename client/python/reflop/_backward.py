# SPDX-License-Identifier: Apache-2.0
"""Backward on PyTorch's autograd thread (ADR-053).

PyTorch runs this device's backward on a thread of its own (`Dummy-N`, C++
`pt_autograd_0`) while the thread that called `.backward()` waits. That
thread sees none of the caller's thread-local state, and an exception that
leaves reFLOP's `__torch_dispatch__` there aborts the process inside
PyTorch's device guard.

- `carried()`: `backward()` and `autograd.grad()` on a reflop tensor carry the
  caller's placement mode and the root's session to the autograd thread
  while they run. Two calls in progress at once share that thread: with
  several sessions open each keeps its own context, known by its graph task;
  with one, the most recent call's applies.
- `keep()` / `claim()`: an op that fails on the autograd thread keeps its
  error in its session and returns placeholders (see tensor._failed_in_backward).
  The backward call raises the error when it returns; otherwise the next
  read in that session does.
- `source()`: C++ calls every session reflop:0. When a gradient comes back
  from the client, or a formula makes a tensor, this names the session the
  tensor belongs to (ADR-197).
"""

from __future__ import annotations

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
    __slots__ = ("mode", "session", "thread", "tasks")

    def __init__(self, mode: str, session) -> None:
        self.mode = mode
        self.session = session
        self.thread = threading.get_ident()
        self.tasks = set()  # its graph tasks, noted when several sessions are open


current_node = torch._C._current_autograd_node
_graph_task = torch._C._current_graph_task_id  # -1 outside a backward; also set between nodes


def in_backward() -> bool:
    """True while this thread runs an autograd node."""
    return current_node() is not None


def context() -> Context | None:
    """The context of the backward call this thread works for, if any."""
    if not _active:
        return None
    c = _mine()
    # Before the first node and between two, the engine still makes tensors:
    # it moves a gradient that is on the client to the reflop device. That is
    # on the thread that called backward, which waits for it, or on the
    # engine's own, inside a graph task.
    if c is not None or current_node() is None and _graph_task() == -1:
        return c
    try:
        return _active[-1]
    except IndexError:  # the last call ended meanwhile
        return None


def _mine() -> Context | None:
    """The backward call that this thread's graph task belongs to, or that
    this thread made."""
    calls, task, me = tuple(_active), _graph_task(), threading.get_ident()
    for c in reversed(calls):
        if task in c.tasks:
            return c
    for c in reversed(calls):
        if c.thread == me:
            return c
    return None


_SOURCE = "reflop_source"  # node metadata: the session whose tensor the node copied to the client
_PART = "reflop_part"      # the session of the part of the graph the node is in


def left(out, args, kwargs) -> None:
    """A call on reflop tensors gave client tensors (or wrote to one): keep
    the session on their autograd nodes, for the gradients."""
    from .tensor import RemoteTensor

    if out is None:
        out = args[0] if args else None  # __setitem__
    for t in out if isinstance(out, (list, tuple)) else (out,):
        if not isinstance(t, torch.Tensor) or isinstance(t, RemoteTensor):
            continue
        # After a write to a view, the base has the node that copies.
        node = (t._base if t._is_view() else t).grad_fn
        if node is None:
            continue
        for x in (*args, *kwargs.values()):
            if isinstance(x, RemoteTensor):
                node.metadata[_SOURCE] = weakref.ref(x._rf_storage.session)
                break


def _on_reflop(node, i: int = 0) -> bool:
    """Whether the node takes its i-th gradient on the reflop device."""
    meta = node._input_metadata
    return i < len(meta) and meta[i].device.type == "reflop"


def _part(node):
    """The nodes that a gradient reaches from this one without leaving the
    reflop device, up to and with a move to another session. One session
    holds all of them."""
    from .tensor import _MoveSession

    seen, queue = {node}, [node]
    while queue:
        for n, i in queue.pop().next_functions:
            if n is None or n in seen or not _on_reflop(n, i):
                continue
            seen.add(n)
            yield n
            if not isinstance(n, _MoveSession._backward_cls):
                queue.append(n)


def enter(node, sess) -> None:
    """A gradient goes on from this node to a session's part of the graph:
    note the session on that part, for the tensors its formulas make."""
    ref = weakref.ref(sess)
    for n in _part(node):
        n.metadata[_PART] = ref


def _leaf_session(node):
    """The session of a leaf in the part of the graph after this node: for a
    copy to the client that did not pass left()."""
    from .tensor import RemoteTensor

    for n in _part(node):
        leaf = getattr(n, "variable", None)
        if isinstance(leaf, RemoteTensor):
            return leaf._rf_storage.session
    return None


def source():
    """The session that C++ means by reflop:0 on this thread, if it is
    running a backward and that is known; else None."""
    from . import session

    node, ctx = current_node(), context()
    if ctx is not None and ctx is not _mine() and len({id(c.session) for c in tuple(_active)}) > 1:
        ctx = None  # several calls, and this is none that is known
    root = ctx.session if ctx is not None else None
    if node is None or len(session._sessions) < 2:
        return root
    if not _on_reflop(node) and any(n is not None and _on_reflop(n, i) for n, i in node.next_functions):
        # A gradient comes back from the client.
        ref = node.metadata.get(_SOURCE)
        s = ref() if ref is not None else _leaf_session(node)
        if s is None:
            return root
        enter(node, s)
        return s
    ref = node.metadata.get(_PART)
    return (ref() if ref is not None else None) or root


def _note_task(c: Context, roots) -> list:
    """Hooks on the roots' nodes that tell the call its graph task: the
    engine's thread serves every backward call of the process."""
    if isinstance(roots, torch.Tensor):
        roots = (roots,)
    return [r.grad_fn.register_prehook(lambda _g: c.tasks.add(_graph_task()))
            for r in roots or () if isinstance(r, torch.Tensor) and r.grad_fn is not None]


@contextlib.contextmanager
def carried(mode: str, session):
    c = Context(mode, session)
    with _lock:
        _active.append(c)
    try:
        yield c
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
    from . import _placement, session

    with carried(_placement.mode(), sess) as c:
        hooks = ()
        if len(session._sessions) > 1:
            hooks = _note_task(c, args[0] if args else kwargs.get("tensors", kwargs.get("outputs")))
        try:
            out = _call(func, types, args, kwargs)
        except Exception as raised:
            e = claim()
            if e is not None:
                raise e from None
            if "device_ready_queues_" in str(raised):
                raise ReflopError(ENGINE_STARTED) from raised
            raise
        finally:
            for h in hooks:
                h.remove()
    e = claim()
    if e is not None:
        raise e
    return out
