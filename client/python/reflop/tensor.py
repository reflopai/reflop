# SPDX-License-Identifier: Apache-2.0
"""RemoteTensor: a lazy, server-resident tensor (PLAN.md §11).

Every aten op on a RemoteTensor is intercepted by __torch_dispatch__ and
recorded in the session's trace instead of being executed. Shapes and dtypes
come from running the op on meta tensors, so shape-dependent Python code
works without round trips.

Functionalization: the wire format has no in-place ops and no aliasing.
Views share a Storage and remember the chain of view ops from their base.
Reading a view replays the chain; writing to a view (any in-place op) is
turned into a functional op plus an inverse "scatter" back into the base.
"""

from __future__ import annotations

import contextlib
import functools
import itertools
import threading
import warnings
from typing import Any

import torch

from . import _backward, _syncs
from . import _opset_generated as opset
from . import _outmeta_generated as outmeta
from . import _placement as placement
from . import attention as _attention
from . import determinism as _determinism
from . import rnn as _rnn
from ._pb import graph_pb2 as gpb
from ._tree import leaves as _leaves
from ._tree import tree_map
from .errors import ReflopError
from .trace import HANDLE, UnsupportedOperatorError, Value, _base, normalize

aten = torch.ops.aten
_current_node = _backward.current_node  # not None while this thread runs an autograd node


class Storage:
    """State shared by a base tensor and all its views.

    `value` is the current Value of the base, or None for a freshly
    allocated (logically zero) tensor. `handle` is set once the base lives
    in a server handle.
    """

    __slots__ = ("session", "meta", "value", "version", "_handle", "view_cache", "seq", "lost", "poison",
                 "by_empty_strided", "__weakref__")
    _seq = itertools.count()

    def __init__(self, session, meta: torch.Tensor, value: Value | None) -> None:
        self.session = session
        self.seq = next(Storage._seq)
        self.meta = meta
        self.value = value
        self.version = 0
        self._handle: bytes | None = None
        self.lost = ""  # why this tensor's server data is gone (set by reflop.recover)
        self.poison: BaseException | None = None  # its op failed in backward: reads raise this
        self.view_cache: dict = {}
        self.by_empty_strided = False  # see _upload_target
        if value is not None and value.kind == HANDLE:
            self.handle = value.handle
        elif value is not None:
            session.mark_dirty(self)

    @property
    def handle(self) -> bytes | None:
        return self._handle

    @handle.setter
    def handle(self, h: bytes | None) -> None:
        self._handle = h
        if h is not None:
            self.session.storages[h] = self  # every live server handle (reflop.recover)

    def set(self, value: Value) -> None:
        self.value = value
        self.poison = None
        self.version += 1
        self.view_cache.clear()
        if value.kind != HANDLE:
            self.session.mark_dirty(self)

    def __del__(self) -> None:
        h = self._handle
        if h is not None:
            try:
                self.session.release(h)
            except Exception:  # noqa: BLE001 - interpreter shutdown
                pass


_DEVICE0 = None  # torch.device("reflop", 0), once the backend is registered


class RemoteTensor(torch.Tensor):
    """A tensor on the `reflop` device."""

    _rf_storage: Storage
    _rf_chain: tuple
    _rf_meta: torch.Tensor
    _rf_vmeta: tuple | None = None  # see chain_metas

    @staticmethod
    def __new__(cls, meta: torch.Tensor, storage: Storage, chain: tuple = (), requires_grad: bool = False,
                vmeta: tuple | None = None):
        global _DEVICE0
        if _DEVICE0 is None:
            from .device import torch_device

            _DEVICE0 = torch_device(0)
        # To C++ every reflop tensor is reflop:0: PyTorch's Python backends
        # expose a single device to autograd. The tensor's server session
        # (GPU, or the server CPU from reflop.device(1, kind="cpu")) is
        # tracked in its Storage, and the Python `device` property reports it.
        r = torch.Tensor._make_wrapper_subclass(
            cls, meta.shape, strides=meta.stride(), storage_offset=meta.storage_offset(), dtype=meta.dtype,
            device=_DEVICE0, requires_grad=requires_grad)
        r._rf_meta = meta
        r._rf_storage = storage
        r._rf_chain = chain
        r._rf_vmeta = vmeta
        return r

    def __init__(self, *args, **kwargs) -> None:  # noqa: D401 - torch calls __init__ with __new__ args
        pass

    # ---------------------------------------------------------------- dispatch

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if _current_node() is None:
            return _torch_dispatch(func, args, kwargs)
        # On PyTorch's autograd thread an exception leaving here aborts the
        # process inside its device guard (ADR-053): keep it instead.
        try:
            return _torch_dispatch(func, args, kwargs)
        except Exception as e:
            return _failed_in_backward(e, func, args, kwargs)

    # ---------------------------------------------------------------- python API

    def __repr__(self, *, tensor_contents=None) -> str:
        try:
            body = repr(self.cpu())
        except _syncs.SyncDebugError:
            raise  # torch.cuda.set_sync_debug_mode("error"): native repr raises too
        except Exception as e:  # noqa: BLE001 - repr must not raise
            body = f"<unavailable: {e}>"
            if isinstance(e, ReflopError):
                self._rf_storage.session.keep_unread(e)  # the next read raises it
        if body.startswith("tensor("):
            body = body[len("tensor("):-1]
        return f"tensor({body}, device='{self.device}')"

    def numpy(self, *, force: bool = False):
        return self.cpu().numpy()

    def __array__(self, dtype=None, copy=None):
        a = self.cpu().numpy()
        return a.astype(dtype) if dtype is not None else a

    def tolist(self):
        return self.cpu().tolist()

    def data_ptr(self):
        raise ReflopError(
            "torch.Tensor.data_ptr is unavailable for reFLOP tensors. Move the tensor to the CPU for a local pointer."
        )

    def __dlpack__(self, *args, **kwargs):
        raise ReflopError("torch.Tensor.__dlpack__ cannot share reFLOP storage. Move the tensor to the CPU first.")

    def __dlpack_device__(self):
        raise ReflopError("torch.from_dlpack cannot share reFLOP storage. Move the tensor to the CPU first.")

    def record_stream(self, stream):
        # The worker runs a session's work in order on one stream and frees
        # a tensor only after the work sent before the free (ADR-160).
        if not isinstance(stream, torch.Stream):
            raise TypeError(f"record_stream expects a torch.Stream, got {type(stream).__name__}")

    def __reduce_ex__(self, proto):
        raise TypeError("reflop tensors cannot be pickled; use reflop.fetch(obj, path) to save them locally "
                        "as safetensors")

    def __deepcopy__(self, memo):
        if id(self) in memo:
            return memo[id(self)]
        with torch.no_grad():
            c = self.clone()
        if self.requires_grad:
            c.requires_grad_(True)
        memo[id(self)] = c
        return c

    @property
    def reflop_handle(self) -> bytes | None:
        """Server handle of the base tensor, after the last flush."""
        return self._rf_storage.handle

    # The C++ tensor reports reflop:0 for every session (see __new__), but
    # Python code sees the session's own index, so `device=x.device` and
    # `y.to(x.device)` reach the session that x lives in.
    @property
    def device(self) -> torch.device:
        return torch.device("reflop", self._rf_storage.session.device_index)

    # `param.data = t` swaps the C++ tensor only; the server-side state lives
    # in Python attributes, so carry those over too (nn.Module.to relies on it).
    @property
    def data(self):
        return torch.Tensor.data.__get__(self)

    @data.setter
    def data(self, value) -> None:
        torch.Tensor.data.__set__(self, value)
        if isinstance(value, RemoteTensor):
            self._rf_storage, self._rf_meta, self._rf_chain = value._rf_storage, value._rf_meta, value._rf_chain
            self._rf_vmeta = value._rf_vmeta

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if _plain_call(func):
            for x in args:
                if isinstance(x, RemoteTensor) and x._rf_storage.session.guarded:
                    break
            else:
                return torch._C._disabled_torch_function_impl(func, types, args, kwargs or {})
        # cpu_tensor.to(remote): C++ would read the reference's device as
        # reflop:0; use its session instead.
        if func is torch.Tensor.to and args and not isinstance(args[0], RemoteTensor):
            kwargs = kwargs or {}
            other = args[1] if len(args) > 1 else kwargs.get("tensor")
            if isinstance(other, RemoteTensor):
                rest, kw, copy = _split_copy(args[1:], kwargs)
                nb = bool(rest[1] if len(rest) > 1 else kw.get("non_blocking", False))
                return args[0].to(device=other.device, dtype=other.dtype, non_blocking=nb, copy=copy,
                                  memory_format=kw.get("memory_format", torch.preserve_format))
        kwargs = kwargs or {}
        if func in _SPECIAL_CALLS:  # one test, as the backward calls had alone
            if func in _BACKWARD_CALLS:
                root = next(x for x in _leaves((args, kwargs)) if isinstance(x, RemoteTensor))
                root._rf_storage.session.confirm_guards()  # here, not on the autograd thread
                return _backward.run(func, types, args, kwargs, root._rf_storage.session)
            r = _conj_call(func, args, kwargs)
            if r is not NotImplemented:
                return r
        if func in _HOOK_REGISTRATIONS and len(args) == 2 and isinstance(args[0], RemoteTensor):
            args = (args[0], _safe_hook(args[1], args[0], func is torch.Tensor.register_post_accumulate_grad_hook))
        # C++ composites (scaled_dot_product_attention's causal mask, ...)
        # create tensors with the inputs' C++ device, reflop:0: put them in
        # the inputs' session instead.
        for x in itertools.chain(args, kwargs.values()):
            for y in (x if isinstance(x, (list, tuple)) else (x,)):
                if isinstance(y, RemoteTensor) and y._rf_storage.session.guarded:
                    # Here, above autograd: a failed guard reruns the step
                    # eagerly, and from __torch_dispatch__ its ops would
                    # record no graph (ADR-124).
                    y._rf_storage.session.confirm_guards()
        sess = _call_session(func, args, kwargs)
        if sess is None:
            r = torch._C._disabled_torch_function_impl(func, types, args, kwargs)
            if not isinstance(r, RemoteTensor):
                _backward.left(r, args, kwargs)
            return r
        if func is _attention.SDPA:
            r = _attention.sdpa(sess, args, kwargs)
            if r is not NotImplemented:
                return r
        prev, prev_called = getattr(_active, "sess", None), getattr(_active, "called", False)
        _active.sess, _active.called = sess, True
        try:
            if func in _rnn.FUNCS:
                r = _rnn.call(sess, func, args, kwargs)
                if r is not NotImplemented:
                    return r
            if func in _determinism.FUNCS and _determinism.wanted(sess):
                r = _determinism.call(func, args, kwargs)
                if r is not NotImplemented:
                    return r
            r = torch._C._disabled_torch_function_impl(func, types, args, kwargs)
            if not isinstance(r, RemoteTensor):
                _backward.left(r, args, kwargs)
            return r
        finally:
            _active.sess, _active.called = prev, prev_called

    def to(self, *args, **kwargs):
        other = args[0] if args and isinstance(args[0], torch.Tensor) else kwargs.get("tensor")
        pargs, pkw, copy = _split_copy(args, kwargs)
        device, dtype, non_blocking, mf = torch._C._nn._parse_to(*pargs, **pkw)
        if isinstance(other, RemoteTensor):
            device = other.device
        if device is None or device.type != "reflop":
            return super().to(*args, **kwargs)
        target = _session_for(device)
        if target is not self._rf_storage.session:
            return _move_session(self, target, dtype or self.dtype)
        # Same session: every session is reflop:0 to C++, so drop the device.
        return super().to(device=torch.device("reflop", 0), dtype=dtype, non_blocking=non_blocking,
                          copy=copy, memory_format=mf or torch.preserve_format)


def _torch_dispatch(func, args, kwargs):
    """An op on reflop tensors: the session the op runs in, and moves between sessions."""
    sess = None
    mixed = False
    local = False  # a client tensor that auto placement weighs (_placement_local)
    for x in itertools.chain(_leaves(args), _leaves(kwargs)):
        if isinstance(x, RemoteTensor):
            s = x._rf_storage.session
            if sess is None:
                sess = s
            elif s is not sess:
                mixed = True
        elif isinstance(x, torch.Tensor) and x.dim() > 0:
            local = True
    if sess is None:  # pragma: no cover - torch only calls us with a RemoteTensor
        return func(*args, **kwargs)
    if sess.guarded and _current_node() is None:
        # An op reads state a failed guarded replay would change (ADR-124).
        # Ops normally confirm in __torch_function__; this catches the rest
        # (uploads, factory ops). A backward was confirmed before it started.
        sess.confirm_guards()
    if sess.gcap_rec is not None:
        sess.gcap_rec.saw(itertools.chain(_leaves(args), _leaves(kwargs)))
    if func is aten._to_copy.default:
        target = _copy_target(sess, kwargs.get("device"))
        if target is not None:
            with _locked(sess, target):  # the move holds both (see _locked)
                return dispatch(sess, func, args, kwargs)
    elif mixed:
        return _cross_session(func, args, kwargs)
    return dispatch(sess, func, args, kwargs, local)


def _failed_in_backward(e, func, args, kwargs):
    """An op failed on PyTorch's autograd thread, where an exception would
    abort the process (ADR-053). Keep the error for the backward call (or
    the session's next read) and return placeholders: tensors of the op's
    output shapes whose reads raise it. Later backward ops on them fail the
    same way without server work. A tensor the op writes to (an accumulated
    gradient) raises it too, instead of keeping its old value; an op with no
    outputs (a check such as _linalg_check_errors) returns nothing. A copy to
    the client (the gradient of a client leaf) has no placeholder: it is NaN.
    Without a meta kernel to shape the placeholders, the error goes on to
    PyTorch."""
    try:
        sess, out = _nan_copy(func, args, kwargs) or _placeholders_for(e, func, args, kwargs)
    except Exception:  # noqa: BLE001 - cannot stand in for the op: report its own error
        raise e from None
    _backward.keep(sess, e)
    return out


def _nan_copy(func, args, kwargs):
    """The source's session and the client tensor that a failed copy to the
    client gives, or None for another op."""
    if func is aten.copy_.default:
        dst, src, _ = normalize(func, args, kwargs)
        if isinstance(dst, RemoteTensor):
            return None
    elif func is aten._to_copy.default:
        src, dtype, _, device, *_ = normalize(func, args, kwargs)
        if device is None or torch.device(device).type == "reflop":
            return None
        dst = torch.empty(src.shape, dtype=dtype or src.dtype, device=device)
    else:
        return None
    with torch._C._DisableTorchDispatch():
        dst.fill_(float("nan") if dst.is_floating_point() or dst.is_complex() else 0)
    return src._rf_storage.session, dst


def _placeholders_for(e, func, args, kwargs):
    sess = next(x for x in _leaves((args, kwargs)) if isinstance(x, RemoteTensor))._rf_storage.session
    vals = normalize(func, args, kwargs)
    schema = func._schema
    rets = schema.returns
    if all(r.alias_info is not None and r.alias_info.is_write for r in rets):
        out_meta = None
    else:
        out_meta = run_meta(func, args, kwargs)  # before anything is poisoned: it may raise
    for a, v in zip(schema.arguments, vals, strict=True):
        if a.alias_info is not None and a.alias_info.is_write:
            for t in _leaves(v):
                if isinstance(t, RemoteTensor):
                    t._rf_storage.poison = e
    if out_meta is not None:
        return sess, tree_map(lambda m: _placeholder(sess, m, e) if isinstance(m, torch.Tensor) else m, out_meta)
    # In place or out=: the op returns the tensors it wrote, which now raise.
    outs = [next(v for a, v in zip(schema.arguments, vals, strict=True)
                 if a.alias_info is not None and a.alias_info.before_set == r.alias_info.before_set) for r in rets]
    return sess, (None if not outs else outs[0] if len(outs) == 1 else tuple(outs))


def _safe_hook(hook, tensor, post: bool):
    """A gradient hook on a reflop tensor, run on the autograd thread: an
    error is kept (ADR-053), and the gradient it would have changed raises it
    when read."""
    @functools.wraps(hook)
    def run(arg):
        if not _backward.in_backward():
            return hook(arg)
        try:
            return hook(arg)
        except Exception as e:
            sess = tensor._rf_storage.session
            if post:  # hook(tensor) after tensor.grad was accumulated
                g = arg.grad
                if not isinstance(g, RemoteTensor):
                    raise
                _backward.keep(sess, e)
                g._rf_storage.poison = e
                return None
            if not isinstance(arg, RemoteTensor):
                raise
            _backward.keep(sess, e)
            return _placeholder(sess, arg._rf_meta, e)
    return run


def _placeholder(sess, meta, e):
    st = Storage(sess, meta, None)
    st.poison = e
    return RemoteTensor(meta, st)


def _backward_safe(meta_of):
    """For the Python kernels that C++ calls directly (factories, empty):
    on the autograd thread, keep an error as __torch_dispatch__ does.
    meta_of(*args, **kwargs) is the kernel's output on the meta device."""
    def wrap(kernel):
        @functools.wraps(kernel)
        def run(*args, **kwargs):
            if not _backward.in_backward():
                return kernel(*args, **kwargs)
            try:
                return kernel(*args, **kwargs)
            except Exception as e:
                sess = _backward_session()
                try:
                    with torch._C._DisableTorchDispatch():
                        meta = meta_of(*args, **kwargs)
                except Exception:  # noqa: BLE001 - no shape: report the kernel's own error
                    raise e from None
                _backward.keep(sess, e)
                return _placeholder(sess, meta, e)
        return run
    return wrap


def _backward_session():
    from . import session

    c = _backward.context()
    # source() first: the session the failed kernel made its tensor for.
    return _backward.source() or (c.session if c is not None else None) or session.current()


# OpOverload.__str__ formats the name on every call, and dispatch asks for it
# several times per op. Overloads are singletons, so the cache stays small.
_OP_NAMES: dict = {}


def _op_name(func) -> str:
    name = _OP_NAMES.get(func)
    if name is None:
        name = _OP_NAMES[func] = str(func)
    return name


def _split_copy(args, kwargs):
    """Remove `copy` from Tensor.to arguments (torch's _parse_to rejects it)."""
    kwargs = dict(kwargs)
    copy = bool(kwargs.pop("copy", False))
    # to(device, dtype, non_blocking, copy) / to(dtype, non_blocking, copy) / to(tensor, non_blocking, copy)
    i = 2 if args and isinstance(args[0], (torch.dtype, torch.Tensor)) else 3
    if len(args) > i:
        copy = bool(args[i])
        args = args[:i] + args[i + 1:]
    return tuple(args), kwargs, copy


_DEVICE_PREFIXES = ("reflop", "cpu", "cuda", "meta", "mps")
# Calls that may legitimately reach other sessions (backward through a
# differentiable move between sessions) or that name a device themselves.
_NO_CALL_SESSION = {torch.Tensor.to, torch.Tensor.cuda, torch.Tensor.type}
# They run on PyTorch's autograd thread: _backward.run carries the caller's
# placement mode and session there and raises an error an op kept there.
_BACKWARD_CALLS = {torch.Tensor.backward, torch.autograd.backward, torch.autograd.grad}
# Calls RemoteTensor.__torch_function__ answers itself, in one lookup with
# _BACKWARD_CALLS: the conjugate bit of a conj() view (_conj_call, ADR-172).
_CONJ_CALLS = {torch.Tensor.is_conj, torch.is_conj, torch.Tensor.resolve_conj, torch.resolve_conj,
               torch.view_as_real}
_SPECIAL_CALLS = _BACKWARD_CALLS | _CONJ_CALLS
# Their hooks run on the autograd thread too (module backward hooks register
# through register_hook): _safe_hook keeps an error as _failed_in_backward does.
_HOOK_REGISTRATIONS = {torch.Tensor.register_hook, torch.Tensor.register_post_accumulate_grad_hook}
# Attribute reads and writes, and shape queries, that create no tensor: they need no session lookup and no _active
# (no factory runs under them), only a guarded session's guard confirmation (ADR-124), so they take the full path
# only there. They are most of the hook's calls in an eager step: the optimizer's p.grad and grad.is_sparse alone
# are 60-310 a step. A property RemoteTensor overrides (device, data) never reaches the hook as such a call.
# None of them may be handled anywhere else in __torch_function__ (tests/client/test_torch_function_fast_path.py).
_GETSET = type(torch.Tensor.grad)
_PLAIN_ATTRIBUTES = frozenset({("grad", "__get__"), ("grad", "__set__"), ("requires_grad", "__get__"),
                               ("requires_grad", "__set__"), ("dtype", "__get__"), ("shape", "__get__"),
                               ("is_sparse", "__get__"), ("is_leaf", "__get__"), ("ndim", "__get__"),
                               ("layout", "__get__")})
_PLAIN_METHODS = frozenset({torch._C.TensorBase.dim, torch._C.TensorBase.size, torch._C.TensorBase.numel})


def _plain_call(func) -> bool:
    if func in _PLAIN_METHODS:
        return True
    d = getattr(func, "__self__", None)  # a getset descriptor's __get__ or __set__
    return type(d) is _GETSET and (d.__name__, func.__name__) in _PLAIN_ATTRIBUTES


def _call_session(func, args, kwargs):
    """The one session all reflop tensors of a call live in, when the call does
    not name a device itself (then its own device decides)."""
    if "device" in kwargs or func in _NO_CALL_SESSION:
        return None
    sess = None
    for x in itertools.chain(args, kwargs.values()):
        for y in (x if isinstance(x, (list, tuple)) else (x,)):
            if isinstance(y, RemoteTensor):
                s = y._rf_storage.session
                if sess is not None and s is not sess:
                    return None
                sess = s
            elif isinstance(y, torch.device) or (isinstance(y, str) and y.startswith(_DEVICE_PREFIXES)):
                return None
    return sess


def is_remote(x) -> bool:
    return isinstance(x, RemoteTensor)


# ---------------------------------------------------------------- meta helpers


def _to_meta(x):
    if isinstance(x, RemoteTensor):
        return x._rf_meta
    if isinstance(x, torch.Tensor):
        if x.device.type == "meta":
            return x
        if x.dim() == 0 and x.device.type == "cpu":
            return x
        # A CPU tensor reaches the server contiguous (session.tensor_bytes),
        # whatever its strides here.
        return torch.empty(tuple(x.shape), dtype=x.dtype, device="meta")
    if isinstance(x, torch.device) and x.type == "reflop":
        return torch.device("meta")
    return x


def _ctc_loss_backward_meta(grad, log_probs, *args, **kwargs):
    return torch.empty(tuple(log_probs.shape), dtype=log_probs.dtype, device="meta")


# aten ops that PyTorch ships without a meta kernel. Only the output's shape
# here; the server checks the inputs before it runs them.
_META_OVERRIDES = {aten._ctc_loss_backward.default: _ctc_loss_backward_meta}


def run_meta(func, args, kwargs):
    with torch._C._DisableTorchDispatch():
        fn = _META_OVERRIDES.get(func, func)
        try:
            return fn(*tree_map(_to_meta, args), **tree_map(_to_meta, kwargs))
        except AssertionError:
            # Some reference meta kernels refuse any generator (exponential:
            # "generator is not supported in refs"); a meta kernel draws no
            # numbers, so try once without it (ADR-171).
            if not any(isinstance(v, torch._C.Generator) for v in kwargs.values()):
                raise
            kwargs = {k: None if isinstance(v, torch._C.Generator) else v for k, v in kwargs.items()}
            return fn(*tree_map(_to_meta, args), **tree_map(_to_meta, kwargs))


def device_meta(func, args, kwargs, cuda: tuple[int, int] | None):
    """run_meta, with the output shapes and dtypes that the kernel on the
    session's device returns where they differ from the meta kernel's. The
    worker infers the same (outmeta.py), so later graphs that bind these
    outputs declare what the worker holds."""
    name = _op_name(func)
    if name not in outmeta.FIXUPS and name not in outmeta.META:
        return run_meta(func, args, kwargs)
    vals = tree_map(_to_meta, normalize(func, args, kwargs))
    a = dict(zip((x.name for x in func._schema.arguments), vals))
    with torch._C._DisableTorchDispatch():
        out = outmeta.META[name](a) if name in outmeta.META else run_meta(func, args, kwargs)
        return outmeta.fixup(name, out, a, cuda)


# Meta inference cache for non-view ops. Output shapes/dtypes depend on input
# metas and on int/bool/dtype arguments, and of a float only on whether it is
# 0 (addmv's beta). ALLOC ops, whose sizes can depend on floats, are not cached. Python meta kernels
# dominate client time, so this is the main eager-mode speedup.
_META_CACHE: dict = {}
_META_CACHE_MAX = 1 << 16
_UNCACHED_FLAGS = None


_F_SIG, _F0_SIG = ("f",), ("f", 0)
_PLAIN_SIG = frozenset({int, bool, str, type(None), torch.dtype, torch.memory_format, torch.layout, complex})


def _sig(x):
    t = type(x)
    # The common types first, by exact type (GH#109); the same key as below.
    if t is RemoteTensor:
        m = x._rf_meta
        return ("T", m.dtype, tuple(m.shape), m.stride(), m.storage_offset())
    if t in _PLAIN_SIG:
        return (t.__name__, x)
    if t is float:
        return _F_SIG if x != 0 else _F0_SIG
    if t is list or t is tuple:
        return (t.__name__, tuple([_sig(y) for y in x]))
    if isinstance(x, RemoteTensor):
        m = x._rf_meta
        return ("T", m.dtype, tuple(m.shape), m.stride(), m.storage_offset())
    if isinstance(x, torch.Tensor):
        return ("C", x.dtype, tuple(x.shape), x.stride(), x.device.type)
    if isinstance(x, float):
        return _F_SIG if x != 0 else _F0_SIG
    if isinstance(x, (list, tuple)):
        return (type(x).__name__, tuple(_sig(y) for y in x))
    if isinstance(x, torch.device):
        return ("d", x.type)
    if isinstance(x, (int, bool, str, type(None), torch.dtype, torch.memory_format, torch.layout, complex)):
        return (type(x).__name__, x)
    raise TypeError  # unknown: do not cache


def _outmeta_device(sess):
    """The session's device as outmeta.fixup takes it: the GPU's compute
    capability from the server's DeviceInfo, None on a CPU session. Kept on
    the session for its current gdevice."""
    g = sess.gdevice
    hit = sess.__dict__.get("_rf_outmeta_device")
    if hit is not None and hit[0] is g:
        return hit[1]
    cap = None
    if g.kind == gpb.DEVICE_CUDA:
        cap = next(((d.compute_capability_major, d.compute_capability_minor) for d in sess.caps.devices
                    if d.device.kind == g.kind and d.device.index == g.index), (0, 0))
    sess._rf_outmeta_device = (g, cap)
    return cap


def meta_cached(func, args, kwargs, cuda: tuple[int, int] | None = None):
    global _UNCACHED_FLAGS
    if _UNCACHED_FLAGS is None:
        _UNCACHED_FLAGS = opset.FLAG_ALLOC | opset.FLAG_RNG
    entry = opset.OPS.get(_op_name(func))
    if entry is None or entry[1] & _UNCACHED_FLAGS:
        return device_meta(func, args, kwargs, cuda)
    try:
        key = (func, cuda, _sig(args), _sig(tuple(sorted(kwargs.items()))) if kwargs else None)
    except TypeError:
        return device_meta(func, args, kwargs, cuda)
    hit = _META_CACHE.get(key)
    if hit is not None:
        return tree_map(_fresh_meta, hit)  # new meta tensors for every hit
    out = device_meta(func, args, kwargs, cuda)
    if len(_META_CACHE) < _META_CACHE_MAX:
        _META_CACHE[key] = tree_map(_fresh_meta, out)  # the template keeps no tensor the caller holds
    return out


def _fresh_meta(x):
    """A new meta tensor with x's shape, strides and dtype (offset 0, as
    every cached output); other leaves as they are."""
    if isinstance(x, torch.Tensor):
        return torch.empty_strided(x.shape, x.stride(), dtype=x.dtype, device="meta")
    return x


def _flat_tensors(out) -> list:
    if isinstance(out, torch.Tensor):
        return [out]
    return [x for x in _leaves(out) if isinstance(x, torch.Tensor)]


# ---------------------------------------------------------------- layouts
#
# The server keeps each tensor in the layout its op produced, and views
# (view, as_strided, ...) read that layout. So a storage's server value must
# have exactly the layout of the storage's meta (ADR-087): every Value's meta
# is the layout the server holds, and relayout() copies where the two differ.


def _layout(m) -> tuple:
    """What a layout means for the elements it addresses: strides of size-1
    dims do not matter, and an empty tensor addresses nothing."""
    if m.numel() == 0:
        return (tuple(m.shape),)
    return (tuple(m.shape), tuple(s for n, s in zip(m.shape, m.stride()) if n != 1), m.storage_offset())


def same_layout(a, b) -> bool:
    return _layout(a) == _layout(b)


def contiguous_meta(m) -> torch.Tensor:
    return torch.empty(tuple(m.shape), dtype=m.dtype, device="meta")


def _as_meta(m):
    if m.device.type == "meta":
        return m
    return torch.empty_strided(tuple(m.shape), m.stride(), dtype=m.dtype, device="meta")


def _rec(sess, func, vals) -> Value:
    """Record func on vals with the output meta its meta kernel gives for the
    vals' true metas."""
    metas = [_as_meta(x.meta) if isinstance(x, Value) and x.meta is not None else x for x in vals]
    a, kw = _rebind(func, metas)
    return sess.record_simple(_op_name(func), func, vals, run_meta(func, a, kw))[0]


def _dense_order(m) -> list[int] | None:
    """The dims of m, outermost first, if m is a permuted contiguous layout
    (no gaps, no overlap, no offset); else None."""
    if m.storage_offset() != 0:
        return None
    order = sorted(range(m.dim()), key=lambda d: -m.stride(d))
    c = torch.empty([m.shape[d] for d in order], dtype=m.dtype, device="meta").permute(_inverse_perm(order))
    return order if same_layout(c, m) else None


def _inverse_perm(order) -> list[int]:
    inv = [0] * len(order)
    for i, d in enumerate(order):
        inv[d] = i
    return inv


def _storage_numel(m) -> int:
    return m.storage_offset() + 1 + sum((n - 1) * s for n, s in zip(m.shape, m.stride()) if n > 0)


def filled_value(sess, meta, fill=0) -> Value:
    """A new server value with meta's layout and every element `fill`."""
    dt = meta.dtype

    def full(shape):
        return _rec(sess, aten.full.default, [list(shape), fill, dt, None, torch.device("reflop"), None])

    if meta.numel() == 0 or same_layout(meta, contiguous_meta(meta)):
        return full(meta.shape)
    order = _dense_order(meta)
    if order is not None:
        return _rec(sess, aten.permute.default, [full([meta.shape[d] for d in order]), _inverse_perm(order)])
    return _rec(sess, aten.as_strided.default,
                [full([_storage_numel(meta)]), list(meta.shape), list(meta.stride()), meta.storage_offset()])


def relayout(sess, v: Value, target, copy: bool = False) -> Value:
    """v with target's layout: v itself if it has it (unless `copy`), else a
    copy. v and target have the same shape and dtype."""
    if same_layout(v.meta, target) and not copy:
        return v
    if target.numel() == 0 or same_layout(target, contiguous_meta(target)):
        return _rec(sess, aten.clone.default, [v, torch.contiguous_format])
    order = _dense_order(target)
    if order is not None:
        if same_layout(v.meta, target):
            return _rec(sess, aten.clone.default, [v, torch.preserve_format])
        p = _rec(sess, aten.clone.default, [_rec(sess, aten.permute.default, [v, order]), torch.contiguous_format])
        return _rec(sess, aten.permute.default, [p, _inverse_perm(order)])
    # Gaps or an offset: a buffer of the whole storage, v scattered into it.
    # (copy_ into such a layout gives the CPU kernel's layout, not the meta's.)
    size, stride, off = list(target.shape), list(target.stride()), target.storage_offset()
    buf = filled_value(sess, torch.empty(_storage_numel(target), dtype=target.dtype, device="meta"))
    buf = _rec(sess, aten.as_strided_scatter.default, [buf, v, size, stride, off])
    return _rec(sess, aten.as_strided.default, [buf, size, stride, off])


def adopt_handle(st, h: bytes) -> None:
    """Make server handle h, which holds st's data contiguous (an upload or a
    restored checkpoint), st's value."""
    v = Value(HANDLE, contiguous_meta(st.meta), handle=h)
    st.set(v)
    if not same_layout(v.meta, st.meta):
        st.set(relayout(st.session, v, st.meta))


# ---------------------------------------------------------------- values


def chain_metas(t: RemoteTensor) -> tuple | None:
    """The output metas of every step of t's view chain, as they were when
    the view was made, so a replay (value_of, write) runs no meta kernel
    (GH#109). Entry i holds every output of step i, which record_values
    declares. They hold only for the chain and the storage meta they were
    computed with: any code that gives t another chain or its storage
    another meta (_upload_target) leaves None here, and the replay runs the
    meta kernels again."""
    if not t._rf_chain:
        return ()
    vm = t._rf_vmeta
    if vm is not None and vm[0] is t._rf_chain and vm[1] is t._rf_storage.meta:
        return vm[2]
    return None


def _vmeta(st: Storage, chain: tuple, known: tuple | None, drop: int | None, step_metas: tuple | None):
    """The _rf_vmeta of a view with `chain`, made from a tensor whose chain
    metas are `known`: the last one dropped (drop=-1), or `step_metas` added."""
    if known is None:
        return None
    metas = known[:drop] if drop is not None else known + (step_metas,)
    return (chain, st.meta, metas)


def value_of(t: RemoteTensor) -> Value:
    """The current Value of t, replaying its view chain if needed."""
    st = t._rf_storage
    sess = st.session
    if st.lost:
        from .errors import SessionLostError

        raise SessionLostError(18, st.lost)
    if st.poison is not None:
        raise st.poison
    if st.value is None:
        if sess.graph_capture is not None:
            sess.graph_capture.fill(st)  # zeros made before a CUDA graph capture stay outside it
        else:
            st.set(filled_value(sess, st.meta))
    if not t._rf_chain:
        return st.value
    # Cached replays are only valid within one trace: node values from an
    # earlier (flushed) trace no longer exist.
    tag = (st.version, sess.epoch)
    key = t._rf_chain
    hit = st.view_cache.get(key)
    if hit is not None and hit[0] == tag:
        return hit[1]
    v = st.value
    cur_meta = st.meta
    known = chain_metas(t)
    # reflop.capture seeds a view argument's value with a copy ("copy"):
    # as_strided addresses the base's storage, so a chain that reaches it
    # must not start from the copy.
    strided = [f in (aten.as_strided.default, aten.as_strided_.default) for f, _, _ in t._rf_chain]
    for i, (func, rest, k) in enumerate(t._rf_chain):
        prefix = t._rf_chain[: i + 1]
        cached = st.view_cache.get(prefix)
        if cached is not None and cached[0] == tag and not (len(cached) > 3 and any(strided[i + 1:])):
            v, cur_meta = cached[1], cached[2]
            if len(cached) > 3:
                known = None  # the copy's layout, not the base's: later steps' metas differ
            continue
        if known is not None:
            metas = known[i]
        else:
            a, kw = _rebind(func, [cur_meta, *rest])
            metas = _flat_tensors(run_meta(func, a, kw))
        outs = sess.record_values(_op_name(func), func, [v, *rest], metas, self_is_value=True)
        v = outs[k if k is not None else 0]
        cur_meta = metas[k if k is not None else 0]
        st.view_cache[prefix] = (tag, v, cur_meta)
    return v


# Inverses for writing through a view (functionalization "view inverse").
# Each records with the true output meta (_rec): the result may not have the
# base's layout, and write() then relayouts it.
def _inverse(sess, func, rest, k, base_meta, base_val: Value, new_val: Value, view_meta) -> Value:
    name = _op_name(func)

    def scatter(sfunc, args):
        return _rec(sess, sfunc, [base_val, new_val, *args])

    if name in ("aten.alias.default", "aten.detach.default", "aten.lift_fresh.default"):
        return new_val
    if name in ("aten.view.default", "aten._unsafe_view.default", "aten.reshape.default",
                "aten.squeeze.dim", "aten.squeeze.dims", "aten.squeeze.default", "aten._reshape_alias.default",
                "aten.view_copy.default", "aten.flatten.using_ints", "aten.unflatten.int"):
        f = aten.view.default if base_meta.is_contiguous() and new_val.meta.is_contiguous() else aten.reshape.default
        return _rec(sess, f, [new_val, list(base_meta.shape)])
    if name == "aten.unsqueeze.default":
        return _rec(sess, aten.squeeze.dim, [new_val, rest[0]])
    if name in ("aten.t.default",):
        return _rec(sess, aten.t.default, [new_val])
    if name == "aten.transpose.int":
        return _rec(sess, aten.transpose.int, [new_val, rest[0], rest[1]])
    if name == "aten.permute.default":
        return _rec(sess, aten.permute.default, [new_val, _inverse_perm([d % base_meta.dim() for d in rest[0]])])
    if name == "aten.slice.Tensor":
        dim, start, end, step = rest
        return scatter(aten.slice_scatter.default, [dim, start, end, step])
    if name == "aten.select.int":
        return scatter(aten.select_scatter.default, [rest[0], rest[1]])
    if name == "aten.diagonal.default":
        return scatter(aten.diagonal_scatter.default, list(rest))
    if name == "aten.split_with_sizes.default":
        sizes, dim = rest
        start = sum(sizes[:k])
        return scatter(aten.slice_scatter.default, [dim, start, start + sizes[k], 1])
    if name == "aten.split.Tensor":
        size, dim = rest
        start = k * size
        end = min(start + size, base_meta.shape[dim])
        return scatter(aten.slice_scatter.default, [dim, start, end, 1])
    if name == "aten.unbind.int":
        return scatter(aten.select_scatter.default, [rest[0], k])
    if name == "aten.view_as_real.default":
        return _rec(sess, aten.view_as_complex.default, [new_val])
    if name == "aten.view_as_complex.default":
        return _rec(sess, aten.view_as_real.default, [new_val])
    if name == "aten.conj_physical.default":  # a conj() view, see _view
        return _rec(sess, aten.conj_physical.default, [new_val])
    if name == "aten.expand.default":
        if view_meta.numel() == base_meta.numel():  # broadcasts nothing (GH#267)
            return _rec(sess, aten.reshape.default, [new_val, list(base_meta.shape)])
        raise RuntimeError("unsupported operation: in-place write to an expanded tensor (more than one element "
                           "of the written-to tensor refers to a single memory location)")
    # Generic fallback: describe the view relative to its base's storage.
    if base_meta.is_contiguous() and base_meta.storage_offset() == 0:
        _refuse_overlap(view_meta)
        return scatter(aten.as_strided_scatter.default,
                       [list(view_meta.shape), list(view_meta.stride()), view_meta.storage_offset()])
    return None  # write() scatters into an ancestor's storage instead


_OVERLAP_ENUMERATE = 1 << 22  # elements; larger views of an unusual layout are refused


def _refuse_overlap(m) -> None:
    """A write through a view whose elements share memory (unfold with a
    step below its size): PyTorch's result depends on the kernel's order, a
    scatter's would not match it."""
    if m.numel() == 0:
        return
    reach = 0
    for s, n in sorted((s, n) for n, s in zip(m.shape, m.stride()) if n > 1):
        if s <= reach:
            break
        reach += (n - 1) * s
    else:
        return
    if m.numel() <= _OVERLAP_ENUMERATE and 0 not in [s for n, s in zip(m.shape, m.stride()) if n > 1]:
        # Strides that interleave (shape (3, 2), strides (2, 3)): count the
        # distinct offsets.
        off = torch.zeros((), dtype=torch.int64)
        for n, s in zip(m.shape, m.stride()):
            off = off.unsqueeze(-1) + torch.arange(n, dtype=torch.int64) * s
        if off.unique().numel() == m.numel():
            return
    raise RuntimeError("unsupported operation: more than one element of the written-to tensor refers to a "
                       "single memory location. Please clone() the tensor before performing the operation.")


# Chain steps whose output is a view of their input's storage with the same
# dtype and values, so a later view's size, stride and offset address that
# input's storage. Not conj_physical (its own storage, conjugated values),
# view_as_real/view_as_complex (other element units), or a reshape, which
# can copy.
_SAME_STORAGE = frozenset({
    "aten.alias.default", "aten.detach.default", "aten.lift_fresh.default", "aten.view.default",
    "aten._unsafe_view.default", "aten._reshape_alias.default", "aten.squeeze.dim", "aten.squeeze.dims",
    "aten.squeeze.default", "aten.unsqueeze.default", "aten.t.default", "aten.transpose.int",
    "aten.permute.default", "aten.slice.Tensor", "aten.select.int", "aten.diagonal.default",
    "aten.split_with_sizes.default", "aten.split.Tensor", "aten.unbind.int", "aten.expand.default",
    "aten.unfold.default", "aten.as_strided.default",
})


def _ancestor(chain, i: int) -> int | None:
    """The chain position whose input storage step i's output addresses:
    the first of the same-storage steps that end at i (GH#267)."""
    if _op_name(chain[i][0]) not in _SAME_STORAGE:
        return None
    while i > 0 and _op_name(chain[i - 1][0]) in _SAME_STORAGE:
        i -= 1
    return i


def _storage_scatter(sess, base_val: Value, base_meta, new_val: Value, view_meta, name: str) -> Value:
    """The generic inverse relative to an ancestor's storage: view_meta's
    size, stride and offset address it (GH#267)."""
    if not (base_meta.is_contiguous() and base_meta.storage_offset() == 0 and same_layout(base_val.meta, base_meta)
            and view_meta.dtype == base_meta.dtype and _storage_numel(view_meta) <= base_meta.numel()):
        raise UnsupportedOperatorError(f"cannot write through a view created by {name}")
    _refuse_overlap(view_meta)
    return _rec(sess, aten.as_strided_scatter.default,
                [base_val, new_val, list(view_meta.shape), list(view_meta.stride()), view_meta.storage_offset()])


def write(t: RemoteTensor, new_val: Value, new_meta: torch.Tensor | None = None, op=None) -> None:
    """Make new_val the content of t (functionalized in-place update).

    new_val.meta is the layout the server holds for it; the storage's new
    value gets the storage meta's layout (relayout). op is the in-place or
    out= operator whose result this is, if one that may not cast it to any
    type (_check_cast)."""
    st = t._rf_storage
    sess = st.session
    tm = t._rf_meta
    if new_meta is not None:
        if new_meta.dtype != tm.dtype:
            if op is not None:
                _check_cast(op, new_meta.dtype, tm.dtype)
            new_val = _rec(sess, aten._to_copy.default, [new_val, tm.dtype, None, None, None, False, None])
        if tuple(new_meta.shape) != tuple(tm.shape):
            new_val = _rec(sess, aten.expand.default, [new_val, list(tm.shape), False])
    if not t._rf_chain:
        # Another tensor's server handle (b.copy_(a) after a flush). Taking
        # it as this tensor's value would alias the two: the handle is
        # freed with `a` while `b` still reads it (GH#61), and rebinding
        # it after a.add_(1) changes `b` too. Copy it on the server.
        foreign = new_val.kind == HANDLE and new_val.handle != st.handle
        st.set(relayout(sess, new_val, st.meta, copy=foreign))
        return
    # Values and metas of every intermediate base along the chain.
    if st.value is None:
        value_of(RemoteTensor(st.meta, st))
    vals, metas = [st.value], [st.meta]
    cur, cm = st.value, st.meta
    known = chain_metas(t)
    for i, (func, rest, k) in enumerate(t._rf_chain[:-1]):
        if known is not None:
            om = known[i]
        else:
            a, kw = _rebind(func, [cm, *rest])
            om = _flat_tensors(run_meta(func, a, kw))
        cur = sess.record_values(_op_name(func), func, [cur, *rest], om, self_is_value=True)[k or 0]
        cm = om[k or 0]
        vals.append(cur)
        metas.append(cm)
    v = new_val
    view_meta = tm
    chain = t._rf_chain
    i = len(chain) - 1
    while i >= 0:
        func, rest, k = chain[i]
        nv = _inverse(sess, func, rest, k, metas[i], vals[i], v, view_meta)
        if nv is None:
            j = _ancestor(chain, i)
            if j is None:
                raise UnsupportedOperatorError(f"cannot write through a view created by {_op_name(func)}")
            nv = _storage_scatter(sess, vals[j], metas[j], v, view_meta, _op_name(func))
            i = j
        v = nv
        view_meta = metas[i]
        i -= 1
    st.set(relayout(sess, v, st.meta))


# ---------------------------------------------------------------- functional op lookup


def _arg_sig(a) -> tuple:
    return (a.name, _base(str(a.type)))


@functools.lru_cache(maxsize=4096)
def functional_of(func) -> tuple[Any, list[int]] | None:
    """Find the functional overload of a mutating op. Returns (func, list of
    mutated argument positions)."""
    schema = func._schema
    mutated = [i for i, a in enumerate(schema.arguments) if a.alias_info is not None and a.alias_info.is_write]
    base = schema.name.split("::")[1]
    out_args = [i for i in mutated if schema.arguments[i].kwarg_only]
    if out_args and len(out_args) == len(mutated):
        cand_pkt = getattr(aten, base, None)
        keep = [a for i, a in enumerate(schema.arguments) if i not in out_args]
    else:
        fname = base[:-1] if base.endswith("_") else base
        cand_pkt = getattr(aten, fname, None)
        keep = list(schema.arguments)
    if cand_pkt is None:
        return None
    want = [_arg_sig(a) for a in keep]
    pref = [func._overloadname.replace("_out", "").replace("out", "default") or "default", func._overloadname]
    names = list(cand_pkt.overloads())
    names.sort(key=lambda n: (n not in pref, n))
    loose = None
    for ov in names:
        f = getattr(cand_pkt, ov)
        fs = f._schema
        if any(a.alias_info is not None and a.alias_info.is_write for a in fs.arguments):
            continue
        sig = [_arg_sig(a) for a in fs.arguments]
        if sig == want:
            return f, mutated
        # Factory out= variants (arange.start_out): the functional form adds
        # keyword-only dtype/layout/device/pin_memory, filled from `out`.
        extra = fs.arguments[len(want):]
        if (loose is None and out_args and sig[:len(want)] == want
                and all(a.kwarg_only and a.name in _FACTORY_KW for a in extra)):
            loose = (f, mutated)
    return loose


_FACTORY_KW = {"dtype", "layout", "device", "pin_memory", "memory_format"}


# Mutating ops whose functional form is not found by name.
_SPECIAL_FUNCTIONAL = {
    "aten.normal_.default": ("aten.normal_functional.default", aten.normal_functional.default),
    "aten.bernoulli_.float": ("aten.bernoulli.p", aten.bernoulli.p),
    "aten.bernoulli_.Tensor": ("aten.bernoulli.Tensor", aten.bernoulli.Tensor),
}

# Batch norm updates running_mean and running_var in place. native_batch_norm's
# schema does not mark them as written, so the generic paths would record it
# as a pure function and drop the update: these go to _batch_norm first.
_BATCH_NORM = {"aten._native_batch_norm_legit.default", "aten.native_batch_norm.default"}


# ---------------------------------------------------------------- decompositions


@functools.lru_cache(maxsize=1)
def _decomp_table():
    from torch._decomp import core_aten_decompositions, get_decompositions

    table = dict(core_aten_decompositions())
    table.update(get_decompositions([
        aten.nll_loss_forward, aten.masked_fill.Tensor, aten.fill.Tensor, aten.full_like, aten.zeros_like,
        aten.ones_like, aten.rand_like, aten.randn_like, aten.new_zeros, aten.new_ones, aten.new_full,
        aten.new_empty, aten.lift_fresh_copy, aten.addcmul, aten.addcdiv, aten.logsumexp, aten.norm,
    ]))
    return table


_warned_local: set[str] = set()


# ---------------------------------------------------------------- dispatch


def dispatch(sess, func, args, kwargs, local: bool | None = None):
    """Record func in sess. `local` says whether the arguments include a
    client tensor of one or more dims (None: not known, look)."""
    # One op at a time per session (#6): a flush by another thread between
    # reading an input's value and recording the op would leave the op
    # pointing into a trace that was already sent. The lock is reentrant for
    # nested ops, and never held across .backward(), which PyTorch runs on its
    # own thread for this device while the calling thread waits.
    with sess.lock:
        if sess.depth == 0:
            sess.maybe_flush()
        sess.depth += 1
        prev = getattr(_active, "sess", None)
        _active.sess = sess
        try:
            return _dispatch(sess, func, args, kwargs, local)
        finally:
            sess.depth -= 1
            _active.sess = prev


@contextlib.contextmanager
def _locked(*sessions):
    """Hold the locks of several sessions, taken in device index order, so
    two threads that move tensors between the same two sessions in opposite
    directions cannot deadlock. A thread takes a second session's lock only
    here, at the start of an op (__torch_dispatch__) or of a move between
    sessions; nested ops find their locks already held."""
    with contextlib.ExitStack() as stack:
        for s in sorted({id(s): s for s in sessions}.values(), key=lambda s: s.device_index):
            stack.enter_context(s.lock)
        yield


def _cross_session(func, args, kwargs):
    """An op on tensors from several sessions. As PyTorch lets a 0-dim CPU
    tensor join an op on CUDA tensors, 0-dim tensors from other sessions are
    copied into the one session that holds the larger tensors (a fetch and an
    upload each). clip_grad_norm_ needs this: every reflop tensor is reflop:0
    to C++, so its clip_coef.to(device) moves the coefficient to session 0
    (#4). It runs below autograd, which recorded the op on the original
    tensors, so the gradient of a moved tensor would come back in the
    target session and a later backward op could mix sessions there (an
    error in backward aborts the Guest, #27): a tensor that needs a gradient
    is not moved. Nor is one the op writes to or returns a view of, since the
    copy would get the write or the view. Those raise, as before."""
    tensors = [x for x in _leaves((args, kwargs)) if isinstance(x, RemoteTensor)]
    big = {id(x._rf_storage.session): x._rf_storage.session for x in tensors if x.dim() > 0}
    if len(big) == 1:
        (target,) = big.values()
        aliased = set()
        for a, v in zip(func._schema.arguments, normalize(func, args, kwargs)):
            if a.alias_info is not None:
                aliased.update(id(t) for t in _leaves(v) if isinstance(t, RemoteTensor))
        moved = [x for x in tensors if x._rf_storage.session is not target]
        grad = torch.is_grad_enabled()
        if not any(id(x) in aliased or (grad and x.requires_grad) for x in moved):
            with _locked(target, *(x._rf_storage.session for x in moved)):
                a, kw = tree_map(lambda x: _move_raw(x, target, x.dtype)
                                 if isinstance(x, RemoteTensor) and x._rf_storage.session is not target else x,
                                 (args, kwargs))
                return dispatch(target, func, a, kw)
    s0 = tensors[0]._rf_storage.session
    s1 = next(x._rf_storage.session for x in tensors if x._rf_storage.session is not s0)
    raise RuntimeError(
        f"{func}: these reflop tensors live in different server sessions (device "
        f"{s0.device_index} and {s1.device_index}); move one with .to(reflop.device(i))")


def _placement_local(sess, func, args, kwargs, local: bool | None = None):
    """placement("local"), or "auto" when the cost model prefers it: run the
    op on the client and return client tensors (granularity: this tensor).
    local=False: the caller saw no client tensor to weigh."""
    mode = placement.mode()
    if mode == "local":
        return True
    if mode != "auto" or local is False:
        return False
    remote, local = [], []
    for x in itertools.chain(_leaves(args), _leaves(kwargs)):
        if isinstance(x, RemoteTensor):
            remote.append(x)
        elif isinstance(x, torch.Tensor) and x.dim() > 0:
            local.append(x)
    if not local or not remote:
        return False
    rb = sum(x.numel() * x.element_size() for x in remote)
    lb = sum(x.numel() * x.element_size() for x in local)
    flops = max(x.numel() for x in remote + local)
    entry = getattr(sess.conn, "entry", None)
    return placement.prefer_local(flops, rb, lb, entry.name if entry is not None else None)


_FUNCTIONAL, _MUTATING, _VIEW, _INPLACE_VIEW = range(4)
_KINDS: dict = {}  # func -> (name, kind): what the op's schema says, read once (GH#109)


def _kind(func) -> tuple:
    r = _KINDS.get(func)
    if r is None:
        if torch.Tag.inplace_view in func.tags:
            k = _INPLACE_VIEW
        elif func.is_view:
            k = _VIEW
        elif any(a.alias_info is not None and a.alias_info.is_write for a in func._schema.arguments):
            k = _MUTATING
        else:
            k = _FUNCTIONAL
        r = _KINDS[func] = (_op_name(func), k)
    return r


def _dispatch(sess, func, args, kwargs, local: bool | None = None):
    name, kind = _kind(func)
    special = _SPECIALS.get(name)
    # Running an op locally works on fetched copies of its reflop inputs. An op
    # that writes to one (x.add_(1), out=x) or returns a view of one keeps its
    # normal path: _mutating runs the functional form (which may itself run
    # locally) and writes the result back, and a view stays a view.
    if special is None and kind == _FUNCTIONAL and _placement_local(sess, func, args, kwargs, local):
        return _run_locally(sess, func, args, kwargs, keep_local=True)
    if special is not None:
        return special(sess, func, args, kwargs)
    # Decompositions run below autograd, where a CompositeImplicitAutograd op
    # no longer decomposes by itself: its kernel sits on the autograd and
    # backend keys, not on the Python key. Such an op called from inside a
    # decomposition reaches this function (where.ScalarSelf's kernel calls
    # to.dtype). A functional one falls back as usual, but a view op the
    # server lacks would join a view chain that no read can materialize, so
    # decompose it here, as PyTorch would above autograd (GH#56).
    if kind >= _VIEW and not sess.op_enabled(name) and hasattr(func, "decompose"):
        r = func.decompose(*args, **kwargs)
        if r is not NotImplemented:
            return r
    if kind == _INPLACE_VIEW:
        return _inplace_view(sess, func, args, kwargs)
    if kind == _VIEW:
        return _view(sess, func, args, kwargs)
    if kind == _MUTATING:
        return _mutating(sess, func, args, kwargs)
    return _functional(sess, func, args, kwargs)


def _conj_bit(t) -> bool:
    """Whether t would have PyTorch's conjugate bit: a complex view whose
    chain conjugates an odd number of times (views keep the bit; clone,
    arithmetic and copies drop it, as here)."""
    return t.dtype.is_complex and sum(f is aten.conj_physical.default for f, _, _ in t._rf_chain) % 2 == 1


def _conj_call(func, args, kwargs):
    """is_conj, resolve_conj and view_as_real on a reflop tensor, as PyTorch
    answers them for a conj() view (ADR-172). Its values are conjugated
    already; only the bit is reported."""
    t = args[0] if args else kwargs.get("input", kwargs.get("self"))
    if not isinstance(t, RemoteTensor):
        return NotImplemented
    # The chain may still change: a guarded replay in flight whose guard
    # fails reruns its step (reflop.gcapture), and a tensor it cannot give
    # the rerun's result to raises on use, as on any other use.
    st = t._rf_storage
    st.session.confirm_guards()
    if st.poison is not None:
        raise st.poison
    if func in (torch.Tensor.is_conj, torch.is_conj):
        return _conj_bit(t)
    if func in (torch.Tensor.resolve_conj, torch.resolve_conj):
        # Natively a copy with the values conjugated, or self.
        return torch.Tensor.clone(t) if _conj_bit(t) else t
    if _conj_bit(t):  # view_as_real
        raise RuntimeError("view_as_real doesn't work on unresolved conjugated tensors.  To resolve the conjugate "
                           "tensor so you can view it as real, use self.resolve_conj(); however, be warned that the "
                           "resulting tensor will NOT alias the original.")
    return NotImplemented


# conj() returns a view with PyTorch's conjugate bit set, and the kernel that
# reads it does the conjugation. That bit cannot live on a reflop tensor: the
# wrapper and its meta would disagree about it, and so would the client and
# the server. A conj() view therefore joins the view chain as a materialized
# step, conj_physical: reads see conjugated values, and a write through the
# view is inverted by conjugating again (_inverse). is_conj() reports the
# bit PyTorch would set, from the chain (_conj_bit, ADR-172).
def _view_step(func, src: RemoteTensor):
    """The op recorded in src's view chain for the view op func."""
    if func is aten._conj.default:
        return aten.conj_physical.default
    if func is aten.as_strided_.default and any(f is aten.conj_physical.default for f, _, _ in src._rf_chain):
        raise UnsupportedOperatorError("as_strided_ on a conj() view is not supported on the reflop device; "
                                       "use as_strided, or call .clone() first")
    return func


def _check_conj_layout(src: RemoteTensor) -> None:
    """as_strided on a conj() view gives PyTorch's values only if the view
    reports its source's layout: a conj() step reports a new tensor's
    contiguous layout with offset 0, so what every one conjugates must have
    that layout in its storage (a view, reshape or unsqueeze of the whole
    tensor, or of an as_strided of it; not a slice, step or transpose)."""
    chain = src._rf_chain
    st = src._rf_storage
    known = chain_metas(src)
    # A view that changes the dtype (.real, .imag, view_as_real) after a
    # conj() reads other values once the conj() is moved past it. One
    # before the first conj() changes nothing.
    first = next(i for i, s in enumerate(chain) if s[0] is aten.conj_physical.default)
    dtype = st.meta.dtype if first == 0 else (known[first - 1][0].dtype if known and known[first - 1] else None)
    after = [m[0].dtype for m in (known or ())[first:] if m]
    if dtype is None or src._rf_meta.dtype != dtype or any(d != dtype for d in after):
        raise UnsupportedOperatorError("as_strided on a view of a conj() that changes the dtype (.real, .imag, "
                                       "view_as_real) is not supported on the reflop device: call .clone() first")
    for i, step in enumerate(chain):
        if step[0] is not aten.conj_physical.default:
            continue
        if i == 0:
            m = st.meta
        else:
            m = known[i - 1][0] if known is not None and known[i - 1] else None
        if m is None or not (m.is_contiguous() and m.storage_offset() == 0):
            _refuse_conj_layout()


def _refuse_conj_layout():
    raise UnsupportedOperatorError("as_strided on the conj() of a view that is not the whole contiguous tensor "
                                   "(a slice, step or transpose) is not supported on the reflop device: take the "
                                   "conj() of the whole tensor, or call .clone() first")


def _as_strided_of_conj(sess, func, args, kwargs, vals, src):
    """as_strided over a conj() view (ADR-172): as_strided addresses the
    storage, so it applies to the chain without its conjugating steps, and
    the result is conjugated once more if they were odd in number, as the
    conjugate bit PyTorch keeps on it would make it."""
    plain = tuple(s for s in src._rf_chain if s[0] is not aten.conj_physical.default)
    flips = len(src._rf_chain) - len(plain)
    # The other steps' metas are those of the chain with the conj() steps:
    # each of those reports its input's layout (_check_conj_layout). Kept,
    # so a later as_strided on the result can check its layout too.
    known = chain_metas(src)
    vmeta = None
    if known is not None:
        metas = tuple(m for s, m in zip(src._rf_chain, known, strict=True) if s[0] is not aten.conj_physical.default)
        vmeta = (plain, src._rf_storage.meta, metas)
    base = RemoteTensor(src._rf_meta, src._rf_storage, plain, vmeta=vmeta)
    v = _view_of(sess, func, (base, *args[1:]), kwargs, [base, *vals[1:]], base)
    if flips % 2:
        v = _view_of(sess, aten._conj.default, (v,), {}, [v], v)
    return v


def _check_math_bits(func, out_meta) -> None:
    """Fail closed on any other view that sets the conjugate or negative bit."""
    for m in _flat_tensors(out_meta):
        if m.is_conj() or m.is_neg():
            raise UnsupportedOperatorError(f"{_op_name(func)}: views with the conjugate or negative bit set are "
                                           "not supported on the reflop device")


def _view(sess, func, args, kwargs):
    vals = normalize(func, args, kwargs)
    src = vals[0]
    if not isinstance(src, RemoteTensor):
        return _functional(sess, func, args, kwargs)
    if torch.is_inference_mode_enabled() and not src.is_inference():
        # As in PyTorch, a view of a normal tensor is a normal tensor even
        # inside inference_mode: the view's version counter is its base's,
        # and PyTorch cannot set one on an inference tensor (BUGS #131).
        with torch.inference_mode(False):
            return _view_of(sess, func, args, kwargs, vals, src)
    return _view_of(sess, func, args, kwargs, vals, src)


def _view_of(sess, func, args, kwargs, vals, src):
    if func is aten.as_strided.default and src._rf_chain and any(
            f is aten.conj_physical.default for f, _, _ in src._rf_chain):
        _check_conj_layout(src)
        return _as_strided_of_conj(sess, func, args, kwargs, vals, src)
    func = _view_step(func, src)
    out_meta = run_meta(func, args, kwargs)
    _check_math_bits(func, out_meta)
    rest = tuple(_freeze(v) for v in vals[1:])
    st = src._rf_storage
    chain = src._rf_chain
    if _op_name(func) in ("aten.alias.default", "aten.detach.default", "aten.lift_fresh.default"):
        return RemoteTensor(out_meta, st, chain, vmeta=src._rf_vmeta)
    known = chain_metas(src)
    if chain and _undoes(func, rest, chain[-1], out_meta):
        # t(t(x)) is x (autograd's weight gradients do this for every
        # linear layer): recording both views would cost two nodes per use.
        c = chain[:-1]
        return RemoteTensor(out_meta, st, c, vmeta=_vmeta(st, c, known, -1, None))
    if isinstance(out_meta, torch.Tensor):
        c = chain + ((func, rest, None),)
        return RemoteTensor(out_meta, st, c, vmeta=_vmeta(st, c, known, None, (out_meta,)))
    flat = _leaves(out_meta)
    steps = _single_view_steps(sess, func, rest, src._rf_meta, len(flat))
    if steps is None:
        steps = [(func, rest, i) for i in range(len(flat))]
        step_metas = [tuple(flat)] * len(flat)  # each output's step records the whole op
    else:
        step_metas = [(m,) for m in flat]  # select(dim, i) or slice: output i alone
    outs = []
    for m, s, sm in zip(flat, steps, step_metas):
        c = chain + (s,)
        outs.append(RemoteTensor(m, st, c, vmeta=_vmeta(st, c, known, None, sm)))
    it = iter(outs)
    return tree_map(lambda _: next(it), out_meta)


def _undoes(func, rest, last, out_meta) -> bool:
    """Whether view `func(rest)` applied after chain step `last` gives back
    the tensor before `last`: t after t, or transpose(a, b) after a
    transpose of the same two dims."""
    lfunc, lrest, lk = last
    if lk is not None:
        return False
    if func is aten.t.default:
        return lfunc is aten.t.default
    if func is aten.transpose.int and lfunc is aten.transpose.int and isinstance(out_meta, torch.Tensor) \
            and (ndim := out_meta.dim()) > 0:
        a, b = (d % ndim for d in rest)
        la, lb = (d % ndim for d in lrest)
        return {a, b} == {la, lb}
    return False


def _single_view_steps(sess, func, rest, src_meta, n: int) -> list | None:
    """Output i of unbind, split or split_with_sizes as one view of its own:
    select(dim, i) or slice(dim, start, end). Each output's view chain is
    replayed on its own (value_of), so a chain step that kept the multi-output
    op recorded the whole op again for every output used: an LSTM step had
    128 unbinds of 64 views each, of which one was read. The single views
    have the same shape, strides and offset as the op's output i. None keeps
    the op (an unexpected argument, or the single view is not enabled)."""
    name = _op_name(func)
    if name == "aten.unbind.int":
        if not sess.op_enabled("aten.select.int") or len(rest) != 1:
            return None
        dim = rest[0]
        return [(aten.select.int, (dim, i), None) for i in range(n)]
    if name not in ("aten.split.Tensor", "aten.split_with_sizes.default") or len(rest) != 2 \
            or not sess.op_enabled("aten.slice.Tensor"):
        return None
    size, dim = rest
    if not isinstance(dim, int) or not -src_meta.dim() <= dim < src_meta.dim():
        return None
    total = src_meta.shape[dim]
    if name == "aten.split.Tensor":
        if not isinstance(size, int) or size <= 0:
            return None
        bounds = [(s, min(s + size, total)) for s in range(0, total, size)] or [(0, 0)]
    else:
        if not all(isinstance(s, int) and s >= 0 for s in size) or sum(size) != total:
            return None
        starts = [sum(size[:i]) for i in range(len(size))]
        bounds = [(s, s + w) for s, w in zip(starts, size)]
    if len(bounds) != n:
        return None
    return [(aten.slice.Tensor, (dim, s, e, 1), None) for s, e in bounds]


def _inplace_view(sess, func, args, kwargs):
    """transpose_, squeeze_, unsqueeze_, t_, as_strided_, ...: change this
    tensor's metadata in place (PyTorch's C++ RNN code does this to outputs).

    The functional view joins the tensor's view chain, and the wrapper's own
    sizes/strides are updated by running the op with dispatch disabled (the
    approach of torch.utils._python_dispatch.return_and_correct_aliasing).
    """
    vals = normalize(func, args, kwargs)
    t = vals[0]
    found = functional_of(func)
    ffunc = found[0] if found else None
    if ffunc is None or not isinstance(t, RemoteTensor):
        raise UnsupportedOperatorError(f"{func}: unsupported in-place view operator")
    _view_step(func, t)  # refuses as_strided_ on a conj() view (ADR-172)
    _view_step(ffunc, t)
    rest = tuple(_freeze(v) for v in vals[1:])
    fa, fk = _rebind(ffunc, [t._rf_meta, *vals[1:]])
    new_meta = run_meta(ffunc, fa, fk)
    known = chain_metas(t)
    t._rf_chain = t._rf_chain + ((ffunc, rest, None),)
    t._rf_vmeta = _vmeta(t._rf_storage, t._rf_chain, known, None, (new_meta,))
    t._rf_meta = new_meta
    with torch._C._DisableTorchDispatch():
        func(*args, **kwargs)
    return t


def _freeze(v):
    if isinstance(v, list):
        return tuple(_freeze(x) for x in v)
    return v


def _plain_meta(m):
    """A non-view output's meta without the conj or neg bit: some meta
    kernels set one (complex linalg_lu_solve(left=False, adjoint=True)), and
    every later view would then refuse the tensor (GH#267). The server's
    value is the logical one."""
    if isinstance(m, torch.Tensor) and (m.is_conj() or m.is_neg()):
        with torch._C._DisableTorchDispatch():
            return torch.empty_strided(m.shape, m.stride(), dtype=m.dtype, device="meta")
    return m


def _wrap_outputs(sess, out_meta, values: list[Value]):
    # One pass over the outputs: _plain_meta, then the wrapper (a second tree_map cost ~1 % of an eager step).
    if isinstance(out_meta, torch.Tensor):
        (v,) = values
        out_meta = _plain_meta(out_meta)
        return RemoteTensor(out_meta, Storage(sess, out_meta, v))
    it = iter(values)

    def wrap(m):
        if isinstance(m, torch.Tensor):
            m = _plain_meta(m)
            return RemoteTensor(m, Storage(sess, m, next(it)))
        return m

    return tree_map(wrap, out_meta)


def _functional(sess, func, args, kwargs):
    name = _op_name(func)
    entry = opset.OPS.get(name)
    if entry is not None and entry[1] & opset.FLAG_DDS:
        return _dds(sess, func, args, kwargs)
    if name in sess.unsupported_names or not sess.op_enabled(name):
        return _fallback(sess, func, args, kwargs)
    if entry[1] & opset.FLAG_DDS:
        return _dds(sess, func, args, kwargs)
    if entry[1] & (opset.FLAG_CLIENT | opset.FLAG_BANNED):
        return _fallback(sess, func, args, kwargs)
    out_meta = meta_cached(func, args, kwargs, _outmeta_device(sess))
    vals = normalize(func, args, kwargs)
    outs = sess.record_values(name, func, vals, _flat_tensors(out_meta))
    return _wrap_outputs(sess, out_meta, outs)


def _fallback(sess, func, args, kwargs):
    """Not in the opset: decompose, else run locally, else fail (§11.2 step 2)."""
    name = _op_name(func)
    from .decomp import TABLE as REFLOP_DECOMP

    local_ok = sess.allow_local_fallback and placement.mode() != "remote"
    d = REFLOP_DECOMP.get(func) or _decomp_table().get(func)
    if d is not None:
        try:
            r = d(*args, **kwargs)
        except UnsupportedOperatorError:
            # The decomposition reached something the server cannot run and
            # could not fall back by itself (GH#56). Where fallback is
            # allowed, run the whole op on the client instead. Only the
            # client raises this error, so nothing from the server is lost;
            # values the decomposition recorded are unused and freed.
            if not local_ok:
                raise
            r = NotImplemented
        if r is not NotImplemented:
            return r
    if hasattr(func, "decompose"):
        try:
            r = func.decompose(*args, **kwargs)
            if r is not NotImplemented:
                return r
        except Exception:  # noqa: BLE001 - not every op can decompose
            pass

    if local_ok:
        _refuse_session_generator(name, args, kwargs)
    if local_ok:
        if name not in _warned_local:
            _warned_local.add(name)
            warnings.warn(f"reflop: {name} is not supported by the server; running it on the client CPU",
                          stacklevel=4)
        return _run_locally(sess, func, args, kwargs)
    entry = opset.OPS.get(name)
    why = "it is not in opset v1" if entry is None else (
        f"the server does not enable it (capability {entry[6]!r})" if entry[6] else "the server disabled it")
    raise UnsupportedOperatorError(f"{name} cannot run on the reflop device: {why}. "
                                   "Use a different operator, move this computation to the CPU, or enable "
                                   "local fallback with reflop.placement('auto').")


_CPU_KERNEL_KEYS = (torch._C.DispatchKey.Conjugate, torch._C.DispatchKey.Negative, torch._C.DispatchKey.ZeroTensor)
# Outputs PyTorch keeps on the CPU whatever the input's device (as its CUDA
# kernels do): a client run leaves them there (GH#266).
_CPU_OUTPUTS = {
    "aten._pack_padded_sequence.default": (1,),  # batch_sizes
    "aten._pad_packed_sequence.default": (1,),  # lengths
}


def _refuse_session_generator(name, args, kwargs) -> None:
    from . import _generators

    if any(_generators.is_remote(v) for v in (*args, *kwargs.values())):
        # Its state is on the Owner (ADR-171): the client CPU would draw
        # from the local stand-in, not from the generator.
        raise UnsupportedOperatorError(
            f"{name} cannot take a generator of the reflop device: the server does not run it, and the "
            "client CPU cannot draw from that generator's state. Use the default generator "
            "(torch.manual_seed), or a CPU generator and move the result to the device.")


def _run_locally(sess, func, args, kwargs, keep_local=False):
    # Every path that runs an op on the client CPU (placement("local") too).
    _refuse_session_generator(str(func), args, kwargs)
    local = tree_map(lambda x: x._rf_storage.session.fetch(value_of(x), x._rf_meta) if isinstance(x, RemoteTensor) else
                     (torch.device("cpu") if isinstance(x, torch.device) and x.type == "reflop" else x), (args, kwargs))
    with torch._C._DisableTorchDispatch():
        # __torch_dispatch__ excludes these keys; a CPU kernel that builds a
        # conjugate view internally (.mH @ ...) would lose the conjugation.
        exc = torch._C._dispatch_tls_local_exclude_set()
        for k in _CPU_KERNEL_KEYS:
            exc = exc.remove(k)
        with torch._C._ForceDispatchKeyGuard(torch._C._dispatch_tls_local_include_set(), exc):
            out = func(*local[0], **local[1])
    if keep_local:
        return out
    cpu = _CPU_OUTPUTS.get(_op_name(func))
    if cpu is not None:
        return tuple(x if i in cpu else sess.upload_tensor(x) for i, x in enumerate(out))
    return tree_map(lambda x: sess.upload_tensor(x) if isinstance(x, torch.Tensor) else x, out)


# Reductions that compute in the type of their out= tensor when no dtype is
# given, as native does: a float sum with an integer out adds integers.
_OUT_DTYPE = {"aten.sum.IntList_out", "aten.sum.out", "aten.nansum.out", "aten.prod.int_out", "aten.prod.out",
              "aten.cumsum.out", "aten.cumprod.out"}
_OUT_DTYPE_MEAN = {"aten.mean.out", "aten.mean.dtype_out"}  # the same, but not from or in an integer type

# out= operators that native lets write a result into a narrower type.
_CASTS_ANY = {
    "aten.all.out", "aten.all.dims_out", "aten.all.all_out", "aten.any.out", "aten.any.dims_out", "aten.any.all_out",
    "aten.logsumexp.out", "aten.special_logsumexp.out", "aten.chain_matmul.out", "aten._fft_r2c.out",
    "aten._fft_c2c.out", "aten._fft_c2r.out", "aten.log_sigmoid_forward.output", "aten.rrelu_with_noise_backward.out",
    "aten.bernoulli.out", "aten._compute_linear_combination.out", "aten._logcumsumexp.out",
    "aten.multilabel_margin_loss.out",
}

_TYPE_NAMES = {
    torch.bool: "Bool", torch.uint8: "Byte", torch.int8: "Char", torch.int16: "Short", torch.int32: "Int",
    torch.int64: "Long", torch.float16: "Half", torch.bfloat16: "BFloat16", torch.float32: "Float",
    torch.float64: "Double", torch.complex32: "ComplexHalf", torch.complex64: "ComplexFloat",
    torch.complex128: "ComplexDouble",
}


# out= operators that draw random numbers, where PyTorch has no tag for it.
_DRAWS = frozenset({"aten.multinomial.out", "aten.normal.Tensor_float_out", "aten.normal.float_Tensor_out",
                    "aten.normal.Tensor_Tensor_out"})


def _check_cast(func, result: torch.dtype, target: torch.dtype) -> None:
    """Refuse, as native does, to write an in-place or out= operator's result
    into a type of a lower category: i += 1.5 on an integer tensor (GH#421).
    The functional form that runs here knows no target, and the write casts."""
    name = _op_name(func)
    if target.is_complex and name in ("aten.abs_.default", "aten.absolute_.default", "aten._foreach_abs_.default"):
        raise RuntimeError("In-place abs is not supported for complex tensors.")
    if not torch.can_cast(result, target) and name not in _CASTS_ANY:
        raise RuntimeError(f"result type {_TYPE_NAMES.get(result, result)} can't be cast to the desired output type "
                           f"{_TYPE_NAMES.get(target, target)}")


def _mutating(sess, func, args, kwargs):
    name = _op_name(func)
    schema = func._schema
    vals = normalize(func, args, kwargs)
    if name.startswith("aten._fused_") and name.endswith(("_.default", "_.tensor_lr")):
        from . import optim

        return optim.fused(sess, func, vals)
    if name in ("aten._amp_foreach_non_finite_check_and_unscale_.default", "aten._amp_update_scale_.default"):
        from . import optim

        return optim.amp(sess, func, vals)
    sp = _SPECIAL_FUNCTIONAL.get(name)
    if sp is not None:
        fname, ffunc = sp
        mutated = [0]
        fvals = vals
    else:
        found = functional_of(func)
        if found is None:
            d = _decomp_table().get(func)
            if d is not None:
                return d(*args, **kwargs)
            raise UnsupportedOperatorError(f"{name}: no functional form is known for this in-place operator")
        ffunc, mutated = found
        out_pos = [i for i in mutated if schema.arguments[i].kwarg_only]
        fvals = [v for i, v in enumerate(vals) if i not in out_pos]
        fschema = ffunc._schema.arguments
        if len(fschema) > len(fvals) and out_pos:
            out_t = vals[out_pos[0]]
            fill = {"dtype": out_t.dtype, "layout": torch.strided, "device": out_t.device, "pin_memory": None,
                    "memory_format": None}
            fvals = fvals + [fill[a.name] for a in fschema[len(fvals):]]
        elif out_pos and fvals[-1] is None:
            if name in _OUT_DTYPE or name in _OUT_DTYPE_MEAN and all(
                    v.dtype.is_floating_point or v.dtype.is_complex for v in (vals[out_pos[0]], vals[0])):
                fvals[-1] = vals[out_pos[0]].dtype
        if len(out_pos) == 1 and (name in _DRAWS or torch.Tag.nondeterministic_seeded in func.tags):
            # Refuse before the draw is recorded: it would still run, and move
            # the generator on.
            src = next((v for v in fvals if isinstance(v, torch.Tensor)), None)
            if src is not None:
                _check_cast(func, torch.int64 if name == "aten.multinomial.out" else src.dtype, vals[out_pos[0]].dtype)
    targets = [vals[i] for i in mutated]
    # Run the functional op (records, decomposes, or falls back as usual).
    fargs, fkwargs = _rebind(ffunc, fvals)
    if any(isinstance(t, list) for t in targets):
        result = dispatch(sess, ffunc, fargs, fkwargs)
        flat_targets = [x for t in targets for x in (t if isinstance(t, list) else [t])]
        flat_results = _flat_tensors(result)
        for t, r in zip(flat_targets, flat_results, strict=True):
            _assign(sess, t, r, func)
        return None if schema.returns == [] else (targets[0] if len(targets) == 1 else tuple(targets))
    result = dispatch(sess, ffunc, fargs, fkwargs)
    results = _flat_tensors(result)
    if name == "aten.pow.Scalar_out" and vals[0] == 1:
        func = None  # native fills any type with ones
    elif len(targets) > 1:  # refuse before the first of several outputs is written
        for t, r in zip(targets, results):
            if r.dtype != t.dtype:
                _check_cast(func, r.dtype, t.dtype)
    for t, r in zip(targets, results):
        _assign(sess, t, r, func)
    if not schema.returns:
        return None
    if len(schema.returns) == 1:
        return targets[0]
    # e.g. sort.values(out=(values, indices)) returns the out tensors.
    return tuple(targets) if len(targets) == len(schema.returns) else result


def _rebind(func, vals):
    schema = func._schema
    args, kwargs = [], {}
    for a, v in zip(schema.arguments, vals, strict=True):
        if a.kwarg_only:
            kwargs[a.name] = v
        else:
            args.append(v)
    return tuple(args), kwargs


def _assign(sess, target, result, op=None) -> None:
    """target ← result, where result is a RemoteTensor or CPU tensor (op: see write)."""
    if isinstance(target, RemoteTensor):
        if isinstance(result, RemoteTensor):
            write(target, value_of(result), result._rf_meta, op)
        else:
            write(target, sess.cpu_value(result), _to_meta(result), op)
    elif isinstance(target, torch.Tensor):
        if op is not None and result.dtype != target.dtype:
            _check_cast(op, result.dtype, target.dtype)
        with torch._C._DisableTorchDispatch():
            target.copy_(result.cpu() if isinstance(result, RemoteTensor) else result)


def _batch_norm_special(sess, func, args, kwargs):
    return _batch_norm(sess, func, normalize(func, args, kwargs))


def _batch_norm_with_update(sess, func, args, kwargs):
    """The newer batch norm entry point (GH#267): training mode, plus an
    empty uint8 reserve that only cuDNN fills."""
    inp, w, b, rm, rv, momentum, eps = normalize(func, args, kwargs)
    out = _batch_norm(sess, func, (inp, w, b, rm, rv, True, momentum, eps))
    return (*out, dispatch(sess, aten.new_empty.default, (inp, [0]), {"dtype": torch.uint8}))


def _batch_norm_eval(sess, vals):
    """Eval mode updates nothing, so it is a plain function."""
    f = aten.native_batch_norm.default
    if _placement_local(sess, f, vals, {}):
        return _run_locally(sess, f, vals, {}, keep_local=True)
    return _functional(sess, f, vals, {})


def _batch_norm(sess, func, vals):
    # (input, weight, bias, running_mean, running_var, training, momentum, eps)
    inp, w, b, rm, rv, training, momentum, eps = vals
    if rm is None or rv is None:
        f = aten._native_batch_norm_legit.no_stats
        return dispatch(sess, f, (inp, w, b, training, momentum, eps), {})
    if not training:
        return _batch_norm_eval(sess, (inp, w, b, rm, rv, False, momentum, eps))
    f = aten._native_batch_norm_legit_functional.default
    out, mean, rstd, new_rm, new_rv = dispatch(sess, f, (inp, w, b, rm, rv, training, momentum, eps), {})
    _assign(sess, rm, new_rm)
    _assign(sess, rv, new_rv)
    return out, mean, rstd


# ---------------------------------------------------------------- data-dependent shapes (§9.3, ADR-012)


def _dds(sess, func, args, kwargs):
    name = _op_name(func)
    if name == "aten.nonzero.default":
        (x,) = normalize(func, args, kwargs)
        cnt = dispatch(sess, _native("nonzero_count"), (x,), {})
        n = int(sess.fetch_scalar(value_of(cnt)))
        return dispatch(sess, aten.nonzero_static.default, (x,), {"size": n, "fill_value": -1})
    if name == "aten.bincount.default" and sess.op_enabled("reflop.bincount_size.default") \
            and sess.op_enabled("reflop.bincount_static.default"):
        x, w, minlength = normalize(func, args, kwargs)
        n = minlength
        if x.numel() > 0:
            cnt = dispatch(sess, _native("bincount_size"), (x, minlength), {})
            n = int(sess.fetch_scalar(value_of(cnt)))
        return dispatch(sess, _native("bincount_static"), (x, w, n), {})
    return _fallback(sess, func, args, kwargs)


def _native(name):
    from . import natives

    return natives.op(name)


# ---------------------------------------------------------------- specials


def _local_scalar(sess, func, args, kwargs):
    (t,) = args
    return sess.fetch_scalar(value_of(t))


def _move_raw(x, target, dtype):
    src = x._rf_storage.session
    with _locked(src, target):
        cpu = src.fetch(value_of(x), x._rf_meta)
        return target.upload_tensor(cpu.to(dtype=dtype))


class _MoveSession(torch.autograd.Function):
    """Copy between server sessions through the client; gradients go back."""

    @staticmethod
    def forward(ctx, x, target, dtype):
        ctx.src, ctx.dst, ctx.src_dtype = x._rf_storage.session, target, x.dtype
        return _move_raw(x, target, dtype)

    @staticmethod
    def backward(ctx, g):
        if isinstance(g, RemoteTensor) and g._rf_storage.session is not ctx.src:
            g = _move_raw(g, ctx.src, ctx.src_dtype)
        _backward.enter(_backward.current_node(), ctx.src)
        return g, None, None


def _move_session(x, target, dtype):
    if x.requires_grad and torch.is_grad_enabled() and dtype.is_floating_point:
        return _MoveSession.apply(x, target, dtype)
    with torch.no_grad():
        return _move_raw(x, target, dtype)


def _to_copy(sess, func, args, kwargs):
    vals = normalize(func, args, kwargs)
    src, dtype, layout, device, pin, non_blocking, mf = vals
    if device is not None and torch.device(device).type != "reflop":
        if not isinstance(src, RemoteTensor):  # pragma: no cover
            return func(*args, **kwargs)
        cpu = sess.fetch(value_of(src), src._rf_meta)
        return cpu.to(dtype=dtype or cpu.dtype, device=device,
                      memory_format=mf or torch.preserve_format)
    if not isinstance(src, RemoteTensor):
        t = src.to(dtype=dtype or src.dtype)
        return _session_for(device).upload_tensor(t, source=src)
    target = _copy_target(src._rf_storage.session, device)
    if target is not None:
        return _move_raw(src, target, dtype or src.dtype)
    return _functional(sess, func, args, kwargs)


def _copy_target(sess, device):
    """The other session that _to_copy on a tensor in sess moves to, or None.
    reflop:0 is what C++ reports for every session (autograd's ToCopyBackward
    passes it), so it means "stay"; RemoteTensor.to handles explicit moves
    between sessions. Inside an op, other indexes name the op's own session
    too (_session_for), which placement("remote-cpu") maps to its CPU
    session."""
    if device is None or torch.device(device).type != "reflop" or _target_index(device) == 0:
        return None
    from . import _placement

    target = _cpu_session(sess) if _placement.mode() == "remote-cpu" else sess
    return target if target is not sess else None


def _copy_(sess, func, args, kwargs):
    vals = normalize(func, args, kwargs)
    dst, src, _non_blocking = vals
    if not isinstance(dst, RemoteTensor):
        with torch._C._DisableTorchDispatch():
            dst.copy_(sess.fetch(value_of(src), src._rf_meta))
        return dst
    st = dst._rf_storage
    if not isinstance(src, RemoteTensor):
        _upload_target(dst, src)
        if (st.value is None and not dst._rf_chain and tuple(src.shape) == tuple(dst.shape)
                and src.dtype == dst.dtype and src.dim() > 0 and same_layout(st.meta, contiguous_meta(st.meta))):
            st.set(sess.upload_value(src, source=src))
            st.handle = st.value.handle
            return dst
        write(dst, sess.cpu_value(src), _to_meta(src))
        return dst
    write(dst, value_of(src), src._rf_meta)
    return dst


def _foreach_copy_(sess, func, args, kwargs):
    """aten._foreach_copy_ (Rprop's foreach step, ASGD's capturable one) is
    not in the opset: one copy_ per pair, each on copy_'s own path. Without
    this it ran on the client CPU, or failed where local fallback is off."""
    dsts, srcs, non_blocking = normalize(func, args, kwargs)
    if len(dsts) != len(srcs):
        raise RuntimeError(f"Tensor lists must have the same number of tensors, got {len(dsts)} and {len(srcs)}")
    for dst, src in zip(dsts, srcs):
        if isinstance(dst, RemoteTensor) or isinstance(src, RemoteTensor):
            _copy_(sess, aten.copy_.default, (dst, src, non_blocking), {})
        else:
            with torch._C._DisableTorchDispatch():
                dst.copy_(src, non_blocking)


def _upload_target(dst, src) -> None:
    """cpu_tensor.to(dev) runs C++ _to_copy: empty_strided with the source's
    strides, then copy_. The upload is contiguous instead (ADR-087), so the
    new tensor's strides are made contiguous before the copy. A user's own
    copy_ into an empty_strided tensor comes through __torch_function__
    (_active.called) and keeps the layout it asked for, and so does
    to(dev, memory_format=...), which allocates with empty.memory_format."""
    st = dst._rf_storage
    if (not st.by_empty_strided or getattr(_active, "called", False) or st.value is not None or dst._rf_chain
            or dst._rf_meta is not st.meta or tuple(src.shape) != tuple(dst.shape)
            or same_layout(st.meta, contiguous_meta(st.meta))):
        return
    meta = contiguous_meta(st.meta)
    st.meta = dst._rf_meta = meta
    with torch._C._DisableTorchDispatch():
        torch.Tensor.as_strided_(dst, meta.shape, meta.stride())


def _fill_(sess, func, args, kwargs):
    vals = normalize(func, args, kwargs)
    dst, value = vals[0], vals[1]
    st = dst._rf_storage
    if isinstance(value, torch.Tensor):
        value = value.item() if not isinstance(value, RemoteTensor) else value
    if st.value is None and not dst._rf_chain and not isinstance(value, torch.Tensor):
        st.set(filled_value(sess, st.meta, value))
        return dst
    if isinstance(value, RemoteTensor):
        res = dispatch(sess, aten.expand.default, (value, list(dst.shape)), {})
        write(dst, value_of(res), res._rf_meta)
        return dst
    res = dispatch(sess, aten.fill.Scalar, (dst, value), {})
    write(dst, value_of(res), res._rf_meta)
    return dst


# The integers a floating-point dtype holds exactly: up to 2**digits.
_FLOAT_DIGITS = {torch.float16: 11, torch.bfloat16: 8, torch.float32: 24, torch.float64: 53}


def _random_(sess, func, args, kwargs):
    """random_(from, to) → randint.low on the session generator, or
    randint.low_generator on the one given (functional)."""
    vals = normalize(func, args, kwargs)
    dst = vals[0]
    name = _op_name(func)
    gen = vals[-1]  # every random_ overload ends with its generator
    if gen is not None and name == "aten.random_.default":
        # Natively a kernel of its own, which reFLOP does not have: it would
        # not draw the generator's numbers.
        raise UnsupportedOperatorError("aten.random_.default (random_() without bounds) cannot take a generator on "
                                       "the reflop device: give the bounds (random_(0, n)) or use torch.randint")
    if name == "aten.random_.from":
        lo, hi = vals[1], vals[2]
    elif name == "aten.random_.to":
        lo, hi = 0, vals[1]
    else:
        lo = 0
        hi = (1 << 63) - 1 if dst.dtype == torch.int64 else (
            2 if dst.dtype == torch.bool else int(torch.iinfo(dst.dtype).max) + 1
            if not dst.dtype.is_floating_point else (1 << _FLOAT_DIGITS.get(dst.dtype, 24)) + 1)
    if hi is None:
        # Natively up to the largest value the dtype holds exactly, inclusive.
        if dst.dtype == torch.bool:
            hi = 2
        elif dst.dtype == torch.int64:
            # randint cannot reach 2**63 - 1 inclusive.
            if gen is not None:
                raise UnsupportedOperatorError("random_(low, None) on an int64 tensor cannot take a generator on the "
                                               "reflop device: give the upper bound")
            hi = (1 << 63) - 1
        elif dst.dtype.is_floating_point:
            hi = (1 << _FLOAT_DIGITS.get(dst.dtype, 24)) + 1
        else:
            hi = int(torch.iinfo(dst.dtype).max) + 1
    # Refused before the draw is recorded (it would advance the generator),
    # by the check write() uses, which also settles PyTorch's "too hard".
    _refuse_overlap(dst._rf_meta)
    # Natively the draws fill the destination in its memory order (dims by
    # stride, as PyTorch's TensorIterator walks them): draw in that order,
    # then give the result the destination's logical layout.
    perm = None if dst.is_contiguous() else sorted(range(dst.dim()), key=lambda d: -dst.stride(d))
    shape = list(dst.shape) if perm is None else [dst.shape[d] for d in perm]
    if gen is not None:
        # randint.low_generator draws as random_ does natively with it (ADR-171);
        # a generator of another device is refused as PyTorch refuses it.
        r = dispatch(sess, aten.randint.low_generator, (lo, hi, shape),
                     {"generator": gen, "dtype": dst.dtype, "device": dst.device})
    else:
        r = dispatch(sess, aten.randint.low, (lo, hi, shape), {"dtype": dst.dtype, "device": dst.device})
    if perm is not None:
        r = r.permute(sorted(range(len(perm)), key=perm.__getitem__))
    write(dst, value_of(r), r._rf_meta)
    return dst


def _zero_(sess, func, args, kwargs):
    return _fill_(sess, aten.fill_.Scalar, (args[0], 0), {})


def _equal(sess, func, args, kwargs):
    a, b = args[0], args[1]
    if tuple(a.shape) != tuple(b.shape):
        return False
    r = dispatch(sess, aten.all.default, (dispatch(sess, aten.eq.Tensor, (a, b), {}),), {})
    return bool(sess.fetch_scalar(value_of(r)))


def _is_nonzero(sess, func, args, kwargs):
    return bool(sess.fetch_scalar(value_of(args[0])))


def _is_same_size(sess, func, args, kwargs):
    return tuple(args[0].shape) == tuple(args[1].shape)


def _linalg_check_errors(sess, func, args, kwargs):
    """torch.linalg.inv, solve, cholesky, ... run the _ex kernel and then this
    check, which raises PyTorch's error for a nonzero `info`. It is not in the
    opset: fetch `info` (one sync, as PyTorch does on CUDA) and run the check
    on the client (#15)."""
    info, api_name, is_matrix = normalize(func, args, kwargs)
    if isinstance(info, RemoteTensor):
        info = sess.fetch(value_of(info), info._rf_meta)
    with torch._C._DisableTorchDispatch():
        return func(info, api_name, is_matrix=is_matrix)


def _refuse(msg):
    def f(sess, func, args, kwargs):
        raise UnsupportedOperatorError(f"{func}: {msg}")
    return f


def _index_tensor(sess, func, args, kwargs):
    self_, indices = normalize(func, args, kwargs)
    if any(isinstance(i, torch.Tensor) and i.dtype == torch.bool for i in indices if i is not None):
        indices = _expand_bool_indices(sess, indices)
        args = (self_, indices)
    return _functional(sess, func, args, {})


def _index_put(sess, func, args, kwargs):
    vals = normalize(func, args, kwargs)
    if any(isinstance(i, torch.Tensor) and i.dtype == torch.bool for i in vals[1] if i is not None):
        vals[1] = _expand_bool_indices(sess, vals[1])
    a, kw = _rebind(func, vals)
    if name_is_mutating(func):
        return _mutating(sess, func, a, kw)
    return _functional(sess, func, a, kw)


def name_is_mutating(func) -> bool:
    return any(x.alias_info is not None and x.alias_info.is_write for x in func._schema.arguments)


def _expand_bool_indices(sess, indices):
    """Boolean masks have a data-dependent number of selected elements:
    count on the server, then use a static-size nonzero (two-phase)."""
    out = []
    for i in indices:
        if isinstance(i, torch.Tensor) and i.dtype in (torch.bool, torch.uint8):
            if not isinstance(i, RemoteTensor):
                i = sess.upload_tensor(i.to(torch.bool))
            nz = dispatch(sess, aten.nonzero.default, (i,), {})
            out.extend(dispatch(sess, aten.unbind.int, (nz, 1), {}))
        else:
            out.append(i)
    return out


def _masked_select(sess, func, args, kwargs):
    self_, mask = normalize(func, args, kwargs)
    shape = torch.broadcast_shapes(self_.shape, mask.shape)
    if not shape:  # 0-dim: an index needs a dim to select from (GH#267)
        self_ = dispatch(sess, aten.view.default, (self_, [1]), {})
        mask = dispatch(sess, aten.view.default, (mask, [1]), {})
        shape = (1,)
    s = dispatch(sess, aten.expand.default, (self_, list(shape)), {}) if tuple(self_.shape) != shape else self_
    m = dispatch(sess, aten.expand.default, (mask, list(shape)), {}) if tuple(mask.shape) != shape else mask
    return _index_tensor(sess, aten.index.Tensor, (s, [m]), {})


def _lengths(x, what: str) -> list[int]:
    if isinstance(x, (list, tuple)):
        return [int(v) for v in x]
    if x.is_floating_point() or x.is_complex() or x.dtype == torch.bool:
        raise RuntimeError(f"ctc_loss: {what} must be integral")
    if isinstance(x, RemoteTensor):
        x = x._rf_storage.session.fetch(value_of(x), x._rf_meta)
    return x.reshape(-1).to(torch.int64).tolist()


def _ctc_loss_tensor(sess, func, args, kwargs):
    """_ctc_loss with tensor lengths. Its output shape depends on the lengths'
    values, so PyTorch has no meta kernel for it. Use the int[] overload, as
    PyTorch's own kernels do: lengths on the reflop device cost one fetch."""
    lp, tg, il, tl, blank, zero_infinity = normalize(func, args, kwargs)
    return dispatch(sess, aten._ctc_loss.default,
                    (lp, tg, _lengths(il, "input_lengths"), _lengths(tl, "target_lengths"), blank, zero_infinity), {})


def _ctc_loss_backward_tensor(sess, func, args, kwargs):
    grad, lp, tg, il, tl, nll, log_alpha, blank, zero_infinity = normalize(func, args, kwargs)
    return dispatch(sess, aten._ctc_loss_backward.default,
                    (grad, lp, tg, _lengths(il, "input_lengths"), _lengths(tl, "target_lengths"), nll, log_alpha,
                     blank, zero_infinity), {})


# What x << y, x >> y and their in-place forms run instead: the same kernels,
# but the shift operators' meta kernels refuse a bool operand that these take
# (GH#417), and the in-place ones have no functional form under their own name.
_SHIFTS = {
    "aten.__lshift__.Tensor": aten.bitwise_left_shift.Tensor,
    "aten.__lshift__.Scalar": aten.bitwise_left_shift.Tensor_Scalar,
    "aten.__rshift__.Tensor": aten.bitwise_right_shift.Tensor,
    "aten.__rshift__.Scalar": aten.bitwise_right_shift.Tensor_Scalar,
    "aten.__ilshift__.Tensor": aten.bitwise_left_shift_.Tensor,
    "aten.__ilshift__.Scalar": aten.bitwise_left_shift_.Tensor_Scalar,
    "aten.__irshift__.Tensor": aten.bitwise_right_shift_.Tensor,
    "aten.__irshift__.Scalar": aten.bitwise_right_shift_.Tensor_Scalar,
}


def _shift(sess, func, args, kwargs):
    x, by = normalize(func, args, kwargs)
    dt = torch.result_type(x, by)
    if dt == torch.bool or dt.is_floating_point or dt.is_complex:
        # Here, as native does, and not when the trace is sent.
        raise NotImplementedError(f"{func._schema.name[6:]} is not implemented for {dt}")
    if x.dtype == torch.bool and func._schema.is_mutable:
        raise RuntimeError(f"result type {dt} can't be cast to the desired output type {x.dtype}")
    return dispatch(sess, _SHIFTS[_op_name(func)], (x, by), {})


_SPECIALS = {
    **{name: _batch_norm_special for name in _BATCH_NORM},
    **{name: _shift for name in _SHIFTS},
    "aten._batch_norm_with_update.default": _batch_norm_with_update,
    "aten._ctc_loss.Tensor": _ctc_loss_tensor,
    "aten._ctc_loss_backward.Tensor": _ctc_loss_backward_tensor,
    "aten._local_scalar_dense.default": _local_scalar,
    "aten._to_copy.default": _to_copy,
    "aten.copy_.default": _copy_,
    "aten._foreach_copy_.default": _foreach_copy_,
    "aten.fill_.Scalar": _fill_,
    "aten.fill_.Tensor": _fill_,
    "aten.zero_.default": _zero_,
    "aten.random_.from": _random_,
    "aten.random_.to": _random_,
    "aten.random_.default": _random_,
    "aten.equal.default": _equal,
    "aten.is_nonzero.default": _is_nonzero,
    "aten.is_same_size.default": _is_same_size,
    "aten._linalg_check_errors.default": _linalg_check_errors,
    "aten.index.Tensor": _index_tensor,
    "aten.index_put.default": _index_put,
    "aten.index_put_.default": _index_put,
    "aten._unsafe_index.Tensor": _index_tensor,
    "aten.masked_select.default": _masked_select,
    "aten.set_.source_Tensor": _refuse("rebinding a reflop tensor's storage is not supported"),
    "aten.set_.source_Storage": _refuse("rebinding a reflop tensor's storage is not supported"),
    "aten.set_.source_Storage_storage_offset": _refuse("rebinding a reflop tensor's storage is not supported"),
    "aten.resize_.default": _refuse("resizing a reflop tensor in place is not supported (BANNED)"),
    "aten.resize_as_.default": _refuse("resizing a reflop tensor in place is not supported (BANNED)"),
    "aten.record_stream.default": lambda sess, func, args, kwargs: None,
}


# ---------------------------------------------------------------- factory kernels


def _target_index(device) -> int:
    d = torch.device(device) if not isinstance(device, torch.device) else device
    return d.index or 0


_active = threading.local()


def _session_for(device):
    from . import _placement, session

    # Inside an op's decomposition every new tensor belongs to the session
    # being dispatched (tensors all report reflop:0, see RemoteTensor.__new__).
    target = getattr(_active, "sess", None)
    if target is None:
        if isinstance(device, (str, int)):
            device = torch.device(device) if isinstance(device, str) else torch.device("reflop", device)
        idx = device.index if isinstance(device, torch.device) and device.index is not None else 0
        # A backward formula that creates a tensor runs on PyTorch's autograd
        # thread outside any op, and C++ names every session reflop:0: use
        # the session of the backward call's root
        # (ADR-053), or the one its part of the graph is in (ADR-197).
        if idx == 0:
            target = _backward.source()
    if target is None:
        try:
            target = session.by_index(idx)
        except KeyError:
            if idx != 0 or not session.has_default():
                raise RuntimeError(f"no reflop session for device reflop:{idx}; call reflop.device({idx}) first") from None
            named = isinstance(device, torch.device) and device.index is not None
            if named and len(session.opened()) > 1:
                # 0 is also what C++ makes of a plain "reflop" in .to() and
                # torch.tensor(), and what it calls every session. With one
                # session open there is nothing to mix up; with several, a
                # guess could send the data to another Owner (ADR-197).
                raise RuntimeError("no reflop session for device reflop:0, and several others are open: name one of "
                                   f"{', '.join(session.opened())} (.to() and torch.tensor() cannot tell a plain "
                                   "'reflop' from 'reflop:0'), or call reflop.device(0) first") from None
            target = session.current()
    return _cpu_session(target) if _placement.mode() == "remote-cpu" else target


def _cpu_session(target):
    """The CPU session for the selected device's Owner and Guest identity."""
    from . import session
    from ._pb import graph_pb2 as gpb
    from .api import _open_session
    from .client import RemoteConnection
    from .connection import LocalConnection

    if target.gdevice.kind == gpb.DEVICE_CPU:
        return target
    conn = target.conn
    local = isinstance(conn, LocalConnection)
    for s in list(session._sessions.values()):
        if s.gdevice.kind != gpb.DEVICE_CPU or s.conn.closed:
            continue
        if local and isinstance(s.conn, LocalConnection):
            return s
        if isinstance(conn, RemoteConnection) and conn.same_identity(s.conn):
            return s
    if local:
        peer = LocalConnection("cpu")
    elif isinstance(conn, RemoteConnection):
        peer = conn.cpu_peer()
    else:
        raise ReflopError("cannot open a CPU session for the selected connection")
    return _open_session(peer, None, make_default=False)


def _new_empty(size, dtype, stride=None, device=None):
    sess = _session_for(device)
    with torch._C._DisableTorchDispatch():
        if stride is None:
            meta = torch.empty(size, dtype=dtype or torch.get_default_dtype(), device="meta")
        else:
            meta = torch.empty_strided(size, stride, dtype=dtype or torch.get_default_dtype(), device="meta")
    return RemoteTensor(meta, Storage(sess, meta, None))


@_backward_safe(lambda size, dtype=None, *a, **k: torch.empty(size, dtype=dtype or torch.get_default_dtype(),
                                                               device="meta"))
def _empty_memory_format(size, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None):
    t = _new_empty(size, dtype, device=device)
    if memory_format not in (None, torch.contiguous_format, torch.preserve_format):
        with torch._C._DisableTorchDispatch():
            meta = torch.empty(size, dtype=t.dtype, device="meta", memory_format=memory_format)
        return RemoteTensor(meta, Storage(t._rf_storage.session, meta, None))
    return t


@_backward_safe(lambda size, stride, dtype=None, *a, **k: torch.empty_strided(
    size, stride, dtype=dtype or torch.get_default_dtype(), device="meta"))
def _empty_strided(size, stride, dtype=None, layout=None, device=None, pin_memory=None):
    t = _new_empty(size, dtype, stride, device=device)
    t._rf_storage.by_empty_strided = True
    return t


# Factory ops get direct kernels: their composite forms allocate an empty
# tensor and resize it through out=, which a remote tensor cannot do.
FACTORIES = [
    "arange.default", "arange.start", "arange.start_step", "linspace.default", "logspace.default", "eye.default",
    "eye.m", "full.default", "zeros.default", "ones.default", "rand.default", "randn.default", "randint.default",
    "randint.low", "randperm.default", "scalar_tensor.default",
]


def _factory_kernel(op):
    name = str(op)

    @_backward_safe(lambda *args, **kwargs: op(*args, **dict(kwargs, device=torch.device("meta"))))
    def kernel(*args, **kwargs):
        sess = _session_for(kwargs.get("device"))
        if name not in sess.enabled:
            raise UnsupportedOperatorError(f"{name} is not enabled on this server")
        meta_kw = dict(kwargs, device=torch.device("meta"))
        with torch._C._DisableTorchDispatch():
            meta = op(*args, **meta_kw)
        vals = normalize(op, args, kwargs)
        with sess.lock:
            out = sess.record_values(name, op, vals, [meta])[0]
            return RemoteTensor(meta, Storage(sess, meta, out))
    return kernel


def _copy_from(src, dst, non_blocking=False):
    # Reached when C++ copies with Python dispatch excluded (torch.tensor(...,
    # device=reflop) builds on CPU and copies into an empty remote tensor).
    target = dst if isinstance(dst, RemoteTensor) else src
    sess = target._rf_storage.session
    try:
        with sess.lock:
            _copy_(sess, aten.copy_.default, (dst, src), {})
    except Exception as e:
        if not _backward.in_backward() or not isinstance(dst, RemoteTensor):
            raise
        _backward.keep(sess, e)  # see _failed_in_backward
        dst._rf_storage.poison = e
    return dst


_lib = None


def register_backend_kernels() -> None:
    """Allocation on the reflop device returns lazy, logically-zero tensors
    (UNINIT ops are zero-filled, invariant I13)."""
    global _lib
    if _lib is not None:
        return
    _lib = torch.library.Library("aten", "IMPL")
    _lib.impl("empty.memory_format", _empty_memory_format, "PrivateUse1")
    _lib.impl("empty_strided", _empty_strided, "PrivateUse1")
    _lib.impl("_copy_from", _copy_from, "PrivateUse1")
    for qual in FACTORIES:
        base, ov = qual.split(".")
        pkt = getattr(aten, base, None)
        if pkt is None or ov not in pkt.overloads():
            continue
        _lib.impl(base if ov == "default" else qual, _factory_kernel(getattr(pkt, ov)), "PrivateUse1")


__all__ = ["RemoteTensor", "Storage", "dispatch", "value_of", "write", "is_remote", "run_meta"]
