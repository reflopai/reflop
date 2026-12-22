# SPDX-License-Identifier: Apache-2.0
"""torch.cuda.green_contexts under reflop run (ADR-170).

A GreenContext is a real CUDA green context of the session's worker,
limited to the SMs its partition names. Ops a thread records while one of
its streams is current carry the context's number (Tags.contexts, sent as
W7c sends sites and pools), and the worker runs them on that context's
stream. They still run in the order the program submitted them, as every
stream's work does under reflop run (ADR-160): a context limits the SMs
an op may use, it never makes ops overlap.

An SMPartition is a description: the steps from the whole device to its
SMs (a split by count, a split into groups, a context's own resource). The
worker computes it when asked, and the Guest keeps the steps.

None of this needs an Owner allowance (W7d decisions 1 and 2, 2026-12-17):
a context limits only the session's own work. A workqueue scope of
"balanced" makes the context's work share hardware queues with other
balanced contexts on the GPU, as it does natively.
"""

from __future__ import annotations

import inspect
import itertools
import threading
import warnings
import weakref
from collections.abc import Sequence
from functools import wraps
from operator import index

import torch

from . import _session_state as state
from . import _shim_streams as streams
from ._pb import compute_pb2 as cpb
from ._pb import graph_pb2 as gpb
from .errors import ReflopError, ReflopRemoteError, SessionLostError, sanitize

S = cpb.SessionRuntime
CAPABILITY = "session_green_contexts"
VERSION = state.OWNER_ALLOW_VERSION  # the first reflopd with these calls
GREEN = streams.GREEN  # stream ids GREEN + context * SLOTS + slot are green contexts' streams
SLOTS = 64
POOL = 32  # streams a context hands out in turn (PyTorch's _STREAMS_PER_GREEN_CONTEXT_POOL)
DEFAULT_SLOT = 0  # the stream set_context makes current; Stream() hands out slots 1..POOL
RELEASE_MAX = 4096  # contexts one release names (the worker's GUEST_CONTEXTS_MAX)
_SCOPES = {"device_ctx": cpb.GreenContextSpec.WORKQUEUE_DEVICE_CTX, "balanced": cpb.GreenContextSpec.WORKQUEUE_BALANCED}
_STEP = cpb.SmStep
_DEPRECATION = ("`GreenContext.set_context` and `GreenContext.pop_context` are deprecated. Please create a stream "
                "with `GreenContext.Stream()` and use `torch.cuda.stream(stream)` instead.")

_ids = itertools.count(1)
_live: weakref.WeakValueDictionary = weakref.WeakValueDictionary()  # number -> GreenContext
_active = 0  # threads whose current stream is a green context's, process-wide
_active_lock = threading.Lock()
_tls = threading.local()  # .stack: the thread's set_context stack
# The shim's session functions (configure).
_target_session = None
_open_session = None
_ordinal = None


class Green:
    """A session's green contexts."""

    def __init__(self) -> None:
        self.info: cpb.GreenInfo | None = None
        self.contexts: set = set()  # Guest numbers made on this session's worker
        self.dropped: list = []  # numbers to release on the worker
        self.releasing: set = set()  # sent for release, not confirmed yet


def _green(sess) -> Green:
    g = sess.green
    if g is None:
        g = sess.green = Green()
    return g


def holds(sess) -> bool:
    """Whether the session has green contexts made or to release (the frees
    hook, _shim_memory.update_hooks)."""
    g = sess.green
    return g is not None and bool(g.contexts or g.dropped or g.releasing)


def active() -> bool:
    """Whether some thread's current stream is a green context's: only then
    do recorded ops need a tag (_shim_memory.update_hooks)."""
    return _active > 0


# ---------------------------------------------------------------- requests


def _need(sess, api: str) -> None:
    if CAPABILITY not in sess.caps.capabilities:
        raise ReflopError(f"{api} needs reflopd {VERSION} or newer on the Owner")
    if sess.gdevice.kind != gpb.DEVICE_CUDA:
        raise ReflopError(f"{api} needs a CUDA device: the reFLOP session's device has none")


def _target(api: str):
    sess = _target_session()
    _need(sess, api)
    return sess


def _request(sess, op: int, **fields) -> cpb.SessionRuntimeReply:
    """A green-context request, answered. The contexts the program dropped
    are released first; no queued op needs to go before it."""
    state._confirm_guards(sess)
    with sess.lock:
        g = _green(sess)
        if g.dropped:
            release(sess)
        r = state._request(sess, op, flush=False, wait=True, **fields)
    if r.green_error:
        raise RuntimeError(sanitize(r.green_error))
    return r


def _info(sess) -> cpb.GreenInfo:
    g = _green(sess)
    if g.info is None:
        g.info = _request(sess, S.OP_GREEN_CONTEXT_INFO).green_info
    return g.info


def _ensure(info: cpb.GreenInfo, version: int, message: str) -> None:
    """PyTorch's checks of the CUDA driver and cuda.bindings, against the
    Owner's worker: its message when they are older than version."""
    if info.version < version:
        raise RuntimeError(message)


def _supported(api: str):
    sess = _target(api)
    info = _info(sess)
    if info.version < 12080:
        raise RuntimeError("Green Context requires CUDA driver and cuda.bindings 12.8+")
    return sess, info


def _device(device_id) -> int:
    _ordinal(device_id)
    return 0


def release(sess) -> None:
    """Release the contexts the program dropped. They stay the session's
    until the Owner confirms; one it refused goes back on the list. The
    caller holds the lock."""
    g = sess.green
    n = len(g.dropped)
    ids = g.dropped[:n]
    del g.dropped[:n]
    for k in range(0, len(ids), RELEASE_MAX):
        batch = ids[k:k + RELEASE_MAX]
        g.releasing.update(batch)
        try:
            fut = sess.conn.request(cpb.Envelope(session_runtime=S(op=S.OP_RELEASE_GREEN_CONTEXTS,
                                                                   released_green_contexts=batch)))
        except BaseException:
            g.releasing.difference_update(batch)
            g.dropped.extend(ids[k:])  # sent again later
            raise

        def done(f, batch=batch):
            g.releasing.difference_update(batch)
            if f.exception() is None:
                g.contexts.difference_update(batch)
            else:
                g.dropped.extend(batch)  # appends only: safe from the reader thread

        fut.add_done_callback(done)
        sess._track(fut, "free")


def _dropped(sess_ref, n: int) -> None:
    sess = sess_ref()
    g = sess.green if sess is not None else None
    if g is not None and n in g.contexts:
        g.dropped.append(n)


def reapply(sess) -> None:
    """A new worker took over the session: make the live contexts there
    again, oldest first (a context's SMs can name an older one's), and wait
    for each: a tag must not reach the worker before its context. A context
    the new worker refuses (a GPU with fewer SMs, an older driver) is left
    out with a warning, and the ops on its streams run on every SM."""
    g = sess.green
    if g is None or CAPABILITY not in sess.caps.capabilities or sess.gdevice.kind != gpb.DEVICE_CUDA:
        return
    g.info = None
    g.contexts.clear()
    g.dropped.clear()
    g.releasing.clear()
    refusals = []
    for n in sorted(_live.keys()):
        ctx = _live.get(n)
        if ctx is None or ctx._sess() is not sess:
            continue
        try:
            r = state._request(sess, S.OP_CREATE_GREEN_CONTEXT, flush=False, wait=True, green_context=ctx._spec)
            refused = r.green_error and (sanitize(r.green_error) or "it gave no reason")
        except SessionLostError:
            raise  # the new worker is gone: recover() says so, not a warning per context
        except ReflopRemoteError as e:
            refused = str(e)  # the worker refused the spec
        if refused:
            refusals.append((n, refused))
            continue
        # Only once the worker made it: an interrupted loop leaves the rest
        # untagged, never tagged with a context the worker does not have.
        g.contexts.add(n)
        if r.sm_partitions:
            ctx._sm = r.sm_partitions[0]  # the new GPU's count
    # After every context: warnings as errors must not leave the rest unmade.
    for n, refused in refusals:
        warnings.warn(f"reFLOP: the new worker could not make green context {n} again ({refused}); the ops "
                      "on its streams run on every SM", RuntimeWarning, stacklevel=2)


# ---------------------------------------------------------------- tags


def current(sess) -> tuple:
    """(number, context) of the green context whose stream the current
    thread has made current, or (0, None). A trace keeps the context, so it
    is not released on the Owner before its work."""
    sid = streams._current_id()
    if sid < GREEN:
        return 0, None
    ctx = _live.get((sid - GREEN) // SLOTS)
    if ctx is None or ctx._sess() is not sess or ctx._id not in sess.green.contexts:
        return 0, None  # not this session's, or refused by a worker that took over (reapply)
    return ctx._id, ctx


def owner(sid: int):
    """The live context whose stream has id sid, or None
    (_shim_streams.green_owner: a stream rebuilt from its id keeps it)."""
    return _live.get((sid - GREEN) // SLOTS) if sid >= GREEN else None


def switched(old: int, new: int) -> None:
    """A thread's current stream changed, to or from a green context's
    (_shim_streams.on_green). The thread keeps that context alive while its
    stream is current, as a native thread keeps using the stream."""
    global _active
    _tls.current = owner(new)
    d = (new >= GREEN) - (old >= GREEN)
    if d:
        with _active_lock:
            _active += d
    sess = _open_session() if _open_session is not None else None
    if sess is not None:
        from ._shim_memory import update_hooks

        update_hooks(sess)


def _stream(n: int, slot: int):
    return torch.cuda.Stream(stream_id=GREEN + n * SLOTS + slot, device_index=0, device_type=streams.CUDA)


# ---------------------------------------------------------------- partitions


class _Resource:
    """An SM resource of the session's worker: its steps from the device and
    what CUDA reported for it."""

    def __init__(self, steps: tuple, info: cpb.SmPartitionInfo) -> None:
        self.steps = steps
        self.info = info


def _steps(steps) -> list:
    return [s for s in steps]


class SMPartition:
    r"""An SM resource of the reFLOP device's worker, with its device and
    allocation metadata (ADR-170)."""

    def __init__(self, _resource, _device_id, _owner=None) -> None:
        self._resource = _resource
        self._device_id = _device_id
        self._owner = _owner

    @classmethod
    def from_device(cls, device_id=None):
        r"""Return the full device SM resource."""
        sess, info = _supported("torch.cuda.green_contexts.SMPartition.from_device")
        return cls(_Resource((), info.device), _device(device_id))

    @property
    def device_id(self) -> int:
        return self._device_id

    @property
    def sm_count(self) -> int:
        return self._resource.info.sm_count

    @property
    def coscheduled_sm_count(self) -> int:
        return self._resource.info.coscheduled_sm_count

    @property
    def locality_domain_id(self):
        sess = _target("torch.cuda.green_contexts.SMPartition.locality_domain_id")
        _ensure(_info(sess), 13040, "Locality domains require CUDA driver and cuda.bindings 13.4+")
        info = self._resource.info
        return info.locality_domain_id if info.HasField("locality_domain_id") else None

    def split(self, *, num_sms=0, coscheduled_sm_count=0, preferred_coscheduled_sm_count=0, backfill=False,
              locality_domain_ids=None):
        sess = _target("torch.cuda.green_contexts.SMPartition.split")
        info = _info(sess)
        _ensure(info, 13010, "SM splitting requires CUDA driver and cuda.bindings 13.1+")
        options = {"num_sms": num_sms, "coscheduled_sm_count": coscheduled_sm_count,
                   "preferred_coscheduled_sm_count": preferred_coscheduled_sm_count, "backfill": backfill,
                   "locality_domain_ids": locality_domain_ids}
        seqs = {name: tuple(v) for name, v in options.items()
                if isinstance(v, Sequence) and not isinstance(v, (str, bytes))}
        lengths = {len(v) for v in seqs.values()}
        if len(lengths) > 1:
            raise ValueError("All sequence options must have the same length")
        count = lengths.pop() if lengths else 1
        if count == 0:
            raise ValueError("A split must contain at least one group")
        values = {name: seqs[name] if name in seqs else (v,) * count for name, v in options.items()}
        for domain in values["locality_domain_ids"]:
            if domain is None:
                continue
            if not isinstance(domain, int) or isinstance(domain, bool) or domain < 0:
                raise ValueError("locality_domain_ids entries must be nonnegative integers or None")
            _ensure(info, 13040, "Locality domains require CUDA driver and cuda.bindings 13.4+")
            if domain >= info.locality_domains:
                raise ValueError(f"locality_domain_ids contains {domain}, but valid IDs for device "
                                 f"{self.device_id} are 0 through {info.locality_domains - 1}")
        for name in ("num_sms", "coscheduled_sm_count", "preferred_coscheduled_sm_count"):
            for v in values[name]:
                if not isinstance(v, int) or isinstance(v, bool) or v < 0:
                    raise ValueError(f"{name} entries must be nonnegative integers, got {v!r}")
                if v >= 1 << 32:
                    raise OverflowError(f"{name} entries must fit an unsigned 32-bit integer, got {v!r}")
        if any(not isinstance(v, bool) for v in values["backfill"]):
            raise ValueError("backfill entries must be bool values")
        groups = []
        for i in range(count):
            n, fill = values["num_sms"][i], values["backfill"][i]
            if n == 0 and fill and i < count - 1:
                raise ValueError(f"Split group {i} has num_sms=0 and backfill=True, which consumes all remaining "
                                 "SMs. Only the last group may use this combination; move it last or specify a "
                                 "positive num_sms.")
            g = cpb.SmGroup(num_sms=n, coscheduled_sm_count=values["coscheduled_sm_count"][i],
                            preferred_coscheduled_sm_count=values["preferred_coscheduled_sm_count"][i], backfill=fill)
            if values["locality_domain_ids"][i] is not None:
                g.locality_domain_id = values["locality_domain_ids"][i]
            groups.append(g)
        base = self._resource.steps
        step = _STEP(kind=_STEP.KIND_SPLIT, groups=groups)
        r = _request(sess, S.OP_SM_PARTITIONS, sm_steps=_steps(base) + [step])
        children, rest = [], None
        for i, part in enumerate(r.sm_partitions):
            take = -1 if part.remainder else i
            p = SMPartition(_Resource(base + (_STEP(kind=_STEP.KIND_SPLIT, groups=groups, take=take),), part),
                            self.device_id, self)
            if part.remainder:
                rest = p
            else:
                children.append(p)
        if len(children) != count:
            raise ReflopError(f"the reFLOP Owner split into {len(children)} groups, not {count}")
        return tuple(children), rest

    def __repr__(self) -> str:
        return f"<torch.cuda.green_contexts.SMPartition sm_count={self.sm_count} (reFLOP)>"


# ---------------------------------------------------------------- contexts


def _context_stack() -> list:
    stack = getattr(_tls, "stack", None)
    if stack is None:
        stack = _tls.stack = []
    return stack


class GreenContext:
    r"""A CUDA green context of the reFLOP device's worker (ADR-170).

    Work placed on its streams runs on the context's SMs:

    .. code-block:: python

        ctx = GreenContext(num_sms=16)
        stream = ctx.Stream()
        with torch.cuda.stream(stream):
            pass  # torch operations here use the SMs of `ctx`
    """

    def __init__(self, *, num_sms=None, sm_partition=None, workqueue_scope=None, workqueue_concurrency_limit=None,
                 device_id=None) -> None:
        self._id = 0
        api = "torch.cuda.green_contexts.GreenContext"
        sess, info = _supported(api)
        if workqueue_scope is not None and workqueue_scope not in _SCOPES:
            raise ValueError(f"workqueue_scope must be 'device_ctx' or 'balanced', got '{workqueue_scope}'")
        if workqueue_scope is not None:
            _ensure(info, 13010, "Workqueue configuration requires CUDA driver and cuda.bindings 13.1+")
        if sm_partition is not None and not isinstance(sm_partition, SMPartition):
            raise TypeError("sm_partition must be an SMPartition")
        if num_sms is not None and sm_partition is not None:
            raise ValueError("num_sms and sm_partition are mutually exclusive")
        if num_sms is None and sm_partition is None and workqueue_scope is None:
            raise RuntimeError("At least one of num_sms, sm_partition, or workqueue_scope must be specified")
        if workqueue_concurrency_limit is not None and workqueue_scope is None:
            raise RuntimeError("workqueue_concurrency_limit requires workqueue_scope to be set")
        if sm_partition is not None:
            if device_id is not None and device_id != sm_partition.device_id:
                raise ValueError("device_id must match the SM partition's device")
        else:
            _device(device_id)
        spec = cpb.GreenContextSpec()
        if sm_partition is not None:
            spec.has_sm = True
            spec.sm.extend(sm_partition._resource.steps)
        elif num_sms is not None:
            n = index(num_sms)
            if n <= 0 or n > info.device.sm_count:
                raise RuntimeError(f"Invalid number of SMs requested for green context: {n} "
                                   f"(device has {info.device.sm_count} SMs)")
            spec.has_sm = True
            spec.sm.append(_STEP(kind=_STEP.KIND_COUNT, num_sms=n))
        if workqueue_scope is not None:
            spec.workqueue_scope = _SCOPES[workqueue_scope]
        if workqueue_concurrency_limit is not None:
            limit = index(workqueue_concurrency_limit)
            if not 0 <= limit < 1 << 32:
                raise OverflowError(f"workqueue_concurrency_limit must fit an unsigned 32-bit integer, got {limit}")
            spec.workqueue_concurrency_limit = limit
        spec.id = next(_ids)
        g = _green(sess)
        g.contexts.add(spec.id)
        try:
            r = _request(sess, S.OP_CREATE_GREEN_CONTEXT, green_context=spec)
        except BaseException:
            g.contexts.discard(spec.id)
            raise
        self._id = spec.id
        self._spec = spec
        self._sm = r.sm_partitions[0] if r.sm_partitions else cpb.SmPartitionInfo()
        self._sess = weakref.ref(sess)
        self._owner = sm_partition  # its steps can name older contexts, made again after a recover
        self._curr_stream_idx = -1
        self._stream_lock = threading.Lock()
        self._parent_stream = None
        _live[self._id] = self
        weakref.finalize(self, _dropped, self._sess, self._id)
        from ._shim_memory import update_hooks

        update_hooks(sess)  # the frees hook releases dropped contexts

    @staticmethod
    def split(*, num_sms=0, coscheduled_sm_count=0, preferred_coscheduled_sm_count=0, backfill=False,
              locality_domain_ids=None, workqueue_scope=None, workqueue_concurrency_limit=None, device_id=None):
        source = SMPartition.from_device(device_id)
        partitions, _ = source.split(num_sms=num_sms, coscheduled_sm_count=coscheduled_sm_count,
                                     preferred_coscheduled_sm_count=preferred_coscheduled_sm_count,
                                     backfill=backfill, locality_domain_ids=locality_domain_ids)
        return tuple(GreenContext(sm_partition=p, workqueue_scope=workqueue_scope,
                                  workqueue_concurrency_limit=workqueue_concurrency_limit) for p in partitions)

    @staticmethod
    def create(*, num_sms=None, sm_partition=None, workqueue_scope=None, workqueue_concurrency_limit=None,
               device_id=None):
        return GreenContext(num_sms=num_sms, sm_partition=sm_partition, workqueue_scope=workqueue_scope,
                            workqueue_concurrency_limit=workqueue_concurrency_limit, device_id=device_id)

    @staticmethod
    def max_workqueue_concurrency(device_id=None) -> int:
        sess, info = _supported("torch.cuda.green_contexts.GreenContext.max_workqueue_concurrency")
        _ensure(info, 13010, "Workqueue configuration requires CUDA driver and cuda.bindings 13.1+")
        _device(device_id)
        return info.max_workqueue_concurrency

    @property
    def device_id(self) -> int:
        return 0

    @property
    def sm_partition(self) -> SMPartition:
        sess = self._session()
        steps = (_STEP(kind=_STEP.KIND_CONTEXT, context=self._id),)
        r = _request(sess, S.OP_SM_PARTITIONS, sm_steps=list(steps))
        return SMPartition(_Resource(steps, r.sm_partitions[0]), 0, self)

    @property
    def sm_count(self) -> int:
        return self._sm.sm_count

    @property
    def locality_domain_id(self):
        return self.sm_partition.locality_domain_id

    def _session(self):
        sess = self._sess()
        if sess is None:
            raise RuntimeError("GreenContext has been destroyed")
        return sess

    def set_context(self) -> None:
        r"""Make the green context the current context: its own stream becomes
        the current stream until pop_context."""
        if self._parent_stream is not None:
            raise RuntimeError("set_context called twice before pop_context")
        self._parent_stream = torch.cuda.current_stream()
        _context_stack().append(self)
        torch.cuda.set_stream(_stream(self._id, DEFAULT_SLOT))

    def pop_context(self) -> None:
        r"""Assuming the green context is the current context, pop it from the
        context stack and restore the previous context."""
        if self._parent_stream is None:
            raise RuntimeError("pop_context called without matching set_context")
        stack = _context_stack()
        if not stack or stack[-1] is not self:
            # Another context is on top: this one stays set, so it can be
            # popped once that one is.
            raise RuntimeError("expected popped context to be the current ctx")
        stack.pop()
        parent, self._parent_stream = self._parent_stream, None
        torch.cuda.set_stream(parent)

    def Stream(self):
        r"""Return a CUDA stream of this green context. Its work runs on the
        context's SMs, in the order the program submits it (ADR-160)."""
        with self._stream_lock:
            self._curr_stream_idx += 1
            slot = self._curr_stream_idx % POOL + 1
        s = _stream(self._id, slot)
        s._green_context = self  # the context outlives the streams the program keeps (also via _stream's owner)
        return s

    def __repr__(self) -> str:
        return f"<torch.cuda.green_contexts.GreenContext {self._id} sm_count={self.sm_count} (reFLOP)>"


# ---------------------------------------------------------------- module functions


def is_localization_supported(device_id=None) -> bool:
    _device(device_id)
    info = _info(_target("torch.cuda.green_contexts.is_localization_supported"))
    return info.version >= 13040 and info.localization_supported


def get_num_locality_domains(device_id=None) -> int:
    _device(device_id)
    info = _info(_target("torch.cuda.green_contexts.get_num_locality_domains"))
    return info.locality_domains if info.version >= 13040 and info.locality_domains else 1


# ---------------------------------------------------------------- install


def configure(target_session, open_session, ordinal) -> None:
    """The session functions this module uses: target_session() opens the
    logical CUDA device's session, open_session() returns it if open."""
    global _target_session, _open_session, _ordinal
    _target_session, _open_session, _ordinal = target_session, open_session, ordinal


def _like(native, ours) -> None:
    """Give `ours` the name and docstrings of `native`, and only the public
    attributes the installed PyTorch has."""
    ours.__module__, ours.__qualname__, ours.__name__ = native.__module__, native.__qualname__, native.__name__
    if native.__doc__:
        ours.__doc__ = native.__doc__
    for name in [n for n in vars(ours) if not n.startswith("_")]:
        if not hasattr(native, name):
            delattr(ours, name)
            continue
        theirs = inspect.getattr_static(native, name)
        doc = getattr(theirs, "__doc__", None)
        mine = vars(ours)[name]
        if doc and isinstance(mine, property):
            setattr(ours, name, property(mine.fget, doc=doc))
        elif doc and callable(getattr(mine, "__func__", mine)):
            try:
                getattr(mine, "__func__", mine).__doc__ = doc
            except AttributeError:
                pass


def _version_create(native_create):
    """GreenContext.create with the installed PyTorch's signature: 2.10 and
    2.11 take (num_sms, device_id=0)."""
    try:
        sig = inspect.signature(native_create)
    except (TypeError, ValueError):
        return GreenContext.create
    if "workqueue_scope" in sig.parameters:
        return GreenContext.create

    @wraps(native_create)
    def create(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        return GreenContext(**bound.arguments)

    return staticmethod(create)


def install(target_session, open_session, ordinal) -> None:
    """Replace torch.cuda.green_contexts' classes and functions."""
    configure(target_session, open_session, ordinal)
    cuda = torch.cuda
    mod = getattr(cuda, "green_contexts", None)
    if mod is None:
        return
    native = mod.__dict__.get("GreenContext")
    if native is not None:
        create = native.__dict__.get("create")
        if create is not None:
            GreenContext.create = _version_create(getattr(create, "__func__", create))
        for name in ("set_context", "pop_context"):
            fn = getattr(native, name, None)
            if fn is not None and getattr(fn, "__deprecated__", None):
                setattr(GreenContext, name, _deprecated(vars(GreenContext)[name]))
        _like(native, GreenContext)
        mod.GreenContext = GreenContext
        if cuda.__dict__.get("GreenContext") is native:
            cuda.GreenContext = GreenContext
    partition = mod.__dict__.get("SMPartition")
    if partition is not None:
        _like(partition, SMPartition)
        mod.SMPartition = SMPartition
    for name, fn in (("is_localization_supported", is_localization_supported),
                     ("get_num_locality_domains", get_num_locality_domains)):
        theirs = mod.__dict__.get(name)
        if theirs is not None:
            setattr(mod, name, wraps(theirs)(fn))
    if "SUPPORTED" in mod.__dict__:
        mod.SUPPORTED = True  # PyTorch 2.10–2.13: the logical device has green contexts
    streams.on_green = switched
    streams.green_owner = owner


def _deprecated(fn):
    @wraps(fn)
    def call(self):
        warnings.warn(_DEPRECATION, FutureWarning, stacklevel=2)
        return fn(self)

    return call
