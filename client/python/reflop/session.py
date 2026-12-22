# SPDX-License-Identifier: Apache-2.0
"""Client session: owns the trace, flushes it into graphs, tracks handles.

One Session ↔ one server session (one worker) ↔ one reflop device index.
"""

from __future__ import annotations

import atexit
import collections
import ctypes
import operator
import os
import secrets
import sys
import threading
import weakref
from typing import Any

import torch

from . import _opset_generated as opset
from . import _syncs
from ._pb import compute_pb2 as cpb
from ._pb import graph_pb2 as gpb
from .errors import ForkedSessionError, ReflopError, ReflopRemoteError, SessionLostError
from .trace import CPU, DATASET, HANDLE, NODE, SCALAR, ArgEncoder, GraphBuilder, Trace, Value, tensor_meta

_tensor_value_of = None  # tensor.value_of, set on first use (tensor imports this module)

FLUSH_NODES = int(os.environ.get("REFLOP_FLUSH_NODES", "20000"))
# A loop that reads nothing back is flushed at the end of an optimizer step
# once its trace holds at least this many nodes (GH#329).
STEP_FLUSH_NODES = int(os.environ.get("REFLOP_STEP_FLUSH_NODES", "300"))
MAX_DEVICE_INDEX = 127  # PyTorch stores device indexes as signed 8-bit integers.
# How raise_async names the request whose error it reports.
_ASYNC_WHAT = {"upload": "uploading a tensor", "free": "freeing tensors", "register": "checking a graph",
               "execute": "running a graph"}

# A guarded execute that failed a guard, and the ones the worker refused after
# it until the client acknowledged (ADR-124).
_GUARD_CODES = (cpb.ERROR_GUARD_FAILED, cpb.ERROR_GUARD_FENCED)
GUARD_MAX_BYTES = 4096  # as the worker's validators.GUARD_MAX_BYTES

_sessions: dict[int, Session] = {}
_default: list[Session] = []
_glock = threading.Lock()
_seed: int | None = None
_bad_fork = False  # forked from a process that had a session open (GH#325)


def in_bad_fork() -> bool:
    """This process, or one of its ancestors since, was forked while a
    session was open. Like PyTorch's flag for a CUDA context, it stays set
    in the child's own children."""
    return _bad_fork


class _ForkedLock:
    """The locks of a session a forked child inherited: every use raises.
    Every op, flush, upload and fetch takes the session's lock, so this
    stops the child at its first use of the session or its tensors. It also
    keeps the child from waiting on a lock another thread of the parent held
    when it forked."""

    def acquire(self, *_args, **_kwargs):
        raise ForkedSessionError()

    __enter__ = acquire

    def release(self) -> None:
        pass

    def __exit__(self, *_exc) -> None:
        pass


def _after_fork_in_child() -> None:
    """The child of a fork gets copies of the parent's sessions, which use
    the parent's connections (GH#325). Take them out of the registry, so
    reflop.device() opens a session of the child's own and the exit hook
    closes only those, and make every use of them raise."""
    global _glock, _bad_fork
    _glock = threading.Lock()  # another thread may have held it at the fork
    inherited = {id(s): s for s in (*_sessions.values(), *_default)}
    _sessions.clear()
    _default.clear()
    if inherited:
        _bad_fork = True
    for s in inherited.values():
        s.forked_in_child()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def current() -> Session:
    if not _default:
        raise RuntimeError("no reflop session: call reflop.device() first")
    return _default[-1]


def has_default() -> bool:
    return bool(_default)


def opened() -> list[str]:
    """The devices the program opened, not those placement opened for it."""
    return [f"reflop:{i}" for i in sorted({s.device_index for s in _default})]


def device_count() -> int:
    return 1  # see RemoteTensor.__new__: tensors always report reflop:0


def by_index(i: int) -> Session:
    return _sessions[i]


def of_device(device) -> Session:
    """The open session behind a reFLOP device: a torch.device, a string such
    as "reflop:1", or an index. Raises ValueError for another device type
    or a device that is not open."""
    import operator

    import torch

    if isinstance(device, (str, torch.device)):
        d = torch.device(device)
        if d.type != "reflop":
            raise ValueError(f"{device!r} is not a reFLOP device")
        i = d.index or 0
    elif isinstance(device, bool):
        raise TypeError("a reFLOP device is a torch.device, a string or an index, not a bool")
    else:
        i = operator.index(device)
    try:
        return _sessions[i]
    except KeyError:
        raise ValueError(f"reFLOP device {i} is not open") from None


def seed(n: int) -> None:
    global _seed
    # Validate even if there is no session to send a reseed request to yet.
    n = cpb.Reseed(seed=n).seed
    with _glock:
        _seed = n
        sessions = list(_sessions.values())
    for s in sessions:
        s.set_seed(n)


_seeding = threading.local()


def pytorch_seed(n: int) -> int:
    """Translate PyTorch's accepted signed seeds to the wire's uint64."""
    n = int(n)
    if not -(1 << 63) <= n < 1 << 64:
        raise RuntimeError("Overflow when unpacking long")
    return n & ((1 << 64) - 1)


def seed_if_open(n: int) -> None:
    if not getattr(_seeding, "active", False):
        n = pytorch_seed(n)
        for s in list(_sessions.values()):
            s.set_seed(n)


def synchronize() -> None:
    """Wait for every session's requests, then raise the first error, if
    any: nothing is in flight afterwards, as after torch.cuda.synchronize()."""
    first = None
    for s in list(_sessions.values()):
        try:
            s.synchronize()
        except Exception as e:  # noqa: BLE001 - raised below, after every session waited
            first = first or e
    if first is not None:
        raise first


_atexit_done = False
# Called with each session when the process exits, before it closes
# (_shim_tuning writes TunableOp's results file, ADR-168).
exit_hooks: list = []


def _register_atexit() -> None:
    global _atexit_done
    if not _atexit_done:
        _atexit_done = True
        atexit.register(_close_at_exit)
        from torch.optim.optimizer import register_optimizer_step_post_hook

        register_optimizer_step_post_hook(_after_optimizer_step)


# optimizer -> (its parameters by group, the sessions its parameters live in)
_optimizer_sessions: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _after_optimizer_step(optimizer, args, kwargs) -> None:
    """Only the sessions that hold the optimizer's parameters: a CPU
    optimizer's step must not raise another session's error. They are found
    once per optimizer, not every step, and again when its groups change."""
    # Every parameter, compared by identity: a replaced list, or a parameter
    # replaced anywhere in one (params[1] = q), finds them again. `is`, not
    # ==: a tensor's == records an op and reads it back.
    groups = optimizer.param_groups
    hit = _optimizer_sessions.get(optimizer)
    if hit is None or not _same_params(hit[0], groups):
        found = {}
        for g in optimizer.param_groups:
            for p in g["params"]:
                st = getattr(p, "_rf_storage", None)
                if st is not None:
                    found.setdefault(id(st.session), weakref.ref(st.session))
        hit = _optimizer_sessions[optimizer] = (tuple(tuple(g["params"]) for g in groups), tuple(found.values()))
    for ref in hit[1]:
        sess = ref()
        if sess is not None:
            sess.optimizer_step_done()


def _same_params(seen: tuple, groups: list) -> bool:
    if len(seen) != len(groups):
        return False
    for ps, g in zip(seen, groups):
        now = g["params"]
        if len(ps) != len(now) or not all(map(operator.is_, ps, now)):
            return False
    return True


# How long the exit hook waits for requests that are still in flight.
EXIT_WAIT_S = 5.0


def _close_at_exit() -> None:
    """End the server sessions when the process exits. A dead process can never
    resume them, and a detached session keeps its worker (and GPU memory) for the
    Owner's session TTL. Unflushed work is dropped: nothing can read it anymore.

    Requests already sent get a few seconds to finish first, and an error none
    of them reported yet goes to stderr: otherwise a script whose last steps
    failed on the server would end with no message at all (issue #8).

    With reflop.resume (ADR-075), a process ended by an uncaught exception or
    Ctrl-C keeps its checkpoint for the next run; a normal end deletes it and
    the resume files."""
    from . import resuming

    with _glock:
        sessions = list(_sessions.values())
        _sessions.clear()
        _default.clear()
    for s in sessions:
        try:
            s.report_at_exit(EXIT_WAIT_S)
        except Exception:  # noqa: BLE001 - best effort at exit
            pass
        for hook in exit_hooks:
            hook(s)
        store = s.checkpoints.store if s.checkpoints is not None else None
        keep = s.keep_checkpoint_on_close or (store is not None and resuming.keep_at_exit())
        try:
            if store is not None:
                store.flush()
            if keep:
                s.conn.close(keep_checkpoint=True)
            else:
                s.conn.close()
        except Exception:  # noqa: BLE001 - best effort at exit
            pass
        if store is not None and not keep:
            store.finish()
        elif store is not None:
            sys.stderr.write(f"reflop: the last checkpoint is kept for 24 hours: run again with reflop.resume("
                             f"{store.path!r}) to continue\n")


def _tensor_from_data(td: cpb.TensorData | None, meta: gpb.TensorMeta, data: bytes | list[bytes]) -> torch.Tensor:
    """A tensor from a server's TensorMeta and bytes (or the chunks of a
    fetch, in order). The bytes must be exactly what the meta declares: the
    server never chooses an allocation larger than the data it sent, and no
    result is uninitialized memory. The bytes are copied once, straight into
    the tensor's own storage (S4)."""
    from .connection import server_meta

    dt, shape, nbytes = server_meta(meta)
    parts = [data] if isinstance(data, (bytes, bytearray)) else data
    got = sum(len(p) for p in parts)
    if got != nbytes:
        raise ReflopError(f"the server sent {got} bytes for a {str(dt).removeprefix('torch.')}"
                          f"{list(shape)} tensor, which has {nbytes}")
    if nbytes == 0:
        return torch.empty(shape, dtype=dt)  # no elements
    # memmove, not a numpy view: sharing memory with numpy would make the
    # storage non-resizable, and a tensor from .cpu() is resizable.
    out = torch.empty(nbytes, dtype=torch.uint8)
    dst = out.data_ptr()
    for p in parts:
        ctypes.memmove(dst, bytes(p) if isinstance(p, bytearray) else p, len(p))
        dst += len(p)
    return out.view(dt).reshape(shape)


def _as_expected(t: torch.Tensor, meta) -> torch.Tensor:
    """t, if it has the dtype and shape this client recorded for it (meta).
    The server computes them with the same rules (outmeta.py), so they differ
    only with a bad server or one older than an outmeta fix this client has."""
    if meta is not None and (t.dtype != meta.dtype or tuple(t.shape) != tuple(meta.shape)):
        def name(dt, shape):
            return f"{str(dt).removeprefix('torch.')}{list(shape)}"
        raise ReflopError(f"the server returned a {name(t.dtype, t.shape)} tensor where this client expects "
                          f"{name(meta.dtype, meta.shape)}. If reflopd is older than this client, ask the Owner to "
                          "update it (reflopd update)")
    return t


def tensor_bytes(t: torch.Tensor) -> bytes:
    """t's elements, contiguous, as bytes: one copy (S4). string_at, not
    .numpy(): a numpy view would make the storage of the caller's tensor
    non-resizable."""
    t = t.detach().contiguous().cpu()
    if t.numel() == 0:
        return b""
    return ctypes.string_at(t.data_ptr(), t.numel() * t.element_size())


def tensor_view(t: torch.Tensor) -> tuple[memoryview, torch.Tensor]:
    """t's elements, contiguous, as a view of host memory, and the tensor
    that owns that memory (keep it alive while the view is used). No copy
    when t is already a contiguous CPU tensor (GH#182): an upload reads its
    chunks from here while it sends them."""
    t = t.detach().contiguous().cpu()
    n = t.numel() * t.element_size()
    if n == 0:
        return memoryview(b""), t
    return memoryview((ctypes.c_char * n).from_address(t.data_ptr())).cast("B"), t


class GuardRec:
    """A session's state while a reflop.gcapture step records (ADR-124)."""

    __slots__ = ("guards", "why", "dead", "scanned", "rng", "untracked", "params")

    def __init__(self) -> None:
        self.guards: list[tuple[Value, Value]] = []  # (the guard node's value, the expected CPU value)
        self.why = ""        # why a read could not be guarded (the first one)
        self.dead = False    # a read was flushed: the step is split, nothing after it is a guard
        self.scanned = 0     # trace nodes already checked for RNG ops
        self.rng = False
        self.untracked = 0   # uploads with no source tensor: an op run on the client
        self.params: dict = {}  # id -> leaf tensor that requires grad, seen by an op (.grad rebinding)

    def saw(self, leaves) -> None:
        from .tensor import RemoteTensor

        for x in leaves:
            if isinstance(x, RemoteTensor) and x.requires_grad and x.is_leaf:
                self.params[id(x)] = x


class Mark:
    """A point in a session's request order (Session.mark, ADR-160): the
    requests that carry the work submitted before it."""

    __slots__ = ("futs", "queued", "guards")

    def __init__(self, futs: tuple, guards: tuple) -> None:
        self.futs = futs
        self.queued = False  # the work is still in the trace; the next flush sends it
        # reflop.gcapture replays sent before the mark whose guards were not
        # confirmed: one that fails runs again, and the mark covers the rerun.
        self.guards = guards

    def drop_passed_guards(self) -> None:
        """Forget the replays whose guards passed: they do not run again."""
        if self.guards:
            self.guards = tuple(e for e in self.guards if not _passed(e.fut.reflop_guards))


def _passed(fut) -> bool:
    return fut.done() and not fut.cancelled() and fut.exception() is None


class Session:
    unread_error: BaseException | None = None  # raised once but swallowed by repr (see keep_unread)
    backward_error: BaseException | None = None  # an op failed on the autograd thread (_backward.keep)
    keep_checkpoint_on_close = False  # reflop.resume took over a checkpoint and has not finished (ADR-075)
    forked = False  # this process is a child forked after the session opened (GH#325)
    timing_events = None  # _session_state.TimingEvents, from the first timed torch.cuda.Event (ADR-160)
    # The worker allocator's settings this process set (ADR-167): read back
    # without a round trip, and set again on a worker that replaces it.
    memory_fraction = 1.0
    caching_enabled = True
    graph_capture = None  # _shim_graphs.Capture while a torch.cuda.CUDAGraph captures (ADR-162)
    # The tuning settings under reflop run (ADR-168): whether this process's
    # went to the worker, and the worker's values and TunableOp validators
    # once asked.
    tuning_ready = False
    tuning_values = None
    tuning_validators = None
    # The allocator history settings, sites and memory pools under reflop
    # run (_shim_memory.Memory, ADR-169), from the first such call.
    memdebug = None
    # Green contexts under reflop run (_shim_green.Green, ADR-170).
    green = None
    # Explicit generators (_generators.Generators, ADR-171).
    generators = None

    def __init__(self, conn, device_index: int | None, gdevice: gpb.Device, caps, *,
                 allow_local_fallback: bool = True, make_default: bool = True) -> None:
        self.conn = conn
        self.gdevice = gdevice
        self.caps = caps
        self.limits = caps.limits
        id_to_name = {v[0]: k for k, v in opset.OPS.items()}
        self.enabled = {id_to_name[i] for i in caps.enabled_op_ids if i in id_to_name}
        self.unsupported_names: set[str] = set()
        self.allow_local_fallback = allow_local_fallback
        self.trace = Trace()
        self.dirty: weakref.WeakSet = weakref.WeakSet()
        self.registered: set[bytes] = set()
        self.storages: weakref.WeakValueDictionary = weakref.WeakValueDictionary()  # handle → Storage
        self.checkpoints = None  # checkpoints.AutoCheckpoint when the Guest turned them on
        # Handles to free on the server. Storage.__del__ appends to it from
        # whichever thread runs the GC, without the lock; _send_frees only
        # removes from the front, so an append is never lost.
        self.pending_free: list[bytes] = []
        self._sending_frees = False
        self.upload_log: list | None = None  # set by reflop.capture while it records a step
        # reflop.gcapture (ADR-124): the recording step's GuardRec, and the
        # guarded replays sent whose guards are not confirmed yet, oldest
        # first. Other device work waits for them (confirm_guards).
        self.gcap_rec: GuardRec | None = None
        self.guarded: list = []
        # Held while confirming guards: not self.lock, which a rerun step's
        # backward takes on PyTorch's autograd thread (ADR-124).
        self.guard_lock = threading.RLock()
        self.capture_split = ""  # "long" when a recorded step outgrew one graph (maybe_flush)
        # Attention inside reflop.capture (ADR-072): which graph each attention
        # call signature replays faster with, "op" (reflop.sdpa) or "decomp",
        # as measured by timed replays; and, while a step is recorded, the
        # signatures it called and the variant a trial forces.
        self.attention_choice: dict = {}
        self.attention_seen: collections.Counter | None = None
        self.attention_mode: str | None = None
        self.attention_force: str | None = None  # reflop.capture(attention="op"|"decomp")
        self.async_error: BaseException | None = None
        self.async_what = ""  # the request kind async_error came from (see _ASYNC_WHAT)
        self.inflight: list = []
        # Marks (torch.cuda.Event.record, ADR-160) whose work is still queued:
        # the flush that sends it fixes their requests.
        self.pending_marks: list = []
        self.depth = 0
        self.epoch = 0  # increments at every flush (invalidates cached view replays)
        self.size_flushes = 0  # flushes made because the trace reached FLUSH_NODES (GH#329)
        self.step_reads = -1  # flushes not made for length, at the last optimizer step's end
        self.step_sizes = 0  # size_flushes at the last optimizer step's end
        # Held for every op (tensor.dispatch) and every flush, upload and fetch:
        # threads that share a session record and flush one at a time, so an
        # op's values and the trace it appends to come from one trace (#6).
        # Taken for several sessions at once only through tensor._locked.
        self.lock = threading.RLock()
        self._prefix = secrets.token_bytes(8)
        self._ctr = 0
        self.stats = {"flushes": 0, "registers": 0, "executes": 0, "bytes_up": 0, "bytes_down": 0}
        self.encoder = ArgEncoder(self._value_of, self.cpu_value, self.scalar_value)
        self.encoder.generator = self._generator_arg
        applied_seed = None
        while True:
            with _glock:
                seed = _seed
                if seed is None or seed == applied_seed:
                    if device_index is None:
                        # Reserve reflop:0 for explicit use.
                        device_index = next((i for i in range(1, MAX_DEVICE_INDEX + 1) if i not in _sessions), None)
                        if device_index is None:
                            raise ReflopError("no free reFLOP device index for the Owner's CPU session")
                    if device_index in _sessions:
                        raise ReflopError(f"reFLOP device index {device_index} is already open")
                    self.device_index = device_index
                    _sessions[device_index] = self
                    if make_default:
                        _default.append(self)
                    _register_atexit()
                    break
            # A seed call during this request may have changed the remembered seed.
            self.set_seed(seed)
            applied_seed = seed
        conn.guard_hook = self.confirm_guards

    def forked_in_child(self) -> None:
        """In a forked child (see _after_fork_in_child): every use raises,
        and tensors the child drops queue no frees of the parent's handles."""
        self.forked = True
        self.lock = self.guard_lock = _ForkedLock()
        self.release = lambda _h: None
        self.pending_free = []
        self.inflight = []

    # -------------------------------------------------------------- op recording

    @staticmethod
    def _value_of(t) -> Value:
        global _tensor_value_of
        if _tensor_value_of is None:
            from .tensor import value_of as _tensor_value_of  # noqa: PLW0603 - tensor imports this module
        return _tensor_value_of(t)

    def op_enabled(self, name: str) -> bool:
        return name in self.enabled

    def record_values(self, name: str, func, vals: list, metas: list, self_is_value: bool = False) -> list[Value]:
        entry = opset.OPS.get(name)
        if entry is None or name not in self.enabled:
            from .trace import UnsupportedOperatorError

            raise UnsupportedOperatorError(f"{name} is not available on this server")
        return self.trace.record(name, self.encoder.encode(name, entry, vals), metas, entry[1] & opset.FLAG_RNG)

    def record_simple(self, name: str, func, vals: list, meta) -> list[Value]:
        return self.record_values(name, func, vals, [meta])

    def mark_dirty(self, storage) -> None:
        self.dirty.add(storage)

    def new_handle(self) -> bytes:
        self._ctr += 1
        h = self._prefix + self._ctr.to_bytes(8, "big")
        if h[0] == 0xFF:  # reserved range
            h = b"\x00" + h[1:]
        return h

    def _generator_arg(self, g):
        """A Generator argument of an op recorded here: this session's
        generator it names (ADR-171)."""
        from . import _generators

        return _generators.arg(self, g)

    def cpu_value(self, t: torch.Tensor) -> Value:
        from .tensor import _to_meta

        return Value(CPU, _to_meta(t), payload=t.detach().clone())  # the meta is contiguous, as uploaded

    def scalar_value(self, x) -> Value:
        return Value(SCALAR, None, payload=x)

    def dataset_value(self, dataset_id: bytes, name: str, meta: torch.Tensor) -> Value:
        return Value(DATASET, meta, payload=(dataset_id, name))

    def upload_value(self, t: torch.Tensor, source: torch.Tensor | None = None) -> Value:
        """Upload a CPU tensor. `source` is the tensor the program moved (before
        any dtype cast); reflop.capture uses it to rebind per-step uploads."""
        with self.lock:
            if self.gcap_rec is not None and source is None:
                self.gcap_rec.untracked += 1
            h = self.new_handle()
            self._upload(h, t)
            if self.upload_log is not None and source is not None:
                self.upload_log.append((h, source, (source._version, tuple(source.shape), source.stride(),
                                                    source.dtype), t.dtype))
        # tensor_bytes uploads the elements contiguous, whatever t's strides.
        return Value(HANDLE, torch.empty(tuple(t.shape), dtype=t.dtype, device="meta"), handle=h)

    def upload_tensor(self, t: torch.Tensor, source: torch.Tensor | None = None):
        from .tensor import RemoteTensor, Storage

        # Uploads are contiguous, and so are their strides (ADR-087).
        v = self.upload_value(t.detach(), source)
        st = Storage(self, v.meta, v)
        return RemoteTensor(v.meta, st)

    def _upload(self, h: bytes, t: torch.Tensor) -> None:
        # Every chunk is sent before conn.upload returns, so the view (and
        # `keep`, which owns its memory) is not used after this.
        data, keep = tensor_view(t)
        self.stats["bytes_up"] += len(data)
        fut = self.conn.upload(h, tensor_meta(t), data)
        del data, keep
        self._track(fut, "upload")

    def release(self, h: bytes) -> None:
        # Storage.__del__ runs on whichever thread triggers the GC, possibly
        # while another thread holds the lock and waits for the GIL: never
        # wait for the lock here.
        self.pending_free.append(h)
        if len(self.pending_free) >= 4096 and self.lock.acquire(blocking=False):
            try:
                if self.depth == 0 and len(self.trace) == 0:
                    self._send_frees()
            finally:
                self.lock.release()

    def _send_frees(self, keep: set | None = None) -> list[bytes]:
        """Send pending frees, except the handles in `keep`, which stay
        pending. Returns the handles sent. The caller holds the lock."""
        if self._sending_frees or not self.pending_free:
            return []  # a GC inside this call released more: the next call sends them
        self._sending_frees = True
        try:
            n = len(self.pending_free)
            hs = self.pending_free[:n]
            kept = [h for h in hs if h in keep] if keep else []
            if kept:
                hs = [h for h in hs if h not in keep]
            self.pending_free[:n] = kept  # keeps what other threads appended meanwhile
            if hs:
                self._track(self.conn.request(cpb.Envelope(free=cpb.Free(handles=hs))), "free")
            return hs
        finally:
            self._sending_frees = False

    def send_frees_before(self, ex: cpb.Execute) -> list[bytes]:
        """Send, before ex, the pending frees of handles ex does not use. The
        server runs requests in order, so the memory of tensors dropped while
        a step was recorded (the gradients zero_grad(set_to_none=True) let
        go, say) is free while the step runs, not only after it. A handle ex
        binds or writes stays pending until ex has been sent. The caller
        holds the lock."""
        if not self.pending_free:
            return []
        used = {b.handle for b in ex.bindings if b.WhichOneof("value") == "handle"}
        used.update(o.handle for o in ex.outputs if o.handle)
        return self._send_frees(keep=used)

    # -------------------------------------------------------------- async errors

    def _track(self, fut, what: str) -> None:
        def done(f):
            e = f.exception()
            if (e is not None and getattr(f, "reflop_guards", None) is not None
                    and getattr(e, "code", None) in _GUARD_CODES):
                return  # confirm_guards handles it: the call runs again
            if e is not None and self.async_error is None:
                self.async_error = e
                self.async_what = what
        fut.reflop_what = what
        fut.add_done_callback(done)
        self.inflight.append(fut)
        if len(self.inflight) > 256:
            self.inflight = [f for f in self.inflight if not f.done()]

    def keep_unread(self, e: BaseException) -> None:
        """An error that was raised but swallowed (repr must not raise):
        raise it again at the next read, so it is not lost."""
        if self.unread_error is None:
            self.unread_error = e

    def raise_async(self) -> None:
        if self.unread_error is not None:
            e, self.unread_error = self.unread_error, None
            raise e
        if self.backward_error is not None:
            e, self.backward_error = self.backward_error, None
            raise e
        e = self.async_error
        if e is not None:
            self.async_error = None
            self.raise_failed(e, self.async_what)

    def raise_failed(self, e: BaseException, what: str | None) -> None:
        """Raise the error of a request that failed without being waited for."""
        if isinstance(e, SessionLostError) and self.checkpoints is not None and self.checkpoints.saved:
            raise SessionLostError(e.code, f"{e.message} (reflop.recover() continues from the last checkpoint)",
                                   e.stage, e.node, e.op_name) from e
        if isinstance(e, ReflopRemoteError):
            # Requests are sent without waiting, so this can surface on a
            # later line than the operation that caused it. Name the
            # request and keep the class (OutOfMemoryError stays one).
            what = _ASYNC_WHAT.get(what, "a request")
            if _syncs.oom_observer is not None:
                _syncs.oom_observer(e)  # torch.cuda OOM observers, on this thread (ADR-169)
            raise type(e)(e.code, f"{what} failed: {e.message}", e.stage, e.node, e.op_name) from e
        raise e

    # -------------------------------------------------------------- reflop.gcapture (ADR-124)

    def confirm_guards(self) -> None:
        """Wait until every guarded replay in flight has passed its guards.

        A replay whose guard failed changed nothing on the server, and the
        worker refused every request after it until acknowledged. Acknowledge,
        run that call eagerly, and issue the calls queued behind it again, in
        order: each is rebuilt from the client's state, and the tensors the
        first issue returned get the new values."""
        if not self.guarded:
            return
        with self.guard_lock:
            while self.guarded:
                e = self.guarded[0]
                try:
                    _syncs.wait(e.fut.reflop_guards)
                except ReflopRemoteError as err:
                    if err.code == cpb.ERROR_GUARD_FAILED:
                        self._recover_guards()
                        continue
                    self._drop_guarded(err)
                    self.raise_async()
                    raise
                except BaseException as err:
                    self._drop_guarded(err)
                    raise
                self.guarded.pop(0)

    def _settled(self, entries) -> bool:
        """Wait for entries' executes; whether one failed a guard."""
        failed = False
        for e in entries:
            try:
                _syncs.wait(e.fut)
            except ReflopRemoteError as err:
                failed = failed or err.code == cpb.ERROR_GUARD_FAILED
            except Exception:  # noqa: BLE001 - a lost connection: the caller raises its own error
                pass
        return failed

    def _drop_guarded(self, err: BaseException) -> None:
        """An error that is not a guard's: the queued calls are not run again.
        Their returned tensors raise it."""
        entries, self.guarded = self.guarded, []
        if self._settled(entries) and not self.conn.closed:
            self.conn.clear_guard_fence()
        for e in entries:
            e.lose(err)

    def _recover_guards(self) -> None:
        entries, self.guarded = self.guarded, []
        i = 0
        try:
            self._settled(entries)
            self.conn.clear_guard_fence()
            for i, e in enumerate(entries):
                e.redo(eager=i == 0)
        except BaseException as err:
            for rest in entries[i:]:
                rest.lose(err)
            raise

    def _guarded_read(self, rec: GuardRec, returns: list) -> list | None:
        """While reflop.gcapture records a step: the values of `returns`,
        computed by a graph of their ancestors in the trace that stores
        nothing, each also recorded as a guard node in the trace. None when a
        read cannot be guarded (the caller then flushes, which splits the
        step): after a write of a stored tensor, a random op or an op run on
        the client, or more than GUARD_MAX_BYTES at once."""
        self.raise_async()
        for st in list(self.dirty):
            v = st.value
            if st.handle is not None and v is not None and v.kind in (NODE, CPU):
                rec.why = rec.why or "write"
                return None
        nodes = self.trace.nodes
        for k in range(rec.scanned, len(nodes)):
            if opset.OPS[nodes[k].name][1] & opset.FLAG_RNG:
                rec.rng = True
        rec.scanned = len(nodes)
        if rec.rng:
            rec.why = rec.why or "rng"
            return None
        if rec.untracked:
            rec.why = rec.why or "client"
            return None
        out: list = [None] * len(returns)
        vals, pos, total = [], [], 0
        for i, v in enumerate(returns):
            if v.kind == SCALAR:
                out[i] = torch.tensor(v.payload)  # a Python value the client already has
                continue
            if v.kind == DATASET:
                return None
            total += v.meta.numel() * v.meta.element_size()
            if total > GUARD_MAX_BYTES:
                rec.why = rec.why or "large"
                return None
            if v.kind != NODE:
                # A stored or uploaded tensor read as it is: through a node, so the read graph has an output.
                v = self.record_simple("aten.clone.default", torch.ops.aten.clone.default, [v, None], v.meta)[0]
            vals.append(v)
            pos.append(i)
        if not vals:
            return out
        built = GraphBuilder(self.trace, self.gdevice, vals, as_strided="aten.as_strided.default" in self.enabled).build()
        if built.graph_hash not in self.registered:
            self.register_graph(built.graph, built.graph_hash)
        ex = cpb.Execute(graph_hash=built.graph_hash)
        temp = self.bind_inputs(ex, built.input_values)
        ex.outputs.extend(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN) for _ in vals)
        fut = self.conn.request(cpb.Envelope(execute=ex))
        self.stats["executes"] += 1
        self.pending_free.extend(temp)
        try:
            r = _syncs.wait(fut)
        except ReflopRemoteError:
            self.raise_async()
            raise
        returned = r.execute_result.returned
        if len(returned) != len(vals):
            raise ReflopError(f"the server returned {len(returned)} tensors for an execute that asked for {len(vals)}")
        for k, td in enumerate(returned):
            t = _as_expected(_tensor_from_data(td, td.meta, td.data), vals[k].meta)
            self.stats["bytes_down"] += len(td.data)
            expected = self.cpu_value(t)
            g = self.record_simple("reflop.guard.default", None, [vals[k], expected], vals[k].meta)[0]
            rec.guards.append((g, expected))
            out[pos[k]] = t
        return out

    def report_at_exit(self, wait: float) -> None:
        """At interpreter exit: wait up to `wait` seconds for requests in
        flight, then write an error that was never raised to stderr."""
        import concurrent.futures
        import sys

        from .errors import sanitize

        pending = [f for f in self.inflight if not f.done()]
        if pending:
            _, still = concurrent.futures.wait(pending, timeout=wait)
            if still:
                sys.stderr.write(f"reflop: exiting with {len(still)} request(s) still running on the server; "
                                 "their results are discarded\n")
            # A future wakes its waiters before it runs the callback that
            # sets async_error, so look at the ones waited for directly.
            # Only those: an older failure may have been raised and caught.
            for f in pending:
                if self.async_error is None and f.done() and not f.cancelled() and f.exception() is not None:
                    self.async_error, self.async_what = f.exception(), getattr(f, "reflop_what", "")
        try:
            self.raise_async()
        except BaseException as e:  # noqa: BLE001 - reported, not raised, at exit
            sys.stderr.write(f"reflop: an error was not reported before the program ended: "
                             f"{sanitize(str(e))}\n")

    def synchronize(self, until: tuple | None = None) -> None:
        """Wait for every request sent so far, then raise the earliest error.
        An error that has already arrived is raised only after the requests
        still in flight have finished (ADR-112): like
        torch.cuda.synchronize(), nothing is running afterwards, whether
        this returns or raises. Reads (.item(), .cpu()) still raise such an
        error at once. With `until` (a mark), wait only for the requests up
        to that point (torch.cuda.Event.synchronize, ADR-160)."""
        first = None
        if until is not None:
            until.drop_passed_guards()
        try:
            # A mark with no guarded replays and no queued work needs no
            # guard: do not wait for replays sent after it.
            if until is None or until.queued or until.guards:
                self.confirm_guards()  # not under the lock (see flush)
        except Exception as e:  # noqa: BLE001 - raised after the wait, as below
            first = e
        with self.lock:
            futs = None
            try:
                if until is None:
                    self.flush()
                else:
                    futs = self._sent_up_to(until)
            except Exception as e:  # noqa: BLE001 - an earlier request's error: raised after the wait
                first = first or e
            if futs is None:
                futs = self.inflight  # read after the flush: _track may have replaced the list
            for f in list(futs):
                try:
                    _syncs.wait(f)
                except Exception:  # noqa: BLE001 - surfaced by raise_async
                    pass
            if until is None:
                self.inflight.clear()
            else:
                self.inflight = [f for f in self.inflight if not f.done()]
            if first is not None:
                raise first
            self.raise_async()

    # ------------------------------------------------------- stream points

    def mark(self) -> Mark:
        """A point in this session's order: the work submitted so far
        (torch.cuda.Event.record and Stream.query, ADR-160). Nothing is sent."""
        with self.lock:
            m = Mark(tuple(self.inflight), tuple(self.guarded))
            if self.dirty:
                m.queued = True
                self.pending_marks.append(m)
            return m

    def _pin_marks(self) -> None:
        """After a flush sent the queued work: the requests in flight now
        carry it, and later work does not move the marks made before."""
        futs = tuple(self.inflight)
        for m in self.pending_marks:
            m.futs, m.queued = futs, False
        self.pending_marks.clear()

    def _sent_up_to(self, mark: Mark) -> tuple:
        """The requests that carry the work up to `mark`, sending it first if
        it is still queued. The caller holds the lock."""
        rerun = any(e.fut.done() and e.fut.exception() is not None for e in mark.guards)
        if mark.queued or rerun:
            # A guarded call before the mark that failed its guards ran again
            # (confirm_guards) as new requests, some maybe still queued.
            self.flush()  # pins a queued mark
        if mark.queued or rerun:
            # The flush failed, or the rerun went out with later work: wait
            # for everything in flight.
            mark.futs, mark.queued = tuple(self.inflight), False
        if rerun:
            mark.guards = ()
        return mark.futs

    def reached(self, mark: Mark) -> bool:
        """Whether the Owner has answered every request up to `mark`, without
        waiting (torch.cuda.Event.query). Work still queued at the mark is
        sent, so a program that polls sees it finish."""
        mark.drop_passed_guards()
        if mark.queued:
            # Sending the queued work confirms every guard in flight first.
            if any(not e.fut.reflop_guards.done() for e in list(self.guarded)):
                return False
            self.confirm_guards()
        elif mark.guards:
            # A replay before the mark is unanswered, or failed and must run
            # again. A failed guard fences the replays after it, so settling
            # it does not wait for theirs.
            if any(not e.fut.reflop_guards.done() for e in mark.guards):
                return False
            self.confirm_guards()
        with self.lock:
            done = all(f.done() for f in self._sent_up_to(mark))
            self.raise_async()
            return done

    # -------------------------------------------------------------- flush

    def maybe_flush(self) -> None:
        """Flush a long trace between ops. The caller holds the lock."""
        if self.depth != 0:
            return
        if self.upload_log is None:
            if len(self.trace) >= FLUSH_NODES:
                self.size_flushes += 1
                self.flush()
            return
        # reflop.capture is recording a step: it can replay only a step that
        # is one graph, so hold the trace up to the server's graph limit.
        limit = max(FLUSH_NODES, int(self.limits.max_nodes or 0))
        if len(self.trace) >= limit:
            self.capture_split = "long"
            self.flush()

    def optimizer_step_done(self) -> None:
        """An optimizer step ended (GH#329). A loop that reads nothing back
        would otherwise be flushed only when its trace reaches FLUSH_NODES,
        at a different point of the step each time: every flush a graph the
        worker has never seen, validated and compiled from scratch. Flushed
        here, every flush holds the same whole steps and replays a graph the
        worker already has. A loop that read a value during the step was
        flushed by that read and is left alone, as is a step being recorded
        by reflop.capture or reflop.gcapture (both set upload_log) or a CUDA
        graph capture."""
        if self.upload_log is not None or self.graph_capture is not None:
            return
        reads = self.epoch - self.size_flushes  # flushes other than for length
        quiet = reads == self.step_reads
        # A step longer than FLUSH_NODES was cut inside: flush its rest too, so
        # the next step's cuts fall where this step's did.
        cut = self.size_flushes != self.step_sizes
        self.step_reads, self.step_sizes = reads, self.size_flushes
        if quiet and (cut or len(self.trace) >= STEP_FLUSH_NODES):
            self.flush()
            self.step_reads = self.epoch - self.size_flushes

    def flush(self, returns: list[Value] | None = None, plan: dict | None = None,
              defer: bool = False) -> list:
        """Execute the pending trace. Live tensors become server handles; the
        values in `returns` come back as CPU tensors. With `plan`, the built
        graph, output specs and freed handles are recorded (reflop.capture).
        With `defer`, nothing waits: each value in `returns` comes back as an
        AsyncRead whose fetch is already on its way (reflop.fetch_async)."""
        returns = returns or []
        # Before the lock: recovery may rerun a step, whose backward runs on
        # PyTorch's autograd thread and takes the lock there.
        self.confirm_guards()
        rec = self.gcap_rec
        if rec is not None and returns and plan is None and not defer and not rec.dead:
            with self.lock:
                got = self._guarded_read(rec, returns)
            if got is not None:
                return got
            rec.dead = True
        with self.lock:
            cap = self.graph_capture
            if cap is not None and not cap.inner:
                # A flush that began before a CUDA graph capture took the lock
                # must not run the captured work now (ADR-162).
                return cap._flush(returns, plan, defer)
            self.raise_async()
            outputs: list[Value] = []
            specs: list[cpb.OutputSpec] = []
            owners: list = []
            # Deterministic output order keeps the graph hash stable across steps.
            def order(st):
                v = st.value
                return (0, v.node, v.index, st.seq) if v is not None and v.kind == NODE else (1, 0, 0, st.seq)
            for st in sorted(self.dirty, key=order):
                v = st.value
                if v is None or v.kind == HANDLE:
                    continue
                if v.kind == CPU and plan is not None:
                    # reflop.capture builds its plan from this flush. An upload
                    # here is not part of the graph, so replays would leave b
                    # as the recorded call wrote it: copy b's CPU value in the
                    # graph instead, which a replay binds from the new argument.
                    pv = v
                    if v.payload.shape != st.meta.shape or v.payload.dtype != st.meta.dtype:
                        pv = self.cpu_value(v.payload.expand(st.meta.shape).to(st.meta.dtype))
                    st.set(self.record_simple("aten.clone.default", torch.ops.aten.clone.default, [pv, None],
                                              pv.meta)[0])
                    v = st.value
                elif v.kind == CPU:
                    # b.copy_(cpu_tensor): the upload gets a new handle. Free
                    # b's old one (after this flush's execute, which may still
                    # read it); dropping it leaked one server tensor per copy.
                    old = st.handle
                    st.set(self.upload_value(v.payload.expand(st.meta.shape).to(st.meta.dtype).contiguous()))
                    st.handle = st.value.handle
                    if old is not None:
                        self.storages.pop(old, None)  # else reflop.recover finds it and marks b lost
                        self.pending_free.append(old)
                    continue
                if v.kind != NODE:
                    continue
                if st.handle is None:
                    h = self.new_handle()
                    specs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_STORE, handle=h))
                else:
                    h = st.handle
                    specs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_REBIND, handle=h))
                outputs.append(v)
                owners.append((st, h))
            ret_pos, chunked, temporary = (self._plan_returns(returns, outputs, specs, defer) if returns
                                           else ([], {}, []))
            self.dirty = weakref.WeakSet()
            results: list = [None] * len(returns)
            try:
                rng_out = None
                if not outputs and self.trace.rng and not (plan is not None and plan.get("record_only")):
                    # Random ops run even when nothing reads them: each
                    # advances its generator, as natively. A graph needs an
                    # output: the last one's, stored and freed at once. In a
                    # reflop.capture recording they run now, as eager work,
                    # and nothing is recorded (the step stays eager).
                    node, meta = self.trace.rng[-1]
                    rng_out = self.new_handle()
                    outputs.append(Value(NODE, meta, node=node, index=0))
                    specs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_STORE, handle=rng_out))
                if outputs:
                    self._execute(outputs, specs, owners, ret_pos, results, wait=bool(chunked) and not defer,
                                  plan=None if rng_out is not None else plan)
                if rng_out is not None:
                    self.pending_free.append(rng_out)
                self.trace = Trace()
                self.epoch += 1
                if self.pending_marks and not (plan is not None and plan.get("record_only")):
                    self._pin_marks()  # a CUDA graph capture's end sends nothing to pin them to
                if plan is not None:
                    plan["freed"] = set(self.pending_free) | plan.get("freed_early", set())
                    plan.setdefault("specs", specs)
                    plan.setdefault("owners", owners)
                self._send_frees()
                if defer:
                    # The fetches go out now, before the frees below: the server
                    # answers in order, so they read the handles first.
                    for i, v in enumerate(returns):
                        h = chunked.get(i, v.handle if v.kind == HANDLE else None)
                        if h is not None:
                            fut = self.conn.request_stream(cpb.Envelope(fetch=cpb.Fetch(handles=[h])))
                            results[i] = AsyncRead(self, fut, expect=v.meta)
                        elif v.kind == CPU:
                            results[i] = AsyncRead(self, value=v.payload)
                        elif v.kind == SCALAR:
                            results[i] = AsyncRead(self, value=torch.tensor(v.payload))
                        else:
                            raise RuntimeError("cannot fetch a whole dataset")
                    return results
                for i, v in enumerate(returns):
                    if results[i] is not None:
                        continue
                    if i in chunked:
                        results[i] = self.fetch_handles([chunked[i]], expect=[v.meta])[0]
                    elif v.kind == HANDLE:
                        results[i] = self.fetch_handles([v.handle], expect=[v.meta])[0]
                    elif v.kind == CPU:
                        results[i] = v.payload
                    elif v.kind == SCALAR:
                        results[i] = torch.tensor(v.payload)
                    elif v.kind == DATASET:
                        raise RuntimeError("cannot fetch a whole dataset")
                if returns:
                    self.raise_async()  # see fetch_handles
                return results
            finally:
                if temporary:
                    self.pending_free.extend(temporary)
                    try:
                        self._send_frees()
                    except SessionLostError:
                        pass  # Preserve the read error if its connection was lost.

    def _plan_returns(self, returns, outputs, specs, defer=False):
        """Where each returned value comes back: inline in the execute's
        answer, or stored under a handle and fetched. With defer, always the
        latter: a fetch does not need the execute's answer first."""
        from .client import MAX_FRAME, MAX_FRAME_CEILING

        # All inline tensors share one ExecuteResult frame. Leave room for
        # the envelope and bound the payload even on servers with large frames.
        budget = min(self.limits.max_frame_bytes or MAX_FRAME, MAX_FRAME_CEILING) // 4
        stored = {v: spec.handle for v, spec in zip(outputs, specs, strict=True)}
        inline, chunked, temporary = [], {}, []
        for i, v in enumerate(returns):
            if v.kind != NODE:
                continue
            nbytes = v.meta.numel() * v.meta.element_size()
            # Allow 24 bytes for protobuf tags and length prefixes around
            # the metadata, tensor bytes, and repeated TensorData entry.
            entry_size = nbytes + tensor_meta(v.meta).ByteSize() + 24
            if not defer and (entry_size <= budget or nbytes > self.limits.max_fetch_bytes):
                # Let execute validation reject a tensor above the fetch limit
                # before running its graph, as it does for any inline return.
                budget -= entry_size
                inline.append(i)
                outputs.append(v)
                specs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_RETURN))
            else:
                handle = stored.get(v)
                if handle is None:
                    handle = stored[v] = self.new_handle()
                    temporary.append(handle)
                    outputs.append(v)
                    specs.append(cpb.OutputSpec(kind=cpb.OutputSpec.KIND_STORE, handle=handle))
                chunked[i] = handle
        return inline, chunked, temporary

    def _execute(self, outputs, specs, owners, ret_pos, results, *, wait: bool, plan: dict | None) -> None:
        built = GraphBuilder(self.trace, self.gdevice, outputs,
                             as_strided="aten.as_strided.default" in self.enabled).build()
        if plan is not None:
            plan["built"] = built
            if plan.get("guards"):
                # reflop.gcapture's replay graph: this one plus its guards,
                # whose outputs are discarded. This execute leaves them out: the
                # values they check were read already.
                plan["built_guarded"] = GraphBuilder(self.trace, self.gdevice, outputs + plan["guards"],
                                                     as_strided="aten.as_strided.default" in self.enabled).build()
        if plan is not None and plan.get("record_only"):
            # torch.cuda.CUDAGraph.capture_end: the graph is registered by
            # instantiate() and runs at each replay(), not now (ADR-162).
            return
        self.stats["flushes"] += 1
        reg = None
        if built.graph_hash not in self.registered:
            reg = self.register_graph(built.graph, built.graph_hash)
        ex = cpb.Execute(graph_hash=built.graph_hash)
        temp = self.bind_inputs(ex, built.input_values)
        ex.outputs.extend(specs)
        early = self.send_frees_before(ex)
        if plan is not None:
            plan["freed_early"] = set(early)
        fut = self.conn.request(cpb.Envelope(execute=ex))
        self.stats["executes"] += 1
        for st, h in owners:
            st.set(Value(HANDLE, st.meta, handle=h))
            st.handle = h
        self.pending_free.extend(temp)
        if ret_pos or wait:
            try:
                r = _syncs.wait(fut)  # raises ReflopRemoteError
            except ReflopRemoteError:
                if reg is not None and reg.exception() is not None:
                    # This graph failed validation (for example it needs more
                    # memory than the device has): report that error itself.
                    e = reg.exception()
                    if self.async_error is e:
                        self.async_error = None
                    raise e from None
                self.raise_async()  # an earlier failed request explains a failed execute
                raise
            returned = r.execute_result.returned
            if len(returned) != len(ret_pos):
                raise ReflopError(f"the server returned {len(returned)} tensors for an execute that asked for "
                                  f"{len(ret_pos)}")
            # The values asked for inline, in the order the server answers them.
            expect = [v.meta for v, sp in zip(outputs, specs, strict=True) if sp.kind == cpb.OutputSpec.KIND_RETURN]
            for k, pos in enumerate(ret_pos):
                td = returned[k]
                results[pos] = _as_expected(_tensor_from_data(td, td.meta, td.data), expect[k])
                self.stats["bytes_down"] += len(td.data)
        else:
            self._track(fut, "execute")

    def register_graph(self, graph, expect: bytes):
        fut = self.conn.request(cpb.Envelope(register_graph=cpb.RegisterGraph(graph=graph)))
        self.stats["registers"] += 1

        def check(f, expect=expect):
            if f.exception() is not None:
                self.registered.discard(expect)
            elif f.result().graph_registered.graph_hash != expect and self.async_error is None:
                self.async_error = RuntimeError("the server computed a different graph hash")
        fut.add_done_callback(check)
        self._track(fut, "register")
        self.registered.add(expect)
        return fut

    def maybe_checkpoint(self) -> None:
        """At a step boundary: start a checkpoint if one is due (ADR-029)."""
        if self.checkpoints is not None:
            self.checkpoints.maybe()

    def bind_inputs(self, ex: cpb.Execute, values: list) -> list[bytes]:
        """Fill ex.bindings for graph input values; returns temporary handles."""
        temp: list[bytes] = []
        inline_max = int(self.limits.max_inline_tensor_bytes or (1 << 20))
        for v in values:
            b = ex.bindings.add()
            if v.kind == HANDLE:
                b.handle = v.handle
            elif v.kind == CPU:
                t = v.payload
                nb = t.numel() * t.element_size()
                if nb <= inline_max:
                    b.inline.meta.CopyFrom(tensor_meta(t))
                    b.inline.data = tensor_bytes(t)
                    self.stats["bytes_up"] += nb
                else:
                    h = self.new_handle()
                    self._upload(h, t)
                    temp.append(h)
                    b.handle = h
            elif v.kind == SCALAR:
                x = v.payload
                if isinstance(x, bool):
                    b.scalar.b = x
                elif isinstance(x, int):
                    b.scalar.i = x
                elif isinstance(x, complex):
                    b.scalar.c.real, b.scalar.c.imag = x.real, x.imag
                else:
                    b.scalar.f = float(x)
            elif v.kind == DATASET:
                b.dataset.dataset_id, b.dataset.tensor = v.payload
        return temp

    # -------------------------------------------------------------- fetch

    def fetch_handles(self, handles: list[bytes], expect: list | None = None) -> list[torch.Tensor]:
        with self.lock:
            return self._fetch_handles(handles, expect)

    def _fetch_handles(self, handles: list[bytes], expect: list | None = None) -> list[torch.Tensor]:
        fut = self.conn.request_stream(cpb.Envelope(fetch=cpb.Fetch(handles=handles)))
        try:
            frames = _syncs.wait(fut)
        except BaseException:
            # The fetch can fail because of an earlier failed execute: a handle
            # that execute would have stored does not exist (UNKNOWN_HANDLE).
            # Raise the execute's error, the cause, as AsyncRead.result() does.
            if fut.done():
                self.raise_async()
            raise
        # Executes are sent without waiting. One that failed left the handles it
        # would have rebound with their old contents, so this data may be
        # stale. The server answers in order and the failure's callback has
        # run before this answer arrived: raise it instead of returning.
        self.raise_async()
        return self._decode_fetch(frames, len(handles), expect)

    def _decode_fetch(self, frames, n: int, expect: list | None = None) -> list[torch.Tensor]:
        """The n fetched tensors; each must match expect[i], the meta this
        client recorded for it, when given."""
        parts: dict[int, list] = {}
        metas: dict[int, gpb.TensorMeta] = {}
        for env in frames:
            c = env.fetch_chunk
            if c.HasField("meta"):
                metas[c.index] = c.meta
            parts.setdefault(c.index, []).append(c.data)
        out = []
        for i in range(n):
            if i not in metas:
                raise ReflopError("the server's fetch response is missing a tensor")
            chunks = parts.get(i, [])
            self.stats["bytes_down"] += sum(len(c) for c in chunks)
            out.append(_as_expected(_tensor_from_data(None, metas[i], chunks), expect[i] if expect else None))
        return out

    def fetch(self, v: Value, meta=None) -> torch.Tensor:
        return self.flush([v])[0]

    def fetch_async(self, v: Value) -> AsyncRead:
        return self.flush([v], defer=True)[0]

    def fetch_scalar(self, v: Value) -> Any:
        return self.fetch(v).item()

    def set_seed(self, n: int) -> None:
        _seeding.active, prev = True, getattr(_seeding, "active", False)
        try:
            with self.lock:
                self.flush()
                self.conn.reseed(n)
        finally:
            _seeding.active = prev

    def close(self) -> None:
        try:
            self.synchronize()
        finally:
            with _glock:
                _sessions.pop(self.device_index, None)
                if self in _default:
                    _default.remove(self)
            if self.keep_checkpoint_on_close:
                self.conn.close(keep_checkpoint=True)
            else:
                self.conn.close()
            store = self.checkpoints.store if self.checkpoints is not None else None
            if store is not None and not self.keep_checkpoint_on_close:
                store.finish()  # closed on purpose: the checkpoint is gone


class AsyncRead:
    """A value on its way to the client (reflop.fetch_async). Its fetch was
    sent when this was made; result() waits for it.

    Requests are answered in order, so when the fetch's answer arrives, every
    request sent before it has been answered and its callbacks have run. If
    one of them failed, the value may be stale (ADR-033): result() raises
    that error instead of returning it. A failure of a later request is left
    for the next read or synchronize."""

    def __init__(self, sess, fut=None, value: torch.Tensor | None = None, expect=None) -> None:
        self._sess = sess
        self._fut = fut
        self._expect = expect  # the meta this client recorded for the value
        self._value = value
        self._error: BaseException | None = None
        self._what: str | None = None
        if fut is not None:
            fut.add_done_callback(self._arrived)

    def _arrived(self, fut) -> None:
        self._error, self._what = self._sess.async_error, self._sess.async_what

    def done(self) -> bool:
        """Whether result() would return (or raise) without waiting."""
        return self._fut is None or self._fut.done()

    def result(self, timeout: float | None = None) -> torch.Tensor:
        """The value as a CPU tensor, exact; waits for it. Raises the error of
        a request sent before the read that failed, or the read's own."""
        if self._value is not None:
            return self._value
        if self._sess.forked and not self._fut.done():
            raise ForkedSessionError()  # the parent's process receives the reply
        try:
            # Recorded only when it has to wait: the value has not arrived.
            frames = self._fut.result(timeout) if self._fut.done() else _syncs.wait(self._fut, timeout, deferred=True)
        except BaseException:
            if self._fut.done() and self._error is not None:
                self._raise_earlier()
            raise
        if self._error is not None:
            self._raise_earlier()
        self._value = self._sess._decode_fetch(frames, 1, [self._expect])[0]
        return self._value

    def _raise_earlier(self):
        e, sess = self._error, self._sess
        if sess.async_error is e:
            sess.async_error = None  # raised here, so not again at the next read
        sess.raise_failed(e, self._what)
