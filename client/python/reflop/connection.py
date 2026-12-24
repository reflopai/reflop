# SPDX-License-Identifier: Apache-2.0
"""Request/response plumbing shared by every transport.

A Connection multiplexes requests by request_id. Responses arrive on a
reader thread and resolve Futures. Streams (fetch) collect frames until the
one marked `end`. Events are fixed-schema and informational: they are
printed (sanitized) and never trigger client actions (§12).
"""

from __future__ import annotations

import hashlib
import itertools
import os
import sys
import threading
import time
import weakref
from concurrent.futures import Future
from typing import TYPE_CHECKING

from . import _syncs
from ._pb import compute_pb2 as cpb
from ._pb import data_pb2 as dpb
from .errors import ForkedSessionError, OutOfMemoryError, ReflopError, ReflopRemoteError, SessionLostError, sanitize

if TYPE_CHECKING:
    import torch

# Every connection this process opened, for the fork hook below.
_live: weakref.WeakSet = weakref.WeakSet()


def _refuse_after_fork(*_args, **_kwargs):
    raise ForkedSessionError()


def _after_fork_in_child() -> None:
    """In a forked child, the parent's connections are copies of objects
    whose socket (or ssh pipes) the parent still uses (GH#325). Requests on
    them raise and closing them does nothing, so the child never writes to
    the parent's stream, never ends its session and never kills its ssh.
    Set on each object, so the parent pays nothing for the check."""
    for c in list(_live):
        c.forked_in_child()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def _err(e: cpb.Error) -> ReflopRemoteError:
    r = ReflopRemoteError.from_pb(e)
    if e.code == cpb.ERROR_OUT_OF_MEMORY:
        r.__class__ = OutOfMemoryError
    elif e.code == cpb.ERROR_SESSION_LOST:
        r.__class__ = SessionLostError
    return r


MAX_DIMS = 64
MAX_TENSOR_BYTES = (1 << 63) - 1  # PyTorch counts bytes and strides in an int64

# A fetch comes in chunks of the server's upload_chunk_bytes, at least 4 KiB
# (config.go); only a tensor's last chunk is smaller.
MIN_FETCH_CHUNK = 4 << 10


def server_meta(meta) -> tuple[torch.dtype, tuple[int, ...], int]:
    """The dtype, shape and byte size of a TensorMeta the server sent.

    Raises ReflopError, never KeyError or a torch error, for what no tensor
    can have: an unknown dtype, a negative dimension, too many of them or
    more elements than PyTorch can count."""
    from .trace import PB_TO_DTYPE

    dt = PB_TO_DTYPE.get(meta.dtype)
    if dt is None:
        raise ReflopError("the server sent a tensor with an unknown dtype")
    shape = tuple(int(d) for d in meta.shape)
    if len(shape) > MAX_DIMS:
        raise ReflopError(f"the server sent a tensor with {len(shape)} dimensions")
    # PyTorch bounds an empty tensor too: its strides, counted as if no
    # dimension were 0, and (in a uint64) the product of those before the 0.
    n = strides = largest = 1
    for i, d in enumerate(shape):
        if d < 0:
            raise ReflopError("the server sent a tensor with a negative dimension")
        n *= d
        largest = max(largest, n)
        strides *= (d or 1) if i else 1
    if max(n * dt.itemsize, strides) > MAX_TENSOR_BYTES or largest >= 1 << 64:
        raise ReflopError("the server sent a tensor that is too large")
    return dt, shape, n * dt.itemsize


class _StreamCheck:
    """Bounds one streamed response (SEC_SWEEP M3).

    A server must not be able to grow the Guest process without limit: the
    total is capped at max_response_bytes, and fetch chunks must match the
    size their metadata declares (numel x itemsize), arrive in order, and
    name only the tensors that were requested. Every frame is kept until the
    last one, so each must carry data worth its overhead: at least
    MIN_FETCH_CHUNK bytes, unless it ends its tensor (ADR-193).
    """

    def __init__(self, n_tensors: int, max_bytes: int) -> None:
        self.n = n_tensors
        self.max = max_bytes
        self.total = 0
        self.expect: dict[int, int] = {}
        self.got: dict[int, int] = {}

    @staticmethod
    def _nbytes(meta) -> int:
        return server_meta(meta)[2]

    def add(self, env: cpb.Envelope) -> None:
        if env.WhichOneof("body") != "fetch_chunk":
            raise ReflopError("unexpected message in a fetch response")
        c = env.fetch_chunk
        if not c.HasField("meta") and c.index not in self.expect and not c.data and env.end and self.n == 0:
            return  # the empty end marker of a fetch with nothing to send
        if c.index >= self.n:
            raise ReflopError("the server sent data for a tensor that was not requested")
        if c.HasField("meta"):
            if c.index in self.expect:
                raise ReflopError("the server sent a tensor's metadata twice")
            self.expect[c.index] = self._nbytes(c.meta)
            self.got[c.index] = 0
            if sum(self.expect.values()) > self.max:
                raise ReflopError(f"the server's response exceeds {self.max} bytes")
        elif c.index not in self.expect:
            raise ReflopError("the server sent tensor data before its metadata")
        if c.offset != self.got[c.index]:
            raise ReflopError("the server sent tensor data out of order")
        self.got[c.index] += len(c.data)
        self.total += len(c.data)
        if self.got[c.index] > self.expect[c.index]:
            raise ReflopError("the server sent more data than the tensor's metadata declares")
        if len(c.data) < MIN_FETCH_CHUNK and self.got[c.index] < self.expect[c.index]:
            raise ReflopError(f"the server sent a chunk of {len(c.data)} bytes in the middle of a tensor")
        if not c.data and not c.HasField("meta"):
            raise ReflopError("the server sent an empty chunk")
        if self.total > self.max:
            raise ReflopError(f"the server's response exceeds {self.max} bytes")

    def complete(self) -> None:
        for i in range(self.n):
            if i not in self.expect or self.got[i] != self.expect[i]:
                raise ReflopError("the server's fetch response ended before every tensor arrived")


_HASH_IN_THREAD = 8 << 20


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _len_key(field) -> bytes:
    """The key of a length-delimited protobuf field (wire type 2)."""
    return _varint(field.number << 3 | 2)


_ENV_UPLOAD = _len_key(cpb.Envelope.DESCRIPTOR.fields_by_name["upload_tensor"])
_UPLOAD_DATA = _len_key(cpb.UploadTensor.DESCRIPTOR.fields_by_name["data"])
_ENV_PACK_CHUNK = _len_key(cpb.Envelope.DESCRIPTOR.fields_by_name["pack_chunk"])
_PACK_CHUNK_DATA = _len_key(dpb.PackChunk.DESCRIPTOR.fields_by_name["data"])


def _data_frame(rid: int, body_key: bytes, data_key: bytes, msg, part) -> bytes:
    inner = msg.SerializeToString(deterministic=True)
    if len(part):
        inner += data_key + _varint(len(part))
    outer = cpb.Envelope(request_id=rid).SerializeToString(deterministic=True)
    return outer + body_key + _varint(len(inner) + len(part)) + inner


def upload_frame(rid: int, u: cpb.UploadTensor, part) -> bytes:
    """The serialized Envelope(request_id=rid, upload_tensor=u) with its data
    field set to part, less part itself: what goes on the wire is this prefix
    and then part's bytes, so a chunk is never copied into a protobuf message
    (GH#182). u has no data of its own. Protobuf allows fields in any order:
    this parses to the same message as the one built and serialized."""
    return _data_frame(rid, _ENV_UPLOAD, _UPLOAD_DATA, u, part)


def pack_chunk_frame(rid: int, c: dpb.PackChunk, data) -> bytes:
    """upload_frame for a dataset chunk: Envelope(request_id=rid,
    pack_chunk=c) with c.data set to data, less data itself (GH#206)."""
    return _data_frame(rid, _ENV_PACK_CHUNK, _PACK_CHUNK_DATA, c, data)


class _Sha256:
    """The SHA-256 of an upload's bytes. Of a large one, computed on another
    thread while the chunks are encoded and sent (hashlib releases the GIL),
    and joined for the final chunk, the only one that carries it (S4)."""

    def __init__(self, data: bytes) -> None:
        self._digest: bytes | None = None
        self._thread = None
        if len(data) < _HASH_IN_THREAD:
            self._digest = hashlib.sha256(data).digest()
            return
        self._thread = threading.Thread(target=self._run, args=(data,), name="reflop-upload-sha256", daemon=True)
        self._thread.start()

    def _run(self, data: bytes) -> None:
        self._digest = hashlib.sha256(data).digest()

    def digest(self) -> bytes:
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        if self._digest is None:
            raise RuntimeError("upload hash failed")
        return self._digest


# Requests that may run behind a guarded execute whose guards have not been
# confirmed yet (ADR-124): none of them reads or changes what a failed guard
# would have the client redo. Uploads do not go through request().
_NO_GUARD_WAIT = frozenset({"free", "register_graph", "ping", "clear_guard_fence", "close_session"})


def _settle_guards(fut: Future, exc: BaseException | None = None) -> None:
    g = getattr(fut, "reflop_guards", None)
    if g is not None and not g.done():
        if exc is None:
            g.set_result(None)
        else:
            g.set_exception(exc)


class Connection:
    """Base class; subclasses implement _send(Envelope)."""

    def __init__(self, chunk_bytes: int = 4 << 20, max_response_bytes: int = 1 << 34) -> None:
        self._ids = itertools.count(1)
        self._pending: dict[int, tuple[Future, list | None, _StreamCheck | None]] = {}
        self._lock = threading.Lock()
        self.chunk_bytes = chunk_bytes
        self.max_response_bytes = max_response_bytes
        self.closed = False
        self.on_event = self._print_event
        # The session's numerics as the worker reports them (kpb.Numerics),
        # once a session is open.
        self.numerics = None
        self.effective_seed: int | None = None
        # The latest whole-GPU telemetry sample the Owner sent, and when it
        # arrived (time.monotonic), for torch.cuda.utilization and the other
        # NVML calls (ADR-167).
        self.gpu_sample: cpb.GpuSample | None = None
        self.gpu_sample_at = 0.0
        # Called before a request that must not run behind an unconfirmed
        # guarded execute (Session.confirm_guards, ADR-124).
        self.guard_hook = None
        _live.add(self)

    def forked_in_child(self) -> None:
        """This process is a child forked from the one that opened this
        connection (see _after_fork_in_child)."""
        for name in ("request", "upload", "pack_chunk", "_send", "_send_upload", "_send_pack_chunk",
                     "_ensure_open"):
            setattr(self, name, _refuse_after_fork)
        self.close = lambda keep_checkpoint=False: None
        self.closed = True

    @staticmethod
    def _print_event(ev: cpb.Event) -> None:
        kind = cpb.Event.Kind.Name(ev.kind).removeprefix("KIND_").lower().replace("_", " ")
        sys.stderr.write(f"reflop: server {kind}: {sanitize(ev.text, 500)}\n")

    # -------------------------------------------------------------- subclass API

    def _send(self, env: cpb.Envelope) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def _send_upload(self, rid: int, u: cpb.UploadTensor, part: memoryview) -> None:
        """Send one upload chunk: u without its data, and the data. A byte
        stream writes them as they are (RemoteConnection)."""
        env = cpb.Envelope(request_id=rid)
        env.upload_tensor.CopyFrom(u)
        env.upload_tensor.data = bytes(part)
        self._send(env)

    def _send_pack_chunk(self, rid: int, c: dpb.PackChunk, data) -> None:
        """Send one dataset chunk: c without its data, and the data. A byte
        stream writes them as they are (RemoteConnection)."""
        env = cpb.Envelope(request_id=rid)
        env.pack_chunk.CopyFrom(c)
        env.pack_chunk.data = bytes(data)
        self._send(env)

    def _ensure_open(self) -> None:
        """Called before a request on a closed connection: reconnect, or
        raise. A connection that cannot reconnect raises."""
        raise SessionLostError(cpb.ERROR_SESSION_LOST, "connection is closed")

    def _deliver(self, env: cpb.Envelope) -> None:
        """Called by the transport for every incoming envelope."""
        if env.WhichOneof("body") == "event":
            if env.event.kind == cpb.Event.KIND_GPU_TELEMETRY:  # data for the client, not a message
                self.gpu_sample, self.gpu_sample_at = env.event.gpu_sample, time.monotonic()
                return
            try:
                self.on_event(env.event)
            except Exception:  # noqa: BLE001 - events must never break the client
                pass
            return
        with self._lock:
            entry = self._pending.get(env.request_id)
        if entry is None:
            return  # unknown or late response: ignore (never act on it)
        fut, frames, check = entry
        body = env.WhichOneof("body")
        if body == "guards_passed":
            # A guarded execute's guards all held (ADR-124); its result follows.
            _settle_guards(fut)
            return
        if body == "error":
            with self._lock:
                self._pending.pop(env.request_id, None)
            e = _err(env.error)
            _settle_guards(fut, e)
            if not fut.done():
                fut.set_exception(e)
            return
        if frames is not None:
            try:
                if check is not None:
                    check.add(env)
                    if env.end:
                        check.complete()
            except ReflopError as e:
                with self._lock:
                    self._pending.pop(env.request_id, None)
                frames.clear()
                if not fut.done():
                    fut.set_exception(e)
                return
            frames.append(env)
            if not env.end:
                return
        with self._lock:
            self._pending.pop(env.request_id, None)
        _settle_guards(fut)
        if not fut.done():
            fut.set_result(frames if frames is not None else env)

    def _fail_all(self, exc: BaseException) -> None:
        with self._lock:
            pending, self._pending = self._pending, {}
        for fut, _, _ in pending.values():
            _settle_guards(fut, exc)
            if not fut.done():
                fut.set_exception(exc)

    # -------------------------------------------------------------- requests

    def request(self, env: cpb.Envelope, stream: bool = False, guarded: bool = False) -> Future:
        """Send env. With `guarded` (a reflop.gcapture replay, ADR-124), the
        future has a second one, `reflop_guards`, that resolves when the
        execute's guards have held, and the request does not wait for earlier
        guarded executes."""
        if self.guard_hook is not None and not guarded and env.WhichOneof("body") not in _NO_GUARD_WAIT:
            self.guard_hook()
        if self.closed:
            self._ensure_open()
        rid = next(self._ids)
        env.request_id = rid
        fut: Future = Future()
        if guarded:
            fut.reflop_guards = Future()
        check = None
        if stream:
            n = len(env.fetch.handles) if env.WhichOneof("body") == "fetch" else 0
            check = _StreamCheck(n, self.max_response_bytes)
        with self._lock:
            self._pending[rid] = (fut, [] if stream else None, check)
        if _syncs.on:
            _syncs.sent()
        try:
            self._send(env)
        except Exception as e:  # noqa: BLE001
            with self._lock:
                self._pending.pop(rid, None)
            fut.set_exception(e)
        return fut

    def request_stream(self, env: cpb.Envelope) -> Future:
        return self.request(env, stream=True)

    def call(self, env: cpb.Envelope, timeout: float | None = None) -> cpb.Envelope:
        return _syncs.wait(self.request(env), timeout)

    def upload(self, handle: bytes, meta, data) -> Future:
        """Stream one tensor; the future resolves on the final frame's reply.
        data: the tensor's bytes, any contiguous buffer (a view of the
        tensor's memory: it is read, never copied, and every chunk has been
        sent when this returns)."""
        if self.closed:
            self._ensure_open()
        rid = next(self._ids)
        fut: Future = Future()
        with self._lock:
            self._pending[rid] = (fut, None, None)
        if _syncs.on:
            _syncs.sent()
        view = memoryview(data).cast("B")
        sha = _Sha256(view)
        n = len(view)
        step = self.chunk_bytes
        off = 0
        while True:
            chunk = view[off:off + step]
            final = off + len(chunk) >= n
            u = cpb.UploadTensor(handle=handle, offset=off, final=final)
            if off == 0:
                u.meta.CopyFrom(meta)
            if final:
                u.sha256 = sha.digest()
            try:
                self._send_upload(rid, u, chunk)
            except Exception as e:  # noqa: BLE001
                with self._lock:
                    self._pending.pop(rid, None)
                fut.set_exception(e)
                return fut
            off += len(chunk)
            if final:
                break
        return fut

    def pack_chunk(self, c: dpb.PackChunk, data) -> Future:
        """request(Envelope(pack_chunk=c)) with c.data set to data, without
        copying data into the message (GH#206)."""
        if self.guard_hook is not None:
            self.guard_hook()
        if self.closed:
            self._ensure_open()
        rid = next(self._ids)
        fut: Future = Future()
        with self._lock:
            self._pending[rid] = (fut, None, None)
        if _syncs.on:
            _syncs.sent()
        try:
            self._send_pack_chunk(rid, c, data)
        except Exception as e:  # noqa: BLE001
            with self._lock:
                self._pending.pop(rid, None)
            fut.set_exception(e)
        return fut

    def reseed(self, seed: int) -> None:
        self.call(cpb.Envelope(reseed=cpb.Reseed(seed=seed)))
        self.effective_seed = seed

    def clear_guard_fence(self) -> None:
        """Acknowledge a failed guard: the worker runs requests again (ADR-124)."""
        self.call(cpb.Envelope(clear_guard_fence=cpb.ClearGuardFence()))

    def close(self, keep_checkpoint: bool = False) -> None:
        self.closed = True


_FRESH_KEYS: tuple | None = None


def _as_worker_process():
    """Run in-process worker code in the dispatch state of a worker process.

    A flush can start inside RemoteTensor.__torch_dispatch__ (x.cpu() does
    it). There PyTorch turns off the Conjugate, Negative, ZeroTensor and other
    dispatch keys, and the caller's dispatch and function modes stay active,
    so the worker's kernels would compute differently than they do in
    reflopd's worker (z.conj() + 0 came back unconjugated). The key sets are
    the ones a fresh thread starts with."""
    import contextlib

    import torch
    from torch.utils._python_dispatch import _disable_current_modes

    global _FRESH_KEYS
    if _FRESH_KEYS is None:
        got = []
        t = threading.Thread(target=lambda: got.append((torch._C._dispatch_tls_local_include_set(),
                                                         torch._C._dispatch_tls_local_exclude_set())))
        t.start()
        t.join()
        _FRESH_KEYS = got[0]
    stack = contextlib.ExitStack()
    stack.enter_context(torch._C._ForceDispatchKeyGuard(*_FRESH_KEYS))
    stack.enter_context(_disable_current_modes())
    stack.enter_context(torch._C.DisableTorchFunction())
    return stack


# Open in-process sessions by id: what reflopd's session table is to
# reflop.resume (LocalConnection.take_over).
_LOCAL_LIVE: dict = {}

# reflopd's refusal of CloseSession.require_checkpoint (holdCheckpoint, ADR-152).
NO_CHECKPOINT_TO_RECOVER = ("the Owner holds no checkpoint of this session to go back to (none was saved yet, or it "
                            "was dropped to free host RAM); the session keeps running")


_tuning_key: bytes | None = None


def _local_tuning_key() -> bytes:
    global _tuning_key
    env = os.environ.get("REFLOP_LOCAL_TUNING_KEY")
    if env:
        return bytes.fromhex(env)
    if _tuning_key is None:
        _tuning_key = os.urandom(32)
    return _tuning_key


def _local_tuning_file():
    """What reflopd passes a worker to load TunableOp results from: a file
    of its own (ADR-168). The connection drops it with the worker
    (_drop_tuning_file); one left at exit is removed then."""
    import atexit
    import tempfile

    from reflop_worker.tuning import LoadFile

    fd, path = tempfile.mkstemp(prefix="reflop-tunableop-", suffix=".csv")
    load = LoadFile(fd, path)
    atexit.register(_drop_tuning_file, load)
    return load


def _drop_tuning_file(load) -> None:
    if load is None:
        return
    load.close()
    try:
        os.unlink(load.path)
    except FileNotFoundError:
        pass


# What LocalConnection._native_baseline runs. sys.path is in the arguments; the
# WorkerInit and the request come on stdin, and the answer goes to stdout.
_BASELINE = """
import sys
sys.path[:] = sys.argv[2:]
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker._pb import worker_pb2 as wpb
from reflop_worker.core import Session
init, env = (sys.stdin.buffer.read(n) for n in (int(sys.argv[1]), -1))
worker, out = Session(wpb.WorkerInit.FromString(init)), []
worker.handle(cpb.Envelope.FromString(env), out.append)
worker.writer.close()
sys.stdout.buffer.write(out[0].SerializeToString())
"""


class LocalConnection(Connection):
    """Runs the reflop worker's request handling in-process.

    For tests and `reflop verify`: same validation and execution code as the
    server, with no network and no sandbox. Requires the worker package
    (server/worker) on sys.path. Snapshots and checkpoints go to a temporary
    directory, handled the way reflopd handles them (checkpoint_interval_s
    > 0 turns checkpoints on, as `reflopd checkpoints on` does).
    """

    def __init__(self, device: str = "cpu", seed: int = 0, limits=None, checkpoint_interval_s: int = 0,
                 numerics: dict | None = None) -> None:
        super().__init__()
        from reflop_worker._pb import capabilities_pb2 as kpb
        from reflop_worker._pb import graph_pb2 as gpb
        from reflop_worker._pb import worker_pb2 as wpb
        from reflop_worker.core import Session

        init = wpb.WorkerInit(seed=seed)
        if device == "cpu":
            init.device.kind = gpb.DEVICE_CPU
        else:
            init.device.kind = gpb.DEVICE_CUDA
            init.device.index = int(device.split(":")[1]) if ":" in device else 0
        init.limits.CopyFrom(limits or default_limits(kpb))
        init.numerics.tf32_cudnn = os.environ.get("REFLOP_LOCAL_TF32", "1") == "1"
        # reflopd turns CUDA graphs on by default (ADR-076); in-process, on request.
        init.cuda_graphs = os.environ.get("REFLOP_LOCAL_CUDA_GRAPHS") == "1"
        for k, v in (numerics or {}).items():
            setattr(init.numerics, k, v)
        # What `reflopd allow` would give the identity (ADR-167): nothing by
        # default, as on reflopd.
        allow = os.environ.get("REFLOP_LOCAL_ALLOW", "")
        init.owner_allowed.extend(a for a in allow.split(",") if a)
        # The key reflopd derives per identity to sign TunableOp results
        # (ADR-168): one per process here, or REFLOP_LOCAL_TUNING_KEY (hex)
        # for tests that read a results file in another process.
        init.tuning_key = _local_tuning_key()
        self._init = init
        self._on_cuda = init.device.kind == gpb.DEVICE_CUDA
        self.effective_seed = seed
        self._Session = Session
        self.worker = self._new_worker()
        self.gdevice = init.device
        with _as_worker_process():
            self.ready = self._worker_turn(lambda: self.worker.ready(wpb.SandboxReport()))
        self.numerics = self.ready.numerics
        self._wlock = threading.Lock()
        self.session_id = os.urandom(16)
        self.checkpoint_interval_s = int(checkpoint_interval_s or os.environ.get("REFLOP_LOCAL_CHECKPOINT_S", "0"))
        self._dir: str | None = None
        self._dead = False
        self._last_ckpt: float | None = None
        self._gen = 0
        # Tests of reflop.resume (ADR-075): a directory shared by the
        # connections of this process stands in for reflopd's state, and
        # detach() for a Guest process that went away without closing.
        self._shared = os.environ.get("REFLOP_LOCAL_STATE_DIR") or None
        self.attached = True
        _LOCAL_LIVE[self.session_id] = self

    def capabilities(self):
        from ._pb import capabilities_pb2 as kpb

        c = kpb.ServerCapabilities(protocol_versions=[1], opset_versions=[1],
                                   enabled_op_ids=self.ready.enabled_op_ids, capabilities=self.ready.capabilities)
        c.capabilities.extend(["snapshots", "checkpoints", "native_baseline", "keep_checkpoint", "require_checkpoint",
                               "owner_allow"])
        c.capabilities.extend("allow:" + a for a in self._init.owner_allowed)
        c.checkpoint_interval_s = self.checkpoint_interval_s
        c.devices.extend(self.ready.devices)
        c.limits.CopyFrom(self.worker.limits)
        c.numerics.CopyFrom(self.ready.numerics)
        return c

    # -------------------------------------------------------------- test hooks

    def kill_worker(self) -> None:
        """Tests: the worker dies; requests fail with SESSION_LOST until
        new_session()."""
        self._dead = True

    def _own_torch(self):
        """PyTorch's own torch.cuda while CUDA worker code runs, where the
        shim of `reflop run` has replaced it (shim.native, GH#422)."""
        import contextlib

        return sys.modules["reflop.shim"].native() if self._shim_installed() else contextlib.nullcontext()

    def _shim_installed(self) -> bool:
        shim = sys.modules.get("reflop.shim")
        return self._on_cuda and shim is not None and shim._installed

    def _new_worker(self):
        with _as_worker_process(), self._own_torch():
            return self._start_worker()

    def _start_worker(self):
        from . import _numerics
        from . import session as _s

        # Worker startup seeds PyTorch. Skip the client seed hook because this
        # worker lives in the same process as the client.
        prev = getattr(_s._seeding, "active", False)
        _s._seeding.active = True
        caller = _numerics.snapshot()
        try:
            from reflop_worker._pb import graph_pb2 as wgpb

            cuda = self._init.device.kind == wgpb.DEVICE_CUDA
            load = _local_tuning_file() if cuda else None
            try:
                worker = self._Session(self._init, tuning_load=load)
            except BaseException:
                _drop_tuning_file(load)
                raise
            # The worker this one replaces (recover, a new session) loads no more.
            _drop_tuning_file(getattr(self, "_tuning_load", None))
            self._tuning_load = load
            # The worker applied its numerics to the whole process (#18):
            # keep them for its requests and give the caller's back.
            self._worker_numerics = _numerics.snapshot()
            return worker
        finally:
            _numerics.restore(caller)
            _s._seeding.active = prev

    def _worker_turn(self, f):
        """Run f with the worker's numerics switches, then the caller's again.

        In reflopd every worker is a process with its own; here worker and
        caller share one process, so without the swap one in-process
        session's switches would apply to the caller's native code and to
        later in-process sessions (BUGS.md #18)."""
        from . import _numerics

        with self._own_torch():
            caller = _numerics.snapshot()
            _numerics.restore(self._worker_numerics)
            try:
                return f()
            finally:
                self._worker_numerics = _numerics.snapshot()
                _numerics.restore(caller)

    def new_session(self) -> None:
        with self._wlock:
            if self.closed:
                raise SessionLostError(cpb.ERROR_SESSION_LOST, "connection is closed")
            self.worker.writer.close()
            self.worker = self._new_worker()
            self.effective_seed = self._init.seed
            _LOCAL_LIVE.pop(self.session_id, None)
            self.session_id = os.urandom(16)
            _LOCAL_LIVE[self.session_id] = self
            self._dead = False
            self._last_ckpt = None

    def end_for_recovery(self) -> None:
        """As RemoteConnection.end_for_recovery: a running session without a
        checkpoint keeps running; new_session() then replaces the worker."""
        with self._wlock:
            if self.closed or self._dead:
                return
            if not os.path.exists(self._ckpt_path(self.session_id)):
                raise ReflopRemoteError(cpb.ERROR_UNKNOWN_SESSION, NO_CHECKPOINT_TO_RECOVER)
            self._dead = True

    def abandon_session(self, old: bytes) -> None:
        """As RemoteConnection.abandon_session; the next new_session()
        replaces the worker anyway."""
        with self._wlock:
            _LOCAL_LIVE.pop(self.session_id, None)
            self.session_id = old

    def detach(self) -> None:
        """Tests: the Guest process is gone without closing; the session waits."""
        self.attached = False

    def take_over(self, old: bytes) -> None:
        """As RemoteConnection.take_over, against this process's connections."""
        with self._wlock:
            self._drop_checkpoint()  # this session ends on purpose
        prev = _LOCAL_LIVE.get(old)
        if prev is not None and not prev.closed:
            if prev.attached:
                raise ReflopError("the earlier run's session is still connected to its process: stop that process "
                                  "first (if it has just died, try again in a minute)")
            prev.close(keep_checkpoint=True)
        self.new_session()

    def _drop_checkpoint(self) -> None:
        try:
            os.remove(self._ckpt_path(self.session_id))
        except FileNotFoundError:
            pass

    def close(self, keep_checkpoint: bool = False) -> None:
        with self._wlock:
            super().close()
            _LOCAL_LIVE.pop(self.session_id, None)
            _drop_tuning_file(getattr(self, "_tuning_load", None))
            self._tuning_load = None
            try:
                self.worker.writer.close()
            finally:
                if self._shared is not None:
                    if not keep_checkpoint:
                        self._drop_checkpoint()
                elif self._dir is not None:
                    import shutil

                    shutil.rmtree(self._dir, ignore_errors=True)

    # -------------------------------------------------------------- requests

    def _send(self, env: cpb.Envelope) -> None:
        which = env.WhichOneof("body")
        with self._wlock, _as_worker_process():
            if self.closed:
                raise SessionLostError(cpb.ERROR_SESSION_LOST, "connection is closed")
            if which in ("list_snapshots", "delete_snapshot", "describe_snapshot"):
                return self._admin(env, which)
            if which == "get_gpu_telemetry":  # reflopd runs nvidia-smi for it (ADR-167)
                if "gpu-info" not in self._init.owner_allowed:  # reflopd's order of checks
                    return self._error(env, cpb.ERROR_PERMISSION_DENIED, "the Owner has not allowed gpu-info")
                return self._error(env, cpb.ERROR_PROTOCOL, "GPU telemetry comes from a reflopd Owner; an in-process "
                                   "session has none")
            if self._dead:
                return self._error(env, cpb.ERROR_SESSION_LOST, "session lost: the worker died")
            if which in ("snapshot", "checkpoint"):
                return self._worker_turn(lambda: self._write(env, which))
            if which in ("restore", "recover_session"):
                return self._worker_turn(lambda: self._read(env, which))
            if which == "native_baseline" and self.worker.device.type == "cuda":
                return self._native_baseline(env)
            self._worker_turn(lambda: self.worker.handle(env, self._deliver))

    def _native_baseline(self, env) -> None:
        """Measure plain PyTorch on CUDA in a process of its own: with the
        reflop device registered, PyTorch's autograd cannot run a CUDA
        backward in this one (GH#418, GH#55). A worker session there answers
        as reflopd's would, with this session's settings."""
        import subprocess
        import sys

        import torch

        with self._own_torch():
            torch.cuda.synchronize(self.worker.device)  # the session's earlier work is not part of the time
            torch.cuda.empty_cache()  # the other process can use what this one only keeps
        init = self._init.SerializeToString()
        # -I: nothing in the environment may put reFLOP's torch.cuda shim there.
        p = subprocess.run([sys.executable, "-I", "-c", _BASELINE, str(len(init)), *sys.path],
                           input=init + env.SerializeToString(), capture_output=True)
        if p.returncode:
            why = p.stderr.decode(errors="replace").strip().splitlines() or [f"exit status {p.returncode}"]
            return self._error(env, cpb.ERROR_INTERNAL, f"the native baseline failed: {why[-1][:300]}")
        self._deliver(cpb.Envelope.FromString(p.stdout))

    def _error(self, env, code, msg) -> None:
        self._deliver(cpb.Envelope(request_id=env.request_id, end=True, error=cpb.Error(code=code, message=msg)))

    def _root(self) -> str:
        if self._dir is None:
            import tempfile

            self._dir = self._shared or tempfile.mkdtemp(prefix="reflop-local-snapshots-")
        os.makedirs(os.path.join(self._dir, ".checkpoints"), mode=0o700, exist_ok=True)
        return self._dir

    def _ckpt_path(self, sid: bytes) -> str:
        return os.path.join(self._root(), ".checkpoints", sid.hex() + ".safetensors")

    def _write(self, env, which) -> None:
        import time

        from reflop_worker._pb import worker_pb2 as wpb

        rid = env.request_id
        if which == "checkpoint":
            if self.checkpoint_interval_s <= 0:
                return self._error(env, cpb.ERROR_PERMISSION_DENIED, "the Owner has not enabled checkpoints on this server")
            if self._last_ckpt is not None and time.time() - self._last_ckpt < self.checkpoint_interval_s:
                return self._error(env, cpb.ERROR_RESOURCE_LIMIT, "the Owner allows one checkpoint every "
                                   f"{self.checkpoint_interval_s}s")
            final = self._ckpt_path(self.session_id)
            # Every in-process checkpoint goes to disk: a state that fills the
            # GPU is copied while requests wait (ADR-061), as reflopd allows.
            msg = wpb.SnapshotWrite(request_id=rid, checkpoint=True, tag=env.checkpoint.tag, generation=self._gen + 1,
                                    allow_stall=True)
        else:
            name = env.snapshot.name
            final = os.path.join(self._root(), name + ".safetensors")
            msg = wpb.SnapshotWrite(request_id=rid, handles=env.snapshot.handles, keys=env.snapshot.keys)
        tmp = final + ".tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        sid = self.session_id

        def cut(r, _n, _stall=False):
            self.worker.writer.on_go(wpb.SnapshotGo(request_id=r, proceed=True))

        def done(resp):
            body = resp.WhichOneof("body")
            ok = body == "snapshot_saved" or (body == "checkpoint_saved" and not resp.checkpoint_saved.skipped)
            if ok and sid == self.session_id:
                with open(tmp, "rb") as f:
                    os.fsync(f.fileno())
                os.replace(tmp, final)
                if body == "checkpoint_saved":
                    self._last_ckpt, self._gen = time.time(), resp.checkpoint_saved.generation
                else:
                    resp.snapshot_saved.name = env.snapshot.name
            else:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            self._deliver(resp)

        try:
            self.worker.snapshot_write(msg, fd, cut, done, lambda gate: gate.wait())
            if self._shim_installed() and self.worker.writer.thread is not None:
                # Its thread uses torch.cuda, which is the shim's again after this request.
                self.worker.writer.thread.join()
        except Exception as e:  # noqa: BLE001 - as the worker's main loop
            from reflop_worker.errors import ReflopError as WorkerError

            if os.path.exists(tmp):
                os.remove(tmp)
            if isinstance(e, WorkerError):
                return self._deliver(cpb.Envelope(request_id=rid, end=True, error=cpb.Error.FromString(
                    e.to_pb().SerializeToString())))
            raise

    def _read(self, env, which) -> None:
        import base64
        import json

        from reflop_worker._pb import worker_pb2 as wpb
        from reflop_worker.errors import ReflopError as WorkerError
        from reflop_worker.safetensors import RESERVED, SafetensorsError

        rid = env.request_id
        if which == "restore":
            path = os.path.join(self._root(), env.restore.name + ".safetensors")
            msg = wpb.SnapshotRead(request_id=rid, keys=env.restore.keys, handles=env.restore.handles)
        else:
            old = bytes(env.recover_session.from_session_id)
            path = self._ckpt_path(old)
            if not os.path.exists(path):
                return self._error(env, cpb.ERROR_UNKNOWN_SESSION, "no checkpoint of that session")
            try:
                hdr, meta = self._header(path)
            except (SafetensorsError, ValueError) as e:
                return self._error(env, cpb.ERROR_PROTOCOL, f"checkpoint file: {e}")
            keys = sorted(k for k in hdr if not k.startswith(RESERVED))
            msg = wpb.SnapshotRead(request_id=rid, keys=keys, handles=[bytes.fromhex(k) for k in keys], restore_rng=True)
        if not os.path.exists(path):
            return self._error(env, cpb.ERROR_PROTOCOL, "no such snapshot")
        fd = os.open(path, os.O_RDONLY)
        try:
            self.worker.snapshot_read(msg, fd)
        except WorkerError as e:
            return self._deliver(cpb.Envelope(request_id=rid, end=True, error=cpb.Error.FromString(
                e.to_pb().SerializeToString())))
        if which == "restore":
            return self._deliver(cpb.Envelope(request_id=rid, end=True, restored=cpb.Restored()))
        from reflop_worker import dtypes

        info = json.loads(meta)
        out = cpb.SessionRecovered(tag=base64.b64decode(info["tag"]), generation=info["generation"],
                                   created_unix=info["created_unix"])
        for k in keys:
            dt, shape, _b, _e = hdr[k]
            out.handles.append(bytes.fromhex(k))
            out.metas.add(dtype=dtypes.TORCH_TO_PB[dt], shape=list(shape))
        os.replace(path, self._ckpt_path(self.session_id))
        self._gen = info["generation"]  # as reflopd: the next checkpoint is numbered from the recovered one
        self._deliver(cpb.Envelope(request_id=rid, end=True, session_recovered=out))

    def _header(self, path):
        from reflop_worker.checkpoint import META_KEY
        from reflop_worker.safetensors import parse_header

        with open(path, "rb") as f:
            data = f.read()
        start, hdr = parse_header(memoryview(data), len(data), 1 << 40)
        meta = b""
        if META_KEY in hdr:
            _dt, _shape, b, e = hdr[META_KEY]
            meta = data[start + b:start + e]
        return hdr, meta

    def _admin(self, env, which) -> None:
        from reflop_worker import dtypes
        from reflop_worker.safetensors import RESERVED

        rid = env.request_id
        root = self._root()
        if which == "list_snapshots":
            out = cpb.SnapshotList()
            for n in sorted(os.listdir(root)):
                p = os.path.join(root, n)
                if n.endswith(".safetensors") and not n.startswith(".") and os.path.isfile(p):
                    st = os.stat(p)
                    out.snapshots.add(name=n[:-len(".safetensors")], bytes=st.st_size, created_unix=int(st.st_mtime))
            return self._deliver(cpb.Envelope(request_id=rid, end=True, snapshot_list=out))
        name = env.delete_snapshot.name if which == "delete_snapshot" else env.describe_snapshot.name
        path = os.path.join(root, name + ".safetensors")
        if "/" in name or name.startswith(".") or not os.path.exists(path):
            return self._error(env, cpb.ERROR_PROTOCOL, "no such snapshot")
        if which == "delete_snapshot":
            os.remove(path)
            return self._deliver(cpb.Envelope(request_id=rid, end=True, freed=cpb.Freed()))
        hdr, _ = self._header(path)
        out = cpb.SnapshotDescription(name=name, bytes=os.path.getsize(path))
        for k in sorted(hdr):
            if k.startswith(RESERVED):
                continue
            dt, shape, _b, _e = hdr[k]
            out.keys.append(k)
            out.metas.add(dtype=dtypes.TORCH_TO_PB[dt], shape=list(shape))
        return self._deliver(cpb.Envelope(request_id=rid, end=True, snapshot_description=out))


def default_limits(kpb):
    return kpb.Limits(
        max_frame_bytes=64 << 20, max_nodes=1_000_000, max_graph_inputs=65536, max_dims=16,
        max_tensor_numel=1 << 40, max_inline_tensor_bytes=1 << 20, max_constant_bytes=64 << 10,
        max_fetch_bytes=16 << 30, max_list_length=65536, upload_chunk_bytes=4 << 20,
        max_handles_per_session=1 << 22, max_graphs_per_session=65536, max_manifest_bytes=1 << 20)
