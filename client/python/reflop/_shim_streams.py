# SPDX-License-Identifier: Apache-2.0
"""torch.cuda streams and events under reflop run (ADR-160).

The session's worker runs every request on one CUDA stream, in the order the
Guest sent them. A Guest stream is therefore a name for the work submitted
while it was current, and every stream's work runs in submission order. A
program that orders its streams with events, wait_stream or synchronize gets
the results it gets natively: each dependency it can express points from
work submitted earlier to work submitted later, and that order always holds.
wait_event, wait_stream and record_stream have nothing left to do.

A stream or event marks a point in the session's request order.
query() is true, and synchronize() returns, once the Owner has answered
every request up to that point: the meaning torch.cuda.synchronize() has
under reflop run (ADR-112). An event made with enable_timing=True also
records a CUDA event on the worker: record() sends the ops queued before it,
and elapsed_time() asks the worker for the time between two such events.

PyTorch's CUDA stream classes wrap a native stream even when built from
explicit ids, and a Guest has no CUDA. The shim replaces torch.cuda.Stream
and torch.cuda.Event with subclasses of the generic torch.Stream and
torch.Event, which hold only ids. PyTorch's own current_stream,
default_stream, set_stream and stream() stay in place: they call the
torch._C bindings defined here.
"""

from __future__ import annotations

import threading
import weakref
from functools import wraps
from numbers import Integral

import torch

from . import _session_state as state
from .device import BACKEND
from .errors import ReflopError

CUDA = 1  # c10::DeviceType::CUDA, as torch.Stream.device_type reports it
# PyTorch keeps a pool of 32 streams per priority and hands them out in
# turn; priorities run from 0 (lowest) to -3, and others are clamped.
POOL = 32
PRIORITY_RANGE = (0, -3)
_RAW = "Native CUDA stream and event handles exist only in a local CUDA process."
# Stream ids from here on are green contexts' streams (_shim_green, ADR-170).
GREEN = 1 << 40
on_green = None  # _shim_green.switched, called when a thread's stream changes to or from one
green_owner = None  # _shim_green.owner: the context of a green stream id

_local = threading.local()
_pool_lock = threading.Lock()
_pool_next = [0] * (1 - PRIORITY_RANGE[1])


def _current_id() -> int:
    return getattr(_local, "stream", 0)


def _set_current(sid: int) -> None:
    old = getattr(_local, "stream", 0)
    _local.stream = sid
    if (old >= GREEN or sid >= GREEN) and on_green is not None:
        on_green(old, sid)


def _pool_id(priority) -> int:
    if not isinstance(priority, Integral):
        raise TypeError(f"priority must be an integer, got {type(priority).__name__}")
    level = min(max(-int(priority), 0), -PRIORITY_RANGE[1])
    with _pool_lock:
        k = _pool_next[level]
        _pool_next[level] = (k + 1) % POOL
    return 1 + level * POOL + k


def _priority(stream_id: int) -> int:
    if 1 <= stream_id <= POOL * (1 - PRIORITY_RANGE[1]):
        return -((stream_id - 1) // POOL)
    return 0


def _is_logical(stream) -> bool:
    return isinstance(stream, torch.Stream) and stream.device_type == CUDA


def install(ordinal, target_session, open_session, synchronize, in_bad_fork, fork_error) -> None:
    cuda, C = torch.cuda, torch._C
    native_stream, native_event = torch.Stream, torch.Event

    def check_stream(stream, what):
        if stream is None:
            return cuda.current_stream()
        if not isinstance(stream, torch.Stream):
            raise TypeError(f"{what} expects a torch.cuda.Stream, got {type(stream).__name__}")
        if not _is_logical(stream):
            raise ValueError(f"{what}: the stream is on {stream.device}, not the reFLOP CUDA device")
        return stream

    def live_session(sess):
        if in_bad_fork():
            raise RuntimeError(fork_error)
        return sess

    class Stream(native_stream):
        """A CUDA stream of the logical reFLOP device (ADR-160)."""

        def __new__(cls, device=None, priority=0, **kwargs):
            if "stream_id" in kwargs and "device_index" in kwargs:
                # How PyTorch rebuilds a stream it looked up by id.
                if kwargs.get("device_type", CUDA) != CUDA:
                    raise ValueError("torch.cuda.Stream needs a CUDA device type")
                ordinal(kwargs["device_index"])
                sid = int(kwargs["stream_id"])
            else:
                if kwargs:
                    raise TypeError(f"unexpected keyword arguments {sorted(kwargs)}")
                ordinal(device, negative_noop=True)
                sid = _pool_id(priority)
            self = super().__new__(cls, stream_id=sid, device_index=0, device_type=CUDA)
            if sid >= GREEN and green_owner is not None:
                # A green context's stream, also rebuilt from its id
                # (current_stream()): the wrapper keeps the context alive.
                self._green_context = green_owner(sid)
            return self

        @staticmethod
        def priority_range():
            return PRIORITY_RANGE

        @property
        def priority(self):
            return _priority(self.stream_id)

        def query(self) -> bool:
            sess = open_session()
            if sess is None:
                if in_bad_fork():
                    raise RuntimeError(fork_error)
                return True  # nothing was submitted
            return sess.reached(sess.mark())

        def synchronize(self) -> None:
            synchronize()

        def wait_event(self, event) -> None:
            event.wait(self)

        def wait_stream(self, stream) -> None:
            # Work submitted to `stream` before now comes first anyway.
            check_stream(stream, "torch.cuda.Stream.wait_stream")

        def record_event(self, event=None):
            if event is None:
                event = Event()
            event.record(self)
            return event

        def __enter__(self):
            prev = getattr(_local, "saved", None)
            if prev is None:
                prev = _local.saved = []
            old = _current_id()
            # A green context's stream saved here keeps its context alive
            # until it is current again (_shim_green, ADR-170).
            prev.append((old, green_owner(old) if old >= GREEN and green_owner is not None else None))
            _set_current(self.stream_id)
            return self

        def __exit__(self, *exc):
            sid, _keep = _local.saved.pop()
            _set_current(sid)
            return False

        def __eq__(self, o):
            return isinstance(o, Stream) and o.stream_id == self.stream_id

        def __hash__(self):
            return hash((self.stream_id, CUDA, 0))

        def __repr__(self):
            return f"<torch.cuda.Stream device=cuda:0 stream_id={self.stream_id} (reFLOP)>"

        @property
        def cuda_stream(self):
            raise ReflopError(f"torch.cuda.Stream.cuda_stream is unsupported under reflop run. {_RAW}")

        _as_parameter_ = cuda_stream

        def __cuda_stream__(self):
            raise ReflopError(f"torch.cuda.Stream.__cuda_stream__ is unsupported under reflop run. {_RAW}")

    class Event(native_event):
        """A CUDA event of the logical reFLOP device (ADR-160)."""

        def __new__(cls, enable_timing=False, blocking=False, interprocess=False, external=False):
            # The flags live here: PyTorch never records this event.
            self = super().__new__(cls, device="cpu")
            self._timing = bool(enable_timing)
            self._interprocess = bool(interprocess)
            self._mark = None
            self._sess = None
            self._wid = 0  # the worker's timing event, once recorded
            return self

        @classmethod
        def from_ipc_handle(cls, device, handle):
            raise ReflopError(f"torch.cuda.Event.from_ipc_handle is unsupported under reflop run. {_RAW}")

        def ipc_handle(self):
            raise ReflopError(f"torch.cuda.Event.ipc_handle is unsupported under reflop run. {_RAW}")

        @property
        def cuda_event(self):
            raise ReflopError(f"torch.cuda.Event.cuda_event is unsupported under reflop run. {_RAW}")

        _as_parameter_ = cuda_event

        @property
        def event_id(self):
            return 0

        @property
        def device(self):
            return None if self._mark is None else torch.device("cuda", 0)

        def _session(self):
            sess = self._sess() if self._sess is not None else None
            return None if sess is None else live_session(sess)

        def record(self, stream=None) -> None:
            check_stream(stream, "torch.cuda.Event.record")
            if self._timing and self._interprocess:
                raise RuntimeError("CUDA error: invalid argument (an interprocess event cannot keep time)")
            sess = live_session(target_session())
            if self._timing:
                state.check_events(sess, "torch.cuda.Event(enable_timing=True).record")
                if self._sess is None or self._sess() is not sess:
                    self._wid = state.new_event(sess, self)
                state.record_event(sess, self._wid)
            self._mark = sess.mark()
            self._sess = weakref.ref(sess)

        def wait(self, stream=None) -> None:
            # Work submitted after this call comes after the recorded work anyway.
            check_stream(stream, "torch.cuda.Event.wait")

        def query(self) -> bool:
            sess = self._session()
            return True if sess is None else sess.reached(self._mark)

        def synchronize(self) -> None:
            sess = self._session()
            if sess is not None:
                sess.synchronize(until=self._mark)

        def elapsed_time(self, end_event) -> float:
            if not isinstance(end_event, Event):
                raise TypeError(f"elapsed_time expects a torch.cuda.Event, got {type(end_event).__name__}")
            if not (self._timing and end_event._timing):
                raise ValueError("Both events must be created with argument 'enable_timing=True'.")
            if not (self._wid and end_event._wid):
                raise ValueError("Both events must be recorded before calculating elapsed time.")
            sess = self._session()
            if sess is None or end_event._session() is not sess:
                raise ReflopError("torch.cuda.Event.elapsed_time needs two events recorded in the same reFLOP session")
            return state.elapsed(sess, self._wid, end_event._wid)

        def __repr__(self):
            return "<torch.cuda.Event uninitialized>" if self._mark is None else "<torch.cuda.Event (reFLOP)>"

    Stream.__module__ = Event.__module__ = "torch.cuda.streams"
    Stream.__name__ = Stream.__qualname__ = "Stream"
    Event.__name__ = Event.__qualname__ = "Event"
    for mod in (cuda, cuda.streams):
        mod.Stream, mod.Event = Stream, Event

    # The bindings PyTorch's current_stream, default_stream and set_stream call.
    def get_current(device_index):
        ordinal(device_index, negative_noop=True)
        return (_current_id(), 0, CUDA)

    def get_default(device_index):
        ordinal(device_index, negative_noop=True)
        return (0, 0, CUDA)

    def set_current(stream_id, device_index, device_type):
        if device_type != CUDA:
            raise ValueError("torch.cuda.set_stream needs a CUDA stream")
        ordinal(device_index)
        _set_current(int(stream_id))

    for name, fn in (("_cuda_getCurrentStream", get_current), ("_cuda_getDefaultStream", get_default),
                     ("_cuda_setStream", set_current)):
        fn.__name__ = fn.__qualname__ = name
        setattr(C, name, fn)

    _install_accelerator(native_stream)
    _install_generic(native_stream, native_event, Stream, Event, ordinal)


def _remote(device) -> bool:
    if device is None:
        acc = torch.accelerator.current_accelerator(check_available=False)
        return acc is not None and acc.type in ("cuda", BACKEND)
    if isinstance(device, Integral):
        return True
    device = torch.device(device)
    return device.type in ("cuda", BACKEND)


def _install_accelerator(native_stream) -> None:
    accelerator = torch.accelerator
    current = getattr(accelerator, "current_stream", None)
    if current is not None:
        @wraps(current)
        def current_stream(device=None, /):
            if _remote(getattr(device, "device", device)):
                # An index goes to PyTorch's check: only 0 is the reFLOP device.
                return torch.cuda.current_stream(device if device is None or isinstance(device, Integral)
                                                 else _cuda_name(device))
            return current(device)

        accelerator.current_stream = current_stream
    set_current = getattr(accelerator, "set_stream", None)
    if set_current is not None:
        @wraps(set_current)
        def set_stream(stream, /):
            if _is_logical(stream):
                torch.cuda.set_stream(stream)
                return None
            return set_current(stream)

        accelerator.set_stream = set_stream


def _cuda_name(device):
    device = torch.device(device)
    return torch.device("cuda", device.index) if device.index is not None else torch.device("cuda")


class _Generic(type):
    """torch.Stream and torch.Event under the shim: a subclass whose
    isinstance and issubclass checks answer for the native class, so native
    streams and events still pass them."""

    def __instancecheck__(cls, obj):
        return isinstance(obj, cls.__native__)

    def __subclasscheck__(cls, sub):
        return issubclass(sub, cls.__native__)


def _install_generic(native_stream, native_event, Stream, Event, ordinal) -> None:
    class GenericStream(native_stream, metaclass=_Generic):
        __native__ = native_stream

        def __new__(cls, device=None, *, priority=0, **kwargs):
            if cls is GenericStream and not kwargs and _remote(device):
                return Stream(device if device is None or isinstance(device, Integral) else _cuda_name(device),
                              priority=priority)
            target = native_stream if cls is GenericStream else cls
            if kwargs:  # the stream_id form takes no device
                args = () if device is None else (device,)
                return native_stream.__new__(target, *args, **kwargs, **({"priority": priority} if priority else {}))
            return native_stream.__new__(target, device, priority=priority)

    class GenericEvent(native_event, metaclass=_Generic):
        __native__ = native_event

        def __new__(cls, device=None, *, enable_timing=False, blocking=False, interprocess=False):
            if cls is GenericEvent and _remote(device):
                if device is not None:
                    ordinal(device if isinstance(device, Integral) else _cuda_name(device))
                return Event(enable_timing=enable_timing, blocking=blocking, interprocess=interprocess)
            return native_event.__new__(native_event if cls is GenericEvent else cls, device,
                                        enable_timing=enable_timing, blocking=blocking, interprocess=interprocess)

    for cls, native in ((GenericStream, native_stream), (GenericEvent, native_event)):
        cls.__name__, cls.__qualname__, cls.__module__, cls.__doc__ = (
            native.__name__, native.__qualname__, native.__module__, native.__doc__)
    torch.Stream, torch.Event = GenericStream, GenericEvent
