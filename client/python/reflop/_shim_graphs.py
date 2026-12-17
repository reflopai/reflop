# SPDX-License-Identifier: Apache-2.0
"""torch.cuda graphs under reflop run (ADR-162).

A Guest has no CUDA, but reFLOP already records device work and sends it
later as one graph. A CUDA graph capture is that recording with the sending
left out: between capture_begin() and capture_end() the session records the
ops and runs nothing. capture_end() builds the recorded work into a reFLOP
graph, which instantiate() registers with the Owner's worker. replay() is one
Execute of it.

As natively, a replay reads the tensors the graph reads as they are at that
moment, and writes every tensor the capture wrote: the tensors it made (the
static outputs) and tensors made before it that it changed in place
(parameters, gradients, optimizer state). Capturing changes nothing: those
tensors keep the values they had before the capture until the first replay.
The tensors the capture made are zeros until then (natively, whatever their
memory held).

Inside a capture, reading a value on the host, synchronizing or seeding
raises, as native CUDA does ("operation not permitted when stream is
capturing"). A CPU tensor uploaded inside the capture becomes a constant of
the graph. Work submitted on any stream goes into the graph: every stream's
work runs on the worker's one stream (ADR-160). A graph keeps the tensors it
reads alive, and pools are accepted as tokens but never share memory, so a
replay never reads freed or reused memory. The graph must fit the Owner's
max_nodes.

graph debug data (debug_dump, get_graph_data) describes this reFLOP graph,
built on the Guest, not the worker's CUDA kernels. Graph annotations behave
as natively without cuda-bindings: is_available() is false and mark_kernels
records nothing.
"""

from __future__ import annotations

import functools
import gc
import itertools
import threading
import warnings
import weakref
from collections import OrderedDict

import torch

from . import _generators, _syncs
from . import _opset_generated as opset
from . import session as _session
from ._pb import compute_pb2 as cpb
from ._pb import graph_pb2 as gpb
from ._shim_streams import _current_id
from .capture import Captured
from .errors import ReflopError, SessionLostError
from .tensor import RemoteTensor, Storage, filled_value, value_of
from .trace import HANDLE, PB_TO_DTYPE, Trace, Value

_RAW = "Native CUDA graph handles exist only in a local CUDA process."
_MODES = ("global", "thread_local", "relaxed")
_STORE, _REBIND = cpb.OutputSpec.KIND_STORE, cpb.OutputSpec.KIND_REBIND
_lock = threading.Lock()
_active: Capture | None = None  # the capture underway: one per process, as natively
_set = Storage.set
_replay_locked = Captured._replay_locked
_pool_ids = itertools.count(1)
_graph_ids = itertools.count(1)
_OP_NAMES = {entry[0]: name for name, entry in opset.OPS.items()}

_READ = ("torch.cuda.graph: a capture cannot read a tensor's value on the host (.item(), .tolist(), .cpu(), "
         "print, a data-dependent size, or an op that runs on the client): the captured work does not run until "
         "replay(). Native CUDA raises 'operation not permitted when stream is capturing' here. Read the value "
         "after the capture and a replay.")
_WAIT = ("torch.cuda.graph: a capture cannot wait for device work (torch.cuda.synchronize(), a seed or RNG state, "
         "a timing event, reflop.capture): the captured work does not run until replay(). Native CUDA raises "
         "'operation not permitted when stream is capturing' here.")


def _graphs_attr(name):
    return getattr(torch.cuda.graphs, name, None)


def _pool_handle(pid) -> tuple:
    return getattr(torch.cuda, "_POOL_HANDLE", tuple)(pid)


def _memory_pool_used(graph, pid) -> None:
    from ._shim_memory import pool_used

    pool_used(graph, pid)


def capturing_graph():
    """The torch.cuda.CUDAGraph whose capture is underway on this thread's
    current stream, or None."""
    cap = _active
    if cap is None or cap is _RESERVED or _current_id() != cap.stream_id:
        return None
    owner = getattr(cap, "owner", None)
    return owner() if owner is not None else None


def _pool_id(pool):
    """The token a pool argument names (a pool handle, or a MemPool's id)."""
    if pool is None:
        return None
    pid = getattr(pool, "id", pool)
    if isinstance(pid, (tuple, list)) and len(pid) == 2 and all(isinstance(x, int) for x in pid):
        return (int(pid[0]), int(pid[1]))
    raise TypeError("pool must be a token from torch.cuda.graph_pool_handle() or CUDAGraph.pool(), "
                    f"got {type(pool).__name__}")


def _recording_set(st, value) -> None:
    """Storage.set while a capture is underway: remember the value a tensor
    made before the capture had at its first write, restored at the end."""
    cap = st.session.graph_capture
    if cap is not None and st.seq < cap.seq0 and id(st) not in cap.before:
        cap.before[id(st)] = (st, st.value)
    _set(st, value)


_NESTED = ("torch.cuda.CUDAGraph.replay: a graph cannot be replayed inside a CUDA graph capture under reflop run: "
           "it would run now, not at the capturing graph's replay().")


def _poison_unstored(st, h, fut) -> None:
    """A replay whose execute failed never stored the output it first gave
    handle h: reading it raises that error, rather than sending h on to the
    Owner, until the next replay stores it again."""
    e = fut.exception()
    if e is not None and st.handle == h:
        st.poison = e


def _too_long(limit: int) -> str:
    return (f"torch.cuda.graph: the capture recorded more than {limit} operations, the most the Owner's reflopd "
            "accepts in one graph (max_nodes). Capture a smaller part of the step.")


def _refuse_replay(self, sess, args, timed=False):
    """A reflop.capture replay while a CUDA graph capture is underway: it
    would run now, outside the graph."""
    cap = sess.graph_capture
    if cap is None:
        return _replay_locked(self, sess, args, timed)
    raise cap._refuse("torch.cuda.graph: a reflop.capture or reflop.gcapture step cannot run inside a CUDA graph "
                      "capture: its replay would run now, not at the graph's replay(). Call the step's function "
                      "itself inside the capture.")


def _reset(st, value) -> None:
    st.value = value
    st.version += 1
    st.view_cache.clear()
    if value is not None and value.kind != HANDLE:
        st.session.mark_dirty(st)


class Capture:
    """A capture underway on a session. Its flushes, reads and frees are
    refused or held, and the first write of each tensor made before it keeps
    the tensor's old value, which comes back when the capture ends."""

    def __init__(self, sess, stream_id: int, mode: str = "relaxed") -> None:
        self.sess = sess
        self.stream_id = stream_id
        self.mode = mode
        self.thread = threading.get_ident()
        self.seq0 = next(Storage._seq)  # storages from here on are the capture's own
        self.before: dict = {}  # id(storage) -> (storage, its value before the capture)
        self.error: BaseException | None = None  # the first refused call
        self.inner = False  # a flush of this module's own

    def install(self) -> None:
        sess = self.sess
        sess.graph_capture = self
        # Instance attributes, so the session's own methods carry no check
        # for a capture outside one.
        sess.flush = self._flush
        sess.fetch_handles = self._fetch_handles
        sess.maybe_flush = self._maybe_flush
        sess._send_frees = self._hold_frees
        Storage.set = _recording_set
        Captured._replay_locked = _refuse_replay

    def uninstall(self) -> None:
        sess = self.sess
        for name in ("flush", "fetch_handles", "maybe_flush", "_send_frees", "graph_capture"):
            sess.__dict__.pop(name, None)
        Storage.set = _set
        Captured._replay_locked = _replay_locked
        # The capture replaced the frees hook of the memory and green-context
        # modules (ADR-169, ADR-170): put back what the session needs.
        from ._shim_memory import update_hooks

        update_hooks(sess)

    def _refuse(self, message: str) -> ReflopError:
        e = ReflopError(message)
        if self.error is None:
            self.error = e
        return e

    def _flush(self, returns=None, plan=None, defer=False):
        if self.inner:
            return _session.Session.flush(self.sess, returns, plan, defer)
        raise self._refuse(_READ if returns else _WAIT)

    def _fetch_handles(self, handles, expect=None):
        raise self._refuse(_READ)

    def _maybe_flush(self) -> None:
        # A bound on the trace kept in memory. The built graph, which drops
        # dead nodes, is checked against the Owner's max_nodes at the end.
        sess = self.sess
        limit = max(_session.FLUSH_NODES, int(sess.limits.max_nodes or 0))
        if len(sess.trace) > limit:
            raise self._refuse(_too_long(limit))

    @staticmethod
    def _hold_frees(keep=None) -> list:
        return []  # sent when the capture ends: the graph may read a tensor dropped inside it

    def fill(self, st) -> None:
        """A lazily zero tensor read inside the capture. Made inside it, its
        zeros are part of the graph. Made before it, it is filled now, outside
        the graph, as if it had been used before the capture: a replay reads
        it rather than zeroing it."""
        sess = self.sess
        if st.seq >= self.seq0:
            _set(st, filled_value(sess, st.meta))
            return
        with sess.lock:
            trace, dirty = sess.trace, sess.dirty
            sess.trace, sess.dirty = Trace(), weakref.WeakSet()
            self.inner = True
            # The flush gives st its handle through Storage.set: that is not a
            # write of the capture's, so it must not be kept as st's old value.
            Storage.set = _set
            try:
                _set(st, filled_value(sess, st.meta))
                _session.Session.flush(sess)
            except BaseException:
                _reset(st, None)
                raise
            finally:
                Storage.set = _recording_set
                self.inner = False
                sess.trace, sess.dirty = trace, dirty

    def end(self, record: bool):
        """End the capture. With record, build the captured work into a graph
        and return (graph, graph hash, input sources, written storages,
        handles the graph keeps, recorded op count); the graph is None when
        no tensor the capture wrote is still alive. Without record, drop the
        work. Either way, the tensors made before the capture get back their
        old values."""
        global _active
        sess = self.sess
        with sess.lock:
            written = list(sess.dirty)
            nodes = len(sess.trace)
            # The generators the captured ops name: each replay draws from
            # them, so the graph keeps them alive, registered or not.
            self.generators = list({id(a[1]): a[1] for node in sess.trace.nodes for a in node.args
                                    if isinstance(a, tuple) and a and a[0] == "gen"}.values())
            plan: dict = {"record_only": True}
            built = None
            sources: list = []
            owned: list = []
            try:
                if record:
                    if self.error is not None:
                        raise ReflopError(
                            f"torch.cuda.CUDAGraph.capture_end: the capture failed: {self.error}") from self.error
                    self.inner = True
                    _session.Session.flush(sess, plan=plan)
                    limit = int(sess.limits.max_nodes or 0)
                    if limit and plan.get("built") is not None and len(plan["built"].graph.nodes) > limit:
                        raise ReflopError(_too_long(limit))
                    built = plan.get("built")
            finally:
                self.inner = False
                try:
                    if built is None and (len(sess.trace) or len(sess.dirty)):
                        sess.trace, sess.dirty = Trace(), weakref.WeakSet()
                        sess.epoch += 1
                    for st in written:
                        if id(st) not in self.before:
                            _reset(st, None if st.handle is None else Value(HANDLE, st.meta, handle=st.handle))
                    for st, value in self.before.values():
                        _reset(st, value)
                    self.before.clear()
                    if built is not None:
                        sources, owned = self._inputs(built)
                finally:
                    self.uninstall()
                    with _lock:
                        _active = None
                    sess._send_frees()
        owners = [st for st, _ in plan.get("owners", ())] if built is not None else []
        return built, sources, owners, owned, nodes

    def _inputs(self, built) -> tuple[list, list]:
        """How each graph input is bound at a replay: a tensor's current
        handle, a handle the graph keeps (its tensor was dropped inside the
        capture), or a constant."""
        sess = self.sess
        sources, owned = [], []
        for v in built.input_values:
            if v.kind != HANDLE:
                sources.append(("value", v))
                continue
            st = sess.storages.get(v.handle)
            if st is not None and st.handle == v.handle:
                sources.append(("storage", st))
                continue
            # Natively a use after free; the graph keeps the tensor instead.
            try:
                sess.pending_free.remove(v.handle)
            except ValueError:
                pass
            owned.append(v.handle)
            sources.append(("handle", v.handle))
        return sources, owned


class _Retained:
    """Destroy callbacks, retained objects and kept handles of one capture
    cycle. It holds no reference to its graph, so its finalizer can fire."""

    def __init__(self) -> None:
        self.callbacks: OrderedDict = OrderedDict()
        self.objects: OrderedDict = OrderedDict()
        self.sync = False
        self.last = None  # the last replay's request
        self.sess = None  # weakref to the session of the kept handles
        self.owned: list = []
        self.cap = None  # the capture underway, ended if the graph is dropped during it
        self.fired = False

    def fire(self) -> None:
        if self.fired:
            return
        self.fired = True
        cap, self.cap = self.cap, None
        if cap is not None and _active is cap:
            try:
                cap.end(record=False)
            except Exception:  # noqa: BLE001 - a finalizer must not raise
                pass
        # Every request runs in order on the worker's one stream, so the
        # memory a callback releases is freed after the replay, whatever the
        # GPU's progress (ADR-162): waiting for the answer is enough.
        if self.sync and self.last is not None:
            try:
                _syncs.wait(self.last)
            except Exception:  # noqa: BLE001 - reported by the session's next call
                pass
        for cb in list(self.callbacks.values()):
            try:
                cb()
            except Exception:  # noqa: BLE001 - as natively: one failure does not stop the rest
                pass
        self.callbacks.clear()
        self.objects.clear()
        sess = self.sess() if self.sess is not None else None
        if sess is not None:
            for h in self.owned:
                sess.release(h)
        self.owned = []


def _run_global(name: str, graph) -> None:
    registry, run = _graphs_attr(name), _graphs_attr("_run_global_hooks")
    if registry and run is not None:
        run(registry, graph)


def _destroy_hooks() -> None:
    run = _graphs_attr("_run_graph_destroy_hooks")
    if run is not None:
        run(set())  # no annotation ids: annotations are never recorded


def _hook(registry: OrderedDict, fn):
    from torch.utils.hooks import RemovableHandle

    handle = RemovableHandle(registry)
    registry[handle.id] = fn
    return handle


def install(target_session, open_session, in_bad_fork, fork_error) -> None:
    cuda = torch.cuda
    graphs = cuda.graphs

    class CUDAGraph:
        """A CUDA graph of the logical reFLOP device (ADR-162)."""

        def __new__(cls, keep_graph: bool = False, *args, **kwargs):
            self = super().__new__(cls)
            self._keep_graph = bool(keep_graph)
            self._state = "empty"  # "capturing", "captured"
            self._template = False  # the captured graph is kept (debug_dump, get_graph_data)
            self._exec = False  # instantiated
            self._id = next(_graph_ids)
            self._own_pool = (next(_pool_ids), 0)
            self._pool = self._own_pool
            self._retained_pools: list = []
            self._cap = None
            self._stream = 0
            self._clear()
            self._capture_start_hooks = OrderedDict()
            self._capture_end_hooks = OrderedDict()
            self._post_instantiate_hooks = OrderedDict()
            self._replay_start_hooks = OrderedDict()
            self._replay_end_hooks = OrderedDict()
            self._retained_finalizer = None
            self._arm_retained()
            return self

        def __init__(self, keep_graph: bool = False, *args, **kwargs) -> None:
            pass

        def _clear(self) -> None:
            self._sess = None
            self._graph = None
            self._hash = None
            self._sources: list = []
            self._owners: list = []
            self._generators: list = []  # the generators the captured ops name
            self._stores: list = []  # (storage, handle, request) of outputs first stored by a replay

        def _arm_retained(self) -> None:
            self._retained = _Retained()
            self._retained_finalizer = weakref.finalize(self, self._retained.fire)
            self.register_destroy_callback(_destroy_hooks)

        def _live(self):
            if in_bad_fork():
                raise RuntimeError(fork_error)
            return self._sess

        # ------------------------------------------------------------ hooks

        def register_capture_start_hook(self, hook):
            return _hook(self._capture_start_hooks, hook)

        def register_capture_end_hook(self, hook):
            return _hook(self._capture_end_hooks, hook)

        def register_post_instantiate_hook(self, hook):
            return _hook(self._post_instantiate_hooks, hook)

        def register_replay_start_hook(self, hook):
            return _hook(self._replay_start_hooks, hook)

        def register_replay_end_hook(self, hook):
            return _hook(self._replay_end_hooks, hook)

        def register_destroy_callback(self, cb, *, synchronize_before_release: bool = False):
            if synchronize_before_release:
                self._retained.sync = True
            return _hook(self._retained.callbacks, cb)

        def retain_object(self, obj, *, synchronize_before_release: bool = False):
            if synchronize_before_release:
                self._retained.sync = True
            return _hook(self._retained.objects, obj)

        def register_generator_state(self, state_or_generator) -> None:
            # Each replay is an execute of the captured graph, whose random
            # ops name their generator (ADR-171): the worker's generator
            # advances on every replay, as a registered one does natively,
            # registered or not. The graph keeps it alive, as natively.
            device = getattr(state_or_generator, "device", None)
            if not isinstance(state_or_generator, torch._C.Generator) or not isinstance(device, torch.device):
                raise TypeError("register_generator_state expects a torch.Generator")
            if device.type != "cuda" and not _generators.is_remote(state_or_generator):
                raise RuntimeError(f"Expected a 'cuda' device type for generator but found '{device.type}'")
            self.__dict__.setdefault("_registered_generators", []).append(state_or_generator)

        # ------------------------------------------------------------ capture

        def capture_begin(self, pool=None, capture_error_mode: str = "global", check_input_liveness: bool = False):
            global _active
            if capture_error_mode not in _MODES:
                raise RuntimeError("Unknown capture error mode. Expected `global`, `thread_local`, or `relaxed`, "
                                   f"got {capture_error_mode}")
            if self._state != "empty":
                raise RuntimeError("This CUDAGraph instance already owns a captured graph. To capture a new "
                                   "graph, create a new instance or call reset() first.")
            pid = _pool_id(pool)
            if in_bad_fork():
                raise RuntimeError(fork_error)
            sess = target_session()
            if sess.upload_log is not None or sess.gcap_rec is not None:
                raise ReflopError("torch.cuda.CUDAGraph.capture_begin: a CUDA graph cannot be captured inside a "
                                  "step that reflop.capture or reflop.gcapture is recording.")
            sess.confirm_guards()  # not under the lock: a failed guard's rerun takes it on another thread
            with _lock:
                if _active is not None:
                    raise RuntimeError("Another CUDA graph capture is underway. Only one capture may be underway "
                                       "at a time.")
                _active = _RESERVED
            try:
                with sess.lock:
                    sess.flush()  # earlier work runs now, not at replay
                    cap = Capture(sess, _current_id(), capture_error_mode)
                    cap.install()
            except BaseException:
                with _lock:
                    _active = None
                raise
            with _lock:
                _active = cap
            self._cap, self._sess, self._state, self._stream = cap, sess, "capturing", cap.stream_id
            self._retained.cap = cap
            cap.owner = weakref.ref(self)
            self._pool = pid if pid is not None else self._own_pool
            if pid is not None:
                _memory_pool_used(self, pid)
            try:
                _run_global("_global_capture_start_hooks", self)
                for hook in list(self._capture_start_hooks.values()):
                    hook(self)
            except BaseException:
                self._abort()
                raise

        def _abort(self) -> None:
            """Drop a capture that failed or raised."""
            cap = self._cap
            try:
                if cap is not None:
                    self._cap = self._retained.cap = None
                    cap.end(record=False)
            finally:
                self._clear()
                self._state = "empty"
                self._retained_pools = []  # a failed capture holds no pool

        def capture_end_pre(self) -> None:
            cap = self._cap
            if self._state != "capturing" or cap is None:
                raise RuntimeError("capture_end called without a capture underway (call capture_begin first)")
            if _current_id() != cap.stream_id:
                raise RuntimeError("Capture must end on the same stream it began on.")
            if cap.mode != "relaxed" and threading.get_ident() != cap.thread:
                # cudaErrorStreamCaptureWrongThread, natively.
                raise RuntimeError(f"A capture in capture_error_mode={cap.mode!r} must end on the thread that began "
                                   "it.")
            self._cap = self._retained.cap = None
            try:
                built, sources, owners, owned, nodes = cap.end(record=True)
            except BaseException:
                self._clear()
                self._state = "empty"
                self._retained_pools = []
                raise
            if built is not None:
                self._graph, self._hash = built.graph, built.graph_hash
            self._sources, self._owners = sources, owners
            self._generators = cap.generators
            self._retained.sess = weakref.ref(self._sess)
            self._retained.owned.extend(owned)
            self._state, self._template, self._exec = "captured", True, False
            if nodes == 0:
                warnings.warn("The CUDA Graph is empty. This usually means that the graph was attempted to be "
                              "captured on wrong device or stream.", UserWarning, stacklevel=2)

        def capture_end_post(self) -> None:
            if self._state != "captured":
                raise RuntimeError("capture_end_post called without a finished capture")
            if not self._keep_graph:
                if not self._exec:
                    raise RuntimeError("capture_end_post: the graph must be instantiated first when keep_graph=False")
                self._template = False

        def capture_end(self) -> None:
            self.capture_end_pre()
            _run_global("_global_capture_end_hooks", self)
            for hook in list(self._capture_end_hooks.values()):
                hook(self)
            if not self._keep_graph:
                self.instantiate()
            self.capture_end_post()

        def instantiate(self) -> None:
            if self._state != "captured":
                raise RuntimeError("instantiate called without a preceding successful capture")
            if self._keep_graph and not self._template:
                raise RuntimeError("instantiate: the captured graph is gone")
            sess = self._live()
            if self._graph is not None:
                with sess.lock:
                    if self._hash not in sess.registered:
                        sess.register_graph(self._graph, self._hash)
            self._exec = True
            _run_global("_global_instantiate_hooks", self)
            for hook in list(self._post_instantiate_hooks.values()):
                hook(self)

        @property
        def _has_graph_exec(self) -> bool:
            return self._exec

        def replay(self) -> None:
            if self._state != "captured":
                raise RuntimeError("Called CUDAGraph::replay without a preceding successful capture.")
            cap = getattr(self._sess, "graph_capture", None)
            if cap is not None:
                raise cap._refuse(_NESTED)  # before instantiate() and the hooks see a replay
            if not self._exec:
                self.instantiate()
            _run_global("_global_replay_start_hooks", self)
            for hook in list(self._replay_start_hooks.values()):
                hook(self)
            try:
                if self._graph is not None:
                    self._execute(self._live())
            finally:
                _run_global("_global_replay_end_hooks", self)
                for hook in list(self._replay_end_hooks.values()):
                    hook(self)

        def _execute(self, sess):
            sess.confirm_guards()  # not under the lock (see capture_begin)
            with sess.lock:
                cap = sess.graph_capture
                if cap is not None:
                    raise cap._refuse(_NESTED)
                if len(sess.trace) or len(sess.dirty):
                    sess.flush()  # work submitted before the replay runs before it
                sess.raise_async()
                if self._hash not in sess.registered:
                    sess.register_graph(self._graph, self._hash)  # a new worker (reflop.recover)
                for st, h, fut in self._stores:
                    # A replay that failed never stored its new outputs: store them again.
                    if fut.done() and fut.exception() is not None and st.handle == h:
                        st.handle = None
                        st.poison = None
                        _reset(st, None)
                self._stores = [e for e in self._stores if not e[2].done()]
                for st in self._owners:
                    if st.lost:
                        raise SessionLostError(18, st.lost)
                values = [self._bind(sess, kind, x) for kind, x in self._sources]
                ex = cpb.Execute(graph_hash=self._hash)
                temp = sess.bind_inputs(ex, values)  # before any raise: its uploads are freed below
                stored = []
                for st in self._owners:
                    h = st.handle
                    if h is None:
                        h = sess.new_handle()
                        stored.append((st, h))
                        ex.outputs.add(kind=_STORE, handle=h)
                    else:
                        ex.outputs.add(kind=_REBIND, handle=h)
                sess.send_frees_before(ex)
                fut = sess.conn.request(cpb.Envelope(execute=ex))
                self._retained.last = fut  # in submission order, for synchronized destroy callbacks
                sess._track(fut, "execute")
                sess.stats["executes"] += 1
                for st, h in stored:
                    st.handle = h
                    self._stores.append((st, h, fut))
                for st in self._owners:
                    st.value = Value(HANDLE, st.meta, handle=st.handle)
                    st.poison = None
                    st.version += 1
                    st.view_cache.clear()
                for st, h in stored:
                    # After the poison is cleared: a request that already failed runs the callback at once.
                    fut.add_done_callback(functools.partial(_poison_unstored, st, h))
                sess.pending_free.extend(temp)
                sess._send_frees()
                return fut

        @staticmethod
        def _bind(sess, kind, x) -> Value:
            if kind == "value":
                return x
            if kind == "handle":
                return Value(HANDLE, None, handle=x)
            st = x
            if st.lost:
                raise SessionLostError(18, st.lost)
            if st.poison is not None:
                raise st.poison
            v = st.value
            if v is None or v.kind != HANDLE:
                v = value_of(RemoteTensor(st.meta, st))
                if v.kind != HANDLE:
                    sess.flush()
                    v = st.value
            return Value(HANDLE, None, handle=v.handle)

        def reset(self) -> None:
            if self._state == "capturing":
                self._abort()
            self._retained.fire()
            if self._retained_finalizer is not None:
                self._retained_finalizer.detach()
            self._arm_retained()
            self._clear()
            self._state, self._template, self._exec = "empty", False, False
            self._pool = self._own_pool
            self._retained_pools = []  # natively a reset gives its pools back

        # ------------------------------------------------------------ pools

        def pool(self):
            return _pool_handle(self._pool)

        def pools(self) -> list:
            return [_pool_handle(p) for p in (self._pool, *self._retained_pools)]

        def _retain_pool(self, pool) -> None:
            pid = _pool_id(pool)
            if pid is None:
                raise RuntimeError("CUDAGraph._retain_pool expected a memory pool")
            self._retained_pools.append(pid)
            _memory_pool_used(self, pid)

        def _holds_pool(self, pid) -> bool:
            """Whether this graph holds pool pid (torch.cuda.MemPool.use_count)."""
            return self._state != "empty" and (self._pool == pid or pid in self._retained_pools)

        # ------------------------------------------------------------ debug (the Guest's reFLOP graph)

        def enable_debug_mode(self) -> None:
            self._keep_graph = True

        def _kept(self, api: str) -> gpb.Graph:
            if self._state != "captured" or not self._template:
                raise RuntimeError(
                    f"{api} needs the captured graph: create the CUDAGraph with keep_graph=True (or call "
                    "enable_debug_mode() before the capture), or call it from a capture-end hook.")
            return self._graph if self._graph is not None else gpb.Graph()

        def debug_dump(self, debug_path: str, *, verbose: bool = True) -> None:
            text = _dot(self._kept("debug_dump"), self._hash, verbose)
            with open(debug_path, "w", encoding="utf-8") as f:
                f.write(text)

        def get_graph_data(self) -> dict:
            g = self._kept("get_graph_data")
            if not self._exec:
                raise RuntimeError("get_graph_data needs an instantiated graph: call instantiate() first")
            return _graph_data(g, self._id)

        def raw_cuda_graph(self):
            raise ReflopError(f"torch.cuda.CUDAGraph.raw_cuda_graph is unsupported under reflop run. {_RAW}")

        def raw_cuda_graph_exec(self):
            raise ReflopError(f"torch.cuda.CUDAGraph.raw_cuda_graph_exec is unsupported under reflop run. {_RAW}")

    CUDAGraph.__module__ = "torch.cuda.graphs"
    CUDAGraph.__qualname__ = CUDAGraph.__name__ = "CUDAGraph"

    class graph:
        """torch.cuda.graph for the logical reFLOP device (ADR-162)."""

        default_capture_stream = None

        def __init__(self, cuda_graph, pool=None, stream=None, capture_error_mode: str = "global",
                     enable_annotations: bool = False, annotation_config=None, check_input_liveness: bool = False):
            parse = _graphs_attr("_parse_annotation_config")
            self._annotation_config = parse(annotation_config) if parse is not None else dict(annotation_config or {})
            if stream is None and type(self).default_capture_stream is None:
                type(self).default_capture_stream = cuda.Stream()
            pid = _pool_id(pool)
            self.pool = () if pid is None else (pid,)
            self.capture_stream = stream if stream is not None else type(self).default_capture_stream
            self.stream_ctx = cuda.stream(self.capture_stream)
            self.cuda_graph = cuda_graph
            self.capture_error_mode = capture_error_mode
            self._enable_annotations = enable_annotations
            self.check_input_liveness = check_input_liveness

        def __enter__(self) -> None:
            cuda.synchronize()
            if getattr(getattr(torch.compiler, "config", None), "force_cudagraph_gc", False):
                gc.collect()
            cuda.empty_cache()
            if self._enable_annotations:
                _check_annotations(self._annotation_config)
            self.stream_ctx.__enter__()
            try:
                self.cuda_graph.capture_begin(*self.pool, capture_error_mode=self.capture_error_mode,
                                              check_input_liveness=self.check_input_liveness)
            except BaseException:
                self.stream_ctx.__exit__(None, None, None)
                raise

        def __exit__(self, *args) -> None:
            try:
                if args[0] is not None and getattr(self.cuda_graph, "_state", None) == "capturing":
                    try:
                        self.cuda_graph._abort()
                    except Exception:  # noqa: BLE001 - the error inside the capture is the one to report
                        pass
                else:
                    self.cuda_graph.capture_end()
            finally:
                self.stream_ctx.__exit__(*args)

    graph.__module__ = "torch.cuda.graphs"

    def is_current_stream_capturing() -> bool:
        cap = _active
        return cap is not None and cap is not _RESERVED and _current_id() == cap.stream_id

    def is_capturing(self) -> bool:
        """Stream.is_capturing(): whether a capture is underway on this
        stream. torch 2.15's optimizers ask it of the current stream on every
        step()."""
        cap = _active
        return cap is not None and cap is not _RESERVED and self.stream_id == cap.stream_id

    cuda.Stream.is_capturing = is_capturing

    def graph_pool_handle():
        return _pool_handle((0, next(_pool_ids)))

    def make_graphed_callables(callables, sample_args, num_warmup_iters: int = 3, allow_unused_input: bool = False,
                               pool=None, capture_error_mode: str = "global", enable_annotations: bool = False):
        return _make_graphed_callables(callables, sample_args, num_warmup_iters, allow_unused_input, pool,
                                       capture_error_mode, enable_annotations)

    for ns in (cuda, graphs):
        ns.CUDAGraph = CUDAGraph
        ns.graph = graph
        ns.is_current_stream_capturing = is_current_stream_capturing
        ns.graph_pool_handle = graph_pool_handle
        ns.make_graphed_callables = make_graphed_callables
    graphs._cuda_isCurrentStreamCapturing = is_current_stream_capturing
    torch._C._cuda_isCurrentStreamCapturing = is_current_stream_capturing

    accelerator = getattr(torch.accelerator, "Graph", None)
    if accelerator is not None:
        class Graph(CUDAGraph):
            """torch.accelerator.Graph on the logical reFLOP device."""

            def __new__(cls, keep_graph: bool = False, *, pool=None, capture_error_mode: str = "default"):
                return super().__new__(cls, keep_graph)

            def __init__(self, keep_graph: bool = False, *, pool=None, capture_error_mode: str = "default") -> None:
                self.graph_pool = pool
                self.capture_error_mode = capture_error_mode

            def capture_begin(self) -> None:
                mode = "global" if self.capture_error_mode == "default" else self.capture_error_mode
                super().capture_begin(pool=self.graph_pool, capture_error_mode=mode)

            def __enter__(self):
                self.capture_begin()
                return self

            def __exit__(self, *args) -> None:
                if args[0] is not None and self._state == "capturing":
                    try:
                        self._abort()
                    except Exception:  # noqa: BLE001 - the error inside the capture is the one to report
                        pass
                else:
                    self.capture_end()

        Graph.__module__ = "torch.accelerator.graphs"
        Graph.__qualname__ = Graph.__name__ = "Graph"
        torch.accelerator.Graph = Graph
        if hasattr(torch.accelerator, "graphs"):
            torch.accelerator.graphs.Graph = Graph

    annotations = getattr(cuda, "graph_annotations", None)
    if annotations is not None and hasattr(annotations, "is_available"):
        # Natively without cuda-bindings: mark_kernels records nothing.
        def is_available() -> bool:
            return False

        annotations.is_available = is_available
        private = getattr(cuda, "_graph_annotations", None)
        if private is not None:
            private.is_available = is_available


class _Reserved:
    stream_id = -1


_RESERVED = _Reserved()  # a capture_begin between its check and its install


def _check_annotations(config: dict) -> None:
    """torch.cuda.graph(enable_annotations=True) where annotations are not
    available: the capture records none, and the options that need CUPTI
    raise as they do natively."""
    if config.get("key_by") == "source":
        raise RuntimeError(
            "annotation_config={'key_by': 'source'} keeps annotations keyed to the capture graph, which needs a "
            "consumer reading CUPTI's sourceGraphNodeId (CUPTI >= 13.4) and a CUDA driver >= 13.4 or an "
            "equivalent cuda-compat. Use 'auto' to fall back to the exec graph instead.")
    stacks = config.get("record_py_stacks", False)
    if config.get("backend") == "cupti" or stacks:
        if torch._C._is_multithreading_enabled():
            raise RuntimeError(
                "The CUPTI annotation backend requires single-threaded autograd, so that graph nodes are created "
                "on the capturing thread and attributed to the right mark_kernels scope. Wrap the capture in "
                "torch.autograd.grad_mode.set_multithreading_enabled(False).")
        reason = "record_py_stacks=True" if stacks else "backend='cupti'"
        fallback = ("Disable record_py_stacks and use backend='auto' to capture without stacks." if stacks
                    else "Use backend='auto' to fall back to the dependent-edge walk.")
        raise RuntimeError(
            f"{reason} could not register CUPTI node-creation callbacks. This requires cupti-python, CUPTI >= 13.3, "
            "and a CUPTI subscription not already held by another profiler (e.g. Kineto or Nsight Systems). "
            + fallback)


# ---------------------------------------------------------------- debug data


def _ref_name(r: gpb.ValueRef) -> str:
    if r.WhichOneof("ref") == "node_output":
        return f"n{r.node_output.node}"
    return f"in{r.graph_input}"


def _arg_refs(arg: gpb.Arg) -> list:
    which = arg.WhichOneof("value")
    if which == "tensor":
        return [arg.tensor]
    if which == "tensors":
        return [r for r in arg.tensors.items if r.WhichOneof("ref") is not None]
    return []


def _meta_text(meta: gpb.TensorMeta) -> str:
    dt = PB_TO_DTYPE.get(meta.dtype)
    name = str(dt).removeprefix("torch.") if dt is not None else gpb.DType.Name(meta.dtype)
    return f"{name}[{', '.join(str(d) for d in meta.shape)}]"


def _arg_text(arg: gpb.Arg) -> str:
    which = arg.WhichOneof("value")
    if which in ("tensor", "tensors"):
        return ", ".join(_ref_name(r) for r in _arg_refs(arg)) or "None"
    if which is None or which == "none":
        return "None"
    if which in ("ints", "floats", "bools"):
        return "[" + ", ".join(str(x) for x in getattr(arg, which).values) + "]"
    if which == "dtype":
        dt = PB_TO_DTYPE.get(arg.dtype)
        return str(dt) if dt is not None else gpb.DType.Name(arg.dtype)
    if which in ("i", "f", "b", "enum_code"):
        return str(getattr(arg, which))
    if which == "complex":
        return str(complex(arg.complex.real, arg.complex.imag))
    return which


def _esc(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _dot(g: gpb.Graph, graph_hash, verbose: bool) -> str:
    """Graphviz DOT of a reFLOP graph: its inputs, its ops in order and the
    values they read, and its outputs (the tensors a replay writes)."""
    title = "reFLOP graph" + (f" {graph_hash.hex()[:16]}" if graph_hash else " (empty)")
    lines = ["digraph reflop_graph {", f'  label="{_esc(title)}";', "  node [fontname=monospace];"]
    kinds = {gpb.GraphInput.KIND_TENSOR: "tensor", gpb.GraphInput.KIND_SCALAR: "scalar",
             gpb.GraphInput.KIND_DATASET_REF: "dataset", gpb.GraphInput.KIND_GENERATOR: "generator"}
    for i, gi in enumerate(g.inputs):
        label = f"input {i}: {kinds.get(gi.kind, 'value')}"
        if verbose:
            label += f"\n{_meta_text(gi.meta)}"
        lines.append(f'  in{i} [shape=box, label="{_esc(label)}"];')
    for n, node in enumerate(g.nodes):
        label = f"{n}: {_OP_NAMES.get(node.op_id, f'op {node.op_id}')}"
        if verbose and node.args:
            label += "\n(" + ", ".join(_arg_text(a) for a in node.args) + ")"
        lines.append(f'  n{n} [label="{_esc(label)}"];')
        seen = set()
        for a in node.args:
            for r in _arg_refs(a):
                src = _ref_name(r)
                if src not in seen:
                    seen.add(src)
                    lines.append(f"  {src} -> n{n};")
    for o, r in enumerate(g.outputs):
        label = f"output {o}"
        if verbose and o < len(g.output_meta):
            label += f"\n{_meta_text(g.output_meta[o])}"
        lines.append(f'  out{o} [shape=box, label="{_esc(label)}"];')
        lines.append(f"  {_ref_name(r)} -> out{o};")
    lines.append("}")
    return "\n".join(lines) + "\n"


def _graph_data(g: gpb.Graph, graph_id: int) -> dict:
    """get_graph_data's layout, one node per reFLOP op. kernel_name is the
    op's name; the launch fields of a CUDA kernel are None."""
    nodes = []
    edges = []
    for n, node in enumerate(g.nodes):
        deps = []
        for a in node.args:
            for r in _arg_refs(a):
                if r.WhichOneof("ref") == "node_output" and r.node_output.node not in deps:
                    deps.append(r.node_output.node)
        nodes.append({
            "index": n, "node_type": "kernel", "tools_id": (graph_id << 32) | n, "graph_id": graph_id,
            "node_id": n, "kernel_name": _OP_NAMES.get(node.op_id), "grid_dim": None, "block_dim": None,
            "shared_mem_bytes": None, "event_ptr": 0, "host_fn_addr": 0, "host_fn_name": None,
            "dependencies": deps, "dependents": [],
        })
        for d in deps:
            nodes[d]["dependents"].append(n)
            edges.append({"from": d, "to": n, "from_port": 0, "to_port": 0, "type": 0})
    return {"exec_graph_id": graph_id, "nodes": nodes, "edges": edges}


# ---------------------------------------------------------------- make_graphed_callables


def _same_tensor(a, b) -> bool:
    """Whether two tensors are the same memory, as make_graphed_callables
    compares data_ptr() natively: a reFLOP tensor has no local pointer."""
    if a is b:
        return True
    if isinstance(a, RemoteTensor) or isinstance(b, RemoteTensor):
        return (isinstance(a, RemoteTensor) and isinstance(b, RemoteTensor) and a._rf_storage is b._rf_storage
                and a._rf_chain == b._rf_chain and a.shape == b.shape and a.stride() == b.stride())
    return a.data_ptr() == b.data_ptr()


def _make_graphed_callables(callables, sample_args, num_warmup_iters, allow_unused_input, pool,
                            capture_error_mode, enable_annotations):
    """PyTorch's make_graphed_callables (torch 2.15) on the shim's graphs,
    with reFLOP tensor identity in place of data_ptr()."""
    from torch.utils import _pytree as pytree

    cuda = torch.cuda
    if torch.is_autocast_enabled() and torch.is_autocast_cache_enabled():
        raise RuntimeError(
            "make_graphed_callables does not support the autocast caching. Please set `cache_enabled=False`.")
    just_one_callable = False
    if not isinstance(callables, tuple):
        just_one_callable = True
        callables = (callables,)
        sample_args = (sample_args,)
    flatten_sample_args = []
    for c, args in zip(callables, sample_args):
        if isinstance(c, torch.nn.Module):
            if c._backward_hooks or c._forward_hooks or c._forward_pre_hooks:
                raise AssertionError(
                    "Modules must not have hooks registered at the time they are passed. However, registering "
                    "hooks on modules after passing them through make_graphed_callables is allowed.")
            if not all(b.requires_grad is False for b in c.buffers()):
                raise AssertionError(
                    "In any :class:`~torch.nn.Module` passed to :func:`~make_graphed_callables`, only parameters "
                    "may be trainable. All buffers must have ``requires_grad=False``.")
        flatten_arg = pytree.arg_tree_leaves(*args)
        flatten_sample_args.append(tuple(flatten_arg))
        if not all(isinstance(arg, torch.Tensor) for arg in flatten_arg):
            raise AssertionError("In the beta API, sample_args for each callable must contain only Tensors. "
                                 "Other types are not allowed.")
    per_callable_len_user_args = [len(args) for args in flatten_sample_args]
    per_callable_module_params = [tuple(c.parameters()) if isinstance(c, torch.nn.Module) else ()
                                  for c in callables]
    per_callable_static_input_surfaces = [flatten_sample_args[i] + per_callable_module_params[i]
                                          for i in range(len(callables))]
    fwd_graphs = [cuda.CUDAGraph() for _ in range(len(callables))]
    bwd_graphs = [cuda.CUDAGraph() for _ in range(len(callables))]
    mempool = cuda.graph_pool_handle() if pool is None else _pool_id(pool)

    # Warmup, on a side stream as natively.
    cuda.synchronize()
    stream = cuda.Stream()
    with cuda.stream(stream):
        for func, args, static_input_surface in zip(callables, sample_args, per_callable_static_input_surfaces):
            grad_inputs, outputs, outputs_grad = None, None, None
            for _ in range(num_warmup_iters):
                outputs = pytree.tree_leaves(func(*args))
                outputs_grad = tuple(o for o in outputs if o.requires_grad)
                if len(outputs_grad) > 0:
                    grad_inputs = torch.autograd.grad(
                        outputs=outputs_grad,
                        inputs=tuple(i for i in static_input_surface if i.requires_grad),
                        grad_outputs=tuple(torch.empty_like(o) for o in outputs if o.requires_grad),
                        only_inputs=True, allow_unused=allow_unused_input)
            del outputs, outputs_grad, grad_inputs
    cuda.synchronize()

    per_callable_static_outputs = []
    per_callable_output_unflatten_spec = []
    for func, args, fwd_graph in zip(callables, sample_args, fwd_graphs):
        with cuda.graph(fwd_graph, stream=stream, pool=mempool, capture_error_mode=capture_error_mode,
                        enable_annotations=enable_annotations):
            func_outputs = func(*args)
        flatten_outputs, spec = pytree.tree_flatten(func_outputs)
        per_callable_static_outputs.append(tuple(flatten_outputs))
        per_callable_output_unflatten_spec.append(spec)

    per_callable_static_grad_outputs = []
    per_callable_static_grad_inputs = []
    for static_input_surface, static_outputs, bwd_graph in zip(
            reversed(per_callable_static_input_surfaces), reversed(per_callable_static_outputs),
            reversed(bwd_graphs)):
        static_grad_outputs = tuple(torch.empty_like(o) if o.requires_grad else None for o in static_outputs)
        outputs_grad = tuple(o for o in static_outputs if o.requires_grad)
        grad_inputs = None
        if len(outputs_grad) > 0:
            with cuda.graph(bwd_graph, stream=stream, pool=mempool, capture_error_mode=capture_error_mode,
                            enable_annotations=enable_annotations):
                grad_inputs = torch.autograd.grad(
                    outputs=outputs_grad,
                    inputs=tuple(i for i in static_input_surface if i.requires_grad),
                    grad_outputs=tuple(o for o in static_grad_outputs if o is not None),
                    only_inputs=True, allow_unused=allow_unused_input)
        static_grad_inputs = []
        grad_idx = 0
        for arg in static_input_surface:
            if arg.requires_grad and grad_inputs is not None:
                static_grad_inputs.append(grad_inputs[grad_idx])
                grad_idx += 1
            else:
                static_grad_inputs.append(None)
        per_callable_static_grad_outputs.append(static_grad_outputs)
        per_callable_static_grad_inputs.append(tuple(static_grad_inputs))
    per_callable_static_grad_outputs.reverse()
    per_callable_static_grad_inputs.reverse()

    def make_graphed_autograd_function(fwd_graph, bwd_graph, module_params, len_user_args, output_unflatten_spec,
                                       static_input_surface, static_outputs, static_grad_outputs,
                                       static_grad_inputs):
        graphs = (fwd_graph, bwd_graph)

        class Graphed(torch.autograd.Function):
            @staticmethod
            def forward(ctx, graphs, *inputs):
                fwd_graph, bwd_graph = graphs
                ctx.bwd_graph = bwd_graph
                for i in range(len_user_args):
                    if not _same_tensor(static_input_surface[i], inputs[i]):
                        static_input_surface[i].copy_(inputs[i])
                fwd_graph.replay()
                return tuple(o.detach() for o in static_outputs)

            @staticmethod
            @torch.autograd.function.once_differentiable
            def backward(ctx, *grads):
                if len(grads) != len(static_grad_outputs):
                    raise AssertionError(f"len(grads)={len(grads)} != len(static_grad_outputs)="
                                         f"{len(static_grad_outputs)}")
                for g, grad in zip(static_grad_outputs, grads):
                    if g is not None and not _same_tensor(g, grad):
                        g.copy_(grad)
                ctx.bwd_graph.replay()
                return (None,) + tuple(b.detach() if b is not None else b for b in static_grad_inputs)

        def functionalized(*user_args):
            flatten_user_args = pytree.arg_tree_leaves(*user_args)
            out = Graphed.apply(graphs, *(tuple(flatten_user_args) + module_params))
            return pytree.tree_unflatten(out, output_unflatten_spec)

        return functionalized

    ret = []
    for i, func in enumerate(callables):
        graphed = make_graphed_autograd_function(
            fwd_graphs[i], bwd_graphs[i], per_callable_module_params[i], per_callable_len_user_args[i],
            per_callable_output_unflatten_spec[i], per_callable_static_input_surfaces[i],
            per_callable_static_outputs[i], per_callable_static_grad_outputs[i],
            per_callable_static_grad_inputs[i])
        if isinstance(func, torch.nn.Module):
            def make_graphed_forward(func, graph_training_state, graphed, orig_fwd):
                func_ref = weakref.ref(func)
                orig_bound_to_func = getattr(orig_fwd, "__self__", None) is func
                orig_call = orig_fwd.__func__ if orig_bound_to_func else orig_fwd

                def new_fwd(*user_args, **user_kwargs):
                    module = func_ref()
                    if module is None:
                        raise RuntimeError("the graphed module has been freed; its forward cannot be called on "
                                           "its own")
                    if module.training == graph_training_state:
                        return graphed(*user_args, **user_kwargs)
                    if orig_bound_to_func:
                        return orig_call(module, *user_args, **user_kwargs)
                    return orig_call(*user_args, **user_kwargs)

                return new_fwd

            func.forward = make_graphed_forward(func, func.training, graphed, func.forward)
            ret.append(func)
        else:
            ret.append(graphed)
    if just_one_callable:
        return ret[0]
    return tuple(ret)
