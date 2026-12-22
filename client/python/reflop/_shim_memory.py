# SPDX-License-Identifier: Apache-2.0
"""torch.cuda's allocator history, snapshots and memory pools under reflop run (ADR-169).

The logical CUDA device's allocator is its session worker's, and only the
session's: torch.cuda.memory._record_memory_history() records on it,
_snapshot() and memory_snapshot() read it, and torch.cuda.MemPool makes a
pool in it. None of this needs an Owner allowance (decision 4 of the W7
policy): the worker shows the Guest only its own allocations, with
addresses shifted, and no stacks of its own (memdebug.py).

The stacks are the Guest's. While history is on, every op this process
records gets a site: an interned (memory metadata, Python stack) pair,
kept here. Only the site's number goes to the Owner (I12); the worker
hands it to its allocator as the thread's metadata while the op runs, and
a snapshot's entries come back with it. The frames are the Python frames
where the program called the op, as PyTorch records them with
stacks="python"; C++ frames are never there.

Memory pools are real pools of the worker's allocator. Ops a thread records
inside torch.cuda.use_mem_pool() carry the pool's number, and the worker
allocates them from it; pools are numbered as torch.cuda.graph_pool_handle()
numbers them. Inside a torch.cuda.graph capture they stay tokens (ADR-162).
A pool the program drops is released on the Owner with the next frees,
after the work recorded in it.

An OOM observer runs on the thread that gets the OutOfMemoryError, just
before it is raised: the worker found the OOM earlier, while running work
the Guest had queued.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import os
import sys
import threading
import warnings
import weakref
from functools import wraps
from operator import index

import torch

from . import _generators
from . import _session_state as state
from . import _shim_green as green
from ._pb import compute_pb2 as cpb
from ._pb import graph_pb2 as gpb
from .errors import ReflopError, ReflopRemoteError, sanitize
from .trace import GraphBuilder

S = cpb.SessionRuntime
CAPABILITY = "session_memory"
VERSION = state.OWNER_ALLOW_VERSION  # the first reflopd with these calls
SITES_MAX = 1 << 20  # distinct (metadata, stack) pairs a session keeps; later calls get none
SNAPSHOT_MAX = 1_000_000  # events, and blocks, of one snapshot (a worker keeps at most as many events)
# The allocator settings a worker sends (memdebug.py), and their types.
_SETTINGS = {
    "PYTORCH_CUDA_ALLOC_CONF": str, "max_split_size": int, "garbage_collection_threshold": float,
    "expandable_segments": bool, "pinned_num_register_threads": int, "release_lock_on_cudamalloc": bool,
    "pinned_use_cuda_host_register": bool, "graph_capture_record_stream_reuse": bool,
    "max_round_threshold": int, "max_cached_size": int, "roundup_power2_divisions": dict,
}
RELEASE_MAX = 1024  # pools one release names (the worker's POOLS_MAX)
_H = cpb.MemoryHistory
_ENABLED = {None: _H.RECORD_OFF, "state": _H.RECORD_STATE, "all": _H.RECORD_ALL}
_CONTEXTS = (None, "state", "alloc", "all")
_ACTIONS = {
    "alloc": cpb.MEMORY_ALLOC, "free_requested": cpb.MEMORY_FREE_REQUESTED,
    "free_completed": cpb.MEMORY_FREE_COMPLETED, "segment_alloc": cpb.MEMORY_SEGMENT_ALLOC,
    "segment_free": cpb.MEMORY_SEGMENT_FREE, "segment_map": cpb.MEMORY_SEGMENT_MAP,
    "segment_unmap": cpb.MEMORY_SEGMENT_UNMAP, "snapshot": cpb.MEMORY_SNAPSHOT, "oom": cpb.MEMORY_OOM,
    "annotate": cpb.MEMORY_ANNOTATE,
}
_ACTION_NAMES = {code: name for name, code in _ACTIONS.items()}
_ALLOCS = frozenset({cpb.MEMORY_ALLOC, cpb.MEMORY_SEGMENT_ALLOC, cpb.MEMORY_SEGMENT_MAP, cpb.MEMORY_OOM,
                     cpb.MEMORY_ANNOTATE, cpb.MEMORY_SNAPSHOT})
_STATES = {
    cpb.MemoryBlock.STATE_ACTIVE_ALLOCATED: "active_allocated",
    cpb.MemoryBlock.STATE_ACTIVE_PENDING_FREE: "active_pending_free",
    cpb.MemoryBlock.STATE_INACTIVE: "inactive",
}
_HERE = os.path.dirname(os.path.abspath(__file__)) + os.sep
# A frame between the program's call and reFLOP's own that a native op call
# does not have: PyTorch's handle_torch_function, which hands the call to
# the shim's mode (torch.nn.functional's has_torch_function checks).
_DISPATCH = os.path.join(os.path.dirname(os.path.abspath(torch.__file__)), "overrides.py")

_intern_lock = threading.RLock()
_tls = threading.local()  # .meta: the thread's memory metadata; .pools: its use_mem_pool stack
_observers: list = []  # torch._C._cuda_attach_out_of_memory_observer
_stream_pools: dict = {}  # stream id -> pool ids begun on it (capture only)


class _Default:
    """torch._C._cuda_getAllocator(): the worker's default CUDA caching
    allocator, as a token. MemPool(allocator=...) accepts it."""

    def __repr__(self) -> str:
        return "<reflop: the Owner's CUDA caching allocator>"


DEFAULT_ALLOCATOR = _Default()


# ---------------------------------------------------------------- per session


class Memory:
    """A session's allocator history settings and its sites."""

    def __init__(self) -> None:
        self.enabled: str | None = None
        self.context: str | None = None
        self.last_context: str | None = None  # the context of the last recording, for entries without a site
        self.history: cpb.MemoryHistory | None = None  # the last settings sent (reapply)
        self.keys: dict = {}
        self.sites: list = [None]  # site -> (metadata, ((code, line), ...))
        self.frames: dict = {}  # site -> its frames as dicts, once a snapshot asked
        self.free_sites: dict = {}  # handle -> site of the call that dropped it
        self.pools: set = set()  # Guest pool numbers made on this session's worker
        self.dropped: list = []  # pool numbers to release on the worker
        self.releasing: set = set()  # sent for release, not confirmed yet


def _mem(sess) -> Memory:
    m = sess.memdebug
    if m is None:
        m = sess.memdebug = Memory()
    return m


def _need(sess, api: str) -> None:
    if CAPABILITY not in sess.caps.capabilities:
        raise ReflopError(f"{api} needs reflopd {VERSION} or newer on the Owner")
    if sess.gdevice.kind != gpb.DEVICE_CUDA:
        raise ReflopError(f"{api} needs a CUDA device: the reFLOP session's device has none")


def _request(sess, op: int, *, wait: bool, **fields):
    """A memory request after the ops queued so far; the pools the program
    dropped are released first. Callers that hold the lock already confirmed
    guards (ADR-124)."""
    m = _mem(sess)
    state._confirm_guards(sess)
    with sess.lock:
        sess.flush()
        if m.dropped:
            _release(sess, m)
        return state._request(sess, op, flush=False, wait=wait, **fields)


# ---------------------------------------------------------------- sites


def _frames() -> tuple:
    """The program's Python stack, innermost first, without reFLOP's own
    frames and the dispatch frames that lead to them."""
    f = sys._getframe(1)
    while f is not None and (f.f_code.co_filename.startswith(_HERE) or f.f_code.co_filename == _DISPATCH):
        f = f.f_back
    out = []
    while f is not None:
        out.append((f.f_code, f.f_lineno))
        f = f.f_back
    return tuple(out)


def site(m: Memory, frames: bool = True) -> int:
    """The site of the op being recorded: 0 when history is off or there is
    nothing to show (no metadata and no stacks). frames=False: the metadata
    alone."""
    if m.enabled is None:
        return 0
    meta = getattr(_tls, "meta", "")
    frames = _frames() if frames and m.context is not None else ()
    if not meta and not frames:
        return 0
    return _intern(m, meta, frames)


def _intern(m: Memory, meta: str, frames: tuple) -> int:
    """A site for (meta, frames) under the context recording now: a trace
    entry shows frames by the context it was recorded with, also after
    history is off (PyTorch keeps them with the entry)."""
    key = (meta, frames, m.context)
    s = m.keys.get(key)
    if s is None:
        # Threads record ops, and the GC releases tensors, at once: the
        # number and the entry must be taken together. Reentrant: a
        # finalizer run by an allocation in here interns too.
        with _intern_lock:
            s = m.keys.get(key)
            if s is None:
                if len(m.sites) > SITES_MAX:
                    return 0
                m.sites.append(key)
                s = m.keys[key] = len(m.sites) - 1
    return s


def _annotation_site(m: Memory, text: str) -> int:
    return _intern(m, text, _frames() if m.context is not None else ())


def _frame_dicts(m: Memory, s: int) -> list:
    out = m.frames.get(s)
    if out is None:
        out = m.frames[s] = [{"name": c.co_name, "filename": c.co_filename, "line": line}
                             for c, line in m.sites[s][1]]
    return [dict(f) for f in out]


def _meta(m: Memory, s: int) -> str:
    return m.sites[s][0] if 0 < s < len(m.sites) else ""


def current_pool() -> int:
    pools = getattr(_tls, "pools", None)
    return pools[-1] if pools else 0


def tags(sess) -> tuple:
    """(site, pool, kept objects, green context) for an op or upload the
    current thread records now. A trace keeps the pool and context objects,
    so neither is released on the Owner before the work that uses it."""
    m = sess.memdebug
    s = site(m) if m is not None else 0
    p = current_pool()
    g, gobj = green.current(sess) if green.active() else (0, None)
    if sess.graph_capture is not None:
        p = g = 0  # a capture's pools are tokens (ADR-162), and its work one execute (ADR-170)
        gobj = None
    obj = None
    if p:
        obj = _live_pools.get(p)
        _ensure_pool(sess, p)
    return s, p, (obj, gobj) if gobj is not None else obj, g


def graph_tags(index: dict, tagged: dict, n: int):
    """The Tags of a graph's n nodes: the trace's tags (trace node ->
    tags()) at the graph's node numbers (index: GraphBuilder.node_index),
    or None."""
    sites, pools, contexts = [0] * n, [0] * n, [0] * n
    for i, (s, p, _keep, g) in tagged.items():
        j = index.get(i)
        if j is not None:
            sites[j], pools[j], contexts[j] = s, p, g
    if not any(sites) and not any(pools) and not any(contexts):
        return None
    return cpb.Tags(sites=sites if any(sites) else [], pools=pools if any(pools) else [],
                    contexts=contexts if any(contexts) else [])


def _send(sess, what: str, **fields) -> None:
    """A SessionRuntime request without waiting; the caller holds the lock."""
    sess._track(sess.conn.request(cpb.Envelope(session_runtime=S(**fields))), what)


def _update_hooks(sess) -> None:
    """Install the hooks on sess that this module needs now, and remove the
    others, so none costs anything while unused: the recording hooks while
    history is on, a thread is inside use_mem_pool or on a green context's
    stream; the execute hook while those are on or the trace still holds
    tagged ops (a pool block can end before its ops are sent); the frees
    hook while history is on or the session has memory pools or green
    contexts."""
    m = sess.memdebug
    recording = m is not None and m.enabled is not None
    record = recording or _pools_active > 0 or green.active()
    execute = record or bool(sess.trace.__dict__.get("tags"))
    frees = (recording or (m is not None and bool(m.pools or m.dropped or m.releasing))
             or green.holds(sess) or _generators.holds(sess))
    cls = type(sess)
    d = sess.__dict__
    if record != ("record_values" in d):
        if not record:
            for name in ("record_values", "_upload", "release"):
                d.pop(name, None)
        else:
            def record_values(name, func, vals, metas, self_is_value=False):
                out = cls.record_values(sess, name, func, vals, metas, self_is_value)
                tag = tags(sess)
                if tag[0] or tag[1] or tag[3]:
                    t = sess.trace
                    tagged = t.__dict__.get("tags")
                    if tagged is None:
                        tagged = t.tags = {}
                    tagged[len(t.nodes) - 1] = tag
                return out

            def upload(h, t):
                s, p, _obj, _g = tags(sess)  # an upload runs on the session's stream
                if s or p:
                    # The upload's site and pool, right before it, for this
                    # handle only (ADR-169).
                    _send(sess, "upload", op=S.OP_TAG_NEXT_UPLOAD,
                          tags=cpb.Tags(sites=[s] if s else [], pools=[p] if p else [], handle=h))
                cls._upload(sess, h, t)

            def release(h):
                # Natively a free carries the thread's metadata, and its stack
                # with context "all" (with "alloc", the allocation's: see _build).
                mm = sess.memdebug
                if mm is not None and mm.enabled is not None:
                    s = site(mm, frames=mm.context == "all")
                    if s:
                        mm.free_sites[h] = s
                cls.release(sess, h)

            sess.record_values = record_values
            sess._upload = upload
            sess.release = release
    if execute != ("_execute" in d):
        if not execute:
            d.pop("_execute", None)
        else:
            def run(outputs, specs, owners, ret_pos, results, *, wait, plan):
                t = sess.trace
                tagged = t.__dict__.get("tags")
                try:
                    if tagged and not (plan is not None and plan.get("record_only")):
                        gb = GraphBuilder(t, sess.gdevice, outputs,
                                          as_strided="aten.as_strided.default" in sess.enabled)
                        built = gb.build()
                        tg = graph_tags(gb.node_index, tagged, len(built.graph.nodes))
                        if tg is not None:
                            return _execute_tagged(sess, cls, tg, outputs, specs, owners, ret_pos, results, wait,
                                                   plan)
                    return cls._execute(sess, outputs, specs, owners, ret_pos, results, wait=wait, plan=plan)
                finally:
                    # Under _hooks_lock: a thread switching onto a green stream
                    # meanwhile must not see the hook as installed and then
                    # lose it here (its ops would go out untagged).
                    with _hooks_lock:
                        if not record_wanted(sess) and sess.__dict__.get("_execute") is run:
                            # This trace's tagged ops are sent (flush starts a new
                            # trace next, under the lock this caller holds).
                            del sess._execute

            sess._execute = run
    if frees != ("_send_frees" in d) and sess.graph_capture is None:  # a capture holds frees itself
        if not frees:
            d.pop("_send_frees", None)
        else:
            def send_frees(keep=None):
                return _send_frees(sess, cls, keep)

            sess._send_frees = send_frees


_hooks_lock = threading.RLock()


def update_hooks(sess) -> None:
    """_update_hooks under one lock: threads that switch streams or open and
    close pool blocks at once each decide from the counts as they are when
    the decision is made, so the last one leaves the hooks the counts want."""
    with _hooks_lock:
        _update_hooks(sess)


def record_wanted(sess) -> bool:
    m = sess.memdebug
    return (m is not None and m.enabled is not None) or _pools_active > 0 or green.active()


_nonces = itertools.count(1)


class _TagConn:
    """The session's connection for one tagged execute: the Execute it sends
    carries a nonce, and the tags with the same nonce go right before it, so
    the worker applies them to that execute only (ADR-169)."""

    def __init__(self, conn, sess, tags) -> None:
        self._conn, self._sess, self._tags = conn, sess, tags

    def request(self, env, *args, **kwargs):
        if self._tags is not None and env.WhichOneof("body") == "execute":
            n = next(_nonces)
            self._tags.nonce = env.execute.tag_nonce = n
            self._sess._track(self._conn.request(cpb.Envelope(session_runtime=S(op=S.OP_TAG_NEXT_EXECUTE,
                                                                                tags=self._tags))), "execute")
            self._tags = None
        return self._conn.request(env, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._conn, name)


def _execute_tagged(sess, cls, tg, outputs, specs, owners, ret_pos, results, wait, plan):
    conn = sess.conn
    sess.conn = _TagConn(conn, sess, tg)
    try:
        return cls._execute(sess, outputs, specs, owners, ret_pos, results, wait=wait, plan=plan)
    finally:
        sess.conn = conn


def _send_frees(sess, cls, keep) -> list:
    """Session._send_frees while history is on or the session has pools or
    green contexts: handles dropped with a site go in an OP_FREE_TAGGED,
    then the rest as usual, then the pools and green contexts the program
    dropped are released. The caller holds the lock."""
    m = sess.memdebug
    tagged: list = []
    pending = sess.pending_free
    if m is not None and m.free_sites and pending and not sess._sending_frees:
        n = len(pending)
        items = pending[:n]
        tagged = [h for h in items if h in m.free_sites and not (keep and h in keep)]
        if tagged:
            gone = set(tagged)
            pending[:n] = [h for h in items if h not in gone]  # keeps what other threads appended
            sites = [m.free_sites.pop(h) for h in tagged]
            _send(sess, "free", op=S.OP_FREE_TAGGED, free_handles=tagged, tags=cpb.Tags(sites=sites))
    sent = cls._send_frees(sess, keep)
    if m is not None and m.dropped:
        _release(sess, m)
    g = sess.green
    if g is not None and g.dropped:
        green.release(sess)
    gens = sess.generators
    if gens is not None and gens.dropped:
        _generators.release(sess)
    return tagged + sent if tagged else sent


def _release(sess, m: Memory) -> None:
    """Release the pools the program dropped. They stay the session's until
    the Owner confirms; one it refused (a full paused queue) goes back on the
    list for the next frees. The caller holds the lock."""
    n = len(m.dropped)
    ids = m.dropped[:n]
    del m.dropped[:n]
    for k in range(0, len(ids), RELEASE_MAX):
        try:
            _release_batch(sess, m, ids[k:k + RELEASE_MAX])
        except BaseException:
            m.dropped.extend(ids[k + RELEASE_MAX:])  # the batches not sent wait for the next frees too
            raise


def _release_batch(sess, m: Memory, ids: list) -> None:
    m.releasing.update(ids)
    try:
        fut = sess.conn.request(cpb.Envelope(session_runtime=S(op=S.OP_RELEASE_MEM_POOLS, released_pools=ids)))
    except BaseException:
        m.releasing.difference_update(ids)
        m.dropped.extend(ids)  # sent again with the next frees
        raise

    def done(f):
        m.releasing.difference_update(ids)
        if f.exception() is None:
            m.pools.difference_update(ids)
        else:
            m.dropped.extend(ids)  # appends only: safe from the reader thread

    fut.add_done_callback(done)
    sess._track(fut, "free")


# ---------------------------------------------------------------- history


def record_history(sess, api: str, enabled, context, stacks, max_entries, clear_history, skip_actions,
                   record_cuda: bool = True) -> None:
    if enabled not in _ENABLED:
        raise RuntimeError("expected state to be 'state', 'all', or None")
    if context not in _CONTEXTS:
        raise RuntimeError("expected context to be 'state', 'alloc', 'all', or None")
    if stacks not in ("python", "all"):
        raise RuntimeError("expected stacks to be 'python', or 'all'")
    max_entries = index(max_entries)
    if max_entries < 0:
        raise TypeError(f"{api}(): max_entries must be a non-negative int, got {max_entries}")
    skip = []
    for a in skip_actions or ():
        code = _ACTIONS.get(a)
        if code is None:
            raise RuntimeError(f"Unknown TraceEntry action: {a}")
        skip.append(code)
    if not record_cuda:
        enabled = None  # only pinned host memory, which reFLOP does not have
    _need(sess, api)
    h = cpb.MemoryHistory(record=_ENABLED[enabled], max_entries=min(max_entries, (1 << 64) - 1),
                          clear=bool(clear_history), skip_actions=skip)
    m = _mem(sess)
    state._confirm_guards(sess)
    with sess.lock:  # the settings this process shows are the ones the worker got, in that order
        _request(sess, S.OP_RECORD_MEMORY_HISTORY, wait=False, memory_history=h)
        m.enabled, m.context = enabled, context if enabled is not None else None
        if enabled is not None:
            m.last_context = m.context
        m.history = h if enabled is not None else None
        update_hooks(sess)


def is_history_enabled(sess) -> bool:
    m = sess.memdebug if sess is not None else None
    return m is not None and m.enabled is not None


def reapply(sess) -> None:
    """A new worker took over the session: record as this process asked,
    and make its live pools there again."""
    m = sess.memdebug
    if m is None or CAPABILITY not in sess.caps.capabilities or sess.gdevice.kind != gpb.DEVICE_CUDA:
        return
    m.pools.clear()
    m.dropped.clear()
    m.free_sites.clear()
    for n, pool in list(_live_pools.items()):
        if pool._sess() is sess:
            _create(sess, pool, n)
    if m.history is not None:
        h = cpb.MemoryHistory()
        h.CopyFrom(m.history)
        h.clear = False
        state._request(sess, S.OP_RECORD_MEMORY_HISTORY, flush=False, wait=False, memory_history=h)


# ---------------------------------------------------------------- snapshots


def snapshot(sess, api: str, arg) -> dict:
    """torch._C._cuda_memorySnapshot(arg): arg is None (every pool, with the
    history), (a, b) (PyTorch 2.10–2.12: a pool, with it) or
    (a, b, include_traces)."""
    pool_id, traces = (0, 0), True
    if arg is not None:
        arg = tuple(arg)
        if len(arg) not in (2, 3):
            raise TypeError(f"{api}: expected None or a pool id")
        pool_id = (index(arg[0]), index(arg[1]))
        if len(arg) == 3:
            traces = bool(arg[2])
    _need(sess, api)
    m = _mem(sess)
    n = 0
    if pool_id != (0, 0):
        if pool_id[0] != 0 or pool_id[1] not in m.pools:
            return _empty(traces)  # natively: a pool the allocator does not have shows nothing
        n = pool_id[1]
    r = _request(sess, S.OP_MEMORY_SNAPSHOT, wait=True, snapshot_pool=n, snapshot_traces=traces)
    return _build(m, r.memory_snapshot, traces)


def _empty(traces: bool) -> dict:
    return {"segments": [], "device_traces": [[]] if traces else [], "allocator_settings": {},
            "external_annotations": [], "host_segments": [], "host_traces": []}


def _pool_tuple(n: int) -> tuple:
    return (0, int(n))


def _settings(raw: str) -> dict:
    """The allocator settings of a snapshot: the keys a worker sends, each
    with a value of its type."""
    try:
        got = json.loads(raw) if raw else {}
    except (ValueError, RecursionError):
        return {}
    if not isinstance(got, dict):
        return {}
    out = {}
    for k, kind in _SETTINGS.items():
        v = got.get(k)
        if kind is dict:
            if isinstance(v, dict):
                out[k] = {sanitize(a, 256): b for a, b in v.items() if type(b) is int}
        elif type(v) is kind:
            out[k] = sanitize(v, 256) if kind is str else v
    return out


def _build(m: Memory, snap: cpb.MemorySnapshot, traces: bool) -> dict:
    # Each entry becomes a dict, about 50 times its size on the wire.
    n = len(snap.traces), len(snap.segments) + sum(len(seg.blocks) for seg in snap.segments)
    if max(n) > SNAPSHOT_MAX:
        raise ReflopError(f"the server sent a memory snapshot of {n[0]} events and {n[1]} blocks, more than reFLOP "
                          "reads")
    segments = []
    for seg in snap.segments:
        blocks = [{"address": b.address, "size": b.size, "requested_size": b.requested_size,
                   "state": _STATES.get(b.state, "inactive"),
                   "frames": _frame_dicts(m, b.site) if b.site and _has(m, b.site) else []}
                  for b in seg.blocks]
        segments.append({
            "device": 0, "address": seg.address, "total_size": seg.total_size,
            "allocated_size": seg.allocated_size, "active_size": seg.active_size,
            "requested_size": seg.requested_size, "stream": seg.stream,
            "segment_type": "large" if seg.large else "small", "segment_pool_id": _pool_tuple(seg.pool),
            "is_expandable": seg.expandable, "blocks": blocks,
            "frames": _frame_dicts(m, seg.site) if seg.site and _has(m, seg.site) else [],
        })
    device_traces = []
    if traces:
        out = []
        alloc_site: dict = {}
        for t in snap.traces:
            name = _ACTION_NAMES.get(t.action)
            if name is None:
                continue
            e = {"action": name}
            if t.HasField("addr"):
                e["addr"] = t.addr
            if t.action == cpb.MEMORY_OOM:
                e["device_free"] = t.device_free
            e.update(size=t.size, stream=t.stream, time_us=t.time_us, compile_context="N/A",
                     user_metadata=_meta(m, t.site), pool_id=_pool_tuple(t.pool))
            if t.internal_metadata:
                e["internal_metadata"] = sanitize(t.internal_metadata)
            s = t.site
            if t.action == cpb.MEMORY_ALLOC and t.HasField("addr"):
                alloc_site[t.addr] = s
            # The context the entry was recorded with (its site's; an entry
            # without one, the last recording's).
            ctx = m.sites[s][2] if 0 < s < len(m.sites) else m.last_context
            if ctx in ("alloc", "all"):
                if t.action not in _ALLOCS and ctx == "alloc":
                    # With context "alloc", a free shows the stack of its allocation.
                    s = alloc_site.get(t.addr, 0) if t.HasField("addr") else 0
                e["frames"] = _frame_dicts(m, s) if s and _has(m, s) else []
            out.append(e)
        device_traces = [out]
    return {"segments": segments, "device_traces": device_traces,
            "allocator_settings": _settings(snap.allocator_settings),
            "external_annotations": [], "host_segments": [], "host_traces": []}


def _has(m: Memory, s: int) -> bool:
    return 0 < s < len(m.sites) and bool(m.sites[s][1])


def annotate(sess, api: str, tensor, metadata: str) -> None:
    """torch.cuda.memory._annotate_tensor(tensor, metadata) for a tensor of
    the logical CUDA device: an annotate entry for its allocation."""
    from .tensor import RemoteTensor, value_of

    if not isinstance(tensor, RemoteTensor):
        raise ValueError(f"expected a CUDA tensor, got device {tensor.device}")
    if not isinstance(metadata, str):
        raise TypeError(f"{api}: metadata must be a str")
    _need(sess, api)
    m = _mem(sess)
    if m.enabled is None:
        return  # natively nothing is recorded either
    state._confirm_guards(sess)  # before the lock: a failed guard's rerun takes it (ADR-124)
    with sess.lock:
        # The storage's handle, a view's too: an annotation names the
        # allocation behind the tensor (PyTorch keys it to the storage).
        st = tensor._rf_storage
        v = st.value
        if v is None or v.kind != "handle":
            value_of(tensor)
            sess.flush()
            v = st.value
        if v is None or v.kind != "handle":
            return
        s = _annotation_site(m, metadata)
        if s:
            _request(sess, S.OP_ANNOTATE_MEMORY, wait=False, annotate_handle=v.handle, annotate_site=s)


# ---------------------------------------------------------------- OOM observers


def observe(exc) -> None:
    """Run the OOM observers for a worker OOM, once, on the thread that is
    about to raise it (_syncs.wait, Session.raise_failed)."""
    if not isinstance(exc, ReflopRemoteError) or exc.oom is None or exc.oom_observed:
        return
    exc.oom_observed = True
    info = exc.oom
    for cb in list(_observers):
        try:
            cb(0, info.size, info.device_total, info.device_free)
        except Exception as e:  # noqa: BLE001 - the OOM is what the program gets
            try:
                warnings.warn(f"a CUDA out-of-memory observer raised {type(e).__name__}", RuntimeWarning,
                              stacklevel=2)
            except Exception:  # noqa: BLE001, S110 - warnings as errors must not replace the OOM either
                pass


# ---------------------------------------------------------------- pools

_live_pools: weakref.WeakValueDictionary = weakref.WeakValueDictionary()  # number -> MemPool
_pools_active = 0  # threads' use_mem_pool blocks open, process-wide
_pools_lock = threading.Lock()


def _create(sess, pool, n: int) -> None:
    """Make pool n on the session's worker, without waiting. If the worker
    refuses it (its pool limit), the session forgets it, so its release is
    never asked; the error surfaces at the next synchronizing call."""
    m = _mem(sess)
    m.pools.add(n)
    spec = cpb.MemPoolSpec(id=n, use_on_oom=pool._use_on_oom, no_split=pool._no_split)
    state._confirm_guards(sess)
    with sess.lock:
        try:
            fut = sess.conn.request(cpb.Envelope(session_runtime=S(op=S.OP_CREATE_MEM_POOL, mem_pool=spec)))
        except BaseException:
            m.pools.discard(n)
            raise

        def done(f):
            if f.exception() is not None:
                m.pools.discard(n)

        fut.add_done_callback(done)
        sess._track(fut, "a memory pool")
        update_hooks(sess)


def _ensure_pool(sess, n: int) -> None:
    m = _mem(sess)
    if n not in m.pools:
        pool = _live_pools.get(n)
        if pool is not None:
            _create(sess, pool, n)


def _dropped(sess_ref, n: int) -> None:
    sess = sess_ref()
    m = sess.memdebug if sess is not None else None
    if m is not None and n in m.pools:
        m.dropped.append(n)


def _thread_pools() -> list:
    pools = getattr(_tls, "pools", None)
    if pools is None:
        pools = _tls.pools = []
    return pools


def _pool_number(pool_id) -> int:
    a, b = pool_id
    if a != 0 or b not in _live_pools:
        raise RuntimeError(f"memory pool {tuple(pool_id)} is not a torch.cuda.MemPool of this process")
    return b


def bindings(target_session, open_session, ordinal, pool_ids) -> dict:
    """The torch._C bindings and torch.cuda names this module provides, by
    name: target_session() opens the logical CUDA device's session,
    open_session() returns it if open."""
    C, cuda = torch._C, torch.cuda
    mem = cuda.memory

    def target(api: str):
        sess = target_session()
        _need(sess, api)
        return sess

    def record(enabled, context, stacks, max_entries, clear_history=False, compile_context=False,
               global_record_annotations=False, skip_actions=(), record_pinned_host_memory=False, record_cuda=True):
        api = "torch.cuda.memory._record_memory_history"
        record_history(target_session(), api, enabled, context, stacks, max_entries, clear_history, skip_actions,
                       record_cuda)

    def record_legacy(enabled, record_context=True, trace_alloc_max_entries=1, trace_alloc_record_context=False,
                      record_context_cpp=False, clear_history=False, compile_context=False,
                      global_record_annotations=False, skip_actions=(), record_pinned_host_memory=False,
                      record_cuda=True):
        # PyTorch's legacy form: history whenever enabled; stacks of the
        # allocation with trace_alloc_record_context, of live blocks with
        # record_context.
        context = "alloc" if trace_alloc_record_context else "state" if record_context else None
        record_history(target_session(), "torch.cuda.memory._record_memory_history", "all" if enabled else None,
                       context, "all" if record_context_cpp else "python", max(1, index(trace_alloc_max_entries)),
                       clear_history, skip_actions, record_cuda)

    def history_enabled():
        sess = open_session()
        return is_history_enabled(sess)

    def memory_snapshot(arg=None):
        return snapshot(target_session(), "torch.cuda.memory._snapshot", arg)

    def get_metadata():
        return getattr(_tls, "meta", "")

    def set_metadata(metadata):
        if not isinstance(metadata, str):
            raise TypeError(f"_cuda_setMemoryMetadata(): incompatible function arguments: expected a str, "
                            f"got {type(metadata).__name__}")
        _tls.meta = metadata

    def metadata_supported():
        return True  # the worker's native caching allocator records it

    def attach_oom_observer(observer):
        if not callable(observer):
            raise TypeError("_cuda_attach_out_of_memory_observer(): the observer must be callable")
        _observers.append(observer)

    def get_allocator():
        return DEFAULT_ALLOCATOR

    def begin_thread(device, pool_id):
        global _pools_active
        ordinal(index(device))
        n = _pool_number(pool_id)
        _live_pools[n]._holds += 1
        _thread_pools().append(n)
        with _pools_lock:
            _pools_active += 1
        sess = target_session()
        update_hooks(sess)

    def begin_stream(device, pool_id):
        ordinal(index(device))
        if not cuda.is_current_stream_capturing():
            raise RuntimeError("Expected stream capture to be under way")
        pid = (index(pool_id[0]), index(pool_id[1]))
        pool = _live_pools.get(pid[1]) if pid[0] == 0 else None
        if pool is not None:
            pool._holds += 1
        _stream_pools.setdefault(torch.cuda.current_stream().stream_id, []).append(pid)

    def end(device, pool_id):
        global _pools_active
        ordinal(index(device))
        pid = (index(pool_id[0]), index(pool_id[1]))
        pools = _thread_pools()
        if pid[0] == 0 and pid[1] in pools:
            # The last begin of this pool on this thread ends.
            del pools[len(pools) - 1 - pools[::-1].index(pid[1])]
            with _pools_lock:
                _pools_active -= 1
            if _pools_active == 0:
                sess = open_session()
                if sess is not None:
                    update_hooks(sess)
            return
        for ids in _stream_pools.values():
            if pid in ids:
                ids.remove(pid)
                return

    def release_pool(device, pool_id):
        ordinal(index(device))
        pid = (index(pool_id[0]), index(pool_id[1]))
        pool = _live_pools.get(pid[1]) if pid[0] == 0 else None
        if pool is not None and pool._holds > 0:
            pool._holds -= 1

    out = {
        "_cuda_record_memory_history": record,
        "_cuda_record_memory_history_legacy": record_legacy,
        "_cuda_isHistoryEnabled": history_enabled,
        "_cuda_memorySnapshot": memory_snapshot,
        "_cuda_getMemoryMetadata": get_metadata,
        "_cuda_setMemoryMetadata": set_metadata,
        "_cuda_memoryMetadataSupported": metadata_supported,
        "_cuda_attach_out_of_memory_observer": attach_oom_observer,
        "_cuda_getAllocator": get_allocator,
        "_cuda_beginAllocateCurrentThreadToPool": begin_thread,
        "_cuda_beginAllocateCurrentStreamToPool": begin_stream,
        "_cuda_endAllocateToPool": end,
        "_cuda_releasePool": release_pool,
    }
    # Bindings newer PyTorch added: only where the installed version has
    # them or the wrapper that calls them.
    wrappers = {"_cuda_memoryMetadataSupported": "_memory_metadata_supported",
                "_cuda_getMemoryMetadata": "_get_memory_metadata", "_cuda_setMemoryMetadata": "_set_memory_metadata"}
    for name in list(out):
        w = wrappers.get(name)
        if w is not None and name not in C.__dict__ and w not in mem.__dict__:
            del out[name]
            continue
        out[name].__name__ = out[name].__qualname__ = name

    original = mem.__dict__.get("MemPool")

    class MemPool:
        """A memory pool of the logical CUDA device's worker allocator (ADR-169)."""

        def __init__(self, allocator=None, use_on_oom: bool = False, no_split: bool = False):
            if allocator is not None and allocator is not DEFAULT_ALLOCATOR:
                raise ReflopError("torch.cuda.MemPool with a custom allocator is unsupported under reflop run. "
                                  "Native allocator pointers and libraries are local to a CUDA process. Use "
                                  "MemPool() for a pool of the default allocator.")
            sess = target("torch.cuda.MemPool")
            self._use_on_oom, self._no_split = bool(use_on_oom), bool(no_split)
            self._allocator = allocator
            self._id = (0, next(pool_ids))
            self._holds = 0
            self._graphs: weakref.WeakSet = weakref.WeakSet()
            self._sess = weakref.ref(sess)
            _live_pools[self._id[1]] = self
            _create(sess, self, self._id[1])
            weakref.finalize(self, _dropped, self._sess, self._id[1])

        @property
        def id(self) -> tuple[int, int]:
            return self._id

        def use_count(self) -> int:
            graphs = sum(1 for g in list(self._graphs) if g._holds_pool(self._id))
            return 1 + self._holds + graphs

        def snapshot(self, include_traces=True):
            return cuda.memory_snapshot(self._id, include_traces=include_traces)

        def __repr__(self) -> str:
            return f"<torch.cuda.MemPool {self._id} of the reFLOP device>"

    if original is not None:
        MemPool.__doc__ = original.__doc__
        MemPool.__module__ = original.__module__
        MemPool.__qualname__ = MemPool.__name__ = "MemPool"
        if "allocator" in original.__dict__:  # PyTorch 2.10–2.12
            MemPool.allocator = property(lambda self: self._allocator, doc=original.__dict__["allocator"].__doc__)
        if "allocator_device" in original.__dict__:  # PyTorch 2.16
            MemPool.allocator_device = property(lambda self: None)
        if "from_py_allocator" in original.__dict__:  # PyTorch 2.16: Python allocator functions
            def from_py_allocator(cls, *args, **kwargs):
                raise ReflopError("torch.cuda.MemPool.from_py_allocator is unsupported under reflop run. "
                                  "Allocator functions in the Guest's process cannot allocate the Owner's memory. "
                                  "Use MemPool() for a pool of the default allocator.")
            MemPool.from_py_allocator = classmethod(from_py_allocator)
        if "snapshot" in original.__dict__:
            import inspect

            if "include_traces" not in inspect.signature(original.snapshot).parameters:
                def snapshot_210(self):  # PyTorch 2.10–2.12
                    return cuda.memory_snapshot(self._id)
                MemPool.snapshot = snapshot_210
    native_use = mem.__dict__.get("use_mem_pool")

    @contextlib.contextmanager
    def use_mem_pool(pool, device=None):
        device_index = cuda.current_device() if device is None else cuda._get_device_index(device)
        begin_thread(device_index, pool.id)
        try:
            if cuda.is_current_stream_capturing():
                from ._shim_graphs import capturing_graph

                g = capturing_graph()
                if g is not None:
                    g._retain_pool(pool)
            yield
        finally:
            end(device_index, pool.id)
            release_pool(device_index, pool.id)

    if native_use is not None:
        use_mem_pool = wraps(native_use)(use_mem_pool)
    out["MemPool"] = MemPool
    out["use_mem_pool"] = use_mem_pool

    annotate_native = mem.__dict__.get("_annotate_tensor")
    if annotate_native is not None:
        @wraps(annotate_native)
        def _annotate_tensor(tensor, metadata):
            return annotate(target_session(), "torch.cuda.memory._annotate_tensor", tensor, metadata)

        out["_annotate_tensor"] = _annotate_tensor
    return out


def install(target_session, open_session, ordinal, pool_ids) -> None:
    """Replace the allocator history, snapshot and pool entry points of
    torch.cuda and torch._C."""
    from . import _syncs

    C, cuda = torch._C, torch.cuda
    mem = cuda.memory
    for name, fn in bindings(target_session, open_session, ordinal, pool_ids).items():
        if name.startswith("_cuda_"):
            setattr(C, name, fn)
            if name in mem.__dict__:
                setattr(mem, name, fn)  # imported by name into torch.cuda.memory
        else:
            for ns in (cuda, mem):
                if name in ns.__dict__:
                    setattr(ns, name, fn)
    _syncs.oom_observer = observe


def pool_used(graph, pool_id) -> None:
    """A CUDA graph captured into or retained a pool (_shim_graphs): a
    MemPool counts it in use_count while the graph holds it."""
    pid = tuple(pool_id)
    if pid[0] == 0:
        pool = _live_pools.get(pid[1])
        if pool is not None:
            pool._graphs.add(graph)
