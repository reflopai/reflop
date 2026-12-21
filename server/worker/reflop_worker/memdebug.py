# SPDX-License-Identifier: Apache-2.0
"""The allocator history, snapshots and memory pools of a session's worker (ADR-169).

One worker serves one session, so its CUDA caching allocator is the
session's own: under reflop run, torch.cuda.memory._record_memory_history,
_snapshot and torch.cuda.MemPool act on it.

A snapshot leaves out what belongs to the Owner's machine. Addresses are
shifted by an offset chosen per session, streams are numbered in the order
they appear, pools the worker made for itself (CUDA graphs) read as the
default pool, and the worker never records stacks. The Guest records its
own: each op it sends carries a number, its site (compute.proto Tags),
which the worker hands the allocator as the thread's memory metadata while
the op runs. Trace entries come back with that number, and the Guest puts
its own stack and metadata behind it. Blocks have no metadata, so the
worker remembers which site made each stored handle while history is on.

The whole GPU's free memory in an OOM entry or an OOM error is the Owner's
to show (ADR-167): it is 0 unless the Owner allowed gpu-info, which
reflopd checks again on the way out.
"""

from __future__ import annotations

import contextlib
import json
import secrets
import weakref

import torch

from ._pb import compute_pb2 as cpb
from .errors import ReflopError

_FULL = 2  # execute.FULL: a plan with every check (execute.py imports this module)

HISTORY_MAX_ENTRIES = 1_000_000  # trace entries the worker keeps at most (about 60 MB of host memory)
POOLS_MAX = 1024  # Guest memory pools a session holds at once
SITE_MAX = (1 << 32) - 1

ACTIONS = {
    "alloc": cpb.MEMORY_ALLOC, "free_requested": cpb.MEMORY_FREE_REQUESTED,
    "free_completed": cpb.MEMORY_FREE_COMPLETED, "segment_alloc": cpb.MEMORY_SEGMENT_ALLOC,
    "segment_free": cpb.MEMORY_SEGMENT_FREE, "segment_map": cpb.MEMORY_SEGMENT_MAP,
    "segment_unmap": cpb.MEMORY_SEGMENT_UNMAP, "snapshot": cpb.MEMORY_SNAPSHOT, "oom": cpb.MEMORY_OOM,
    "annotate": cpb.MEMORY_ANNOTATE,
}
ACTION_NAMES = {code: name for name, code in ACTIONS.items()}
STATES = {
    "active_allocated": cpb.MemoryBlock.STATE_ACTIVE_ALLOCATED,
    "active_pending_free": cpb.MemoryBlock.STATE_ACTIVE_PENDING_FREE,
    "inactive": cpb.MemoryBlock.STATE_INACTIVE,
}
_H = cpb.MemoryHistory
# The allocator settings a snapshot reports, and the type of each value.
_SETTINGS = {
    "PYTORCH_CUDA_ALLOC_CONF": str, "max_split_size": int, "garbage_collection_threshold": float,
    "expandable_segments": bool, "pinned_num_register_threads": int, "release_lock_on_cudamalloc": bool,
    "pinned_use_cuda_host_register": bool, "graph_capture_record_stream_reuse": bool,
    "max_round_threshold": int, "max_cached_size": int, "roundup_power2_divisions": dict,
}


# The allocator's last OOM, (size, device_total, device_free): one observer
# per process, which holds no session (in-process sessions come and go).
_last_oom: list = [None]
_observing = False


def _observe_oom(device, size, device_total, device_free) -> None:
    _last_oom[0] = (int(size), int(device_total), int(device_free))


def _raw_snapshot(traces: bool) -> dict:
    """The allocator's whole snapshot. Its pool filter is never used:
    PyTorch 2.14's binding drops a reference to each item of the pool-id
    tuple (fixed in 2.15, pytorch#199044), which frees an int above 256 that
    the worker still holds, and the cu126 runtime pins 2.14.1. 0 and the
    bools are immortal, so (0, 0, traces) is safe."""
    return torch._C._cuda_memorySnapshot((0, 0, bool(traces)))


def caught(err: ReflopError) -> ReflopError:
    """err converts a torch.OutOfMemoryError just caught: it takes the
    allocator's record of that OOM, so no later error gets it."""
    err.oom, _last_oom[0] = _last_oom[0], None
    return err


def _tag(site: int) -> str:
    return str(site) if site else ""


def _site(meta) -> int:
    """The site a trace entry's metadata names: the worker sets only
    decimal site numbers, so anything else is no site."""
    if isinstance(meta, str) and meta.isdigit() and len(meta) <= 10:
        n = int(meta)
        if n <= SITE_MAX:
            return n
    return 0


class MemoryDebug:
    """A CUDA worker's allocator history, snapshots and Guest memory pools."""

    def __init__(self, session) -> None:
        self.s = session
        self.device = session.device
        self.recording = False
        # Subtracted from every address shown: a multiple of 2 MiB below
        # 2^45, under the addresses CUDA gives a process on x86-64 and
        # aarch64 Linux (2^46 and up), so the order and the distances stay.
        self.offset = secrets.randbelow(1 << 24) << 21
        self.streams: dict[int, int] = {0: 0}
        self.pools: dict[int, torch.cuda.MemPool] = {}  # Guest number -> the worker's pool
        self.pool_numbers: dict[tuple, int] = {}  # the worker's pool id -> Guest number
        self.use_on_oom: dict[int, bool] = {}  # Guest number -> MemPool(use_on_oom=...)
        # The site of each stored handle's call, recorded while history is
        # on: blocks carry no metadata.
        self.handle_sites: dict[bytes, tuple] = {}  # handle -> (site, its storage's address then)
        self.green = None  # green.GreenContexts of the session (ADR-170)
        global _observing
        if not _observing:
            torch._C._cuda_attach_out_of_memory_observer(_observe_oom)
            _observing = True
        _last_oom[0] = None

    # ------------------------------------------------------------ history

    def record(self, h: cpb.MemoryHistory) -> None:
        """torch.cuda.memory._record_memory_history on the worker's allocator,
        without stacks and with at most HISTORY_MAX_ENTRIES entries."""
        skip = []
        for a in h.skip_actions:
            name = ACTION_NAMES.get(a)
            if name is None:
                raise ReflopError(cpb.ERROR_BINDING, f"unknown allocator action {a}")
            skip.append(name)
        if h.record == _H.RECORD_OFF:
            enabled = None
        elif h.record == _H.RECORD_STATE:
            enabled = "state"
        else:
            enabled = "all"
        entries = min(h.max_entries, HISTORY_MAX_ENTRIES) if h.max_entries else 1
        torch.cuda.memory._record_memory_history(enabled, context=None, stacks="python", max_entries=entries,
                                                 device=self.device, clear_history=h.clear,
                                                 skip_actions=skip)
        self.recording = enabled is not None

    def site_handles(self, handles, sites) -> None:
        """Stored handles made by calls with these sites (history on).
        Freed handles leave at the next snapshot, or here once they are
        half the table."""
        table = self.s.handles.t
        for h, site in zip(handles, sites, strict=True):
            t = table.get(h)
            if site and t is not None:
                # With the storage it names: a handle rebound by a later
                # untagged call shows no site, not this one.
                self.handle_sites.pop(h, None)  # a rebound handle moves to the end
                self.handle_sites[h] = (site, t.untyped_storage().data_ptr())
        if len(self.handle_sites) > 2 * len(self.s.handles.t) + 1024:
            table = self.s.handles.t
            for h in [h for h in self.handle_sites if h not in table]:
                del self.handle_sites[h]

    @contextlib.contextmanager
    def tagged(self, site: int, pool: int):
        """Allocations in the block carry site and go to Guest pool `pool`."""
        p = self.pool(pool) if pool else None
        if site:
            torch._C._cuda_setMemoryMetadata(_tag(site))
        if p is not None:
            torch._C._cuda_beginAllocateCurrentThreadToPool(self.device.index or 0, p.id)
        try:
            yield
        finally:
            if p is not None:
                torch._C._cuda_endAllocateToPool(self.device.index or 0, p.id)
                torch._C._cuda_releasePool(self.device.index or 0, p.id)
            if site:
                torch._C._cuda_setMemoryMetadata("")

    def check_tags(self, tags: cpb.Tags, n: int) -> tuple | None:
        """An execute's sites, pools and green contexts, checked before
        anything runs: each list empty or one entry per node, every pool and
        context the session's. Returns (sites, pools, streams) as lists, the
        streams being the green contexts' (ADR-170) or None per node; any
        of the three None when it has no entry, or None when none has one."""
        sites, pools, contexts = list(tags.sites), list(tags.pools), list(tags.contexts)
        if sites and len(sites) != n:
            raise ReflopError(cpb.ERROR_BINDING, f"{len(sites)} node sites for {n} nodes", cpb.STAGE_E1_BINDINGS)
        if pools:
            if len(pools) != n:
                raise ReflopError(cpb.ERROR_BINDING, f"{len(pools)} node pools for {n} nodes", cpb.STAGE_E1_BINDINGS)
            for p in set(pools):
                if p:
                    self.pool(p)
        streams = None
        if contexts:
            if len(contexts) != n:
                raise ReflopError(cpb.ERROR_BINDING, f"{len(contexts)} node green contexts for {n} nodes",
                                  cpb.STAGE_E1_BINDINGS)
            if any(contexts):
                of = {c: self.green.stream(c) for c in set(contexts) if c}
                streams = [of[c] if c else None for c in contexts]
        if not any(sites):
            sites = None
        if not any(pools):
            pools = None
        if sites is None and pools is None and streams is None:
            return None
        return sites, pools, streams

    def run_tagged(self, plans, sites, pools, streams=None):
        """Yield plans (Executor.nodes), each while its node's site is the
        thread's memory metadata, its pool takes the thread's allocations
        and its green context's stream is current. Closing the generator
        ends all three. sites, pools, streams: from check_tags, any may be
        None. A node on another stream than the one before it runs after
        everything queued before it, and the session's stream is current
        again, after the last node's work, when the generator ends (ADR-170):
        the session's order holds, and a block one stream frees is reused on
        it only after the other stream's earlier work."""
        dev = self.device.index or 0
        set_meta = torch._C._cuda_setMemoryMetadata
        begin, end = torch._C._cuda_beginAllocateCurrentThreadToPool, torch._C._cuda_endAllocateToPool
        release = torch._C._cuda_releasePool
        meta, cur = "", None
        base = torch.cuda.current_stream(self.device) if streams else None
        on = None  # the green stream current now, or None for base
        try:
            for plan in plans:
                i = plan[1].index
                if sites:
                    tag = _tag(sites[i])
                    if tag != meta:
                        set_meta(tag)
                        meta = tag
                if pools:
                    # No buffer reuse across pools: donation is off for the
                    # whole program (run_plan_tagged), and clone elision too.
                    if plan[0] == _FULL:
                        if plan[15] is not None:
                            plan = plan[:15] + (None,) + plan[16:]
                    elif plan[9] is not None:
                        plan = plan[:9] + (None,)
                    want = self.pools[pools[i]] if pools[i] else None
                    if want is not cur:
                        if cur is not None:
                            end(dev, cur.id)
                            release(dev, cur.id)
                        if want is not None:
                            begin(dev, want.id)
                        cur = want
                if streams:
                    s = streams[i]
                    if s is not on:
                        nxt = base if s is None else s
                        nxt.wait_stream(base if on is None else on)
                        torch.cuda.set_stream(nxt)
                        on = s
                yield plan
        finally:
            if on is not None:
                base.wait_stream(on)
                torch.cuda.set_stream(base)
            if cur is not None:
                end(dev, cur.id)
                release(dev, cur.id)
            if meta:
                set_meta("")

    def resolve_outputs(self, prog, outs: list, sites, pools) -> list:
        """The program's outputs with their lazy conj/neg bits resolved in the
        pool, and under the site, of the node that made each (Executor.finish
        would resolve them later, outside both)."""
        from .safetensors import resolved

        out = []
        for ref, t in zip(prog.outputs, outs, strict=True):
            if isinstance(t, torch.Tensor) and (t.is_conj() or t.is_neg()) and ref.node >= 0:
                with self.tagged(sites[ref.node] if sites else 0, pools[ref.node] if pools else 0):
                    t = resolved(t)
            out.append(t)
        return out

    # ------------------------------------------------------------ pools

    def pool(self, n: int) -> torch.cuda.MemPool:
        p = self.pools.get(n)
        if p is None:
            raise ReflopError(cpb.ERROR_BINDING, f"memory pool {n} is not in this session", cpb.STAGE_E1_BINDINGS)
        return p

    def create_pool(self, spec: cpb.MemPoolSpec) -> None:
        if spec.id == 0 or spec.id in self.pools:
            raise ReflopError(cpb.ERROR_BINDING, f"memory pool {spec.id} cannot be made")
        if len(self.pools) >= POOLS_MAX:
            raise ReflopError(cpb.ERROR_RESOURCE_LIMIT, f"a session holds at most {POOLS_MAX} memory pools")
        p = torch.cuda.MemPool(use_on_oom=spec.use_on_oom, no_split=spec.no_split)
        self.pools[spec.id] = p
        self.pool_numbers[tuple(p.id)] = spec.id
        self.use_on_oom[spec.id] = spec.use_on_oom

    def release_pools(self, ids) -> None:
        """The Guest dropped these pools. Their blocks stay valid while
        tensors use them, as natively."""
        if len(ids) > POOLS_MAX:
            raise ReflopError(cpb.ERROR_RESOURCE_LIMIT, f"{len(ids)} memory pools released at once")
        for n in ids:
            p = self.pools.pop(n, None)
            if p is not None:
                self.pool_numbers.pop(tuple(p.id), None)
                self.use_on_oom.pop(n, None)
                del p

    def held_free_bytes_of_weak(self):
        """held_free_bytes, through a weak reference (allocator.pool_held)."""
        ref = weakref.ref(self)

        def held() -> int:
            md = ref()
            return md.held_free_bytes() if md is not None else 0

        return held

    def held_free_bytes(self) -> int:
        """Cached memory the Guest's live pools keep: empty_cache does not
        release it, and other allocations cannot use it."""
        # A use_on_oom pool's cache serves other allocations when they would
        # otherwise fail, so it is not held from them.
        mine = {tuple(p.id) for n, p in self.pools.items() if not self.use_on_oom.get(n)}
        if not mine:
            return 0
        return sum(seg["total_size"] - seg["allocated_size"] for seg in _raw_snapshot(False)["segments"]
                   if tuple(seg["segment_pool_id"]) in mine)

    # ------------------------------------------------------------ snapshots

    def snapshot(self, pool: int, traces: bool, out: cpb.MemorySnapshot) -> None:
        """Fill out with the allocator's state: every pool, or Guest pool
        `pool`; with the history when traces."""
        p = self.pool(pool) if pool else None
        raw = _raw_snapshot(traces)
        if p is not None:
            pid = tuple(p.id)
            raw["segments"] = [seg for seg in raw.get("segments", []) if tuple(seg["segment_pool_id"]) == pid]
        gpu_info = "gpu-info" in self.s.owner_allowed
        trace_list = []
        if traces:
            dev_traces = raw.get("device_traces") or []
            i = self.device.index or 0
            trace_list = dev_traces[i] if i < len(dev_traces) else []
        seg_sites = {}  # the segment at an address now: the site of its segment_alloc, 0 included
        for e in trace_list:
            act = e.get("action")
            if act == "segment_alloc":
                seg_sites[e["addr"]] = _site(e.get("user_metadata"))
            elif act == "segment_free":
                seg_sites.pop(e.get("addr"), None)
        block_sites = self._block_sites()
        for seg in raw.get("segments", []):
            sp = out.segments.add(
                address=self._addr(seg["address"]), total_size=seg["total_size"],
                allocated_size=seg["allocated_size"], active_size=seg["active_size"],
                requested_size=seg["requested_size"], stream=self._stream(seg["stream"]),
                large=seg["segment_type"] == "large", pool=self._pool_number(seg["segment_pool_id"]),
                expandable=bool(seg["is_expandable"]))
            for b in seg["blocks"]:
                state = STATES.get(b["state"])
                if state is None:
                    raise ReflopError(cpb.ERROR_INTERNAL, "the allocator reported an unknown block state")
                site = block_sites.get(b["address"], 0) if state != cpb.MemoryBlock.STATE_INACTIVE else 0
                sp.blocks.add(address=self._addr(b["address"]), size=b["size"],
                              requested_size=b["requested_size"], state=state, site=site)
            site = seg_sites.get(seg["address"])
            sp.site = site if site is not None else block_sites.get(seg["address"], 0)
        for e in trace_list:
            action = ACTIONS.get(e.get("action"))
            if action is None:
                continue  # an action this worker's PyTorch added: nothing to say about it
            tp = out.traces.add(action=action, size=e.get("size", 0), stream=self._stream(e.get("stream", 0)),
                                time_us=e.get("time_us", 0), pool=self._pool_number(e.get("pool_id", (0, 0))),
                                site=_site(e.get("user_metadata")))
            if "addr" in e:
                tp.addr = self._addr(e["addr"])
            if action == cpb.MEMORY_OOM:
                tp.device_free = e.get("device_free", 0) if gpu_info else 0
            internal = e.get("internal_metadata")
            if isinstance(internal, str) and internal:
                tp.internal_metadata = internal[:64]
        out.allocator_settings = json.dumps(_settings(raw.get("allocator_settings")))

    def annotate(self, h: bytes, site: int) -> None:
        """torch.cuda.memory._annotate_tensor: an annotate entry for the
        allocation behind handle h, carrying site."""
        if not site:
            raise ReflopError(cpb.ERROR_BINDING, "an annotation needs a site")
        t = self.s.handles.get(h)
        try:
            torch._C._cuda_annotateMemory(t.untyped_storage().data_ptr(), _tag(site))
        except RuntimeError:
            # No live block at that address: the caching allocator is off
            # (OP_SET_CACHING_ALLOCATOR), or the tensor is not the
            # allocator's (I11: a structured error, not a raw one). PyTorch's
            # message holds the device address: not passed on.
            raise ReflopError(cpb.ERROR_BINDING, "cannot annotate this tensor: the allocator has no block for it "
                              "(is the caching allocator off?)") from None

    def _block_sites(self) -> dict[int, int]:
        """Real address -> site of the call that made the stored handle
        there; the first handle on a storage made it."""
        out: dict[int, int] = {}
        table = self.s.handles.t
        for h, (site, ptr) in list(self.handle_sites.items()):
            t = table.get(h)
            if t is None or t.untyped_storage().data_ptr() != ptr:
                del self.handle_sites[h]
                continue
            out.setdefault(ptr, site)
        return out

    def _addr(self, a: int) -> int:
        return (a - self.offset) & ((1 << 64) - 1)

    def _stream(self, s: int) -> int:
        n = self.streams.get(s)
        if n is None:
            n = self.streams[s] = len(self.streams)
        return n

    def _pool_number(self, pid) -> int:
        """A Guest pool's number; the default pool and the worker's own read as 0."""
        return self.pool_numbers.get(tuple(pid), 0)

    # ------------------------------------------------------------ OOM

    def oom(self, err: cpb.Error, last: tuple) -> None:
        """Attach an allocator OOM (caught) to an OUT_OF_MEMORY error."""
        if err.code != cpb.ERROR_OUT_OF_MEMORY:
            return
        size, total, free = last
        err.oom.size, err.oom.device_total = size, total
        err.oom.device_free = free if "gpu-info" in self.s.owner_allowed else 0


def _settings(raw) -> dict:
    """The allocator settings, only the known keys with values of their type."""
    out = {}
    if not isinstance(raw, dict):
        return out
    for k, kind in _SETTINGS.items():
        v = raw.get(k)
        if kind is dict:
            if isinstance(v, dict):
                out[k] = {str(a): int(b) for a, b in v.items() if isinstance(b, int)}
        elif kind is float and isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = float(v)
        elif isinstance(v, kind) and (kind is bool or not isinstance(v, bool)):
            out[k] = v[:256] if isinstance(v, str) else v
    return out
