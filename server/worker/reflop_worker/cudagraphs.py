# SPDX-License-Identifier: Apache-2.0
"""Replay a captured program as a CUDA graph (ADR-076).

A Guest's captured step (reflop.capture) sends the same validated program
again and again. Run normally, the worker launches every kernel from Python,
one node at a time; for programs of many small kernels (LSTM and GRU steps,
small batches) that launch cost, not the GPU, sets the step time. Here the
worker records its own node loop (Executor.nodes) for such a program into a
CUDA graph once and replays it.

Nothing about what runs changes. The Guest still sends only FlopIR; the
graph holds the same PyTorch kernels the plan would launch, recorded by the
worker from a program that passed V1-V5. Guests cannot ask for capture
(PLAN.md §8.7 keeps CUDA graph ops out of the opset).

Every per-execute check still runs before every replay (R7, I4). A capture
runs no kernel and cannot read device values, so a recorded segment holds
only nodes whose runtime checks are index-range checks (GRAPH_CHECKS) that
can be decided before the replay. Before each replay, check_pass runs those
checks with the real check functions on data-free stand-ins (meta tensors)
that carry the shapes and the known value ranges of the current inputs; a
check that would need to read device values fails there, and that execute
takes the normal path, which measures.

A node whose check reads values (reflop.guard, ADR-124; bce, probability,
...) or whose index check could not be decided at the capture is a cut
(ADR-125): the program is recorded as several graphs, and each group of
consecutive cuts runs between them, outside any graph, with its real checks
on the real values, every execute. Before a cut group runs, the value range
of every integer tensor it reads is set again from this execute's check
pass, or cleared: a range left from the capture or an earlier replay
describes values that are gone. Its new outputs are copied into buffers the
later graphs read. A failed check raises as on the normal path, before
anything is committed; the post hook of the last guard (release of the
replaced handles, GuardsPassed) runs in its cut group as it would there.

Inputs that change between executes are copied into the graph's own input
buffers, outputs are copied out of the graph's memory pool, and inputs that
are the same tensor every time (frozen weights, datasets) are read where
they are. A recorded graph never writes an input (writes.py) and runs
without buffer donation (ADR-120). Donation in another program can update a
tensor such a graph reads in place; the graph then reads the new values,
as it would a new tensor. An input whose handle the execute rebinds is
always copied in, even when donation keeps its tensor object. A dataset is
read in place only from its device copy: a gather from a dataset kept on the
host goes through a host buffer, which a replay would not refill, so such a
program is never recorded.

Whether a graph is used is measured per program, as ADR-072 does for
attention: after the capture, TRIAL executes of each kind, timed with a
device sync (the normal path's first, then its cached memory is released
and the graph recorded), and the graph is kept only if it is faster by
MARGIN.
"""

from __future__ import annotations

import collections
import statistics
import sys
import time
import weakref

import torch

from . import allocator, natives, validators
from ._pb import compute_pb2 as cpb
from .datasets import DatasetTensor
from .errors import ReflopError
from .execute import FULL, SIMPLE
from .graph import Ref

# Runtime validators that only compare index ranges against shapes and
# arguments (validators.bounds): decidable without reading device values when
# the ranges are known.
GRAPH_CHECKS = frozenset({
    "dim_index", "advanced_index", "embedding", "embedding_backward", "embedding_renorm", "pool_indices",
    "max_unpool", "nll_loss", "take", "dataset_gather", "bounds_check",
})

MIN_NODES = 32    # smaller programs (eager steps) gain little and would each cost a capture
#                   (a foreach node counts once per tensor, _launches)
WARM = 3          # identical executes (same scalars) before a capture
TRIAL = 5         # timed executes of each kind after a capture
MARGIN = 0.97     # the graph must be at least 3 % faster
MAX_GRAPHS = 4    # programs with graphs held per session
# Graphs held beyond this many count every held pool toward the Guest's
# device memory quota (GH#203): a pool is reserved, not allocated, so the
# quota check would not see it.
QUOTA_FREE_GRAPHS = 2
MAX_CUTS = 8      # cut groups (ADR-125) per recorded program
MAX_TRIES = 2     # captures per program
MAX_MISSES = 8    # executes the check pass could not decide before a program is given up
BUSY = 0.95       # min share of an execute's time the host spends queueing it, for a capture
# PyTorch's stream pool, made by the worker's first capture stream and kept
# for the worker's lifetime (measured 68 MiB on an RTX 5070, outside the
# allocator).
STREAM_POOL = 68 << 20

COUNT, TRIAL_PLAN, CAPTURE, TRIAL_GRAPH, GRAPH, OFF = range(6)


def _nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def _log(msg: str) -> None:
    sys.stderr.write(f"reflop-worker: cuda graph: {msg}\n")
    sys.stderr.flush()


class Entry:
    __slots__ = ("state", "count", "scalars", "inputs", "same", "tries", "misses", "graph", "static", "stable",
                 "outs", "moved", "times", "held", "queued", "copy_in", "copy_dst", "uniq", "out_ref",
                 "moved_ref", "cuts")

    def __init__(self) -> None:
        self.state = COUNT
        self.count = 0
        self.scalars = None
        self.inputs: list | None = None   # weak references to the tensors bound last time
        self.same: list | None = None     # per tensor input: the same tensor every time so far
        self.tries = 0
        self.misses = 0
        self.graph = None                 # the pieces: (graph,) or (plans, reads, keep) for a cut group
        self.cuts: frozenset = frozenset()  # node indexes run in cut groups
        self.static: dict = {}            # input index -> the graph's buffer
        self.stable: dict = {}            # input index -> the tensor the graph reads in place
        self.outs: list = []              # per program output: the graph's tensor
        self.moved: list = []             # (input index, graph tensor) for written copies (writes.py)
        self.times = {TRIAL_GRAPH: [], TRIAL_PLAN: []}
        self.held = 0
        self.queued: list = []            # per timed normal execute: host time to queue it / its time
        # The copies around a replay, worked out at the capture (replay):
        self.copy_in: list = []           # input indexes copied into the graph's buffers
        self.copy_dst: list = []          # those buffers, in the same order
        self.uniq: list = []              # the graph's tensors copied out, each once
        self.out_ref: list = []           # per program output: an index into uniq, or (the input it passes through,)
        self.moved_ref: list = []         # per written copy: (input index, an index into uniq or (input,))

    def release(self) -> None:
        self.graph, self.cuts = None, frozenset()
        self.static, self.stable, self.outs, self.moved = {}, {}, [], []
        self.copy_in, self.copy_dst, self.uniq, self.out_ref, self.moved_ref = [], [], [], [], []


class GraphCache:
    def __init__(self, executor) -> None:
        self.x = executor
        self.dev = executor.device
        self.e: collections.OrderedDict[bytes, Entry] = collections.OrderedDict()
        self.busy = None  # callable: True while a checkpoint is being written
        # One stream for every warm-up and capture: each stream that runs a
        # cuBLAS kernel keeps ~34 MiB outside PyTorch's allocator for good.
        self.stream = None

    # ------------------------------------------------------------ bookkeeping

    def drop(self, key: bytes, why: str = "", retry: bool = True) -> None:
        e = self.e.get(key)
        if e is None:
            return
        had = e.graph is not None
        e.release()
        if retry and e.tries < MAX_TRIES:
            e.state, e.count, e.inputs, e.same = COUNT, 0, None, None
            e.times = {TRIAL_GRAPH: [], TRIAL_PLAN: []}
            e.queued = []
        else:
            e.state = OFF
        if had:
            torch.cuda.empty_cache()
            if why:
                _log(f"{key[:4].hex()}: dropped ({why})")

    def forget(self, key: bytes) -> None:
        """The program left the session."""
        self.drop(key, retry=False)
        self.e.pop(key, None)

    def drop_all(self) -> None:
        for k in list(self.e):
            self.drop(k)

    def released(self, tensors) -> None:
        """Tensors are leaving their handles or datasets (freed, rebound,
        restored over, closed): drop the graphs that read them in place, so
        their memory is not kept alive."""
        held = [k for k, e in self.e.items() if e.graph is not None and e.stable]
        if not held:
            return
        ids = {id(t) for t in tensors if t is not None}
        for k in held:
            if any(id(t) in ids for t in self.e[k].stable.values()):
                self.drop(k, "an input it reads in place was released")

    @staticmethod
    def cut_nodes(prog) -> frozenset:
        """Nodes whose runtime check reads device values: always cuts."""
        cuts = getattr(prog, "_cg_cuts", None)
        if cuts is None:
            cuts = frozenset(p[1].index for p in prog._compiled[0]
                             if p[0] == FULL and p[8] and p[1].op.validator not in GRAPH_CHECKS)
            prog._cg_cuts = cuts
        return cuts

    @staticmethod
    def _launches(node) -> int:
        """A node's weight toward MIN_NODES. A foreach node counts as many
        nodes as its longest tensor list: it replaced an optimizer's loop of
        one node per tensor (ADR-118), and a node count alone pushed small
        models' steps under MIN_NODES (GH#219). The trial still drops a
        graph that is not faster."""
        if not node.op.name.startswith("aten._foreach_"):
            return 1
        return max((len(a) for a in node.args if isinstance(a, list) and any(isinstance(x, Ref) for x in a)),
                   default=1)

    @staticmethod
    def groups(plans: list, cuts: frozenset) -> list | None:
        """The plans as pieces: [False, plans] to record, [True, plans] for a
        cut group; None if the program cannot be recorded around these cuts."""
        pieces: list = []
        for p in plans:
            cut = p[1].index in cuts
            if cut and p[0] == FULL and (p[13] is not None or p[16] is not None):
                return None  # a written-argument copy or attention state would have to cross the graph
            if pieces and pieces[-1][0] == cut:
                pieces[-1][1].append(p)
            else:
                pieces.append([cut, [p]])
        recorded = [p for cut, ps in pieces if not cut for p in ps]
        # A reflop.lstm/gru node launches a few kernels per timestep
        # (ADR-077), so its program is launch-bound however few nodes it has.
        big = (sum(GraphCache._launches(p[1]) for p in recorded) >= MIN_NODES
               or any(p[1].op.name in natives.SEQUENCE_OPS for p in recorded))
        if not big or sum(1 for cut, _ in pieces if cut) > MAX_CUTS:
            return None
        return pieces

    @staticmethod
    def eligible(prog) -> bool:
        ok = getattr(prog, "_cg_ok", None)
        if ok is None:
            # Explicit generators are bound per execute (ADR-171): a recorded
            # graph would keep the ones of its capture.
            ok = not prog.generators and GraphCache.groups(prog._compiled[0], GraphCache.cut_nodes(prog)) is not None
            prog._cg_ok = ok
        return ok

    # ------------------------------------------------------------ the check pass

    def check_pass(self, prog, env: list, scalars: list, measure: bool, skip: frozenset = frozenset(),
                   undecided: set | None = None):
        """Every runtime check of the program but those of the nodes in skip
        (cuts, checked where they run), run before a replay on meta tensors
        with the current inputs' shapes, strides and known value ranges,
        propagating ranges as the plan does. Returns {slot: range} for the
        integer values it knows a range of, or None if some check cannot be
        decided without reading device values (the normal path then runs
        and measures). measure: measure integer inputs whose range is not
        known yet (a device sync, outside any capture). undecided: collect
        the nodes whose check could not be decided instead of giving up."""
        cp = getattr(prog, "_cg_checks", None)
        if cp is None:
            plans = prog._compiled[0]
            cp = [p for p in plans if p[0] == FULL and (p[8] or p[14])]
            meta = {}
            for p in plans:
                outs = (p[7],) if p[0] == SIMPLE else p[7]
                for s, dt, shape, _used, _lay in outs:
                    meta[s] = (dt, shape)
            prog._cg_checks, prog._cg_meta = cp, meta
        if not cp:
            return {}
        meta = prog._cg_meta
        n_in = len(prog.inputs)
        shadow: dict = {}

        def get(s):
            m = shadow.get(s)
            if m is None:
                if s < n_in and isinstance(env[s], DatasetTensor):
                    # Only its shape, dtype and scanned value range matter:
                    # dataset_gather is its only reader (graph.py).
                    real = env[s]
                    m = torch.empty(real.shape, dtype=real.dtype, device="meta")
                    validators.set_range(m, real.value_range)
                elif s < n_in:
                    real = env[s]
                    m = torch.empty_strided(real.shape, real.stride(), dtype=real.dtype, device="meta")
                    r = validators.known_range(real)
                    if r is None and measure and real.dtype in validators.INT_DTYPES:
                        r = validators.measure(real)
                        validators.set_range(real, r)
                    validators.set_range(m, r)
                else:
                    dt, shape = meta[s]
                    m = torch.empty(shape, dtype=dt, device="meta")
                shadow[s] = m
            return m

        from .execute import propagate_range

        dev = self.dev
        try:
            for p in cp:
                (_, node, _fn, _native, ptmpl, ktmpl, dyn, outs, check, _u, _f, _pre, _post, _w, ranged, _d, _a) = p
                pos = ptmpl.copy()
                kw = ktmpl.copy() if ktmpl else {}
                for is_kw, key, kind, val in dyn:
                    if kind == 0:
                        v = get(val)
                    elif kind == 1:
                        v = scalars[val]
                    elif kind == 3:
                        v = dev
                    elif kind == 5:
                        v = [scalars[i] for i in val]
                    else:
                        v = [None if x is None else get(x) for x in val]
                    if is_kw:
                        kw[key] = v
                    else:
                        pos[key] = v
                if check and node.index not in skip:
                    try:
                        validators.check_runtime(node, pos, kw)
                    except Exception:  # noqa: BLE001 - undecidable here: the node's own check reads the data
                        if undecided is None:
                            raise
                        undecided.add(node.index)
                if ranged:
                    propagate_range(node, pos, [get(o[0]) for o in outs], kw)
        except Exception:  # noqa: BLE001 - undecidable here: the normal path checks with the data
            return None
        return {s: r for s, m in shadow.items() if (r := validators.known_range(m)) is not None}

    # ------------------------------------------------------------ execute

    def run(self, x, prog, ex, env: list, scalars: list):
        """The execute's result through a graph, or None for the normal path."""
        if not self.eligible(prog):
            return None
        key = prog.graph_hash
        e = self.e.get(key)
        if e is None:
            e = self.e[key] = Entry()
        if e.state == OFF:
            return None
        n_in = len(prog.inputs)
        sc = tuple(scalars)
        if e.state != COUNT and (sc != e.scalars or any(env[i] is not t for i, t in e.stable.items())):
            self.drop(key, "inputs or scalars changed")
            return None
        if e.state in (COUNT, TRIAL_PLAN):
            # Which inputs are the same tensor (or dataset tensor) every time:
            # those are read in place. Compared through weak references, not
            # id(): a value sent inline is decoded into a new tensor each
            # execute, which can get the id of the one freed after the last
            # (GH#228). A dead reference matches nothing.
            cur = [env[i] if isinstance(env[i], (torch.Tensor, DatasetTensor)) else None for i in range(n_in)]
            if e.state == COUNT and (e.scalars != sc or e.inputs is None):
                e.scalars, e.count, e.same = sc, 0, [True] * n_in
            else:
                e.same = [s and (r() if r is not None else None) is t for s, r, t in zip(e.same, e.inputs, cur)]
            e.inputs = [weakref.ref(t) if t is not None else None for t in cur]
            # An input whose handle this execute rebinds gets a new value each
            # time, even when buffer donation (ADR-120) keeps the tensor
            # object: it is copied in, never read in place.
            rebound = {o.handle for o in ex.outputs if o.kind == cpb.OutputSpec.KIND_REBIND}
            if rebound:
                for i, b in enumerate(ex.bindings):
                    if b.WhichOneof("value") == "handle" and b.handle in rebound:
                        e.same[i] = False
            # So is an input bound through a contiguous copy (GH#218).
            if x._copies:
                for i in range(n_in):
                    if id(env[i]) in x._copies:
                        e.same[i] = False
        if e.state == COUNT:
            e.count += 1
            if e.count < WARM:
                return None
            e.state = TRIAL_PLAN
        self.e.move_to_end(key)
        if e.state == TRIAL_PLAN:
            # The normal path is timed first; its cached memory is released
            # before the capture, so the two are never held together.
            torch.cuda.synchronize(self.dev)
            t0 = time.perf_counter()
            res = x.run_plan(prog, ex, env, scalars)
            queued = time.perf_counter() - t0
            torch.cuda.synchronize(self.dev)
            dt = time.perf_counter() - t0
            e.queued.append(queued / dt if dt > 0 else 1.0)
            self.trial(key, e, TRIAL_PLAN, dt)
            return res
        if e.state == CAPTURE:
            if (self.busy is not None and self.busy()) or not allocator.caching_enabled():
                return None  # a Guest turned caching off: a capture would fail (ADR-167)
            if not self.capture(prog, env, scalars, e):
                return None
            e.state = TRIAL_GRAPH
        timed = e.state == TRIAL_GRAPH
        if timed:
            torch.cuda.synchronize(self.dev)
        t0 = time.perf_counter()
        res = self.replay(x, prog, ex, env, scalars, e)
        if res is None:
            e.misses += 1
            if e.misses > MAX_MISSES:
                e.tries = MAX_TRIES
                self.drop(key, "its checks need device values")
            return None
        if timed:
            torch.cuda.synchronize(self.dev)
            self.trial(key, e, TRIAL_GRAPH, time.perf_counter() - t0)
        return res

    def trial(self, key: bytes, e: Entry, kind: int, dt: float) -> None:
        e.times[kind].append(dt)
        if len(e.times[kind]) < TRIAL:
            return
        if kind == TRIAL_PLAN:
            # A graph saves only the host's time to launch the kernels. If the
            # host had queued them long before the device finished, the
            # device sets the pace: no capture (and no capture stream, whose
            # pool costs ~68 MiB per worker).
            q = statistics.median(e.queued[1:])
            if q < BUSY:
                _log(f"{key[:4].hex()}: not recorded, device-bound (queued in {q:.0%} of "
                     f"{statistics.median(e.times[TRIAL_PLAN][1:]) * 1e3:.3f} ms)")
                e.tries = MAX_TRIES
                self.drop(key, retry=False)
                return
            e.state = CAPTURE
            return
        # The first execute of each kind is often slower (ADR-072): skip it.
        g = statistics.median(e.times[TRIAL_GRAPH][1:])
        p = statistics.median(e.times[TRIAL_PLAN][1:])
        if g < p * MARGIN:
            e.state = GRAPH
            _log(f"{key[:4].hex()}: kept, {g * 1e3:.3f} ms vs {p * 1e3:.3f} ms per execute, "
                 f"holds {e.held / (1 << 20):.1f} MiB")
        else:
            _log(f"{key[:4].hex()}: not faster, {g * 1e3:.3f} ms vs {p * 1e3:.3f} ms per execute")
            e.tries = MAX_TRIES
            self.drop(key, retry=False)

    def capture(self, prog, env: list, scalars: list, e: Entry) -> bool:
        x, dev = self.x, self.dev
        plans, nslots, out_slots = prog._compiled
        n_in = len(prog.inputs)
        tensors = [i for i in range(n_in) if isinstance(env[i], torch.Tensor)]
        sets = [i for i in range(n_in) if isinstance(env[i], DatasetTensor)]
        e.tries += 1
        # A dataset is read in place, from its device copy, and has no buffer
        # of the graph's own to copy a different one into.
        if any(not e.same[i] or not env[i].resident() for i in sets):
            e.tries = MAX_TRIES
            self.drop(prog.graph_hash, retry=False)
            _log(f"{prog.graph_hash[:4].hex()}: not recorded, it reads a dataset kept on the host or a different "
                 "dataset each time")
            return False
        stable = {i: env[i] for i in tensors + sets if e.same[i]}
        changing = [i for i in tensors if not e.same[i]]
        # Every check outside a cut must be decidable on the host before this
        # graph can be used; measure the integer inputs now, outside the
        # capture. A check that cannot be decided becomes a cut.
        undecided: set = set()
        if self.check_pass(prog, env, scalars, measure=True, skip=self.cut_nodes(prog), undecided=undecided) is None:
            e.tries = MAX_TRIES
            self.drop(prog.graph_hash, "its checks need device values", retry=False)
            return False
        cuts = self.cut_nodes(prog) | undecided
        pieces = self.groups(plans, cuts)
        if pieces is None:
            e.tries = MAX_TRIES
            self.drop(prog.graph_hash, retry=False)
            _log(f"{prog.graph_hash[:4].hex()}: not recorded, {len(undecided)} index checks need device values")
            return False
        # Room for the graph: its input buffers, its pool (about the
        # program's peak) and the copies of its outputs.
        out_bytes = sum(dtype_size(dt, shape) for dt, shape in prog.output_meta)
        need = sum(_nbytes(env[i]) for i in changing) + prog.peak_bytes + out_bytes
        if self.stream is None:
            need += STREAM_POOL
        free = allocator.free_bytes(dev, reclaim=True)  # the cache is emptied below, before the capture
        quota = x.device_memory_quota
        if need > free // 2 or (quota and torch.cuda.memory_allocated(dev) + need > quota):
            e.tries = MAX_TRIES
            self.drop(prog.graph_hash, retry=False)
            _log(f"{prog.graph_hash[:4].hex()}: not recorded, needs ~{need >> 20} MiB")
            return False
        held = [k for k, v in self.e.items() if v.graph is not None]  # least recently used first
        while held and (len(held) >= MAX_GRAPHS or (
                quota and len(held) >= QUOTA_FREE_GRAPHS
                and torch.cuda.memory_allocated(dev) + sum(self.e[k].held for k in held) + need > quota)):
            self.drop(held.pop(0), "least recently used")
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        before = torch.cuda.memory_reserved(dev)
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state(dev)
        # The warm-up and the capture run the last guard's post hook
        # (Executor._guards_held): it must not release handles or tell the
        # client the guards held before the execute itself gets there.
        on_guards, rebound = x.on_guards, x._rebound
        x.on_guards, x._rebound = None, set()
        try:
            with torch.inference_mode():
                static = {}
                for i in changing:
                    st = env[i].clone()
                    validators.set_range(st, validators.known_range(env[i]))
                    static[i] = st
                base = [None] * nslots
                for i, t in stable.items():
                    base[i] = t
                for i, t in static.items():
                    base[i] = t
                if self.stream is None:
                    self.stream = torch.cuda.Stream(dev)
                side = self.stream
                # A stack of recurrent layers (ADR-078) runs its layers, and a
                # bidirectional layer (GH#107) its two directions, on streams
                # of their own inside the graph; make them now, outside the
                # capture, and run the warm-up the same way.
                layers = natives.stack_layers(prog)
                if layers > 1:
                    natives.prepare_streams(dev, layers - 1, avoid=[side, torch.cuda.current_stream(dev)])
                natives.OVERLAP = layers > 1
                side.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(side):
                    for _ in range(2):  # warm-up: lazy initialization must not happen inside the capture
                        x.nodes(plans, list(base), scalars, {})
                torch.cuda.current_stream(dev).wait_stream(side)
                torch.cuda.synchronize(dev)
                genv, moved, held, done, pool = list(base), {}, {}, [], None
                out_set = set(out_slots)
                for cut, ps in pieces:
                    if not cut:
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, pool=pool, stream=side, capture_error_mode="thread_local"):
                            x.nodes(ps, genv, scalars, moved, held=held)
                        if pool is None:
                            pool = graph.pool()
                        done.append((graph,))
                        if len(pieces) > 1:
                            graph.replay()  # the values a cut group reads
                        continue
                    # A cut group runs as it will on every replay, here with
                    # this execute's values: what it reads, and the buffers
                    # the later graphs read its outputs from.
                    # (Every node in one is FULL: it has a runtime check.)
                    made = {o[0] for p in ps for o in p[7]}
                    reads = {}
                    for p in ps:
                        for _is_kw, _key, kind, val in p[6]:
                            for sl in (val,) if kind == 0 else val if kind == 2 else ():
                                if sl is not None and sl not in made and genv[sl] is not None:
                                    reads.setdefault(sl, genv[sl])
                    x.nodes(ps, genv, scalars, moved, held=held)
                    keep = [(o[0], genv[o[0]]) for p in ps for o in p[7]
                            if (o[3] or o[0] in out_set) and isinstance(genv[o[0]], torch.Tensor)]
                    done.append((ps, tuple(reads.items()), tuple(keep)))
                torch.cuda.synchronize(dev)
                # Which input each written copy stands for (writes.py). A
                # kernel that wrote a node output, not an input (atan2.out
                # into an intermediate, batch norm's running stats computed
                # in the graph), has nothing to commit.
                where = {id(t): i for i, t in list(static.items()) + list(stable.items())}
                written = [(where[id(root)], c) for root, c in moved.values() if id(root) in where]
        except Exception as err:  # noqa: BLE001 - any failure: this program keeps the normal path
            torch.cuda.synchronize(dev)
            # A check that failed on this execute's values (a guard): the
            # normal path raises it; the program may be recorded later.
            self.drop(prog.graph_hash, retry=isinstance(err, ReflopError))
            if not isinstance(err, ReflopError):
                e.tries = MAX_TRIES
                e.state = OFF
            torch.cuda.empty_cache()
            _log(f"{prog.graph_hash[:4].hex()}: not recorded ({type(err).__name__}: {str(err)[:200]})")
            return False
        finally:
            x.on_guards, x._rebound = on_guards, rebound
            natives.OVERLAP = False
            # Warm-up and capture must not advance the Guest's random streams.
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(cuda_rng, dev)
        e.graph, e.cuts, e.static, e.stable = done, frozenset(undecided | self.cut_nodes(prog)), static, stable
        e.outs = [genv[s] for s in out_slots]
        e.moved = written
        e.copy_in = list(static)
        e.copy_dst = [static[i] for i in e.copy_in]
        # Which graph tensors a replay copies out of the pool: each once,
        # however many outputs or written copies it is. An input passed
        # through is immutable and not copied.
        stable_ids = {id(t) for t in stable.values()}
        uniq, pos = [], {}

        def ref(t):
            if id(t) in stable_ids:
                return (t,)
            k = pos.get(id(t))
            if k is None:
                k = pos[id(t)] = len(uniq)
                uniq.append(t)
            return k

        e.out_ref = [ref(t) for t in e.outs]
        e.moved_ref = [(i, ref(t)) for i, t in written]
        e.uniq = uniq
        torch.cuda.empty_cache()
        e.held = torch.cuda.memory_reserved(dev) - before
        ncut = sum(len(ps) for cut, ps in pieces if cut)
        ngroups = sum(1 for cut, _ in pieces if cut)
        _log(f"{prog.graph_hash[:4].hex()}: recorded {len(plans) - ncut} nodes in {len(pieces) - ngroups} graphs "
             f"around {ngroups} cut groups of {ncut} nodes, {len(changing)} inputs copied, {len(stable)} read in "
             f"place, holds {e.held / (1 << 20):.1f} MiB")
        return True

    def replay(self, x, prog, ex, env: list, scalars: list, e: Entry):
        # Measuring an input here is the sync the normal path's check would make.
        ranges = self.check_pass(prog, env, scalars, measure=True, skip=e.cuts)
        if ranges is None:
            return None
        t0 = time.perf_counter()
        with torch.inference_mode():
            # One launch for all the input copies and one for all the output
            # copies: empty_like keeps a dense tensor's strides as clone()
            # does (clone is empty_like and copy_), and the output copies
            # are new tensors, as clone()'s were.
            if e.copy_in:
                torch._foreach_copy_(e.copy_dst, [env[i] for i in e.copy_in])
            held: dict = {}
            for piece in e.graph:
                if len(piece) == 1:
                    piece[0].replay()
                else:
                    self.run_cut(x, prog, piece, scalars, ranges, e.stable, held)
            news = [torch.empty_like(t) for t in e.uniq]
            if news:
                torch._foreach_copy_(news, e.uniq)
            outs = [r[0] if type(r) is tuple else news[r] for r in e.out_ref]
            moved = {}
            for i, r in e.moved_ref:
                c = r[0] if type(r) is tuple else news[r]
                moved[id(c)] = [env[i], c]
        _plans, _nslots, out_slots = prog._compiled
        for k, s in enumerate(out_slots):
            r = ranges.get(s)
            if r is not None:
                validators.set_range(outs[k], r)
        return x.finish(prog, ex, outs, moved, t0)


    @staticmethod
    def run_cut(x, prog, piece, scalars: list, ranges: dict, stable: dict, held: dict) -> None:
        """One cut group of a replay, eagerly, with its real checks."""
        plans, reads, keep = piece
        genv = [None] * prog._compiled[1]
        # The integer tensors it reads hold this execute's values: their
        # ranges come from this execute's check pass, or are unknown.
        stable_ids = {id(t) for t in stable.values()}
        fresh: dict = {}
        for sl, t in reads:
            genv[sl] = t
            if isinstance(t, torch.Tensor) and t.dtype in validators.INT_DTYPES and id(t) not in stable_ids:
                r = ranges.get(sl)
                if fresh.get(id(t), (t, None))[1] is None:
                    fresh[id(t)] = (t, r)
        for t, r in fresh.values():
            if r is None:
                validators.clear_range(t)
            else:
                validators.set_range(t, r)
        x.nodes(plans, genv, scalars, {}, held=held)
        for sl, buf in keep:
            new = genv[sl]
            if new is not buf:
                buf.copy_(new)


def dtype_size(dt: torch.dtype, shape) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n * torch.empty((), dtype=dt).element_size()
