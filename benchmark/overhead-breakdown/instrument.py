# SPDX-License-Identifier: Apache-2.0
"""Exclusive-time counters for the Guest client and the worker (benchmark only; nothing here ships).

Each hook wraps one function and adds its wall time, less the time of hooked functions it calls, to a category.
Times are summed across threads (the client's autograd thread records the backward pass while the main thread
waits in backward(), so the two never run at once). Instrumented runs are only used for shares: timing comes from
runs without hooks.

The worker reads window markers from Ping requests with magic nonces (MARK_START, MARK_END) that the client sends
around its timed windows, and writes the per-window totals to $LAB_WORKER_PROF when it exits.
"""

from __future__ import annotations

import collections
import json
import os
import threading
import time

MARK_START = 0x1AB0_5747_0001
MARK_END = 0x1AB0_5747_0002

perf = time.perf_counter


class Prof:
    def __init__(self) -> None:
        self.acc: collections.defaultdict = collections.defaultdict(float)
        self.cnt: collections.Counter = collections.Counter()
        self.tls = threading.local()

    def _stack(self) -> list:
        s = getattr(self.tls, "s", None)
        if s is None:
            s = self.tls.s = []
        return s

    def wrap(self, cat: str, fn):
        acc, cnt, stack = self.acc, self.cnt, self._stack

        def hooked(*a, **k):
            st = stack()
            st.append(0.0)
            t0 = perf()
            try:
                return fn(*a, **k)
            finally:
                dt = perf() - t0
                child = st.pop()
                acc[cat] += dt - child
                cnt[cat] += 1
                if st:
                    st[-1] += dt

        hooked.__wrapped__ = fn
        hooked._lab_cat = cat
        return hooked

    def add(self, cat: str, dt: float) -> None:
        """Account dt to cat from inside a hooked function (it is taken out of the caller's own time)."""
        self.acc[cat] += dt
        self.cnt[cat] += 1
        st = self._stack()
        if st:
            st[-1] += dt

    def snap(self) -> dict:
        return {"t": perf(), "acc": dict(self.acc), "cnt": dict(self.cnt)}

    @staticmethod
    def delta(a: dict, b: dict) -> dict:
        keys = set(a["acc"]) | set(b["acc"])
        return {"wall": b["t"] - a["t"],
                "acc": {k: b["acc"].get(k, 0.0) - a["acc"].get(k, 0.0) for k in keys},
                "cnt": {k: b["cnt"].get(k, 0) - a["cnt"].get(k, 0) for k in keys}}


def hook_cost_us(n: int = 200_000) -> float:
    """What one hook adds to a call, in µs (best of 5): subtracted from hooked times in the analysis."""
    p = Prof()

    def f():
        return None

    g = p.wrap("x", f)
    best = float("inf")
    for _ in range(5):
        t0 = perf()
        for _ in range(n):
            f()
        t1 = perf()
        for _ in range(n):
            g()
        t2 = perf()
        best = min(best, ((t2 - t1) - (t1 - t0)) / n * 1e6)
    return max(best, 0.0)


def patch(prof: Prof, owner, name: str, cat: str) -> None:
    setattr(owner, name, prof.wrap(cat, getattr(owner, name)))


# ----------------------------------------------------------------------------- worker

WORKER_OVERHEAD = {
    # reFLOP's own work in the worker, none of which native PyTorch does
    "decode": "worker: decode and protocol checks",
    "protocol_checks": "worker: decode and protocol checks",
    "register": "worker: validation",
    "graph_hash": "worker: validation",
    "bind": "worker: validation",
    "recheck": "worker: validation",
    "runtime_checks": "worker: validation",
    "graph_check_pass": "worker: validation",
    "executor": "worker: executor (Python)",
    "graph_cache": "worker: executor (Python)",
    "finish": "worker: executor (Python)",
    "handle": "worker: executor (Python)",
    "free": "worker: executor (Python)",
    "upload": "worker: executor (Python)",
    "encode_send": "worker: encode and send",
}
WORKER_COMPUTE = {
    # the PyTorch work itself: kernels launched op by op, reflop native ops, CUDA graph replays, and waiting for
    # the GPU when the loss is read
    "aten": "PyTorch ops",
    "natives": "PyTorch ops",
    "graph_replay": "PyTorch ops",
    "fetch": "GPU wait (read)",
}


def install_worker(prof: Prof, *, channel: bool = True) -> None:
    """Hook the worker package (call before the session is created). channel=False for the in-process replay,
    which decodes frames itself."""
    import torch
    from reflop_worker import core, cudagraphs, execute, meta, natives, validators, wire

    if channel:
        Channel = wire.Channel
        _hdr = wire._HDR

        def recv(self):
            t0 = perf()
            (n,) = _hdr.unpack(self._read_exact(4))
            body = self._read_exact(n)
            t1 = perf()
            msg = wire.worker_pb2.WorkerEnvelope()
            msg.ParseFromString(body)
            t2 = perf()
            wire.check_no_unknown(msg)
            wire.check_enums(msg)
            t3 = perf()
            prof.add("idle", t1 - t0)
            prof.add("decode", t2 - t1)
            prof.add("protocol_checks", t3 - t2)
            return msg

        Channel.recv = recv
        patch(prof, Channel, "send", "encode_send")
    S = core.Session
    patch(prof, S, "handle", "handle")
    patch(prof, S, "register", "register")
    patch(prof, S, "fetch", "fetch")
    patch(prof, S, "upload", "upload")
    patch(prof, core, "graph_hash", "graph_hash")
    E = execute.Executor
    patch(prof, E, "bind", "bind")
    patch(prof, E, "run", "executor")
    patch(prof, E, "run_plan", "executor")
    patch(prof, E, "nodes", "executor")
    patch(prof, E, "compile", "executor")
    patch(prof, E, "finish", "finish")
    patch(prof, meta, "recheck_scalars", "recheck")
    patch(prof, validators, "check_runtime", "runtime_checks")
    patch(prof, natives, "call", "natives")
    G = cudagraphs.GraphCache
    patch(prof, G, "run", "graph_cache")
    patch(prof, G, "replay", "graph_replay")
    patch(prof, G, "check_pass", "graph_check_pass")
    patch(prof, G, "capture", "graph_cache")

    # Each node's kernel call: the op callables cached in the compiled plans.
    orig_compile = E.compile.__wrapped__

    def compile_(self, prog):
        out = orig_compile(self, prog)
        if not getattr(prog, "_lab_hooked", False):
            plans, nslots, outs = out
            new = []
            for p in plans:
                p = list(p)
                if callable(p[2]) and not hasattr(p[2], "_lab_cat"):
                    p[2] = prof.wrap("aten", p[2])
                new.append(tuple(p))
            prog._compiled = out = (new, nslots, outs)
            prog._lab_hooked = True
        return out

    E.compile = prof.wrap("executor", compile_)

    # Window markers from the client.
    handle = S.handle

    def marked(self, env, send):
        if env.WhichOneof("body") == "ping" and env.ping.nonce in (MARK_START, MARK_END):
            if env.ping.nonce == MARK_START:
                prof.win_start = prof.snap()
            else:
                prof.windows.append(Prof.delta(prof.win_start, prof.snap()))
        return handle(self, env, send)

    S.handle = marked
    prof.windows = []
    prof.win_start = None
    _ = torch


def dump_at_exit(prof: Prof, path: str) -> None:
    """The worker leaves through os._exit: write the windows first."""
    real = os._exit

    def _exit(code):
        try:
            with open(path, "w") as f:
                json.dump({"windows": prof.windows}, f)
        finally:
            real(code)

    os._exit = _exit


# ----------------------------------------------------------------------------- client

CLIENT = {
    "record": "Guest: reFLOP recording",
    "flush": "Guest: reFLOP recording",
    "graph_build": "Guest: reFLOP recording",
    "capture_replay": "Guest: reFLOP recording",
    "send": "Guest: encode and send",
    # "pytorch" (the rest of the step's own time) -> "Guest: PyTorch and the training loop"
}


def install_client(prof: Prof) -> None:
    import concurrent.futures
    import importlib

    # importlib: `from reflop import capture` gives the function reflop.capture, not the module.
    capture, session, tensor, trace = (importlib.import_module(f"reflop.{m}") for m in
                                       ("capture", "session", "tensor", "trace"))
    patch(prof, tensor, "_torch_dispatch", "record")
    patch(prof, session.Session, "flush", "flush")
    patch(prof, trace.GraphBuilder, "build", "graph_build")
    patch(prof, capture.Captured, "_replay_locked", "capture_replay")
    patch(prof, concurrent.futures.Future, "result", "wait")
