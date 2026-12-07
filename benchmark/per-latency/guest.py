# SPDX-License-Identifier: Apache-2.0
"""The Guest side: train the workloads on a reFLOP GPU and print one JSON line per case.

Run with benchmark/.venv's Python and an environment from lab.Daemon.guest_env() (REFLOP_CLIENT_HOME,
REFLOP_SERVER): the connection goes wherever that pairing points (the daemon itself or a delay proxy).

    python guest.py --cases mlp:capture,gpt:eager --batch 32 --sync-every 20,1,100

Every case opens a fresh session (a new worker), so one workload's programs and memory never affect the next.
Modes: eager (b01's eager loop: the step, then reflop.step_boundary()) and capture (reflop.capture(step)).

Per case it also reports the measured round trip (the median of 20 Ping requests: client, TLS, proxy, reflopd and
the worker's request loop), the CPU seconds per step of this process, of reflopd and of the worker (from /proc,
over the timed windows), and reflop.stats() counters per step (executes, registrations, flushes, bytes).
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import statistics
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "live"))

import lab  # noqa: E402
import loop  # noqa: E402
import torch  # noqa: E402
import workloads as wl  # noqa: E402


def ping_ms(conn, n: int = 20) -> float:
    from reflop._pb import compute_pb2 as cpb

    ts = []
    for _ in range(n):
        t = time.perf_counter()
        conn.call(cpb.Envelope(ping=cpb.Ping(nonce=secrets.randbits(62))), timeout=60)
        ts.append((time.perf_counter() - t) * 1000)
    return statistics.median(ts)


class CpuProbe:
    """CPU seconds of this process, reflopd and the worker side (reflopd's descendants) over the timed windows."""

    def __init__(self, daemon_pid: int | None) -> None:
        self.dpid = daemon_pid
        self.t0 = self.t1 = None

    def sample(self) -> dict:
        import reflop

        d = {"wall": time.perf_counter(), "client": lab.proc_cpu(os.getpid())}
        d.update({f"n_{k}": v for k, v in reflop.stats().get(0, {}).items()})
        if self.dpid:
            d["reflopd"] = lab.proc_cpu(self.dpid)
            d["worker"] = sum(lab.proc_cpu(p) for p in lab.descendants(self.dpid))
        return d

    def __call__(self, what: str) -> None:
        if what == "start":
            self.t0 = self.sample()
        elif what == "end":
            self.t1 = self.sample()

    def per_step(self, n: int) -> dict:
        out = {}
        for k in self.t0:
            if k.startswith("n_"):
                out[f"{k[2:]}_per_step"] = (self.t1[k] - self.t0[k]) / n
            elif k != "wall":
                out[f"cpu_ms_{k}"] = (self.t1[k] - self.t0[k]) / n * 1000
        return out


def run_case(name: str, mode: str, a, daemon_pid: int | None) -> list[dict]:
    import reflop
    from reflop import session as ss

    dev = reflop.device(0)
    sess = ss.by_index(0)
    rtt = ping_ms(sess.conn)
    w = wl.WORKLOADS[name]
    m = wl.build(name, 0).to(dev)
    opt = wl.optimizer(m.parameters(), "momentum")
    f = wl.make_step(m, opt, w.loss)
    if mode == "capture":
        f = reflop.capture(f)
    else:
        inner = f

        def f(x, y):
            loss = inner(x, y)
            reflop.step_boundary()
            return loss
    xc, yc = w.batch(a.batch, 0)
    x, y = xc.to(dev), yc.to(dev)
    rows = []
    for se in map(int, a.sync_every.split(",")):
        cpu = CpuProbe(daemon_pid)
        r = loop.timed(f, x, y, warmup=a.warmup, steps=a.steps, repeats=a.repeats, sync_every=se, probe=cpu)
        rows.append({"kind": "case", "workload": name, "mode": mode, "batch": a.batch, "sync_every": se,
                     "rtt_ms": rtt, **r, **cpu.per_step(max(a.steps, se) * a.repeats)})
    del m, opt, f, x, y
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cases", required=True, help="workload:mode,...")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--sync-every", default="20,1,100")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--repeats", type=int, default=5)
    a = p.parse_args()
    import reflop

    dpid = int(os.environ["LAB_DAEMON_PID"]) if os.environ.get("LAB_DAEMON_PID") else None
    print(json.dumps({"kind": "env", "torch": torch.__version__, "reflop": reflop.__version__}), flush=True)
    for c in a.cases.split(","):
        name, mode = c.split(":")
        t = time.time()
        try:
            for row in run_case(name, mode, a, dpid):
                print(json.dumps(row), flush=True)
        except Exception as e:  # noqa: BLE001
            print(json.dumps({"kind": "error", "workload": name, "mode": mode, "error": f"{type(e).__name__}: {e}"[:500],
                              "traceback": traceback.format_exc()[-2000:]}), flush=True)
        finally:
            try:
                reflop.close()
            except Exception:  # noqa: BLE001
                pass
        print(json.dumps({"kind": "timing", "workload": name, "mode": mode, "seconds": time.time() - t}), flush=True)


if __name__ == "__main__":
    main()
