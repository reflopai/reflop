# SPDX-License-Identifier: Apache-2.0
"""The Guest side of the direct rung: train the workloads through DirectConnection (no reflopd).

    benchmark/.venv/bin/python client.py --cases mlp:capture,gpt:eager --sync-every 20,1
    benchmark/.venv/bin/python client.py --cases ... --instrument --record <dir>

Each case starts its own worker process. Without --instrument the run is a clean timing run. With --instrument the
client and the worker are hooked (instrument.py) and every frame the worker receives is recorded to
<dir>/<workload>-<mode>.rec for replay.py; the timings of that run are not used, only the shares of each category.
Prints one JSON line per case and read pattern.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "per-latency"))
sys.path.insert(0, str(HERE.parent / "live"))

import direct  # noqa: E402
import instrument  # noqa: E402
import lab  # noqa: E402
import loop  # noqa: E402
import workloads as wl  # noqa: E402


def run_case(name: str, mode: str, a, prof) -> list[dict]:
    import reflop
    from reflop import api
    from reflop._pb import compute_pb2 as cpb

    rec = str(Path(a.record) / f"{name}-{mode}.rec") if a.record else None
    wprof = tempfile.mktemp(prefix="wprof-", suffix=".json", dir=a.tmp) if prof is not None else None
    conn = direct.DirectConnection(record=rec, prof_path=wprof)
    if rec:
        conn.rec.mark("init:" + conn.init.SerializeToString().hex())
    api._open_session(conn, 0)
    dev = reflop.device(0)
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
        n = max(a.steps, se)
        state = {}

        def probe(what, se=se, n=n, state=state):
            if what == "start":
                if prof is not None:
                    conn.call(cpb.Envelope(ping=cpb.Ping(nonce=instrument.MARK_START)), timeout=120)
                conn.mark(f"start:{se}:{n}:{a.repeats}")
                state["c0"] = lab.proc_cpu(os.getpid())
                state["w0"] = lab.proc_cpu(conn.worker_pid)
                if prof is not None:
                    state["p0"] = prof.snap()
            elif what == "split":
                conn.mark("split")
            else:
                conn.mark("end")
                state["c1"] = lab.proc_cpu(os.getpid())
                state["w1"] = lab.proc_cpu(conn.worker_pid)
                if prof is not None:
                    state["p1"] = prof.snap()
                    conn.call(cpb.Envelope(ping=cpb.Ping(nonce=instrument.MARK_END)), timeout=120)

        r = loop.timed(f, x, y, warmup=a.warmup, steps=a.steps, repeats=a.repeats, sync_every=se, probe=probe)
        steps = n * a.repeats
        row = {"kind": "case", "rung": "direct", "workload": name, "mode": mode, "batch": a.batch, "sync_every": se,
               **r, "steps_timed": steps, "cpu_ms_client": (state["c1"] - state["c0"]) / steps * 1000,
               "cpu_ms_worker": (state["w1"] - state["w0"]) / steps * 1000}
        if prof is not None:
            d = instrument.Prof.delta(state["p0"], state["p1"])
            row["client_wall_ms"] = d["wall"] / steps * 1000
            row["client_ms"] = {k: v / steps * 1000 for k, v in d["acc"].items()}
            row["client_calls"] = {k: v / steps for k, v in d["cnt"].items()}
        rows.append(row)
    del m, opt, f, x, y
    reflop.close()
    if wprof:
        for _ in range(100):
            if os.path.exists(wprof):
                break
            time.sleep(0.1)
        try:
            wins = json.load(open(wprof))["windows"]
            os.remove(wprof)
        except (OSError, ValueError):
            wins = []
        for row, win in zip(rows, wins):
            steps = row["steps_timed"]
            row["worker_wall_ms"] = win["wall"] / steps * 1000
            row["worker_ms"] = {k: v / steps * 1000 for k, v in win["acc"].items()}
            row["worker_calls"] = {k: v / steps for k, v in win["cnt"].items()}
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cases", required=True, help="workload:mode,...")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--sync-every", default="20,1")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--instrument", action="store_true")
    p.add_argument("--record", default=None, help="directory for the frame recordings")
    p.add_argument("--tmp", default=None)
    a = p.parse_args()
    if a.record:
        Path(a.record).mkdir(parents=True, exist_ok=True)
    prof = None
    if a.instrument:
        prof = instrument.Prof()
        instrument.install_client(prof)
        instrument.patch(prof, direct.DirectConnection, "_send", "send")
        print(json.dumps({"kind": "hook_cost", "side": "client", "us": instrument.hook_cost_us()}), flush=True)
    for c in a.cases.split(","):
        name, mode = c.split(":")
        try:
            for row in run_case(name, mode, a, prof):
                print(json.dumps(row), flush=True)
        except Exception as e:  # noqa: BLE001
            print(json.dumps({"kind": "error", "rung": "direct", "workload": name, "mode": mode,
                              "error": f"{type(e).__name__}: {e}"[:500], "traceback": traceback.format_exc()[-2000:]}),
                  flush=True)
            try:
                import reflop

                reflop.close()
            except Exception:  # noqa: BLE001
                pass


if __name__ == "__main__":
    main()
