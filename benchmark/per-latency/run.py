# SPDX-License-Identifier: Apache-2.0
"""Training throughput against round-trip time: how much of native GPU speed a Guest keeps at 0-100 ms.

    benchmark/.venv/bin/python benchmark/per-latency/run.py                  # the full sweep (~1 h)
    benchmark/.venv/bin/python benchmark/per-latency/run.py --quick          # 2 workloads, 3 RTTs: a smoke test
    benchmark/.venv/bin/python benchmark/per-latency/run.py --rtts 0,50 --workloads gpt,lstm --modes capture
    benchmark/.venv/bin/python benchmark/per-latency/run.py --mbit 1000     # also cap the link at 1 Gbit/s each way

What it does, all on this machine (see README.md):

  1. native baseline: native.py with the reflopd runtime's Python and PyTorch, every workload
  2. a throwaway reflopd from bin/reflopd (`make build` first) and a throwaway client home paired with it
  3. for each RTT: delay_proxy.py between the Guest and reflopd (none at RTT 0, the plain loopback, unless --mbit
     caps the link: then every RTT goes through the proxy, which holds a window of the link's size), then
     guest.py runs every workload x mode, each in a fresh session, with each read pattern (--sync-every)
  4. the native baseline again, to see drift; the baseline is the mean of the two runs
  5. results/<time>/: raw.jsonl (every row), run.json (versions, settings), summary.csv and summary.md
     (retained % = native ms/step / reFLOP ms/step, per workload, mode, read pattern and RTT)

It refuses to start while another process uses the GPU (--force overrides). It never touches the Owner's live
reflopd: the daemon under test has its own home and port, and the Guest its own client home.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lab  # noqa: E402

WORKLOADS = ["mlp", "cnn", "resnet18", "unet", "lstm", "gru", "bilstm", "attn", "gpt", "lora", "autoenc"]
RTTS = [0, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]


def native(a, out: Path, tag: str) -> list[dict]:
    cmd = [str(lab.runtime_python()), "native.py", "--workloads", ",".join(a.workloads), "--batch", str(a.batch),
           "--sync-every", a.sync_every, "--warmup", str(a.warmup), "--steps", str(a.steps), "--repeats",
           str(a.repeats)]
    print(f"native baseline ({tag})", flush=True)
    rows = [r for r in lab.run_child(cmd, None, out / "logs.txt", 3600) if r["kind"] == "case"]
    for r in rows:
        r["run"] = tag
    return rows


def guest(a, env: dict, out: Path, rtt: int) -> list[dict]:
    cases = ",".join(f"{w}:{m}" for w in a.workloads for m in a.modes)
    cmd = [str(lab.GUEST_PY), "guest.py", "--cases", cases, "--batch", str(a.batch), "--sync-every", a.sync_every,
           "--warmup", str(a.warmup), "--steps", str(a.steps), "--repeats", str(a.repeats)]
    rows = lab.run_child(cmd, env, out / "logs.txt", 4 * 3600)
    for r in rows:
        r["rtt_target_ms"] = rtt
    errs = [r for r in rows if r["kind"] == "error"]
    for e in errs:
        print(f"  error {e['workload']}/{e['mode']}: {e['error']}", flush=True)
    return rows


def summarize(rows: list[dict], out: Path, a) -> None:
    nat: dict = {}
    for r in rows:
        if r.get("source") == "native":
            nat.setdefault((r["workload"], r["sync_every"]), []).append(r["ms_per_step"])
    table = []
    for r in rows:
        if r.get("source") != "reflop" or r["kind"] != "case":
            continue
        n = nat.get((r["workload"], r["sync_every"]))
        if not n:
            continue
        base = statistics.mean(n)
        table.append({"workload": r["workload"], "mode": r["mode"], "sync_every": r["sync_every"],
                      "rtt_target_ms": r["rtt_target_ms"], "rtt_measured_ms": round(r["rtt_ms"], 3),
                      "native_ms": round(base, 4), "reflop_ms": round(r["ms_per_step"], 4),
                      "retained_pct": round(100 * base / r["ms_per_step"], 2),
                      "overhead_ms": round(r["ms_per_step"] - base, 4),
                      "read_ms_per_step": round(r["ms_read_per_step"], 4),
                      "cpu_ms_client": round(r.get("cpu_ms_client", 0), 4),
                      "cpu_ms_reflopd": round(r.get("cpu_ms_reflopd", 0), 4),
                      "cpu_ms_worker": round(r.get("cpu_ms_worker", 0), 4)})
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    (out / "summary.json").write_text(json.dumps(table, indent=1))
    rtts = sorted({t["rtt_target_ms"] for t in table})
    lines = ["# Retained % of native training throughput by round-trip time", "",
             f"Batch {a.batch}; SGD with momentum; resident inputs; {a.repeats} windows of {a.steps} steps; "
             "retained % = native ms/step / reFLOP ms/step; link "
             + (f"capped at {a.mbit:g} Mbit/s each way." if a.mbit else "not capped."), ""]
    for se in sorted({t["sync_every"] for t in table}, reverse=True):
        for mode in a.modes:
            sub = [t for t in table if t["sync_every"] == se and t["mode"] == mode]
            if not sub:
                continue
            lines += [f"## {mode}, loss read every {se} step{'s' if se > 1 else ''}", "",
                      "| workload | native ms | " + " | ".join(f"{r} ms" for r in rtts) + " |",
                      "|---|---:|" + "---:|" * len(rtts)]
            for wname in a.workloads:
                cells = {t["rtt_target_ms"]: t for t in sub if t["workload"] == wname}
                if not cells:
                    continue
                base = next(iter(cells.values()))["native_ms"]
                lines.append(f"| {wname} | {base:.2f} | " + " | ".join(
                    f"{cells[r]['retained_pct']:.0f}%" if r in cells else "" for r in rtts) + " |")
            lines.append("")
    meas = {r: statistics.median(t["rtt_measured_ms"] for t in table if t["rtt_target_ms"] == r) for r in rtts}
    lines += ["Measured round trip (median Ping through client, proxy, reflopd and worker), ms: " +
              ", ".join(f"{r} -> {m:.2f}" for r, m in meas.items()), ""]
    (out / "summary.md").write_text("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--rtts", default=",".join(map(str, RTTS)), help="round-trip times in ms; 0 = plain loopback")
    p.add_argument("--workloads", default=",".join(WORKLOADS))
    p.add_argument("--modes", default="eager,capture")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--sync-every", default="20,1,100", help="read patterns: read the loss every N steps")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--mbit", type=float, default=0.0,
                   help="cap each direction of the link at this many Mbit/s (0: no cap); RTT 0 then also uses the proxy")
    p.add_argument("--quick", action="store_true", help="mlp and gpt, RTT 0/20/100, 3 repeats")
    p.add_argument("--out", default=None)
    p.add_argument("--force", action="store_true", help="run even if the GPU is busy")
    a = p.parse_args()
    if a.quick:
        a.rtts, a.workloads, a.repeats = "0,20,100", "mlp,gpt", 3
    a.rtts = [int(x) for x in a.rtts.split(",")]
    a.workloads = a.workloads.split(",")
    a.modes = a.modes.split(",")
    lab.require_idle_gpu(a.force)
    lab.exit_on_sigterm()
    out = (Path(a.out) if a.out else lab.HERE / "results" / time.strftime("%Y-%m-%d_%H-%M-%S")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    run = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "machine": lab.machine_info(),
           "settings": {k: v for k, v in vars(a).items() if k not in ("out", "force", "quick")}}
    (out / "run.json").write_text(json.dumps(run, indent=1))
    rows: list[dict] = []

    def keep(new, source):
        for r in new:
            r["source"] = source
        rows.extend(new)
        with open(out / "raw.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    keep(native(a, out, "before"), "native")
    with lab.Daemon() as d:
        for rtt in a.rtts:
            t = time.time()
            busy = lab.gpu_apps()
            print(f"RTT {rtt} ms" + (f" (GPU also used by {len(busy)} other processes)" if len(busy) > 1 else ""),
                  flush=True)
            if rtt == 0 and not a.mbit:
                got = guest(a, d.guest_env(), out, rtt)
            else:
                with lab.Proxy(d.port, rtt, a.mbit, bdp_window=bool(a.mbit)) as px:
                    got = guest(a, d.guest_env(px.port), out, rtt)
            keep(got, "reflop")
            print(f"  {len([r for r in got if r['kind'] == 'case'])} rows in {time.time() - t:.0f}s", flush=True)
    keep(native(a, out, "after"), "native")
    run["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    run["machine"]["loadavg_end"] = lab.machine_info()["loadavg"]
    (out / "run.json").write_text(json.dumps(run, indent=1))
    summarize(rows, out, a)
    print(f"done: {out}", flush=True)
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
