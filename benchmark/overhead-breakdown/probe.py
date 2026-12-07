# SPDX-License-Identifier: Apache-2.0
"""Where a Guest's training step loses time against native PyTorch, layer by layer, at a fixed round trip.

    benchmark/.venv/bin/python benchmark/overhead-breakdown/probe.py               # every workload, RTT 5 ms (~1 h)
    benchmark/.venv/bin/python benchmark/overhead-breakdown/probe.py --workloads gpt,lstm --modes capture
    benchmark/.venv/bin/python benchmark/overhead-breakdown/probe.py --analyze results/<run>   # recompute tables

Five rungs, each a complete configuration timed the same way (loop.py; median of 5 windows of 20 steps), each
adding one layer to the one before:

  native   native PyTorch on the GPU (native.py, the runtime's Python and PyTorch)
  replay   the worker alone: the session's recorded requests fed to an in-process worker (replay.py)
  direct   the Guest client in its own process, talking to a worker process over a socket (client.py)
  loopback the same through a throwaway reflopd on 127.0.0.1: TLS, reflopd's relay, the sandbox (guest.py)
  network  the same through delay_proxy.py at --rtt ms round trip (guest.py)

The differences between neighbouring rungs telescope to the whole loss (network - native). The worker's share
(replay - native) and the Guest's (direct - replay) are split further with instrumented runs (instrument.py),
which are used only for shares. See README.md for the method and its limits.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "per-latency"))

import lab  # noqa: E402

WORKLOADS = ["mlp", "cnn", "resnet18", "unet", "lstm", "gru", "bilstm", "attn", "gpt", "lora", "autoenc"]
RUNGS = ["native", "replay", "direct", "loopback", "network"]

# Buckets of the loss, in the order they stack from native upwards.
BUCKETS = [
    ("pytorch", "Worker: PyTorch execution vs native"),
    ("w_valid", "Worker: validation and checks"),
    ("w_exec", "Worker: executor (Python)"),
    ("w_codec", "Worker: decode and encode"),
    ("g_torch", "Guest: PyTorch and training loop"),
    ("g_reflop", "Guest: reFLOP recording"),
    ("g_send", "Guest: encode and send"),
    ("reflopd", "reflopd (Go): TLS, relay, sandbox"),
    ("network", "Network latency"),
]
W_VALID = {"register", "graph_hash", "bind", "recheck", "runtime_checks", "graph_check_pass", "protocol_checks"}
W_EXEC = {"executor", "graph_cache", "finish", "handle", "free", "upload"}
W_CODEC = {"decode", "encode_send"}
W_COMPUTE = {"aten", "natives", "graph_replay", "fetch"}
G_REFLOP = {"record", "flush", "graph_build", "capture_replay"}


# ----------------------------------------------------------------------------- running

def py_cmd(script: str, *args) -> list[str]:
    return [str(lab.GUEST_PY), str(HERE / script), *map(str, args)]


def rt_cmd(script: Path, *args) -> list[str]:
    return [str(lab.runtime_python()), str(script), *map(str, args)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--workloads", default=",".join(WORKLOADS))
    p.add_argument("--modes", default="eager,capture")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--sync-every", default="20,1")
    p.add_argument("--rtt", type=float, default=5.0)
    p.add_argument("--rounds", type=int, default=2, help="timing rounds; each rung's time is the mean over rounds")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--out", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--analyze", default=None, help="only recompute the tables of an earlier run")
    a = p.parse_args()
    if a.analyze:
        out = Path(a.analyze)
        rows = [json.loads(line) for line in open(out / "raw.jsonl")]
        analyze(rows, out, json.loads((out / "run.json").read_text()))
        return
    lab.require_idle_gpu(a.force)
    lab.exit_on_sigterm()
    # Absolute: the children run in another directory.
    out = (Path(a.out) if a.out else HERE / "results" / time.strftime("%Y-%m-%d_%H-%M-%S")).resolve()
    (out / "rec").mkdir(parents=True, exist_ok=True)
    log = out / "logs.txt"
    cases = ",".join(f"{w}:{m}" for w in a.workloads.split(",") for m in a.modes.split(","))
    common = ["--batch", a.batch, "--sync-every", a.sync_every, "--warmup", a.warmup, "--steps", a.steps,
              "--repeats", a.repeats]
    run = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "machine": lab.machine_info(),
           "settings": {k: v for k, v in vars(a).items() if k not in ("out", "force", "analyze")}}
    (out / "run.json").write_text(json.dumps(run, indent=1))
    rows: list[dict] = []
    recs = sorted(str(p) for p in (out / "rec").glob("*.rec"))

    def keep(new, **tags):
        for r in new:
            r.update(tags)
        rows.extend(new)
        with open(out / "raw.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        bad = [r for r in new if r.get("kind") == "error"]
        for e in bad:
            print(f"  error {tags} {e.get('workload')}/{e.get('mode')}: {e['error']}", flush=True)

    def step(what, fn):
        t = time.time()
        print(what, flush=True)
        fn()
        print(f"  {time.time() - t:.0f}s", flush=True)

    native_py = lab.HERE / "native.py"
    step("instrumented direct run (shares, recordings)", lambda: keep(lab.run_child(
        py_cmd("client.py", "--cases", cases, *common, "--instrument", "--record", out / "rec", "--tmp", out),
        dict(os.environ), log, 4 * 3600), pass_="instrumented"))
    recs = sorted(str(p) for p in (out / "rec").glob("*.rec"))
    step("instrumented replay (worker shares)", lambda: keep(lab.run_child(
        rt_cmd(HERE / "replay.py", "--instrument", *recs), None, log, 4 * 3600), pass_="instrumented"))
    step("profiled replay (worker GPU time)", lambda: keep(lab.run_child(
        rt_cmd(HERE / "replay.py", "--profile", *recs), None, log, 4 * 3600), pass_="profile"))
    step("profiled native (native GPU time)", lambda: keep(lab.run_child(
        rt_cmd(native_py, "--workloads", a.workloads, "--profile", *common), None, log, 4 * 3600),
        pass_="profile", rung="native"))
    with lab.Daemon() as d:
        for rnd in range(a.rounds):
            step(f"round {rnd + 1}: native", lambda rnd=rnd: keep(lab.run_child(
                rt_cmd(native_py, "--workloads", a.workloads, *common), None, log, 4 * 3600),
                pass_="timing", rung="native", round=rnd))
            step(f"round {rnd + 1}: replay", lambda rnd=rnd: keep(lab.run_child(
                rt_cmd(HERE / "replay.py", *recs), None, log, 4 * 3600), pass_="timing", round=rnd))
            step(f"round {rnd + 1}: direct", lambda rnd=rnd: keep(lab.run_child(
                py_cmd("client.py", "--cases", cases, *common), dict(os.environ), log, 4 * 3600),
                pass_="timing", round=rnd))
            step(f"round {rnd + 1}: loopback reflopd", lambda rnd=rnd: keep(lab.run_child(
                [str(lab.GUEST_PY), str(lab.HERE / "guest.py"), "--cases", cases, *map(str, common)],
                d.guest_env(), log, 4 * 3600), pass_="timing", rung="loopback", round=rnd))

            def net(rnd=rnd):
                with lab.Proxy(d.port, a.rtt) as px:
                    keep(lab.run_child([str(lab.GUEST_PY), str(lab.HERE / "guest.py"), "--cases", cases,
                                        *map(str, common)], d.guest_env(px.port), log, 4 * 3600),
                         pass_="timing", rung="network", round=rnd)

            step(f"round {rnd + 1}: reflopd through a {a.rtt:g} ms proxy", net)
    run["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (out / "run.json").write_text(json.dumps(run, indent=1))
    analyze(rows, out, run)


# ----------------------------------------------------------------------------- analysis

def analyze(rows: list[dict], out: Path, run: dict) -> None:
    cases = [r for r in rows if r.get("kind") == "case"]
    timing: dict = {}
    for r in cases:
        if r.get("pass_") != "timing":
            continue
        timing.setdefault((r["rung"], r["workload"], r.get("mode"), r["sync_every"]), []).append(r)
    inst = {(r["rung"], r["workload"], r.get("mode"), r["sync_every"]): r for r in cases
            if r.get("pass_") == "instrumented"}
    prof = {(r["rung"], r["workload"], r.get("mode"), r["sync_every"]): r for r in cases
            if r.get("pass_") == "profile"}
    ngpu = {r["workload"]: r["gpu_ms_per_step"] for r in rows if r.get("kind") == "gpu"}
    hook = {r.get("side", "worker"): r["us"] / 1000 for r in rows if r.get("kind") == "hook_cost"}

    def runs(rung, w, mode, se):
        return [x["ms_per_step"] for x in timing.get((rung, w, None if rung == "native" else mode, se), [])]

    def t(rung, w, mode, se):
        got = runs(rung, w, mode, se)
        return statistics.median(got) if got else None

    def se_of(rung, w, mode, se):
        """Standard error of a rung's median over rounds (1.25 x the mean's; needs 2 rounds or more)."""
        got = runs(rung, w, mode, se)
        return 1.25 * statistics.stdev(got) / len(got) ** 0.5 if len(got) > 1 else 0.0

    table = []
    keys = sorted({(r["workload"], r["mode"], r["sync_every"]) for r in cases if r.get("mode") and
                   r.get("pass_") == "timing"}, key=lambda k: (WORKLOADS.index(k[0]) if k[0] in WORKLOADS else 99,
                                                              k[1], -k[2]))
    for w, mode, se in keys:
        T = {rung: t(rung, w, mode, se) for rung in RUNGS}
        if any(v is None for v in T.values()):
            continue
        rep = inst.get(("replay", w, mode, se))
        cli = inst.get(("direct", w, mode, se))
        b = {}
        # Worker: replay - native. The instrumented replay gives the worker's CPU time per step by category; the
        # hooks' own cost (calls x hook_cost) comes off first. Overhead counts only where it lengthens the step:
        # the worker step is about max(worker CPU, GPU busy), so reFLOP's own work (validation, executor,
        # decode/encode) that runs while the GPU is still busy with earlier kernels costs nothing. Visible
        # overhead = max(C, G) - max(C - O, G); the rest of replay - native is PyTorch execution vs native.
        wm = dict(rep["worker_ms"]) if rep else {}
        wc = dict(rep["worker_calls"]) if rep else {}
        wm.pop("idle", None)
        wc.pop("idle", None)
        fetch = wm.pop("fetch", 0.0)
        wc.pop("fetch", None)
        c_instr = sum(wm.values())
        c_clean = max(c_instr - sum(wc.values()) * hook.get("worker", 0.0), 0.0)
        k = c_clean / c_instr if c_instr else 0.0
        parts = {g: k * sum(v for kk, v in wm.items() if kk in cats)
                 for g, cats in (("w_valid", W_VALID), ("w_exec", W_EXEC), ("w_codec", W_CODEC))}
        overhead = sum(parts.values())
        gpu_w = (prof.get(("replay", w, mode, se)) or {}).get("gpu_ms_per_step", 0.0)
        visible = max(c_clean, gpu_w) - max(c_clean - overhead, gpu_w)
        for g, v in parts.items():
            b[g] = visible * v / overhead if overhead else 0.0
        compute = k * sum(v for kk, v in wm.items() if kk in W_COMPUTE)
        b["pytorch"] = T["replay"] - T["native"] - visible
        # Guest: direct - replay, split by the Guest's own time per step (instrumented direct run): reFLOP's
        # recording, encoding and sending, and the rest of the step (PyTorch's dispatch, autograd and the module
        # code on the Guest); time blocked on the worker is left out of the split. Each hooked category loses its
        # calls x hook_cost first.
        gdelta = T["direct"] - T["replay"]
        cm = dict(cli["client_ms"]) if cli else {}
        cc = dict(cli["client_calls"]) if cli else {}
        hc = hook.get("client", 0.0)
        waited = cm.pop("wait", 0.0)
        cc.pop("wait", None)
        cm = {c: max(v - cc.get(c, 0.0) * hc, 0.0) for c, v in cm.items()}
        g_reflop = sum(v for c, v in cm.items() if c in G_REFLOP)
        g_send = cm.get("send", 0.0)
        g_own = max(cli["client_wall_ms"] - waited - sum(cc.values()) * hc, 1e-9) if cli else 1.0
        g_torch = max(g_own - g_reflop - g_send, 0.0)
        tot = g_reflop + g_send + g_torch or 1.0
        b["g_torch"] = gdelta * g_torch / tot
        b["g_reflop"] = gdelta * g_reflop / tot
        b["g_send"] = gdelta * g_send / tot
        b["reflopd"] = T["loopback"] - T["direct"]
        b["network"] = T["network"] - T["loopback"]
        loss = T["network"] - T["native"]
        E = {rung: se_of(rung, w, mode, se) for rung in RUNGS}

        def noise(a, b_, E=E):
            return (E[a] ** 2 + E[b_] ** 2) ** 0.5

        nz = {"network": noise("network", "loopback"), "reflopd": noise("loopback", "direct"),
              "g_torch": noise("direct", "replay"), "g_reflop": noise("direct", "replay"),
              "g_send": noise("direct", "replay"), "pytorch": noise("replay", "native"),
              "w_valid": 0.0, "w_exec": 0.0, "w_codec": 0.0}
        lp = [x for x in timing.get(("loopback", w, mode, se), [])]
        nw = [x for x in timing.get(("network", w, mode, se), [])]
        row = {"workload": w, "mode": mode, "sync_every": se,
               **{f"{k}_ms": round(v, 4) for k, v in T.items()},
               "retained_pct": round(100 * T["native"] / T["network"], 2),
               "loss_ms": round(loss, 4),
               **{f"b_{k}_ms": round(v, 4) for k, v in b.items()},
               **{f"b_{k}_pct": round(100 * v / loss, 2) if loss > 0 else None for k, v in b.items()},
               **{f"b_{k}_noise_ms": round(2 * v, 4) for k, v in nz.items()},
               "loss_noise_ms": round(2 * noise("network", "native"), 4),
               "worker_cpu_ms": round(c_clean, 4),
               "worker_cpu_pytorch_ms": round(compute, 4),
               "worker_read_wait_ms": round(fetch, 4),
               "worker_overhead_cpu_ms": round(overhead, 4),
               "worker_overhead_hidden_ms": round(overhead - visible, 4),
               "gpu_native_ms": round(ngpu.get(w, float("nan")), 4),
               "gpu_worker_ms": round(gpu_w, 4),
               "rtt_measured_ms": round(statistics.mean(x["rtt_ms"] for x in nw), 3) if nw else None,
               "cpu_ms_reflopd_loopback": round(statistics.mean(x.get("cpu_ms_reflopd", 0) for x in lp), 4),
               "cpu_ms_worker_loopback": round(statistics.mean(x.get("cpu_ms_worker", 0) for x in lp), 4),
               "cpu_ms_client_loopback": round(statistics.mean(x.get("cpu_ms_client", 0) for x in lp), 4),
               "worker_detail_ms": {kk: round(v * k, 4) for kk, v in sorted(wm.items())},
               "guest_detail_ms": {c: round(v, 4) for c, v in sorted(cm.items())},
               "guest_own_ms": round(g_own, 4) if cli else None,
               "guest_pytorch_ms": round(g_torch, 4),
               "spread": {rung: [round(x["ms_per_step"], 4) for x in timing.get(
                   (rung, w, None if rung == "native" else mode, se), [])] for rung in RUNGS}}
        table.append(row)
    (out / "breakdown.json").write_text(json.dumps({"machine": run.get("machine"), "settings": run.get("settings"),
                                                    "buckets": dict(BUCKETS), "rows": table}, indent=1))
    flat = [{k: v for k, v in r.items() if not isinstance(v, dict)} for r in table]
    with open(out / "breakdown.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(flat[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(flat)
    write_md(table, out, run)
    print((out / "breakdown.md").read_text())


def write_md(table, out: Path, run: dict) -> None:
    s = run.get("settings", {})
    lines = [f"# Where the time goes: reFLOP against native PyTorch at {s.get('rtt', 5):g} ms round trip", "",
             f"Batch {s.get('batch')}, SGD with momentum, resident inputs; ms per training step. "
             "Rungs: native, replay (worker alone), direct (Guest + worker, no reflopd), loopback (through "
             "reflopd), network (through the delay proxy). Buckets are ms per step and % of the loss "
             "(network - native); negative means faster than the layer below. Rung times are medians over rounds; "
             "± is two standard errors, and ~ marks a bucket smaller than its two standard errors (within noise).", ""]
    for se in sorted({r["sync_every"] for r in table}, reverse=True):
        for mode in ("eager", "capture"):
            sub = [r for r in table if r["sync_every"] == se and r["mode"] == mode]
            if not sub:
                continue
            lines += [f"## {mode}, loss read every {se} step{'s' if se > 1 else ''}", "",
                      "| workload | native | replay | direct | loopback | network | kept |",
                      "|---|---:|---:|---:|---:|---:|---:|"]
            for r in sub:
                lines.append(f"| {r['workload']} | {r['native_ms']:.3f} | {r['replay_ms']:.3f} | {r['direct_ms']:.3f} | "
                             f"{r['loopback_ms']:.3f} | {r['network_ms']:.3f} | {r['retained_pct']:.0f}% |")
            lines += ["", "| workload | loss ms | " + " | ".join(lbl for _, lbl in BUCKETS) + " |",
                      "|---|---:|" + "---:|" * len(BUCKETS)]
            for r in sub:
                cells = []
                for k, _ in BUCKETS:
                    v, pc, nzv = r[f"b_{k}_ms"], r[f"b_{k}_pct"], r.get(f"b_{k}_noise_ms", 0.0)
                    mark = "~" if abs(v) < nzv else ""
                    cells.append(f"{mark}{v:+.3f} ({pc:.0f}%)" if pc is not None else f"{mark}{v:+.3f}")
                lines.append(f"| {r['workload']} | {r['loss_ms']:.3f} ± {r['loss_noise_ms']:.3f} | " + " | ".join(cells) + " |")
            lines.append("")
    (out / "breakdown.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
