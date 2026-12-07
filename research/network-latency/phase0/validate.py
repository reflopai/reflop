# SPDX-License-Identifier: Apache-2.0
"""Check the census against a real reflopd: does the in-process B predict what the network costs?

For a set of census variants, runs each against a throwaway reflopd (benchmark/per-latency/lab.py: built from this
checkout, its own home, never the Owner's live daemon) directly and through the delay proxy at --rtt ms, with the
tracer on. Under the cost model, ms per unit grows by B x RTT, so

    slope = (ms_per_unit(rtt) - ms_per_unit(0)) / rtt

should equal B. It also checks that the tracer counts the same B over TLS as in-process.

    <python with torch and the libraries> validate.py [--rtt 50] [--only basic:capture_read_every_step,...]

Uses the GPU (session reflop:0); refuses to start while another process uses it (lab.require_idle_gpu).
Results: results/validate.json and results/validate.md.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "benchmark", "per-latency"))

import lab  # noqa: E402

CASES = [
    "basic:capture_read_every_step", "basic:capture_read_every_20", "basic:capture_fetch_async",
    "library_probe:gradscaler_sgd", "library_probe:nan_guard_isnan_or_isinf", "shapes:bool_mask_index",
    "shapes:unique", "torchvision_ref:fp32", "nanogpt_loop:bf16_log1", "hf_trainer:defaults",
    "hf_trainer:nan_filter_off", "lightning_fit:log_prog_bar", "lightning_fit:log_defaults",
    "hf_generate:hf_greedy", "rl_reinforce:sample_on_server", "rl_reinforce:sample_on_server_no_validate",
]


def run_case(py: str, spec: str, env: dict) -> dict:
    env = dict(env, PYTHONPATH=os.pathsep.join([os.path.join(ROOT, "client", "python"),
                                                os.path.join(ROOT, "benchmark", "live"), HERE]),
               TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1")
    p = subprocess.run([py, os.path.join(HERE, "census.py"), "--child", spec, "--remote"], capture_output=True,
                       text=True, env=env, timeout=1800, cwd=HERE)
    line = next((ln for ln in p.stdout.splitlines() if ln.startswith("CENSUS ")), None)
    if line is None:
        return {"ok": False, "error": f"exit {p.returncode}: {p.stderr[-600:]}"}
    r = json.loads(line[7:])
    r.pop("events", None)
    r.pop("deferred", None)
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rtt", type=float, default=50.0)
    ap.add_argument("--only", default="")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cases = a.only.split(",") if a.only else CASES
    local = {}
    for f in os.listdir(os.path.join(HERE, "results")):
        if f.startswith("census") and f.endswith(".json"):
            for r in json.load(open(os.path.join(HERE, "results", f))):
                if r.get("ok"):
                    local[f"{r['program']}:{r['variant']}"] = r["B"]
    lab.require_idle_gpu(a.force)
    lab.exit_on_sigterm()
    rows = []
    with lab.Daemon() as d:
        with lab.Proxy(d.port, a.rtt) as px:
            for spec in cases:
                r0 = run_case(a.python, spec, d.guest_env())
                r1 = run_case(a.python, spec, d.guest_env(px.port))
                row = {"case": spec, "B_local": local.get(spec)}
                if r0.get("ok") and r1.get("ok"):
                    row.update(B_remote_0=r0["B"], B_remote_rtt=r1["B"], ms_0=r0["ms_per_unit"],
                               ms_rtt=r1["ms_per_unit"], unit=r0["unit"],
                               slope=(r1["ms_per_unit"] - r0["ms_per_unit"]) / a.rtt)
                else:
                    row.update(error=r0.get("error") or r1.get("error"))
                rows.append(row)
                print(json.dumps(row), flush=True)
    out = {"rtt_ms": a.rtt, "when": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "machine": lab.machine_info(), "rows": rows}
    with open(os.path.join(HERE, "results", "validate.json"), "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(HERE, "results", "validate.md"), "w") as f:
        f.write(f"RTT added by the proxy: {a.rtt:g} ms. slope = (ms per unit at that RTT - at 0) / RTT.\n\n")
        f.write("| Case | B in-process | B over TLS | ms/unit at 0 | ms/unit at RTT | slope (measured B) |\n")
        f.write("|---|---:|---:|---:|---:|---:|\n")
        for r in rows:
            if "error" in r:
                f.write(f"| {r['case']} | {r['B_local']} | failed: {r['error'][:80]} | | | |\n")
            else:
                f.write(f"| {r['case']} | {r['B_local']:.3g} | {r['B_remote_rtt']:.3g} | {r['ms_0']:.1f} | "
                        f"{r['ms_rtt']:.1f} | {r['slope']:.2f} |\n")


if __name__ == "__main__":
    main()
