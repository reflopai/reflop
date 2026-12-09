# SPDX-License-Identifier: Apache-2.0
"""Does a per-step upload overlap the server's compute today? (GH#108, PERFORMANCE.md E6)

Starts a throwaway reflopd (lab.Daemon), puts a proxy in front of it that adds a round trip and caps the
bandwidth, and runs guest.py for each batch size. For each size, `--matmuls` is the resident work per step;
pick it so the step without uploads (compute_only) takes about as long as the upload alone (upload_only). Then:

    both ~ compute_only + upload_only   the upload and the compute run one after the other
    both ~ max(compute_only, upload_only)   they overlap fully

    benchmark/.venv/bin/python benchmark/upload-overlap/run.py --mbit 100 --rtt-ms 5 --sizes 1024:6,8192:48

Output: results/<time>/summary.md and raw.jsonl (gitignored).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "per-latency"))

import lab  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mbit", type=float, default=100)
    p.add_argument("--rtt-ms", type=float, default=5)
    p.add_argument("--sizes", default="1024:6,8192:48", help="batch KiB:matmuls per step, comma separated")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--force", action="store_true", help="run even if another process uses the GPU")
    p.add_argument("--direct", action="store_true", help="no proxy: straight to the daemon over loopback")
    p.add_argument("--cases", default=None, help="guest.py --cases")
    a = p.parse_args()
    lab.require_idle_gpu(a.force)
    out = HERE / "results" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    if a.direct:
        a.mbit, a.rtt_ms = 0, 0
    info = {"mbit": a.mbit, "rtt_ms": a.rtt_ms, "steps": a.steps, "direct": a.direct, **lab.machine_info()}
    (out / "run.json").write_text(json.dumps(info, indent=2))
    rows = []
    with lab.Daemon() as d, (contextlib.nullcontext() if a.direct else lab.Proxy(d.port, a.rtt_ms, a.mbit)) as px:
        env = d.guest_env(None if px is None else px.port)
        for spec in a.sizes.split(","):
            kib, mm = (int(x) for x in spec.split(":"))
            r = lab.run_child([str(lab.GUEST_PY), str(HERE / "guest.py"), "--batch-kib", str(kib), "--matmuls",
                               str(mm), "--steps", str(a.steps), *(["--cases", a.cases] if a.cases else [])],
                              env, out / "logs.txt", timeout=1800)
            for row in r:
                row.update(mbit=a.mbit, rtt_ms=a.rtt_ms)
                print(json.dumps(row), flush=True)
            rows += r
    with open(out / "raw.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    link = "loopback, no proxy" if a.direct else f"{a.mbit:g} Mbit/s, {a.rtt_ms:g} ms round trip"
    lines = [f"# Upload overlap: {link}", "",
             "| batch KiB | compute only | upload only | both | sum | max | overlap | read every step | "
             "next upload before the read |", "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for kib in sorted({r["batch_kib"] for r in rows if "batch_kib" in r}):
        c = {r["case"]: r["ms_per_step"] for r in rows if r.get("batch_kib") == kib or
             (r.get("case") == "upload_only" and r.get("batch_kib") == kib)}
        if not {"compute_only", "upload_only", "both"} <= set(c):
            continue
        s, m = c["compute_only"] + c["upload_only"], max(c["compute_only"], c["upload_only"])
        ov = (s - c["both"]) / min(c["compute_only"], c["upload_only"]) * 100
        lines.append(f"| {kib} | {c['compute_only']:.1f} | {c['upload_only']:.1f} | {c['both']:.1f} | {s:.1f} | "
                     f"{m:.1f} | {ov:.0f}% | {c.get('both_read1', float('nan')):.1f} | "
                     f"{c.get('both_read1_ahead', float('nan')):.1f} |")
    lines += ["", "ms per step. overlap: (sum - both) / min(compute only, upload only); 100% is full overlap, "
              "0% none."]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n{out}")


if __name__ == "__main__":
    main()
