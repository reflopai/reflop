# SPDX-License-Identifier: Apache-2.0
"""Draw the README's LLM fine-tuning chart from one or more runs' raw.jsonl.

    benchmark/.venv/bin/python benchmark/llm-lora/plot.py benchmark/llm-lora/data/2026-12-11/batch4 \\
        benchmark/llm-lora/data/2026-12-11/batch2-3b

writes docs/images/benchmark-llm-{light,dark}.png with the README chart's renderer (../per-latency/plot.py, headless
Chrome) and prints the numbers, for the image's alt text. One row per model and mode, LoRA only, one column per
round trip, at --mbit (the link rate does not change step times: a step sends 16 KiB). Each row is a model's share
of its own native speed in the run that measured it; a row whose batch differs from --batch says so in its label.
Rows are sorted by their share at the first round trip.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

_spec = importlib.util.spec_from_file_location("per_latency_plot", HERE.parent / "per-latency" / "plot.py")
chart = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(chart)

MODELS = {"qwen2.5-0.5b": "0.5B", "qwen2.5-1.5b": "1.5B", "qwen2.5-3b": "3B"}
RTTS = [5, 20, 50, 100]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path, nargs="+", help="runs' directories with raw.jsonl")
    p.add_argument("--images", type=Path, default=REPO / "docs" / "images")
    p.add_argument("--mbit", type=float, default=1000)
    p.add_argument("--batch", type=int, default=4, help="the chart's batch; rows at another batch name theirs")
    a = p.parse_args()
    cells, labels = {}, {}
    for d in a.data:
        rows = [json.loads(line) for line in (d / "raw.jsonl").read_text().splitlines() if line.strip()]
        steps = [r for r in rows if r.get("kind") == "steps" and r.get("method") == "lora" and r["key"] in MODELS]
        native = {r["key"]: r for r in steps if r["mode"] == "native"}
        for r in steps:
            if r["mode"] == "native" or r["rtt_ms"] not in RTTS or r["mbit"] != a.mbit:
                continue
            w = (r["key"], r["mode"])
            cells[(w, r["rtt_ms"])] = native[r["key"]]["ms_per_step"] / r["ms_per_step"] * 100
            batch = r.get("batch", a.batch)
            labels[w] = f"{MODELS[r['key']]} · {r['mode']}" + (f", batch {batch}" if batch != a.batch else "")
    order = sorted(labels, key=lambda w: -cells[(w, RTTS[0])])
    missing = [(w, rtt) for w in order for rtt in RTTS if (w, rtt) not in cells]
    if missing:
        raise SystemExit(f"no result for {missing}")
    print("LLM chart, " + ", ".join(f"{r} ms" for r in RTTS) + ": " + "; ".join(
        f"{labels[w]} " + ", ".join(f"{cells[(w, r)]:.0f}" for r in RTTS) + "%" for w in order))
    pages = {theme: chart.readme_html(cells, order, theme, rtts=RTTS, labels=labels, col0=215, col_step=155)
             for theme in chart.THEMES}
    chart.render(pages, a.images, "benchmark-llm", chart.chart_height(len(order)))


if __name__ == "__main__":
    main()
