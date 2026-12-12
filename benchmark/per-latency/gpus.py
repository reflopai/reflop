#!/usr/bin/env python3
"""Draw the README's per-GPU chart from several runs of this study, one per GPU.

    benchmark/.venv/bin/python benchmark/per-latency/gpus.py benchmark/per-latency/data/2026-12-11 \\
        benchmark/per-latency/data/2026-12-12-modal/*

Each argument is a run's directory with summary.csv and run.json. One row per run, labelled with run.json's GPU;
each cell is the median share of native speed kept over the README chart's eight models (captured, loss read every
20 steps) at that round trip. Writes docs/images/benchmark-gpus-{light,dark}.png with the README chart's renderer
(plot.py, headless Chrome) and prints the numbers, for the image's alt text. Rows keep the order of the arguments.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import plot as chart

RTTS = [5, 20, 50, 100]


def gpu_label(run: Path) -> str:
    gpu = json.loads((run / "run.json").read_text())["machine"]["gpu"]
    for prefix in ("NVIDIA ", "Tesla ", "GeForce "):
        gpu = gpu.removeprefix(prefix)
    return gpu.replace("-SXM4-40GB", " 40GB").replace(" 80GB HBM3", "")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path, nargs="+", help="runs' directories with summary.csv and run.json")
    p.add_argument("--images", type=Path, default=chart.REPO / "docs" / "images")
    a = p.parse_args()
    cells, labels, rows = {}, {}, []
    for d in a.data:
        table = chart.load(d)
        labels[d] = gpu_label(d)
        rows.append(d)
        for rtt in RTTS:
            kept = [table[(w, chart.README_MODE, chart.README_SYNC, rtt)]["retained_pct"]
                    for w in chart.README_WORKLOADS]
            cells[(d, rtt)] = statistics.median(kept)
    print("GPU chart (median of " + ", ".join(chart.README_WORKLOADS) + "), " + ", ".join(f"{r} ms" for r in RTTS)
          + ": " + "; ".join(f"{labels[d]} " + ", ".join(f"{cells[(d, r)]:.0f}" for r in RTTS) + "%" for d in rows))
    pages = {theme: chart.readme_html(cells, rows, theme, rtts=RTTS, labels=labels) for theme in chart.THEMES}
    chart.render(pages, a.images, "benchmark-gpus", chart.chart_height(len(rows)))


if __name__ == "__main__":
    main()
