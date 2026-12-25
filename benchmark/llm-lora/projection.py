# SPDX-License-Identifier: Apache-2.0
"""Draw the README's projection: share of native speed reFLOP would keep for LoRA on larger models. Not measured.

    benchmark/.venv/bin/python benchmark/llm-lora/projection.py

A simple model fitted to the 2026-12-25 gcapture runs (data/2026-12-25), then made more pessimistic:

    kept = N / (N + O + RTT)      one round trip per step (the loss read)
    N = native step time          195 ms per billion parameters on the RTX 5070 at batch 2 x 512 (from Qwen2.5-1.5B);
                                  halved here, for a GPU about twice as fast, where larger models would run
    O = reFLOP's own cost         0.35 ms per layer per step (0.5B: ~8.5 ms over 24 layers; 1.5B: none over 28 and
                                  3B: none over 36, so the largest is taken); 25 % more here

Unadjusted, with each model's measured native time, the model gives 52 % (0.5B, measured 52 %), 73 % (1.5B,
measured 74 %) and 83 % (3B, measured 85 %) at 100 ms. 3B was measured, so the chart starts at 5B.
Layer counts are typical of dense models of each size. It ignores memory: one session has one GPU, so LoRA in
bf16 does not fit above roughly 30-35B today. Writes docs/images/benchmark-projection-{light,dark}.png and prints
the numbers, for the alt text.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

_spec = importlib.util.spec_from_file_location("per_latency_plot", HERE.parent / "per-latency" / "plot.py")
chart = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(chart)

NATIVE_MS_PER_B = 195.0       # measured, Qwen2.5-1.5B LoRA, RTX 5070, batch 2
REFLOP_MS_PER_LAYER = 0.35    # measured, gcapture, 0.5B (1.5B: none, 3B: below native)
GPU_SPEEDUP = 2.0             # assumption: larger models run on a faster GPU
OVERHEAD_MARGIN = 1.25        # assumption: reFLOP's cost per layer is higher than measured
RTTS = [5, 20, 50, 100]       # as in the two charts above it
SIZES = [("5B", 5, 40), ("10B", 10, 48), ("15B", 15, 48), ("20B", 20, 52), ("30B", 30, 64), ("50B", 50, 72)]


def kept(billions: float, layers: int, rtt: float) -> float:
    native = NATIVE_MS_PER_B * billions / GPU_SPEEDUP
    overhead = REFLOP_MS_PER_LAYER * OVERHEAD_MARGIN * layers
    return native / (native + overhead + rtt) * 100


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", type=Path, default=REPO / "docs" / "images")
    a = p.parse_args()
    rows = [name for name, _, _ in SIZES]
    labels = {name: name for name in rows}
    # Rounded down, like the measured charts.
    cells = {(name, rtt): math.floor(kept(b, layers, rtt)) for name, b, layers in SIZES for rtt in RTTS}
    print("projection, " + ", ".join(f"{r} ms" for r in RTTS) + ": " + "; ".join(
        f"{n} " + ", ".join(f"{cells[(n, r)]:.0f}" for r in RTTS) + "%" for n in rows))
    pages = {theme: chart.readme_html(cells, rows, theme, rtts=RTTS, labels=labels) for theme in chart.THEMES}
    chart.render(pages, a.images, "benchmark-projection", chart.chart_height(len(rows)))


if __name__ == "__main__":
    main()
