# SPDX-License-Identifier: Apache-2.0
"""Draw the README's LLM fine-tuning chart from a run's raw.jsonl.

    benchmark/.venv/bin/python benchmark/llm-lora/plot.py benchmark/llm-lora/data/2026-12-10

writes docs/images/benchmark-llm-{light,dark}.png with the README chart's renderer (../per-latency/plot.py, headless
Chrome) and prints the numbers, for the image's alt text. One row per model and mode, LoRA only, one column per
round trip, at --mbit (the link rate does not change step times: a step sends 16 KiB).
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

_spec = importlib.util.spec_from_file_location("per_latency_plot", HERE.parent / "per-latency" / "plot.py")
chart = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(chart)

ROWS = [("qwen2.5-1.5b", "capture"), ("qwen2.5-0.5b", "capture"), ("qwen2.5-1.5b", "eager"),
        ("qwen2.5-0.5b", "eager")]
LABELS = {("qwen2.5-1.5b", "capture"): "1.5B · capture", ("qwen2.5-0.5b", "capture"): "0.5B · capture",
          ("qwen2.5-1.5b", "eager"): "1.5B · eager", ("qwen2.5-0.5b", "eager"): "0.5B · eager"}
RTTS = [5, 20, 50, 100]
TITLE = "Fine-tuning Qwen2.5 with LoRA: native speed kept"
FOOT = ("Owner RTX 5070 · LoRA r=16 on every linear layer · bf16 · batch 4 x 512 tokens · loss read every step\n"
        "Guest and Owner on one machine; round trip added by a delay proxy, 1 Gbit/s each way\n"
        "transformers' packed-sequence check skipped on both sides (see benchmark/llm-lora)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path, help="a run's directory with raw.jsonl")
    p.add_argument("--images", type=Path, default=REPO / "docs" / "images")
    p.add_argument("--mbit", type=float, default=1000)
    a = p.parse_args()
    rows = [json.loads(line) for line in (a.data / "raw.jsonl").read_text().splitlines() if line.strip()]
    steps = [r for r in rows if r.get("kind") == "steps" and r.get("method") == "lora"]
    native = {r["key"]: r["ms_per_step"] for r in steps if r["mode"] == "native"}
    cells = {}
    for key, mode in ROWS:
        for rtt in RTTS:
            r = next(r for r in steps if r["key"] == key and r["mode"] == mode and r["rtt_ms"] == rtt
                     and r["mbit"] == a.mbit)
            cells[((key, mode), rtt)] = native[key] / r["ms_per_step"] * 100
    print("LLM chart, " + ", ".join(f"{r} ms" for r in RTTS) + ": " + "; ".join(
        f"{LABELS[w]} " + ", ".join(f"{cells[(w, r)]:.0f}" for r in RTTS) + "%" for w in ROWS))
    day = dt.date.fromisoformat(a.data.name)  # data/<YYYY-MM-DD>
    kicker = f"LLM benchmark · {day.day} {day:%B %Y}"
    pages = {theme: chart.readme_html(cells, ROWS, kicker, theme, rtts=RTTS,
                                      labels=LABELS, title=TITLE, foot=FOOT, col0=170, col_step=165)
             for theme in chart.THEMES}
    chart.render(pages, a.images, "benchmark-llm", chart.chart_height(len(ROWS), FOOT))


if __name__ == "__main__":
    main()
