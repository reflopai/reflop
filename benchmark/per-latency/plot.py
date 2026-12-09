#!/usr/bin/env python3
"""Draw the per-latency study's graphs and the README's chart from a run's summary.csv.

    benchmark/.venv/bin/python benchmark/per-latency/plot.py benchmark/per-latency/data/<date>

writes graphs/retained_vs_rtt_read{1,20,100}.png and graphs/retained_heatmaps.png (matplotlib), and
docs/images/benchmark-{light,dark}.png (an HTML page rendered by headless Chrome, Space Grotesk from Google
Fonts; only the chart, no title or notes: those are in the README). It prints the README chart's numbers, for
the image's alt text. --no-readme skips the README chart; without Chrome it is skipped with a note.
"""

from __future__ import annotations

import argparse
import csv
import html
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

ORDER = ["mlp", "cnn", "resnet18", "unet", "lstm", "gru", "bilstm", "attn", "gpt", "lora", "autoenc"]
LABEL = {"mlp": "MLP", "cnn": "CNN", "resnet18": "ResNet-18", "unet": "U-Net", "lstm": "LSTM", "gru": "GRU",
         "bilstm": "BiLSTM", "attn": "Attention", "gpt": "GPT (transformer)", "lora": "LoRA MLP",
         "autoenc": "Autoencoder"}
MODE_LABEL = {"capture": "reflop.capture", "eager": "eager"}
READ_LABEL = {1: "loss read every step", 20: "loss read every 20 steps", 100: "loss read every 100 steps"}

BLUE, ORANGE, INK, MUTED, GRID, AXIS = "#257de0", "#f47230", "#191919", "#666666", "#eaeaea", "#c8c8c8"

# The README chart: these workloads, these round trips, read every 20 steps, captured; rows sorted by the value at
# README_SORT_RTT, highest first.
README_WORKLOADS = ["gpt", "unet", "resnet18", "attn", "cnn", "lstm", "gru", "mlp"]
README_SORT_RTT = 20
README_LABEL = {**LABEL, "gpt": "GPT", "unet": "UNet"}
README_RTTS = [5, 20, 50, 100]
README_SYNC, README_MODE, README_HIGH = 20, "capture", 70


def load(data: Path) -> dict:
    """{(workload, mode, sync_every, rtt): row} with numbers parsed."""
    table = {}
    with open(data / "summary.csv", newline="") as f:
        for r in csv.DictReader(f):
            key = (r["workload"], r["mode"], int(r["sync_every"]), int(float(r["rtt_target_ms"])))
            table[key] = {k: (v if k in ("workload", "mode") else float(v)) for k, v in r.items()}
    return table


def axes_of(table):
    workloads = [w for w in ORDER if any(k[0] == w for k in table)]
    rtts = sorted({k[3] for k in table})
    return workloads, rtts


def native_ms(table, w, sync):
    """The native baseline is the same at every RTT; take it from the 0 ms (or first) row."""
    rows = [v for k, v in table.items() if k[0] == w and k[2] == sync]
    return rows[0]["native_ms"] if rows else float("nan")


def line_graphs(table, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    workloads, rtts = axes_of(table)
    for sync in (1, 20, 100):
        fig, axs = plt.subplots(3, 4, figsize=(13, 9), sharex=True, sharey=True)
        top = 0
        for (w, mode) in ((w, m) for w in workloads for m in ("capture", "eager")):
            top = max(top, max((table[(w, mode, sync, r)]["retained_pct"] for r in rtts
                                if (w, mode, sync, r) in table), default=0))
        ymax = max(150, 10 * ((top * 1.05 + 9) // 10))
        for i, ax in enumerate(axs.flat):
            if i >= len(workloads):
                ax.axis("off")
                continue
            w = workloads[i]
            for mode, color in (("capture", BLUE), ("eager", ORANGE)):
                xs = [r for r in rtts if (w, mode, sync, r) in table]
                ys = [table[(w, mode, sync, r)]["retained_pct"] for r in xs]
                if not xs:
                    continue
                ax.plot(xs, ys, color=color, lw=2.2, marker="o", ms=4.5, label=MODE_LABEL[mode], zorder=3)
                # First and last values beside the line: capture above it, eager below it.
                dy = 7 if mode == "capture" else -7
                va = "bottom" if mode == "capture" else "top"
                ax.annotate(f"{ys[0]:.0f}%", (xs[0], ys[0]), xytext=(6, dy), textcoords="offset points",
                            fontsize=8.5, color=INK, ha="left", va=va)
                ax.annotate(f"{ys[-1]:.0f}%", (xs[-1], ys[-1]), xytext=(-4, dy), textcoords="offset points",
                            fontsize=8.5, color=INK, ha="right", va=va)
            ax.axhline(100, color="#b4b4b4", lw=0.8, ls=(0, (3, 2)), zorder=1)
            ax.set_title(f"{LABEL[w]}  (native {native_ms(table, w, sync):.2f} ms/step)", loc="left", fontsize=10.5,
                         color=INK)
            ax.set_ylim(0, ymax)
            ax.set_yticks(range(0, int(ymax) + 1, 20))
            ax.set_xticks(range(0, max(rtts) + 1, 20))
            ax.grid(axis="y", color=GRID, lw=0.9, zorder=0)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(AXIS)
            ax.tick_params(colors=MUTED, labelsize=9)
            if i % 4 == 0:
                ax.set_ylabel("% of native throughput", color=MUTED, fontsize=9)
            if i + 4 >= len(workloads):  # nothing drawn below this panel
                ax.set_xlabel("round-trip time (ms)", color=MUTED, fontsize=9)
                ax.tick_params(labelbottom=True)
        handles, labels = axs.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, fontsize=10)
        fig.suptitle(f"Training throughput kept vs native PyTorch, by round-trip time - {READ_LABEL[sync]}\n"
                     "batch 32, SGD momentum, resident data, RTX 5070; 0 ms = loopback",
                     x=0.01, y=0.985, ha="left", fontsize=12.5, color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(out / f"retained_vs_rtt_read{sync}.png", dpi=150)
        plt.close(fig)


def heatmaps(table, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    workloads, rtts = axes_of(table)
    cmap = LinearSegmentedColormap.from_list("kept", ["#ffffff", "#cfe3fb", "#5fa0ec", BLUE, "#0e4a9e"])
    fig, axs = plt.subplots(3, 2, figsize=(13, 9.6))
    for row, sync in enumerate((100, 20, 1)):
        for col, mode in enumerate(("capture", "eager")):
            ax = axs[row][col]
            grid = [[table.get((w, mode, sync, r), {}).get("retained_pct", float("nan")) for r in rtts]
                    for w in workloads]
            ax.imshow(grid, cmap=cmap, vmin=0, vmax=110, aspect="auto")
            for i, line in enumerate(grid):
                for j, v in enumerate(line):
                    if v == v:
                        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=9,
                                color="white" if v >= 60 else INK)
            ax.set_xticks(range(len(rtts)), [str(r) for r in rtts])
            ax.set_yticks(range(len(workloads)), [LABEL[w] for w in workloads])
            ax.tick_params(length=0, colors=MUTED, labelsize=10)
            ax.set_xlabel("round-trip time (ms)", color=MUTED, fontsize=10)
            ax.set_title(f"{MODE_LABEL[mode]}, {READ_LABEL[sync]}", loc="left", fontsize=11, color=INK)
            for s in ax.spines.values():
                s.set_visible(False)
    fig.suptitle("% of native training throughput kept, by workload and round-trip time (0 ms = loopback)",
                 x=0.01, y=0.99, ha="left", fontsize=12.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(out / "retained_heatmaps.png", dpi=150)
    plt.close(fig)


THEMES = {
    "light": {"ink": "#111214", "muted": "#5d5f63", "fill": "#111214", "track": "#eeeeec"},
    "dark": {"ink": "#f5f5f3", "muted": "#b4b4b2", "fill": "#f5f5f3", "track": "#282b30"},
}
ACCENT = "#ff5a1f"


TOP = 20          # y of the column heads
ROW0 = TOP + 33   # y of the first row
ROW_STEP = 38


def chart_height(n_rows: int) -> int:
    """The page height readme_html lays out for n_rows rows."""
    return ROW0 + ROW_STEP * (n_rows - 1) + 20 + TOP


def readme_html(cells, rows, theme: str, *, rtts=None, labels=None, col0: int = 135, col_step: int = 175) -> str:
    """The chart as a page: rows x round trips of retained %, bars past README_HIGH in the accent colour.

    Only the chart: column heads, row labels, bars and values. Title, setup and legend go in the README text.
    Defaults draw the README's first chart; benchmark/llm-lora passes its own rows and labels (labels longer than
    the README's need a larger col0)."""
    t = THEMES[theme]
    rtts = rtts or README_RTTS
    labels = labels or README_LABEL
    col_x = [col0 + col_step * i for i in range(len(rtts))]
    height = chart_height(len(rows))
    parts = []
    for i, rtt in enumerate(rtts):
        parts.append(f'<div class="head" style="left:{col_x[i]}px">{rtt} ms</div>')
    for row, w in enumerate(rows):
        y = ROW0 + ROW_STEP * row
        parts.append(f'<div class="label" style="top:{y}px">{html.escape(labels[w])}</div>')
        for i, rtt in enumerate(rtts):
            v = cells[(w, rtt)]
            hot = v >= README_HIGH
            color = ACCENT if hot else t["fill"]
            width = max(6.0, 109 * min(v, 100) / 100)  # a sliver stays visible, as wide as its rounded ends
            parts.append(f'<div class="track" style="left:{col_x[i]}px;top:{y}px">'
                         f'<div class="fill" style="width:{width:.2f}px;background:{color}"></div></div>'
                         f'<div class="value{" hot" if hot else ""}" style="left:{col_x[i] + 109}px;top:{y}px">'
                         f'{v:.0f}%</div>')
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&display=block" rel="stylesheet">
<style>
html, body {{ margin: 0; background: transparent; }}
body {{ position: relative; width: 840px; height: {height}px; overflow: hidden; color: {t["ink"]};
        font-family: "Space Grotesk", sans-serif; -webkit-font-smoothing: antialiased; }}
.head {{ position: absolute; top: {TOP}px; font-weight: 600; font-size: 17px; line-height: 1; }}
.label {{ position: absolute; right: {840 - col0 + 12}px; height: 20px; line-height: 20px; font-weight: 500;
          font-size: 15.3px; white-space: nowrap; }}
.track {{ position: absolute; width: 109px; height: 20px; border-radius: 3px; background: {t["track"]};
          overflow: hidden; }}
.fill {{ height: 20px; border-radius: 3px; }}
.value {{ position: absolute; width: 37px; height: 20px; line-height: 20px; text-align: right; font-weight: 600;
          font-size: 13.5px; }}
.value.hot {{ color: {ACCENT}; }}
</style></head><body>
{"".join(parts)}
</body></html>
"""


def chrome() -> str | None:
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        if path := shutil.which(name):
            return path
    return None


def readme_chart(table, out: Path):
    cells = {}
    for w in README_WORKLOADS:
        for r in README_RTTS:
            cells[(w, r)] = table[(w, README_MODE, README_SYNC, r)]["retained_pct"]
    rows = sorted(README_WORKLOADS, key=lambda w: -cells[(w, README_SORT_RTT)])
    print("README chart (captured, loss read every 20 steps), " + ", ".join(f"{r} ms" for r in README_RTTS) + ":")
    print("; ".join(f"{README_LABEL[w]} " + ", ".join(f"{cells[(w, r)]:.0f}" for r in README_RTTS) + "%"
                    for w in rows))
    render({theme: readme_html(cells, rows, theme) for theme in THEMES}, out, "benchmark", chart_height(len(rows)))


def render(pages: dict[str, str], out: Path, stem: str, height: int) -> None:
    """Screenshot each theme's page to out/<stem>-<theme>.png at twice the size (840 x height CSS pixels)."""
    exe = chrome()
    if not exe:
        print(f"no Chrome or Chromium found: {stem} chart not drawn", file=sys.stderr)
        return
    with tempfile.TemporaryDirectory() as tmp:
        for theme, text in pages.items():
            page = Path(tmp) / f"{theme}.html"
            page.write_text(text)
            png = out / f"{stem}-{theme}.png"
            subprocess.run([exe, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
                            f"--user-data-dir={tmp}/profile", "--force-device-scale-factor=2",
                            f"--window-size=840,{height}", "--default-background-color=00000000",
                            "--virtual-time-budget=10000", f"--screenshot={png}", page.as_uri()],
                           check=True, capture_output=True)
            print(f"wrote {png}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path, help="a run's directory with summary.csv")
    p.add_argument("--graphs", type=Path, default=HERE / "graphs")
    p.add_argument("--images", type=Path, default=REPO / "docs" / "images")
    p.add_argument("--no-readme", action="store_true", help="skip the README chart")
    a = p.parse_args()
    table = load(a.data)
    a.graphs.mkdir(parents=True, exist_ok=True)
    line_graphs(table, a.graphs)
    heatmaps(table, a.graphs)
    print(f"wrote {a.graphs}/retained_vs_rtt_read{{1,20,100}}.png and retained_heatmaps.png")
    if not a.no_readme:
        readme_chart(table, a.images)


if __name__ == "__main__":
    main()
