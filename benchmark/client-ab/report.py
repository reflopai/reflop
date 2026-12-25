# SPDX-License-Identifier: Apache-2.0
"""The README's tables and the graphs in graphs/ from a client A/B run (ab.py).

    benchmark/.venv/bin/python benchmark/client-ab/report.py benchmark/client-ab/data/<date>/<old>-<new>

prints the tables (Markdown) and writes graphs/step_time_change.png and graphs/guest_cpu_change.png.
--no-graphs prints the tables only.

Every round ran each variant once, so rounds are paired: for each workload and round, the change from the old
client to the new one is new / old - 1, and the control is new-control / new - 1. A table cell is the median over
rounds with the interquartile range; "slower" counts the rounds in which the second variant took longer.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABEL = {"mlp": "MLP", "cnn": "CNN", "resnet18": "ResNet-18", "unet": "U-Net", "lstm": "LSTM", "gru": "GRU",
         "bilstm": "BiLSTM", "attn": "Attention", "gpt": "GPT", "lora": "LoRA MLP", "autoenc": "Autoencoder"}
METRICS = {"ms_per_step": "step time (median window, ms)", "cpu_ms_client": "Guest CPU per step (ms)"}
INK, MUTED, GRID, AXIS = "#1a1a1a", "#666666", "#e3e3e3", "#999999"
NEW_C, CTL_C = "#2a7ddf", "#b8b8b8"


def load(run: Path):
    meta = json.loads((run / "run.json").read_text())
    vals = defaultdict(dict)  # (metric, workload, variant) -> {round: value}
    order = []
    for line in (run / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("kind") != "case":
            continue
        if r["workload"] not in order:
            order.append(r["workload"])
        for m in METRICS:
            vals[(m, r["workload"], r["variant"])][r["round"]] = r[m]
    return meta, vals, order


def q(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def paired(vals, m, w, a, b):
    A, B = vals[(m, w, a)], vals[(m, w, b)]
    return [B[i] / A[i] - 1 for i in sorted(set(A) & set(B))]


def summary(vals, m, w):
    change = paired(vals, m, w, "old", "new") + paired(vals, m, w, "old", "new-control")
    control = paired(vals, m, w, "new", "new-control")
    return {"old": st.median(vals[(m, w, "old")].values()), "new": st.median(vals[(m, w, "new")].values()),
            "ctl": st.median(vals[(m, w, "new-control")].values()), "change": change, "control": control}


def pct(xs):
    return f"{st.median(xs) * 100:+.1f} % [{q(xs, .25) * 100:+.1f}, {q(xs, .75) * 100:+.1f}]"


def tables(meta, vals, order) -> str:
    old, new = meta["variants"]["old"], meta["variants"]["new"]
    out = []
    for m, title in METRICS.items():
        out += [f"#### {title[0].upper() + title[1:]}", "",
                f"| Workload | {old} | {new} | {new} control | {old} → {new} | slower | control | slower |",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]
        meds, ctls = [], []
        for w in order:
            s = summary(vals, m, w)
            meds.append(st.median(s["change"]))
            ctls.append(st.median(s["control"]))
            out.append(f"| {LABEL[w]} | {s['old']:.3f} | {s['new']:.3f} | {s['ctl']:.3f} | {pct(s['change'])} | "
                       f"{sum(x > 0 for x in s['change'])}/{len(s['change'])} | {pct(s['control'])} | "
                       f"{sum(x > 0 for x in s['control'])}/{len(s['control'])} |")
        out += ["", f"Median over workloads: {old} → {new} {st.median(meds) * 100:+.1f} %, control "
                f"{st.median(ctls) * 100:+.1f} %.", ""]
    return "\n".join(out)


def _style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.tick_params(axis="y", length=0, labelsize=10.5)


def graph(meta, vals, order, m, path: Path, note: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    old, new = meta["variants"]["old"], meta["variants"]["new"]
    s = {w: summary(vals, m, w) for w in order}
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    h = 0.36
    for y, w in enumerate(order):
        for dy, key, color in ((-h / 2, "change", NEW_C), (h / 2, "control", CTL_C)):
            xs = [x * 100 for x in s[w][key]]
            med = st.median(xs)
            ax.barh(y + dy, med, height=h, color=color, zorder=2)
            ax.plot([q(xs, .25), q(xs, .75)], [y + dy] * 2, color=INK, lw=1.1, zorder=3)
            if key == "change" and med >= 0:
                ax.text(max(med, q(xs, .75)) + 0.4, y + dy, f"{med:+.1f}%", va="center", fontsize=9, color=INK)
            elif key == "change":
                ax.text(min(med, q(xs, .25)) - 0.4, y + dy, f"{med:+.1f}%", va="center", ha="right", fontsize=9,
                        color=INK)
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo - 0.07 * (hi - lo), hi + 0.07 * (hi - lo))  # room for the numbers beside the bars
    ax.axvline(0, color=AXIS, lw=0.9)
    ax.grid(axis="x", color=GRID, lw=0.9, zorder=0)
    ax.set_axisbelow(True)
    ax.set_yticks(range(len(order)), [LABEL[w] for w in order])
    ax.set_ylim(len(order) - 0.4, -0.6)
    ax.set_xlabel(f"change of the {METRICS[m].split(' (')[0]}, % (bar: median over rounds; line: interquartile range)",
                  color=MUTED, fontsize=10)
    _style(ax)
    fig.legend(handles=[Patch(color=NEW_C, label=f"{old} → {new} (the change)"),
                        Patch(color=CTL_C, label=f"{new} → {new} again (the control: noise)")],
               loc="lower center", ncol=2, frameon=False, fontsize=10)
    st_ = meta["settings"]
    fig.suptitle(f"Eager Guest client, reflop {old} against {new}: {METRICS[m].split(' (')[0]}\n"
                 f"{meta['machine']['gpu'].replace('NVIDIA GeForce ', '')}, batch {st_['batch']}, loss read every "
                 f"{st_['sync_every']} steps, loopback, {st_['rounds']} shuffled rounds. Right of zero: {new} is slower."
                 + (f"\n{note}" if note else ""),
                 x=0.01, y=0.98, ha="left", fontsize=11.5, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.86 if note else 0.9))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path, help="a directory with results.jsonl and run.json (results/<time> or data/<date>/<old>-<new>)")
    p.add_argument("--graphs", type=Path, default=HERE / "graphs")
    p.add_argument("--no-graphs", action="store_true")
    p.add_argument("--note", default="", help="a line under the Guest CPU graph's title, about this run")
    a = p.parse_args()
    meta, vals, order = load(a.run)
    print(tables(meta, vals, order))
    if not a.no_graphs:
        a.graphs.mkdir(exist_ok=True)
        graph(meta, vals, order, "ms_per_step", a.graphs / "step_time_change.png", "")
        graph(meta, vals, order, "cpu_ms_client", a.graphs / "guest_cpu_change.png", a.note)
        print(f"wrote {a.graphs}/step_time_change.png and guest_cpu_change.png")


if __name__ == "__main__":
    main()
