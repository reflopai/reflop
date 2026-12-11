# SPDX-License-Identifier: Apache-2.0
"""The README's Results tables and the graphs in graphs/ from a run's breakdown.json.

    benchmark/.venv/bin/python benchmark/overhead-breakdown/report.py benchmark/overhead-breakdown/data/<date>

prints the tables (Markdown, for README.md's Results section) and writes graphs/loss_shares_read{20,1}.png and
graphs/loss_vs_native_read{20,1}.png. --no-graphs prints the tables only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

LABEL = {"mlp": "MLP", "cnn": "CNN", "resnet18": "ResNet-18", "unet": "U-Net", "lstm": "LSTM", "gru": "GRU",
         "bilstm": "BiLSTM", "attn": "Attention", "gpt": "GPT", "lora": "LoRA MLP", "autoenc": "Autoencoder"}
MODE = {"capture": "reflop.capture", "eager": "eager"}

# README columns: buckets added together where the README shows them as one. Buckets that share a column share
# their noise (the same rungs define them), so a column is within noise when its sum is smaller than that.
COLUMNS = [("Worker: model run vs native", ("pytorch",)), ("Worker: validation", ("w_valid",)),
           ("Worker: executor, codec", ("w_exec", "w_codec")), ("Guest: PyTorch", ("g_torch",)),
           ("Guest: reFLOP recording, send", ("g_reflop", "g_send")), ("reflopd + TLS + sandbox", ("reflopd",)),
           ("Network ({rtt:g} ms)", ("network",))]

# Graph parts, in stacking order.
PARTS = [("Worker: running the model (PyTorch, GPU) vs native", ("pytorch",), "#2a7ddf"),
         ("Worker: validation and checks", ("w_valid",), "#f47735"),
         ("Worker: executor, decode, encode (Python)", ("w_exec", "w_codec"), "#12b59b"),
         ("Guest: PyTorch and training loop", ("g_torch",), "#f2a900"),
         ("Guest: reFLOP recording and sending", ("g_reflop", "g_send"), "#ee7fac"),
         ("reflopd (Go): TLS, relay, sandbox", ("reflopd",), "#078a1c"),
         ("Network latency ({rtt:g} ms RTT)", ("network",), "#6b4ce2")]
SHORT = {"pytorch": "worker model run", "w_valid": "worker validation", "w_exec": "worker executor",
         "g_torch": "Guest PyTorch", "g_reflop": "Guest recording", "reflopd": "reflopd", "network": "network"}
INK, MUTED, GRID, AXIS = "#1a1a1a", "#666666", "#e3e3e3", "#999999"


def part(r, keys) -> tuple[float, float, float]:
    """ms, % of the loss and noise ms of buckets added together."""
    return (sum(r[f"b_{k}_ms"] for k in keys), sum(r[f"b_{k}_pct"] for k in keys), r[f"b_{keys[0]}_noise_ms"])


def cell(r, keys) -> str:
    ms, pct, noise = part(r, keys)
    return f"{'~' if abs(ms) < noise else ''}{pct:.0f}% ({ms:+.2f})"


def rows_of(data, mode, sync):
    order = data["settings"]["workloads"].split(",")
    rows = [r for r in data["rows"] if r["mode"] == mode and r["sync_every"] == sync]
    return sorted(rows, key=lambda r: order.index(r["workload"]))


def buckets_table(data, mode, sync) -> str:
    rtt = data["settings"]["rtt"]
    head = ["Workload", "native ms", "reFLOP ms", "kept", "loss ms"] + [c.format(rtt=rtt) for c, _ in COLUMNS]
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    for r in rows_of(data, mode, sync):
        cells = [LABEL[r["workload"]], f"{r['native_ms']:.2f}", f"{r['network_ms']:.2f}", f"{r['retained_pct']:.0f}%",
                 f"{r['loss_ms']:.2f} ± {r['loss_noise_ms']:.2f}"] + [cell(r, keys) for _, keys in COLUMNS]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def detail_table(data, mode, sync) -> str:
    head = ["Workload", "GPU busy native / worker ms", "worker CPU ms", "of it PyTorch calls", "of it reFLOP's own",
            "hidden behind the GPU", "Guest's own CPU ms", "CPU ms per step, loopback: reflopd / worker / Guest"]
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    for r in rows_of(data, mode, sync):
        cells = [LABEL[r["workload"]], f"{r['gpu_native_ms']:.2f} / {r['gpu_worker_ms']:.2f}",
                 f"{r['worker_cpu_ms']:.2f}", f"{r['worker_cpu_pytorch_ms']:.2f}", f"{r['worker_overhead_cpu_ms']:.2f}",
                 f"{r['worker_overhead_hidden_ms']:.2f}", f"{r['guest_own_ms']:.2f}",
                 f"{r['cpu_ms_reflopd_loopback']:.2f} / {r['cpu_ms_worker_loopback']:.2f} / "
                 f"{r['cpu_ms_client_loopback']:.2f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def tables(data) -> str:
    syncs = sorted({r["sync_every"] for r in data["rows"]}, reverse=True)
    out = []
    for sync in syncs:
        if sync != 1:
            for mode in ("capture", "eager"):
                out += [f"### {MODE[mode]}, loss read every {sync} steps", "", buckets_table(data, mode, sync), ""]
    if 1 in syncs:
        out += ["### Loss read after every step", ""]
        for mode in ("capture", "eager"):
            out += [f"{MODE[mode]}:", "", buckets_table(data, mode, 1), ""]
    sync = syncs[0]
    out += [f"### Detail: worker and Guest time per step (loss read every {sync} steps)", ""]
    for mode in ("capture", "eager"):
        out += [f"{MODE[mode]}:", "", detail_table(data, mode, sync), ""]
    return "\n".join(out)


def _style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.tick_params(axis="y", length=0, labelsize=10.5)


def graphs(data, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    rtt, gpu = data["settings"]["rtt"], data["machine"]["gpu"].replace("NVIDIA GeForce ", "")
    batch = data["settings"]["batch"]
    legend = [Patch(color=c, label=n.format(rtt=rtt)) for n, _, c in PARTS]
    for sync in sorted({r["sync_every"] for r in data["rows"]}):
        read = "loss read every step" if sync == 1 else f"loss read every {sync} steps"
        # Shares: each positive part's share of the time the positive parts add. A part faster than native is
        # listed beside the bar instead, when it is outside noise.
        fig, axs = plt.subplots(1, 2, figsize=(14.5, 6.3))
        for ax, mode in zip(axs, ("capture", "eager")):
            rows = rows_of(data, mode, sync)
            ax.set_xticks(range(0, 101, 20))
            for y, r in enumerate(rows):
                vals = [(part(r, keys), c) for _, keys, c in PARTS]
                pos = sum(ms for (ms, _, _), _ in vals if ms > 0)
                left = 0.0
                for (ms, _, _), c in vals:
                    if ms <= 0:
                        continue
                    w = 100 * ms / pos
                    ax.barh(y, w, left=left, color=c, height=0.66, edgecolor="white", linewidth=1)
                    if w >= 8:
                        ax.text(left + w / 2, y, f"{w:.0f}", ha="center", va="center", fontsize=9.5,
                                color=INK if c in ("#f47735", "#f2a900", "#ee7fac") else "white")
                    left += w
                note = f"kept {r['retained_pct']:.0f}%  (+{r['loss_ms']:.2f} ms/step)"
                faster = [f"{SHORT[keys[0]]} {ms:.2f} ms" for (_, keys, _), ((ms, _, noise), _) in zip(PARTS, vals)
                          if ms < 0 and abs(ms) >= noise]
                if faster:
                    note += "\nfaster than native: " + ", ".join(faster)
                ax.text(102, y, note, va="center", fontsize=8.3, color=MUTED, linespacing=1.15)
            ax.set_yticks(range(len(rows)), [LABEL[r["workload"]] for r in rows])
            ax.set_ylim(len(rows) - 0.4, -0.6)
            ax.set_xlim(0, 100)
            ax.set_xlabel("% of the time reFLOP adds per step", color=MUTED, fontsize=10)
            ax.set_title(MODE[mode], loc="left", fontsize=11.5, color=INK, pad=10)
            _style(ax)
        fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False, fontsize=10)
        fig.suptitle(f"Where the time goes: what reFLOP adds to a training step at {rtt:g} ms round trip, {read}\n"
                     f"batch {batch}, {gpu}, numbers in bars are % of the added time; a part that is faster than "
                     "native is listed on the right instead (only when outside noise)",
                     x=0.01, y=0.98, ha="left", fontsize=11.5, color=INK)
        # Fixed axes: each needs room on its right for the notes, which tight_layout does not leave.
        axs[0].set_position((0.08, 0.18, 0.185, 0.6))
        axs[1].set_position((0.52, 0.18, 0.185, 0.6))
        fig.savefig(out / f"loss_shares_read{sync}.png", dpi=150)
        plt.close(fig)

        # Each part relative to the native step: negative parts (faster than native) hatched, left of zero.
        fig, axs = plt.subplots(1, 2, figsize=(14.5, 6.3))
        for ax, mode in zip(axs, ("capture", "eager")):
            rows = rows_of(data, mode, sync)
            right_max = 0.0
            for y, r in enumerate(rows):
                pos = neg = 0.0
                for _, keys, c in PARTS:
                    ms = part(r, keys)[0]
                    w = 100 * ms / r["native_ms"]
                    if w >= 0:
                        ax.barh(y, w, left=pos, color=c, height=0.66, edgecolor="white", linewidth=0.8)
                        pos += w
                    else:
                        ax.barh(y, w, left=neg, color="white", height=0.66, edgecolor=c, hatch="////", linewidth=0)
                        neg += w
                right_max = max(right_max, pos)
                ax.text(pos, y, f"  kept {r['retained_pct']:.0f}%", va="center", fontsize=9, color=MUTED)
            ax.axvline(0, color=AXIS, lw=0.9)
            ax.grid(axis="x", color=GRID, lw=0.9, zorder=0)
            ax.set_axisbelow(True)
            ax.set_xlim(right=right_max * 1.15)
            ax.set_yticks(range(len(rows)), [LABEL[r["workload"]] for r in rows])
            ax.set_ylim(len(rows) - 0.4, -0.6)
            ax.set_xlabel("time added per step, % of the native step (hatched: faster than native)", color=MUTED,
                          fontsize=10)
            ax.set_title(MODE[mode], loc="left", fontsize=11.5, color=INK, pad=10)
            _style(ax)
        fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False, fontsize=10)
        fig.suptitle(f"How much each layer adds, relative to the native step: {rtt:g} ms round trip, {read}\n"
                     "100% = one more native step's worth of time; kept % = native / reFLOP throughput",
                     x=0.01, y=0.98, ha="left", fontsize=11.5, color=INK)
        fig.tight_layout(rect=(0, 0.08, 1, 0.9), w_pad=4)
        fig.savefig(out / f"loss_vs_native_read{sync}.png", dpi=150)
        plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path, help="a directory with breakdown.json (a run in results/ or data/<date>)")
    p.add_argument("--graphs", type=Path, default=HERE / "graphs")
    p.add_argument("--no-graphs", action="store_true")
    a = p.parse_args()
    data = json.loads((a.run / "breakdown.json").read_text())
    print(tables(data))
    if not a.no_graphs:
        a.graphs.mkdir(parents=True, exist_ok=True)
        graphs(data, a.graphs)


if __name__ == "__main__":
    main()
