# SPDX-License-Identifier: Apache-2.0
"""LLM fine-tuning on reFLOP against native CUDA on the same GPU, over a grid of links.

For each model (and method): train.py natively on this machine's GPU, then through a throwaway reflopd
(lab.Daemon) behind delay_proxy.py (lab.Proxy with --control and --bdp-window). One Guest process per mode
(eager, capture) loads and uploads the model once and is measured over every link of --rtts x --mbits. The
eager process first times the weights' upload over every link (--upload-probe).

    benchmark/.venv/bin/python benchmark/llm-lora/download.py         # once: the weights (~24 GB)
    benchmark/.venv/bin/python benchmark/llm-lora/run.py              # every model but qwen3-4b
    benchmark/.venv/bin/python benchmark/llm-lora/run.py --models qwen2.5-0.5b --rtts 0,20 --mbits 1000

Output: results/<time>/summary.md, raw.jsonl, run.json, logs.txt (gitignored).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "per-latency"))

import lab  # noqa: E402
from models import DEFAULT, MODELS  # noqa: E402

RTTS = "0,5,10,20,50,100"
MBITS = "1000,10000"


class VramPeak:
    """Peak GPU memory of this run's processes (the native child, or reflopd's workers), from nvidia-smi."""

    def __init__(self, every: float = 0.5) -> None:
        self.every, self.peak, self._stop = every, 0, threading.Event()

    def __enter__(self) -> VramPeak:
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def _run(self) -> None:
        me = os.getpid()
        while not self._stop.wait(self.every):
            ours = set(lab.descendants(me))
            try:
                rows = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                       "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                      timeout=10).stdout.splitlines()
            except (OSError, subprocess.TimeoutExpired):
                continue
            used = 0
            for r in rows:
                try:
                    pid, mib = (int(x) for x in r.split(","))
                except ValueError:
                    continue
                if pid in ours:
                    used += mib
            self.peak = max(self.peak, used)

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._t.join()


def child(cmd: list[str], env: dict | None, log: Path, timeout: float) -> list[dict]:
    with VramPeak() as vp:
        rows = lab.run_child([str(lab.GUEST_PY), str(HERE / "train.py"), *cmd], env, log, timeout)
    for r in rows:
        r["vram_peak_mib"] = vp.peak
    return rows


def label(key: str, method: str) -> str:
    """The row's name: the method when it is not LoRA, and any batch that differs from --batch."""
    extra = MODELS.get(key, ("", {}))[1].get(method, [])
    notes = [method] if method != "lora" else []
    if "--batch" in extra:
        notes.append(f"batch {extra[extra.index('--batch') + 1]}")
    return f"{key} ({', '.join(notes)})" if notes else key


def summary(rows: list[dict], a) -> str:
    rtts = [float(x) for x in a.rtts.split(",")]
    mbits = [float(x) for x in a.mbits.split(",")]
    by = {}
    for r in rows:
        if r.get("kind") == "steps":
            by[(r["key"], r["method"], r["mode"], r["rtt_ms"], r["mbit"])] = r
    runs = []
    for r in rows:
        if "method" in r and (r["key"], r["method"]) not in runs:
            runs.append((r["key"], r["method"]))
    gb = {1000.0: "1 GbE", 10000.0: "10 GbE"}
    head = "| model | mode | link | " + " | ".join(f"{x:g} ms" for x in rtts) + " |"
    sep = "|---|---|---|" + "---:|" * len(rtts)
    lines = [f"# LLM fine-tuning: reFLOP against native CUDA ({rows[0].get('gpu', 'GPU') if rows else ''})", "",
             f"batch {a.batch} x {a.seq} tokens, bf16, AdamW, gradient checkpointing "
             f"{'on' if a.grad_ckpt else 'off'}, LoRA r={a.lora_r} on all linear layers; loss read every "
             f"{a.read_every} step(s); median of {a.repeats} x {a.steps} steps.", "",
             "## Native CUDA", "", "| model | ms/step | tokens/s | peak reserved MiB | first / last loss |",
             "|---|---:|---:|---:|---|"]
    for key, method in runs:
        n = by.get((key, method, "native", None, None))
        if n:
            lines.append(f"| {label(key, method)} | {n['ms_per_step']:.1f} | {n['tokens_per_s']:.0f} | "
                         f"{n.get('peak_reserved_mib', '')} | {n['loss_first']:.3f} / {n['loss_last']:.3f} |")
        else:
            err = next((r["error"] for r in rows if r.get("kind") == "error" and r["key"] == key
                        and r["method"] == method and r["mode"] == "native"), "no result")
            lines.append(f"| {label(key, method)} | {err[:120]} | | | |")
    for title, fmt in (("reFLOP throughput as % of native CUDA", "pct"), ("reFLOP ms per step", "ms")):
        lines += ["", f"## {title}", "", head, sep]
        for key, method in runs:
            n = by.get((key, method, "native", None, None))
            for mode in a.modes.split(","):
                for mb in mbits:
                    cells = []
                    for rtt in rtts:
                        r = by.get((key, method, mode, rtt, mb))
                        if not r:
                            cells.append("—")
                        elif fmt == "ms":
                            cells.append(f"{r['ms_per_step']:.1f}")
                        else:
                            cells.append(f"{n['ms_per_step'] / r['ms_per_step'] * 100:.0f}%" if n else "?")
                    lines.append(f"| {label(key, method)} | {mode} | {gb.get(mb, f'{mb:g} Mbit/s')} | "
                                 + " | ".join(cells) + " |")
    ups = [r for r in rows if r.get("kind") == "upload"]
    if ups:
        lines += ["", "## Uploading the weights (s)", "", head, sep]
        for key in dict.fromkeys(k for k, _ in runs):
            for mb in mbits:
                cells = []
                for rtt in rtts:
                    u = next((r for r in ups if r["key"] == key and r["rtt_ms"] == rtt and r["mbit"] == mb), None)
                    cells.append(f"{u['seconds']:.1f}" if u else "—")
                if any(c != "—" for c in cells):
                    lines.append(f"| {key} | | {gb.get(mb, f'{mb:g} Mbit/s')} | " + " | ".join(cells) + " |")
    syncs = [r for r in rows if r.get("kind") == "syncs"]
    loads = {(r["key"], r["method"], r["mode"]): r for r in rows if r.get("kind") == "load"}
    lines += ["", "## Per run", "", "| model | mode | round trips per step | where | VRAM peak MiB | replays |",
              "|---|---|---:|---|---:|---:|"]
    for key, method in runs:
        for mode in ["native", *a.modes.split(",")]:
            s = next((r for r in syncs if r["key"] == key and r["method"] == method and r["mode"] == mode), None)
            last = [r for r in rows if r["key"] == key and r["method"] == method and r["mode"] == mode
                    and r.get("kind") == "steps"]
            ld = loads.get((key, method, mode))
            if not (s or last or ld):
                continue
            where = "; ".join(f"{n} {w}" for n, w, _ in (s or {}).get("top", [])[:3])
            vram = (last[-1] if last else ld or {}).get("vram_peak_mib", "")
            replays = last[-1].get("replays", "") if last else ""
            lines.append(f"| {label(key, method)} | {mode} | {s['round_trips_per_step'] if s else ''} | {where} | "
                         f"{vram} | {replays} |")
    errors = [r for r in rows if r.get("kind") == "error"]
    if errors:
        lines += ["", "## Errors", ""]
        lines += [f"- {label(r['key'], r['method'])} {r['mode']}: {r['error'][:300]}" for r in errors]
    lines += ["", "% native = native ms/step / reFLOP ms/step. Links are delay_proxy.py on loopback: a round trip "
              "added in both directions, each direction capped at 1 or 10 Gbit/s, a window sized to the link."]
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", default=",".join(DEFAULT), help=f"from {', '.join(MODELS)}")
    p.add_argument("--modes", default="eager,capture")
    p.add_argument("--rtts", default=RTTS, help="round trips in ms")
    p.add_argument("--mbits", default=MBITS, help="link rates in Mbit/s, each direction")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seq", type=int, default=512)
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--read-every", type=int, default=1)
    p.add_argument("--packed-check", action="store_true",
                   help="keep transformers' packed-sequence check (train.py --packed-check); capture then fails")
    p.add_argument("--no-native", action="store_true")
    p.add_argument("--no-upload-probe", action="store_true")
    p.add_argument("--force", action="store_true", help="run even if another process uses the GPU")
    a = p.parse_args()
    lab.require_idle_gpu(a.force)
    lab.exit_on_sigterm()
    keys = a.models.split(",")
    unknown = [k for k in keys if k not in MODELS]
    if unknown:
        raise SystemExit(f"unknown model(s) {unknown}; known: {', '.join(MODELS)}")
    out = HERE / "results" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    info = {"args": vars(a), **lab.machine_info()}
    (out / "run.json").write_text(json.dumps(info, indent=2))
    nets = ",".join(f"{r}:{m}" for m in a.mbits.split(",") for r in a.rtts.split(","))
    common = ["--batch", str(a.batch), "--seq", str(a.seq), "--lora-r", str(a.lora_r), "--warmup", str(a.warmup),
              "--steps", str(a.steps), "--repeats", str(a.repeats), "--read-every", str(a.read_every),
              "--grad-ckpt" if a.grad_ckpt else "--no-grad-ckpt", *(["--packed-check"] if a.packed_check else [])]
    rows: list[dict] = []
    raw = open(out / "raw.jsonl", "w")

    def keep(new: list[dict], key: str) -> None:
        for r in new:
            r["key"] = key
            r["gpu"] = info.get("gpu")
            print(json.dumps({k: v for k, v in r.items() if k not in ("traceback", "top")}), flush=True)
            raw.write(json.dumps(r) + "\n")
            raw.flush()
        rows.extend(new)

    env_off = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1")
    with lab.Daemon() as d, lab.Proxy(d.port, 0, 10000, control=True, bdp_window=True) as px:
        genv = dict(d.guest_env(px.port), HF_HUB_OFFLINE="1")
        for key in keys:
            repo, methods = MODELS[key]
            for j, (method, extra) in enumerate(methods.items()):
                base = ["--model", repo, "--method", method, *common, *extra]  # later arguments win
                if not a.no_native:
                    print(f"== {label(key, method)}: native", flush=True)
                    keep(child(["--backend", "cuda", *base], env_off, out / "logs.txt", 3 * 3600), key)
                for mode in a.modes.split(","):
                    print(f"== {label(key, method)}: reFLOP {mode}", flush=True)
                    probe = mode == "eager" and j == 0 and not a.no_upload_probe
                    keep(child(["--backend", "reflop", "--mode", mode, *base, "--nets", nets, "--control",
                                str(px.control_port), *(["--upload-probe"] if probe else [])],
                               genv, out / "logs.txt", 6 * 3600), key)
                (out / "summary.md").write_text(summary(rows, a))
    raw.close()
    text = summary(rows, a)
    (out / "summary.md").write_text(text)
    print(text)
    print(out)


if __name__ == "__main__":
    main()
