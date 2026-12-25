# SPDX-License-Identifier: Apache-2.0
"""A/B of the Guest client between two releases, on eager training steps.

    benchmark/.venv/bin/python benchmark/client-ab/ab.py --old 0.9.0 --new 0.9.8          # 12 rounds, ~15 min
    benchmark/.venv/bin/python benchmark/client-ab/ab.py --old 0.9.0 --new 0.9.8 --rounds 2 --workloads gpt,lstm

Three variants run every round, in a new random order each round: the old client, the new client, and the new
client again as a control (its spread is the noise of the method). Every variant runs ../per-latency/guest.py with
the same Python, PyTorch and benchmark code; only the `reflop` package differs. It is put
first on PYTHONPATH from cache/client-ab/reflop-<version>/, installed there from PyPI with `--no-deps` unless the
directory exists (a release not on PyPI yet: install it there from the checkout, see README.md).

Each client talks to a throwaway reflopd of its own release (lab.Daemon): an older client may refuse a newer
reflopd's messages (0.8.2 refuses fields added to DeviceInfo in 0.8.6). The new release's reflopd is this
checkout's bin/reflopd (build it from that release); the old one is built from the release tag, extracted to
cache/src-v<version>. Eager steps are bound by the Guest (see ../overhead-breakdown), so the step time is mostly
the client's; the Guest's CPU per step is reported too.

Output goes to results/<time>/ (gitignored): results.jsonl (guest.py's rows, with variant and round) and run.json.
report.py turns a run into the README's tables and the graphs in graphs/.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
REPO = BENCH.parent
PL = BENCH / "per-latency"
sys.path.insert(0, str(PL))
import lab  # noqa: E402

PY = sys.executable
CACHE = BENCH / "cache"
WORKLOADS = "mlp,cnn,resnet18,unet,lstm,gru,bilstm,attn,gpt,lora,autoenc"


def client_dir(version: str) -> Path:
    """reflop==<version> from PyPI, without dependencies, in its own directory."""
    d = CACHE / "client-ab" / f"reflop-{version}"
    if not (d / "reflop" / "__init__.py").exists():
        subprocess.run(["uv", "pip", "install", "--quiet", "--python", PY, "--target", str(d), "--no-deps",
                        f"reflop=={version}"], check=True)
    return d


def old_reflopd(version: str) -> Path:
    """reflopd built from the release tag (source extracted once, as run_full.sh does)."""
    out = CACHE / "client-ab" / f"reflopd-{version}"
    if out.exists():
        return out
    src = CACHE / f"src-v{version}"
    if not src.exists():
        part = Path(f"{src}.part")
        part.mkdir(parents=True, exist_ok=True)
        archive = subprocess.run(["git", "-C", str(REPO), "archive", f"v{version}"], check=True, capture_output=True)
        subprocess.run(["tar", "-x", "-C", str(part)], input=archive.stdout, check=True)
        part.rename(src)
    # Without a commit of its own, Go stamps this checkout's: the source is extracted inside it.
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short=12", f"v{version}^{{commit}}"], check=True,
                            capture_output=True, text=True).stdout.strip()
    info = "github.com/reflopai/reflop/server/reflopd/internal/buildinfo"
    flags = f"-s -w -X {info}.Version=v{version} -X {info}.Commit={commit}"
    subprocess.run(["go", "build", "-trimpath", "-ldflags", flags, "-o", str(out), "./server/reflopd/cmd/reflopd"],
                   cwd=src, check=True, env={**__import__("os").environ, "CGO_ENABLED": "0"})
    return out


def run_variant(env: dict, clients: Path, version: str, a, log) -> list[dict]:
    cases = ",".join(f"{w}:eager" for w in a.workloads.split(","))
    cmd = [PY, str(PL / "guest.py"), "--cases", cases, "--batch", str(a.batch), "--sync-every", str(a.sync_every),
           "--warmup", "5", "--steps", "20", "--repeats", "5"]
    t = time.time()
    p = subprocess.run(cmd, env=dict(env, PYTHONPATH=str(clients)), cwd=str(REPO), capture_output=True, text=True,
                       timeout=3600)
    log.write(f"$ {' '.join(cmd)}  (reflop {version}, {time.time() - t:.1f}s, exit {p.returncode})\n"
              f"{p.stdout}\n{p.stderr}\n")
    rows = [json.loads(line) for line in p.stdout.splitlines() if line.startswith("{")]
    got = [r["reflop"] for r in rows if r.get("kind") == "env"]
    if got != [version]:
        raise SystemExit(f"expected reflop {version}, the child imported {got}")
    failed = [f"{r['workload']}: {r['error']}" for r in rows if r.get("kind") == "error"]
    if p.returncode or failed:
        raise SystemExit(f"reflop {version}: guest.py exited {p.returncode}; failed cases: {failed} (see log.txt)")
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--old", required=True, help="the older release, e.g. 0.8.2")
    p.add_argument("--new", required=True, help="the newer release; bin/reflopd must be built from it")
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--workloads", default=WORKLOADS)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--sync-every", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true", help="run even if the GPU is busy")
    a = p.parse_args()
    lab.exit_on_sigterm()  # a kill still runs the finally below, which stops both daemons
    lab.require_idle_gpu(a.force)
    out = HERE / "results" / time.strftime("%Y-%m-%d_%H-%M-%S")
    out.mkdir(parents=True)
    clients = {a.old: client_dir(a.old), a.new: client_dir(a.new)}
    daemons = {a.old: old_reflopd(a.old), a.new: lab.REFLOPD}
    variants = {"old": a.old, "new": a.new, "new-control": a.new}
    run = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "machine": lab.machine_info(), "settings": vars(a),
           "variants": variants,
           "reflopd": {v: subprocess.run([str(b), "version"], capture_output=True, text=True).stdout.strip()
                       for v, b in daemons.items()}}
    (out / "run.json").write_text(json.dumps(run, indent=1) + "\n")  # rewritten with "finished" at the end
    opened = {}
    try:
        for version, binary in daemons.items():
            lab.REFLOPD = binary
            opened[version] = lab.Daemon().__enter__()
        rnd = random.Random(a.seed)
        with open(out / "log.txt", "w") as log, open(out / "results.jsonl", "w") as res:
            for r in range(a.rounds):
                order = list(variants)
                rnd.shuffle(order)
                print(f"round {r + 1}/{a.rounds}: {', '.join(order)}", flush=True)
                for name in order:
                    version = variants[name]
                    for row in run_variant(opened[version].guest_env(), clients[version], version, a, log):
                        res.write(json.dumps({**row, "variant": name, "round": r}) + "\n")
                    res.flush()
    finally:
        for d in opened.values():
            d.__exit__(None, None, None)
    run["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (out / "run.json").write_text(json.dumps(run, indent=1) + "\n")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
