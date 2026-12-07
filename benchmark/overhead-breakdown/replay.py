# SPDX-License-Identifier: Apache-2.0
"""The worker alone: feed a recorded session (client.py --record) to an in-process worker as fast as it can go.

    <runtime>/python/bin/python3 replay.py <dir>/gpt-capture.rec [...]            # clean timing
    <runtime>/python/bin/python3 replay.py --instrument <recordings>             # category shares
    <runtime>/python/bin/python3 replay.py --profile <recordings>                # GPU busy time per step

The worker is set up as reflop_worker.main does it (warm-up, Session from the recorded WorkerInit, ready, the
start-up heap frozen), and every recorded frame goes through what the main loop does with it: parse the
WorkerEnvelope, the unknown-field and enum checks, Session.handle, and each answer serialized as the main loop
would send it. Only the socket I/O is left out. So a window's time is the worker's own cost per step with an
infinitely fast Guest and link: client recording, TLS, reflopd and the network are gone.

Window markers recorded by the client give per-window ms/step; ms_per_step is the median window, as in loop.py.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "per-latency"))
sys.path.insert(0, str(HERE.parent.parent / "server" / "worker"))
warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
warnings.filterwarnings("ignore", message="The given buffer is not writable")

import instrument  # noqa: E402
import torch  # noqa: E402
from records import read_records  # noqa: E402

perf = time.perf_counter


def replay(path: str, prof: instrument.Prof | None, profile: bool) -> list[dict]:
    from reflop_worker import wire
    from reflop_worker._pb import worker_pb2 as wpb
    from reflop_worker.core import Session, torch_device
    from reflop_worker.main import warm_up

    recs = list(read_records(path))
    init = None
    for kind, payload in recs:
        if kind == b"M" and payload.startswith(b"init:"):
            init = wpb.WorkerInit.FromString(bytes.fromhex(payload[5:].decode()))
            break
    warm_up(torch_device(init.device))
    session = Session(init)
    session.ready(wpb.SandboxReport())
    gc.freeze()
    out_bytes = [0]

    def send(env):
        data = wpb.WorkerEnvelope(client=env).SerializeToString(deterministic=True)
        out_bytes[0] += len(data)

    check_unknown, check_enums = wire.check_no_unknown, wire.check_enums
    results, cur = [], None
    torch_prof = None
    for kind, payload in recs:
        if kind == b"F":
            if prof is not None:
                t0 = perf()
                msg = wpb.WorkerEnvelope()
                msg.ParseFromString(payload)
                t1 = perf()
                check_unknown(msg)
                check_enums(msg)
                prof.add("decode", t1 - t0)
                prof.add("protocol_checks", perf() - t1)
            else:
                msg = wpb.WorkerEnvelope()
                msg.ParseFromString(payload)
                check_unknown(msg)
                check_enums(msg)
            session.handle(msg.client, send)
            continue
        m = payload.decode()
        now = perf()
        if m.startswith("start:"):
            _, se, n, reps = m.split(":")
            cur = {"sync_every": int(se), "steps": int(n), "repeats": int(reps), "marks": [now],
                   "snap0": prof.snap() if prof else None}
            if profile:
                from torch.profiler import ProfilerActivity
                from torch.profiler import profile as tprof

                torch.cuda.synchronize()
                torch_prof = tprof(activities=[ProfilerActivity.CUDA])
                torch_prof.__enter__()
        elif m == "split" and cur is not None:
            cur["marks"].append(now)
        elif m == "end" and cur is not None:
            cur["marks"].append(now)
            # One mark per window boundary (loop.py's probe("split")); without them, one span of all windows.
            per = cur["steps"] if len(cur["marks"]) == cur["repeats"] + 1 else cur["steps"] * cur["repeats"]
            reps = [(b - a) / per * 1000 for a, b in zip(cur["marks"], cur["marks"][1:])]
            row = {"kind": "case", "rung": "replay", "sync_every": cur["sync_every"],
                   "ms_per_step": statistics.median(reps), "ms_reps": reps, "steps_timed": cur["steps"] * cur["repeats"]}
            if prof is not None:
                d = instrument.Prof.delta(cur["snap0"], prof.snap())
                steps = row["steps_timed"]
                row["worker_wall_ms"] = d["wall"] / steps * 1000
                row["worker_ms"] = {k: v / steps * 1000 for k, v in d["acc"].items()}
                row["worker_calls"] = {k: v / steps for k, v in d["cnt"].items()}
            if torch_prof is not None:
                torch.cuda.synchronize()
                torch_prof.__exit__(None, None, None)
                import native

                row["gpu_ms_per_step"] = native.device_busy_us(torch_prof) / row["steps_timed"] / 1000
                torch_prof = None
            results.append(row)
            cur = None
    session.writer.close()
    del session
    gc.unfreeze()
    gc.collect()
    torch.cuda.empty_cache()
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("recordings", nargs="+")
    p.add_argument("--instrument", action="store_true")
    p.add_argument("--profile", action="store_true")
    a = p.parse_args()
    prof = None
    if a.instrument:
        prof = instrument.Prof()
        instrument.install_worker(prof, channel=False)
        print(json.dumps({"kind": "hook_cost", "us": instrument.hook_cost_us()}), flush=True)
    for path in a.recordings:
        name, mode = Path(path).stem.rsplit("-", 1)
        t = time.time()
        try:
            for row in replay(path, prof, a.profile):
                row.update(workload=name, mode=mode)
                print(json.dumps(row), flush=True)
        except Exception as e:  # noqa: BLE001
            import traceback

            print(json.dumps({"kind": "error", "rung": "replay", "workload": name, "mode": mode,
                              "error": f"{type(e).__name__}: {e}"[:500], "traceback": traceback.format_exc()[-2000:]}),
                  flush=True)
        print(json.dumps({"kind": "timing", "workload": name, "mode": mode, "seconds": time.time() - t}), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
