# SPDX-License-Identifier: Apache-2.0
"""Native PyTorch baseline: the same workloads, batch, optimizer and loop as guest.py, on this machine's GPU.

Run with the reflopd runtime's Python (lab.runtime_python()), so it uses the PyTorch build the worker uses:

    <runtime>/python/bin/python3 native.py --workloads mlp,cnn --batch 32 --sync-every 20,1,100

Numerics are set to reflopd's defaults (TF32 off for matmul, on for cuDNN), the ones a session runs with unless
the Guest asks otherwise. Prints one JSON line per case.

--profile adds GPU kernel time per step (torch.profiler, CUDA activity only) in a separate pass: the time the
GPU spends in kernels and copies, without idle gaps.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "live"))
warnings.filterwarnings("ignore", message="Failed to initialize NumPy")

import loop  # noqa: E402
import torch  # noqa: E402
import workloads as wl  # noqa: E402


def gpu_kernel_ms(step, x, y, steps: int = 20) -> float:
    """Mean GPU busy time per step: the sum of CUDA kernel, memcpy and memset durations."""
    from torch.profiler import ProfilerActivity, profile

    for _ in range(3):
        step(x, y)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(steps):
            step(x, y)
        torch.cuda.synchronize()
    return device_busy_us(prof) / steps / 1000


def device_busy_us(prof) -> float:
    """Device time of a profile: kernels, copies and sets (the union of their intervals, so overlap counts once)."""
    iv = []
    for e in prof.events():
        if getattr(e, "device_type", None) is not None and e.device_type == torch.autograd.DeviceType.CUDA:
            tr = e.time_range
            iv.append((tr.start, tr.end))
    iv.sort()
    busy, cur_s, cur_e = 0.0, None, None
    for s, e in iv:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                busy += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        busy += cur_e - cur_s
    return busy


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workloads", default=",".join(wl.ALL))
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--sync-every", default="20,1,100")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--profile", action="store_true", help="also GPU kernel time per step")
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda")
    print(json.dumps({"kind": "env", "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}), flush=True)
    for name in a.workloads.split(","):
        w = wl.WORKLOADS[name]
        model = wl.build(name, 0).to(dev)
        opt = wl.optimizer(model.parameters(), "momentum")
        step = wl.make_step(model, opt, w.loss)
        xc, yc = w.batch(a.batch, 0)
        x, y = xc.to(dev), yc.to(dev)
        for se in map(int, a.sync_every.split(",")):
            r = loop.timed(step, x, y, warmup=a.warmup, steps=a.steps, repeats=a.repeats, sync_every=se)
            print(json.dumps({"kind": "case", "workload": name, "batch": a.batch, "sync_every": se, **r}), flush=True)
        if a.profile:
            print(json.dumps({"kind": "gpu", "workload": name, "batch": a.batch,
                              "gpu_ms_per_step": gpu_kernel_ms(step, x, y)}), flush=True)
        del model, opt, step, x, y
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
