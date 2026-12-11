# SPDX-License-Identifier: Apache-2.0
"""scatter_add and neighbours on one GPU, against the CPU: native torch or through reflop.

Prints one JSON object: per case, the max abs diff to the CPU result and, for small
outputs, the values. Each case runs three times, so a result that drifts between
runs (state kept across executes) shows.
"""

from __future__ import annotations

import argparse
import json

import torch


def g(seed):
    return torch.Generator().manual_seed(seed)


def cases(dev):
    x = torch.randn(10, 6, generator=g(56)).to(dev)
    i = torch.randint(0, 4, (10, 6), generator=g(59)).to(dev)
    bx = torch.randn(4096, 256, generator=g(1)).to(dev)
    bi = torch.randint(0, 64, (4096, 256), generator=g(2)).to(dev)
    return {
        "zeros_only": lambda: torch.zeros(4, 6, device=dev),
        "scatter_add_inplace": lambda: torch.zeros(4, 6, device=dev).scatter_add_(0, i, x),
        "scatter_add_functional": lambda: torch.scatter_add(torch.zeros(4, 6, device=dev), 0, i, x),
        "scatter_add_uploaded_zeros": lambda: torch.zeros(4, 6).to(dev).scatter_add_(0, i, x),
        "scatter_add_int_valued": lambda: torch.zeros(4, 6, device=dev).scatter_add_(0, i, (x * 4).round()),
        "scatter_reduce_sum": lambda: torch.zeros(4, 6, device=dev).scatter_reduce(0, i, x, "sum"),
        "index_add": lambda: torch.zeros(4, 6, device=dev).index_add_(0, i[:, 0], x),
        "scatter_add_big": lambda: torch.zeros(64, 256, device=dev).scatter_add_(0, bi, bx),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["native", "reflop"])
    p.add_argument("--deterministic", action="store_true")
    a = p.parse_args()
    if a.mode == "native":
        torch.use_deterministic_algorithms(a.deterministic)
        dev = torch.device("cuda")
        info = {"torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
                "cc": torch.cuda.get_device_capability()}
    else:
        import reflop
        dev = reflop.device(allow_local_fallback=False, numerics={"tf32_matmul": False, "tf32_cudnn": False,
                                                                   "deterministic": a.deterministic})
        info = {"reflop": reflop.__version__, "numerics": reflop.numerics(dev)}
    want = {k: f().cpu() for k, f in cases("cpu").items()}
    out = {"info": info, "deterministic": a.deterministic, "cases": {}}
    for k, f in cases(dev).items():
        runs = []
        for _ in range(3):
            try:
                got = f().cpu()
                r = {"diff": (got.double() - want[k].double()).abs().max().item()}
                if got.numel() <= 24:
                    r["values"] = [round(v, 4) for v in got.flatten().tolist()]
            except Exception as e:  # noqa: BLE001
                r = {"error": f"{type(e).__name__}: {e}"[:400]}
            runs.append(r)
        out["cases"][k] = runs
    out["want"] = {k: [round(v, 4) for v in w.flatten().tolist()] for k, w in want.items() if w.numel() <= 24}
    if a.mode == "reflop":
        import reflop
        reflop.close()
    print(json.dumps(out))


if __name__ == "__main__":
    main()
