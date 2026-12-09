# SPDX-License-Identifier: Apache-2.0
"""Native reference trajectory for a15_reference (GH#19): train one workload from a given initial state on given
batches, on this machine's CUDA or CPU, with a reFLOP session's numerics. It never imports reflop: once reFLOP's
device is registered in a process, a local CUDA backward there fails inside PyTorch (GH#55).

    python reference_train.py <dir>     reads request.json and input.pt from <dir>, writes output.pt
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from live import workloads as wl


def apply_numerics(n: dict):
    torch.backends.cuda.matmul.allow_tf32 = n["tf32_matmul"]
    torch.backends.cudnn.allow_tf32 = n["tf32_cudnn"]
    torch.backends.cudnn.benchmark = n["cudnn_benchmark"]
    torch.use_deterministic_algorithms(n["deterministic"], warn_only=True)


def without_cudnn(model):
    """Run BatchNorm, LSTM and GRU on PyTorch's own CUDA code, as reFLOP's worker does, not cuDNN's. BatchNorm's
    two kernels sum in another order, about 1e-7 apart, and ResNet-18 at batch 8 turns that into 1.9% by the second
    step (GH#19). cuDNN's RNNs use TF32 under the default tf32_cudnn, where reFLOP's worker runs each layer's steps
    itself in float32 (ADR-077); a15's GRU drifted past its tolerance."""
    for mod in model.modules():
        if isinstance(mod, (torch.nn.modules.batchnorm._BatchNorm, torch.nn.RNNBase)):
            def no_cudnn(*args, forward=mod.forward, **kwargs):
                with torch.backends.cudnn.flags(enabled=False):
                    return forward(*args, **kwargs)
            mod.forward = no_cudnn
    return model


def reflop_optimizer(params, kind: str):
    """The optimizer as reFLOP runs it. reFLOP's tensors take PyTorch's multi-tensor (foreach) code when foreach is
    left to PyTorch (ADR-118), as CUDA tensors do; on the CPU, PyTorch picks the single-tensor code instead. The two
    can round differently and leave different .grad behind (foreach SGD with Nesterov adds momentum into it), so
    the reference asks for foreach where the optimizer leaves the choice open."""
    opt = wl.optimizer(params, kind)
    for g in opt.param_groups:
        if g.get("foreach") is None and not g.get("fused"):
            g["foreach"] = True
    return opt


def main():
    d = Path(sys.argv[1])
    req = json.loads((d / "request.json").read_text())
    inp = torch.load(d / "input.pt", weights_only=True)
    dev = torch.device(req["kind"])
    apply_numerics(req["numerics"])
    w = wl.WORKLOADS[req["workload"]]
    model = wl.build(req["workload"], 0)
    model.load_state_dict(inp["state"])
    model = model.to(dev)
    if dev.type == "cuda":
        without_cudnn(model)
    opt = reflop_optimizer(model.parameters(), req["optimizer"])
    step = wl.make_step(model, opt, w.loss)
    losses = [step(x.to(dev), y.to(dev)).item() for x, y in inp["batches"]]
    torch.save({"losses": losses,
                "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "grads": {k: p.grad.detach().cpu() for k, p in model.named_parameters() if p.grad is not None}},
               d / "output.pt")


if __name__ == "__main__":
    main()
