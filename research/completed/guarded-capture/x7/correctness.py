# SPDX-License-Identifier: Apache-2.0
"""X7 correctness and coverage: each workload eagerly, under reflop.capture and under gcapture, in its own process
on an in-process worker; every step's returned loss and the final parameters must be bit-identical to eager.

    PYTHONPATH=server/worker benchmark/.venv/bin/python research/completed/guarded-capture/x7/correctness.py --steps 200
    ... correctness.py --only llm_pad_flip --steps 100 --device cuda

Writes results/<run>/<workload>.<mode>.pt and prints one line per workload. Exit status 1 if any gcapture run
differs from eager.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(os.path.dirname(HERE), "baseline")

DEFAULT = ("mlp,llm_cache,llm_nomask,llm_nomask_lora,llm_mask_full,llm_pad_max,llm_pad_bucket32,llm_packed,"
           "llm_pad_longest,llm_pad_flip,llm_lora_dropout,amp_foreach,amp_fused_floatlr,bool_mask,multiscale")


def workloads():
    sys.path.insert(0, BASE)
    import torch
    import workloads as w

    W = dict(w.WORKLOADS)

    def pad_flip(dev, n):
        """Padded to the maximum, but every 25th batch has no padding at all: transformers' `padding_mask.all()`
        read flips to True there (a guard failure), and back on the next batch."""
        step, data = w.llm("pad_max")(dev, n)
        for i in range(5, n, 25):
            b = data[i][0]
            b["attention_mask"] = torch.ones_like(b["attention_mask"])
            b["labels"] = b["input_ids"].clone()
        return step, data

    def lora_dropout(dev, n):
        """LoRA with dropout (RNG ops after the guard), as benchmark/llm-lora trains."""
        from peft import LoraConfig, get_peft_model

        m = w._qwen(dev, lora=False)
        m = get_peft_model(m, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.1, task_type="CAUSAL_LM",
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])).to(dev)
        m.train()
        opt = w._opt([p for p in m.parameters() if p.requires_grad], dev)
        return w._lm_step(m, opt), w._fixed(n, 4)

    W["llm_pad_flip"] = pad_flip
    W["llm_lora_dropout"] = lora_dropout
    return W


def one(name: str, mode: str, steps: int, device: str, path: str) -> None:
    import reflop
    import torch
    from torch.utils._pytree import tree_map

    sys.path.insert(0, HERE)
    torch.set_num_threads(4)
    W = workloads()
    dev = reflop.device(local=device)
    reflop.seed(0)
    step, data = W[name](dev, steps)
    wrapped = step
    if mode == "capture":
        wrapped = reflop.capture(step, attention="op")
    elif mode == "gcapture":
        import gcapture

        wrapped = gcapture.gcapture(step)
    move = lambda a: tree_map(lambda t: t.to(dev) if isinstance(t, torch.Tensor) else t, a)  # noqa: E731
    losses, outcomes, errors = [], [], []
    t0 = time.perf_counter()
    for args in data:
        before = getattr(wrapped, "replays", 0)
        try:
            loss = wrapped(*move(args))
        except Exception as e:  # noqa: BLE001 - reflop.capture refuses some steps (CaptureError): record it
            errors.append(f"{type(e).__name__}: {str(e)[:200]}")
            outcomes.append("error")
            losses.append(torch.full((), float("nan")))
            if mode == "capture":
                wrapped = step  # as a Guest would: give up on capture for the rest
            continue
        losses.append(loss.detach().cpu().clone())
        outcomes.append(getattr(wrapped, "last", "") or
                        ("replay" if getattr(wrapped, "replays", 0) > before else "eager"))
    ms = (time.perf_counter() - t0) * 1000 / len(data)
    model_params = None
    # The step closes over its model: find the parameters through the optimizer it closes over.
    cells = [c.cell_contents for c in (step.__closure__ or ())]
    for c in cells:
        if isinstance(c, torch.optim.Optimizer):
            model_params = [p for g in c.param_groups for p in g["params"]]
    params = [p.detach().cpu().clone() for p in model_params] if model_params else []
    info = {"ms": ms, "errors": errors[:3], "n_errors": len(errors)}
    if mode == "gcapture":
        info.update(counts=dict(wrapped.counts), guard_checks=wrapped.guard_checks,
                    guard_failures=wrapped.guard_failures, plans=len(wrapped.plans), evicted=wrapped.evicted)
        guards = [e["plan"]["guards"] for e in wrapped.plans.values() if e["plan"] and "guards" in e["plan"]]
        if guards:
            info["guard_nodes"] = [(g["nodes"], g["of"], len(g["values"])) for g in guards[:3]]
    elif mode == "capture":
        info["replays"] = getattr(wrapped, "replays", 0)
    torch.save({"losses": losses, "params": params, "outcomes": outcomes, "info": info}, path)
    reflop.synchronize()


def _same(a, b) -> bool:
    import torch

    def bits(t):
        return t.detach().reshape(-1).contiguous().view(torch.uint8)
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(bits(a), bits(b))


def compare(out: str, name: str, steps: int, warm: int) -> dict:
    import torch

    r = {m: torch.load(os.path.join(out, f"{name}.{m}.pt")) for m in ("eager", "capture", "gcapture")
         if os.path.exists(os.path.join(out, f"{name}.{m}.pt"))}
    e, g = r["eager"], r.get("gcapture")
    row = {"workload": name}
    for m in ("capture", "gcapture"):
        if m not in r:
            continue
        x = r[m]
        n_ok = sum(1 for a, b in zip(e["losses"], x["losses"]) if _same(a, b))
        p_ok = len(e["params"]) == len(x["params"]) and all(_same(a, b) for a, b in zip(e["params"], x["params"]))
        after = x["outcomes"][warm:]
        row[m] = {"losses_identical": f"{n_ok}/{len(e['losses'])}", "params_identical": p_ok,
                  "replayed_after_warmup": round(100 * sum(o == "replay" for o in after) / max(1, len(after)), 1),
                  "ms": round(x["info"]["ms"], 1)}
        if m == "gcapture":
            row[m].update({k: v for k, v in x["info"].items() if k not in ("ms",)})
        elif x["info"].get("n_errors"):
            row[m]["errors"] = x["info"]["n_errors"]
            row[m]["first_error"] = x["info"]["errors"][0][:120]
    row["eager_ms"] = round(e["info"]["ms"], 1)
    row["ok"] = g is not None and row["gcapture"]["params_identical"] and \
        row["gcapture"]["losses_identical"] == f"{len(e['losses'])}/{len(e['losses'])}"
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--warm", type=int, default=10, help="steps not counted for coverage")
    ap.add_argument("--only", default=DEFAULT)
    ap.add_argument("--modes", default="eager,capture,gcapture")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="")
    ap.add_argument("--child", nargs=3, metavar=("WORKLOAD", "MODE", "PATH"))
    a = ap.parse_args()
    if a.child:
        one(a.child[0], a.child[1], a.steps, a.device, a.child[2])
        return
    out = a.out or os.path.join(HERE, "results", "correct-" + time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out, exist_ok=True)
    bad = 0
    with open(os.path.join(out, "summary.jsonl"), "w") as summary:
        for name in a.only.split(","):
            failed = False
            for mode in a.modes.split(","):
                path = os.path.join(out, f"{name}.{mode}.pt")
                r = subprocess.run([sys.executable, __file__, "--steps", str(a.steps), "--device", a.device,
                                    "--child", name, mode, path], capture_output=True, text=True)
                if r.returncode:
                    failed = True
                    with open(path + ".err", "w") as f:
                        f.write(r.stderr[-20000:])
                    print(f"{name} {mode} FAILED\n{r.stderr[-2000:]}", flush=True)
                elif r.stderr.strip():
                    with open(path + ".stderr", "w") as f:
                        f.write(r.stderr[-20000:])
            if failed:
                bad += 1
                continue
            row = compare(out, name, a.steps, a.warm)
            bad += not row["ok"]
            summary.write(json.dumps(row, default=str) + "\n")
            print(json.dumps(row, default=str), flush=True)
    print(out)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
