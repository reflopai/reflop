# SPDX-License-Identifier: Apache-2.0
"""One LLM fine-tuning run: a Hugging Face causal LM, LoRA (PEFT) or full fine-tuning, on native CUDA or reFLOP.

Prints one JSON line per measurement (run.py collects them):

    {"kind": "load", ...}      loading the model on the client and moving it to the device
    {"kind": "upload", ...}    --upload-probe: the model's weights uploaded once more, per link
    {"kind": "syncs", ...}     reFLOP only: round trips per step (reflop.trace_syncs), and where they come from
    {"kind": "steps", ...}     ms per step for one link (reFLOP) or for the GPU itself (native)
    {"kind": "error", ...}

The loop is what a Guest following the Guest guide writes: synthetic token ids made on the client and uploaded
every step (batch x seq int64, 16 KiB at batch 4 x 512), forward with labels (the model shifts them), backward,
AdamW, `gc.freeze()` once the model and optimizer exist. The loss is read every --read-every steps (default
every step, as a progress bar does), and every timed repeat ends with a read. `--mode capture` wraps the step in
`reflop.capture` and makes AdamW `capturable=True`, as the guide requires; `--mode gcapture` does the same with
`reflop.gcapture`, which takes transformers' packed-sequence check as a guard (use it with --packed-check).

With --backend reflop and --control, each link in --nets is set on delay_proxy.py (lab.set_link) before its
warm-up, so one session, with the model uploaded once, is measured over every link.

    python train.py --backend cuda --model Qwen/Qwen2.5-0.5B --method lora
    python train.py --backend reflop --mode capture --model Qwen/Qwen2.5-0.5B --method lora \\
        --control 7491 --nets 0:1000,5:1000,0:10000
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import time
import traceback
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "per-latency"))
warnings.filterwarnings("ignore", message="Failed to initialize NumPy")

import lab  # noqa: E402
import torch  # noqa: E402

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def out(**kw) -> None:
    print(json.dumps(kw), flush=True)


def parse_nets(spec: str) -> list[tuple[float, float]]:
    """"rtt_ms:mbit,..." -> [(rtt_ms, mbit), ...]"""
    return [(float(r), float(m)) for r, m in (x.split(":") for x in spec.split(",") if x)]


def load_model(a):
    from transformers import AutoModelForCausalLM

    torch.manual_seed(a.seed)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.config.use_cache = False
    if a.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if a.method == "lora":
        from peft import LoraConfig, get_peft_model

        cfg = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=a.lora_dropout,
                         target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)  # LoRA's A is random (seeded above), B is zero: the same on both sides
    model.train()
    return model


def unique_tensors(model) -> list[torch.Tensor]:
    """Parameters and buffers once each (tied embeddings share one tensor)."""
    seen, ts = set(), []
    for t in [*model.parameters(), *model.buffers()]:
        if t.data_ptr() not in seen:
            seen.add(t.data_ptr())
            ts.append(t.detach())
    return ts


def upload_probe(a, base, model, dev, nets) -> None:
    """Upload the model's weights once per link, before the model itself is on the device (the GPU is empty)."""
    import reflop

    ts = unique_tensors(model)
    nbytes = sum(t.numel() * t.element_size() for t in ts)
    for rtt, mbit in nets:
        lab.set_link(a.control, rtt, mbit)
        t0 = time.perf_counter()
        ups = [t.to(dev) for t in ts]
        reflop.synchronize()
        s = time.perf_counter() - t0
        del ups
        reflop.synchronize()  # sends the frees before the next link's uploads
        out(kind="upload", **base, rtt_ms=rtt, mbit=mbit, bytes=nbytes, tensors=len(ts), seconds=round(s, 3),
            mbit_achieved=round(nbytes * 8 / s / 1e6, 1))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["cuda", "reflop"], required=True)
    p.add_argument("--mode", choices=["eager", "capture", "gcapture"], default="eager")
    p.add_argument("--model", required=True, help="a Hugging Face id (from the local cache) or a directory")
    p.add_argument("--method", choices=["lora", "full"], default="lora")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seq", type=int, default=512)
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=None, help="default 1e-4 for LoRA, 1e-5 for full fine-tuning")
    p.add_argument("--warmup", type=int, default=3, help="steps before the timed repeats, at every link")
    p.add_argument("--steps", type=int, default=10, help="steps per timed repeat")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--read-every", type=int, default=1, help="read the loss every N steps")
    p.add_argument("--nets", default="0:0", help="reFLOP: rtt_ms:mbit links to measure, in order")
    p.add_argument("--control", type=int, default=0, help="reFLOP: delay_proxy.py's control port")
    p.add_argument("--upload-probe", action="store_true", help="reFLOP: time the weights' upload per link")
    p.add_argument("--trace-steps", type=int, default=5, help="reFLOP: steps traced for round trips per step")
    p.add_argument("--packed-check", action="store_true",
                   help="keep transformers' packed-sequence check (masking_utils.find_packed_sequence_indices), "
                        "which reads a value from the device every forward; by default it is replaced by 'not packed'")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    base = {"model": a.model, "method": a.method, "backend": a.backend,
            "mode": a.mode if a.backend == "reflop" else "native", "batch": a.batch, "seq": a.seq,
            "grad_ckpt": a.grad_ckpt, "packed_check": a.packed_check}
    if not a.packed_check:
        # The batches here are never packed (one sequence per row, positions 0..seq-1), so "not packed" is the
        # answer the check would give; it only saves the read, which costs a round trip per step on reFLOP and
        # makes reflop.capture refuse the step (PERFORMANCE.md L5). Native gets the same, so both run the same code.
        import transformers.masking_utils as mu

        mu.find_packed_sequence_indices = lambda position_ids: None
    try:
        run(a, base)
    except Exception as e:  # noqa: BLE001 - reported, run.py goes on with the next run
        out(kind="error", **base, error=f"{type(e).__name__}: {str(e)[:2000]}",
            traceback=traceback.format_exc()[-4000:])
        sys.exit(1)


def run(a, base: dict) -> None:
    nets = parse_nets(a.nets) if a.backend == "reflop" else [(None, None)]
    t0 = time.perf_counter()
    model = load_model(a)
    load_s = time.perf_counter() - t0
    n_params = sum(t.numel() for t in model.parameters())
    n_train = sum(t.numel() for t in model.parameters() if t.requires_grad)
    vocab = model.config.vocab_size if hasattr(model.config, "vocab_size") else model.get_input_embeddings().num_embeddings

    if a.backend == "cuda":
        # reflopd's defaults (as ../per-latency/native.py): TF32 off for matmuls; bf16 matmuls do not use it.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
        dev = torch.device("cuda")

        def sync():
            torch.cuda.synchronize()
    else:
        import reflop

        dev = reflop.device(0)
        sync = reflop.synchronize
        if a.control:
            if a.upload_probe:
                upload_probe(a, base, model, dev, nets)
            lab.set_link(a.control, 0, 10000)  # the model's own upload is not what is measured here

    t0 = time.perf_counter()
    model.to(dev)
    sync()
    to_dev_s = time.perf_counter() - t0
    out(kind="load", **base, params=n_params, trainable=n_train, load_s=round(load_s, 2),
        to_device_s=round(to_dev_s, 2))

    params = [t for t in model.parameters() if t.requires_grad]
    lr = a.lr if a.lr is not None else (1e-4 if a.method == "lora" else 1e-5)
    capture = a.backend == "reflop" and a.mode in ("capture", "gcapture")
    if capture:
        opt = torch.optim.AdamW(params, lr=torch.tensor(lr, device=dev), capturable=True)
    else:
        opt = torch.optim.AdamW(params, lr=lr)

    g = torch.Generator().manual_seed(a.seed)
    batches = [torch.randint(0, vocab, (a.batch, a.seq), generator=g) for _ in range(8)]

    def train_step(ids):
        opt.zero_grad(set_to_none=True)
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        opt.step()
        return loss.detach()

    if capture:
        import reflop

        step_fn = (reflop.gcapture if a.mode == "gcapture" else reflop.capture)(train_step)
    else:
        step_fn = train_step
    gc.collect()
    gc.freeze()

    i = [0]
    losses: list[float] = []

    def one(read: bool):
        ids = batches[i[0] % len(batches)].to(dev)
        i[0] += 1
        loss = step_fn(ids)
        if read:
            losses.append(loss.item())
        return loss

    def steps(n: int) -> None:
        loss = None
        for k in range(n):
            loss = one((k + 1) % a.read_every == 0)
        if loss is not None and n % a.read_every != 0:
            losses.append(loss.item())  # every repeat ends with a read

    if a.backend == "cuda":
        torch.cuda.reset_peak_memory_stats()
    traced = False
    for rtt, mbit in nets:
        if a.backend == "reflop" and a.control:
            lab.set_link(a.control, rtt, mbit)
        steps(a.warmup)
        sync()
        if a.backend == "reflop" and not traced and a.trace_steps:
            import reflop

            traced = True
            with reflop.trace_syncs(print_report=False) as tr:
                steps(a.trace_steps)
            top = [[src.round_trips, src.what, (src.where or [""])[0][-200:]] for src in tr.sources
                   if src.round_trips][:5]
            out(kind="syncs", **base, rtt_ms=rtt, mbit=mbit, steps=a.trace_steps,
                round_trips_per_step=round(tr.round_trips / a.trace_steps, 2),
                waits_per_step=round(tr.waits / a.trace_steps, 2), top=top)
        reps = []
        for _ in range(a.repeats):
            t0 = time.perf_counter()
            steps(a.steps)
            reps.append((time.perf_counter() - t0) * 1000 / a.steps)
        ms = statistics.median(reps)
        row = dict(kind="steps", **base, rtt_ms=rtt, mbit=mbit, ms_per_step=round(ms, 2),
                   repeats=[round(r, 2) for r in reps], tokens_per_s=round(a.batch * a.seq / ms * 1000, 1),
                   read_every=a.read_every, loss_first=losses[0] if losses else None,
                   loss_last=losses[-1] if losses else None)
        if a.backend == "cuda":
            row["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
            row["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20)
        if capture:
            row["replays"] = step_fn.replays
        out(**row)
    if a.backend == "reflop":
        import reflop

        reflop.close()


if __name__ == "__main__":
    main()
