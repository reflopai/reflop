# Guarded capture: findings

What has been learned so far, against [PLAN.md](PLAN.md). Newest first.

## Baseline (2026-12-10)

**Question.** Which training steps does `reflop.capture` replay today, why not the others, and how much would each
part of a guarded, shape-keyed capture (PLAN.md C1-C3) add? Do the guards hold (X2 gate G1), and what does a guard
cost next to the GPU (gate G2)?

**Method.** [baseline/](baseline/README.md). 14 workloads, each 1,000 steps eagerly on an in-process CPU worker
(the real client and worker; no network, no GPU), recording each step's key: its argument signature, the executes
it sent (graph hash and constants), and every host read inside it with its source line and value. Each again for
300 steps under `reflop.capture`, recording what it did per call. `simulate.py` replays the keys through the
policies below; its model of today's capture (P0) matches what `reflop.capture` actually did on all 14 workloads
(within the first step). Branch `enhance/spike-guarded-capture` from main `7e5c48a`; torch 2.15.0, transformers
5.27.0, peft 0.22.0. Models are small, randomly initialised versions of Qwen2 (transformers' own model and mask
code); lengths for the padded variants come from a fixed log-normal distribution scaled to 128 tokens.

Policies: **P0** capture as it is (one plan; a read refuses). **P1** guards, one plan (R10's first stage).
**P2** one plan per signature, no guards (E8). **P3** both (`gcapture`: C1 + C2): every key seen twice becomes a
variant of its signature; the client replays the variant that ran last and a guard that fails costs the step.
**P3s** P3 with the variant chosen on the server at the guard (C3). LRU of 8 signatures unless stated. B: the mean
blocking round trips per step the policy leaves (an eager step pays its mid-step reads; a failed guard 1 more).

### Coverage: share of steps replayed (B per step)

| Workload | today (actual) | P1 guards | P2 shapes | P3 gcapture | P3s | Why today refuses |
|---|---:|---:|---:|---:|---:|---|
| MLP (control) | 99 % | 100 % | 100 % | 100 % | 100 % | — |
| Qwen2, `use_cache` on | 99 % | 100 % | 100 % | 100 % | 100 % | — (no guard runs with a cache) |
| Qwen2, no mask (`use_cache` off, as with gradient checkpointing) | **0 %** (B 1) | **100 %** (0) | 0 % | 100 % | 100 % | `find_packed_sequence_indices` |
| same, LoRA | **0 %** (B 1) | **100 %** (0) | 0 % | 100 % | 100 % | same |
| Qwen2, mask of ones | **0 %** (B 1) | **100 %** (0) | 0 % | 100 % | 100 % | `_ignore_causal_mask_sdpa`, one read |
| Qwen2, padded to max length | **0 %** (B 2) | **100 %** (0.01) | 0 % | 100 % | 100 % | `_ignore_causal_mask_sdpa`, two reads |
| Qwen2, packed sequences | **0 %** (B 1) | **100 %** (0) | 0 % | 100 % | 100 % | `find_packed_sequence_indices` |
| Qwen2, padded to multiples of 32 (4 shapes) | **0 %** (B 2) | 10 % (1.81) | 0 % | **99 %** (0.02) | 99 % | both reads and shape switches |
| Qwen2, dynamic padding (100 shapes in 1,000 steps) | **0 %** (B 2) | 0 % | 0 % | 19 % (1.61) | 19 % | both; see below |
| Multi-scale CNN (3 sizes, random per batch) | 9 % | 10 % | **99 %** | 99 % | 99 % | one plan, shapes alternate |
| GradScaler, Adam foreach, float16 | **0 %** (B 1) | 98 % (0.04) | 0 % | 97 % (0.07) | 100 % (0.01) | `found_inf.item()` every step |
| GradScaler, fused Adam, tensor lr | **0 %** (B 1) | 0 % | 0 % | 0 % | 0 % | **a bug**: see below |
| GradScaler, fused Adam, float lr | 99 % | 100 % | 100 % | 100 % | 100 % | — |
| Boolean-mask loss (`out[mask]`) | **0 %** (B 3) | 12 % | 0 % | 9 % | (95 %) | data-dependent count, changes every step |

Today's capture replays only the steps that read nothing and keep one shape. Every Hugging Face decoder step
without a cache is refused, whatever the mask.

**Guards alone (C2) take every fixed-shape Hugging Face variant from 0 % to 100 %.** A plan per signature alone (C1)
does nothing for them, and is what multi-scale training needs. Padding to buckets needs both: 0 % to 99 %.

### Guard stability (gate G1: at most one failure per guard in 1,000 steps after the first 10)

| Read | Workloads | Distinct values in 990 steps | Flips |
|---|---|---:|---:|
| `masking_utils.py:760 find_packed_sequence_indices` | no mask, LoRA, packed | 1 (`True`; `False` when packed) | 0 |
| `masking_utils.py:291 _ignore_causal_mask_sdpa` | mask of ones | 1 (`True`) | 0 |
| `masking_utils.py:291` and `:297` | all padded variants | 1 each (`False`) | 0 |
| `grad_scaler.py:371 _maybe_opt_step` (`found_inf`) | GradScaler | 2 | 32 |
| boolean indexing (`out[mask]`): the count | boolean mask | 24 | 897 |

**G1 passes for every transformers guard: zero failures in 990 steps each.** A padded batch that happened to have no
padding would flip `:291`; with the length distribution here (4 rows, lengths drawn independently) it never
happened, and with dynamic padding it cannot (the longest row sets the length).

GradScaler: `found_inf` was 1 on 16 steps, once per growth interval after calibration (each attempt to grow the
scale overflows float16 once and is skipped). This run used `growth_interval=50`; at PyTorch's default of 2000 that
is one failure per 2,000 steps, inside G1. P1 still replays 98 % of steps here; server-side choice (P3s) 100 %.

The boolean-mask count is not a guard: its value is data. Those steps stay eager under every policy (P3s's 95 % is
an artefact of keeping 25 variants of a value that is really a count); E9 (bounded dynamic outputs) is the answer.

### Where the guards are (`baseline/positions.py`)

| Workload | Nodes before the last read | Stored tensors rewritten before it |
|---|---:|---:|
| Qwen2, no mask | 16 of 757 (2.1 %) | 0 |
| Qwen2, no mask, LoRA | 16 of 884 (1.8 %) | 0 |
| Qwen2, mask of ones | 6 of 747 (0.8 %) | 0 |
| Qwen2, padded to max | 8 of 761 (1.1 %) | 0 |
| Qwen2, packed | 12 of 769 (1.6 %) | 0 |
| GradScaler, foreach | 40 of 58 (69 %) | 0 |
| Boolean mask | 26 of 65 (40 %) | 0 |

The transformers guards all sit in the mask set-up at the start of the forward pass. Two consequences:

- a failed guard wastes about 2 % of the step's work on the server;
- no stored tensor is written before any guard in any workload, so the fence PLAN.md C2 needs (no buffer donation,
  ADR-120, and no early release, ADR-123, before the last guard) costs these steps nothing. The same holds for a
  CUDA graph of the part after the last guard: for the LLM steps that is 98 % of the program.

### Guard cost next to the GPU (X2 part B, gate G2: under 3 % of the step)

`baseline/guardcost.py`: `benchmark/llm-lora/train.py --backend cuda` with transformers' packed-sequence check (a
device-to-host read at the guard's place, the same stall a worker-side guard makes) against the check replaced by
its answer. RTX 5070, idle, bf16, batch 4 x 512 (full fine-tuning batch 2), gradient checkpointing; 3 rounds in
shuffled order, each 5 repeats of 10 steps after 3 warm-up steps, fresh process per run; median (min-max) of the
15 repeats.

| Model | Loss read | Without guard, ms/step | With guard | Cost |
|---|---|---:|---:|---:|
| Qwen2.5-0.5B, full fine-tuning | every 10 steps | 130.1 (129.5-132.5) | 130.2 (129.8-132.6) | +0.08 % |
| Qwen2.5-0.5B, LoRA | every 10 steps | 269.4 (267.9-270.5) | 269.8 (268.6-274.3) | +0.14 % |
| Qwen2.5-1.5B, LoRA | every 10 steps | 672.5 (672.1-673.3) | 672.8 (672.1-673.1) | +0.05 % |
| Qwen2.5-0.5B, LoRA | every step | 269.8 (269.5-274.4) | 271.9 (269.7-274.1) | +0.77 % (ranges overlap) |

**G2 passes with a wide margin.** At the start of the forward pass the GPU has little queued work left from the
previous step's optimizer, so the stall is short. On reFLOP the worker would also cut its CUDA graph at the guard;
these programs are GPU-paced and not recorded as graphs anyway (ADR-076's trial), so that changes nothing here. For
small launch-bound programs a guard in the middle would cost a second graph launch; none was measured.

### Dynamic padding: a plan per shape is not enough

With a batch padded to its own longest row, the signature changes almost every step: 100 distinct lengths in 1,000
steps at a 128-token maximum (the most common one, the maximum, 156 times). Each new shape costs two eager
recordings and a new program to validate and register.

| Plans kept (LRU) | 8 | 32 | 128 | unbounded |
|---|---:|---:|---:|---:|
| P3, two recordings per variant | 19 % | 44 % | 80 % | 80 % |
| P3, one recording per variant | 20 % | 46 % | 90 % | 90 % |

At the real 512-token maximum there are about four times as many lengths. Padding to buckets (the transformers
collators' `pad_to_multiple_of`) gives 4 shapes and 99 %. A program valid for every length (R5, symbolic shapes)
is the only way to cover dynamic padding itself; it is out of scope here. gcapture should say so when it sees it:
today the step runs eagerly with no warning until two batches in a row happen to share a length (step 17 here),
and then raises `CaptureError` about the read, not about the shapes.

### Found on the way

- **`fused=True` with a tensor learning rate runs the optimizer on the client CPU.** `torch.optim.Adam(...,
  fused=True)` with `lr` a tensor calls `aten._fused_adam_.tensor_lr`; reFLOP has no such op, so it falls back to
  the client (`_run_locally`): every parameter, gradient and moment is fetched, the step runs on the Guest's CPU,
  and the results are uploaded again, every step. `reflop.capture` refuses the step. GUEST_GUIDE (capture section)
  recommends `capturable=True` "(or `fused=True`)" together with a tensor learning rate, which leads straight to
  it. `SGD` and `Adagrad(fused=True)` do the same. Filed as
  [GH#190](https://github.com/reflopai/reflop/issues/190).
- **A Hugging Face model trained with `use_cache` left on runs no guard at all**: transformers checks for packed
  sequences only when there is no cache and no mask. Gradient checkpointing turns the cache off, which is why the
  LLM study met the guard. Not a recommendation (the cache costs memory each step), but it explains why some
  Guests see capture work and others do not.

### What this means for the design

1. **C2 (guards) is the part that matters for language models**, and the guards it needs are the easiest kind:
   constant over a whole run, at the start of the step, before any write. A first version could guard only
   reads in a program's prefix: evaluate them first, before any work, and refuse plans whose reads come after a
   write. That covers every transformers case measured, and needs no fence logic beyond "the guard prefix writes
   nothing".
2. **C1 (a plan per signature) is cheap and independent**: it fixes multi-scale and bucketed training. It needs
   the worker's CUDA graph cache (2 per session) to be revisited for launch-bound programs.
3. **C3 (variants chosen on the server) is not needed** by any workload measured except GradScaler with a short
   growth interval, which P1 already replays at 98 %. Do not build it now.
4. **Dynamic padding is out of reach** of any of the three without symbolic shapes: document buckets.
