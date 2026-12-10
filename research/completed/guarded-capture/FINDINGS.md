# Guarded capture: findings

What has been learned so far, against [PLAN.md](PLAN.md). Newest first.

## Spike X7: gcapture prototype (2026-12-10)

**Question.** Does C1 (a plan per signature) plus guards in a step's prefix (decision 2) give the eager result
bit for bit, replay the steps the baseline predicted, recover from a failing guard, and run as fast as capture
with transformers' check patched out? Gates X7-1 to X7-4 (PLAN.md section 5), fixed before the runs.

**Method.** [x7/](x7/README.md). `x7/gcapture.py` subclasses `reflop.capture.Captured` and patches the session
from outside. While a step records, a small host read with no stored-tensor write, no random op and no client-side
op before it does not split the trace. A throwaway graph computes its value and the read becomes a guard. A replay
first runs the guards' ancestor graph P as its own execute and compares the values bit for bit, then sends the
step's graph M as `reflop.capture` does, or runs the call eagerly if a guard differs. Branch
`enhance/spike-guarded-capture` from main `7e5c48a`; torch 2.15.0, transformers 5.27.0, peft 0.22.0.

The emulation costs more than the product would. P is a second execute the client waits for (free in-process,
one round trip over a network), and it computes the guards' ancestors a second time. In the product the guards
would be nodes inside M.

### Gates

| Gate | Result |
|---|---|
| X7-1 correctness: bit-identical to eager on CPU, 15 workloads x 200 steps | **pass**: 200/200 losses and all final parameters, every workload. Reported on CUDA (not gated): also bit-identical, 7 workloads (MLP, no mask, LoRA, the flip, LoRA with dropout, GradScaler foreach, multi-scale) x 200 steps, with the same replay shares and guard failures as on CPU |
| X7-2 coverage: at least 95 % replay after 10 steps | **pass**: 99.5-100 % for the fixed-shape Hugging Face workloads and buckets of 32, 98.9 % multi-scale, 100 % controls |
| X7-3 a failing guard (`llm_pad_flip`) | **pass** after one fix (below): 8 flips, 8 guard failures, each run eagerly with the eager loss, the next batch replays; 96.3 % replayed |
| X7-4 speed (`benchmark/llm-lora`, RTX 5070) | **pass**: gcapture unpatched +0.0 to +0.1 % against patched capture, 1.98-2.86x faster than eager |

### Coverage and guards (CPU, 200 steps, `x7/correctness.py`)

| Workload | today: replayed | gcapture: replayed | guard failures / checks | plans | guard graph P, nodes of M |
|---|---:|---:|---:|---:|---:|
| MLP (control) | 100 % | 100 % | — | 1 | — |
| Qwen2, `use_cache` on (control) | 100 % | 100 % | — | 1 | — |
| Qwen2, no mask | 0 % | **100 %** | 0 / 197 | 1 | 15 of 744 |
| same, LoRA | 0 % | **100 %** | 0 / 197 | 1 | 15 of 871 |
| LoRA with dropout 0.1 | 0 % | **100 %** | 0 / 197 | 1 | 15 of 908 |
| Qwen2, mask of ones | 0 % | **100 %** | 0 / 197 | 1 | 3 of 744 |
| Qwen2, padded to max length | 0 % | **100 %** | 0 / 197 | 1 | 5 of 757 (2 guards) |
| Qwen2, packed sequences | 0 % | **100 %** | 0 / 197 | 1 | 11 of 766 |
| Qwen2, buckets of 32 (4 shapes) | 0 % | **99.5 %** | 0 / 192 | 4 | 5 of 757 |
| Qwen2, padded to max, every 25th batch unpadded | 0 % | **96.3 %** | 8 / 197 | 1 | 5 of 757 |
| Qwen2, dynamic padding | 0 % | 11.1 % | 0 / 21 | 8 (150 evicted) | 5 of 757 |
| Multi-scale CNN | 11.1 % | **98.9 %** | — | 3 | — |
| GradScaler, Adam foreach | 0 % | **99.5 %** | 1 / 197 | 1 | 40 of 58 |
| GradScaler, fused Adam, float lr | 100 % | 100 % | — | 1 | — |
| Boolean-mask loss | 0 % | 11.6 % | 169 / 191 | 1 | 3 of 60 |

Time per step on the CPU worker, ms (eager / capture / gcapture): no mask 38.8 / 39.8 / 9.0, LoRA 41.2 / 42.0 /
10.2, packed 39.1 / 39.4 / 9.6, the flip workload 39.7 / 39.8 / 11.1. "Today" is `reflop.capture` as shipped: it
raises `CaptureError` on the first read and the step then runs eagerly.

What the numbers say:

- **The coverage matches the baseline's P3 prediction workload by workload.** Every Hugging Face step that today's
  capture refuses replays under gcapture, with dropout too: transformers' reads come before the first random op.
- **Dynamic padding stays eager, and gcapture says why.** After the LRU has replaced 8 plans it warns once that
  shapes change too often and names `pad_to_multiple_of`. Boolean masking gets the warning that the graph changes
  every call. Neither raises.
- **The boolean-mask count is a guard that almost always fails.** 169 of 191 checks failed: each costs the guard
  graph (3 nodes here) and then the eager call. The 22 replays are batches whose count happened to equal the last
  one. A product version should stop checking after a few failures in a row for a signature, as the baseline's
  C4 says (a count is data, not a branch).
- **GradScaler's `found_inf` passes the prefix rule.** Decision 2 called it a guard "in the middle", left for
  later, but no stored tensor is written and no random op runs before it (`baseline/positions.py`: 0 writes), so
  the mechanical rule accepts it. It is 40 of 58 nodes into the step, so a failure wastes about 70 % of the step's
  work; it failed once in 197 steps (one overflow) and every loss stayed exact. Whether the product rule should
  also cap where in the step a guard may sit is a question for the user.

### The fix X7-3 needed

The first run of `llm_pad_flip` had 16 guard failures for 8 flips. The rule was "replace the plan when two
recordings agree", and the flip at step 30 agreed with the one at step 5, so the plan switched to the unpadded
variant; the next two padded batches then failed their guard until two padded recordings switched it back. A plan
is now replaced only by recordings on consecutive calls of its signature: a replay in between resets the count.
After the fix each flip costs exactly one eager step.

### Speed (gate X7-4)

`x7/bench.py`: `benchmark/llm-lora/train.py` on the in-process CUDA worker (`REFLOP_LOCAL=cuda`: no network, no
sandbox), RTX 5070 idle, bf16, batch 4 x 512 (full fine-tuning batch 2), gradient checkpointing, attention fixed to
`reflop.sdpa` (`REFLOP_CAPTURE_ATTENTION=op`). Eager and gcapture run transformers unpatched (`--packed-check`);
capture runs with the check patched out, the upper bound. 3 rounds in shuffled order, fresh process per run, 20
warm-up steps, 5 repeats of 10 steps, the loss read every 10 steps; median (min-max) of the 15 repeats, ms per step.

| Model | eager | capture, patched (upper bound) | gcapture, unpatched | gcapture vs capture | vs eager |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B, LoRA | 1027.3 (1000.3-1049.2) | 359.6 (355.7-362.6) | 359.6 (358.5-363.1) | +0.0 % | 2.86x faster |
| Qwen2.5-0.5B, full, batch 2 | 500.9 (497.8-512.2) | 181.7 (180.9-183.6) | 181.8 (180.1-183.2) | +0.1 % | 2.75x faster |
| Qwen2.5-1.5B, LoRA | 1580.2 (1565.2-1594.6) | 797.8 (797.0-804.5) | 798.2 (797.2-799.7) | +0.1 % | 1.98x faster |

Every gcapture run replayed all 67 calls after its 3 recordings, with no guard failure. The guard execute (5-15
nodes, then a wait for one boolean) costs nothing measurable next to a GPU-paced step. Over a network the
emulation would add one round trip per step. The product's guard node would not: it costs one device-to-host read
inside the execute, which the baseline measured at +0.05 to +0.14 % (gate G2).

### Caveats found

- **`p.grad` with several plans.** Tensors a step creates and keeps (`p.grad` under `zero_grad(set_to_none=True)`)
  belong to the plan that recorded them. With more than one plan, `p.grad` between steps can show another plan's
  copy, and each plan keeps its own set alive (memory: one gradient set per plan). Parameters are exact; the
  product has to either document this or rebind `.grad` on each replay.
- **The guard graph in the emulation recomputes the prefix.** For the LLM steps that is 3-15 nodes of 744-908, so
  it costs little, but GradScaler's 40 of 58 nodes are computed twice per replay here.

### What this means for the product

1. The design holds: bit-identical, the coverage predicted, a flip costs one eager step. Building
   `reflop.gcapture` with `reflop.guard` nodes inside the program is the next step.
2. Policy details the product needs that the plan did not have: replace a plan only on consecutive recordings;
   warn on shape churn; back off from a guard that keeps failing.
3. Three questions this raised were put to the user and decided (PLAN.md section 6, decisions 5-7): the failure
   protocol when later executes are already queued, whether a guard may sit anywhere before the first write
   (GradScaler), and `.grad` with several plans.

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
