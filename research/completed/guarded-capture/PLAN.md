# Guarded capture: research plan

Can `reflop.capture` cover the steps it refuses today, those whose Python reads a value or whose shapes change
from batch to batch, without giving up the guarantee that a replay gives the eager result?

Status: baseline measured and spike X7 done (2026-12-10), see [FINDINGS.md](FINDINGS.md): gates X7-1 to X7-4 pass.
Decisions 1, 2 and 5-9 taken (section 6). Built in the product as `reflop.gcapture` (2026-12-11, ADR-124): C1 and
C2 with guards anywhere before the first write, random op and client op (decision 6), the pipelined protocol with a
server fence (decisions 5 and 8). Guarded programs run as CUDA graphs split at their guards since 2026-12-11
(decision 9, ADR-125). C3 is not built (open question 3). Topic closed and moved to `research/completed/`.

This topic merges two items that were planned apart: R10 (guarded capture, `research/network-latency/PLAN.md`)
and E8 (a capture cache keyed by shape, `PERFORMANCE.md`, roadmap). They share the client code (`capture.py`), the
worker's program and CUDA graph caches, and the workloads that need them: Hugging Face models trained with
padding.

## 1. The problem

`reflop.capture` replays a step when two calls in a row recorded the same graph with the same constants. Measured
on reFLOP's own LLM study (`benchmark/llm-lora`, RTX 5070, 2026-12-10), a captured step is 1.8-2.5 times as fast
as the same step eager, at every round trip from 0 to 100 ms:

| Qwen2.5, LoRA, batch 4 x 512 | eager ms/step (0 / 100 ms RTT) | captured ms/step | native |
|---|---:|---:|---:|
| 0.5B | 892 / 998 | 348-372 / 449 | 253 |
| 1.5B | 1401 / 1560 | 760-768 / 863 | 629 |

Most of that gap is the client recording every op (20-30 µs each, GH#109), not the network. Capture removes it,
and the network on top of it (`T = T_loop + RTT x B`).

Those captured numbers were taken with one line of transformers patched. Unpatched, capture refuses every Hugging
Face decoder step, because the step reads a value from the device and its Python depends on it (the mask code's
guards; FINDINGS "Where the reads are"). It refuses, or silently never replays, in three more cases this baseline
measured: shapes that change per batch (dynamic padding, multi-scale images), GradScaler with a non-fused
optimizer, and data-dependent shapes (boolean masks).

## 2. What reFLOP does today (code read, 2026-12-10, main `7e5c48a`)

- **One plan per `Captured`** (`capture.py`): a call whose signature (shapes, dtypes, Python values) differs from
  the last drops the plan and records again; a plan needs two equal recordings. A–B–A shapes record every time.
- **A read inside the step** splits its work into several executes. Two such calls in a row with the same
  signature raise `CaptureError`; with a signature that changes most calls, it fires only when two batches in a row
  happen to share a shape (step 17 of 1,000 under dynamic padding in the baseline). Until then the step runs
  eagerly without a warning.
- **The worker** keeps up to `max_graphs_per_session` registered programs (65,536, LRU) but at most 2 CUDA graphs
  per session (`cudagraphs.MAX_GRAPHS`, ADR-076).
- **An execute is not atomic any more** when it donates (ADR-120) or releases an overwritten handle before it
  runs (ADR-123): if it fails after such a write, the handles involved are lost. A guard that can fail needs a
  fence: neither may happen before the step's last guard.
- **RNG**: the worker uses the process's generators; a failed execute does not restore them.

## 3. Candidate design: `reflop.gcapture`

Each part can be built and measured alone. The baseline (FINDINGS) estimates what each buys.

### C1. A plan per signature (E8)

Keep a bounded LRU of plans keyed by the signature, instead of one. Variable shapes then pay two eager calls per
new shape once, not per switch. Shapes are never padded or bucketed for the user (that changes the data); a
helper may pad to buckets only when asked, with the loss masked (`labels=-100`), as tokenizers already do with
`pad_to_multiple_of`.

The worker side follows: more registered programs per session are free (65,536), but the 2-graph CUDA graph
cache would have to grow or be keyed differently for launch-bound programs that alternate shapes.

### C2. Guards (R10)

While a step records, each read inside it is logged with the value the client handed to Python. A plan is made
when two recordings agree on the graph and on every read value; each read becomes a guard node
`reflop.guard(t, expected)`. A replay is one execute: the worker evaluates each guard where it stands (a
device-to-host read on the Owner, no network) and stops, commits nothing and answers `GUARD_FAILED` when one does
not hold. The client then runs that call eagerly, which reads the real value and takes the real branch.

What has to be built (from R10, updated for what shipped since):

- a `reflop.guard` op (opset, validator, fuzzer and parity coverage); a guard compares a tensor with a constant;
- the failure protocol: requests pipelined after a failed execute are refused until the client acknowledges, and
  the client re-sends them (GH#180's area: what a read after a failed execute raises);
- RNG state saved before a guarded execute and restored when a guard fails;
- **a fence for donation and early release**: no in-place write of a stored tensor before the last guard. The
  baseline found every read of the LLM steps in their first 0.8-2.1 % of nodes, with no stored tensor written
  before it, so the fence costs those steps nothing (FINDINGS);
- CUDA graphs: a host read cannot be inside a graph. A guarded program is recorded as segments, or only its part
  after the last guard (the LLM case: the guards come first). Built as segments (ADR-125).

### C3. Variants per signature, chosen next to the GPU

A read whose value alternates between a few values (padding present or not; GradScaler while it calibrates) fails
a single-variant guard each time it flips. Keeping every observed variant and choosing on the server at the guard
(R2's `Cond`, derived from traces rather than written by the user) turns those failures into replays. It is a
nested-graph change to FlopIR, the largest step here; the baseline says whether any measured workload needs it.

### C4. Not guarded: values that never repeat

A float that changes every step (a loss, a norm), a data-dependent count (boolean masking), or an op the server
does not have (run on the client) cannot be guarded: those steps stay eager. Boolean masks belong to E9 (bounded
dynamic outputs); missing ops to the opset.

## 4. Invariants

No Guest code runs on the server: a guard compares a tensor with a constant the client sent, which is data. I3:
a guarded program is validated whole before it runs, guards included; a guard adds no memory. I4: every check runs
on every execute, up to the guard that stops it. I11: an execute stopped by a guard is an error with a code of its
own, never a partial commit. A wrong recorded value cannot give a wrong result: the guard fails, or it holds and the
replay takes the branch the eager call would have taken.

New surface: a session state after a failed guard (refuse until acknowledged), RNG restore, the donation fence.
Each needs corpus cases (`tests/security/corpus/`): a guard on every dtype, NaN, a guard that fails on its first
execute, a failed guard followed by pipelined executes, donation and release before and after a guard.

## 5. Evaluation

Baseline first (done, FINDINGS): coverage of today's capture and of each design part, replayed offline from
per-step keys (`baseline/`), guard stability over 1,000 steps, and the guard's own cost next to the GPU (X2 part
B). Gates, fixed in `research/network-latency/PLAN.md` X2 before this run:

- G1: outside GradScaler's calibration, each guard fails at most once in 1,000 steps after the first 10;
- G2: the inserted local reads cost under 3 % of the step for the `benchmark/llm-lora` models.

Next: spike X7, a prototype of C1 and prefix guards (section 6) in `research/completed/guarded-capture/x7/` that drives the
worker from outside (research/README.md "Rules for spikes"), timed on `benchmark/llm-lora` unpatched against the
patched capture (the upper bound) and eager.

X7 gates, fixed on 2026-12-10 before the runs (`x7/README.md` has the method):

- X7-1 (correctness): on the in-process CPU worker, every step's returned loss and the final parameters under
  gcapture are bit-identical to eager, for every workload of the baseline plus a guard flip (`llm_pad_flip`) and
  LoRA with dropout (`llm_lora_dropout`), 200 steps each. On CUDA (not deterministic between runs) the same runs
  are reported, not gated.
- X7-2 (coverage): at least 95 % of the steps after the first 10 replay for the fixed-shape Hugging Face workloads
  (no mask, LoRA, mask of ones, padded to the maximum, packed, LoRA with dropout), buckets of 32 and multi-scale;
  the control (MLP, `use_cache` on) stays at least 95 %.
- X7-3 (a failing guard): in `llm_pad_flip` every unpadded batch fails its guard, runs eagerly with the eager
  result, and the next batch replays again (at least 90 % of steps after the first 10 replay).
- X7-4 (speed): on `benchmark/llm-lora` in-process on the RTX 5070, transformers unpatched, gcapture is within 5 %
  of `reflop.capture` with the check patched out (the upper bound) and faster than eager, for Qwen2.5-0.5B LoRA,
  0.5B full fine-tuning (batch 2) and 1.5B LoRA.

## 6. Decisions

Taken by the user on 2026-12-10, after the baseline:

1. **API: a separate, opt-in `reflop.gcapture`.** `reflop.capture` keeps its behavior; a bug in the new path
   reaches only those who chose it. Folding it into `reflop.capture` (every Hugging Face step faster without a code
   change) was the alternative.
2. **Spike X7's scope: C1 plus guards in a step's prefix only**: reads that come before any write of a stored
   tensor, evaluated before the rest of the program. Failing such a guard leaves nothing to undo, so X7 needs no
   donation fence and no RNG restore. It covers every Hugging Face case measured. Guards in the middle of a step
   (GradScaler's `found_inf`) were the alternative: more coverage, much more to verify; left for later.

Taken by the user on 2026-12-10, after spike X7:

5. **Failure protocol: pipelined, with a fence on the server.** A failed guard commits nothing and puts the session
   in a refused state: every later execute fails until the client acknowledges. The client runs the failed call
   eagerly and sends the replays it had queued again (a replay does not run Python, so they can be resent). Waiting
   on each guarded replay (one round trip per step over a network) and raising the failure to the user were the
   alternatives.
6. **A guard may sit anywhere before the program's first write of a stored tensor, first random op and first op
   run on the client.** GradScaler's `found_inf` is guarded; a failure wastes the work before it. Capping guards
   to the first part of the program (GradScaler eager) was the alternative.
7. **`.grad` is rebound on each replay**, so a step's kept tensors always show the plan that ran last. Documenting
   the stale `.grad` was the alternative.

Taken by the user on 2026-12-11, while building the product:

8. **What may run behind an unconfirmed guarded replay: only gcapture replays and fresh uploads, and the worker
   says early that the guards held.** Any other device work (recording an op, a read, another step's replay, a
   checkpoint, a seed) first waits until every guarded replay in flight has passed its guards. If one has failed,
   the client acknowledges the fence, runs that call eagerly, and issues the calls queued behind it again, each
   rebuilt from the client's state. Once the last guard holds, the worker sends a `GuardsPassed` frame on the
   execute's stream, so a wait costs the round trip plus the program up to its last guard. Journaling and resending
   every request was the alternative. It is not correct in general: device work recorded after call N reads state
   that the eager rerun of N then changes.
9. **CUDA graphs: a guarded program is never recorded in v1.** A guard reads a device value, so it cannot sit
   inside a graph. Recording segments, or only the part after the last guard, comes next, on a branch from `main`
   once gcapture has merged. Done 2026-12-11 (ADR-125): the guards, and any other check that needs device values,
   are cuts; the program is recorded as the graphs between them. Value ranges keep a sentinel such as
   `ignore_index` apart, so padded labels and offset position ids need no device read. A tiny decoder step went
   from 4.7 to 1.9 ms on the in-process CUDA worker, bit-identical.

Still open:

3. Whether C3 (server-side choice between variants, a nested-graph change) is worth it for the workloads measured.
   The baseline says not yet.
4. The CUDA graph cache size for programs that alternate shapes (C1 on launch-bound programs). With guarded graphs
   a step whose shapes follow its data (`bool_mask`) records and drops a graph most steps: 6.24 ms per step instead
   of 5.68 (ADR-125). Answered for a few shapes by GH#203 (ADR-130): a session keeps 4 graphs, and a three-size CNN
   went from 0.61 to 0.44 ms per step. Steps with dozens of shapes still churn; the admission rules tried there did
   not help.
