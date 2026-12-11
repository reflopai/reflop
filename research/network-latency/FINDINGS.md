# Network latency: findings

What has been learned so far, against [PLAN.md](PLAN.md). Newest first.

## Phase 0: sync census (2026-12-07)

**Question.** In programs people actually run, how many blocking round trips (B) does a training step pay, and
where do they come from? PLAN.md section 2 said the answer decides the order of R1-R9.

**Method.** A client-side sync tracer ([phase0/synctrace.py](phase0/synctrace.py)) records every place the client
waits for the server, with the Python stack that caused it, and counts *bubbles*: waits after which the server would
sit idle for a round trip. 58 configurations of 10 programs ran on an in-process reFLOP session (the real client and
worker code; no network, no GPU), and 16 of them again against a throwaway reflopd at 0 and 50 ms of added round
trip. Setup, how the tracer counts, and its limits: [phase0/README.md](phase0/README.md). reFLOP at 57ec091 (0.7.1),
PyTorch 2.15.0, transformers 5.26.0, accelerate 1.16.0, Lightning 2.6.6, timm 1.0.31.

### The count predicts the network cost

For every validated case, the time per step grew by B x RTT, where B is the number of bubbles the tracer counted
in-process. The tracer counted the same B over TLS as in-process in every case.

Round trip added by the delay proxy: 50 ms; `slope` = (ms per unit at 50 ms - at 0) / 50 ms, the measured B.
GPU session on an RTX 5070, reflopd built from 57ec091 ([phase0/results/validate.md](phase0/results/validate.md)).

| Case | B in-process | B over TLS | ms/unit at 0 | ms/unit at RTT | slope (measured B) |
|---|---:|---:|---:|---:|---:|
| basic:capture_read_every_step | 1 | 1 | 0.5 | 51.2 | 1.01 |
| basic:capture_read_every_20 | 0.05 | 0.05 | 0.4 | 2.9 | 0.05 |
| basic:capture_fetch_async | 0 | 0 | 0.5 | 25.6 | 0.50 |
| library_probe:gradscaler_sgd | 1 | 1 | 3.7 | 54.4 | 1.01 |
| library_probe:nan_guard_isnan_or_isinf | 2 | 2 | 2.7 | 104.6 | 2.04 |
| shapes:bool_mask_index | 3 | 3 | 3.8 | 156.0 | 3.04 |
| shapes:unique | 1 | 1 | 2.9 | 53.7 | 1.02 |
| torchvision_ref:fp32 | 3 | 3 | 7.6 | 159.5 | 3.04 |
| nanogpt_loop:bf16_log1 | 1 | 1 | 50.8 | 100.5 | 0.99 |
| hf_trainer:defaults | 3.2 | 3.2 | 23.2 | 186.9 | 3.27 |
| hf_trainer:nan_filter_off | 1.2 | 1.2 | 25.5 | 86.6 | 1.22 |
| lightning_fit:log_prog_bar | 2 | 2 | 5.5 | 107.3 | 2.04 |
| lightning_fit:log_defaults | 0 | 0 | 3.7 | 3.3 | -0.01 |
| hf_generate:hf_greedy | 3.17 | 3.17 | 6.8 | 167.7 | 3.22 |
| rl_reinforce:sample_on_server | 5 | 5 | 6.1 | 260.9 | 5.09 |
| rl_reinforce:sample_on_server_no_validate | 1 | 1 | 4.7 | 55.3 | 1.01 |

The one case that does not follow B is `fetch_async`, as expected: its waits are deferred reads, which the tracer
reports separately. Looking at the value one step after starting the read still cost half a round trip per step at
50 ms, because the value had not arrived yet. A deferred read hides the latency only if it is looked at
`RTT / T_step` steps later or more.

### B per step in real programs

Default or common configurations; the full table with every variant is in
[phase0/results/census.md](phase0/results/census.md). "Retained at 50 ms" applies the cost model to a 6 ms step
(the size of the live suite's GPT): `6 / (6 + 50 x B)`, as a share of loopback speed.

| Program (configuration) | B | Where the bubbles come from | Retained at 50 ms, 6 ms step |
|---|---:|---|---:|
| Hugging Face `Trainer`, defaults | 3.2 per step | 2 per micro-batch: `logging_nan_inf_filter` (`torch.isnan(loss) or torch.isinf(loss)`, two reads); 1 per forward: a guard inside the model's mask code (`find_packed_sequence_indices`, or `_ignore_causal_mask_sdpa` when batches carry an attention mask); 0.2: loss and grad norm at `logging_steps=10` | 4% |
| `Trainer`, `gradient_accumulation_steps=4` | 11.8 per step | the same, per micro-batch | 1% |
| `Trainer`, `logging_nan_inf_filter=False` | 1.2 per step | the model guard; logging | 9% |
| Hugging Face `generate` | 3.2 per token | stopping criteria (`unfinished_sequences.max() == 0`); the model's mask guard; a padding-warning guard (`pad_token_id in input_ids[:, [-1, 0]]`) | n/a |
| Lightning `Trainer.fit`, defaults (logger every 50 steps, progress bar) | 0.02 per step | the logger, once per 50 steps (none in the 40 counted steps) | 86% |
| Lightning, `self.log(..., prog_bar=True)` | 2 per step | the logger connector and the progress bar each convert the logged tensor to a float every step | 6% |
| torchvision classification reference | 3 per step | `loss.item()`, `acc1.item()`, `acc5.item()` into the metric logger | 4% |
| same, `--amp --clip-grad-norm` | 4 per step | + `GradScaler.step` | 3% |
| timm `train.py` pattern | 1 per step | `AverageMeter.update(loss.item())` | 11% |
| same, `--amp` | 2 per step | + `GradScaler.step` (timm's `NativeScaler`) | 6% |
| nanoGPT `train.py` pattern, bfloat16 | 0.1 per iteration | `loss.item()` at `log_interval=10`; plus `2 x eval_iters` reads per evaluation | 55% |
| same, float16 | 1.1 per iteration | + `GradScaler.step` | 10% |
| REINFORCE, environment on the Guest | 5 per env step | 4: `torch.distributions` argument validation (`Categorical(logits=...)` and `log_prob`); 1: the action | n/a |
| same, `validate_args=False` | 1 per env step | the action | n/a |
| hand-written sampler (nanoGPT `generate`) | 0 per token | none: no stop condition | n/a |
| same, EOS check per token | 1 per token | `if (next == eos).all(): break` | n/a |

### Where the bubbles come from

Grouping every bubble in the table above by its source:

1. **Guards in library code** are the largest share wherever they occur: Python control flow on a value that is
   almost always the same. Six call sites cover every one seen:

   | Call site | Cost | Who pays it |
   |---|---|---|
   | `torch.amp.GradScaler._maybe_opt_step`: `sum(v.item() for v in found_inf_per_device)` (grad_scaler.py:371) | 1 per step | every AMP loop with float16 and a non-fused optimizer; **0** with a fused optimizer (`AdamW(fused=True)`), measured, because reFLOP's fused kernels already take `found_inf` on the server |
   | transformers `Trainer`: `logging_nan_inf_filter` | 2 per micro-batch | every `Trainer` run, by default |
   | transformers mask preparation (`find_packed_sequence_indices`, `_ignore_causal_mask_sdpa`) | 1 per forward | every model that builds a causal mask, training and generation |
   | transformers `warn_if_padding_and_no_attention_mask` | 1 per forward without an attention mask | generation |
   | transformers stopping criteria | 1 per token | generation |
   | `torch.distributions` argument and sample validation (`_all_true_or_runtime_assert`) | 2 per check: `torch._is_all_true` waits, then `bool()` fetches again (1 since ADR-115: `_is_all_true` runs on the server as `all`) | every distribution built on a reFLOP tensor, by default (`validate_args` defaults to `__debug__`) |

2. **Explicit per-step reads for logging and metrics** (`loss.item()`, accuracy counters into an average meter):
   the whole of B in script-style loops (torchvision 3, timm 1), and the Lightning progress bar.

3. **Reads the program needs to continue**: the action in an RL loop (1 per environment step), a stop condition in a
   sampler (1 per token). These cannot be removed without moving the decision next to the GPU (R2) or hiding the
   wait behind other work (R6).

4. **Data-dependent shapes** did not occur in any of the library programs as configured. Where code uses them they
   are expensive: boolean-mask indexing (`logits[mask]`, the usual masked-LM loss) costs 3 per step: one per
   indexing in the forward pass and one more in the backward pass (the `index_put` that reverses it counts the mask
   again). `nonzero` and `masked_select` cost 1 each. `torch.unique` costs 1 but runs on the Guest (not in the
   opset: the input is fetched and the outputs uploaded). Since ADR-129 it runs on the server from 16384 elements
   up, still at 1. Rewrites without a data-dependent shape cost 0:
   `ignore_index` instead of a boolean mask, `torch.where` weights instead of selection.

Learning-rate schedulers (OneCycleLR, CosineAnnealingWarmRestarts, LambdaLR, timm's cosine scheduler),
`clip_grad_norm_` and `clip_grad_value_` with defaults, Adam, AdamW (default, foreach and fused), and moving
DataLoader batches to the device cost nothing. `ReduceLROnPlateau.step(loss)` costs 1 per call (normally once per
epoch); `clip_grad_norm_(error_if_nonfinite=True)` costs 1 per step.

### What this changes in the plan

**1. A handful of guards decide most of B, and most of them need no architectural change.** Removing the guards
alone takes `Trainer` from 3.2 to 0.2 per step (4% to 38% retained at 50 ms with a 6 ms step), AMP loops from
`n + 1` to `n`, and the RL loop from 5 to 1. Each guard has a fix that is local, not a protocol change:

- GradScaler with a non-fused optimizer: the skip could be made on the server, as it already is for fused
  optimizers (for example, by having reFLOP's optimizer path take `found_inf` for the non-fused optimizers too).
  Whether reFLOP may change which implementation runs, or only document `fused=True`, is the user's decision.
- `torch.distributions` validation: `torch._is_all_true` followed by `bool()` takes two round trips where one would
  do. Users can turn validation off.
- `Trainer`'s NaN filter: `logging_nan_inf_filter=False` takes it to 0; it could also be computed with `torch.where`
  instead of Python `or`, which reFLOP cannot change in transformers but could document or shim.
- The transformers mask guards are skipped when transformers thinks it is tracing (`is_tracing`: dynamo, jit, FX
  proxies, fake tensors, stream capture). There is no supported way for reFLOP to opt in; this needs a
  conversation upstream or a reFLOP shim, and is the user's decision.
- Lightning's `prog_bar=True` reads the same logged value twice per step; a client that remembered a value it
  already read (while the tensor's version is unchanged) would halve it.

By research/README.md's rule these are small, local optimizations: they belong in PERFORMANCE.md and GitHub issues,
not here. They are listed because they change the expected value of the ideas below.

**2. Value speculation (R3's second half) does not fit the guards it was meant for.** A guard decides which
operations the Guest records next: GradScaler records `optimizer.step()` or not; `Trainer`'s filter records one of
two additions. If the Guest continues on a predicted value and the prediction is wrong, the server can discard its
work, but the Guest's Python has already run the wrong branch and cannot be rewound. GradScaler's guard is also not
rare: with float16, `found_inf` is true during the first steps (while the scale calibrates) and again after every
growth interval. The guards should instead become server-side selections (`torch.where`, or the masked update the
fused optimizers already do), which is R2's drop-in-replacement path without its IR change. Server run-ahead
(R3's first half) is unaffected.

(2026-12-10: this holds for eager steps. Under `reflop.capture` a replay does not run the step's Python, so a
wrong guess can be discarded on the server and the step redone eagerly: R10 in PLAN.md.)

**3. The order.** With the guards gone, framework-driven training (Lightning, `Trainer`) is left with logging reads
at its logging interval, the "every 20/100 steps" columns of PLAN.md section 1 (GPT: 64-86% at 50 ms). What is left
after that splits in two:

- **Script-style loops that read every step** (torchvision and timm references: 1-3 explicit `.item()` per step).
  R4 cannot remove these without a code change, because `.item()` must return a number; deferred values help only
  code that is rewritten to use them, and the rewrite must look at each value `RTT / T_step` steps later (measured
  above). Unchanged, only R1 (several steps per request, which also needs a code change) or R3's server run-ahead
  with the read value pushed to the Guest before it asks can help. R3 run-ahead is therefore the idea that serves
  the most unchanged code.
- **Loops that need every value to continue** (RL actions, sampler stop conditions). R2 (a stop condition on the
  server) covers samplers; the RL case needs R6 (many lanes) or R8 (a driver near the GPU).

Data-dependent shapes (R5) were absent from the library programs; it moves down the order.

The sync tracer is useful on its own as a diagnostic (R4's `reflop doctor --syncs` idea): in every program it named
the exact line and library call behind each round trip, and every fix above came from reading its output.

### Compatibility gaps found on the way

Not network findings, but they stopped real programs on a reFLOP device. The census worked around them as noted in
the program files. Status (2026-12-08): GH PR #156 fixed the first, third and fourth (ADR-108); the second is now a
clear `ReflopError`, by the user's choice, because PyTorch 2.15 lets only C++ backends provide device generators.

- `torch.inference_mode()` around reFLOP ops fails: `RuntimeError: Cannot set version_counter for inference tensor`
  (torchvision's `accuracy()`; the census used `torch.no_grad()`).
- `torch.Generator(device=<reflop device>)` raises `NotImplementedError` (PrivateUse1HooksInterface not registered;
  timm's `ModelEmaV3`, the default EMA in timm's `train.py`; the census used `ModelEmaV2`).
- `torch.accelerator.empty_cache()` raises an internal assert: "Allocator for reflop is not a DeviceAllocator"
  (accelerate calls it when `Trainer.train()` starts; the census stubbed it out).
- transformers' `DynamicCache` concatenates onto an empty tensor along `dim=-2`, which the server's validation of
  `aten.cat` rejects (`INVALID_GRAPH/V3_SCHEMA ... dim=-2 is out of range`), so `generate` with the KV cache fails;
  the census used `use_cache=False`.
- Running `Trainer` or Lightning on a reFLOP device needs workarounds (device properties redirected; a minimal
  Lightning `Accelerator`). See `phase0/programs/hf_trainer.py` and `lightning_fit.py`.

### Not measured

Session start, upload-bound loops and flow control (the in-process count cannot see a send that blocks), evaluation
loops beyond nanoGPT's `estimate_loss`, multi-process data loading, and the real scripts of torchvision, timm and
nanoGPT (the census reproduces their per-step calls). A real-WAN run was not done; the delay proxy adds a fixed
round trip with no jitter or loss.
