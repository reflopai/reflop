# Network latency: research plan

How can a Guest keep most of native GPU speed when the Owner's GPU is tens of milliseconds away?

Status: phase 0 (the sync census) is done; see [FINDINGS.md](FINDINGS.md). Nothing else is built.

This plan covers architectural answers only: changes to the protocol, to what a request can express, to where
the training loop's decisions are made, or to the transport. Tuning the current design (faster request paths,
trimmed copies, cheaper checks) is out of scope here. Nothing in this plan is built yet; each idea needs an ADR,
and several need a threat-model review and the user's decision before any code is written.

## 1. What the measurements say

Source: [`benchmark/per-latency`](../../benchmark/per-latency/README.md) (11 workloads, 0-100 ms round trips
added by a delay proxy, 792 cases) and [`benchmark/overhead-breakdown`](../../benchmark/overhead-breakdown/README.md)
(where a step's extra time goes at 5 ms). RTX 5070, reFLOP 0.7.1, batch 32.

**The cost model.** For every workload, mode and read pattern, a training step took

```
T(step) = T_loop + RTT x B
```

where `T_loop` is the step time over loopback and `B` is the number of *blocking* round trips per step: one per
value the Guest reads back (`loss.item()`) and nothing else. The fitted slope was 1.00-1.02 x RTT per read with a
read every step, and 0.91-1.03 with a read every 20 steps. Between reads, steps are fully pipelined: the Guest
never waits for the server on its own, and the link's latency costs nothing.

**Why a read costs a whole round trip.** While the Guest waits for a value, it stops sending work. The server
finishes what it has, then sits idle: the answer takes RTT/2 to reach the Guest, and the next request another
RTT/2 to reach the server. Each read leaves one RTT-long bubble on the GPU. The network problem is therefore
not bandwidth and not the speed of any one request: it is **bubbles**. Every idea in this plan either keeps the
server busy through the bubble, or removes the reason the Guest stops.

**How much it costs today** (`reflop.capture`, data on the server; % of native speed kept):

| Workload (native ms/step) | read every step, 5 ms | every step, 50 ms | every 20 steps, 50 ms | every 100 steps, 50 ms |
|---|---:|---:|---:|---:|
| GPT (5.5) | 45% | 10% | 64% | 86% |
| ResNet-18 (3.6) | 34% | 7% | 53% | 80% |
| LSTM (0.65) | 10% | 1% | 16% | 34% |
| MLP (0.2) | 4% | 0% | 8% | 26% |

A model keeps half its loopback speed when `RTT x B` equals `T_loop`. With a 50 ms round trip and a read every
step, that takes a 50 ms step; most training steps are 0.2-10 ms. So:

- **`B` is the lever.** Halving the round trip halves the loss; cutting `B` from 1 to 1/100 cuts it 100 times.
  A link is as fast as physics allows: no transport change makes 50 ms into 5. Ideas that reduce `B` (or hide
  the bubble) can reach near-loopback speed at any RTT; ideas that shave the RTT cannot.
- **Short steps suffer most.** A 0.2 ms step needs `B` below about 1/250 at 50 ms to keep half its speed.
- **The rest of the loss is not the network.** Over loopback, captured GPT, U-Net and ResNet-18 keep 88-91%;
  LSTM/GRU lose on GPU kernels and eager mode on client recording (the overhead breakdown). Those are separate
  topics; this plan aims for "remote is as fast as loopback".

## 2. Where blocking round trips come from

The Guest stops for a value in four ways:

| Source | Examples | Visible to the user? |
|---|---|---|
| Explicit reads | `loss.item()` for logging, `print(t)`, `.cpu()`, accuracy counters `(pred == y).sum().item()`, `.tolist()` | yes |
| Python control flow on a tensor | `if loss.isnan():`, early stopping, `ReduceLROnPlateau.step(val_loss)`, curriculum switches, an autoregressive loop that stops at EOS | partly |
| Library code that reads quietly | `torch.amp.GradScaler.step` reads `found_inf` with `.item()` every step unless the optimizer handles inf itself (fused Adam does); `clip_grad_norm_(error_if_nonfinite=True)`; schedulers and loggers in training frameworks | no |
| Data-dependent shapes | `torch.nonzero`, boolean-mask indexing, `masked_select`, `unique`: the client must learn a size before it can record the next op (two round trips today) | no |

Plus two that are not per step: session start (TLS, hello, authentication, capabilities, session open, first
uploads: several RTTs) and per-step uploads of input data (bandwidth more than latency, but exposed at every
read).

### Phase 0: count them in real programs

**Status (2026-12-07): done.** Results, and what they change in the order below, are in [FINDINGS.md](FINDINGS.md);
the tracer and the census programs are in [phase0/](phase0/README.md).

Before choosing, measure `B` and its sources in programs people actually run, not the benchmark loop:
Hugging Face `Trainer`, PyTorch Lightning, timm's train script, nanoGPT, torchvision's reference scripts, an AMP
loop with `GradScaler`, an RL loop with a client-side environment, and an autoregressive sampler. This needs a
client-side sync tracer that records, for every blocking wait, the Python stack that caused it and the time
spent. The census decides the order below: if most `B` comes from libraries (GradScaler, loggers), idea R2 and
R4 matter more than R1; if it comes from plain `loss.item()` logging, R1, R4 and R5 do.

## 3. Ideas

Each idea lists what it changes, what it would buy under the cost model, what it costs, and its effect on the
security invariants (I1-I13, `docs/THREAT_MODEL.md`). They are ordered by expected gain per unit of risk, not by
size.

### R1. Multi-step execution: K training steps per request

**Problem.** With `reflop.capture` a step is one request, so a loop that wants every step's loss pays one bubble
per step.

**Idea.** Let one request run a captured step K times. Per-iteration inputs come from a server-side source (a
dataset loader's index stream, or a ring of uploaded batches); per-iteration outputs that the Guest reads are
stacked (K losses come back as one K-vector) or reduced (a running mean). The Guest gets every step's loss at
one round trip per K steps:

```python
step = reflop.capture(train_step)
for chunk in step.run(steps=100, data=ds.loader(batch_size=32, seed=0)):   # one request, 100 steps
    log(chunk.losses)                                                      # 100 values, one round trip
```

**Two ways to express it.**

- *Unrolled*: the client repeats the captured graph K times in one graph. No new IR construct, but the graph,
  its validation and its CUDA graph grow K times.
- *A bounded repeat construct in FlopIR*: `Repeat(body, count <= limit, carried state, per-iteration bindings,
  per-iteration outputs)`. The body is validated once structurally (V1-V5, with peak memory over the carried
  state and the stacked outputs); every per-iteration runtime check (I4 bounds checks, scalar re-checks) still
  runs every iteration, because a per-execute check is never cached.

**Gain.** `B` drops from 1/N to 1/(N x K). GPT reading every step at 50 ms: 10% today; with K = 100,
6.0 + 50/100 = 6.5 ms per step, about 84%. An MLP needs K near 1,000 for the same: K should be chosen from
`RTT / T_loop`, by the client, automatically.

**Costs and risks.**
- A protocol change: a new request kind or IR node, validators, the graph fuzzer and the request-sequence fuzzer
  all extended.
- Quotas and Owner controls are per request today: `execute_wall_ms`, the FLOP quota, pause, kill and
  checkpoints would need per-iteration semantics, so an Owner can still stop a Guest within one iteration.
- Errors: a failure at iteration i must leave a precisely defined state (the committed prefix), and say which
  iteration failed.
- RNG: dropout and sampling must consume the generator exactly as K separate steps would, so results stay
  bit-identical to the one-step loop.
- It needs the user to change their loop, unless R5 does the same transparently.

**Invariants.** I3 (validate before allocating) and I4 (bounds checks before every kernel) must hold per
iteration; a loop construct is the largest validator change in this plan, and needs a threat-model section.

### R2. Server-side control flow: decisions made next to the GPU

**Problem.** Python decides on tensor values: skip an optimizer step on inf, stop early, stop decoding at EOS.
Every decision is a bubble, and some are hidden in libraries (GradScaler reads `found_inf` every AMP step).

**Idea.** A small set of validated control constructs in the IR, so these decisions run on the server:

- `Cond(pred, then_graph, else_graph)`: both branches validated before anything runs, with identical output
  metadata; the predicate is a 0-dim boolean tensor computed on the server.
- `While(pred, body, max_iter)`: bounded by a limit the validator knows, so it always terminates and its quota
  is known.
- Client APIs that record them (`reflop.cond`, `reflop.while_loop`, functional like `torch.cond`), since Python's
  own `if tensor:` cannot be traced, and drop-in replacements for the library code that reads quietly: a
  GradScaler whose skip is a `Cond` (or a masked update), early stopping that ends an R1 bundle on the server,
  a sampler that stops at EOS on the server.

**Gain.** Removes implicit reads entirely. Every AMP step with a non-fused optimizer pays one bubble today, so at
50 ms an AMP loop that logs its loss every 100 steps still has `B = 1` and runs like the read-every-step column
(GPT: 10%); without the GradScaler read it would run like the read-every-100-steps column (GPT: 86%).

**Costs and risks.** The IR stops being a flat DAG: nested subgraphs, validation of both branches, peak memory
as the maximum over branches, cost analysis over a bounded loop. Every fuzzer and the meta/kernel parity tests
need the new constructs. The client needs a functional API and replacements for library code, which must
track upstream PyTorch.

**Invariants.** I3 needs both branches validated before allocation and the loop bound known; I4 checks run for
the branch actually taken, every time. No Guest code runs on the server: constructs are fixed, bodies are
ordinary validated graphs.

**Why a bounded loop is still data, not code.** [`docs/PLAN.md`](../../docs/PLAN.md) §1.6 cites Rice's theorem:
no one can verify an arbitrary program. That holds for Turing-complete languages. A language in which every loop
has a static bound is total: every program halts, and its cost has a computable upper bound. The Linux kernel
accepts untrusted eBPF programs on the same argument: a verifier proves termination and memory safety before the
program runs. R1 and R2 together are a much smaller language than eBPF: no pointers, no arbitrary memory, only
whitelisted tensor operators, no recursion, no function values, no dynamic shapes. Bodies are regions of the
same program and may only refer to regions defined before them, the rule `ValueRef` follows today. A loop
counter value (range `[0, n)`) can index a resident dataset or a permutation; its range fits the value-range
tracking already used for `arange` and max pool indices (ADR-065).

The checks that carry over:

- I3: validation is linear in program size, not in trip count. It runs once, before allocation.
- Cost: FLOP bound = sum over regions of (product of enclosing caps x body cost), in checked arithmetic. Peak
  memory = the largest region's peak, since loop state has fixed shapes.
- I4: index checks run on every iteration.
- Owner controls: pause, kill and revoke are checked between iterations.

A single request can now run for hours, but a Guest can already do that much work by sending requests in a
loop, so the rails and quotas do not change in kind. PLAN §7.2 (no control flow in the IR) and §13.1 must be
amended, which needs an ADR and a protocol capability.

reFLOP has already built special cases of this: the fixed worker loop for a recurrent layer (ADR-077) and the
stack wavefront (ADR-078); bounded on-device decoding is proposed as a third. A general bounded loop is the form
they share, and the alternative to it is to keep adding special cases. Beyond removing bubbles, it removes the
~0.5 ms request floor from tiny steps (GH#106: the worker runs an MLP step in 0.15-0.19 ms, the Guest sees
0.50-0.62 ms, so about 3x of room) and lets a whole loop body be one CUDA graph launch per iteration with no
Python between iterations. It is also what detached jobs ([`research/detached-jobs`](../detached-jobs/PLAN.md))
are built on. (2026-12-09: GH#106 is closed. The ~0.5 ms was mostly the benchmark's own sync, one round trip per 20 steps,
plus the worker's CPU per execute, about 0.2 ms for the MLP, which ADR-117 halved. Measured from a Mac Guest at
a 5.8 ms round trip, 500 steps per sync ran at 0.22 ms per step, the loopback figure.)

### R3. Speculative run-ahead: keep the GPU busy through the bubble

**Problem.** R1 and R2 need users to write their loops differently. Most training loops are perfectly
predictable: the next request will be the same captured program on the next batch.

**Idea.** While the Guest waits for a read, the server keeps working on what the Guest will almost certainly
ask for next.

- *Server run-ahead.* After step N, the worker executes the same captured program on the next batch (known when
  the batch comes from a server-side loader with a known sampler and seed) into a speculative state: new buffers
  for everything the step writes, the committed state left intact. When the Guest's request for step N+1
  arrives and matches the prediction (same program, same bindings, same Python scalars), the speculative state
  is committed and its outputs (the loss) are already there to send; on a mismatch it is discarded. With a
  run-ahead depth of `ceil(RTT / T_loop)` steps the bubble is filled with useful work: GPT at 50 ms needs about
  9 steps, an MLP about 220.
- *Client value speculation.* For reads whose answer is almost always the same (GradScaler's `found_inf` is
  `False` in nearly every step; a NaN check is almost always false), the client continues as if it got the
  predicted value, tagging the following requests as conditional on it; the server rolls them back if the real
  value differs.

**Gain.** Transparent: an unchanged loop that reads every step runs at about `max(T_loop, client time per step)`
as long as predictions hold. This is the only idea here that can make existing code near-loopback-fast at 50 ms.

**Costs and risks.**
- Transactional server state: versioned buffers, commit and rollback, one extra copy of all state a step mutates
  (parameters, optimizer state) during speculation.
- Wasted GPU time on a misprediction, which the Owner pays for: speculation depth must be an Owner setting,
  counted against the Guest's quotas, and suspended while the Owner pauses or another Guest needs the GPU.
- Exact semantics: RNG streams must advance identically whether a step ran speculatively or not; a speculative
  error must not surface unless its step is committed; checkpoints only of committed state; reads of
  speculative values never leave the server before commit.
- It needs the next inputs on the server (datasets); a loop that uploads its batches from the Guest cannot be run
  ahead past the batches already sent.

**Invariants.** No new code on the server: it only re-runs a program the Guest registered, with every check per
execution. The open questions are resource accounting and isolation of uncommitted state (I3's memory bounds
must cover the speculative copy). Needs a threat-model section on speculative work and quotas.

### R4. Deferred values as the normal way to read

**Problem.** `reflop.fetch_async` already lets a loop read without stopping, but only if the user rewrites their
logging. Most reads exist to show or record a number, and none of them needs the number before the next step
is sent.

**Idea.** Make "read later" the default path for observability:

- A remote scalar type that logging and metric sinks accept and resolve in the background: Python `logging`,
  TensorBoard, Weights & Biases, the progress bars of common trainers.
- Server-side metric accumulation: running loss, accuracy counts, confusion matrices kept on the device and read
  once per epoch or per logging interval, in a `reflop.metrics` module that mirrors the common metric APIs.
- The server pushes the values a step's request asked for as soon as they exist, rather than waiting for a fetch
  request, so a deferred value usually arrives before anyone looks at it.
- The sync tracer from phase 0, shipped as a diagnostic: for every blocking read, the line that caused it and
  what it cost, with the non-blocking alternative. **Shipped** as `reflop.trace_syncs()` and
  `REFLOP_TRACE_SYNCS=1` (ADR-115), with the Guest guide's "Round trips" section.

**Gain.** Explicit reads stop being bubbles in code that uses the integrations, without changing its structure.
Together with R1 or R3 it covers the most common loop: log the loss every step.

**Costs and risks.** Mostly client and ecosystem work: integrations that follow third-party libraries, a type that
must behave sensibly when someone does force it (`float(x)` still blocks), and documentation that explains when
a value is exact and when it is late. Low security impact (I9: the client still validates everything it
receives).

### R5. Symbolic shapes for data-dependent operations

**Problem.** `nonzero`, boolean masks and `unique` cost two round trips today because the client must know an
output size before it can record the next operation. Detection, segmentation, masked language modelling and
top-k sampling use them every step.

**Idea.** The client records such outputs with symbolic sizes (unbacked sizes, as in `torch.export`), and keeps
recording; the graph carries size variables that the server computes. The Guest learns a concrete size only
when Python asks for it (`len(idx)`, printing, Python branching on it).

**Gain.** Removes those round trips from steps whose Python does not look at the sizes, which is most of them.

**Costs and risks.** The client's meta inference must handle symbolic sizes through every later operation; the
validator must bound memory with upper bounds (a `nonzero` output has at most `numel` rows) before allocating,
and re-check the real sizes before each kernel; CUDA graphs cannot record shapes that change, so these steps
lose graph replay. A large change to V4 and V5.

**Invariants.** I3 is the hard part: "validate before allocating" with sizes known only as bounds. The bound must
be proven, not estimated.

### R6. Many lanes: latency hidden by concurrency

**Problem.** Some loops cannot avoid a read per step: reinforcement learning with an environment on the Guest
(every action needs the policy's output), interactive sampling.

**Idea.** One Guest process drives several independent lanes (hyperparameter trials, ensemble members, k-fold
splits, vectorized environments), interleaved, so while one lane waits for its read the others keep the server
busy. The client needs a scheduler (async API or cooperative threads that release the GIL while waiting); the
server needs either several sessions sharing the GPU efficiently or one session running several programs on
separate streams.

**Gain.** GPU throughput stays high under latency even when every lane is bound by its own round trips: with L
lanes, the bubble per lane is covered by the other lanes' work once `L x T_loop >= RTT`.

**Costs and risks.** Applies only to workloads with independent parallel work. GPU memory per lane. Fairness and
quotas between lanes and between Guests (the live suite's a14 shows several processes sharing one GPU today).

### R7. A transport built for long, lossy links

**Problem.** The round trip itself cannot shrink, but the transport adds to it in ways that can: session start
takes several round trips (TCP and TLS handshakes, hello, authentication challenge, capabilities, session open);
one TCP stream carries everything, so a large upload delays a small execute behind it (head-of-line blocking);
on a lossy WAN one lost packet stalls every request queued behind it; a laptop that changes networks loses its
connection.

**Idea.** A QUIC transport next to TLS-over-TCP:

- control and bulk on separate streams, so uploads never delay step requests;
- connection setup and session resumption collapsed into one round trip (0-RTT only for requests that change
  nothing: never for executes, uploads or anything with side effects, because 0-RTT data can be replayed);
- loss recovery per stream, and connection migration across network changes;
- upload windows sized to the bandwidth-delay product, with several streams where one TCP flow cannot fill a
  long fat pipe.

**Gain.** Smaller and narrower than R1-R3: faster session start and resume, no stalls behind uploads, much better
behaviour on lossy or mobile links. It does not change `B`.

**Costs and risks.** A second transport in the Go daemon, the Python client and libreflop; UDP through Owner
firewalls and NATs; a security review of the handshake and of replay. The server-key pin and the Guest's
authentication must carry over to QUIC unchanged. ADR-005 chose framed protobuf over TLS to keep the
pre-authentication code small; a QUIC stack is much more code in exactly that place. R1, R2 and detached jobs
also shrink the payoff: a job that does not need the client does not care how good the client's link is. Do
those first.

### R8. Topology: put the Guest's driver near the GPU

**Problem.** Sometimes the Guest's Python simply has to run close to the GPU.

**Idea.**

- *A Guest-owned driver near the Owner.* The Guest runs the reFLOP client on a machine they control close to the
  Owner (a small cloud VM in the same region, a box on the Owner's LAN that the Owner rents out as an ordinary
  machine); the Guest's laptop submits the script and streams logs back (`reflop run --on <driver>`). The round
  trip that matters becomes the driver's.
- *Latency-aware placement.* With several paired Owners or GPUs, choose by measured round trip and expected
  `B`, not just availability.

**Gain.** Every number in this plan improves at once, for any code, with no protocol change.

**Costs and risks.** Operational, not architectural: the Guest needs a machine near the Owner, and their code and
data move there. The driver must be the Guest's: an Owner-provided driver that runs Guest Python is the same as
running Guest code on the Owner, which I1 forbids (see section 4).

### R9. A data plane that never waits on the step plane

**Problem.** Loops that upload inputs every step are bound by bandwidth, and every upload in flight lengthens the
bubble at the next read. Datasets fix this for data that can be pushed ahead of time, but not for data made
on the Guest as training runs (RL rollouts, simulations, data generated or augmented on the Guest).

**Idea.** A streamed input channel: the Guest pushes batches into a bounded ring on the server ahead of use,
steps bind to ring slots instead of uploads, and the client keeps the ring full in the background; plus
server-side augmentation expressed in the existing opset (crop, flip, normalize, noise) so raw data crosses the
link once. It also gives R3 the next inputs it needs for run-ahead when data is not a stored dataset.

**Gain.** Upload time leaves the critical path whenever bandwidth exceeds the data rate the GPU consumes; reads no
longer wait behind uploads.

**Costs and risks.** Memory on the server for the ring (bounded, counted in quotas); ordering and back-pressure
semantics; I6 parsing rules for every streamed buffer.

### R10. Guarded capture: library guards checked next to the GPU

**Moved (2026-12-10)** to its own topic with E8 (a plan per shape): [guarded-capture](../completed/guarded-capture/PLAN.md),
whose baseline ran X2 below ([FINDINGS](../completed/guarded-capture/FINDINGS.md)). This section is kept as written.

**Problem.** Measured on 2026-12-10 (`benchmark/llm-lora`, RTX 5070, throwaway reflopd behind the delay proxy):
every forward of a Hugging Face decoder model reads one value from the device. Without an attention mask it is
`masking_utils.find_packed_sequence_indices` (`if (mask[:, -1] == 0).all():`, on position ids the model built
itself as an `arange`); with one it is `_ignore_causal_mask_sdpa`'s `fast_all(padding_mask)`. Eager steps pay a
round trip per forward, and `reflop.capture` refuses the step, because the step's Python depends on the value.
With the packed check replaced by its answer ("not packed"), Qwen2.5-0.5B LoRA (batch 4 x 512) keeps 68-73 % of
native speed captured at 0 ms and 56 % at 100 ms; eager keeps 25-28 %. The census's other guards (GradScaler's
`found_inf`, `Trainer`'s NaN filter, `torch.distributions` validation) have the same shape: Python control flow
on a value that is almost always the same.

**Idea.** `reflop.capture` records the reads it refuses today, as guards:

1. While it records a step (its eager calls), each read inside the step (`bool(t)`, `t.item()`, a small
   `.tolist()`) is logged with the node that produced it and the value the client gave to Python.
2. If two calls record the same graph and the same read values, the step's segments become one program, and each
   read becomes a guard node `guard(t, value)`. The work after the read was recorded from that value already.
3. A replay is one Execute. The worker evaluates each guard where it stands: a device-to-host read on the Owner
   (microseconds, no network), compared with the recorded value.
4. All guards hold: the execute commits as today. One fails: the worker stops there, commits nothing and answers
   `GUARD_FAILED` with the guard's index. The client runs that call's step function eagerly, which reads the real
   value and takes the real branch, then resends the requests it had pipelined after it.

A replay whose guards hold runs the operations and constants the eager call would have run. A replay whose guard
fails leaves no trace and is redone eagerly. Results equal the eager loop either way.

**Why the objection to value speculation does not apply.** FINDINGS ("What this changes in the plan", point 2)
rejected client value speculation because the Guest's Python runs the predicted branch and cannot be rewound. A
replay does not run the step's Python at all, so a failed guard leaves nothing to rewind: the client still holds
the call's arguments and runs the function as if the call had not been captured. Python outside the step (the
loop, the next batch) has run, but it never saw a value of the failed step, because every read waits for the
earlier executes in order.

**Why native PyTorch has nothing like it.** On a local GPU, checking a value costs the same sync as reading it.
On reFLOP the read is a network round trip and the check is a local sync next to the GPU. This is TorchDynamo's
idea of guards, applied to tensor values; it pays only when the reader is far from the device.

**Gain.** Every stable guard leaves the critical path. `B` drops to the reads the user makes, which can be deferred
(R4, `fetch_async`). The patched benchmark above is the upper bound: a guard that always holds.

**Costs and risks.**

- Pipelining: the client has sent later requests by the time a guard fails. It keeps every request since the last
  confirmed execute (arguments held), the server refuses the session's executes after a failed guard until the
  client acknowledges it, and the client resends them. A session state and a protocol message.
- RNG: the worker uses the process's global generators, and a failed execute does not restore them today. A
  guarded execute saves the generator states before it runs and restores them when a guard fails.
- CUDA graphs: a host read cannot sit inside a CUDA graph, so a guarded step is recorded as segments split at its
  guards. Large steps lose little; small ones lose a launch per segment.
- Guards that flip (padding present or not from batch to batch, GradScaler while the scale calibrates) cost one
  step's GPU work plus a round trip per failure. Capture stops guarding a read after a few failures and warns
  with the line, as `trace_syncs` does. A later stage keeps one program per observed set of values, chosen on the
  server by the guard: R2's `Cond`, derived from traces instead of written by the user.
- Reads whose value never repeats (a float loss, a norm) cannot be guarded; those steps stay eager, as today.
- Memory: a guard can fail only while the step's old state still exists, which reFLOP keeps until commit today
  (rebinds apply at the end; there is no buffer donation). Donation, wanted for full fine-tuning's VRAM
  (PERFORMANCE.md), could then apply only after a step's last guard.
- A new op, `reflop.guard`, validated like any op, with fuzzer and parity coverage.

**Invariants.** No Guest code runs on the server: a guard compares a tensor with a constant. I3: the program and
its peak memory are validated before it runs; a guard adds nothing to the peak. I4: the program's checks run on
every execute, up to the guard that stops it. A wrong recorded value cannot give a wrong result: the guard fails,
or it holds and the replay takes the branch the eager call would have taken.

**Relation to R2 and R3.** R2 needs a functional API or replacements for library code; R10 works on unchanged
library code inside `reflop.capture`. R3's run-ahead stays the answer for reads the user makes every step.

## 4. Out of bounds

**Running the Guest's Python on the Owner** (in a sandboxed interpreter, WebAssembly, or any other form) would
remove every bubble: the whole loop would run next to the GPU. It is excluded by invariant I1 (the server never
runs client-supplied code) and by the project's founding decision that requests can only name whitelisted
operators. It is listed so that it is not proposed by accident. Reconsidering it is the user's decision alone,
and would change what reFLOP is.

The same holds for anything that trusts values or shapes the Guest computed instead of validating them on the
server, and for any 0-RTT request with side effects.

## 5. How to evaluate

- **Harness.** `benchmark/per-latency` (the delay proxy, 0-100 ms) for every idea, before and after; the cost
  model gives the expected number before anything is built, and a result that misses it needs an explanation.
  Where root is available, `tc netem` adds bandwidth limits, jitter and loss (R7 and R9 need them); a real WAN run
  (the Guest on another network) confirms the final numbers.
- **Workloads.** The 11 live-suite workloads, plus the phase-0 programs (AMP with GradScaler, an RL loop, an
  autoregressive sampler, a Lightning or Hugging Face loop), each with the read patterns people use.
- **Metrics.** Retained % of native speed per RTT; `B` per step as counted by the sync tracer; GPU idle time
  per step; extra GPU memory; wasted work (R3); session start time (R7).
- **Correctness.** Results bit-identical to the plain loop (losses, parameters, optimizer state and RNG state
  after N steps), including after errors, pauses, kills and checkpoint recovery mid-bundle or mid-speculation.
- **Security.** New fuzzer coverage for every new construct (graph fuzzer, request-sequence fuzzer,
  meta/kernel parity), new corpus cases, and a threat-model section for each idea that touches I3, I4 or
  resource accounting.
- **Target.** At 50 ms round trip, an unchanged captured loop that logs its loss every step keeps at least 80%
  of its loopback speed for steps of 1 ms or longer (today: 1-10%).

### X1: a server-side loop over a captured step

The cheapest test of R1 and R2's central bet, before any protocol change. Not run yet. Shared rules for spikes
(servers, machines, timing method, correctness, gates) are in [`research/README.md`](../README.md).

**Question.** How much of a small step's time is the request path, and does a loop inside the worker remove it?
Does a loop make the step rate independent of RTT when a value is read every step?

**Hypotheses.**

- H1. For steps under ~0.5 ms in the worker, a loop is at least 2x faster than Guest-side captured steps (GH#106:
  MLP 0.15-0.19 ms in the worker, 0.50-0.62 ms at the Guest).
- H2. A step whose loss is written to a server-side buffer runs at the same rate at 0 and at 100 ms RTT. The same
  step with `.item()` falls as 1 / RTT.
- H3. GPU-paced steps (GPT, ResNet-18, U-Net at batch 128) change by less than 3 %.
- H4. The per-iteration runtime checks and a poll for Owner controls cost under 5 % of the loop's time.

**Build** (`research/network-latency/x1-repeat/`). A worker-only `Repeat(n)` over an already registered captured
step, batches gathered from a resident dataset by the counter. No protocol change: a test harness that drives the
worker from outside and edits nothing under `server/worker/`.

1. `record.py`: run a captured step in-process with its batch gathered from a resident dataset, and save the
   worker's request stream (PR #101's method: `Session.handle` wrapped).
2. `loop.py`: hold the worker's `Session`, and for `n` iterations:
   - take the batch indices from the counter, as a slice of one permutation made at the start with
     `reflop.randperm_seeded`;
   - run the registered program through the executor's plan runner (`Executor.run_plan`) with those bindings;
   - carry each rebound output (parameters, optimizer state) into the next iteration's inputs.

   This does what `n` Execute messages would do, without decoding an envelope, without reflopd's relay and
   without the socket. Every runtime check of the normal path runs on every iteration. A spike never removes a
   check from the path it measures: a number taken without the per-execute checks (I4) says nothing about the
   feature.
3. An observation buffer: one preallocated device tensor; one `index_copy` every `k` iterations; one fetch at the
   end.
4. A stand-in for Owner controls: each iteration performs the check the worker would make for a pending pause or
   kill. Measure its cost.
5. The delay proxy of `benchmark/per-latency` for the RTT variants.

**Variants.**

| Variant | What | Shows |
|---|---|---|
| V0 | Native PyTorch loop on the same GPU (b02's method) | The floor |
| V1 | Guest-side captured steps through a throwaway reflopd on loopback, pipelined, no read | Today |
| V2 | V1 with `.item()` every step | Today's synchronous client |
| V3 | The recorded Execute messages fed to `Session.handle` one by one | V1 - V3 = transport and reflopd |
| V4 | The loop, normal path | V3 - V4 = message handling |
| V5 | The loop, CUDA graph replay per iteration, check pass per iteration | V4 - V5 = kernel launch cost |
| V6 | The loop, `k` iterations in one CUDA graph, `k` = 4 and 16. Only if V5 still shows launch cost | The launch floor |
| V2d, V5d | V2 and V5 behind the delay proxy at 0, 10, 25, 50, 100 ms RTT | H2 |

**Workloads.** b01's models at batch 8, 32 and 128 with resident data. Launch-bound, where a gain is expected:
mlp, autoenc, lora, cnn, attn. Recurrent: lstm, gru with the stack ops. GPU-paced controls: gpt, resnet18, unet.

**Metrics.** ms per step for each variant; the three differences in the table; worker CPU time per step; GPU busy
fraction (one `torch.profiler` run per workload, separate from the timed runs); time in checks per iteration;
time in the control poll; cost of one observation write; steps per second against RTT; peak device memory.

**Checks.**

- Final parameters and every observed loss are bit-identical across V3, V4 and V5, on CPU and on deterministic
  CUDA.
- An out-of-range index injected at iteration `i` is refused at iteration `i` with the normal path's error.
  Iterations before `i` are applied; `i` and later are not. This fixes the failure rule a real `Repeat` would
  have: stop at the first failing iteration, state as of the last good one.

**Gates.**

- G1 (H1): V5 at least 2x faster than V1 for mlp, autoenc and cnn at batch 8.
- G2 (H2): V5d at 100 ms within 5 % of V5d at 0 ms.
- G3 (H3): controls within +-3 % between V1 and V5.
- G4 (H4): checks plus poll under 5 % of V5.

**Reading the result.**

- G1 passes: the floor is in the request path, and a loop removes it.
- V3 ≈ V5 (within 10 %) and both far below V1: the cost is transport and reflopd, not the worker's messages. Fix
  the request path there (GH#106). A loop is then justified by G2 and by detached jobs, not by LAN speed.
- V1 ≈ V5: the floor is elsewhere. Go back to GH#106's per-hop timing.

**Pitfalls.**

- Before ADR-097 (PR #139) CUDA graphs never recorded a program that binds a dataset. Run on a release that has
  it, and record whether V5 captured the dataset-bound step.
- In-process numbers differ from sandboxed ones. Repeat the best variant in a throwaway reflopd before quoting
  it.
- The ring buffer and the permutation use device memory; count them.

**Ends with.** The numbers and decision 1 below put to the user. Read together with the X2 spike of
[`research/retorch`](../retorch/PLAN.md) (section 12.1); the combined reading is in
[`research/README.md`](../README.md).

### X2: how often guards fail, and what they would buy

The test of R10's bet before any protocol change. Run on 2026-12-10 as the baseline of
[guarded-capture](../completed/guarded-capture/FINDINGS.md).

**Question.** Do the guards in real loops hold often enough, and what does checking one next to the GPU cost?

**Part A: stability, client only** (`research/network-latency/x2-guards/`). Extend the sync tracer to log the value
of every read with its source line, and run each program for 1,000 steps: Hugging Face `Trainer` with and without
an attention mask, with dynamic padding and with length-bucketed batches; a plain loop over `benchmark/llm-lora`'s
models; GradScaler with float16 (calibration and growth intervals); the `torch.distributions` RL loop; Lightning.
Per source line: distinct values, failures (a value that differs from the previous step's), and the steps they
fall on.

**Part B: cost of the local check, native only.** `benchmark/llm-lora`'s models with a
`torch.cuda.synchronize()` plus a one-element `.item()` inserted where each guard stands, against the same loop
without it. That is the guard's own cost on the Owner, with nothing about the network.

**Gates.**

- G1: outside GradScaler's calibration, each guard fails at most once in 1,000 steps after the first 10.
- G2: the inserted local reads cost under 3 % of the step for the `benchmark/llm-lora` models.

**Ends with.** Decision 5 below, with the failure counts and the estimated gain at 0-100 ms (from the patched
`benchmark/llm-lora` run, the upper bound).

## 6. Order and decisions

```
Phase 0  sync census + tracer  ──►  decides the order below
            │
            ├─► R4 deferred values (client-side, low risk; useful on its own)
            ├─► R1 multi-step execution ──► R2 control flow (shares the nested-graph validator work)
            │                                   │
            └────────────────────────────────► R3 speculative run-ahead (needs R1's iteration semantics
                                                 and R9's server-side inputs for uploaded data)
            └─► R10 guarded capture (X2 first; independent of R1/R2, reuses capture and the commit at the end
                                     of an execute)
R5, R6, R7, R8, R9: independent; picked by what the census finds
```

Decisions that belong to the user, each with the tradeoff written up first:

1. Whether FlopIR may get nested subgraphs and bounded loops (R1, R2): the largest change to validation since
   the opset, in exchange for removing most blocking round trips. The alternative is to keep adding special cases
   (ADR-077, ADR-078, bounded decoding).
2. Whether the server may run work the Guest has not requested yet (R3), how much (an Owner setting), and who
   pays for mispredicted work.
3. Whether a second transport (R7) is worth its review and maintenance cost.
4. Which of these change the user-facing API (R1, R2, R4) and which must stay transparent.
5. Whether `reflop.capture` may replay steps whose Python read a value (R10): a new op, a session state after a
   failed guard and RNG restore on the worker, in exchange for capturing unchanged Hugging Face models.
