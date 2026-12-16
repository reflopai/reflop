# research/

Design studies for large architectural changes to reFLOP: changes to what the protocol can express, where work
runs, how the client and the server divide a training step, or how they talk. Each one would take weeks, touch
several components, and need new ADRs, and some would need a threat-model review.

Small, local optimizations (a faster code path, a cached value, a trimmed copy) do not belong here. A topic
belongs here when its answer could change reFLOP's shape: if it succeeds, the design documents
(`docs/PLAN.md`, `docs/DECISIONS.md`, `docs/THREAT_MODEL.md`) change with it.

## Topics

| Directory | Question | Status |
|---|---|---|
| [network-latency/](network-latency/PLAN.md) | How can a Guest keep most of native speed when the GPU is tens of milliseconds away? | Plan written; nothing built |
| [retorch/](retorch/PLAN.md) | Would a PyTorch-compatible client without PyTorch underneath make remote compute faster, and by how much? | Plan written; nothing built (X2 spike planned) |
| [native-library/](native-library/PLAN.md) | Should reFLOP get a second, PyTorch-free frontend designed for a remote GPU, and later a server without PyTorch? Should the server run kernels beyond PyTorch's (signed kernel packs)? | Plan written (X4 and X5 spikes planned); a native worker was studied in 2026-11 and its cheap steps shipped |
| [server-autodiff/](server-autodiff/PLAN.md) | Can the worker derive the backward pass from a validated forward graph, and fit programs to the GPU's memory? | Plan written (X3 spike planned); needs a decision on I4 |
| [detached-jobs/](detached-jobs/PLAN.md) | Can work continue with no client connected, and be observed, probed, rewound and branched later? | Plan written; needs bounded programs |
| [content-addressing/](content-addressing/PLAN.md) | What changes if every result and every hosted file gets an identity computed from how it was made? | Plan written; nothing built |
| [multi-owner/](multi-owner/PLAN.md) | Can jobs move from Owner to Owner directly, and can several Owners train one model? | Plan written; scope decision (PLAN N3) first |
| [multi-gpu/](multi-gpu/PLAN.md) | Can a Guest spread a model that does not fit one GPU over all their paired GPUs with one call, and move tensors between GPUs of one machine without the network? | Plan written (X6 spike planned); direction chosen by the user (fitting, not speed) |
| [older-pytorch/](older-pytorch/PLAN.md) | Can the client run on PyTorch 2.6–2.9, which cannot register a Python device backend, by loading a small C++ guard library? | Plan written (X8 spike planned); the user wants 2.6 if feasible |
| [wasm-tier/](wasm-tier/PLAN.md) | Should a sandboxed WebAssembly tier run the non-tensor parts of a bounded program? | Placeholder; changes I1, the user's decision alone |

### Completed

A topic whose plan has been built, or answered for good, moves to `research/completed/<topic>/` with its plan,
prototypes and findings as they were. Its open questions stay in its `PLAN.md`.

| Directory | Question | Outcome |
|---|---|---|
| [completed/guarded-capture/](completed/guarded-capture/PLAN.md) | Can `reflop.capture` replay steps whose Python reads a value or whose shapes change, with guards checked next to the GPU and a plan per shape? | Spike X7 passed all four gates. Built as `reflop.gcapture` (ADR-124) and CUDA graphs split at guards (ADR-125), 0.8.0. C3 not built |

## How a topic is organized

```
research/<topic>/
  PLAN.md          the problem, measured; the candidate designs; how to evaluate them; what to decide
  <idea>/          one directory per idea that gets prototyped: NOTES.md, prototype code, results
  FINDINGS.md      what was learned, once there is something to report
```

When a topic is done, `git mv research/<topic> research/completed/<topic>`, fix the relative links and paths in
its files, and move its row to "Completed" above.

- **Start from measurements.** A plan states the problem with numbers from this repository (the live suite in
  `benchmark/`, the studies in `benchmark/per-latency` and `benchmark/overhead-breakdown`), and each idea
  estimates what it would buy using the same model.
- **Prototypes stay here.** Code in `research/` is not shipped: it is not imported by `client/` or `server/` and
  CI only lints it. An idea that proves out moves into the product through the normal path: an ADR in
  `docs/DECISIONS.md`, a branch, tests, and the threat-model update if it needs one.
- **Record rejected ideas** in their `PLAN.md` or `FINDINGS.md`, with the reason and the date, so they are not
  proposed again without a new argument.

## Rules that still apply

Research does not suspend the project's rules (`docs/PLAN.md` §0 and §3, `docs/THREAT_MODEL.md`):

- The security invariants I1-I13 hold for every design here. A design that needs one weakened is written up
  as such, and goes no further until the user decides. Never assume it.
- Every idea lists its cost in security, correctness and complexity next to what it gains. Where that tradeoff
  is medium or large, the user decides before anything is built.
- Prototypes that run on the GPU follow the same care as benchmarks: check that the GPU is free, run against a
  throwaway reflopd, never against the Owner's live daemon.

## The direction: grow the unit of work

Remote PyTorch, reFLOP included, keeps the Guest's Python process inside the compute loop: the laptop decides
every step, so its interpreter, its network link and its lid set the pace. Most topics here move the unit of
work the client hands over one level up. Each level removes one coupling between the client and the GPU.

| Level | Unit the client sends | Client is needed | Status |
|---|---|---|---|
| 0 | One op | For every op | Eager mode |
| 1 | One step | For every step | `reflop.capture`, CUDA graphs |
| 2 | A window of steps | For every window | `reflop.fetch_async` (ADR-099) for reads; multi-step execution proposed ([network-latency](network-latency/PLAN.md) R1) |
| 3 | A bounded program: an epoch, a generation loop, a sampler | To start it and to read results | [network-latency](network-latency/PLAN.md) R1, R2 |
| 4 | A job: a program that checkpoints, survives a disconnect, can move | To submit and collect | [detached-jobs](detached-jobs/PLAN.md), [multi-owner](multi-owner/PLAN.md) |
| 5 | A fleet: many jobs on many Owners | To plan and collect | [multi-owner](multi-owner/PLAN.md), fan-out (GH#165) |

Levels 0-2 remove Python and message overhead. Level 3 removes the network from the loop. Level 4 removes the
client's uptime. Level 5 removes the single GPU.

reFLOP can do this safely where a CUDA-forwarding shim cannot, because its wire format is a validated
description of math, not code. What it has that a shim does not, and what the topics build on:

1. **Computation is data.** A request names operators from a closed whitelist by integer id. The server validates
   the whole graph before it allocates device memory (I1-I3).
2. **Cost is known before running.** Shapes are static, so the worker estimates FLOPs and peak memory in stage V5
   (`cost.py`). A shim that forwards CUDA calls learns the cost only by running.
3. **The server sees whole steps.** A captured step is one graph. That is what made CUDA graph replay (ADR-076)
   and one node per recurrent stack (ADR-077, ADR-078) possible.
4. **Graphs have identity.** The server computes a SHA-256 over the canonical encoding itself (ADR-001). Equal
   graphs are equal everywhere.
5. **State lives on the server under client-chosen handles.** The client can refer to results that do not exist
   yet, so requests pipeline.
6. **State is portable.** A checkpoint is plain safetensors plus the RNG state (ADR-028, ADR-029, ADR-061). A new
   Guest process can resume it (ADR-075). Nothing in it is tied to a process image or a driver.
7. **Any prefix of a graph is a valid graph.** Nodes only point backward, so cutting a graph after node `k`
   leaves a graph the server accepts. Audits that locate a faulty node by bisection use this.
8. **A frontend without PyTorch already exists.** `libreflop` builds FlopIR from C with no PyTorch on the client
   ([`clib/README.md`](../clib/README.md)).
9. **Data is resident.** TensorPacks are uploaded once and bound by reference (PLAN §10).

Where remote compute is stuck today (written against 0.6.1; the numbers are reFLOP's own):

| Limit | Evidence | Topic |
|---|---|---|
| The client paces every step | A request floor of ~0.5 ms per captured step: the worker runs an MLP step in 0.15-0.19 ms, the Guest sees 0.50-0.62 ms (GH#106). Closed 2026-12-09: mostly the benchmark's sync every 20 steps plus the worker's CPU per execute, which ADR-117 halved for the MLP | network-latency, X1 |
| A host read costs a round trip | `.item()` every step waits one RTT. At 20 ms RTT a 1 ms step that reads its loss runs at about 5 % of native | network-latency |
| Eager recording is slow | 20-30 µs per op on the client (ADR-002, GH#109) | retorch, native-library |
| Capture is fragile | Two eager runs to verify, no host reads, no drifting Python scalars, fixed shapes (`capture.py`) | native-library |
| Data-dependent control flow lives on the client | PLAN §7.2 forbids control flow in the IR. Generation, early stopping and sampling loops pay a round trip per decision | network-latency R2 |
| One Guest process, one Owner, one GPU | PLAN N3. No migration: a paused or killed Owner stops the job. A model must fit one GPU: Qwen2.5-3B LoRA at batch 4 does not fit 12 GB | multi-owner, multi-gpu |
| The laptop must stay awake and online | A session waits `session.ttl` (30 min) for its client, but makes no progress alone | detached-jobs |
| Uploads run at link speed | reFLOP matches plain ssh; the link is the limit (GH#108) | content-addressing |
| The Guest must trust the Owner's results and with its data | Results are trusted by design (PLAN §12; `reflop verify` is a diagnostic). N1: the server sees plaintext | Audited results (GH#166); confidentiality rejected below |
| Recurrent layers are slow on the GPU | cuDNN's RNN is banned (ADR-051), so the worker runs a cell kernel per timestep: a captured LSTM step keeps the GPU busy 1.52 ms against 0.60 ms native, GRU 1.56 against 0.33 | native-library section 13 |
| PyTorch on both ends | `torch>=2.10` on the client; a pinned PyTorch in the worker; 592 operators to validate; worker start 1.36 s; a Python loop per node | native-library |

Pipelining already hides the RTT for captured steps that read nothing. The topics target what pipelining cannot
hide.

## Which spikes come first

| Spike | Topic | GPU needed | Size | Depends on | Decides |
|---|---|---|---|---|---|
| X2 | [retorch](retorch/PLAN.md) section 12.1 | Only for M5, M6 | Medium | — | A recorder without PyTorch (native-library N1); the reTorch facade |
| X4 | [native-library](native-library/PLAN.md) section 9 | Only for step 5 | Small | — | A JAX frontend (option C) |
| X1 | [network-latency](network-latency/PLAN.md) section 5 | Yes | Medium | — | Bounded programs (GH#106's floor was located without it, 2026-12-09) |
| X3 | [server-autodiff](server-autodiff/PLAN.md) section 3 | For timing; the inventory runs on CPU | Medium to large | X2's forward-only graphs help | Server-side autodiff |
| X5 | [native-library](native-library/PLAN.md) section 13.4 | Yes | Small to medium | — | Kernels beyond PyTorch's for RNNs (K1 or K2) |
| X6 | [multi-gpu](multi-gpu/PLAN.md) section 6 | Yes (one GPU for X6a; two for X6b's device-to-device part) | Medium to large | — | `reflop.spread` (X6a); transfers between linked sessions (X6b) |

Suggested order: X2 and X4 first. They need no GPU for most of their work, change nothing on a server, and X2
answers questions in two topics. Then X1, the largest bet. X3 after X2. X5 is independent of the others and
small, but needs the GPU. X6 is independent too; X6a needs no server change.

What the two main results mean together:

| X1 | X2 | Next |
|---|---|---|
| Pass | Pass | Put bounded programs and detached jobs to the user as a design with an ADR; start native-library N1 |
| Pass | Fail | Bounded programs for the PyTorch frontend (a captured step inside a loop); the native hot path (GH#109) for eager speed |
| Fail: the loop gains nothing on a LAN | Pass | Fix the request path (GH#106). Bounded programs rest on RTT and on detached jobs alone, so they drop in priority. N1 goes ahead as an eager-speed and install-size project |
| Fail | Fail | Stay with the performance queue |

## Rules for spikes

Shared by every experiment in these plans. Each plan's own rules add to these.

- **Where the code lives.** `research/<topic>/<spike>/`. A spike drives the worker and the client from outside.
  It does not edit `server/worker/`, `proto/`, `opset/` or the generated files, and it is not merged into the
  product. What merges later is a designed feature with its ADR and tests. Raw output stays out of git.
- **Security.** A spike may call the worker's internals in an order no request could, to measure what a feature
  would cost. It never removes a check from the path it measures: a number taken without the per-execute checks
  (I4) says nothing about the feature. `check_worker.py` scans the worker package; spike code stays out of that
  package.
- **Branch.** One branch per spike from `main` (`enhance/spike-<name>`, AGENTS.md §5). Commit and push only when
  the user asks.
- **Servers.** Worker-only timing: an in-process worker (`reflop.device(local="cpu")` or `local="cuda"`). Request
  path or sandbox timing: a throwaway reflopd, `E2E_LOCAL=1` with a throwaway `E2E_OWNER_HOME`
  ([`benchmark/README.md`](../benchmark/README.md)). Never the Owner's live reflopd.
- **Machines.** A CPU machine for everything that needs no GPU. On the GPU machine, check `nvidia-smi` and
  `uptime` before timing; if the GPU is busy, stop and ask the user. Desktop load slows the CPU-bound worker
  noticeably, so a loaded machine invalidates a run.
- **Timing method.** Warm up until the worker has settled its CUDA graph decision: at least 20 steps. At least 5
  repeats of at least 200 steps; 2,000 steps for steps under 1 ms. A device sync at the start and the end of a
  timed block, not per step, unless the variant is the synchronous client on purpose. Alternate the variants (A,
  B, A, B) and discard the first replay after a switch: it is up to 13 % slower (ADR-072). Report median,
  minimum, maximum and the raw repeats. Run with the worker's start-up heap frozen as in production (ADR-068). To
  time another version of the worker, copy the package to a directory and point at it; do not `git stash` under
  a running test.
- **Correctness before speed.** Each variant's final parameters are compared with the baseline's: bit-identical
  on CPU and on deterministic CUDA, as PR #101 did. A faster variant with different results is not a result.
- **Gates.** Each plan fixes its pass and fail thresholds before the run. A missed gate is recorded in the
  topic's `FINDINGS.md` as firmly as a passed one, so the idea is not proposed again without new evidence. Each
  spike ends with a question for the user, not with a merge.

## Rejected

- **Confidentiality from the Owner** (2026-12-05). N1 says the server sees plaintext. The options, plainly:
  trusted execution on the GPU needs data-center GPUs and CPU enclaves, not the consumer cards Owners have;
  homomorphic encryption is orders of magnitude too slow for training; secure multi-party computation across two
  Owners needs Owners who do not collude and is roughly 10-1000x slower with heavy traffic; split placement
  (first and last layers on the Guest, which `reflop.placement` can already express) hides raw inputs and labels
  only weakly, because activations can be inverted; secret permutations or scalings of the model hide almost
  nothing about the data. Keep N1 and say it clearly, as the README does. Revisit only if consumer GPUs gain
  attested execution.
- **A minimal opset with a JIT in the worker** (2026-12-05): conflicts with I1. See
  [native-library](native-library/PLAN.md) section 4.
- **A full native worker runtime with its own kernels** (2026-11-27): rated feasibility 2/10, need 3/10; its
  cheaper steps shipped instead. See [native-library/native-worker](native-library/native-worker/NOTES.md).

## Prior art for the whole direction

From memory. Verify each before quoting it, and check the license before reading code closely.

| Topic | Where to look | For |
|---|---|---|
| Verified untrusted programs | The Linux eBPF verifier | Bounded programs: static checks before running |
| Refereed delegation, optimistic verification | Canetti, Riva and Rothblum; Truebit; "proof of learning" (Jia et al.) | Audited results (GH#166) |
| Remote GPU runtimes | rGPU, SkyTorch, Lupine, Chidori | What a shim can and cannot do |
