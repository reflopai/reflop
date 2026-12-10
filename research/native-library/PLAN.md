# A remote-native library: a second frontend without PyTorch

Should reFLOP stop using PyTorch for remote compute, and write a Python library designed for a GPU that is a
network away?

Status: plan written 2026-12-05 against 0.6.1, moved here 2026-12-08; nothing built, nothing measured for it.
Judged payoff high, effort high; stages N0-N1 are client-only and need no security review, later stages do.

Short answer: do not replace PyTorch, add a second frontend. PyTorch stays the compatibility path (existing
scripts, Hugging Face models). The native library is the fast path. Both emit the same IR to the same server.
Section 8 has a staged route whose first stage is a small spike. A variant that keeps PyTorch's names is
examined in [`research/retorch`](../retorch/PLAN.md); its conclusion is that such a facade, if built at all, is
a thin layer over this library's recorder.

## 1. What PyTorch gives reFLOP and what it costs

Gives:

- Users know it. Existing scripts and Hugging Face models run with small edits (`reflop.device()`, shim mode).
- Client-side shape inference (meta tensors), autograd and decompositions for free.
- Trusted, tuned kernels on the server.

Costs, on the client:

- 20-30 µs per recorded op (ADR-002, GH#109). Every op passes through `__torch_dispatch__` in Python. An eager
  LSTM step of ~2,000 nodes was bound by the client, not the GPU.
- A dependency of hundreds of MB that takes seconds to import.
- PyTorch's eager semantics: mutation, views, aliasing, strides. reFLOP must functionalize all of it, and a long
  list of ADRs exists only for that (034, 039, 058, 060, 085, 086, 087).
- Hidden sync points. `.item()`, `print(t)` and `if t > 0:` look harmless and each costs a round trip.
- Capture has to be verified by running twice, and breaks when Python scalars drift (`capture.py`: two eager
  runs to verify, no host reads, no drifting Python scalars, fixed shapes).
- Autograd on a separate thread with its own failure modes (ADR-053, and the "does not work" list in
  [`docs/GUEST_GUIDE.md`](../../docs/GUEST_GUIDE.md)).

Costs, on the server:

- 592 operators, each a validation surface ([`docs/OPSET.md`](../../docs/OPSET.md)). Many ADRs are one more
  kernel input that needed a check (041, 042, 043, 049, 056).
- A Python worker with per-node cost, GC stalls (ADR-068), a pinned runtime and a 1.36 s start.

The pattern: PyTorch was designed for a GPU in the same process, where a read is free and mutation is cheap. For
a remote GPU both assumptions are wrong, and reFLOP spends much of its code undoing them.

## 2. The options

| Option | What | For | Against |
|---|---|---|---|
| A | PyTorch frontend only (today) | Compatibility | All the costs above stay |
| B | `torch.export` importer | Reuses PyTorch models as whole programs; PyTorch needed only to convert | Export does not cover every model; still PyTorch's op set |
| C | JAX frontend (StableHLO lowered to FlopIR, as ADR-001 anticipates) | `grad`, `vmap`, `scan` exist and are mature; functional by design | Not remote-aware: no handles, datasets, jobs. `while_loop` has no static bound. Another large dependency |
| D | A native library that emits today's FlopIR to today's server | No per-op cost, small client, designed for server-side loops, detached jobs and recipe-addressed values from the start | A new API to learn; reFLOP must write layers, optimizers, autodiff |
| E | D plus a new small opset and a server without PyTorch | Smallest attack surface, other hardware | Very large. Conflicts with I1 unless prebuilt signed kernels exist (section 4) |

Recommendation: **A and D together**, with **C as a quick spike** (X4, section 9) to learn what a functional
frontend buys before writing one. E is a later question, decided by measurements.

## 3. What "remote-native" means

Design rules, each answering a cost in section 1:

1. **Trace, do not record.** A function is traced once with abstract values into a program. After that, running
   it sends a hash and bindings. There is no eager mode to verify against and no per-op cost.
2. **Arrays are remote values.** Reading one is explicit (`.get()`). There is no implicit sync point. Metrics go
   through `observe` (an observation ring buffer, [`research/detached-jobs`](../detached-jobs/PLAN.md)).
3. **Functional state.** A step takes state and returns new state. No views, no in-place writes, no aliasing on
   the wire or in the API.
4. **Control flow is part of the library.** `repeat`, `while_`, `cond` with caps (bounded programs,
   [`research/network-latency`](../network-latency/PLAN.md) R1 and R2). Python `for` and `if` on Python values
   still work at trace time, as in JAX.
5. **Transforms on the IR.** `grad` is a request to the server
   ([`research/server-autodiff`](../server-autodiff/PLAN.md)) or a client-side graph transform, not a tape.
6. **State is named and versioned** ([`research/detached-jobs`](../detached-jobs/PLAN.md)), datasets are
   resident, and a program has a quote before it runs (GH#163).
7. **Keyed, counter-based randomness.** The same key gives the same numbers on any Owner, which retroactive
   probes, portable sessions and audits need.
8. **Small and plain.** Pure Python, no compiled extension, a wheel of a few MB. Follow the Python Array API
   standard for names, so NumPy users are at home and nothing has to be invented.

A sketch (names are placeholders):

```python
import reflop.native as rn

gpu = rn.connect("lab-0")
data = gpu.dataset("cifar10")                      # resident TensorPack
p0, opt0 = gpu.init(init_fn, key=rn.key(0))        # state is created on the server

def loss_fn(p, x, y):
    return rn.nn.cross_entropy(model(p, x), y)

def step(state, i):
    p, opt = state
    x, y = data.batch(i, size=128, shuffle=rn.key(1))   # gathered on the server
    loss, g = rn.value_and_grad(loss_fn)(p, x, y)       # derived on the server
    p, opt = rn.optim.adamw(p, g, opt, lr=schedule(i))
    rn.observe("loss", loss, every=20)                  # ring buffer, never blocks
    return p, opt

@rn.program
def train(p, opt):
    return rn.repeat(30 * 391, step, (p, opt), checkpoint_every=391)   # bounded loop

print(train.quote(gpu, p0, opt0))      # FLOP, VRAM and byte bounds before running
job = train.submit(gpu, p0, opt0)      # one request; the laptop may disconnect
for name, i, value in job.observations():
    ...
p, opt = job.result()
```

Thirty epochs are one request of a few KB. The same file submits to ten Owners with `rn.map` (fan-out,
GH#165).

## 4. The opset question

A new library invites a new, smaller operator set (tinygrad has a few dozen primitives; StableHLO about a
hundred). Smaller means less to validate. But a small opset is fast only with a compiler that fuses primitives
into kernels, and a compiler in the worker fed by Guest graphs is what I1 forbids.

Three positions:

| Position | Opset | Speed comes from | Verdict |
|---|---|---|---|
| Keep | Today's ATen-level set | PyTorch's kernels | Stages N0-N3. No server change |
| Macro-ops | ~100-150 operators at the level of vendor library entry points (matmul, conv, attention, norm, pooling, gather) plus elementwise primitives | cuDNN, cuBLAS and signed kernel packs | Plausible later. A server without PyTorch becomes possible |
| Minimal | A few dozen primitives | A JIT in the worker | Rejected: conflicts with I1 |

**Signed kernel packs** are what makes the macro-op position fast without a JIT: the server recognizes patterns
in a validated graph and runs them with fused kernels built ahead of time by reFLOP's release process and
covered by the release signature. The Guest selects semantics, never a kernel; ADR-070 (`reflop.sdpa`, "the
worker picks its kernel") is the model. With today's opset they are a performance follow-up to server-side
graph rewrites, gated on a measured gap. They matter most here, because a small opset is slow without fusion.
Section 13 asks whether they pay on today's opset, where the one large measured gap is the recurrent layers.

The native library does not have to settle this at the start. It can emit today's opset through a lowering
table, and the table can change later without changing user code.

## 5. A server without PyTorch

With macro-ops, a worker in a compiled language could call the vendor libraries directly: no Python per node, no
GC, a start-up in milliseconds, a much smaller runtime to download. Other backends become thinkable, such as a
Mac as an Owner.

This is the largest and riskiest item among the research topics. PyTorch's kernels hold years of numerics
fixes. A native worker moves memory safety from "PyTorch's problem" to reFLOP's. PLAN O2 leaves a native worker
as an M8 option. Decide after N3, on numbers.

**What was already measured.** [`native-worker/NOTES.md`](native-worker/NOTES.md) holds a 2026-11-27 study of
exactly this: a C++ runtime with its own graph optimizer, memory planner, scheduler, autotuner and CUTLASS
kernels in place of the Python worker and ATen. Its findings, measured in-process on an RTX 5070:

- The worker was host-bound in every workload, but most of the host cost was reFLOP's own Python loop
  (4.3-11 µs per node against ~2.8 µs for the ATen call). C++ instead of Python saves only ~0.5 µs per ATen
  call; the rest is the dispatcher, the caching allocator and the kernel launch, which a hand-written runtime
  still pays.
- CUDA graph replay removes the host cost with the kernels the worker already uses. Large models (ResNet-18,
  U-Net, GPT) are GPU-bound natively: a new runtime helps them only by beating cuDNN and cuBLAS.
- Rated: full runtime possibility 6/10, feasibility 2/10, need 3/10. Its cheaper steps A (trim the loop) and B
  (CUDA graph replay) have since shipped (PR #66, ADR-076). Steps C (a C++ executor over libtorch, M8) and D
  (AOT fused kernels, case by case) are open.

So a PyTorch-free server is not a speed project on today's opset. It comes back only with the macro-op opset
of section 4, for a smaller attack surface, a smaller runtime or other backends; its memory-safety and numerics
costs (the notes' section 5) are unchanged by that.

## 6. Bridges

Nobody rewrites a model zoo. The native library needs:

- **Weights.** safetensors in and out, with the same names PyTorch state dicts use.
- **Models.** An importer from `torch.export` (option B) that turns a PyTorch module into a native program.
  PyTorch is needed once, on the machine that converts.
- **Layers and optimizers.** A small `nn` and `optim` whose numerics are tested against PyTorch's, as the
  conformance suite already does for operators.
- **Local debugging.** The same program on the Guest's CPU for tiny shapes. `reflop.device(local=...)` already
  runs a worker in-process and could serve.

## 7. What is lost

- The ecosystem. Most research code is PyTorch. A library nobody's code runs on has no users, whatever its
  speed. This is why A stays.
- Familiar debugging: printing a tensor in the middle of a step. Retroactive probes
  ([`research/detached-jobs`](../detached-jobs/PLAN.md)) and local mode are the answer, and they are a different
  habit.
- Engineering time. Autodiff, layers, optimizers, initializers, mixed precision and their tests are a large body
  of work that PyTorch gives for free, and it competes with the bug and performance queues.
- Shape inference on the client. `libreflop` avoids it by making the user declare output shapes. A Python
  library cannot; it needs shape rules generated from the opset, kept equal to the server's by a check like
  `gen.py --check`.

## 8. Stages

Each stage is useful alone and has a gate. Stop when a gate fails.

| Stage | Deliver | Gate |
|---|---|---|
| N0 | Spike: a pure-Python tracer that emits FlopIR v1 for an MLP and a small transformer, hand-written gradients, today's server (X2, in [`research/retorch`](../retorch/PLAN.md) section 12.1). In parallel, the JAX spike (X4) | Step time no worse than `reflop.capture`; import and install an order of magnitude smaller |
| N1 | Array API subset, shape rules generated from the opset, client-side autodiff as a graph transform, `nn` and `optim` basics, conformance tests against PyTorch | The live suite's MLP, CNN and transformer workloads run and match |
| N2 | Programs and jobs: bounded loops, detached jobs and recipe-addressed values in the library and the server | RTT-independent step rate shown on a shaped link |
| N3 | Server-side autodiff, fit-to-GPU memory planning, the `torch.export` importer | Wire graph and step time against N1; a model too large for the VRAM limit trains |
| N4 | The opset and native worker question (sections 4, 5) | Decided on N3's numbers |

Bounded loops, detached jobs and recipe-addressed values are server features. The PyTorch frontend can use them
too (a captured step inside a `Repeat`). The native library is not a precondition for them, only their most
natural user.

## 9. X4: JAX and StableHLO census

Not run yet. Shared rules for spikes are in [`research/README.md`](../README.md).

**Question.** How much of what JAX exports can today's opset run? What would a functional frontend need from the
IR?

**Hypotheses.**

- H1. At least 90 % of the StableHLO operator instances in three exported training steps map to the opset,
  directly or by a fixed composition.
- H2. The lowered transformer step runs within 1.2x of the PyTorch client's captured step.
- H3. `lax.scan` and `lax.fori_loop` export as a `while` whose trip count can be read statically. That is input
  for the bounded-loop design.

**Build** (`research/native-library/x4-stablehlo/`). JAX goes into a throwaway environment, not into the
project's dependencies.

1. Training steps in JAX for an MLP, a small CNN and a 2-layer transformer: `jax.value_and_grad` and SGD written
   by hand. One `lax.scan` over 8 steps for H3.
2. `jax.export` each with concrete shapes; take the StableHLO text; count operators and their attributes.
3. A mapping table, one row per StableHLO operator seen: direct, composition, missing, or needs control flow,
   with the reason.
4. A lowering script for the MLP and the transformer. Register and execute on an in-process CPU worker; compare
   with JAX on CPU.
5. On a GPU: the lowered transformer step against the PyTorch client's captured step of the same model.

**Metrics.** Coverage by operator kind and by instance. Node count against the PyTorch client's graph. Which fused
operators the export broke into primitives (softmax, GELU, layer norm, attention): count them. Step time. Numeric
difference.

**Gates.**

- G1: 90 % of instances covered, and no missing operator without an obvious composition.
- G2: step time within 1.2x of captured. If G1 passes and G2 fails, option C needs a re-fusion pass (server-side
  graph rewrites) first: record that and defer.

**Pitfalls.**

- StableHLO's `convolution`, `reduce_window`, `gather` and `scatter` are general forms with many attributes. Map
  only the patterns JAX emits and fail closed on the rest.
- No `dynamic_*` operator may appear. If one does, the export was not given concrete shapes.
- JAX defaults to float32 and has its own flag for float64. Fix both sides to float32 and compare within 1e-5
  relative.
- The StableHLO text changes between versions. Record the JAX version.

**Ends with.** Keep or drop option C, and a list of what the IR lacks for a functional frontend.

## 10. Thin clients everywhere

Once a frontend needs no PyTorch, a client is an IR builder and a transport. That fits a Raspberry Pi, a phone,
a CI runner, a robot's onboard computer calling a nearby GPU for policy inference, and, with a browser-capable
transport, a web page. `libreflop` already builds FlopIR from C with no PyTorch on the client
([`clib/README.md`](../../clib/README.md)). A conformance suite for clients (a corpus of graphs and expected
encodings) would let frontends in other languages stay correct. Judged payoff medium, effort medium; it needs
N1.

A browser client needs the daemon to accept a browser transport. That widens the pre-authentication surface and
needs the user's decision and a threat-model pass.

## 11. Decisions for the user

None of these is decided.

1. **A second frontend at all.** It competes for time with the bug and performance queues. If yes: inside the
   `reflop` package or a separate one, and under what name?
2. **The opset.** Keep the ATen-level opset for the native library (section 4, "Keep"), or plan for macro-ops and
   signed kernel packs?
3. **A browser transport** for thin clients (section 10).
4. **Kernels on the server beyond PyTorch's** (section 13): revisit ADR-051 for RNNs with worker-built arguments
   (K1), ship reFLOP's own kernels (K2), or neither. Spike X5 measures it first.

## 12. Prior art to read

From memory. Verify each before quoting it, and check the license before reading code closely.

| Topic | Where to look | For |
|---|---|---|
| Functional array programming | JAX (`jit`, `grad`, `vmap`, `lax.scan`, `lax.fori_loop`), StableHLO | Sections 3 and 9 |
| Small opsets and lazy graphs | tinygrad | Section 4, and why a small opset needs codegen |
| Whole-program export | `torch.export`, ExecuTorch | Option B |
| Counter-based random numbers | Philox, Threefry (Salmon et al.) | Section 3, rule 7 |
| Python Array API standard | data-apis.org | Section 3, rule 8 |

## 13. Signed kernel packs on today's opset

Moved here from `PERFORMANCE.md` (roadmap E7's follow-up) on 2026-12-09, after group A of the performance work
(ADR-117) left the worker's own CPU time small. Section 4 introduced kernel packs for the macro-op opset; this
section asks whether they pay on today's opset, where the gap is measured. Nothing here is built or decided.

**What a kernel pack is.** reFLOP's own fused kernels, built ahead of time by the release process and covered by
the release signature, run by the worker when it recognizes a pattern in a validated graph. The Guest selects
semantics, never a kernel: ADR-070 (`reflop.sdpa`, "the worker picks its kernel") is the model. There is no
compiler in the worker (I1): the compiler runs on the release machine, never on Guest input.

### 13.1 Where the GPU time goes (measured)

The overhead breakdown (`benchmark/overhead-breakdown`, 2026-12-07, 0.7.1, RTX 5070, batch 32, captured) gives
the GPU's busy time per step, native PyTorch against the worker:

| Workload | Native GPU ms | Worker GPU ms | Gap |
|---|---:|---:|---:|
| LSTM | 0.60 | 1.52 | 2.5x |
| GRU | 0.33 | 1.56 | 4.7x |
| BiLSTM | 1.28 | 2.83 | 2.2x |
| Attention | 0.83 | 1.04 | 1.25x |
| MLP, CNN, LoRA, autoencoder | 0.08-0.36 | 0.11-0.44 | 1.2-1.4x |
| U-Net, GPT | 4.30, 5.49 | 4.70, 5.75 | 1.05-1.1x |
| ResNet-18 | 3.60 | 3.30 | 0.9x |

The recurrent layers are the only large gap: 70-84 % of their captured loss, with the worker's Python fully
hidden behind the kernels. The cause is ADR-051: `_cudnn_rnn` is banned because it crashed on Guest-chosen
arguments, so reFLOP's sequence op (ADR-077, ADR-078) runs the fused cell kernel once per timestep, where
cuDNN runs the whole sequence in a few persistent kernels. Elsewhere the gap is within 10-40 % of a small busy
time, and the small models are not paced by the GPU anyway. Fused elementwise kernels for them would not show.

### 13.2 Candidate designs

| | Design | Gains | Costs |
|---|---|---|---|
| K1 | **cuDNN's RNN with arguments the worker builds**, as ADR-071 did for the fused attention kernels. The Guest sends `reflop.lstm`/`gru` as today; the worker builds every argument of `_cudnn_rnn` itself (weight layout, strides, `batch_sizes`) from shapes V4 already checked, and keeps today's path as the fallback | NVIDIA's kernel, so close to native GPU time; no kernel code of reFLOP's | ADR-051's crashes came from arguments a Guest chose (`weight_stride0=0`, `batch_sizes` starting with 0 or holding `2**31`); built by the worker they are no longer the Guest's, but the kernel stays closed source and changes with each cuDNN. V5 cannot bound memory: training mode's reserve buffer size is known only to cuDNN, so the worker needs a proven upper bound or a measured table per shape class. Results are not bit-identical to the cell path |
| K2 | **reFLOP's own sequence kernels** in the signed release: a persistent LSTM/GRU kernel per supported architecture, picked by the worker for `reflop.lstm`/`gru` nodes | Full control of bounds and memory; the kernel can be fuzzed like the worker; no closed-source code on Guest input | Native code that reFLOP writes, reviews, fuzzes and maintains per SM architecture and per runtime build (`cu126`, `cu132`); memory-safety bugs become reFLOP's (ADR-051 shows how fused kernels on Guest input go); a small team is unlikely to beat cuDNN, though it only has to beat one cell kernel per timestep. Release builds must stay reproducible (the release-signing concerns of the 2026-12-03 sweep) |
| K3 | **Fused elementwise chains** (bias + activation, optimizer foreach steps) for small models | Fewer kernels per step | The measured gap is under 0.1 ms per step, on models the network or the Guest paces. Not worth a kernel |

Rewrites onto kernels PyTorch already ships (roadmap E7's first part) stay in `PERFORMANCE.md`: they add no
kernel code and are ordinary performance work. E7's measurement (2026-12-10, ADR-122) found attention's copies
around the fused kernels and closed them on the worker; generic rewrites (dead nodes, duplicates) had nothing to
remove. The one large measured gap left is the RNNs, and no existing ATen kernel closes it besides the banned one.

### 13.3 Rules any kernel pack follows

From the plan's section 4 and the notes' step D: one ADR per kernel, with its meta function, bounds checks and
a fuzz corpus; the Guest names semantics, the worker picks the kernel and builds its arguments; the per-execute
checks run as before (I4); V5 counts the kernel's memory; nothing is compiled in the worker (I1); the binary is
built by the release process and covered by its signature; correctness is shown against the path it replaces
(within a stated tolerance, because a fused kernel is not bit-identical).

### 13.4 X5: the RNN kernel spike

Branch `enhance/spike-rnn-kernels`, code in `research/native-library/rnn-kernels/`. It changes nothing in
`server/worker/`.

1. **Ceiling.** Native PyTorch with cuDNN against the worker's sequence op (in-process, CUDA graphs on) for the
   live suite's LSTM, GRU and BiLSTM shapes, batch 8, 32 and 128, forward and training step. This repeats
   13.1 with more shapes and tells what K1 or K2 could buy at most.
2. **K1's safety.** Call `_cudnn_rnn` only with worker-built arguments, over the shapes V4 accepts for
   `reflop.lstm`/`gru` (the graph fuzzer's generator), in a memory-capped scope. Record every crash, every
   failure after allocation and the reserve buffer's size per shape, and whether a closed-form upper bound
   holds.
3. **K2's cost.** Not prototyped in this spike. Estimate it from 1 (the time a kernel must reach) and from the
   size of an existing open-source persistent RNN kernel, with its license checked first.

Gates, fixed before the run: K1 goes to the user only if (a) captured LSTM and GRU steps get at least 30 %
faster at batch 32, (b) no crash or post-allocation failure on worker-built arguments in 10,000 fuzzed shapes,
and (c) the reserve buffer has a bound V5 can use. Otherwise K1 is recorded as rejected with its numbers.

### 13.5 Decision for the user

Decision 4 of section 11: revisit ADR-051 for RNNs with worker-built arguments (K1), ship reFLOP's own kernels
(K2), or neither. K1 runs closed-source NVIDIA code on shapes a Guest chose, though not on arguments it chose;
K2 makes memory safety reFLOP's own. Either needs a threat-model update before anything is built.
