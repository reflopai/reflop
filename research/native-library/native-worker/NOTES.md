# A native worker runtime: notes and measurements

Part of [`research/native-library`](../PLAN.md) (section 5, "A server without PyTorch"). Written 2026-11-27 on
branch `enhance/native-runtime` as local notes before 0.4.1, moved here 2026-12-08. The numbers below are
from that date and that release.

**Status (2026-12-08).** The recommended path has mostly shipped; the full runtime was not built and is not
recommended:

| Item in these notes | What happened |
|---|---|
| Step A: trim the Python executor loop | Shipped. Slots instead of a `Ref` dict and the simple-node fast path (option 1): commit 77ee749, PR #66, 0.4.1. Option 3 skipped. The GC tuning experiment was dropped |
| Ranges for `arange` and max pool indices (the sync found during A) | Shipped: max pool indices in ADR-065 (0.4.4), `arange` with integer arguments in 0.6.0 |
| Step B: server-side CUDA graph replay | Shipped: ADR-076 (0.6.0). Its open questions 1-3 (section 7) were answered there |
| The LSTM gap (point 5 of section 3) | Addressed differently: one node per recurrent layer, ADR-077 and ADR-078 (0.6.1) |
| The `complex32` fuzz finding | Fixed (CHANGELOG, `complex32` entry) |
| Step C: C++ executor over libtorch (PLAN M8) | Open. Conditional on what is left after A and B |
| Step D: AOT fused kernels | Open, case by case: the "signed kernel packs" of the plan's sections 4 and 13 (2026-12-09: the measured target is the recurrent layers; spike X5) |
| Full runtime (own kernels, no ATen) | Not recommended (section 2). Decision 2 of the plan (the opset) decides whether it comes back |

Nothing here is decided beyond what shipped; an ADR is needed before any of the open items is built.

## 1. The proposal

Today an execute request goes through:

```text
reflopd (Go) ─socketpair─► Python worker ─► PyTorch ATen ─► cuBLAS / cuDNN / ATen CUDA kernels ─► GPU
```

The idea is to replace the Python worker and ATen with our own C++ runtime:

```text
reflopd (Go) ─► reFLOPd Runtime (C++)                      ─► CUDA / CUTLASS / cuBLAS ─► GPU
                 ├─ graph optimizer   (fusion, rewrites)
                 ├─ memory manager    (static planning from liveness)
                 ├─ kernel scheduler  (launch order, streams)
                 └─ kernel autotuner  (pick the fastest kernel per shape)
```

The goal is to remove the overhead of the layers in between.

## 2. Verdict

The overhead is real, but most of it is **not** in the layers the proposal
replaces. It comes from launching kernels one node at a time from the host.
Removing Python gets back about 20% of the ATen call cost. Removing the
per-node host launch with **CUDA Graph replay** gets back nearly all of it,
and the existing Python worker can do that with the kernels it already uses.

The large models are already GPU-bound: ResNet-18, U-Net and GPT spend 87–98%
of their native step in GPU kernels. A new runtime can only make them faster
by beating cuDNN and cuBLAS at their own kernels, and a small team will not
do that across 572 operators and compute capabilities 5.0–12.1.

Replacing ATen also means reimplementing exact ATen semantics for every
whitelisted op. Clients compute autograd locally and send ATen backward ops,
and the correctness suite expects bit-for-bit agreement with native PyTorch.
It would also move all Guest-controlled shape handling into new memory-unsafe
C++ kernels. ADR-051 shows how that goes: NVIDIA's own fused kernels crashed
on Guest-chosen inputs.

**Recommendation:** do not build the full runtime. Get the same win in three
cheaper steps, in order: (1) trim the Python executor loop, (2) replay captured
steps as server-side CUDA graphs, (3) only then decide whether a C++ executor
over libtorch, which is `docs/PLAN.md`'s M8 `reflop-worker-native`, is still worth it.

### Ratings

| Option | Possibility | Feasibility | Need |
|---|:-:|:-:|:-:|
| **Full reFLOPd Runtime as proposed** (own optimizer, memory manager, scheduler, autotuner, CUTLASS kernels; no ATen) | **6/10** | **2/10** | **3/10** |
| A. Trim the Python executor loop | 9/10 | 9/10 | 6/10 |
| B. Server-side CUDA Graph replay of captured steps | 8/10 | 7/10 | 8/10 |
| C. C++ executor over libtorch (M8, keeps ATen kernels) | 8/10 | 4/10 | 4/10 |
| D. A few AOT-compiled fused kernels for hot patterns | 6/10 | 5/10 | 3/10 |

- **Possibility:** can it give a large, real speedup at all?
- **Feasibility:** can this team build it and keep it safe and correct,
  without weakening I1–I13?
- **Need:** how much does reFLOP need it, given the measurements below and
  the cheaper options?

Why the full proposal scores what it does:

- **Possibility 6.** It works for small, host-bound graphs. MLP, LSTM and GPT
  could get 2–10× faster in the worker. It does nothing for GPU-bound models
  unless our kernels beat cuDNN and cuBLAS. It does nothing for the network,
  which dominates upload-heavy cases (0.3–10% of native), or for remote eager
  mode, whose cost is client-side tracing and per-op round trips.
- **Feasibility 2.** It means 572 ops (562 enabled) reimplemented with exact
  ATen semantics on CUDA and CPU (CPU sessions exist too), for two CUDA
  variants and SM 5.0–12.1. The V4 meta inference and `outmeta.py` are built
  on PyTorch's meta kernels, so validation would need its own shape functions,
  kept identical to our kernels. Each kernel would need its own bounds and
  shape checks (I3, I4, I13). All of it would be new C++ on the
  Guest-controlled path.
- **Need 3.** Performance matters, but B gets the same host-overhead win
  without new kernels, so the extra need for the full runtime is small.

## 3. What a step costs today (measured)

In-process worker (`reflop.device(local="cuda")`), so no reflopd and no
network. RTX 5070, PyTorch 2.15.0+cu132, batch 128, SGD with momentum,
inputs resident, 5 warm-up steps and then 30 timed steps.
`Executor.run` time is host time inside the worker per step. Native and
reFLOP ran in separate processes, one after the other, on an idle GPU.

| Workload | Native eager | Native CUDA graph | GPU kernel time (native) | reFLOP capture | Worker `Executor.run` | Nodes/step | Host µs/node |
|---|--:|--:|--:|--:|--:|--:|--:|
| MLP | 0.198 ms | 0.062 ms | 0.058 ms | 0.388 ms | 0.320 ms | 75 | 4.3 |
| LSTM | 0.598 ms | 0.124 ms | 0.151 ms | 4.014 ms | 3.899 ms | 713 | 5.5 |
| ResNet-18 | 4.516 ms | 4.476 ms | 4.401 ms | 5.871 ms | 5.546 ms | 497 | 11.2 |
| GPT | 0.730 ms | 0.641 ms | 0.588 ms | 1.688 ms | 1.557 ms | 325 | 4.8 |
| U-Net | 0.507 ms | 0.500 ms | 0.474 ms | 0.783 ms | 0.688 ms | 63 | 10.9 |

Per-op host cost, one 2,000-op chain of `add` on a 128×256 CUDA tensor:

| How the op is issued | Host µs/op | Wall µs/op |
|---|--:|--:|
| Python `torch.ops.aten.add.Tensor` loop | 2.78 | 2.78 |
| C++ `at::add` loop (libtorch, allocating) | 2.25 | 2.25 |
| C++ `at::add_out` loop (no allocation) | 1.87 | 1.89 |
| CUDA graph replay of the same chain | ~0.00 | 0.81 |

What this shows:

1. **The worker is host-bound in every workload.** `Executor.run` takes
   80–97% of the step, so the GPU waits on the host.
2. **reFLOP's own Python loop costs more than the ATen call.** An ATen call
   from Python costs about 2.8 µs. The worker spends 4.3–11 µs per node. The
   difference (argument assembly, runtime checks, range propagation, output
   checks, `tree_flatten`) belongs to us and can be trimmed in Python (option A).
3. **Python vs C++ is a small part of it.** C++ saves about 0.5 µs of the
   2.8 µs per ATen call. Most of the remaining 2.25 µs is the ATen
   dispatcher, the caching allocator and `cudaLaunchKernel`, and a hand-written
   runtime still pays the launch.
4. **CUDA graphs remove the host cost.** Native MLP goes from 0.198 ms eager
   to 0.062 ms as a graph, which is its GPU time. A captured reFLOP step with
   graph replay could be faster than native *eager* for small models.
5. **The LSTM gap is about the algorithm, not dispatch.** Native LSTM is 72
   cuDNN kernels per step; reFLOP sends 713 nodes, because the cuDNN RNN is
   `BANNED` (ADR-051) and the cells run unfused. A graph would bring that to
   roughly 713 × 0.8 µs ≈ 0.6 ms of GPU time, against 4.0 ms now.
6. **ResNet-18, U-Net and GPT are GPU-bound natively.** CUDA graphs barely
   help native PyTorch on them. reFLOP's ceiling there is the native kernel
   time, which we already reach with the same kernels.

The network numbers in `benchmark/report/README.md` and the root README
(Tailscale TLS, 9.8 MiB/s, 15.6 ms RTT) are a separate cost that no server
runtime touches. Remote ResNet-18 capture (5.71 ms) is about equal to this
in-process run (5.87 ms), so the network is pipelined away for resident
inputs. It is not pipelined away for uploads.

## 4. The proposed components, one by one

| Component | What it would buy | What already covers it, or what blocks it |
|---|---|---|
| Graph optimizer (fusion, rewrites) | Fewer kernels for elementwise chains, which matters for small models | Fusion needs new kernels. Generating them per graph is a JIT from client input (I1/I2; Triton was left out in ADR-008). Only a fixed set of AOT-compiled fused kernels is allowed, and each one is new attack surface (option D). ATen already has some fused ops in the opset: `_addmm_activation`, `_foreach_*`, `_fused_rms_norm`. |
| Memory manager (static plan) | No allocator calls per node; known peak | The caching allocator already pools memory, and its cost is inside the 2.25 µs above. V5 already computes liveness and peak memory. CUDA graphs give a static plan for free (private memory pool). |
| Kernel scheduler | Multi-stream overlap of independent branches | Rarely helps a training step, which is mostly a chain. A CUDA graph built from the DAG gets the same overlap without a scheduler. |
| Kernel autotuner | Faster GEMM or conv for unusual shapes | cuBLAS heuristics and `cudnn.benchmark` already exist; benchmark is a session numerics option (ADR-059). CUTLASS rarely beats cuBLAS for common shapes. Autotuning also makes results depend on timing, which conflicts with deterministic numerics. |
| CUTLASS / cuBLAS directly | Removes ATen | ATen already calls cuBLAS directly; removing ATen saves dispatch only, about 0.5–1 µs per op. CUTLASS is BSD-3 (license fine), but each kernel must be compiled per SM, which adds to binary size and to the cu126/cu132 build matrix. |

## 5. Costs and risks of the full runtime

- **Op surface.** `opset.yaml` has 582 entries: 572 ops, 10 of them `BANNED`.
  Each one needs a CUDA and a CPU kernel with the exact semantics of PyTorch
  2.15 (and of 2.14.1 for `cu126`), including views, dtype promotion, strides,
  0-size tensors and non-contiguous inputs.
- **Validation coupling.** V4 runs the graph on PyTorch meta tensors, and
  `outmeta.py` predicts what each device's kernel returns. If the kernels
  change, the validator's shape functions have to match ours exactly.
  Otherwise V4 passes graphs that the kernels then mishandle: the ADR-051 and
  ADR-043 class of bugs, but in our own code.
- **Memory safety.** Today Guest-controlled shapes reach memory-unsafe code
  only inside NVIDIA or PyTorch kernels, which are widely used and fuzzed. A
  new runtime puts our own C++ on that path. The sandbox limits the damage,
  but I5 is a backstop, not a license.
- **Numerics.** The correctness suite now passes all 40 cases, with ResNet-18
  bit for bit. Our own kernels would differ in the last bits and break that.
  Guests compare against local PyTorch.
- **Maintenance.** Each PyTorch bump (ADR-008) means re-checking every kernel
  against new ATen semantics, on top of the opset census.
- **Effort.** At least person-years. TensorRT, ONNX Runtime and TVM are each
  far larger than reFLOP and still fall back to framework kernels for many ops.

## 6. Recommended path

### Step A: trim the Python executor loop (no security change)

- Profile `Executor.run` with cProfile and `perf` on the five workloads above
  and find where the 1.5–8 µs per node beyond the ATen call goes.
- Likely wins: one closure per node that collects its arguments from slots
  computed at compile time; skip `propagate_range` for nodes without integer
  outputs; skip `tree_flatten` for single-tensor ops; keep `env` as a list
  instead of a dict keyed by `Ref`.
- Keep every per-execute check (R7). Only bookkeeping moves to compile time.
- Expected: 30–50% less worker host time. Cheap, and it also speeds up
  graphs that step B cannot replay.

#### Step A result (2026-11-27)

Changed: `Executor.compile` and `Executor.run` in
`server/worker/reflop_worker/execute.py`, and `writes.adopt`.

- Values live in a list of slots (graph input i is slot i, output k of node
  n is slot base[n] + k) instead of a dict keyed by the `Ref` dataclass,
  whose Python `__hash__`/`__eq__` ran about 1,100 (GPT) to 4,100
  (ResNet-18) times per step.
- Constant arguments are placed in per-node templates once at compile
  time; each execute copies the template and fills in only slot-sourced
  arguments.
- `propagate_range` is called only for ops it can give a range to.
- `tree_flatten` is skipped when the kernel returns a flat tuple or list of
  tensors (same result).
- Output check compares `t.shape` with the validated tuple directly
  (`torch.Size` is a tuple) instead of building a tuple first.

Every per-execute check (E1, E2 runtime checks, output dtype/shape, UNINIT
zeroing, written-argument copies) still runs.

Measured in-process on CUDA, batch 128, capture, 50 steps after 5 warm-up
steps; old and new alternated in fresh processes, 3 rounds, median step time.

| Workload | Old (GC off) | New (GC off) | Faster | Old (GC on) | New (GC on) | Faster |
|---|--:|--:|--:|--:|--:|--:|
| MLP | 0.389 ms | 0.345 ms | 12.8% | 0.391 | 0.356 | 9.8% |
| CNN | 0.833 | 0.764 | 9.0% | 0.844 | 0.768 | 9.9% |
| ResNet-18 | 5.828 | 5.537 | 5.3% | 7.766 | 5.657 | 37.3% |
| U-Net | 0.806 | 0.763 | 5.7% | 0.786 | 0.750 | 4.8% |
| LSTM | 4.025 | 3.349 | 20.2% | 4.064 | 3.318 | 22.5% |
| GRU | 4.334 | 3.575 | 21.2% | 4.343 | 3.564 | 21.9% |
| Transformer | 1.708 | 1.445 | 18.2% | 1.693 | 1.475 | 14.8% |
| GPT | 1.706 | 1.471 | 16.0% | 1.699 | 1.503 | 13.1% |
| LoRA | 0.450 | 0.390 | 15.4% | 0.442 | 0.388 | 13.7% |
| Autoencoder | 0.520 | 0.459 | 13.5% | 0.522 | 0.458 | 14.0% |

"GC off" (Python's garbage collector disabled in both) isolates the loop's
own cost and is the conservative number. "GC on" is the default. The old
loop allocated thousands of `Ref` objects per step, and for ResNet-18 its
step time grew with run length under GC (5.9 ms over 30 steps, 7.9 ms over
50, 6.9 ms over 100); the new loop stays at 5.6–5.7 ms. In this in-process
test the client and worker share one process and one GC, so the GC-on
ResNet-18 gain overstates what a separate worker process would see.

Correctness: on CPU (deterministic kernels) all 10 workloads give
bit-identical loss and parameters after 8 steps, old vs new. On CUDA the
losses agree; parameter sums differ run to run for CNN, ResNet-18, U-Net and
GPT in both old and new alike (non-deterministic CUDA backward kernels).

What is left after A, per node: about 1.0–2.2 µs of loop overhead on top of
2.5–5.5 µs in the ATen call itself. Further Python trimming has a ceiling of
roughly another 10–25%.

#### GC tuning experiment (option 2 of the next trimming round): not worth it

Recorded the client envelopes of a captured run (5 warm-up + 200 steps) and
replayed them into a `Session` in a fresh process that imports only
`reflop_worker`, as a real worker does (no client objects on its heap).
Median of 2 runs; GC modes: default, `gc.freeze()` after warm-up plus
`gc.set_threshold(10000, 20, 20)`, and GC off.

| Workload | Executor | Default | Tuned | Off | GC cost/step (default) |
|---|---|--:|--:|--:|--:|
| MLP | old | 0.301 ms | 0.307 | 0.299 | 0.0002 ms |
| MLP | new | 0.251 | 0.253 | 0.254 | 0 (no collections) |
| LSTM | old | 3.862 | 3.930 | 3.854 | 0.045 |
| LSTM | new | 3.086 | 3.100 | 3.118 | 0 |
| GPT | old | 1.520 | 1.541 | 1.541 | 0.003 |
| GPT | new | 1.312 | 1.298 | 1.301 | 0 |
| ResNet-18 | old | 5.561 | 5.500 | 5.523 | 0.030 |
| ResNet-18 | new | 5.252 | 5.241 | 5.271 | 0.009 |

With the new executor a worker process collects almost never (0 to 33
collections in 200 steps, at most 0.2% of a step), no full (gen 2)
collection ran, and even turning GC off changes nothing beyond noise.
Raising the threshold only makes single pauses longer (up to 0.76–1.14 ms
instead of 0.15 ms). Dropped.

This also corrects step A's GC-on ResNet-18 number: the growth with run
length came from the client's heap sharing the in-process GC. In a
worker-only process the step A gains are old → new: MLP 17%, LSTM 25%, GPT
16%, ResNet-18 6%.

#### Prototypes of trimming options 1 and 3 (scratchpad only, not in the repo)

Worker-only replay of recorded captured runs (200 steps), current committed
executor vs each prototype, alternating, 3 rounds, median step time.

- **Prototype 1 (fast path for simple nodes):** nodes with one output and
  no runtime check, pre/post fix-up, written-argument copy, UNINIT zeroing
  or native implementation take a shorter path that still runs the output
  dtype/shape check. Range tracking is flagged only when an output is an
  integer type, the only case where `set_range` acts, so views of float
  tensors also qualify.
- **Prototype 3 (cheaper bind):** direct handle-table lookups, `torch.Size`
  compared directly, output shapes prepared once per graph, one pass over
  the outputs. Same checks.

| Workload | Current | Proto 1 | Gain | Proto 3 | Gain |
|---|--:|--:|--:|--:|--:|
| MLP | 0.252 ms | 0.226 | 11.2% | 0.246 | 2.5% |
| CNN | 0.630 | 0.618 | 1.9% | 0.625 | 0.8% |
| ResNet-18 | 5.258 | 5.194 | 1.2% | 5.153 | 2.1% |
| U-Net | 0.636 | 0.632 | 0.6% | 0.627 | 1.4% |
| LSTM | 3.076 | 2.891 | 6.4% | 3.128 | -1.7% |
| GRU | 3.331 | 3.144 | 5.9% | 3.328 | 0.1% |
| Transformer | 1.270 | 1.183 | 7.3% | 1.272 | -0.1% |
| GPT | 1.305 | 1.211 | 7.8% | 1.288 | 1.3% |
| LoRA | 0.291 | 0.267 | 8.9% | 0.285 | 2.2% |
| Autoencoder | 0.360 | 0.319 | 12.8% | 0.350 | 2.7% |

Final tensors are bit-identical to the current executor for every workload
whose CUDA kernels are deterministic (MLP, LSTM, GRU, Transformer, LoRA,
Autoencoder); the other four vary run to run with the current executor too.
Proto 1: a clear 6–13% on small, RNN and attention graphs; about 1–2%
(within noise) on conv graphs, which spend their time in heavier kernels.
Proto 3: 0–3%, mostly within run-to-run noise, as expected from bind being
1.7–8.7% of a step.

#### Option 1 shipped (PR #66, part of #20; option 3 skipped)

Commit 77ee749 on `enhance/native-runtime`, PR
https://github.com/reflopai/reflop/pull/66 (links #20, does not close it).
Worker-only replay, median of 3, throughput vs `main` after both commits:
MLP +31%, LSTM +33%, GRU +32%, Transformer +30%, LoRA +31%,
Autoencoder +30%, GPT +27%, CNN +13%, U-Net +7%, ResNet-18 +6%.

Unrelated finding during extended fuzzing: sequence fuzz seed 101 case 260
failed in the test generator (`parity.graph_of` had no wire dtype for
`torch.complex32`), before any request reached the worker. Fixed since.

#### Found while doing A, not changed (security-relevant, needs a decision)

One bounds check per step falls back to measuring an index tensor on the
device, which synchronizes the host with the GPU:

- ResNet-18 and U-Net: `max_pool2d_with_indices_backward` checks the indices
  produced by `max_pool2d_with_indices` in the same step. About 1.5 ms of
  ResNet-18's 5.5 ms step (much of it waiting for the GPU) and 0.13 ms of
  U-Net's.
- GPT: `embedding` checks positions from `torch.arange`. About 0.04 ms.

ADR-014 already gives known ranges to `argmax`/`randperm` outputs. Giving
one to `arange` (pure arithmetic from literal arguments) and to max-pool
indices (`[0, H*W)` of the input plane) would remove the sync, but it means
trusting a kernel's output range, which changes how an I4 check gets its
input. The bounds check itself would still run. Not done; ask the user.

### Step B: replay captured steps as server-side CUDA graphs

This is the step with the biggest win. A program seen with the same bindings
again is captured once into a `torch.cuda.CUDAGraph` and replayed afterwards,
which takes host cost per step close to zero. It still runs the same ATen
kernels, so numerics stay identical.

The things to solve, several of them security-relevant (needs an ADR and the
user's decision):

1. **Fixed addresses vs immutable tensors.** A graph reads and writes fixed
   buffers, but server tensors are immutable (ADR-014) and handles are
   rebound to new tensors every step. Plan: the graph owns its input and
   output buffers, and REBIND outputs use buffer donation (`docs/PLAN.md` §9.3) into
   them. A handle can be donated only if nothing else refers to its tensor:
   another handle, a view, a pending read, a RAM checkpoint copy (ADR-061),
   or a written copy (ADR-058, ADR-060). Otherwise copy into the static
   buffer, or do not replay.
2. **E2 runtime checks stay per execute.** Bounds checks (I4) must run before
   replay on every bound index input. Index tensors produced inside the graph
   need a range proven at compile time (ADR-014 propagation). If any node
   would need a device sync to measure a range, do not replay; run the
   normal loop.
3. **RNG.** The session generator has to be registered with the graph
   (graph-safe Philox offsets), so dropout draws new numbers on each replay
   and stays in graph order.
4. **Memory.** A cached graph keeps its private pool at peak size between
   steps. That memory must count against the per-worker limit (ADR-035) and
   the rails, be freed on GPU-full pause (ADR-023, ADR-061), and be evicted
   when memory is short.
5. **Faults.** Kernel faults during replay surface asynchronously, which is
   already fatal (`SESSION_LOST`). No change.
6. **`docs/PLAN.md` §8.7** bans "CUDA graph capture ops" as *client-sent* ops. A
   server-internal graph of whitelisted kernels is a different thing, but the
   ADR has to say so explicitly.

Expected, in-process, from the table above: MLP about 0.39 → ~0.08 ms,
LSTM 4.0 → ~0.6 ms, GPT 1.69 → ~0.65 ms, ResNet-18 5.9 → ~4.5 ms,
U-Net 0.78 → ~0.5 ms. These are estimates from native graph and GPU time,
not measurements of a reFLOP prototype.

### Step C: re-evaluate the C++ executor (M8)

Only after A and B, and only if what is left matters: eager-mode graphs that
cannot be replayed, or removing the Python interpreter from the sandbox for
its own sake. Keep ATen kernels and libtorch's meta device. Port the executor
first and the validator later, and keep the Python worker as the reference.

### Step D: AOT fused kernels, case by case

Only for a measured hot pattern with no ATen fused op, for example an LSTM or
GRU cell (the client currently decomposes `_thnn_fused_lstm_cell` in
`decomp.py`; check first whether the `rnn_fused` capability already allows
sending the fused cell). Each kernel would get its own ADR, meta function,
bounds checks and fuzz corpus.

## 7. Open questions for the user

1. Is it acceptable for the server to break tensor immutability internally
   (buffer donation into graph-owned buffers) when it can prove nobody else
   holds the tensor?
2. Should a graph that needs a device sync for a range check silently fall
   back to the normal loop, or should the client be told?
3. Should cached graph memory be reported to Guests in `reflop.stats()`?
4. Is removing Python from the sandbox (M8) a goal for its own sake, apart
   from speed?

## Appendix: how the numbers were measured

GPU idle before and after (483 MiB and 563 MiB used, 2–4% util). Each run
was in a `systemd-run --user --scope -p MemoryMax=16G` scope. The scripts
were not kept; their logic is reproduced here.

**Step profile** (`prof_runtime.py <workload> native|remote`):

- Native: build the model with `benchmark.bench.models.build(name, 128)` and
  the `momentum` optimizer on `cuda`. Step = `zero_grad(set_to_none=False)`,
  forward, loss, backward, `opt.step()`. Time 30 steps after 5 warm-up steps,
  with a sync at the end. GPU kernel time = sum of `device_time_total` over
  CUDA events from `torch.profiler` across 5 steps, divided by 5. CUDA graph
  = `torch.cuda.graph` capture of one step after a side-stream warm-up, then
  replay timed the same way.
- reFLOP: same model on `reflop.device(local="cuda")`, the step wrapped in
  `reflop.capture`. `reflop_worker.execute.Executor.run` is wrapped to
  record its wall time and `len(prog.nodes)` per call. 5 warm-up steps, then
  30 timed steps ending in `reflop.synchronize()`.

**Per-op micro-benchmark** (`micro.py`): `torch.utils.cpp_extension.load_inline`
builds `chain(x, n)` (`y = at::add(y, x)` n times under `c10::InferenceMode`)
and `chain_out(x, buf, n)` (`at::add_out(buf, buf, x)`). They are compared
with a Python loop over `torch.ops.aten.add.Tensor` under
`torch.inference_mode()` and with a CUDA graph capture of that loop. n = 2000,
x is 128×256 float32 on CUDA. Host time is measured before the sync and wall
time after it.
