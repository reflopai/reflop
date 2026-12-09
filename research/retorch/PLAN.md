# reTorch: a PyTorch-compatible client built for remote compute

If reFLOP's client were a new library with PyTorch's names (`torch.nn.Module`, `Tensor.backward()`,
`torch.optim.AdamW`, ...) but no PyTorch underneath, how much faster would remote compute be? What is the
overhead today, and what would it be then?

Status: plan written; nothing built, nothing measured for it. Written 2026-12-05 against 0.6.1 as a local note,
moved here 2026-12-08.

**No code was run for this plan.** Every measured number comes from the published 0.6.0 live run
([`benchmark/report/2026-12-02-0.6.0`](../../benchmark/report/2026-12-02-0.6.0/README.md)), the performance
issues cited by number, and the ADRs in [`docs/DECISIONS.md`](../../docs/DECISIONS.md). Every prediction is
arithmetic over those numbers plus two assumptions about a new recorder's cost per operation (section 4). The
assumptions are the weak point; the X2 spike (section 12) is the experiment that tests them.

"reTorch" is a working name. [`docs/PLAN.md`](../../docs/PLAN.md) §24 keeps other parties' trademarks out of
project names; check "Torch" before using the name in public (decision 4, section 14).

This topic is client-only. The server, the wire format and the opset stay as they are (X2's hypothesis H4: the
server sees byte-identical graphs), so none of the security invariants I1-I13 moves. The related server-side
ideas that do move them (server-side autodiff, bounded loops) are named where they come up and belong to their
own topics.

## Contents

1. Short answer
2. What "compatible" has to mean
3. Where today's overhead is
4. What a new recorder would cost per operation
5. Predictions per workload
6. Today's overhead against the new overhead
7. What compatibility cannot fix
8. What owning the client would also allow
9. What it costs to build
10. Cheaper routes to the same gain
11. Verdict
12. How to check this
13. Assumptions and unknowns
14. Decisions for the user

---

## 1. Short answer

| Mode | Today (0.6.0 live run, median of 30 configurations) | With reTorch | Change |
|---|---|---|---|
| Eager, data on the server | 10.9 % of native speed; 7.97 ms overhead per step | About the captured level: ~40-57 % of native; ~0.6 ms overhead | Steps **4-5x faster** typically. Range: 1.1x (GPU-bound) to ~7x (many small ops), up to ~20x with a compiled core on 0.6.0's RNN graphs |
| Captured (`reflop.capture`), data on the server | 56.9 % of native; 0.56 ms overhead | The same | **None** |
| Any mode, data uploaded every step | 2.4-2.8 % of native; 24-42 ms overhead | The same | **None**: the link sets the time |
| Process start | PyTorch import and a 1.3 s worker start | Import in tens of ms; worker start unchanged | Seconds saved once, not per step |

In one sentence: a PyTorch-compatible rewrite makes **eager mode about as fast as captured mode is today**, and
does nothing for captured mode, because eager's overhead is on the client and captured's overhead is on the
server and in the request path.

Two consequences:

- For a Guest who already uses `reflop.capture`, the gain is close to zero. The value is that capture would no
  longer be needed for speed, with all its rules
  ([`capture.py`](../../client/python/reflop/capture.py): fixed shapes, no host reads, no drifting Python
  numbers).
- The compatible API keeps PyTorch's semantics, and the semantics are what cost the rest: a round trip per
  `.item()`, one request per step, the user's Python between steps. Those need a server-side loop and detached
  jobs (bounded programs; see [`research/network-latency`](../network-latency/PLAN.md), R1 and R2), which a
  compatible API cannot express.

---

## 2. What "compatible" has to mean

"The same names" covers three different promises:

| Tier | Code that runs | Feasible? |
|---|---|---|
| 1 | A user's own training script: `torch`, `torch.nn`, `torch.nn.functional`, `torch.optim`, `torch.utils.data`, autograd, `state_dict` | Yes |
| 2 | Model libraries written in Python against the public API (most model definitions in timm or Hugging Face transformers) | A long tail: each new model finds a missing function or an untested corner |
| 3 | Anything that links to PyTorch's C++ or uses its internals: torchvision's compiled ops, torchaudio, `torch.compile`, `torch.fx`, C++ autograd functions, pickled whole modules | No |

A compatible library also cannot be installed as `torch` next to the real PyTorch: both would own the same
package. Two ways around it:

- `import retorch as torch`: one edited line per file.
- An import hook that maps `torch` to the new library for one run. reFLOP already does something similar for
  unmodified CUDA scripts (`reflop run`, [`shim.py`](../../client/python/reflop/shim.py)).

Either way, a third-party library that declares `torch` as a dependency pulls in the real one. Tier 2 therefore
means environments without PyTorch, which few users have.

The rest of this plan assumes Tier 1.

---

## 3. Where today's overhead is

### 3.1 By mode

From the 0.6.0 report, §7.1. RTX 5070, Guest on a Mac, LAN, RTT 4.0 ms. "Retained" is native ms divided by
reFLOP ms.

| Mode | Inputs | Median retained | Median overhead per step |
|---|---|---|---|
| Eager | resident | 10.85 % | 7.965 ms |
| Captured | resident | 56.88 % | 0.563 ms |
| Eager | uploaded each step | 2.43 % | 41.9 ms |
| Captured | uploaded each step | 2.80 % | 23.7 ms |

### 3.2 Eager overhead is a fixed price per recorded node

Eager, resident, batch 8. Node counts are the worker's (report §2.3).

| Workload | Nodes | Native ms | Eager ms | Overhead ms | Overhead per node |
|---|---|---|---|---|---|
| mlp | 47 | 0.214 | 2.119 | 1.905 | 41 µs |
| cnn | 74 | 0.498 | 3.585 | 3.087 | 42 µs |
| lora | 107 | 0.380 | 3.897 | 3.516 | 33 µs |
| attn | 282 | 0.821 | 10.97 | 10.15 | 36 µs |
| resnet18 | 355 | 2.309 | 17.46 | 15.15 | 43 µs |
| gpt | 506 | 2.004 | 19.42 | 17.42 | 34 µs |
| lstm (0.6.0 graph) | 2,032 | 0.543 | 72.45 | 71.91 | 35 µs |
| gru (0.6.0 graph) | 2,283 | 0.452 | 73.25 | 72.80 | 32 µs |

Across a 50-fold range of graph sizes the price is 32-43 µs per node. Batch size does not move it: eager LSTM
takes 72.45 ms at batch 8 and 73.48 ms at batch 128. So eager steps are bound by the client's recording, as
GH#109 already says.

The live suite's recording microbenchmark (b03 `recording`) agrees: 23-26 µs per op for long chains, 41-53 µs
for chains of 10-100 ops. The difference to 32-43 µs is everything else a real step does per node: autograd,
modules, view bookkeeping, encoding and hashing the graph.

### 3.3 What the client does for one op today

Read from [`tensor.py`](../../client/python/reflop/tensor.py) and
[`session.py`](../../client/python/reflop/session.py). Not profiled: profiling it is the next step of GH#109.

1. PyTorch's dispatcher reaches the `reflop` device and calls `RemoteTensor.__torch_dispatch__` in Python,
   converting the arguments to Python objects.
2. `_dispatch`: op name lookup, special cases, placement, whether the op writes or aliases.
3. `meta_cached`: build a cache key from every argument (dtype, shape, strides, offset), then create meta
   tensors for the outputs (`torch.empty_strided(..., device="meta")`). On a miss, run PyTorch's meta kernel.
4. `normalize` and `encoder.encode`: turn arguments into IR values.
5. `trace.record`: append the node.
6. `_wrap_outputs`: create a `RemoteTensor` and a `Storage` per output.
7. Around all of it, PyTorch's autograd creates a `grad_fn` for the op, and later calls back through steps 1-6
   for every backward op, on its own thread (ADR-053).

Most of these exist because the recorder sits inside PyTorch: it must accept what the dispatcher hands it, keep
a real PyTorch tensor object alive for every value, and let PyTorch's autograd drive.

### 3.4 Captured overhead is somewhere else

A captured replay runs no user Python and records nothing. Its overhead (median 0.56 ms) is:

- the request path, about 0.3-0.5 ms per step (GH#106): the worker runs an MLP step in 0.15-0.19 ms and the
  Guest sees 0.50-0.62 ms (2026-12-09: GH#106 closed; this was mostly the benchmark's sync every 20 steps plus
  the worker's CPU per execute, which ADR-117 halved for the MLP);
- the worker's Python loop per node on programs it does not replay as a CUDA graph;
- GPU time above native where a fused kernel is banned (ADR-051: LSTM and GRU keep 14-35 % of native in
  0.6.0);
- in the benchmark, one sync per 20 timed steps (RTT/20 ≈ 0.2 ms).

With RTT/20 removed, the report's captured overhead at batch 8 is 0.07 ms (cnn), 0.10 (autoenc), 0.13 (mlp),
0.24 (lora), 0.25 (attn), 1.33 (gpt), 1.54 (resnet18), 3.13 (lstm). None of it is on the client.

---

## 4. What a new recorder would cost per operation

A recorder that owns its tensor type does less per op: one Python call into the library, a shape and dtype
rule, one tape entry, one node, one small output object. No dispatcher round trip, no meta tensors, no second
thread.

Two assumptions, both to be measured by X2 (section 12):

| Recorder | Assumed cost per recorded node, all-in | Basis |
|---|---|---|
| Pure Python | **3-8 µs**; 5 µs used below | A handful of dict lookups, tuple builds and one `__slots__` object per op in CPython 3.12. For scale: the worker's measured PyTorch calls cost 3.1 µs (`add`) and 5.6 µs (`mm`) including the kernel launch (measured for GH#109) |
| With a small compiled core | **1-2 µs**; 1.5 µs used below | The Python call and the output object remain; the rest moves to C or Rust |

A warning against optimism: pure Python is not automatically fast. From memory, JAX's tracer costs tens of µs
per primitive. The 3-8 µs range holds only for a recorder kept deliberately flat.

"All-in" includes the backward pass. A client-side tape emits two to three nodes per forward op in total, each
at the same price. That is already inside "per recorded node".

---

## 5. Predictions per workload

**Model.** Execution is pipelined: the client records step N+1 while the server runs step N. In steady state the
slower stage sets the step time:

```text
step ≈ max(client stage, server stage)
client stage = nodes × cost per node
server stage ≈ today's captured step time for the same program
```

The captured step is the best available measure of the server stage: it is the same program with no client
work. The proxy assumes the worker treats a cheaply recorded eager step like a captured one, including CUDA
graph replay. That needs the step's Python numbers to stay fixed
([`cudagraphs.py`](../../server/worker/reflop_worker/cudagraphs.py): `WARM` identical executes), which a library
that owns its optimizers can arrange by keeping them in tensors. Where the worker would not record a graph, the
server stage is its normal path, which the report gives too (LSTM 9.7-10.5 ms instead of 3.9-5.0; MLP 0.34
instead of 0.15-0.19).

**Batch 8, resident inputs, ms per step.**

| Workload | Nodes | Native | Eager today | Captured today | reTorch, pure Python (5 µs) | reTorch, compiled (1.5 µs) | Speedup over eager today |
|---|---|---|---|---|---|---|---|
| mlp | 47 | 0.214 | 2.119 | 0.546 | 0.55 | 0.55 | 3.9x |
| autoenc | 41 | 0.256 | 3.055 | 0.550 | 0.55 | 0.55 | 5.6x (eager repeats are noisy) |
| cnn | 74 | 0.498 | 3.585 | 0.763 | 0.76 | 0.76 | 4.7x |
| lora | 107 | 0.380 | 3.897 | 0.823 | 0.82 | 0.82 | 4.7x |
| attn | 282 | 0.821 | 10.97 | 1.268 | 1.41 | 1.27 | 7.8-8.6x |
| resnet18 | 355 | 2.309 | 17.46 | 4.046 | 4.05 | 4.05 | 4.3x |
| gpt | 506 | 2.004 | 19.42 | 3.535 | 3.54 | 3.54 | 5.5x |
| unet | n/a | 1.464 | 10.73 | 2.509 | ≥ 2.51 | ≥ 2.51 | ≤ 4.3x |
| lstm (0.6.0 graph) | 2,032 | 0.543 | 72.45 | 3.867 | 10.2 | 3.87 | 7.1-18.7x |
| gru (0.6.0 graph) | 2,283 | 0.452 | 73.25 | 3.341 | 11.4 | 3.42 | 6.4-21x |

**Batch 128.**

| Workload | Native | Eager today | Captured today | reTorch (either) | Speedup |
|---|---|---|---|---|---|
| mlp | 0.217 | 2.182 | 0.497 | 0.50 | 4.4x |
| autoenc | 0.500 | 2.324 | 0.786 | 0.79 | 3.0x |
| cnn | 1.170 | 4.503 | 1.518 | 1.52 | 3.0x |
| lora | 0.445 | 3.919 | 1.041 | 1.04 | 3.8x |
| attn | 2.518 | 10.83 | 2.867 | 2.87 | 3.8x |
| resnet18 | 4.000 | 17.63 | 4.513 | 4.51 | 3.9x |
| gpt | 19.27 | 25.70 | 23.00 | 23.0 | 1.12x |
| unet | 21.22 | 25.54 | 22.88 | 22.9 | 1.12x |
| lstm (0.6.0 graph) | 1.731 | 73.48 | 5.019 | 10.2 / 5.02 | 7.2x / 14.6x |
| gru (0.6.0 graph) | 1.079 | 73.62 | 5.234 | 11.4 / 5.23 | 6.4x / 14.1x |

Reading the tables:

- **Median speedup over today's eager: about 5x at batch 8 and about 4x at batch 128.** The suite's own summary
  says the same from the other side: captured retains 56.9 % of native and eager 10.9 %, a factor of 5.2.
- With a 5 µs recorder the client stops being the bottleneck for every workload below about 500 nodes. A
  compiled core changes the result only for graphs of thousands of small nodes.
- GPU-bound steps gain 12 %. Their eager overhead was already small.
- The RNN rows are 0.6.0's graphs of ~2,000 nodes. 0.6.1 records one node per recurrent stack (ADR-077,
  ADR-078) and took eager LSTM at batch 128 from 121.6 to 4.9 ms in the sandbox. That gain came from fewer
  nodes, not from a cheaper recorder, and it is already shipped. For RNNs a rewrite now adds little.

---

## 6. Today's overhead against the new overhead

Per step, resident inputs. "Overhead" is reFLOP ms minus native ms.

| Component | Where | Today, eager | Today, captured | reTorch, eager | Does a rewrite touch it? |
|---|---|---|---|---|---|
| Recording | Client | 32-43 µs × nodes (1.9 ms for MLP, 17 ms for GPT, 72 ms for 0.6.0 LSTM) | 0 | 3-8 µs × nodes pure Python; 1-2 µs compiled (0.2 ms MLP, 2.5 ms GPT) | **Yes: 5-25x less** |
| Request path | Client, reflopd, worker | ~0.3-0.5 ms | ~0.3-0.5 ms | ~0.3-0.5 ms | No (GH#106) |
| Worker loop per node | Server | 5-12 µs × nodes on the normal path, hidden behind the client today | The same, or about 0 under a CUDA graph | The same as captured | No |
| GPU time above native | Server | Banned fused kernels | The same | The same | No |
| A host read (`.item()`) | Network | 1 RTT each | Not allowed inside a captured step | 1 RTT each | No |
| Upload per step | Link | Link speed | Link speed | Link speed | No |
| **Median overhead (0.6.0)** | | **7.97 ms** | **0.56 ms** | **about 0.6 ms** (predicted) | **About 13x less than eager today** |
| **Median retained** | | **10.9 %** | **56.9 %** | **about 40-57 %** (predicted) | |

After a rewrite the client is no longer the bottleneck in either mode. What remains is the same list for both,
and all of it is on the server or on the wire.

---

## 7. What compatibility cannot fix

A PyTorch-compatible API promises PyTorch's behavior. These costs are part of that behavior:

1. **`.item()`, `print(t)`, `if t > 0:` return real values.** Each is a round trip: 4 ms on this LAN, more on a
   WAN. A training loop that prints its loss every step runs at 1 / RTT steps per second at best, whatever the
   library.
2. **One request per step.** The loop is the user's Python `for`. The library cannot move it to the server
   (bounded programs: a `Repeat` or `While` construct in the IR, see
   [`research/network-latency`](../network-latency/PLAN.md) R1 and R2) without the user handing it over
   through a new call, which is no longer PyTorch's API.
3. **The user's own Python** between ops and steps runs every step.
4. **Views, in-place writes and aliasing** must behave as in PyTorch (`x[0] = 1`, `x.add_()`, `param.data`,
   `.grad` accumulation). The library must track them on the client as reFLOP does today; that work does not
   disappear, it gets cheaper.
5. **Server-side time**: the request floor, the worker's loop, banned fused kernels, worker start-up.
6. **Uploads** at link speed.

A compatible library can add opt-in extensions next to the PyTorch names (a capture decorator exists already; a
server-side loop could be another). The compatible part does not block them. It does not provide them either.

---

## 8. What owning the client would also allow

These are possible only when the library owns tensors, autograd, modules and optimizers. Sizes are estimates.

| What | Effect on the client | Effect on the server | Notes |
|---|---|---|---|
| Server-side autodiff: `backward()` becomes one request for gradients, and the worker derives the backward pass from the validated forward graph | Records only the forward pass: 2-3x fewer nodes. One causal attention call records 23 forward and 26 backward ops today | Fewer nodes to decode and validate. **The same kernels run**, so step time on the GPU does not change | Touches I4: backward kernels would run on server-derived inputs instead of validated ones. Needs the user's decision and an ADR |
| One node per module or optimizer step where the server has a fused op | Fewer nodes | Fewer kernels, which does cut server time | Already done where PyTorch lets reFLOP intercept: `reflop.sdpa`, recurrent stacks, fused optimizers. A rewrite makes it the rule instead of the exception |
| Steps that hash the same every time | Scalars such as learning rate and step count always travel as tensors | The worker's CUDA graphs apply to eager steps | Today this needs `capturable=True` optimizers and care |
| No PyTorch import | Seconds at start; hundreds of MB of install | None | Session open stays ~1.4 s: 1.3 s of it is the worker |
| No autograd thread, no `PrivateUse1` device | Removes ADR-053's failure modes and several entries of the Guest guide's "does not work" list | None | A robustness gain, not a speed gain |

Only the second row makes the server faster, and reFLOP is already taking it op by op. Rows one and three
reduce client cost and wire size, which after section 5 are no longer the bottleneck. So these add on the order
of 10 % on mid-size steps, not another multiple.

A rough check on that figure: GPT at batch 8 has 1.33 ms of captured overhead after RTT/20. If half of it is the
worker's per-node work and macro nodes halve that, the step goes from 3.5 to about 3.2 ms.

---

## 9. What it costs to build

1. **The API surface.** PyTorch has well over a thousand public functions and methods. reFLOP's opset has 592
   operators and covers the tested workloads through PyTorch's decomposition tables, which a rewrite would have
   to replace or port.
2. **Shape, dtype and stride rules for every op**, equal to the server's. Today PyTorch's meta kernels give them
   for free. A mismatch is caught by the worker and fails closed, so the risk is errors, not wrong results.
   `.stride()`, `is_contiguous()` and whether `view()` is legal all depend on them (ADR-087).
3. **A local CPU executor.** User code mixes local tensors with remote ones: `torch.tensor([...])`, collate
   functions, per-sample transforms, `.cpu().numpy()`. A compatible library needs every op twice: recorded for
   the server, and executed locally (on NumPy, most likely). Sending per-sample CPU work to the server instead
   would bring the round trips back.
4. **Autograd**: a tape and a derivative for every op, or server-side autodiff (section 8).
5. **PyTorch's semantics**, listed in section 7, item 4, plus hooks, `no_grad`, `state_dict`, random number
   streams that match PyTorch's, and reading `torch.save` files on the client.
6. **Parity tests** against real PyTorch for all of it, kept current with each PyTorch release.

One shortcut: PyTorch's `nn` modules, optimizers, schedulers and `DataLoader` are Python source under a
BSD-style license, which [`docs/PLAN.md`](../../docs/PLAN.md) §24 lists as compatible. Porting them instead of
rewriting them would remove a large part of items 1 and 5. It would also tie reTorch to PyTorch's internals at
one version. Vendoring is a licensing decision for the user (decision 3, section 14).

Prior attempts at a PyTorch-compatible API over another engine exist (from memory: MindSpore's MSAdapter,
OneFlow's `import oneflow as torch`, Jittor's compatibility layer). Their record is the long tail of section 2:
common models work, the ecosystem does not. CuPy's NumPy-compatible API is the success case, and it took years.

This is the largest item among the research ideas written so far. It competes directly with the bug and
performance queues.

---

## 10. Cheaper routes to the same gain

The gain is "eager recording gets cheap". Other ways to it:

| Route | Eager cost per node | Effort | Status |
|---|---|---|---|
| `reflop.capture` | 0 after two steps, for steps that qualify | None | Shipped. Its rules are the cost |
| Fewer nodes: one node per module where a fused op exists | Unchanged per node, far fewer nodes | Medium, per module | Shipped for attention, RNNs, optimizers |
| A native hot path inside today's client (GH#109) | Perhaps 8-12 µs. PyTorch's own dispatch, autograd node and tensor object remain | Medium to high | Open; needs a profile first |
| A cache of recorded steps keyed by a cheap signature | Near 0 on a hit | Medium | The closed view-cache PR (#50) was a narrower form |
| reTorch, pure Python | 3-8 µs | Very high | This plan |
| reTorch with a compiled core | 1-2 µs | Very high, plus wheels per platform | This plan |

The 8-12 µs for the native hot path is an estimate with no measurement behind it. If it holds, it would take the
median eager step to roughly 2-3x faster, about half of what a rewrite gives, for a fraction of the work.

---

## 11. Verdict

- **The gain is real but narrow.** About 4-5x on eager steps of small and medium models, about 1.1x on GPU-bound
  ones, nothing on captured steps or upload-bound ones.
- **It buys convenience more than speed.** The speed is already available through `reflop.capture`. A rewrite
  would let ordinary eager code have it without capture's rules.
- **It does not move the ceiling.** After it, every remaining millisecond is on the server or the wire: the
  request floor, the worker loop, banned kernels, reads, uploads. Those need server work whatever the client
  is.
- **A full compatible rewrite is not worth starting for performance alone.** The same engineering spent on the
  request floor (GH#106), deferred reads (GH#110) and bounded programs
  ([`research/network-latency`](../network-latency/PLAN.md)) improves both modes.
- **The sensible form of reTorch is a facade.** If a remote-native library
  ([`research/native-library`](../native-library/PLAN.md)) is built (a second frontend with no PyTorch: traced rather than recorded, functional state, explicit reads, emitting today's FlopIR to today's
  server), its recorder core is the expensive part. A Tier 1 `torch`-named layer over that core would then be
  an incremental cost, and it is what would let existing scripts use the core. Decide it after X2, not before.

---

## 12. How to check this

In order of cost. None of it is done.

1. **Profile today's per-op path** (GH#109's next step). Split the 23-26 µs among the seven steps of 3.3. This
   says how far the native hot path of section 10 could go, and whether its 8-12 µs is right.
2. **The X2 spike** (12.1). Build a recorder without PyTorch with a small `torch`-named eager front and measure
   µs per recorded node on the Mac. This tests the 3-8 µs assumption of section 4 directly.
3. **Check the server-stage proxy.** Send X2's recorded eager step and the captured step of the same model to an
   in-process worker and compare execute times, with and without a CUDA graph (X2's M6).
4. **Count the API a Tier 1 script uses.** A static count of `torch.*` names over the live suite's workloads and
   a few public training scripts, in the manner of
   [`spikes/s4_op_census.py`](../../spikes/s4_op_census.py). This sizes section 9, item 1 (X2's M9).

### 12.1 X2: a recorder without PyTorch

**Question.** What does one recorded node cost in a recorder that owns its tensor type? Is a client that never
imports PyTorch practical? The same spike is stage 0 of a remote-native library, so it answers that question
too.

**Hypotheses.**

- H1. Pure Python records a node for 8 µs or less, all-in (today: 32-43 µs per node in real steps, 23-26 µs in
  the microbenchmark).
- H2. With that recorder, an eager step of mlp and of the small transformer at batch 8 is within 10 % of today's
  captured step.
- H3. Import under 100 ms and an install under 5 MB, protobuf aside.
- H4. For the same model the recorder's graph is byte-identical to the PyTorch client's, so the server sees
  nothing new.

**Build** (`research/retorch/x2-recorder/`, per [`research/README.md`](../README.md); not imported by `client/`
or `server/`, not shipped).

1. **Core.** `Value` and `Node` records with `__slots__`. The op table from
   [`reflop/_opset_generated.py`](../../client/python/reflop/_opset_generated.py), which imports no PyTorch.
   Shape and dtype rules for the ~30 operators the two models need, written by hand. A tape that emits the same
   backward operators PyTorch's autograd records for these models (read them from a dump of the PyTorch
   client's graph).
2. **Encoder.** FlopIR through the generated protobuf modules (`reflop/_pb`), canonical order.
3. **Transport.** [`reflop/client.py`](../../client/python/reflop/client.py) imports no PyTorch today; reuse it,
   or an in-process worker for timing without a network.
4. **Front (a): `torch`-named and eager.** `Tensor` with operators, `nn.Linear`, `nn.LayerNorm`, `nn.Embedding`,
   `F.cross_entropy`, `F.scaled_dot_product_attention`, `optim.SGD`, `optim.AdamW`, `backward()`,
   `zero_grad()`. Enough to run the live suite's `mlp` and `attn` step functions with only the import changed.
5. **Front (b): traced.** Trace a step function once, replay it by hash.
6. A guard in every script: fail if `torch` is in `sys.modules`.

**Measurements.**

| ID | What | Today's value to compare |
|---|---|---|
| M1 | µs per op on a chain of 10, 100, 1,000 and 5,000 ops (b03 `recording`'s method) | 52.8, 41.0, 25.8, 23.2 |
| M2 | µs per recorded node, all-in, per workload: record, backward emission, encode, hash; server stubbed | 32-43 |
| M3 | The split of M2: call and argument handling, shape rule (hit and miss), tape entry, node append, output object, backward emission, encode, hash. By `cProfile` and by removing one stage at a time | Not known for the PyTorch client either: GH#109 |
| M4 | Import time (`python -X importtime`), installed size, RSS after import, for the spike and for the PyTorch client | — |
| M5 | Eager ms per step end to end against an in-process GPU worker, batch 8 and 128 | Eager and captured rows of the 0.6.0 report |
| M6 | Worker execute time for the recorded eager step against the captured program of the same model; whether the worker records a CUDA graph for it | Checks the proxy in section 5 |
| M7 | Traced front: trace time once, then ms per replayed step | `reflop.capture` |
| M8 | Canonical bytes and SHA-256 of the graph against the PyTorch client's; on a difference, a node-by-node diff | H4 |
| M9 | A static count of the `torch.*` names used by b01's workloads and a few public training scripts, in the manner of `s4_op_census.py` | Sizes a Tier 1 facade |

Run M1-M4 and M7-M9 on the Mac and on the Owner's CPU; M5 and M6 on the Owner's GPU.

**Checks.** Final losses bit-identical to the PyTorch client's on a CPU worker. Start both from the same
safetensors file of initial weights, so the two libraries' random number generators play no part.

**Gates.**

- G1: M2 at 8 µs or less: section 5 stands. Between 8 and 15: only with a compiled core. Above 15: the premise
  fails.
- G2: M5 within 10 % of captured at batch 8 for mlp and attn.
- G3: M4 within H3.
- G4: M8 equal, or every difference explained and harmless.

**Pitfalls.**

- `reflop/__init__.py` may pull in PyTorch lazily. Import submodules directly, or give the spike its own
  package.
- The protobuf backend (upb or pure Python) changes the encode cost. Record `api_implementation.Type()`.
- CPython 3.12 and 3.13 differ in call cost. Record the version; run both if available.
- Hand-written shape rules for 30 ops say little about the cost of 592. M3's "shape rule" line is the per-op
  price; M9 is the count.

**Ends with.** Go or no-go on a recorder core without PyTorch, and whether a `torch`-named facade over it is
worth designing (section 11).

### 12.2 Rules for the spike

- **Where the code lives.** Under this directory, as [`research/README.md`](../README.md) says. Raw output stays
  out of git. The spike drives the worker and the client from outside: it does not edit `server/worker/`,
  `proto/`, `opset/` or the generated files.
- **Servers.** Worker-only timing uses an in-process worker (`reflop.device(local="cpu")` or `local="cuda"`).
  Request-path timing uses a throwaway reflopd (`E2E_LOCAL=1` with a throwaway `E2E_OWNER_HOME`, see
  [`benchmark/README.md`](../../benchmark/README.md)). Never the Owner's live reflopd.
- **Machines.** The Mac for everything that needs no GPU. The Owner workstation (RTX 5070) for GPU timing.
  Before timing there, check `nvidia-smi` and `uptime`; if the GPU is busy, stop and ask the user. Desktop load
  on that machine slows the worker noticeably, so a loaded machine invalidates a run.
- **Timing method.** Warm up until the worker has settled its CUDA graph decision (at least 20 steps). At least
  5 repeats of at least 200 steps; 2,000 steps for steps under 1 ms. A device sync at the start and the end of a
  timed block, not per step. Alternate the variants (A, B, A, B) and discard the first replay after a switch.
  Report median, minimum, maximum and the raw repeats. To time another version of the client or worker, copy
  the package to a directory and point at it; do not `git stash` under a running test.
- **Correctness before speed.** A faster variant with different results is not a result.
- **Gates are fixed before the run.** A missed gate is recorded as firmly as a passed one, in
  `research/retorch/FINDINGS.md`, so the idea is not proposed again without new evidence. The spike ends with a
  question for the user, not with a merge.

---

## 13. Assumptions and unknowns

- The recorder costs in section 4 are assumptions. If a pure-Python recorder turns out at 15 µs, the speedups in
  section 5 fall to 2-3x for the larger graphs, and the compiled core becomes necessary.
- Node counts come from captured programs. An eager step of the same model may record somewhat more.
- The server-stage proxy assumes eager steps reach the worker's CUDA graph path. Where they do not, small steps
  land between the two values quoted in section 5.
- All numbers are one machine pair, one LAN, 0.6.0. The eager rows had 3 repeats and some are noisy (the report
  says so). 0.6.1 changed the RNN rows. Retake the baselines on the current release before X2 compares
  against them.
- Nothing here accounts for a local CPU executor slower than PyTorch's. Data pipelines that do heavy tensor work
  on the client could get slower under reTorch.
- Names of other projects and their results are from memory.

---

## 14. Decisions for the user

None of these is decided.

1. **Whether to run X2 at all.** It is the cheapest test of the central assumption and runs on the Mac without a
   server change. Everything else in this plan waits on it.
2. **Facade or nothing.** After X2: build a Tier 1 `torch`-named layer over a remote-native recorder core, or
   keep the PyTorch frontend only and put the effort into the native hot path (GH#109) and the request floor
   (GH#106).
3. **Vendoring PyTorch's Python source** (`nn`, `optim`, schedulers, `DataLoader`) under its BSD-style license,
   pinned to one version, instead of rewriting it.
4. **The name.** "reTorch" contains another party's trademark (`docs/PLAN.md` §24). Pick a public name before
   anything ships under it.
5. **How scripts reach it.** `import retorch as torch` (explicit, one line per file) or an import hook in
   `reflop run` that maps `torch` for one run (transparent, but surprising when the real PyTorch is also
   installed).
