# Several GPUs for one model: research plan

Can a Guest fine-tune a model that does not fit one GPU by spreading it over every GPU they have paired, with
one call, and without reflopd treating a multi-GPU run differently from single-GPU runs?

Status: plan written 2026-12-10 against `d7b2299` (after 0.7.4); nothing built, nothing measured for it. The
user chose the direction on 2026-12-10: the goal is **fitting** models, not speed. It moves toward PLAN N3 ("v1
is single server, single GPU"); the user accepted that.

Related: [multi-owner](../multi-owner/PLAN.md) (several Owners, Owner-to-Owner transfer, loosely coupled
training), GH#164 (moving a checkpoint through the client; done by hand, ADR-151), GH#165 (fan-out of independent jobs).

## 1. The problem

A Guest with three paired GPUs, all free, cannot fine-tune a model that needs more memory than one of them.
Measured on one RTX 5070 (12 GB) in the 2026-12-10 LLM study ([`benchmark/llm-lora`](../../benchmark/llm-lora/README.md)):
Qwen2.5-3B LoRA at batch 4 × 512 tokens ran out of memory natively, and the 3B models and Qwen3-4B were not run.
Full fine-tuning of Qwen2.5-0.5B peaks at 7.8-9.3 GB on reFLOP since buffer donation (ADR-120), so full
fine-tuning of anything above about 1B parameters does not fit a 12 GB card.

The goal: the same training script, plus one line, uses every paired GPU, and the model's weights, gradients,
optimizer state and activations are spread over them. Speed is secondary: the run must work, and cost as little
as possible over a single GPU large enough to hold the model.

## 2. What exists today

Read from the code at `d7b2299`.

| Piece | Today | Where |
|---|---|---|
| Pairing | Each GPU is its own pairing, with its own identity (`alice@<gpu-uuid>`), its own Ed25519 key on the client and its own quotas, even when the GPUs share a machine and a reflopd | ADR-047, ADR-101; `auth/identities.go` (`Identity.GPUUUID`) |
| Sessions | `reflop.device(i, server=name)` opens session `i` on any pairing. One session is one worker on one GPU | `api.py` `device()`; `server.go` (`uuids = []string{slot.GPU.UUID}`) |
| Device model | Every reflop tensor reports `reflop:0` to PyTorch; the client tracks each tensor's session in its `Storage`. User code sees one device | ADR-015 |
| Moves between sessions | `x.to(reflop.device(j))` fetches to the client and uploads to session `j` (`_move_raw`). With a gradient it is an autograd function, so the gradient goes back (`_MoveSession`) | `tensor.py:1459-1485` |
| Ops mixing sessions | Raise, except 0-dim tensors, which are moved into the session holding the larger tensors (for `clip_grad_norm_`). A tensor that needs a gradient, or that the op writes or returns a view of, is never moved | `tensor.py` `_cross_session` |
| New tensors inside an op | Land in the op's session, so `zeros_like(param)` (optimizer state) stays with its parameter | `tensor.py` `_session_for` |
| New tensors in backward formulas | Land in the session of the `.backward()` call's root (ADR-053) | `tensor.py` `_session_for`, `_backward.py` |
| Optimizers | Group tensors by device and dtype (`_group_tensors_by_device_and_dtype`). All reflop tensors are `reflop:0`, so one foreach call gets the parameters of every session and would raise | `torch/optim/optimizer.py` |
| Capture | A step that records work in more than one session stays eager. A move between sessions reads on the host, which splits the capture ("sync") | `capture.py` (`used`, `split`) |
| Memory the client can see | Each GPU's total memory (`DeviceInfo.total_memory_bytes`) and the identity's device memory quota (`quota_device_memory_bytes`); not the memory free right now | `capabilities.proto` |
| A worker with several GPUs | The supervisor takes a list (`Spec.GPUUUIDs`, joined into `CUDA_VISIBLE_DEVICES`, a device node per GPU), but the session always passes one; `WorkerInit` and the graph IR carry one device | `supervisor.go`, `server.go`, `graph.proto` |
| Passing files to a worker | reflopd passes descriptors on the worker's fd channel for datasets (`DatasetOpen`) and snapshots (`SnapshotWrite`, `SnapshotRead`) | `worker.proto`, `main.py` `recv_fds` |

So model parallelism with backward already runs today, by hand and in eager mode only: open one session per GPU,
put layers on each, move activations with `.to()`. What is missing is automatic placement, the operations that
mix sessions, capture, and a fast path when the GPUs share a machine.

## 3. Design: the client spreads the model, reflopd sees ordinary sessions

### 3.1 The call

```python
model = reflop.spread(model)          # every online GPU pairing; or gpus=["a", "b"]
x = batch.to(reflop.device())         # inputs go to the first GPU
loss = model(x).loss                  # the step is unchanged
```

`reflop.spread(model, gpus=None, reserve=...)` opens a session on each chosen GPU pairing, decides where each
parameter lives, uploads it there, and returns the model. The training script is otherwise unchanged: every
tensor still reports `reflop:0` (ADR-015), so code written for one device runs as it is. A `multi=True` flag on
`reflop.device()` alone was considered and set aside (section 7): placement must see the whole model to split it
evenly, and `model.to(dev)` hands the client one tensor at a time.

### 3.2 Placement: by memory, at load time

The split is decided when the model is placed, not when a step is captured: the weights must be on a GPU before
the first step, and moving them per capture would cost a full upload every time.

- **Unit.** Never split inside a block. `spread` walks the module tree in registration order and treats each
  repeated block (the entries of a `ModuleList` of identical blocks, as in every transformer) as one unit; the
  modules before and after the blocks (embeddings, final norm, head) are units of their own.
- **Size of a unit.** Its parameter bytes, plus, for each parameter that requires a gradient at the time of the
  call, its gradient and optimizer state. `requires_grad` tells full fine-tuning from LoRA (a frozen base needs
  neither), so `spread` must be called after PEFT is applied. Optimizer state assumes AdamW (two tensors per
  parameter, in the parameter's dtype), the common case; a `optimizer="sgd"` hint lowers it.
- **Budget per GPU.** The smaller of the GPU's total memory and the identity's device memory quota, less a reserve
  for activations, the CUDA context and the math libraries' workspaces (`reserve`, a fraction; default to be
  measured in X6).
- **Assignment.** Consecutive units fill GPU 0, then GPU 1, and so on, balanced by memory (not by compute: with no
  micro-batching the GPUs run one after another, so compute balance buys nothing). Inputs go to GPU 0, which holds
  the first block. If the model does not fit all budgets, `spread` refuses before uploading anything.
- **Tied weights** (embedding and output head sharing one tensor) stay where the embedding is. The head's matmul
  then moves the last hidden state back to GPU 0: one extra crossing, small next to the logits it avoids moving.
- **Mixed hosts.** When the GPUs sit on several machines (section 4), the cut between machines goes where the
  fewest bytes cross: one cut in a pipeline.

### 3.3 Eager: operations follow the weights

When an op mixes sessions, the client moves the smaller tensors (activations, masks, labels) to the session that
holds the largest one (usually a weight), and runs the op there. What changes in `tensor.py`:

- `_cross_session` moves tensors that need a gradient too, through `_MoveSession`, so the gradient goes back.
- An op that writes into a tensor of another session (`dst.copy_(src)`, `x[i] = y`) moves the source to the
  destination's session, never the destination.
- List ops (`_foreach_*`, `_fused_adamw_`) whose lists span sessions are split into one call per session.
  Optimizers group by device, and every session is `reflop:0`, so without this an optimizer step over a spread
  model raises.
- Tensors made outside any op (`torch.zeros(..., device=dev)`, attention masks) go to GPU 0 and move on use.
- Backward formulas that create tensors put them in the root's session (ADR-053), which after `spread` is the GPU
  holding the loss, not the one whose op needs them. Each such tensor then costs a move. X6 counts them; if they
  matter, the backward context also records the session of the node being run.
- RNG: each session has its own generator. Dropout in a spread model draws different numbers than in a single
  session, so a spread run is a valid run, not a bit-identical one, unless dropout is off.

Each crossing in eager mode is a fetch and an upload: the client waits for the first, so eager runs lose their
pipelining at each boundary.

### 3.4 Capture: a chain of per-GPU plans

A captured spread step becomes several programs, each an ordinary registered graph in one session, joined by
moves: forward on GPU 0, 1, 2, backward on 2, 1, 0, then each GPU's optimizer update. `capture.py` records each
session's trace between moves as a segment, and the replay sends the segments and the moves in order. reflopd and
each worker see what they see today: graphs, executes, uploads and fetches, and each segment can be a CUDA graph
(ADR-076). This is the largest piece of client work. Without section 4, every move in the replay waits for its
fetch, so a captured spread step has one round trip per crossing.

### 3.5 Uploads, checkpoints, failures

- Each weight is uploaded once, to the GPU that owns it: the same bytes as a single-GPU run.
- `reflop.resume` and checkpoints work per session today; `spread` needs one call that saves and restores all of
  them, with the placement recorded so a resumed run puts each tensor back on the same GPU.
- One lost session fails the run. If an Owner pauses one GPU (`pause --now`), the step waits there.

## 4. Same machine: a direct move between linked sessions

Two GPUs in one machine are joined by PCIe (PCIe 4.0 ×16 is about 25 GB/s each way, PCIe 3.0 ×4 about 4 GB/s);
the Guest's link is 0.1-1.25 GB/s. Today a move between them still goes down to the Guest and back up. The user's
idea (2026-12-10): when the GPUs share a reflopd, do the move there.

### 4.1 The chosen design (the user's choice, 2026-12-10)

Keep one worker per GPU, unchanged. Add a server-side move between two sessions that the same client has linked.

1. **Detection by server key.** The client spots pairings on the same reflopd by their pinned server key
   fingerprint (`ServerEntry.fingerprint`, checked in every TLS handshake). Equal fingerprints mean the same
   daemon, with certainty. Addresses and ports were rejected: one host has several addresses (LAN, Tailscale),
   and one address can be a NAT that forwards ports to different machines. reflopd confirms: both GPUs are its
   own.
2. **Linking (option b).** The pairings stay separate, as today. `spread` asks session A for a link token
   (random, single use, short-lived, bound to session A), and opens session B with it on B's own authenticated
   connection. reflopd records the link {A, B}; it audits the event. Moves are allowed only between linked
   sessions, and only within one reflopd.
3. **Transfer.** The client sends `Export{handle, transfer id}` on session A and `Import{transfer id, new
   handle}` on session B. reflopd creates a memory file (memfd) sized to the tensor, passes it to worker A on
   the fd channel (as for `SnapshotWrite`), A copies the tensor into it (device to host), reflopd passes the same
   file to worker B (as for `DatasetOpen`), and B copies it to its GPU and binds the new handle. Each worker
   handles its requests in order, so the export runs after A's earlier work, and B's import blocks B's queue
   until the file arrives; the client's own order guarantees there is no cycle. The file counts against the host
   RAM rail while it exists; reflopd can keep a small pool of them.
4. **No waits on the client.** A transfer needs no value on the client, so the client sends A's execute, the
   transfer and B's execute without waiting. Crossings then cost no round trips, in eager mode too, and a
   captured spread step replays with about one round trip, as on one GPU (section 3.4's waits disappear).
5. **Mixed hosts.** Pairs on one reflopd use transfers; pairs on different machines fall back to the client's
   fetch and upload (section 3).

What reflopd learns is only that two sessions are linked and that a tensor moves between them. It never runs a
computation on two GPUs; each worker stays single-device, with its validation, memory estimates, quotas, CUDA
graphs, buffer donation and checkpoints unchanged.

### 4.2 Why linking is safe

A client that holds both sessions can already move any tensor from A to B by fetching it and uploading it.
A transfer gives it no new capability, only speed. The link token proves the client holds both sessions:
someone who holds only one cannot link it to a session of theirs, even if the Owner gave both pairings the same
name (names are labels; two "alice" identities may be two people). Points for the threat model:

- I8 (isolation between identities): data moves between two identities' sessions only when one client holds
  both, which it could already do through itself. Datasets and snapshots stay with their identity.
- The memfd is created by reflopd, sized from a handle's known size (not from a client-supplied number), passed
  to exactly two workers, and closed after the import; a worker never names another worker or session.
- Owner control: whether an Owner can turn links off (`allow_session_links`) is open (section 8).
- Quotas: transfer bytes do not cross the Guest's link, so the upload bandwidth quota does not apply; whether
  they count toward anything is open.

### 4.3 Expected cost (estimates, not measured)

Per crossing of a 16 MiB activation (hidden size 4096, batch 4 × 512 tokens, bf16):

| Path | Time per crossing |
|---|---|
| Through the client, 1 Gbit/s | about 270 ms plus 2 round trips |
| Through the client, 10 Gbit/s | about 27 ms plus 2 round trips |
| reflopd relaying through today's upload path (about 1.5 GB/s, U1) | about 11 ms |
| memfd between two workers (device to host, host to device) | about 3-5 ms |
| Direct GPU-to-GPU copy (data-centre cards, NVLink) | under 1 ms |

GeForce cards (the 40-series, the RTX 5070) have peer-to-peer copies over PCIe disabled; native PyTorch with NCCL
also stages through host memory on them. On consumer cards the memfd path is close to what native multi-GPU
does. (From memory: verify on the test rig.)

Per step, with three GPUs in a pipeline (2 cuts, forward and backward: 4 crossings), against one GPU large
enough to hold the model, whose captured step takes 1-3 s:

| Setup | Added per step | Slower than one big GPU |
|---|---|---|
| Same machine, transfers | about 15-20 ms, no round trips | about 1 % |
| Client path, 10 Gbit/s | about 0.1 s plus 8 round trips | about 1.05-1.1× |
| Client path, 1 Gbit/s | about 1.1 s plus 8 round trips | about 1.4-2× |
| Client path, 100 Mbit/s | about 11 s | 5-10× |

The GPUs run one after another in all of these, so no setup is faster than one big GPU. Later, with transfers
that need no waits, GPU 0 can start micro-batch 2 while GPU 1 runs micro-batch 1 (GPipe-style pipelining): a
real speedup, out of scope here.

## 5. Out of scope

- Data parallelism and tensor parallelism. Both move gradients or partial results every step: through the
  client that is 10-100× slower for full fine-tuning (1 GB of gradients at 1 Gbit/s is about 16 s per step per
  GPU), and even through transfers about 0.2-0.4 s per GB. Revisit only with design (i) of section 7.
- Several Owners training one model: [multi-owner](../multi-owner/PLAN.md) section 2.
- Automatic micro-batch pipelining (section 4.3).

## 6. Spike X6

Prove the client half first (it is needed in every case), then the transfer.

**X6a, client only (no server change).** `research/multi-gpu/spread/`: a prototype of `spread`, the op-following
moves, the per-session split of list ops, and the chained capture, driving the client from outside as the spike
rules require. Runs against throwaway reflopds.

- With one GPU: two throwaway reflopds on this machine's one GPU (different server keys), each identity given a
  device memory quota (for example 2 × 5 GB on the 12 GB card) so that a model that needs more than 5 GB fits
  only when spread. `reflop pair` refuses a second pairing of the same GPU (`client.py` `_check_not_paired`,
  ADR-047), so the spike writes both pairings into one scratch client home itself, as
  `benchmark/per-latency/lab.py` already edits `servers.json`; the check runs only when pairing. Workload:
  Qwen2.5-1.5B LoRA at batch 4, as in `benchmark/llm-lora`.
- Gates: the run trains where one quota alone refuses it; with dropout off, the losses match a single-session run
  of the same model bit for bit (same GPU, same kernels); per-step overhead within 20 % of section 4.3's model
  through `delay_proxy.py` at 1 and 10 Gbit/s; count of backward-formula moves (section 3.3).

**X6b, transfers (server prototype on a spike branch, never merged as is).** Two pairings of one throwaway
reflopd. On this machine both can name the one GPU (two invites to GPU 0, merged into one client home as in
X6a), which tests correctness, linking and the memfd path's cost; a second GPU is needed to test two devices.

- Gates: same losses as X6a; a captured spread step at 50 ms round trip within 5 % of a single-session step of
  the same model (that is, crossings cost no round trips); link refusal cases (no token, reused token, a session
  of another reflopd, a session that is not linked) each tested.

**Test rig for two real GPUs.** Anything that runs reflopd today
([`docs/OWNER_GUIDE.md`](../../docs/OWNER_GUIDE.md) "Requirements"):

| Part | Minimum | Why |
|---|---|---|
| GPUs | 2 × NVIDIA Turing or newer (sm_75+: GTX 1650/1660, RTX 20xx), driver ≥ 580 | The CUDA 13.2 runtime; Maxwell to Volta fall back to PyTorch 2.14.1 + CUDA 12.6, a different runtime from the rest of the tests |
| Better GPUs | 2 × Ampere or newer (RTX 3050 8 GB, RTX 3060 12 GB) | The worker offers bfloat16 only on compute capability 8.0+ (`core.py` `device_info`), and the fused attention kernels need it too: the LLM workloads run in bf16 |
| Motherboard | Two PCIe ×16 slots, physically spaced for two cards; the second may be ×4 electrically (through the chipset) | Even PCIe 3.0 ×4 (about 4 GB/s) is far above the network paths it is compared with |
| CPU | x86_64 or aarch64, 4 cores, AVX2 (any CPU since about 2013; PyTorch's x86 builds may need AVX2: not verified) | One core per worker, one for reflopd and the system |
| RAM | 16 GB (8 GB works with `reflopd rails set --ram 2GiB --force`) | Each worker holds PyTorch and a CUDA context on the host; the default RAM floor keeps 4 GB for the Owner; `pause --now` needs free RAM equal to the GPU memory it moves |
| Disk | 128 GB SSD | Runtime about 5 GB (plus about 3 GB of download cache), the disk rail keeps max(10 %, 20 GB) free, plus the OS and the models |
| Power | Enough for both cards (two 75 W cards that take power from the slot, such as the GTX 1650, run on a 400 W supply) | |
| OS | Linux with Landlock (kernel 5.13+, for example Ubuntu 22.04 or 24.04), run without a desktop | reflopd refuses Guests without Landlock and seccomp; a desktop session can hold GPU memory |

## 7. Alternatives and rejected ideas (2026-12-10)

- **(i) One worker owning several GPUs, shown to the client as one large device.** The user's first sketch.
  Rejected for this goal: the worker, `WorkerInit`, the graph IR (one device per graph), validation, memory
  estimates, quotas, CUDA graphs, buffer donation and checkpoints all assume one device, so it is a structural
  rewrite. It would also place tensors twice: `spread` on the client and the worker on the server. It only pays
  off for data or tensor parallelism (direct GPU copies, collectives), which are out of scope. Keep it as the
  route if those ever become goals.
- **(a) One invite for several GPUs** (one identity, one key, several GPUs in scope). Simpler to prove "same
  Guest", but it changes the one-pairing-per-GPU model (revocation, usage, quotas, `reflop use`, `reflop status`)
  and makes existing Guests pair again. It would not make ordinary runs use several GPUs (a scope is a
  permission, not an allocation), which was the user's first concern. Rejected for (b).
- **Detecting the same machine by address and port.** Unreliable both ways (section 4.1). Rejected for the
  server key fingerprint.
- **Splitting the graph when a step is captured, by GPU capability.** The weights must already be placed before
  the first step, so the split is decided at load time by memory, and capture follows it (section 3.2).
- **Only a `multi=True` flag on `reflop.device()`.** Placement would see tensors one at a time and could not
  balance the model or tell full fine-tuning from LoRA. Rejected for `reflop.spread(model)` (the user's choice,
  2026-12-10).

## 8. Decisions for the user

Made on 2026-12-10: the goal is fitting models; `reflop.spread(model)`; design (ii) for GPUs on one machine;
detection by server key; linking by token (b).

Open:

1. Can an Owner turn session links off, and is the default on?
2. Do transfer bytes count toward any quota or usage figure?
3. The default `reserve`, from X6a's measurements.
4. Whether a moved tensor's gradient-path behaviour (backward formulas in the root's session, section 3.3) is
   fixed before or after X6a.
5. Whether to buy the two-GPU rig (section 6) before X6b, or prototype X6b on the one GPU first.
