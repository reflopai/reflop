# Server-side autodiff: the worker derives the backward pass

Could the client send only the forward graph and ask for gradients, so that the server derives the backward pass
itself? And once the server owns the backward pass, could it change the schedule so a program fits the GPU it
lands on?

Status: plan written 2026-12-05 against 0.6.1, moved here 2026-12-08; nothing built, nothing measured for it.
Judged payoff high, effort high, security review high: it changes the argument for I4, so it needs the user's
decision and an ADR before any code.

## 1. Server-side autodiff

**What.** The client sends the forward graph and says "gradients of output `k` with respect to these inputs".
The worker derives the backward pass itself.

**Why.** Today PyTorch's autograd runs on the client and records every backward op (ADR-053). Three costs
follow:

1. The client records and encodes two to three times as many nodes. One causal attention call records 23
   forward and 26 backward ops today.
2. The wire opset contains the `*_backward` operators, and a hostile client can send one with inputs that match
   no forward pass. ADR-032, ADR-040, ADR-042 and ADR-056 each exist to check backward inputs against a forward
   that the server never saw.
3. The server cannot trade memory for compute, because the backward graph arrives fixed (section 2).

If the server derives the backward pass, the indices and saved values a backward kernel reads were produced by
the server's own forward. They are consistent by construction. The backward operators could then leave the wire
opset for clients that use this mode.

**How.** The worker already runs PyTorch. It can run the validated forward with gradients enabled and call
PyTorch's autograd, which is trusted code working on a validated graph. PyTorch supports recording forward,
backward and optimizer step in one CUDA graph.

**Security.** No client bytes become code. The new risk is that autograd launches kernels the validator did not
list one by one. The argument for I4 becomes "inputs are server-derived" instead of "inputs were checked"; that
argument needs review per operator, and an ADR. X3's inventory (section 3) is that review.

**Gain.** Fewer nodes to record, encode, decode and validate; backward operators leave the attack surface. **The
same kernels run**, so step time on the GPU does not change. [`research/retorch`](../retorch/PLAN.md) section 8
estimates the client side: 2-3x fewer recorded nodes.

**Fit.** Natural for a remote-native library ([`research/native-library`](../native-library/PLAN.md)), where
`grad` is a request to the server. Hard for the PyTorch frontend, where PyTorch's own autograd expects to
drive.

## 2. Programs that fit the GPU they land on

**What.** When a program's peak memory exceeds the VRAM the Owner allows, the server changes the schedule instead
of failing: it stores fewer activations and recomputes them during the backward pass. The math and the results
are the same; the run is slower.

**Why reFLOP can.** V5 already computes peak memory by liveness analysis before allocation. With section 1 the
server owns the backward pass and may reorder it. The literature calls this rematerialization (Checkmate,
Dynamic Tensor Rematerialization).

**Gain.** A Guest's script runs on a 12 GB card and on a 24 GB card without edits. On a shared GPU, more Guests
fit. Judged payoff medium-high, effort high, security review medium; it needs section 1.

**Security.** Rewrites happen on an internal plan after validation, as server-side graph rewrites already
require. The transformed plan needs its own peak-memory check.

(The other half of this idea, a static memory arena for programs that already fit, needs no server-side
autodiff and is tracked as a performance item, not here.)

## 3. X3: server-side autodiff in a local worker

Not run yet. Shared rules for spikes are in [`research/README.md`](../README.md).

**Question.** If the worker derives the backward pass, how much smaller is the wire graph, is the step as fast,
and can every backward kernel's inputs be shown to come from the server's own forward?

**Hypotheses.**

- H1. Nodes on the wire fall by 2x or more; registration time (decode and V1-V5) falls with them.
- H2. The step is not slower (within +-3 %), on the normal path and as a CUDA graph of forward, backward and
  optimizer together.
- H3. Gradients equal the client-autograd path's: bit-identical on CPU where the same kernels run, otherwise
  within 1e-6 relative with each difference explained.
- H4. Every backward kernel PyTorch's autograd launches reads only values the server computed, or Guest values
  that a forward check already covered.

**Build** (`research/server-autodiff/x3-autodiff/`).

1. From the PyTorch client, dump for each workload:
   - `P`: the full captured step (forward, backward, optimizer);
   - `F`: the same step's forward only, ending at the loss;
   - `O`: the optimizer subgraph, with parameters, gradients and state as inputs.
2. Path A (today): register and execute `P`.
3. Path B: register `F` and `O`. A driver in the spike runs `F`'s nodes through the executor with gradients
   enabled and the parameters as leaves, calls `torch.autograd.grad(loss, params)`, and feeds the gradients to
   `O`. The driver is outside the worker; it shows what a worker feature would do.
4. Record path B's whole step into a CUDA graph and replay it.
5. One profiler pass per workload over path B's backward, listing every kernel it ran.

**Workloads.** mlp; cnn with max pooling (indices saved by the forward); resnet18 (batch norm updates buffers in
the forward); lora (few leaves need gradients); attn and gpt (`reflop.sdpa` has its own backward op today); a
model with an embedding (index input from the Guest) and `nll_loss` (labels from the Guest). The recurrent stack
ops are left out at first: they carry their own backward nodes (ADR-077).

**Metrics.** Nodes and bytes on the wire, A against B. Registration time. Execute time on the normal path.
Execute time as a CUDA graph. Peak device memory from the allocator. V5's estimate against the real peak for B:
the estimator has no model of what autograd saves, so record the gap. Gradient differences.

**The inventory.** This is the security deliverable, and the input to the ADR. One row per backward kernel seen:

| Column | Content |
|---|---|
| Kernel | The operator autograd ran |
| Index-like inputs | Which arguments select memory |
| Origin | Saved from the server's forward, or supplied by the Guest |
| Forward check | The validator that covered the same value in the forward |
| Verdict | Safe by construction / safe through the forward check / unknown |
| Today | The ADR that checks the same kernel on the wire (040, 042, 056, ...) |

**Gates.**

- G1: 2x fewer nodes on at least 4 of the 6 workloads.
- G2: B within +-3 % of A, or faster, in both modes.
- G3: gradients as in H3.
- G4: the inventory has no "unknown" row. One "unknown" stops the idea until it is resolved.

**Pitfalls.**

- The worker calls kernels with gradients off today. The spike must turn them on in its driver, not in the
  worker.
- reFLOP's own operators (`natives.py`) are built from PyTorch ops. They differentiate only if nothing in them
  detaches. List the ones that do.
- In-place execution on donated buffers breaks autograd's version checks. Run B with donation off and record
  what that costs.
- Autograd keeps activations by its own rules. Memory may rise against the explicit graph, whose liveness the
  worker controls.
- Batch norm's running statistics, autocast, double backward and hooks: note the behavior; double backward and
  hooks are out of scope.

**Order.** After the X2 spike of [`research/retorch`](../retorch/PLAN.md): X2's forward-only graphs help. The
inventory runs on CPU; only the timing needs a GPU.

**Ends with.** The numbers, the inventory and the decision below.

## 4. Decision for the user

May the worker run PyTorch's autograd over a validated forward graph, so that backward kernels are launched with
server-derived inputs instead of validated ones? Not decided. It blocks sections 1 and 2.

## 5. Prior art to read

From memory. Verify each before quoting it, and check the license before reading code closely.

| Topic | Where to look | For |
|---|---|---|
| Memory and compute trade | Checkmate (Jain et al.), Dynamic Tensor Rematerialization (Kirisame et al.) | Section 2 |
| Functional autodiff as a transform | JAX `grad`, `vjp` | Section 1, and the client-side alternative |
