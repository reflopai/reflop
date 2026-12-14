# Many Owners: moving jobs and training across GPUs

Can one Guest's work move from one Owner to another without going through the laptop, and can several Owners
train one model together?

Status: plan written 2026-12-05 against 0.6.1, moved here 2026-12-08; nothing built, nothing measured for it.
Owner-to-Owner transfer: judged payoff medium-high, effort high, security review high (a new attack surface).
Loosely coupled training: research. Both move toward a v1 non-goal (PLAN N3, no multi-GPU), so the direction is
the user's decision first.

The client-side parts of multi-GPU work need no new trust and are not here: fan-out of independent jobs over
several Owners (GH#165), and moving a checkpoint through the client (fetch from A, upload to B). The latter is
done by hand, with no reFLOP command (GH#164, ADR-151; Guest guide, "Moving a run to another Owner").

## 1. Owner-to-Owner transfer

**What.** A job moves from Owner A to Owner B: when A pauses for the Owner's own work (`reflopd yield --auto`),
when A goes offline, or when B is faster.

**Why reFLOP can.** A checkpoint is safetensors plus RNG state plus graph hashes (ADR-028, ADR-029, ADR-061).
Nothing in it belongs to A's process or driver. Capability negotiation (PLAN §14) says whether B can run the
program.

**Stages.**

1. Portable checkpoints through the client: fetch from A, upload to B. No new trust. Slow on a home uplink (1 GB
   at 10 MB/s is 100 s). Decided 2026-12-14 (GH#164, ADR-151): no reFLOP command. The Guest resumes on A,
   downloads the state with `reflop.fetch` and loads it on B; the Guest guide shows how.
2. Direct transfer: the Guest gives A and B a one-time token and a key; B pulls the encrypted checkpoint from A.
   This opens a server-to-server path that does not exist today: new attack surface, and a threat-model pass
   before anything else. **This stage is this topic.**

**Limits.** Different GPUs give different last bits. A migrated run is a valid continuation, not a bit-exact one.

## 2. Loosely coupled parallel training

**What.** `N` Owners each run `H` local steps of the same program on different data shards (one bounded program
each, [`research/network-latency`](../network-latency/PLAN.md) R1), then the parameters are averaged, then again.
This is local SGD, the method federated averaging uses.

**Honest arithmetic.** Each round moves the model once per Owner. A 25 M parameter model is 100 MB in float32. At
100 Mbit/s that is 8 s. If a round is 500 steps of 100 ms, compute is 50 s and communication adds 16 %. Through
the client's uplink it would be far worse, so this needs section 1's direct path, or small trainable state. LoRA
adapters are a few MB: parallel LoRA fine-tuning across friends' GPUs is the realistic first case.

**Status.** Research. Convergence depends on `H` and on how the data is split. Synchronous data-parallel training
over the internet is not proposed: gradients every step do not fit a WAN. Needs bounded programs and section 1.

## 3. Decisions for the user

1. **Scope.** PLAN N3 (no multi-GPU) and N6 (no production serving) are non-goals for v1. Fan-out, portable
   sessions and loosely coupled training move toward N3. Is that the direction?
2. **Owner-to-Owner transfer.** Should a server-to-server path ever exist (section 1, stage 2)?

## 4. Prior art to read

From memory. Verify each before quoting it, and check the license before reading code closely.

| Topic | Where to look | For |
|---|---|---|
| Local SGD | Federated averaging (McMahan et al.), local SGD analyses (Stich) | Section 2 |
