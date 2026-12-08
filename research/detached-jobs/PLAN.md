# Detached jobs: work that continues without the client

Can a program keep running on the Owner's GPU after the Guest's laptop disconnects, report what happened without
the server ever calling the client, and be inspected, rewound or branched later?

Status: plan written 2026-12-05 against 0.6.1, moved here 2026-12-08; nothing built, nothing measured for it.
Judged payoff very high, effort medium, security review medium (an Owner policy for unattended work). It needs
bounded programs first ([`research/network-latency`](../network-latency/PLAN.md) R1 and R2): a job is a bounded
program that outlives its client.

## 1. Where this sits

Remote PyTorch, reFLOP included, keeps the Guest's Python process inside the compute loop. The laptop decides
every step, so its interpreter, its network link and its lid set the pace. A session waits `session.ttl`
(30 min) for its client after a disconnect, but makes no progress alone. One Guest process, one Owner, one GPU
(PLAN N3): a paused or killed Owner stops the job.

[`research/README.md`](../README.md) describes the levels of work a client can hand over. This topic is level 4:
a program that checkpoints, survives a disconnect and can move. Level 3 (bounded programs) removes the network
from the loop; level 4 removes the client's uptime.

## 2. Detached jobs and observation buffers

**What.** A bounded program keeps running after the client disconnects. The client reconnects later, from the
same or another process, and reads what happened.

Reading metrics must not make the server call the client (PLAN §6.2: all actions are client-initiated; `Events`
stay informational). So a program writes metrics into a bounded ring buffer on the server
(`observe("loss", every=20)`), and the client fetches the buffer when it wants. No value read blocks the loop.

**Why reFLOP can.** Sessions already outlive a disconnect for `session.ttl`, checkpoints already write the whole
session, and a new process can already resume one (ADR-075). What is missing is work that continues while nobody
is connected. Bounded programs provide that.

**Gain.** The laptop can sleep. One laptop can run jobs on many Owners at once, because it is not in any of their
loops (fan-out, GH#165). Flaky links stop mattering.

**Security.** The Owner needs a policy for unattended work: a cap on detached run time, visibility in
`reflopd status`, and the same pause and kill. The ring buffer counts against the session's memory.

## 3. Retroactive probes

**What.** Ask for a value from the past: "the activation of layer 4 at step 9,321". The server restores the
nearest checkpoint, replays the program to that step and returns the value. The user does not decide in advance
what to log.

**Why reFLOP can.** A program plus a seed plus a checkpoint determines the run.
[`docs/fault_tolerance.md`](../../docs/fault_tolerance.md) considered a client redo log and dropped it; with
bounded programs the program itself is the log, and it is a few KB.

**Limits.** Replay equals the original run only as far as the kernels are deterministic (PLAN §21, limitation
4). Offer two modes: strict numerics for exact replay, default numerics for "close".

**Gain.** A debugging tool local PyTorch does not have, and the answer to "I can't print a tensor in the middle of
a step" in a traced library ([`research/native-library`](../native-library/PLAN.md)). Also a base for audited
results (GH#166: locating the first node where two runs part). Judged payoff medium, effort medium, security review
low.

## 4. Versioned state: branch and rewind

**What.** Handles become versioned. A `rebind` creates a new version; old versions stay until released or
evicted. Then:

- `fork()`: a second run starts from the current state without copying until it writes (copy-on-write by
  handle). Sweeps branch from a common warm-up.
- `rewind(step)`: go back to before the loss became NaN, change the learning rate, continue.

**Why reFLOP can.** The wire is already functional: programs do not mutate, they rebind (PLAN §6.3). In-place
execution on donated buffers is an optimization the server chooses.

**Cost.** Kept versions use VRAM. Versions must be bounded and visible to the memory rails. Keeping the last `k`
step boundaries in host RAM (ADR-061's RAM checkpoints) is the cheap form. Judged payoff medium, effort medium,
security review low (memory rails).

**Not proposed.** Guessing the value of a host read and rolling back on a wrong guess. Ordinary reads stay exact
(the performance roadmap already rules this out for scalar reads). With bounded programs the branch moves to the
server and no guess is needed.

## 5. Decision for the user

May work continue with no client connected, and what limit should the Owner have by default? Not decided. It
blocks section 2, and sections 3 and 4 as far as they rely on it.
