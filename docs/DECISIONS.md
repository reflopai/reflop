# reFLOP design decisions

Architecture decision records ([PLAN.md](PLAN.md) rule R3). Each record states the
context, the decision, the alternatives considered, and the consequences.
Deviations from PLAN.md are marked **Deviation** and explain why the plan's
reason did not hold.

| ADR | Decision |
|---|---|
| [001](#adr-001-flopir-as-the-wire-format) | FlopIR: a loop-free DAG over opset entries, protobuf-encoded |
| [002](#adr-002-capture-strategy) | Lazy dispatch subclass; `reflop.capture` instead of `torch.compile` |
| [003](#adr-003-opset-v1-adjustments) | Opset v1 as generated from PyTorch 2.15.0 |
| [004](#adr-004-sandbox-implementation) | Landlock before exec, seccomp after warm-up, fds for data |
| [005](#adr-005-framed-protobuf-instead-of-grpc) | Framed protobuf over TLS or stdio, not gRPC |
| [006](#adr-006-authentication-and-pairing) | Pinned SPKI, Ed25519 challenge-response, HMAC pairing |
| [007](#adr-007-reuse-of-recom-code) | Reuse of recom code, relicensed by its sole author |
| [008](#adr-008-the-pinned-runtime) | python-build-standalone plus pinned wheels, no triton |
| [009](#adr-009-safety-rail-defaults) | Rail defaults: disk max(10%, 20 GiB), host RAM 4 GiB |
| [010](#adr-010-distribution-and-updates) | One `install.sh`; `--server` for reflopd |
| [011](#adr-011-node-argument-encoding) | Positional, fully explicit node arguments |
| [012](#adr-012-data-dependent-shapes) | Two-phase DDS via `nonzero_count` + `nonzero_static` |
| [013](#adr-013-level-1-unit-without-memorydenywriteexecute) | No `MemoryDenyWriteExecute` on the Level 1 unit |
| [014](#adr-014-performance-without-weakening-checks) | Meta cache, capture, proven index ranges, no per-execute sync |
| [015](#adr-015-one-autograd-visible-device) | All reFLOP tensors report `reflop:0` |
| [016](#adr-016-cgroups-only-in-reflopd-owned-units) | cgroups only inside a reflopd-owned scope or unit |
| [017](#adr-017-libreflop-in-go) | The C API is a Go `c-shared` library |
| [018](#adr-018-reflopd-sandboxes-itself-by-re-exec) | reflopd applies its own sandbox by re-exec |
| [019](#adr-019-file-backed-state-with-change-detection) | File-backed identity state, reloaded on change |
| [020](#adr-020-oom-messages-are-trimmed) | OOM messages are trimmed |
| [021](#adr-021-the-client-on-pypi-uploaded-from-the-signed-release) | The client on PyPI, uploaded from the signed release |
| [022](#adr-022-only-an-oom-while-running-ends-a-detached-session) | Only an OOM while running ends a detached session |
| [023](#adr-023-a-gpu-that-is-full-at-startup-is-served-once-a-probe-succeeds) | A GPU that is full at startup is served once a probe succeeds |
| [024](#adr-024-deleting-a-revoked-identity) | Deleting a revoked identity |
| [025](#adr-025-unpairing-on-both-sides) | Unpairing on both sides |
| [026](#adr-026-showing-sshs-stderr-in-connection-errors) | Showing ssh's stderr in connection errors |
| [027](#adr-027-reflop-run-keeps-openmp-on-one-thread-on-macos) | `reflop run` keeps OpenMP on one thread on macOS |
| [028](#adr-028-snapshots-are-written-durably-and-restored-all-or-nothing) | Snapshots are written durably and restored all or nothing |
| [029](#adr-029-guest-checkpoints-owner-opt-in-a-5-minute-floor-recovery-without-a-redo-log) | Guest checkpoints: Owner opt-in, a 5-minute floor, recovery without a redo log |
| [030](#adr-030-pause---now-suspends-gpu-workers) | `pause --now` suspends GPU workers |

## ADR-001: FlopIR as the wire format

**Context.** The server must accept computation without accepting code (I1),
estimate its cost statically, and later accept frontends other than PyTorch.

**Decision.** A Graph is a list of inputs, a list of nodes in topological order
(each `ValueRef` points strictly backward, so cycles cannot be expressed), and
outputs with declared metadata. Static shapes only. The server computes the
graph hash itself: SHA-256 over `"reflop-graph-v1\0"`, the opset version and the
deterministic protobuf encoding.

**Alternatives.** TorchScript or FX pickles (code, rejected by I1); StableHLO
directly (no PyTorch-native kernel mapping, more work for no v1 benefit).

**Consequences.** Validation is linear in the node count. A StableHLO frontend
can later lower to the same opset. Data-dependent control flow stays on the
client.

## ADR-002: Capture strategy

**Context.** PLAN.md §11.1 chose a lazy `__torch_dispatch__` wrapper subclass
(A) as the primary path and a `torch.compile` backend (B) as an accelerator for M4.

**Decision.** A is implemented: `RemoteTensor` is a wrapper subclass on the
PrivateUse1 device renamed to `reflop`, set up with PyTorch's Python-backend
helper so that `model.to()`, `nn.Parameter`, autograd, foreach and fused
optimizers, and autocast work. Views share a Storage and record a view chain;
in-place updates are functionalized with explicit inverse scatters.
**Deviation:** B is replaced by `reflop.capture`, a static capture-and-replay
of a whole step, verified over two eager calls.

**Alternatives.** Spike S2 (`spikes/s2_compile.py`) shows that TorchDynamo
cannot fake-ify `RemoteTensor` (it is not a traceable subclass: it has no inner
tensor to flatten). Making it traceable would require pretending its inner meta
tensor is the data, which AOTAutograd would then compile against.

**Consequences.** Eager mode costs about 20–30 µs per operation on the client.
`reflop.capture` brings ResNet-18 at CIFAR shapes to 74% of local-GPU
throughput (the §17.6 target is 70%). Steps whose Python scalars drift are
detected and refused, so capture cannot silently freeze values.

## ADR-003: Opset v1 adjustments

**Context.** PLAN.md §8 listed operators from the PyTorch 2.15 documentation and
asked M0 to verify every name (R9). Spike S5 is `codegen/bootstrap_opset.py`;
its census is `docs/opset_census.json`.

**Decision.**

- The pinned PyTorch 2.15.0 tags 189 overloads `core` (the plan expected 193).
  Every §8.4 name resolved. `avg_pool1d`, `adaptive_avg_pool1d`,
  `sym_is_contiguous` and `resize_` are listed in §8.4 but not tagged core; they
  keep their §8.4 disposition.
- 12 Tier 1 names do not exist in 2.15 (the `.vec` variants of the upsample
  backward ops, and `masked_fill_`) and were dropped.
- 39 `_foreach_*_out` overloads that a wildcard matched mutate their arguments;
  the wire is functional, so they were dropped.
- **Deviation:** each opset entry is one fully qualified overload, so the node
  carries `op_id` only; the plan's separate `overload_id` would be redundant.
- `nonzero` is marked CLIENT and DDS (see ADR-012); `nonzero_static` was added.
- Every `str` schema argument became an enum: `side`, `mode`, `driver` and
  `UPLO` were added to the plan's list.
- `int[N]` in a schema is PyTorch's broadcast hint, not a fixed length; V3 caps
  list length and meta inference applies each op's real rule.
- V3 range-checks every dim-like argument (`dim`, `dim0`, `start_dim`, …)
  against the first input's rank, because some meta kernels (`_softmax`) do not.
- Workers advertise only operators that have a kernel (or a composite) for their
  device: `_thnn_fused_lstm_cell` exists only for CUDA. The CPU device enables
  569 operators, CUDA 580.

**Consequences.** 582 entries: Tier 0 193, Tier 1 360 (including 11
reFLOP-native ops), Tier 2 29. `docs/OPSET.md` is generated.

## ADR-004: Sandbox implementation

**Context.** Spike S6: a warm worker must end up under Landlock and seccomp on
Ubuntu 24.04 defaults (unprivileged user namespaces restricted by AppArmor)
and still run CUDA. Landlock before ABI 8 restricts only the calling thread,
and PyTorch starts threads during initialization.

**Decision.**

- `reflopd __sandbox-exec` (a re-exec of reflopd) sets `no_new_privs`, applies
  the worker's Landlock domain on a locked thread, closes inherited fds, sets
  rlimits and `exec`s the interpreter, so every worker thread starts confined.
  The plan applied Landlock after warm-up; applying it before `exec` covers
  every thread on every ABI and leaves no window.
- After warm-up the worker installs a seccomp allowlist with
  `SECCOMP_FILTER_FLAG_TSYNC`. reflopd builds the BPF program (it needs the
  worker's pid to restrict signals) and sends it in `WorkerInit`. The worker
  calls `seccomp(2)` through `ctypes` in `sandbox.py`, the only worker module
  the static check allows to import ctypes.
- New sockets of every family are denied, not just non-`AF_UNIX`: a worker
  could otherwise `connect` to the Owner's D-Bus or ssh-agent socket, which
  Landlock does not cover before ABI 9 (`RESOLVE_UNIX`); this kernel reports ABI 8.
- Datasets and snapshots reach the worker as file descriptors over a second
  `SOCK_SEQPACKET` socketpair. The worker has no filesystem access to the store
  at all, which is tighter than the plan's read-only store rule.
- Found on the RTX 5070: the CUDA driver fails to initialize (error 304) unless
  it can write `/proc/self/task/<tid>/comm`. Workers may read and write their
  own `/proc/<pid>` and nothing else in `/proc` beyond a few read-only files.
- Workers are started via `/proc/self/exe`: reflopd's Landlock rule covers the
  inode it started from, which survives replacing the binary on disk.
- User and network namespaces are added when the kernel allows them.
- Isolation probes are compiled in only with `-tags reflop_probes`; release
  builds contain no probe code.

**Alternatives.** bubblewrap (depends on user namespaces, often restricted);
libseccomp (a C dependency); Landlock inside the worker after warm-up
(misses threads before ABI 8).

**Consequences.** 32 isolation probes pass on Ubuntu 24.04, kernel 7.0,
Landlock ABI 8. The seccomp filter is a linear allowlist with hot syscalls
first.

## ADR-005: Framed protobuf instead of gRPC

**Context.** PLAN.md §5 names gRPC over TLS 1.3, plus an SSH stdio mode.

**Decision.** **Deviation:** every message is a `uint32` big-endian length and a
protobuf `Envelope`, over TLS 1.3 in daemon mode and over the SSH pipe in SSH
mode. Requests carry a client-chosen id; streams send several frames with the
same id and mark the last one.

**Alternatives.** gRPC: Python's grpcio cannot run over an arbitrary byte
stream such as an `ssh` subprocess, so SSH mode would need a second protocol
stack; it would also add HTTP/2 to the attack surface.

**Consequences.** One protocol implementation per side, the same for both
transports. Pipelining comes from request ids. Strict decoding (unknown fields
and enum values rejected at every depth) is ours in both Go and Python.

## ADR-006: Authentication and pairing

**Context.** PLAN.md §15.2 left open plain HMAC over the pinned channel versus a
PAKE such as SPAKE2.

**Decision.** The invite carries the server's SPKI fingerprint. The client
pins it at the TLS layer and again inside the protocol. Pairing proves the
invite secret with an HMAC over `"reflop-pair-v1\0" ‖ nonce ‖ fingerprint ‖
invite id ‖ public key` and proves key possession with a signature over the
same bytes. Afterwards, clients authenticate with an Ed25519 signature over the
server nonce and fingerprint. The same check runs inside SSH pipes.

**Alternatives.** SPAKE2: its benefit is resisting offline guessing of a
low-entropy password; the invite secret is 256 random bits and the channel is
already authenticated by the pinned key. mTLS client certificates: Python's
`ssl` cannot verify against an application key store without a CA, and SSH
mode would need a separate scheme.

**Consequences.** An invite is consumed by its first attempt, successful or
not. A signature cannot be replayed (nonce) or relayed to another server
(fingerprint).

## ADR-007: Reuse of recom code

**Context.** PLAN.md §24 forbids copying code from recom (GPL-3.0) unless the
human confirms sole authorship.

**Decision.** The author confirmed being recom's sole author and that recom
code may be used under Apache-2.0. Adapted: `install.sh` (download, checksum,
install logic), `internal/selfupdate`, `internal/buildinfo`, and the
`update` command.

**Consequences.** `NOTICE` records the relicensing.

## ADR-008: The pinned runtime

**Context.** The worker needs PyTorch, but the Owner should not install Python
packages (G4), and Guests must never influence what is installed.

**Decision.** `codegen/lock_runtime.py` resolves each variant with `uv`, picks
the exact wheel per architecture, and writes URLs and SHA-256 sums to
`lock.json`, which is embedded in reflopd. `reflopd up` downloads a
python-build-standalone CPython (3.12.16) and the wheels, verifies each, and
unpacks them with a Go wheel installer into a read-only tree. Variants:

| Variant | PyTorch | Selected when |
|---|---|---|
| `cu132` | 2.15.0 + CUDA 13.2 | driver ≥ 580.65 and every exposed GPU in compute capability 7.5–12.1 |
| `cu126` | 2.14.1 + CUDA 12.6 | driver ≥ 525.60 and compute capability 5.0–9.0 |
| `cpu` | 2.15.0 CPU | otherwise |

`triton` is left out of every variant: the worker never compiles kernels, so
the JIT compiler is not shipped. `numpy` is not installed either; the worker
avoids it. The worker package is unpacked separately under
`runtime/workers/<hash>/`, so a reflopd upgrade does not re-extract the runtime.

**Alternatives.** Conda or a system Python (Owner-managed, unpinned);
containers (heavier setup, PLAN.md §4.1 option D).

**Consequences.** About 3.5 GB downloaded for CUDA variants, cached and
resumable. Missing overloads in the legacy 2.14.1 runtime are disabled, not
looked up dynamically.

## ADR-009: Safety rail defaults

**Context.** PLAN.md O6 asked to confirm rail defaults.

**Decision.** The Owner confirmed: disk free floor max(10%, 20 GiB); host RAM
floor 4 GiB (capped at half of physical RAM on small machines); 4096 processes
per worker.

**Consequences.** `reflopd rails set` changes them; quotas remain off by default.

## ADR-010: Distribution and updates

**Context.** The Owner wants installation by `curl … | sh` and an `update`
command. The client is a Python package that must be importable from the
Guest's own training environment.

**Decision.** One `install.sh`. By default it installs the client wheel from the
GitHub release into the active virtual environment, else as a `uv` tool, else
into a private venv with a `reflop` symlink, and prints how to add the library
to a project. `--server` installs the `reflopd` binary (Linux only). Both
verify `checksums.txt`. `reflopd update` and `reflop update` fetch and verify
the same release assets.

**Alternatives.** PyPI (adopted for the client in ADR-021); auto-detecting the
role (surprising on Linux laptops with GPUs).

**Consequences.** Nothing installs until a release is published.

## ADR-011: Node argument encoding

**Context.** PLAN.md §7.1 sketched inputs plus keyed attributes.

**Decision.** **Deviation:** a node's `args` are the schema's arguments in
schema order, keyword-only ones included, with defaults filled in by the
client. Every argument type has one encoding. Python floats in `float` or
`Scalar` positions become scalar graph inputs (lifted) unless the op allocates
from them, so learning rates and bias corrections do not change the graph hash.
Python numbers in `Tensor` positions (PyTorch's wrapped numbers) stay numbers,
so the server applies the same weak-scalar type promotion. CPU tensors become
graph inputs bound inline (≤ 1 MiB) or by a temporary upload, never constants.

**Consequences.** Equal programs produce byte-identical graphs. Validation
needs no keyword matching.

## ADR-012: Data-dependent shapes

**Context.** `nonzero` and boolean-mask indexing have data-dependent output
shapes; v1 graphs are static.

**Decision.** The client asks the server for `reflop.nonzero_count`, fetches the
count, then records `aten.nonzero_static` with that size. Boolean indices are
expanded this way into integer indices. Other DDS operators (`unique`) fall
back to the client in `"auto"` placement.

**Consequences.** Two round trips per data-dependent op. The server only ever
executes static shapes, and boolean index tensors are rejected server-side.

## ADR-013: Level 1 unit without MemoryDenyWriteExecute

**Context.** PLAN.md §9.8 asks for `MemoryDenyWriteExecute=yes` for reflopd only.

**Decision.** **Deviation:** not set. systemd implements it as a seccomp filter
inherited by every child, and workers (CUDA, PyTorch) need writable and
executable mappings.

**Consequences.** reflopd keeps its own seccomp denylist (ADR-018); the
remaining systemd hardening applies.

## ADR-014: Performance without weakening checks

**Context.** The §17.6 target is ≥ 70% of local-GPU throughput for ResNet-18 on
CIFAR-10. The first measurement was 5.8%. Rule R7: per-execute checks are never
skipped.

**Decision.**

- Client: meta inference results are cached per (op, input metadata, int and
  bool arguments) for non-view, non-ALLOC, non-RNG ops (2.5× in eager mode).
  View ops are not cached: a view carries the output metas of its chain
  instead, so reading or writing through it runs no meta kernel (ADR-100).
- `reflop.capture` (ADR-002).
- Worker: validated programs are compiled into flat per-node plans once; no
  device synchronization at the end of an execute.
- Bounds checks (I4) still run before every IDX kernel, but server tensors are
  immutable (functional semantics), so a tensor's value range, once known,
  stays valid. Ranges come from the host copy at upload, a one-time scan of
  dataset tensors, propagation through value-preserving ops (gathers, views,
  same-dtype copies) and earlier measurements. Only unknown ranges need a device sync.

**Consequences.** ResNet-18 at batch 128: 4.2 ms locally, 5.6 ms through reflopd
with capture (74%), 23 ms eager.

## ADR-015: One autograd-visible device

**Context.** PyTorch's Python-backend device guard reports one device, and the
autograd engine asserts when a tensor's device index exceeds it.

**Decision.** Every `RemoteTensor` reports `reflop:0`. Each tensor's server
session (GPU, server CPU) is tracked in its Storage. Factories inside a
dispatched op use the dispatching session; `reflop.device(i)` selects session
i for new tensors. An op mixing two sessions raises.

**Consequences.** `tensor.device` does not distinguish sessions. Moving between
sessions goes through the client.

## ADR-016: cgroups only in reflopd-owned units

**Context.** Worker rails need a delegated cgroup v2 subtree. A shell's own
scope is writable by the user but holds other processes; enabling controllers
there fails, and changing it would affect the terminal.

**Decision.** reflopd manages cgroups only when it runs in a unit or scope it
owns (`REFLOP_SCOPED`, set by its user unit and by its `systemd-run --scope
-p Delegate=yes` re-exec). Elsewhere it uses `RLIMIT_NPROC` and memory polling.

**Consequences.** `reflopd serve` from a terminal still gets kernel-enforced
rails when a systemd user manager is available.

## ADR-017: libreflop in Go

**Context.** M7 asks for a C ABI and a C++ wrapper.

**Decision.** `clib/go` builds with `-buildmode=c-shared` and reuses
`pkg/reflopv1`, `pkg/wire` and `pkg/opset`. Objects cross the ABI as integer
handles, not pointers. `reflop.h` is hand-written and const-correct;
`reflop.hpp` wraps it with RAII.

**Alternatives.** A C implementation would need its own protobuf encoder,
strict decoder, TLS pinning and key parsing, all in a memory-unsafe language.

**Consequences.** One shared library (about 13 MB) with no runtime dependencies
beyond libc. It reads the Python client's config and key file.

## ADR-018: reflopd sandboxes itself by re-exec

**Context.** PLAN.md §9.8: at Level 0, reflopd applies Landlock and seccomp to
itself. Go programs are multi-threaded from the start.

**Decision.** `reflopd serve` applies a Landlock domain (system paths
read-only, its directories read-write, TCP bind only on its listening ports,
no outbound TCP) and a seccomp denylist on a locked thread, then re-executes
itself. Workers inherit this outer domain and add their own.

**Consequences.** The daemon's outer domain must allow what workers need,
including writes to `/proc` (each worker's inner domain then limits this to its
own `/proc/<pid>`).

## ADR-019: File-backed state with change detection

**Context.** Owner commands (`invite`, `revoke`, `quota set`) are separate
processes; the daemon must see their changes.

**Decision.** Identities and invites live in one 0600 JSON file written
atomically. The daemon reloads it whenever its modification time or size
changes; `revoke` also tells the running daemon to kill sessions at once.

## ADR-020: OOM messages are trimmed

**Context.** PyTorch's out-of-memory message lists other processes on the GPU
and their memory use, which would tell one Guest about other tenants.

**Decision.** Workers return only the failed allocation size and a note that
the device is shared.

## ADR-021: The client on PyPI, uploaded from the signed release

**Context.** The client is a library the Guest imports from their own
project. `install.sh` usually put it in a separate environment (a `uv` tool
or a private venv), so the Guest needed a second install, from a release URL,
to `import reflop`, and `reflop update` updated only one of the two copies.

**Decision.** Publish the `reflop` package on PyPI, so `uv add reflop` or
`pip install reflop` puts the library and the `reflop` command in the
project's environment.
The release builds a wheel and an sdist; both are in the signed
`checksums.txt`. Publishing the draft (`scripts/sign-release.sh`) starts
`.github/workflows/pypi.yml`, which downloads those files from the release,
checks the signature against the key in `install.sh` and each SHA-256, and
uploads the same bytes through PyPI Trusted Publishing (no token on GitHub),
from the `pypi` environment. `reflopd` stays off PyPI: it is a Linux binary
that needs no Python and updates itself.

**Alternatives.** Building on upload (the PyPI file would differ from the
signed one); a PyPI API token as a repository secret; a separate package that
ships `reflopd` in platform wheels.

**Consequences.** `pip` does not check the offline signature, so for PyPI
installs the trust root is the PyPI project and this repository's Actions.
`install.sh` and `reflop update` still check the signature locally. In a uv
project `reflop update` upgrades `uv.lock` and refuses locked files whose
hashes are not in the signed `checksums.txt`; installing a wheel there would
be undone by the next `uv sync`. `reflopd update` replaces only the `reflopd`
binary, so the two updaters never touch each other's files.

## ADR-022: Only an OOM while running ends a detached session

**Context.** A session whose client went away keeps its worker, and that
worker's GPU memory, for `[session] ttl` so the Guest can resume. When a GPU
session fails with `OUT_OF_MEMORY`, reflopd ends the oldest detached session
on that GPU, which may belong to another Guest. Since 0.1.5 a graph larger
than the whole device is also reported as `OUT_OF_MEMORY` (at
`STAGE_V5_SAFETY`), so clients raise `torch.OutOfMemoryError`. That graph is
rejected before anything is allocated, so any Guest could end every detached
session on the GPU by registering such graphs in a loop, at no cost.

**Decision.** reflopd ends a detached session only for an `OUT_OF_MEMORY`
error raised while the worker ran: at `STAGE_E1_BINDINGS`,
`STAGE_E2_RUNTIME`, `STAGE_E3_EXECUTE`, or with no stage (an allocation
outside a graph, such as an upload). An OOM at a validation stage, or at a
stage reflopd does not know, never evicts. Starting a session still evicts
when the worker cannot get GPU memory.

**Alternatives.** Report the oversized graph as `RESOURCE_LIMIT` again (breaks
batch-size fallbacks that catch `torch.OutOfMemoryError`); a separate error
code for "larger than the device" (a protocol change for the same result).

**Consequences.** A Guest who really fills the GPU can still end detached
sessions, one per failed allocation; that is the trade the eviction was made
for. The worker's error stage is now part of the eviction decision, and a
corpus test pins the stage of the oversized-graph error.

ADR-183: eviction also needs reflopd's own reading of a nearly full GPU, and one Guest's failures end at most one detached session per 30 s.

## ADR-023: A GPU that is full at startup is served once a probe succeeds

**Context.** At startup reflopd probes every device with a sandboxed worker
to learn its operators and capabilities. When other programs held all of a
GPU's memory (on the reference machine, a leaking login-screen
`gnome-shell` held 11.4 of 12 GiB), the probe worker could not create a
CUDA context, and the self-test and the probe failed. reflopd then did not
start at all, not even for the CPU.

**Decision.** A GPU whose self-test or probe worker fails only with a CUDA
out-of-memory error is skipped, not fatal, as long as another device passes
the self-test. Until a probe succeeds the GPU is not served or advertised:
an unprobed slot has no operator table, and workers started without one
would not get the Owner's operator filter. The monitor probes it again every
30 seconds and publishes it once a probe works. The set of served slots is
replaced as a whole (an atomic pointer), so connections never see a slot
whose fields are still being filled in. `reflopd status` lists the GPU as
not served, and `reflopd selftest` exits 1 when it skipped a device. Any
other probe or self-test error is still fatal.

**Alternatives.** Keep failing and ask the Owner to free the GPU first (the
daemon would not come back on its own after a reboot with the desktop
running); serve the unprobed GPU with the worker's default operator table
(fails open); probe lazily when a Guest opens a session (a Guest request
would start probes).

**Consequences.** A Guest that connects while the GPU is full sees only the
other devices and has to reconnect to see the GPU later. Probe workers and
self-test workers no longer stream their stderr to the log; a worker that
fails carries its last lines in the error.

## ADR-024: Deleting a revoked identity

**Context.** `reflopd revoke` keeps the identity in `identities.json`, marked
revoked and without keys, so its name cannot be invited again. Owners had no
way to remove revoked Guests from `reflopd users`, and their datasets and
snapshots stayed on disk where nobody could reach them.

**Decision.** `reflopd users delete <name>` deletes a revoked identity. It
removes the identity and its invites from the store, its directories under
`store/` and `snapshots/` (paths built from the identity's 32-hex id, which is
checked first), its quotas in `settings.json`, and any SSH forced-command
lines that still name it. The name can then be invited again. An active
identity is refused, in the CLI and in `auth.Store.Delete`, with a message to
revoke it first. The audit log is not changed.

**Alternatives.** Let `revoke --delete` do both steps at once (one typo
deletes an active Guest's data); keep the identity but hide revoked ones in
`reflopd users` (the data and the name stay taken); also strip the identity
from the audit log (the audit log is append-only).

**Consequences.** A new Guest invited under a deleted name gets a new
identity id and none of the old data, but shares the old name's history in
`reflopd audit --name` and `reflopd usage`. Quotas set for the name in
`reflopd.toml` are not edited; the command prints a note if one remains.

## ADR-025: Unpairing on both sides

**Context.** A machine has one client key, and reflopd registers a key to one
identity. `reflop servers remove` only deleted the local entry, so the key
stayed registered and every later `reflop pair` with that server failed with
"this key is already registered" (issue #6). In the other direction, after
`reflopd revoke` and `users delete` the Guest saw only "authentication
failed" and kept a stale entry, and pairing again added a second one.

**Decision.** Unpairing has a Guest half and an Owner half, done in either
order; after both, the two machines have forgotten each other and a new
invite pairs them as the first time did.

- `reflop unpair [server]` connects, authenticates and sends the new
  `Unpair` message, then removes the server from `servers.json` and its
  pinned SSH host keys. reflopd answers by revoking the calling identity
  (`auth.Store.GuestUnpair`: keys dropped, invites used up, sessions ended,
  the same effect as `reflopd revoke`), records `guest_unpaired` in the audit
  log, marks the identity, and closes the connection. `Unpair` is accepted only
  after authentication and acts only on the connection's own identity, so a
  Guest can give up its own access and nothing else.
- The local entry is removed whatever happens on the server: unreachable,
  already revoked, a different server key (nothing is sent then), or a
  reflopd too old to know `Unpair`. `--local` skips the connection. Each
  outcome says what the Owner still has to run.
- `reflopd unpair <name>` is `revoke` plus `users delete`, behind a
  confirmation prompt (or `--yes`; without a terminal it refuses).
- Each side is told when the other has gone first. `reflopd users` shows
  "unpaired by guest" and `reflopd status` and the daemon log name the
  command to run. A client whose pinned server rejects its key raises
  `NotPairedError` with "run `reflop unpair <server>`". `reflop pair` refuses
  a server this machine is already paired with, before the invite is used. A
  Pair whose key is still registered says, to the Guest and in the Owner's
  log and audit record, to run `reflopd unpair <name>`.

**Alternatives.** Leave the key valid after the Guest's `Unpair` and only
flag it for the Owner (an unused key stays live until the Owner acts); let
`reflop unpair` delete the identity's datasets on the server as well
(deleting data stays the Owner's decision); unpair locally only and let the
Owner find out at the next failed pairing (the Owner learns late, and the
invite is wasted); give the client a new key on unpair (one key serves every
paired server, so the others would break).

**Consequences.** Protocol messages `Unpair` (envelope field 33) and
`Unpaired` (122) are added. Identities gain an optional `guest_unpaired`
timestamp; a reflopd older than this change refuses to load an
`identities.json` that contains one. In SSH pipe mode the `authorized_keys`
line stays until the Owner deletes the identity, but the key no longer
authenticates inside the pipe. ADR-024 rejected `revoke --delete` because one
typo could delete an active Guest's data; `reflopd unpair` asks before it
deletes for that reason.

## ADR-026: Showing ssh's stderr in connection errors

**Context.** In SSH pipe mode the client read ssh's stderr and threw every
line away, because nothing from that stream is trusted. ssh puts the reason it
failed there: a changed host key, `Permission denied (publickey)`, a refused
connection, an unknown host name. reflopd's own errors on the server
(`this key can only be used by the reflop client`, a daemon that is not
running) arrive on the same stream. With all of it dropped, the Guest saw
"closed before the reflop handshake" or "connection to the server lost" and
nothing about why (issue #8).

**Decision.** The client keeps the last 8 lines ssh writes to stderr, each cut
to 300 bytes, decoded with replacement characters and passed through
`errors.sanitize`, the same filter as every other server string (I9). Memory
stays bounded however much the stream sends or however long a line is. The kept
text is appended, as `(ssh: ...)`, to the error raised when the connection
closes before the handshake, when it drops later (unless the client closed it),
and to the detail `reflop unpair` shows when it cannot reach the server. With
`REFLOP_DEBUG=1` each kept line is also logged as it arrives. Nothing parses the
text, branches on it or acts on it: it is display only. TLS mode has no such
stream and is unchanged.

**Alternatives.** Keep dropping it and tell users to run `ssh` by hand (the
failure is often intermittent or environment-specific, and users do not know
the options reflop passes); show it only with `REFLOP_DEBUG` (the first,
unreproduced failure is the one worth explaining); match known ssh messages
and print our own wording (parsing untrusted text, and ssh's wording varies
by version and locale).

**Consequences.** A malicious server, or anyone on its side of the ssh
connection, can choose up to about 2.4 KB of plain text that appears in a
Guest's error message, after the same sanitizing as error messages the server
already sends inside the protocol. It cannot move the cursor, rewrite earlier
output or hide text with bidirectional overrides. The text is labelled as ssh's,
so it does not read as reflop's own advice. A test corpus case
(`tests/security/corpus/test_ssh_stderr.py`) checks the sanitizing and the
bounds.

## ADR-027: `reflop run` keeps OpenMP on one thread on macOS

**Context.** On macOS the client crashed or hung unless the Guest set
`OMP_NUM_THREADS=1` (issue #7). The macOS PyTorch wheel ships its own
`libomp`. When a second OpenMP runtime is in the same process (scikit-learn,
xgboost, LightGBM and faiss wheels bundle one; conda and Homebrew install
their own), the runtimes fight over threads once both start a pool: `OMP:
Error #15`, a segfault, or a hang. With one thread no pool starts, so they
never collide. On Linux torch uses libgomp, several copies of which coexist,
and the Owner workstation and Linux CI never saw the failure. Until now the
workaround was documented, and a crash under `reflop run` on macOS printed the
workaround.

**Decision.** On macOS, `reflop run` sets `OMP_NUM_THREADS=1` in the
command's environment when the variable is not set, and says so on stderr when
it starts. A value the user set, including an empty one, is passed through.
Other platforms are unchanged. `import reflop` does not touch the variable:
a program started without `reflop run` keeps its threads, and the Guest guide
tells macOS users to set the variable themselves. `reflop doctor` lists the
OpenMP runtimes the installed packages ship (from their RECORD files) and the
ones loaded in its own process after `import torch` (`_dyld_get_image_name` on
macOS, `/proc/self/maps` on Linux), and names the package each came from. On
macOS a second loaded runtime is a failure; a second installed one is a
warning, since it is only loaded when a program imports that package. On
other platforms the runtimes are listed but not judged. A crash under
`reflop run` on macOS now points at `reflop doctor` when OpenMP was already on
one thread, and at `OMP_NUM_THREADS=1` when the user chose more.

**Alternatives.** Keep documenting the variable (Guests on macOS kept hitting
the failure before reading the docs). Set it on every platform (Linux Guests
never had the problem and would lose local threads for nothing). Set it, or
call `torch.set_num_threads(1)`, at `import reflop` (a library that changes
process-wide threading on import is surprising, `set_num_threads` covers only
torch's pool and not the second runtime, and the variable is read too late
once torch has started its pool). Set `KMP_DUPLICATE_LIB_OK=TRUE` (silences
Error #15 but keeps two runtimes running, which Intel documents as unsafe and
which can give wrong results).

**Consequences.** On macOS, operators that run on the Guest's CPU under
`reflop run` (local fallbacks, data loading and preprocessing in torch,
scikit-learn) run on one OpenMP thread. The math sent to the server is not
affected. Guests who want more threads set the variable. Embedded use without
`reflop run` still needs the variable on a Mac with a second runtime;
`reflop doctor` says so. The macOS CI job installs scikit-learn and runs a
program that starts both runtimes' pools around reflop tensors under
`reflop run` (`tests/client/test_openmp_clash.py`).

## ADR-028: Snapshots are written durably and restored all or nothing

**Context.** The Snapshot and Restore requests existed but no client used them
and no test covered them (Issue #2 review). A snapshot was reported as saved
without syncing the file or its directory, a failed rename was ignored, and
the disk rail was checked only after the whole file was written; the storage
quota was not checked at all. The worker built the whole file in memory to
write it and read the whole file to restore it. A restore created its tensors
one at a time, so a failure halfway left some of them behind; two equal
destination handles silently kept the last tensor; the writer accepted a key
named `__metadata__` that the readers then skipped.

**Decision.** A write has two phases. The worker takes references to the
tensors (the cut), computes the exact file size and sends it to reflopd
(`SnapshotCut`). reflopd reserves that size against the disk rail and the
identity's storage quota, counting every other write in progress, and answers
`SnapshotGo`, or refuses with the reason. The worker writes in a background
thread through two 64 MiB staging buffers. reflopd then syncs the file,
checks its size, renames it into place and syncs the directory; only then
does the client hear that it is saved, and any failure keeps the previous
file. A restore validates everything first: lengths, distinct handles and
keys, handle capacity, every key present, the free GPU memory. It allocates
and fills all tensors from bounded reads, and only then adds all handles at
once. Writer and readers (Go and Python) share one key rule: 1 to 256 bytes,
not `__metadata__`, not starting with `__reflop__/`, and `__metadata__` in a
file must map strings to strings. `DescribeSnapshot` returns a snapshot's keys
and metas, parsed by reflopd, so that `reflop.load` can choose handles. The
client gains `reflop.save`, `reflop.load`, `reflop.snapshots` and
`reflop.delete_snapshot`, behind the `snapshots` capability.

**Alternatives.** Keep the synchronous write (it blocks the worker for about
1.3 ms per MiB of state: 4.4 seconds for 3.3 GiB). Reserve an estimate before
the cut (the size is only known at the cut; an overestimate refuses a write
that fits). Let the worker sync the file (reflopd owns publication and the
directory, so it syncs both).

**Consequences.** A saved snapshot survives a crash or power loss, and a
failed write or restore leaves nothing behind. One write runs per session at
a time. The tensors of a snapshot need free GPU memory twice for a moment
while they are copied (ADR-029). The header limit (1 MiB, about 10,000
tensors) applies to the writer too. Tests: `TestPublishKeepsPreviousOnFailure`,
`TestReserveWriteQuota`, `TestSnapshotKeyRules`, and
`tests/security/corpus/test_snapshots.py`.

## ADR-029: Guest checkpoints: Owner opt-in, a 5-minute floor, recovery without a redo log

**Context.** Issue #2: a session's state lives only in its worker, so a crash,
the watchdog, a rail, a restart or `pause --now` loses all of it. The issue
suggested asynchronous checkpoints or replicated state. Measurements on an
RTX 5070 (`docs/fault_tolerance.md`) showed that a background checkpoint does
not slow training measurably (under 5% even back to back), that it holds up
to one extra copy of the state in GPU memory while it runs, and that its real
cost is disk writes: a Guest whose state fills a 12 GiB GPU writes 72 GiB per
hour at a 10-minute interval. A client redo log replayed after a restore gave
bit-identical parameters in every test, but only with deterministic numerics,
and it needs a client recovery state machine that reconnect does not have yet.

**Decision.** Checkpoints are off until the Owner runs `reflopd checkpoints on`.
The interval defaults to 10 minutes and has a hard floor of 5 minutes: config
validation, the CLI and the server's per-session rate check all enforce it.
Turning them on prints a red warning with the worst case for the machine's
GPUs. A Guest opts in with `reflop.device(checkpoint=True)`, gets the Owner's
interval or a longer one (a shorter one raises), and is warned in yellow that
the state's GPU memory doubles during a checkpoint. The client sends
`Checkpoint` at step boundaries when due; the server writes every live handle
under its hex id, the CPU and CUDA RNG state, and a small metadata entry (a
Guest tag of at most 4 KiB, a generation number, the time) under reserved
`__reflop__/` keys. The cut is exact because the worker serves requests in
order. The worker refuses the cut, with a "skipped" answer, when the GPU lacks
free memory for another copy of the state, and drops each reference as soon as
its tensor is copied. Each session keeps one checkpoint, replaced atomically.
`reflop.recover()` opens a new session and sends `RecoverSession`: the server
restores every handle under its old id and the RNG state, all or nothing, and
the client marks tensors created after the checkpoint as lost and registers
its graphs again on use. Ending a session on purpose (`reflopd kill`, revoke,
unpair, `CloseSession`) deletes its checkpoint, and a write that finishes
after that is never published, so such a session cannot come back; other ends
keep the checkpoint for 24 hours.

**Alternatives.** Replicated state: a standby worker doubles GPU memory and
compute and covers only a crash; streaming the state to the Guest breaks the
few-KB-per-step design; keeping it in reflopd puts Guest tensors in the daemon.
A client redo log in this release: deferred until deterministic numerics are
strict (`warn_only` today) and the client can reconnect with requests in
flight; without it a Guest loses at most one interval. Checkpoints on by
default: they write to the Owner's disk without the Owner choosing it. A
configurable checkpoint directory, for example on a hard disk: dropped, it adds
a path outside reflopd's own directories to its sandbox and slows checkpoints,
which then hold the extra GPU memory longer.

**Consequences.** A Guest that uses checkpoints loses at most one interval of
server-side work, in the same process. What it keeps on its own machine (a
plain Adam's step count, the data loader position, Python variables) is not
rewound; `capturable=True` optimizers keep their step count on the server.
Checkpoints count against the disk rail and the storage quota. The worker
needs its 128 MiB of pinned staging memory once it writes, and its write
channel takes a lock because the writer thread answers from the background.
Tests: `TestCheckpointNeedsTheOwner`, `TestCheckpointIntervalEnforced`,
`TestEndedOnPurposeIsNeverRevived`, `TestRecoverIsIdentityScoped`,
`TestCheckpointIntervalFloor`, `TestCheckpointsIntervalFloor`,
`tests/client/test_checkpoints.py` (including a recovery that is bit-identical
to an uninterrupted run) and the corpus cases.

## ADR-030: `pause --now` suspends GPU workers

**Context.** `pause --now` killed every worker, losing every Guest's session,
and auto-yield paused Guests without freeing their GPU memory. NVIDIA drivers
from 550 have a process checkpoint API (`cuCheckpointProcessLock`,
`cuCheckpointProcessCheckpoint`, `cuCheckpointProcessRestore`,
`cuCheckpointProcessUnlock`) that moves a process's GPU memory into its own
host memory and back. Tested on an RTX 5070 with driver 595: a fully
sandboxed worker (Landlock, seccomp, user and network namespaces), driven by a
helper inside reflopd's own sandbox, gave the GPU back in 0.31 s for 1.3 GiB
and resumed in 0.25 s with its data intact; an unsandboxed 8 GiB process took
1.4 s and 0.7 s.

**Decision.** `pause --now` suspends each GPU worker through a small helper:
an embedded Python script that reflopd runs with the pinned runtime's
interpreter, as a child that inherits reflopd's sandbox. It takes only an
operation and a pid, calls the four driver functions with a 10-second lock
timeout, and refuses any process whose parent is not its own parent or whose
command line is not the worker's; reflopd passes only its own workers' pids.
Before suspending, reflopd checks that the worker's GPU memory (from
nvidia-smi), plus an eighth, fits in host RAM above the RAM floor. A worker
that cannot be suspended (not enough RAM, a kernel still running at the
timeout, a driver without the API, a CPU session) is killed as before, and its
checkpoint stays recoverable. `reflopd resume` resumes workers before it
releases queued work. The watchdog does not count suspended time, and eviction
skips suspended sessions, which hold no GPU memory. `yield --auto --suspend`,
off by default, also suspends during auto-yield; there a worker that cannot be
suspended stays paused.

**Alternatives.** Checkpoint every session to disk and kill it (seconds to
minutes, and the disk writes of ADR-029 without the Owner choosing them).
Link libcuda into reflopd (reflopd is a static Go binary without cgo; a
helper keeps the daemon unchanged). Run the helper inside the worker (the
API restores from another process, and the worker's seccomp filter must not
grow).

**Consequences.** The Owner gets the GPU back within seconds without ending
sessions. Suspended memory sits in the worker's own host memory and counts
against the RAM rail. The helper is new code that can freeze processes, which
is why it accepts only reflop workers. The driver API needs no ptrace, so
reflopd's seccomp filter does not limit it. Guests see a "suspended" event and
their requests wait. Tests: `TestHelperRefusesOtherProcesses`,
`test_suspend_helper_refuses_non_workers`.

ADR-183: until resume, new GPU sessions are refused and uploads to GPU sessions are held, so the GPU stays the Owner's.

## ADR-031: The isolation probes run in CI and fail closed

**Context.** The isolation probes (PLAN.md §17.5) are the only test that a
sandboxed worker really cannot open sockets, read the Owner's files, exec,
fork, ptrace, mount or unshare. They need a test build and an installed
runtime, so they ran only by hand; CI only compiled them (issue #3). A
change to the sandbox, the seccomp filter or the supervisor could break
isolation with CI still green. A CI job that skips when the runner lacks
Landlock or seccomp would have the same problem after a runner kernel change.

**Decision.** `.github/workflows/isolation.yml` builds reflopd, installs the
pinned CPU runtime into a temporary `REFLOP_HOME` and runs the probes with
`REFLOP_TEST_STRICT=1`. Strict mode fails instead of skipping when there is
no runtime, no Landlock or no seccomp, or when the user namespace mode is not
the one the job asked for (`REFLOP_TEST_USERNS`). It makes each probe worker
require Landlock and seccomp, checks that the Landlock domain was applied,
and fails if a read or list target does not exist, because a probe that gets
ENOENT counts as blocked without testing the sandbox. The job sets the
namespace mode itself (`user.max_user_namespaces`) and runs twice, with user
namespaces off and on, since runner defaults vary and reflopd behaves
differently in each mode. It runs on pull requests that touch the sandbox,
supervisor, runtime, worker or the job itself, on every push to `main`, and
nightly. The probes stay in `server/worker/testprobes/`, because `go:embed`
cannot reach files outside the embedding package's directory;
`tests/security/isolation/README.md` points there.

**Alternatives.** Run on every pull request (a few minutes added to every
PR, also those that cannot affect isolation). Test only the runner's default
namespace mode (one of reflopd's two sandbox setups would never run). Move
the probes to `tests/security/isolation/` (reflopd would have to import a
package from `tests/`).

**Consequences.** A sandbox break is caught on the pull request when it
touches the sandbox paths, and otherwise on the push to `main` or by the next
nightly run. The job takes a few minutes per mode; the runtime download is
cached by `lock.json` hash and verified on every install. If GitHub's runners
ever lose Landlock or seccomp, the job turns red rather than passing. Tests:
`TestIsolationProbes`, `TestIsolationStrictChecks`.

## ADR-032: The worker's own meta kernel for `_ctc_loss_backward`, with exact input shapes

**Context.** Stage V4 runs every node on meta tensors and rejects an op that
has no meta kernel (I11). PyTorch 2.15 has none for `_ctc_loss_backward`, so
every graph with a CTC backward was rejected, and the client could not
compute its output shape either: training with `F.ctc_loss` never worked on
reFLOP, and the Guest's process aborted in `.backward()`. A meta kernel that
only returns the output shape would not be enough. PyTorch's backward
kernels read `grad`, `neg_log_likelihood` and `log_alpha` without checking
their shapes: on the CPU, a `log_alpha` shorter than the forward's crashes
the worker, and a short `grad` or `neg_log_likelihood` is read out of bounds
without an error. A graph can pass any tensors there, not only the forward's
outputs.

**Decision.** `meta.OVERRIDES` maps `aten._ctc_loss_backward.default` to a
meta function in the worker. The function returns an empty tensor with
`log_probs`' shape and dtype, and before that runs `ctc_backward_static`,
which the `ctc` validator also runs:

- `log_probs` is `(T, N, C)`, float32 or float64;
- the lengths are int lists of `N` entries, `0 <= input_length <= T`;
- 2-D targets are `(N, S)` with every `target_length <= S`; 1-D targets hold
  at least `sum(target_lengths)` elements;
- `grad` and `neg_log_likelihood` are exactly `[N]`, and `log_alpha` exactly
  `[N, T, 2 * max(target_lengths) + 1]`, all with `log_probs`' dtype.

The `.Tensor` overload (tensor lengths) stays rejected: the client turns tensor
lengths into int lists and sends `.default`. The client has its own meta
function, which only computes the output shape.

**Alternatives.** Register a Meta kernel through `torch.library` (it would
also change PyTorch for everything else in the process, and the check would be
less visible in an audit). Run the backward on the Guest's CPU (no server
change, but every step moves `log_alpha`, `N × T × (2S + 1)` values, both
ways). Leave CTC training unsupported.

**Consequences.** CTC training works. Since the shapes are part of the
registered graph and bindings must match them (E1), checking them once at
validation is enough; target values are still bounds-checked at every run by
`ctc_runtime`. Each later meta kernel the worker supplies goes into
`meta.OVERRIDES` with a check of the inputs its kernel reads without
checking. Tests: `test_ctc_backward_*` in `tests/security/corpus/test_corpus.py`
(every malformed graph is rejected at V4 and is accepted without the check),
`test_ctc_loss_with_tensor_lengths` in `tests/conformance/test_ops.py`.

## ADR-033: A read never returns data while an earlier request's failure is pending

**Context.** The client sends executes, uploads and frees without waiting,
and a failure is stored when its answer arrives and raised at the
next read. `Session.flush` checked for a stored failure only when it
started. A read waits for its answer, and by then the answer to an earlier
request that failed has arrived, but nobody looked again: the read returned
data that the failed request should have changed, with no error. In the
benchmark, a captured step whose replay failed returned the previous batch's
loss exactly, and the error came one call later. The in-process worker
answers synchronously, so no test saw it.

**Decision.** After every wait that hands data or state back to the program
(`flush` with returned values, `fetch_handles`, `reflop.save`,
`reflop.load`), the client raises a stored failure before returning. This
relies on the server answering a session's requests in order: the worker
handles them one at a time, reflopd forwards them in order, and its own
rejections (paused, quota) are sent at once, so they arrive earlier, never
later. Uploads that pass a pause go ahead of held requests but return no
data. The worker commits a graph's outputs only after every node has run,
so a failed execute leaves the handles as they were. A read therefore never
needs to wait for anything beyond its own answer. `repr` must not raise, so when a read inside it fails, the error is
kept (`Session.keep_unread`) and raised by the next read, or printed at exit.
The C API waits for every answer and was never affected.

**Alternatives.** Wait for every request in flight before returning a value
(no extra cost when answers are in order, but checkpoint answers come late
by design and would stall reads). Sequence numbers in answers so the client
can tell which failures precede a read (a protocol change for a guarantee
the transport already gives). Make executes synchronous (one round trip per
step; most of the throughput is gone).

**Consequences.** Reads after a failure raise it; each failure is raised
once, and the failed request leaves the server's tensors as they were. If
reflopd ever answers out of order, a read could again return data while an
earlier failure is still on the way; the ordering argument has to be checked
whenever the forwarding path changes (held requests, data plane). Tests:
`tests/e2e/test_async_errors.py` delivers the in-process worker's answers
from another thread after a delay, and runs against a real reflopd with
`REFLOP_E2E=1`.

## ADR-034: Placement never runs a writing or aliasing operation on copies

**Context.** `"local"` placement, and `"auto"` when its cost model prefers
the client, ran an operation with `_run_locally`: it fetched copies of the
reFLOP inputs and ran the operation on them. An operation that writes to an
argument (in place, `out=`) changed the copy, and a view of a reFLOP tensor
became an independent CPU copy, so writes through it went nowhere. Every one
of these silently lost the update. Under `"local"` that included the
optimizer step, so parameters never changed; under `"auto"`, the default, a
small reFLOP tensor updated from large client tensors (`scatter_add_`).

**Decision.** `_dispatch` takes the local shortcut only for operations that
neither write to an argument nor return a view of one (schema alias
annotations, `is_view`, the `inplace_view` tag; cached per operator). The
others keep their usual path: `_mutating` dispatches the functional form,
which may itself run locally under the same rules, and `_assign` writes the
result into the target (a reFLOP tensor receives the CPU result as a graph
input; a CPU target is copied into). Views stay lazy views of the reFLOP
tensor in every mode, so they alias it and a read fetches only the view.

**Alternatives.** Keep views as CPU copies under `"local"` (what that mode
promised for every operation) and only write back for in-place and `out=`
operations: writes through views would still be lost, and reading a slice
would keep fetching the whole base tensor. Upload every local result of a
writing operation from `_run_locally` itself: duplicates `_mutating`'s
functional-form and write-back logic, including its special cases.

**Consequences.** Under `"local"`, views of a reFLOP tensor are reFLOP tensors
(operations on them still return CPU tensors); this is the one visible change
for code that relied on the old behavior. In-place operations under
`"local"` run on the client and send their result back, so a writing loop
under `"local"` uploads each result. Graphs outside placement are unchanged
(ResNet-18 training registers the same graph before and after). Tests:
`tests/e2e/test_placement.py` (writes in every mode against PyTorch, the
cost model still choosing the client for the large scatter, views reading
only their part, training and gradient accumulation under `"local"`).

## ADR-035: Each worker gets its own memory limit below the shared one

**Context.** Workers shared one cgroup `memory.max` (the host-RAM pool above
the floor), and each worker leaf only had `pids.max` and `memory.oom.group`.
When the shared limit was reached, the kernel killed the largest worker, not
necessarily the one growing: one Guest could get another Guest's larger
session killed (issue #16). A worker was also told at spawn that its budget
was the whole pool, although other workers already used part of it, and its
own checks had gaps: each upload stream was checked alone while allocating
its whole buffer up front, finishing an upload copied the data twice more,
and a fetch held about four copies of the data.

**Decision.** The RAM rail (every 500 ms) sets each worker leaf's
`memory.max` to its own use plus the pool's free headroom, less a margin of
1/8 of the headroom (at least 32 MiB, never more than the headroom). The
margin is what makes it work: without it the worker's own limit and the
shared one coincide, and anything another worker adds before the next tick
makes the shared limit fail first; then the kernel kills the largest worker
again. A new worker starts with a limit and a budget of the free headroom.
A suspended worker has no limit of its own while suspend moves its GPU
memory into its host RAM; `suspendAll` already checks that against the
headroom. Inside the worker, uploads in progress are counted together
against the budget, the upload buffer becomes the tensor (CPU) or is copied
to the device once, and a fetch makes one host copy per tensor (`.cpu()`)
and builds its frames from it before sending.

**Alternatives.** A static per-worker limit equal to the whole pool (what a
worker is told at spawn): the pool can still be filled by one worker and the
kernel still picks the largest. A static share of the pool per worker: one
Guest on an idle machine could not use most of it, and lowering the share
below a worker's use when another worker starts would OOM-kill it. A larger
margin (half the headroom): a single large allocation would fail while the
pool has room. `memory.high` throttling: slows the worker instead of
bounding it, and the shared limit can still be reached.

**Consequences.** A worker that grows past what is free is OOM-killed
alone; the kernel test (`TestWorkerLimitsKillTheGrowerNotTheBiggest`, needs
a delegated scope) shows the old setup killing the innocent larger worker
and the new one killing the grower. Two workers that grow within the same
tick can still reach the shared limit together. One worker alone can take
7/8 of the free pool in one allocation and all of it step by step. Without a
delegated cgroup nothing changes (the rail still kills the largest worker
below the floor). Streaming a fetch from a host buffer filled with
`torch.frombuffer(...).copy_(gpu_tensor)` returned zeros now and then
through the in-process connection in the full e2e suite, while `.cpu()`
never did; the cause is not known (BUGS.md), so the fetch uses `.cpu()`.
Tests: `tests/security/corpus/test_worker_memory.py`, `cgroup_test.go`,
`workermem_test.go`.

## ADR-036: Keep the explicit default and seed every session

**Context.** Opening a CPU session through `placement("remote-cpu")` made it
the default. `reflop.load(name)` then restored into the CPU session, and
`reflop.seed(n)` left the GPU RNG untouched.

**Decision.** Only explicitly opened sessions enter the default session stack.
`reflop.seed(n)` reseeds all open sessions and remembers the seed for new
sessions, even when called before opening a session. The PyTorch seed hook
continues to reseed open sessions.

**Alternatives.** Adding a session argument to `reflop.seed` would let callers
reseed one session at a time. It would leave existing calls dependent on which
session opened last.

**Consequences.** Snapshot and checkpoint calls without a device index keep
using the explicit default when placement opens a CPU session. Opening a
CPU session explicitly still makes it the default. The server uses the
existing reseed request.

## ADR-037: Fetch large execute results in chunks

**Context.** Reading an unflushed tensor could put its entire contents in
an execute response. A tensor of 64 MiB already exceeds the default frame
limit once the response includes its metadata.

**Decision.** Give the combined inline results a budget of one quarter of
the server's advertised frame limit, capped by the client's frame ceiling.
When a result would exceed that budget, store it on the worker and use the
existing chunked fetch. Reuse the output's handle when the execute already
stores it. Otherwise allocate a temporary handle and free it when the read
finishes or fails. Wait for the execute response before sending the fetch
so validation and execution errors reach the caller.

**Alternatives.** Raising the maximum frame size would increase the maximum
memory consumed by a single response and leave a cutoff for larger tensors.
Fetching every result in chunks would add a round trip to scalar reads and
other small results.

**Consequences.** Small results still travel in the execute response.
Larger reads use the existing fetch size limits and chunk validation.
The change works with the existing worker and wire protocol.

## ADR-038: Keep implicit CPU placement with the selected Owner

**Context.** `placement("remote-cpu")` could reuse a CPU session from
another paired Owner. With no open CPU session, it could open one on the
configured default server even when the operation selected another Owner.

**Decision.** Resolve the operation's reFLOP session before assigning CPU
placement. Reuse a CPU session only when its pinned server fingerprint and
authenticated Guest ID match. To open a new CPU session, use the selected
connection's pinned server entry and Guest key. An unavailable CPU raises an
error. In-process workers reuse or open an in-process CPU session.
Assign each new CPU peer an available device index when it registers, so
concurrent opens cannot overwrite an Owner's session.

**Alternatives.** Looking up the selected server again by alias would allow
a pairing change to redirect an existing session's CPU work. Using the
configured default would ignore an operation that names a device on a
different Owner.

**Consequences.** Explicit device selection still permits moves between
Owners. An implicit CPU session stays out of the default stack. Existing
servers can use the fix through the Python client update.

## ADR-039: Materialize conj() views in the view chain

**Context.** PyTorch's `conj()` returns a view with the conjugate bit set,
and the kernel that reads the view applies the conjugation. A reFLOP wrapper
tensor did not carry the bit, but its meta tensor did, and the worker's
tensor did too. So the client and the server disagreed about the tensor.
Reading the view failed because the worker's byte copy rejects conjugate
views. `.imag`, `@` and `view_as_real` raised errors on the client. The
in-process worker returned unconjugated results whenever a flush started
inside `__torch_dispatch__`, because PyTorch turns off the Conjugate and
Negative dispatch keys there.

**Decision.** The client records `aten._conj` as `aten.conj_physical` in the
tensor's view chain. Reads replay the chain and get conjugated values. A
write through the view is inverted by conjugating again. reFLOP tensors and
their metas never set the conjugate bit. `as_strided` over a chain that holds
this step raises `UnsupportedOperatorError`, because `as_strided` addresses
the base's storage and the conjugated step has a storage of its own. Any other
view that sets the conjugate or negative bit also raises. The worker applies
both bits to every output before it stores, returns or fetches the tensor, so
handles hold plain values. The in-process worker runs under the dispatch key
sets of a fresh thread with the caller's dispatch and function modes turned
off, which is the state of a reflopd worker process.

**Alternatives.** Setting the conjugate bit on the wrapper makes PyTorch's
conjugate fallback emit its own conjugation on the client, which applies the
bit a second time on the server. Recording `_conj` as a plain functional
op would break aliasing, so writes through the view would not reach the base.
Running the in-process worker on its own thread gives the same dispatch state
but adds a thread handoff to every request.

**Consequences.** `z.conj()` costs one materialized copy on the server. On a
reFLOP tensor, `is_conj()` is `False` where PyTorch reports `True`, and
`view_as_real(z.conj())` works where PyTorch asks for `resolve_conj()`
first. Other clients can still send `aten._conj` and get plain values back.
The fix is in both the client and the worker. An updated client works with
an older reflopd.

## ADR-040: Validate view backward ops against `input_sizes`

**Context.** `select_backward`, `diagonal_backward` and `slice_backward` take
`grad_output`, `input_sizes` and the forward view's arguments. V3 checked
every dim-like argument against the rank of the first tensor input, which here
is `grad_output`. For `select_backward` and `diagonal_backward` that tensor has
one dim fewer than the input, so valid graphs were rejected: a `select` or
`.real`/`.imag` on any dim past the first, and most `diagonal` dims, could not
be differentiated. PyTorch's meta kernels for the three ops return
`empty(input_sizes)` and check nothing else. V4 passed graphs with an
out-of-range index, identical diagonal dims or a `grad_output` of the wrong
shape. The device kernels then allocated `zeros(input_sizes)` and raised on
the host, which breaks I3.

**Decision.** For an op with an `input_sizes` list, V3 checks the dims against
`len(input_sizes)`. `meta.OVERRIDES` gives the three ops a V4 meta function.
It builds a meta tensor of `input_sizes`, runs the forward view on it
(`select`, `diagonal` or `slice`, which check dim, index and offset), and
requires `grad_output` to have that view's exact shape. The output limits
apply to the result as before.

**Alternatives.** Adding the three ops to `DIM_PLUS_ONE` would fix the
rejection for `select_backward` and `diagonal_backward`, but it ties the
check to `grad_output`'s rank and leaves V4 checking nothing. PyTorch's
kernels broadcast a smaller `grad_output`; the exact shape is stricter than
that, but autograd always gives the exact shape.

**Consequences.** Training that reads one position of a dim, such as
`x[:, -1]`, works on reFLOP. A malformed graph for these ops fails at
registration instead of after an allocation. The forward scatter ops
(`select_scatter`, `slice_scatter`, `diagonal_scatter`,
`as_strided_scatter`) have the same unchecked meta kernels and are left for a
separate change (`docs/THREAT_MODEL.md`, residual risks).

## ADR-041: Validate the scatter ops the way their kernels run

**Context.** PyTorch's meta kernels for `select_scatter`, `slice_scatter`,
`diagonal_scatter` and `as_strided_scatter` return a tensor like `self` and
check nothing. V4 passed a bad index, dims or offset, a `src` of the wrong
shape, and an `as_strided` view past the end of storage. The device kernel
then allocated its output and raised on the host before it read anything
(I3). No read went out of bounds, and V5 already counted the output. The
client sends these ops for every write through a view (ADR-040 fixed the same
gap in the backward view ops).

**Decision.** `meta.OVERRIDES` runs each op the way its kernel does: clone
`self`, take the view of the clone (`select`, `slice`, `diagonal` or
`as_strided`), and require `src` to have the view's exact shape in any dtype.
The view checks dim, index and offset. The meta `as_strided` does not check
storage bounds, so the worker checks them against the clone with `_reach`, and
skips views without elements, as PyTorch does. A view that writes one element
twice through a zero stride is rejected, as PyTorch's internal overlap check
does; other overlapping views are accepted, as in PyTorch. The output is the
meta clone, with the same strides PyTorch reports. Index, offset and size
arguments are always graph constants (scalar inputs bind only to float and
Scalar arguments), so the check at registration covers every execute.

**Alternatives.** Rejecting every overlapping `as_strided` view would be
simpler but would refuse graphs PyTorch runs. Checking `src` only for
broadcastability would accept graphs every kernel rejects. A differential test
over the whole opset (meta against CPU on malformed arguments) would find the
remaining ops of this kind; it is planned separately.

**Consequences.** A malformed scatter graph fails at registration with
`SHAPE_MISMATCH/V4_META` instead of at execute. A test runs about 2,400 cases
per device against PyTorch's kernels and requires the same accept or reject
decision for each one, and the same values when accepted.

## ADR-042: Check backward, weight_norm and embedding_bag inputs against the forward

**Context.** The meta/kernel parity test (#21) runs about 13,000 recorded
and mutated op calls per device through the worker and through PyTorch's own
kernels. It found kernels that read or write out of bounds on inputs V4
accepted, because PyTorch's meta kernels check less than the kernels assume:

- The pooling backward ops (`_adaptive_avg_pool2d/3d_backward`,
  `adaptive_max_pool2d/3d_backward`, `max_pool2d/3d_with_indices_backward`,
  `avg_pool2d/3d_backward`) index `grad_output`, `indices` and `self` with
  each other's sizes. A `grad_output` with another batch size, or a `self`
  with an empty dim, crashed the CPU worker (SIGSEGV or SIGABRT) or returned
  memory it does not own.
- `_log_softmax_backward_data` on CPU reads `output` with `grad_output`'s
  sizes and accepts any pair.
- `_weight_norm_interface` and its backward read `v.size(dim)` elements of
  `g` and of the norms without checking their shapes.
- `_embedding_bag_backward` and `_embedding_bag_dense_backward` read
  `bag_size`, `maximum_indices`, `per_sample_weights` and `offset2bag` with
  `grad`'s and `indices`' sizes. With an empty `offset2bag` the kernels
  derive the bags from `offsets`, which only the forward checked. On CUDA an
  empty embedding dim (`grad` of shape `(bags, 0)`) is an illegal memory
  access, as is the same in `embedding_dense_backward`.
- `_embedding_bag` with empty `offsets` but non-empty `indices` (indices and
  no bags) crashes the CPU kernel in max mode.

The worker is sandboxed per session, so a crash ends only the session that
sent the graph. But these are reads and writes outside a tensor's memory,
and I3/I4 require such inputs to be rejected before a kernel launches.

The same run found that a `Device?` argument sent as `None` left factory ops
(`aten.full`, `zeros`, ...) on the CPU, in meta inference too, before any
size limit is checked: `aten.full([2**31, 3])` allocated 25 GB on the host
while being validated.

**Decision.** `meta.OVERRIDES` gains a check for each op, run before the
op's meta kernel. Each check requires the shapes autograd passes: run the
forward on a meta tensor of `self` (pooling), or derive the shape from the
saved tensors (weight_norm, embedding_bag), and require `grad_output` and the
saved tensors to have that exact shape and dtype. The rules:

- pooling backward: `self` and `grad_output` have the same rank (unbatched
  or batched), `self` has no empty non-batch dim, and `grad_output` (and
  `indices`, int64) is exactly what the forward on `self` gives;
  `_adaptive_avg_pool2d/3d` reject an empty non-batch dim too.
- softmax backward: `grad_output` has `output`'s shape and dtype.
- weight_norm: `dim` is 0 or `v.dim() - 1` (not wrapped, as the kernels
  assert), `g` and the norms have `v.size(dim)` along `dim` and 1 elsewhere,
  `g` has `v`'s dtype, the norms are float32 for half and bfloat16 `v`.
- embedding_bag backward: `grad` is `(bags, D)` with `D > 0`, `indices` 1-D,
  `bag_size` `(bags,)`, `offsets` `(bags,)` or `(bags + 1,)`, `offset2bag`
  `(indices,)` (empty only for `_embedding_bag_backward`, which can rebuild
  it), `maximum_indices` `grad`'s shape in max mode, `per_sample_weights`
  `(indices,)` in `grad`'s dtype. The runtime validator checks `offsets` as
  the forward does (starts at 0, non-decreasing, within the indices).
- `embedding_dense_backward`: `grad_output` is `indices.shape + (D,)` with
  `D > 0`.
- `_embedding_bag`: `weight` is 2-D with `D > 0`; empty `offsets` need empty
  `indices`.

V3 maps a `None` `Device?` argument to the session device, the only device a
session has, so meta inference runs on `meta` and execution on the session
device.

**Alternatives.** Matching PyTorch exactly would accept the inconsistent
calls PyTorch's CPU kernels run out of bounds; the worker is stricter than
PyTorch on purpose for these ops, and every call autograd makes still
passes. Checking only the case that crashed in each op would leave its
neighbours (another dim, another dtype) to the next fuzzer. Rejecting a
`None` device would break no honest client but would change an accepted
graph shape for no gain.

**Consequences.** These calls fail at registration with
`SHAPE_MISMATCH/V4_META` (or `RUNTIME_CHECK/E2` for `offsets` values). The
parity test (`tests/security/corpus/test_meta_parity.py`) runs on every CI
build and fails on any kernel crash, any value difference, any call the
worker runs and PyTorch rejects, and any new kind of disagreement. Its
`KNOWN` table lists, per op, the disagreements that remain and are safe:
mostly calls V4 accepts and the kernel rejects after allocating its output
(I3, for example mixed dtypes in `mm` or `convolution`), and a few
deliberate rejections (`sparse=True`, strided `empty_strided`). An entry
that stops occurring fails the test, so the table only shrinks.
`tests/security/corpus/test_kernel_bounds.py` holds one case per unsafe
call and checks that the calls autograd makes still run.

## ADR-043: Check more kernel inputs, found by wider parity coverage

**Context.** The parity test (ADR-042) covered 204 ops. Seed programs for
losses, norms, linear algebra, distances, FFT, grid sampling, activations,
`_foreach` ops and the reflop fused optimizers raised that to 394 ops and
about 23,000 cases per device. The new cases found more kernels that read or
write out of bounds, or kill the CUDA context, on inputs the worker accepted:

- `_cdist_backward` and `_pdist_backward` read `grad_output`, `cdist`/`pdist`
  and the inputs with each other's sizes (CPU SIGSEGV on an empty
  `grad_output`; other mismatches returned memory the tensors do not own).
- `_fft_r2c` and `_fft_c2r` index with `dim` as given; `torch.fft` wraps
  negative dims first, and a negative one crashed the CPU kernel.
- The batch norm family reads `weight`, `bias` and the statistics at every
  channel: a 0-d `weight` read past its end, and on CUDA a float64
  `running_mean` beside a float32 input was read as float32.
- `grid_sampler_2d/3d` (and backward) switch on the interpolation and
  padding modes without a default; an unknown mode computed from
  uninitialized values.
- The fused optimizers (`fused_adam`, `fused_adamw`, `fused_sgd`,
  `fused_adagrad`) walk every state list with the param's size and dtype;
  V4 checked only that params and grads match. `amp_unscale_and_check` and
  `amp_update_scale` read one element of `found_inf`, `inv_scale`, `scale`
  and `growth_tracker` unchecked.
- `native_layer_norm_backward` crashed the multi-threaded CPU kernel on a
  `grad_out` of another shape (V4 already rejected it through PyTorch's meta
  kernel; the worker now checks the whole contract itself, as for group
  norm).
- On CUDA, `binary_cross_entropy` asserts on the device that every input
  and target value is in [0, 1]. One value outside, or NaN, ends the CUDA
  context, and the session with it. The CPU kernel raises for the same
  values.

The same run found that reading a one-element strided view (`x[::12]` of
ten elements) failed: PyTorch calls a tensor contiguous whatever the stride
of a size-1 dim, `reshape(-1)` keeps that stride, and `view(torch.uint8)`
refused it. Returned values, fetches, checkpoints, uploads and tensorpacks
all went through that path.

**Decision.** As in ADR-042, V4 requires the shapes and dtypes autograd and
the optimizers pass:

- cdist backward: `grad_output` and `cdist` are what `_cdist_forward(x1, x2)`
  gives (batch dims broadcast), `x1` and `x2` share a dtype; pdist backward:
  `self` is 2-d and `grad_output` and `pdist` have `n * (n - 1) / 2`
  elements.
- FFT: `dim` lists distinct dims from 0, not negative ones.
- batch norm (`native_batch_norm`, the `_native_batch_norm_legit` variants
  and the backward): `weight`, `bias` and the running statistics are
  `(C,)` and share one dtype, the input's or float32 for half and bfloat16
  input; the saved statistics are `(C,)`, or empty from an eval-mode
  forward; `grad_out` has the input's shape and dtype.
- layer norm and group norm (and backward): `normalized_shape` is input's
  trailing shape, `N`, `C` and `HxW` describe input, `group` divides `C`,
  weight and bias match, and the backward's `mean` and `rstd` are what the
  forward gives.
- grid sampler: modes PyTorch defines (interpolation 0-2 in 2-d, 0-1 in 3-d;
  padding 0-2); the backward's `grad_output` is what the forward gives.
- fused optimizers: every state tensor has its param's shape and dtype,
  `max_exp_avg_sqs` is empty without amsgrad, each state step has one
  element, `grad_scale` and `found_inf` are one float32 element; AMP's
  scalars are one float32 element and `growth_tracker` one int32 element.

`binary_cross_entropy` gets a runtime validator (`bce`, E2): input and
target values must be in [0, 1] before the kernel launches.

The byte paths view a contiguous tensor's storage directly
(`as_strided((numel,), (1,))`, no copy) instead of `reshape(-1)`.

The parity harness runs no reference kernel on CUDA for a call the worker
refuses: the CUDA BCE kernel's assert on such a call ended the test
process's CUDA context. False rejections are checked on the CPU.

**Alternatives.** Rejecting `binary_cross_entropy` on CUDA sessions would
break `F.binary_cross_entropy`; checking only input values would leave the
target assert. Copying every tensor before converting it to bytes would fix
the strided read too, at one extra copy of every returned value.

**Consequences.** The new rejections are `SHAPE_MISMATCH/V4_META`, and
`RUNTIME_CHECK/E2_RUNTIME` for BCE values. The parity test's `KNOWN` table
grows with the newly covered ops' safe disagreements (I3, and a few calls
the worker fails closed at E3 because PyTorch's meta and CPU kernels
disagree on an auxiliary output's shape). A new test requires every seed of
a strictly checked op, a call PyTorch itself makes, to pass V4, since the
parity test does not report false rejections for those ops.

## ADR-044: Fuzz the worker's graph pipeline; count view memory in V5

**Context.** Decoding and validating a graph (V1-V5) and running it is the
main surface a Guest reaches, and it was tested only with hand-written cases
and the parity test, which checks one op at a time (GH#4). CI fuzzed only
the Go framing, safetensors and manifest parsers.

**Decision.** `tests/security/fuzz` adds a structure-aware fuzzer that
drives an in-process CPU worker through its real entry points
(`wire.Channel.recv`'s decode and checks, then `Session.handle`). Three
generators: random graphs built from the opset by schema type (unknown op
ids, wrong arities and argument kinds, dangling and forward references, odd
dtypes, shapes and enum values); graphs chained from the parity seeds, which
pass V4 often enough to reach V5, bindings, runtime checks and execution
(about 40% of them run); and byte mutations of serialized envelopes. Every
case comes from a seed and an index. The properties: decode fails only with
a decode or protocol error; no exception escapes `Session.handle`, and every
request gets one final response, a result or a structured error with a
stage, never `INTERNAL` (except the known E3 output-shape check); a result
has the registered output metadata; an execute holds no more memory than V5
computed, measured over every storage created while it runs, within an
allowance for transient copies; the worker keeps serving. CI runs 5,000
cases from fixed seeds (a few seconds); `.github/workflows/fuzz.yml` runs
200,000 from fresh seeds nightly, and the Go fuzzers for 5 minutes each.
Failing cases are saved as replay files (framed worker envelopes) and added
to `tests/security/fuzz/corpus/`.

The first runs found:

- A Tensor argument may be a wrapped Python number (V3 allows it for scalar
  promotion); validators that call `.dim()` on it raised `AttributeError`
  out of `Session.handle`. The static and runtime validator wrappers now turn
  it into a rejection.
- A shape with a zero dim beside huge ones (`[0, 2**62, 2**62]`) has no
  elements, passed the element limit, and overflowed the strides when V4
  built its meta tensor. V2 bounds the product of the nonzero dims; V4 turns
  a failure to build an input's meta tensor into a rejection.
- `new_empty_strided` accepted any strides: 18 elements reaching `2**31 * 2`
  into their storage reserved about 17 GB for a tensor V5 counted as 72
  bytes. It now has `empty_strided`'s validator (dense, non-overlapping).
- V5 counted views as free and freed a view's base at the view. A graph
  that expanded a 0-d input to `[2**31, 2]` and returned it was estimated at
  1.4 KB; returning it copied 16 GiB (`max_fetch_bytes`) on the host, past
  the device quota and the host budget. The same graph with a stored view,
  fetched later, did the same.

V5 now keeps a view's base alive as long as the view (`alias_last_use`),
and adds the size of every non-contiguous view output at the end of the
graph, the copy that returning or fetching it makes (`.contiguous()`).
Contiguous views (a slice along dim 0, `view`, `reshape`) add nothing.

Measured on an RTX 5070 (V5 compares against 11.48 GiB): a graph whose
output is `x.t()` of a tensor it makes registers up to `x` = 11.48 GiB under
the old rule and 5.74 GiB under the new one; fetching that output already
ran out of memory above about 5.5 GiB (it needs a second copy). Only storing
such a view and never reading it worked between 5.74 and about 10.5 GiB,
and the client never stores a view: it keeps views as view chains and stores
their base. Across eleven common patterns and four training workloads
(ResNet-18, a 6-layer transformer, an LSTM, an MLP), the copy term added
bytes only when the program read a non-contiguous view, which makes that
copy. The alias term corrected an undercount: the transformer's training
step was estimated at 1128 MiB beside inputs and measured 1789 MiB; the new
estimate is 1808 MiB. ResNet-18, the LSTM and the MLP changed by at most
32 MiB; cuDNN workspaces, which neither rule counts (still so, ADR-189), keep ResNet and the
LSTM above both estimates.

**Alternatives.** Hypothesis or atheris: Hypothesis shrinks failures, but
graphs need tight control of references, schema types and inferred output
metadata, cases must replay from a seed alone, and each failure is saved as a
replay file anyway; atheris needs a clang build. Checking a returned view's
copy at execute time (E1) instead of in V5 is precise for stored views but
leaves a later fetch unchecked unless fetch streams without the copy.

**Consequences.** Graphs that output large non-contiguous views, and graphs
whose temporaries are read through views, get a larger estimate and can be
refused with `OUT_OF_MEMORY` or `QUOTA` at V5 where they used to fail
during execute. The fuzz session caps `max_fetch_bytes` at 64 MiB and the
device quota at 256 MiB so a fuzzed size never reaches the allocator. Not
yet fuzzed: uploads, fetches, datasets, snapshots and checkpoints.

## ADR-045: Unregister in-process CUDA snapshot buffers at teardown

**Context.** Snapshot and checkpoint staging uses two host buffers registered
with CUDA. A daemon worker owns its process. An in-process worker can go away
while its CUDA context is still alive. Reusing a freed buffer's address could
leave a later copy targeting a stale mapping, silently corrupting saved data.

**Decision.** Track each successful registration, including when only the
first slot registers. Closing the in-process connection or replacing its
worker waits for the writer, then unregisters the buffers on the worker's
device before releasing them. The writer drains its copy stream even if a
file write fails. If CUDA reports an unregister error, surface it and keep
that buffer alive until it can be unregistered or the process ends.

**Alternatives.** Relying on Python garbage collection ties cleanup to when
the last reference disappears. Disabling pinning for local sessions avoids
registration cleanup but changes the copy path used for diagnostics.

**Consequences.** In-process close and recovery can wait for an outstanding
write. Daemon processes still release their registrations at exit. CPU tests
check teardown order and partial registration. CUDA tests compare snapshot
restores and checkpoint recovery across repeated session openings.

## ADR-046: Validate explicit device indexes before opening a session

**Context.** The session registry uses Python integers. PyTorch stores a
device index in a signed 8-bit integer. An out-of-range index could become
a different index in the returned device and select the wrong session.

**Decision.** Normalize explicit integer indexes and check the range 0
through 127 before looking up or opening a session. Use the same upper
bound when assigning indexes to implicit CPU sessions. The device returned
to the caller and the session registry use the same index.

**Alternatives.** Checking the device after opening a session would catch
the mismatch after the connection was made. Taking the index from PyTorch
without checking the input could still select a different session.

**Consequences.** Invalid indexes leave existing sessions and their checkpoint
settings alone. Valid device indexes and automatic CPU placement keep their
existing behavior. The change works with existing daemons.

## ADR-047: Bind pairing to a physical GPU

**Context.** Multiple GPUs can share a listener. A host-wide pairing can use
any served card, and the Guest CLI cannot save two pairings for one daemon.
Physical indexes can change between restarts.

**Decision.** The Owner selects a card by physical index or full UUID. The
daemon records the UUID with the invite and the resulting identity. Only
that card and the configured CPU are visible to the identity. The daemon
checks the scope before starting or resuming a worker. Checkpoints, datasets,
quotas, and revocation use the GPU identity. The Guest pins the daemon key,
stores a separate Ed25519 key for each GPU pairing, and rejects duplicate
hardware UUIDs. SSH keeps the forced command and uses a separate restricted
key for each pairing.

**Alternatives.** One listener per GPU would require separate addresses or
ports. Client-side selection alone would leave every GPU accessible to the
same Guest. Index-based grants could change scope when the GPU order changes.

**Consequences.** Existing host-wide pairings retain access and data. New
GPU invites require updated clients. Clients choose a default for future
sessions with `reflop use`. Selecting explicit CPU placement still uses the
pairing's own identity.

## ADR-048: Local GPU names and authenticated status

**Context.** GPU pairing names repeat the address shown by `reflop status`.
Guests also need to know whether a paired GPU is available and change its
name after pairing.

**Decision.** Derive new GPU aliases from the reported model and add numeric
suffixes starting at `-2` when a name is already in use. The address stays
in its own column. `reflop rename` updates the saved alias and the default
in a single configuration write. The status list checks each pairing using
the existing pinned handshake and reads the advertised devices without
opening a compute session.

**Alternatives.** Including the address in the alias made it longer.
A port check alone could pass even when the pairing was revoked or the
GPU was unavailable. Opening a compute session could start a worker.

**Consequences.** Previously saved aliases still work. Renaming changes
the name used by Guest commands and scripts. An offline row can mean that
the endpoint is unreachable, authentication failed, or the paired GPU is
absent from the device list.

## ADR-049: Close the rest of the worker input surface

**Context.** The parity test (ADR-042, ADR-043) and the graph fuzzer
(ADR-044) left gaps, listed as #25. About 90 kinds of call passed V4 and
then failed in the kernel after it had allocated its output (I3; the parity
test listed them in a `KNOWN` table). A few kernels returned auxiliary
outputs in another shape than their meta kernel, which failed closed at E3
with `INTERNAL`. `_ctc_loss` returned uninitialized memory (I13). Uploads,
fetches, datasets, snapshots and checkpoints were not fuzzed, and neither
harness had run on CUDA.

**Decision.** V4 gets two tables keyed by op name. Both know the session's
device.

- `prechecks.py` runs before the meta kernel and refuses what that device's
  kernel refuses. Each rule comes from running the meta, CPU and CUDA
  kernels on the same inputs. 143 ops have a rule. The families: mixed
  operand dtypes where the kernels need one (`mm`, `addmm`, convolution and
  its backward, `index_*`, the losses, the norms); wrong-length
  `output_size` in the adaptive pools; upsampling with an empty dim, or
  with a scale far below output/input (the nearest and linear kernels read
  past the input, and the CPU antialiased kernel overflowed a host buffer
  at a scale of 1e-10); fill values that overflow the output dtype (c10's
  `overflows`, which differs between devices); factory, random and
  reduction dtypes a kernel does not have; the conversions in `linspace`,
  `logspace` and `arange`; `pin_memory=True`; `_fused_rms_norm` and its
  backward; the `_thnn_fused_*` cells.
- `outmeta.py` gives an output the shape and dtype the device's kernel
  returns where the meta kernel says otherwise. Examples: the losses
  compute in `self`'s dtype while the meta promotes with `target` (we
  follow the kernel); `_embedding_bag`'s auxiliary outputs; the batch norm
  statistics in eval mode; `log_sigmoid_forward`'s buffer; the layer and
  group norm statistics. `codegen/gen.py` copies the file to the client as
  `reflop/_outmeta_generated.py`, and `gen.py --check` keeps the two equal.
  The client records the same metas, so a later graph that binds one of
  these outputs declares what the worker holds. The client no longer
  decomposes eval-mode batch norm on CPU sessions.

The other worker changes:

- An `ALLOC` op refuses scalar graph inputs at V3. V4 and V5 see only a
  placeholder for a scalar input, so `arange(end)` with `end` as an input
  was sized as if `end` were 1. Allocating ops take literals.
- V5 adds the workspace `affine_grid_generator` allocates besides its output
  (`cost.WORKSPACE`). An empty grid of size `[2, 1, 0, 2**31]` asked for
  8 GB past the quota.
- E2 checks that `bernoulli`'s probabilities are in [0, 1] and `normal`'s
  std is at least 0. The CUDA kernels assert both on the device, which ends
  the CUDA context.
- `_ctc_loss` writes `-inf` to the `log_alpha` entries its kernels leave
  unwritten, the value they write elsewhere outside the lattice. The
  backward reads only the written entries.
- A bool tensor built from Guest bytes (an upload, a snapshot or checkpoint
  restore, a dataset shard) has every non-zero byte set to 1. C++ kernels
  assume 0 or 1, and they disagree on other bytes.
- Uploads, safetensors headers and V4 outputs bound the product of the
  non-zero dims, so every handle's strides fit in int64 and every stored
  handle reads back from a snapshot.
- An execute counts the handles it will store before it runs, so a commit
  cannot store some outputs and then fail.
- Datasets: every refusal is `ERROR_DATASET`, every descriptor is closed,
  a manifest names each tensor once, and gathers and the resident copy
  read shard by shard. They no longer concatenate the whole dataset on the
  host.
- A snapshot restore checks each tensor's rank against `max_dims`, and tries
  a restored RNG state on a scratch generator first, so the commit cannot
  fail halfway.
- Validator fixes: `masked_scatter`'s mask broadcasts with `self`;
  `empty_strided` accepts the strides PyTorch gives an empty tensor; `tile`'s
  `dims` are repeat counts, not dimensions; `expand` of a size-0 tensor to a
  negative size is a shape error.

Tests:

- The parity test has no `KNOWN` table. A call that V4 accepts and the
  kernel refuses fails it. The exceptions are the calls a rule refuses on
  purpose (`DELIBERATE`) and floats that reach the worker as scalar inputs,
  which V4 cannot see (ADR-011). It also fails when a precheck rule refuses
  none of its op's cases, or when a meta shape or dtype differs from the
  kernel's. `parity_grid.py` adds dtype-by-value grids for factories, random
  ops, reductions and fills. With mutations this is about 87,000 calls over
  448 ops on CPU and 89,600 over 454 ops on CUDA. The seeds of CUDA-only
  kernels (the fused cells, `_fused_rms_norm`, `_scaled_mm`) are recorded
  in a child process, because recording them in the test process breaks
  later CUDA work there (#28).
- A sequence fuzzer (`seqgen.py`, `seqrun.py`) drives uploads, fetches,
  frees, reseeds, pings, unknown graphs, datasets over real shard files,
  snapshots and checkpoints. Its properties include ADR-044's. It adds:
  a fetch returns the stored bytes; a failed upload releases its
  reservation; a failed execute or restore leaves the handles as they
  were; no descriptor or mapping outlives its case. CI runs 400 sequences.
  The nightly workflow runs 10,000 in a job of its own.
- `REFLOP_FUZZ_DEVICE=cuda` runs both fuzzers on CUDA. Each seed runs in a
  child process, which is restarted after the case that killed it
  (`isolated.py`). A device assert ends the CUDA context, and forking after
  CUDA is initialized is not safe.
- The fuzzers no longer allow E3's output-shape `INTERNAL` error.

**Alternatives.** Running every kernel on a scratch copy first, or on the
CPU first, would catch kernel refusals without rules. It doubles the work,
and the CPU and CUDA kernels refuse different calls. Refusing every call
with mixed dtypes would have been one rule, but the kernels accept many
(scalars, integer indices, half inputs to float32 norm parameters on CPU)
and the client sends them. For the mixed-dtype losses we kept the kernels'
result dtype instead of refusing the call.

**Consequences.** A call refused in V4 is one a kernel would have refused
after allocating, or one in `DELIBERATE`: for 35 ops a rule refuses some
inputs that one device's kernel would run, so that the rule is the same
on both devices. A Guest program that passed a scalar input to an
allocating op now gets a V3 error. The Python client records such values
as literals. The parity test takes under a minute on both devices.

An older client works with this daemon: its e2e suite passes against it.
A client of this version on a CPU session needs a daemon of this version
for eval-mode batch norm with gradients; an older daemon refuses that
graph at E3. No other e2e case regresses with an older daemon.

## ADR-050: Float8 on an allowlist of ops

**Context.** The meta kernels accept float8 tensors almost everywhere. The
CUDA kernels take float8 only to move, compare, index and matrix-multiply
it. Every other op passed V4 with a float8 input and then refused it after
allocating its output (I3). `_scaled_mm` takes many scaling layouts, and
cuBLASLt accepts only some of them on a given GPU.

**Decision.** A new opset flag, `FP8`, marks the 108 ops whose CUDA kernels
take float8: views, copies, factories, comparisons, indexing, `cat`,
`stack`, `where` and `_scaled_mm`. V4 refuses a float8 tensor or dtype on
any other op (`prechecks.float8`), and refuses float8 promotion with
another dtype, which CUDA's `result_type` refuses. `_scaled_mm` takes
tensor-wise scaling (one scale per matrix) and row-wise scaling (one per
row of `self` and per column of `mat2`), with the dtypes cuBLASLt takes for
each. Other scaling is refused. A CPU session never offers float8.

**Alternatives.** Checking each op's float8 support with a rule per op
would grow with every new PyTorch release. Refusing float8 everywhere
except `_scaled_mm` would break the casts and views a float8 program needs.

**Consequences.** On CUDA the parity test also runs a float8 cast of every
seed. It fails when an `FP8` op runs no float8 case, or when the worker
refuses a cast that the kernel runs. Three ops whose kernels take float8
for some arguments only (`abs`, `pow`, `native_dropout`) are not `FP8`
ops; the test lists them. Supporting
float8 in a new op means adding the flag and the parity cases. `docs/OPSET.md`
lists the flag.

## ADR-051: Ban the fused CUDA attention and cuDNN RNN kernels

**Context.** Probing the CUDA kernels with Guest-controlled inputs (#25 B)
crashed the worker process in eight ops:
`_scaled_dot_product_{flash,efficient,cudnn}_attention` and their
backwards, and `_cudnn_rnn` and its backward. `_cudnn_rnn` raised SIGFPE
for `weight_stride0=0` and segfaulted when `batch_sizes` started with 0 or
held `2**31`. cuDNN attention segfaulted on q, k or v one element off, or
not contiguous. The efficient attention backward segfaulted with dropout,
and hit an illegal address when `out`'s last dim was 0. Its forward hit a
misaligned address when `value`'s last dim was one off. Hundreds of other
calls passed V4 and failed after allocating. Training-mode `_cudnn_rnn`
cannot pass V4 at all, because its reserve buffer's size is known only to
cuDNN. The flash attention backward takes uint64 Philox state, which the
wire format cannot carry. The Python client sends none of these ops: SDPA
on the reflop device takes the math path, and the cuDNN RNN path needs
`is_cuda`.

**Decision.** The eight ops are `BANNED` in `opset.yaml`; their ids stay
reserved. V2 refuses them, and so does libreflop. Their capability keys
(`flash_attention`, `efficient_attention`, `cudnn_attention`) are gone, and
`rnn_fused` now covers only the `_thnn_fused_*` cells. The math and CPU
flash attention ops stay enabled.

**Alternatives.** Validating flash and efficient attention and banning the
rest: their crashes come from shape and alignment combinations inside the
kernels, which can change with each PyTorch release, so every release would
need the probing again. Validating all eight: there
is no way to size `_cudnn_rnn`'s reserve buffer before running it. A later
version could let the server pick the attention backend for an
`scaled_dot_product_attention` node, with inputs it built itself.

**Consequences.** Nothing changes for the Python client: attention already
ran the math kernel, and LSTM and GRU layers already ran as cells. The math
kernel is slower and uses more memory for long sequences. A C API program
that sent these ops gets a V2 error.

## ADR-052: One lock per client session; 0-dim tensors cross sessions

**Context.** The client's session state (the trace, its `depth`, the set of
written tensors) had no lock while ops were recorded: `sess.lock` was taken
only in `flush` and `synchronize`. When one thread flushed and replaced the
trace while another appended nodes, the second thread's node indexes pointed
into the trace that had been sent, and `GraphBuilder` raised `IndexError`
(bench B6). Separately, every reflop tensor is `reflop:0` to C++, so
`clip_grad_norm_`'s `clip_coef.to(device)` moved the coefficient to session
0, and the next `mul_` mixed sessions with a model in any other session
(bench B4). And `torch.linalg.inv`, `solve` and `cholesky` call
`aten._linalg_check_errors`, which is not in the opset (bench B11).

**Decision.**
- `tensor.dispatch` holds `sess.lock` (reentrant) for each op, and so do the
  factory kernels, `_copy_from`, uploads, fetches, reseeding, checkpoint
  cuts and captured replays. The lock is never held across `.backward()`:
  PyTorch runs this device's backward on its own thread while the caller
  waits. `Storage.__del__` can run on any thread during GC, so a release
  only appends to `pending_free` and sends frees only if it gets the lock
  without waiting. `_send_frees` takes entries from the front of the list,
  so an append made meanwhile is kept.
- An op that needs two sessions' locks (a move between sessions, or the
  0-dim case below) takes them through `tensor._locked`, in device index
  order, at the start of the op. Two threads moving in opposite directions
  cannot deadlock.
- When an op mixes sessions and every tensor from the other sessions is
  0-dim, those tensors are copied (fetch, upload) into the session of the
  larger tensors, as PyTorch lets a 0-dim CPU tensor join a CUDA op. This
  happens in `__torch_dispatch__`, below autograd, which has already
  recorded the op on the original tensors. The gradient of a moved tensor
  would therefore come back in the target session, and a later backward op
  that combined it with that tensor's own history would mix sessions in
  backward, which aborts the Guest ([#48](https://github.com/reflopai/reflop/issues/48)). So a 0-dim tensor that needs a
  gradient (grad mode on and `requires_grad`) is not moved, and neither is
  one the op writes to or returns a view of. Those ops raise as before.
- `aten._linalg_check_errors` is a client special: it fetches `info` (one
  sync, as PyTorch does on CUDA) and runs PyTorch's own check on the client.

**Alternatives.** Raising when a second thread uses a session, and
per-thread traces merged at flush (which breaks the one ordered trace per
session). For the 0-dim case: special-casing `clip_grad_norm_` (other
utilities use the same `.to("reflop:0")` pattern), and real C++ device
indexes per session (autograd relies on one device). Moving the tensor with
the differentiable `_move_session` above autograd, in `__torch_function__`,
would send gradients back to their session, but C++ composites never pass
through `__torch_function__`, and an op that writes to the moved tensor is
hard to recognize there. That can follow the backward work in [#48](https://github.com/reflopai/reflop/issues/48).

**Consequences.** Threads that share a session run their client-side work
one op at a time; the server ran them in order anyway. An uncontended lock
per op costs about 1% of client time for small ops, and ResNet-18 eager
steps on the in-process worker did not change measurably. Each 0-dim move
costs a fetch and an upload; `clip_grad_norm_` makes two per step outside
session 0. A learnable 0-dim parameter used with tensors from another
session still needs an explicit `.to()`.

## ADR-053: Backward on PyTorch's autograd thread

**Context.** PyTorch runs backward for the reFLOP device on a thread of its
own (`pt_autograd_0`) while the caller waits ([#48](https://github.com/reflopai/reflop/issues/48)).
An exception that leaves a Python callback on that thread (reFLOP's
`__torch_dispatch__`, a factory kernel, a gradient hook) aborts the process:
while it unwinds through `Engine::evaluate_function`, the stream guard's
destructor calls `PythonDeviceGuard::exchangeStream`, which is `noexcept`,
and `std::terminate` runs. It happens in most runs but not all (one probe
raised `SystemError` instead). Returning `NotImplemented` from
`__torch_dispatch__` does not help: PyTorch turns it into a Python error
too. `torch._C._acc.DeviceGuard` lets Python override only `type_`, and a
guard that cleared pending errors there still aborted. Registering the
backend without PrivateUse1 hooks makes backward refuse to run. The same
thread also sees none of the caller's thread-local state: the placement mode
(`placement("local")` backward ran on the server, `"remote"` could fall back
to the client) and the active session (a tensor that a backward formula
creates went to the default session).

**Decision.**
- No exception leaves reFLOP code on the autograd thread
  (`torch._C._current_autograd_node()` is set). An op that fails there keeps
  its error in its session and returns placeholders of its output shapes
  from the meta kernel. Reading a placeholder, or a tensor the failed op
  wrote to (an accumulated gradient), raises the kept error. Later backward
  ops on placeholders fail the same way without server work. The same
  applies to the factory and `empty` kernels and `_copy_from`, and to hooks
  registered with `Tensor.register_hook` and
  `register_post_accumulate_grad_hook`, which reFLOP wraps.
- `Tensor.backward`, `torch.autograd.backward` and `torch.autograd.grad` on a
  reflop tensor (`_backward.run`) carry the caller's placement mode and the
  root tensor's session to the autograd thread while they run, then raise a
  kept error. Backward from a client tensor does not pass through them: the
  next read in the session raises the error (as in ADR-033).
- Several backward calls in progress at once share one autograd thread: the
  most recent call's context applies to all of them.
- A `placement()` block saves and restores only its own thread's setting,
  so a block inside a hook leaves no mode behind on the autograd thread.

**Alternatives.** A plain C++ error with no Python error set, raised in
place of the op's: there is no way to raise one from Python. Recording the
mode and session on every forward op's `grad_fn`: correct with concurrent
backward calls, but it costs every forward op, and nodes created inside C++
composites would stay untagged. A process-wide `placement()` override: it
changes the mode for every thread, not only for backward.

**Consequences.** Every op checks whether it runs an autograd node (one
call into PyTorch; small CPU ops went from 35.3 to 35.8 µs on the client).
After a failure, backward keeps walking the graph without server work, and
the error is raised when it ends. Exceptions from hooks on `grad_fn` objects
and from module backward hooks (which use them) still abort, as does a local
CUDA backward next to reFLOP: once a PrivateUse1 backend is registered,
PyTorch treats it as the accelerator, and `Node::stream()` then ignores CUDA.
Both need changes in PyTorch.

## ADR-054: The upload quota covers every byte a Guest sends

**Context.** `reflopd quota set <guest> --upload-bandwidth` throttled only
dataset chunks (`PackChunk`). Tensor uploads, tensors sent inline with an
`Execute`, and graph registrations (whose constants carry data) were not
limited, so a Guest who uploads a batch every step, the normal way to train,
was not limited at all ([#17](https://github.com/reflopai/reflop/issues/17)).
The Owner guide and the limit advertised to the Guest
(`Limits.quota_upload_bytes_per_sec`) both read as covering every upload.

**Decision.** `clientConn.loop` charges every frame it reads from an
authenticated connection, length prefix included, to the identity's token
bucket, before the message is handled. One bucket per identity is shared by
its connections. The bucket sleeps the reading goroutine, so the connection
stops reading and TCP slows the sender; responses keep flowing, since the
worker's answers are written from another goroutine. The `PackChunk`
throttle is gone (it would count dataset bytes twice).

**Alternatives.** Throttling only the tensor data paths (dataset chunks,
`UploadTensor`, inline bindings): graphs and future message types would
stay outside the limit. Renaming the flag to `--dataset-upload-bandwidth`:
per-step uploads would stay unlimited.

**Consequences.** A limited Guest's training runs at most at the quota's
rate for the bytes each step uploads, and a request behind a large upload
waits for it, as dataset chunks already did. The Guest client has no read or
ping timeout that this can trip. Pre-authentication frames are not charged:
they are capped at a few KiB and have no identity yet.

## ADR-055: Quota commands resolve the Guest's pairing

**Context.** Since 0.2.10 (independent GPU pairings) an identity paired
with a GPU is named `alice@<gpu-uuid>`, and `reflopd users` shows `alice`
with a GPU column. `reflopd quota set alice` without `--gpu` stored the
quota under `alice`, which no such identity has, and every quota lookup
uses the identity's full name. Every kind of quota therefore limited nobody,
with no warning. Even on a one-GPU machine `invite` picks the GPU itself, so
an Owner who never typed `--gpu` hit this.

**Decision.** `quota set` and `quota clear` resolve the name
(`cli.quotaIdentity`). With `--gpu`, that GPU's pairing, which must exist.
Without it: the identity named exactly `alice` (paired before 0.2.10, or
with an Owner without GPUs), with a note when she also has GPU pairings;
otherwise her only active GPU pairing, and the command says which GPU; with
several, it refuses and lists them with their `--gpu` values; with none, it
refuses. `quota clear <name>` also removes a quota stored under exactly that
name, and `quota show` marks a quota whose name no identity has as "limits
nobody".

**Alternatives.** Only warning when the name matches no identity: the quota
would still be stored for nobody. Refusing every name without `--gpu` that is
not an exact identity: the plain command would fail in the common one-GPU
case. Migrating stored quotas to the scoped name at startup: the daemon
would change the Owner's settings without being asked, and with several
pairings it cannot know which one was meant.

**Consequences.** A quota can no longer be set before the Guest pairs.
Quotas stored the old way stay until the Owner clears them; `quota show`
points them out. `revoke`, `users delete` and `unpair` still take the full
selector: they already fail loudly ("no identity named") instead of doing
nothing.
## ADR-056: Embedding bag backward checks the last offset

**Context.** With an empty `offset2bag`, `_embedding_bag_backward` rebuilds
each index's bag from `offsets` (ADR-042). The runtime check accepted
offsets with one entry per bag or one more, starting at 0, non-decreasing
and at most the number of indices. With one more (the `include_last_offset`
layout), a last offset below the number of indices puts the indices after
it in a bag that `grad` does not have, and PyTorch's CPU kernel reads past
`grad`'s end: values from other memory reach the output, and a large enough
count crashes the worker. The parity test found it on CI only by chance:
`parity._retensor` seeded its generator with `hash()` of a string, which
Python salts per process, so each run checked different offsets, and the
values read past `grad` matched the reference in most processes.

**Decision.** `embedding_bag_backward_runtime` treats offsets with one
entry more than `grad`'s bags as `include_last_offset`: the last must equal
the number of indices, as the forward's check already requires.
`_retensor` seeds with `zlib.crc32` of the shape and dtype, so every run
generates the same inputs. `tests/security/corpus/test_kernel_bounds.py`
has the refused call and what autograd passes after an
`include_last_offset` forward.

**Alternatives.** Requiring exactly one offset per bag: the backward of an
`include_last_offset` forward passes one more. Rebuilding `offset2bag` in
the worker before the kernel runs: it would duplicate PyTorch's logic,
where checking the input it reads keeps the kernel's own.

**Consequences.** No legitimate call changes: autograd passes the forward's
offsets, whose last entry the forward's check already pins to the number
of indices. The parity test now checks the same cases in every run; a
mutation whose values a seed never draws stays unchecked until a seed
does.

## ADR-057: Decompositions that reach a missing operator

**Context.** When the server lacks an operator, the client decomposes it
and, under `"auto"`, runs it on the client if no decomposition exists
(PLAN §11.2 step 2). Decompositions run inside `__torch_dispatch__`, below
autograd. A CompositeImplicitAutograd operator has its kernel on the
autograd and backend dispatch keys but not on the Python key, so one called
from inside a decomposition reaches `__torch_dispatch__` instead of
decomposing. With `threshold_backward` disabled, its decomposition calls
`where.ScalarSelf`, whose kernel calls `to.dtype`. `to.dtype` returns an
alias, so the client recorded it as a step in a view chain, and the first
read failed: the server has no `to.dtype`. The exception left `_fallback`,
so the operation failed under `"auto"` too, though the Guest guide says an
operation the server cannot run falls back to the client (GH#56).

**Decision.** Two changes in `tensor.py`:

- `_dispatch` decomposes a view or in-place view operator that the session
  does not enable and that has a CompositeImplicitAutograd kernel
  (`func.decompose`), as PyTorch would above autograd. Functional operators
  keep their path through `_fallback`, which tries reFLOP's and PyTorch's
  Python decompositions first.
- `_fallback` catches `UnsupportedOperatorError` from a decomposition. Where
  local fallback is allowed (the session's `allow_local_fallback` and a
  placement other than `"remote"`), the operation then runs on the client;
  otherwise the error is raised as before.

**Alternatives.** Decomposing every CompositeImplicitAutograd operator the
server lacks in `_dispatch`, functional ones included: for 30 of them,
PyTorch's Python decomposition differs from the C++ kernel (`one_hot`,
`lstm`, `matmul`, ...) and `_fallback` prefers the Python one, so this would
change paths that work. Catching every exception from a decomposition: a
bug in a decomposition or a shape error would be hidden behind a local run.
Only the second change: `"remote"` would still fail for an operation the
server can run in decomposed form.

**Consequences.** `UnsupportedOperatorError` is raised only by the client,
so the catch cannot hide a server error. Values that a failed decomposition
recorded are never read and are freed with their tensors. A decomposition
may have drawn from the server's RNG before it failed; the client's run then
draws from the client's. `"remote"` and sessions opened with
`allow_local_fallback=False` still raise.

## ADR-058: Kernels that write to their arguments run on copies

**Context.** The worker assumes server tensors never change in place.
Checkpoint cuts hold references to the current tensors as a consistent view
while a background thread copies them (ADR-029), and a handle changes only
when an execute commits. Three whitelisted kernels wrote to bound tensors
anyway (GH#49). `native_batch_norm` in training mode updates `running_mean`
and `running_var`, although its schema does not mark them as written;
clients up to 0.2.3 send it for every BatchNorm forward and get their
statistics only through that write. `_native_batch_norm_legit` (training)
and `atan2.out` declare the write, and `atan2.out` also resized a stored
tensor bound to `out` to the result's shape. No official client sends
either: the client rewrites both to functional forms. A checkpoint taken
before a legacy BatchNorm step could save statistics from after it, or a
mix of both, and an execute that failed after the kernel left them
changed. The writes stayed in the Guest's own buffers. The bounds cache
(`validators`) covers only integer tensors, which these kernels refuse to
write, so no bounds check was affected.

**Decision.** `writes.py` lists the arguments each op's kernel may write:
those its schema marks as written, plus `native_batch_norm`'s statistics,
and for the two BatchNorm ops only when `training` is true. Before such a
kernel runs, the executor copies each of those tensors (one copy for a
tensor passed twice) and the kernel writes the copy. Later nodes of the
graph read the copy where they read the original, and when the execute
commits, every handle that held the original holds the final copy, before
the graph's own outputs are stored or rebound. V4 refuses a node whose meta
kernel changes the shape of a written argument, and the executor checks it
again after the kernel. V5 counts the copies as live until the end of the
graph. `test_in_place_writes.py` lists the ops that write, so a new opset
entry that writes an argument fails until it is reviewed.

**Alternatives.** Refusing training-mode `native_batch_norm` (or running it
on copies that are dropped): clients up to 0.2.3 would train with frozen
statistics, an error or a silent regression. Keeping the in-place write and
documenting it as an exception: every later feature that relies on
unchanged tensors (checkpoints, replay in GH#2, caches) would have to know
about it, and checkpoints would need a lock against the kernels. Gating on
the client version: reflopd treats `client_version` as informational, and
the copies make no gate necessary. Rewriting the graph at V2 into
`_native_batch_norm_legit_functional` with extra outputs: the same effect
with more validation code and new output indexes.

**Consequences.** Old clients keep their statistics, and checkpoint cuts
stay consistent. A failed execute leaves the statistics as they were, where
the in-place kernel had already changed them. Each written tensor costs one
extra copy until the execute commits; for BatchNorm that is two vectors of
the channel count. A tensor that only aliases a written one (a view stored
under another handle, a dataset tensor) is no longer changed with it; no
client relies on that. `atan2.out` with a differently shaped `out` is
refused at V4.

## ADR-059: Session numerics are requested, reported and kept per session

**Context.** A session's numerics (TF32 for matmuls and cuDNN, cuDNN
benchmark, deterministic algorithms) decide whether two runs round alike.
reflopd accepted them in `OpenSession.numerics` and reported the effective
ones in `SessionOpened.numerics`, but the Python client sent none and kept
none, so a Guest always got the Owner's defaults without knowing them. An
in-process worker (`LocalConnection`) applied its session's switches to the
whole process when it started and left them, so native code that ran
afterwards, and later in-process sessions, ran with them (BUGS.md #18).
The benchmark's correctness suite compared every remote run with native
CPU (GH#19): CUDA runs, with TF32 on and non-deterministic kernels, against
a CPU, and server-CPU runs against a reference on 4 threads where the
worker used 16, or on a Mac where the Owner was x86. ResNet-18 failed both.

**Decision.**

- `reflop.device(numerics={...})` requests settings when the session opens.
  The client fills the settings left out from the Owner's defaults in the
  capabilities, because the server takes all four from a request, and
  raises when the session reports other values than requested. Opening an
  open device again with other numerics raises. `reflop.numerics(device)`
  returns the session's settings.
- `LocalConnection` takes a snapshot of the caller's switches before its
  worker starts and before each request, applies the worker's for the
  request, and restores the caller's after it (`_numerics.py`). PyTorch
  2.15 remembers whether the legacy (`allow_tf32`) or the new
  (`fp32_precision`) API set a TF32 value and raises when one API reads
  what the other set, so each switch is written back through the API the
  caller's state can be read with, and only when its value differs.
- The benchmark's correctness cases open the remote device with
  `deterministic` on and `cudnn_benchmark` off, and compare remote CUDA with
  native CUDA on the same GPU and remote CPU with native CPU, running the
  reference under the session's reported numerics, the workers'
  `CUBLAS_WORKSPACE_CONFIG`, and for the CPU the worker's thread count
  (`server_cpu_threads`, else PyTorch's default on that machine). The
  native CUDA reference trains in a process of its own
  (`benchmark/bench/reference.py`), because a local CUDA backward fails in
  a process where reFLOP's device is registered (GH#55), and runs
  BatchNorm on PyTorch's own CUDA kernel rather than cuDNN's: the client
  sends `_native_batch_norm_legit_functional`, which the worker runs on
  that kernel. With cuDNN's, the forward differs by about 1e-7 from the
  first BatchNorm on, and ResNet-18 at batch 8 turns that into 1.9% by the
  second step, native against native; with the same kernel it is
  bit-identical. Its optimizers use PyTorch's single-tensor code, as they
  do for reFLOP's tensors (foreach does not accept their type); on CUDA
  they default to the foreach code, whose SGD with Nesterov adds the
  momentum into `.grad` in place, so the final gradients differed.

**Alternatives.** Documenting #18 in the test fixtures only: the benchmark
and `reflop verify` use in-process sessions too. Saving and restoring only
the legacy flags: a caller on the new API would read errors afterwards.
Looser tolerances: they would hide a real regression, and on the Owner the
runs match bit for bit once the thread count and the BatchNorm kernel
match. Sending cuDNN's BatchNorm from the client: `cudnn_batch_norm` is not
in the opset, and the statistics update would again depend on a kernel's
side effect (ADR-058). Reporting the
worker's thread count in `RuntimeInfo`: a protocol change; the default on
the Owner is enough for the benchmark, which runs its native references
there.

**Consequences.** A Guest can ask for deterministic or TF32-free sessions
and can see what a session runs with. An in-process session leaves the
caller's effective precision, cuDNN benchmark and deterministic mode as it
found them; PyTorch's record of which TF32 API last wrote a value may
differ, so a getter that raised before (the APIs were mixed) may answer
afterwards. Remote CUDA correctness cases now need a local GPU and report
a missing prerequisite elsewhere instead of failing against the CPU. A
server-CPU reference on another architecture still differs. A reFLOP CUDA
run of a model with BatchNorm differs from native PyTorch's default by the
BatchNorm kernel; for well-conditioned training that is within rounding,
and the Guest guide says so.

## ADR-060: Copies own their server tensor; a captured step is one graph

**Context.** The client models an in-place write by giving the written
tensor's `Storage` a new value. `b.copy_(a)`, with `a` already on the server,
gave `b` the value `Value(HANDLE, a's handle)`. `b` then had no server
tensor of its own: rebinding `a`'s handle after `a.add_(1)` changed what `b`
read, and when `a` was freed its handle went with it, so reading `b` failed
with `UNKNOWN_HANDLE` (GH#61; LBFGS does `prev_flat_grad.copy_(flat_grad)`
and then drops `flat_grad`). `b.copy_(cpu_tensor)` gave `b` a CPU value that
the next flush uploads into a new handle. The flush replaced `b`'s handle
without freeing the old one and left it in `sess.storages`, so every copy
kept one server tensor, and `reflop.recover()` found the old handle, saw it
was not `b`'s, and marked `b` lost.

`reflop.capture` builds its plan from the session's final flush of a
recorded step. A flush inside the step (any host read, or the automatic
flush at `REFLOP_FLUSH_NODES`, 20,000 nodes) sent the work before it as a
separate execute, so the plan held only the rest. Replays ran that rest and
silently skipped the step's earlier work and its Python. Non-capturable
ASGD reads `eta`, `mu` and `step` on the host, so its last segment was
empty: it never replayed, and the warning said the step did no work
(GH#62).

**Decision.**

- `write()` records `aten.clone` when the new value is another tensor's
  handle, so the destination gets a server tensor of its own at the next
  flush. A flush that uploads a CPU value into a tensor that already has a
  handle frees the old handle after that flush's execute, which may still
  read it, and drops it from `sess.storages`.
- `Captured._record` notes every candidate session's flush counter
  (`epoch`) before the step and compares after. If a session flushed, the
  call yields no plan. When two calls in a row with the same signature
  read on the host, `reflop.capture` raises `CaptureError`, as it does for
  drifting Python scalars. A single read, as in a warm-up call, is not
  refused.
- When the flush builds a capture plan, a CPU value written into a tensor
  becomes an `aten.clone` node of the graph instead of a separate upload, so
  a replay rebinds the tensor from the new argument. Before, the upload ran
  only in the recorded calls and replays left the tensor as they wrote it.
- While capture records a step (`upload_log` set), `maybe_flush` holds the
  trace until it reaches the server's `max_nodes` instead of
  `REFLOP_FLUSH_NODES`. A step that still splits there runs eagerly and
  warns once, with the reason.

**Alternatives.** Keeping the source `Storage` alive from the destination:
fixes the free, but not the shared contents after a later write to either
tensor. Uploading a CPU copy into the tensor's existing handle: the worker
refuses an upload to a live handle, and a graph in the same flush may still
read the old contents. Replaying a split step as several executes: Python
between the segments depends on the values it read, and a replay does not
run it. Warning and running eagerly on a host read: results stay correct,
but a capture that never replays is easy to miss, and it would differ from
the scalar drift case, which already raises.

**Consequences.** `copy_` between two flushed tensors costs one server
copy, as it does in native PyTorch. A step that reads a value inside
`reflop.capture` on every call, including one that reads only at the end
(`return loss.item()`), now raises after its second call, where it used to
run eagerly; return the tensor and read it after the call. Steps up to
`max_nodes` operations are kept in client memory while capture records.


## ADR-061: RAM checkpoints, a pause instead of a skip, and frozen CPU sessions

**Context.** Issue #2, the Owner side. Checkpoints (ADR-029) went only to
disk, at least 5 and by default 10 minutes apart, because each one writes
the Guest's whole state to the Owner's SSD. A worker crash, the watchdog, a
rail, eviction or a restart therefore lost up to 10 minutes of work. A Guest
whose state filled the GPU never got a checkpoint: the cut was skipped when
the GPU lacked room for a second copy of the state, every time. `pause --now`
killed CPU sessions, because the driver's suspend API (ADR-030) is for GPU
memory. Measured on the Owner's RTX 5070 (driver 595, NVMe, 60 GiB RAM): a
checkpoint into a memfd costs the worker what one into a disk file does
(0.6 s for 4 GiB; the disk write lands in the page cache), so the disk's
real cost is wear and fsync, not training time; reflopd copies an 8 GiB
memfd into a file and fsyncs it in 1.8 s with `sendfile`; a synchronous copy
of 8 GiB of state takes 1.0 to 1.3 s and needs no extra GPU memory; a memfd's
pages are charged to the writing worker's cgroup and move to the shared
`workers` cgroup when that worker's cgroup is removed; `cgroup.freeze` stops
a busy CPU worker in 0.1 ms and it uses no CPU until thawed.

**Decision.** (The Owner chose the defaults on 2026-11-27.)

- **RAM checkpoints.** With checkpoints on, RAM checkpoints are on unless
  the Owner passes `--ram=false` (`[checkpoints] ram`). reflopd creates a
  memfd per checkpoint and passes it to the worker, with the disk file as a
  second target when the disk interval has passed. At the cut, reflopd
  reserves the bytes in RAM if all RAM checkpoints together stay within half
  of what workers may use (the RAM rail's budget) and 256 MiB stays free
  above the RAM floor; otherwise it uses the disk file, or refuses with
  "allows one checkpoint every <disk interval> for this session", which the
  client takes as "wait". reflopd seals the finished memfd (no write, grow,
  shrink or new seals, also through the worker's descriptor), checks its
  size, keeps it as the session's RAM checkpoint and closes the previous
  one. The Guest's interval is the RAM interval, 1 minute by default, never
  under 30 seconds and never longer than the disk interval
  (`--ram-interval`). The disk interval (`--interval`) keeps its 5-minute
  floor.
- **reflopd writes the disk copy.** Every disk interval, when a session's
  worker ends for any reason but an end on purpose, and when reflopd stops,
  reflopd copies the newest RAM checkpoint into a temporary file with
  `sendfile` (the bytes never enter reflopd's memory, and the worker and GPU
  are not involved) and publishes it as before (sync, size check, rename,
  directory sync). A publish never replaces a newer generation. Recovery
  reads only the disk file; `RecoverSession` and shutdown wait up to 60 s
  for a copy in progress. An end on purpose drops the RAM checkpoint
  unwritten, and a late write is refused as before (ADR-029).
- **RAM pressure.** Before the RAM rail limits or kills any worker, it drops
  RAM checkpoints while they exceed their share or the host has less than
  256 MiB above the RAM floor: first those already on disk, then the oldest.
  Without a cgroup, reflopd adds their bytes to what workers use.
- **A pause instead of a skip.** When the GPU lacks room for a background
  copy and reflopd allows it (`SnapshotWrite.allow_stall`, set only for a
  checkpoint that goes to disk), the worker reports `SnapshotCut.stall`,
  reads the control channel until its `SnapshotGo` (keeping every other
  message, in order, for after), and copies the state before it serves any
  other request. Nothing is rebound meanwhile, so no second copy is needed.
  The Guest is told once how long its work waited (`CheckpointSaved.paused_ms`).
  The watchdog does not count the pause. Other checkpoints are still skipped,
  with a reason that says when the next pause comes.
- **Frozen CPU sessions.** `pause --now` freezes CPU workers (`cgroup.freeze`,
  or SIGSTOP without a cgroup) and `resume` thaws them. A worker that cannot
  be frozen is killed, as before. Auto-yield leaves CPU sessions running, as
  before.

**Alternatives.** RAM checkpoints off by default: most Guests would keep
losing up to 10 minutes, and the RAM they use is bounded and the first thing
the rail takes back. The worker writing the disk copy as a second
checkpoint: it doubles the state's GPU memory again and copies it from the
GPU twice. Keeping RAM checkpoints after their session ends, for a faster
recovery: they would hold the Owner's RAM for a session that may never come
back, and the disk copy is in the page cache anyway. A pause at every RAM
checkpoint for a state that fills the GPU: 8 GiB every minute is about 2%
slower training, every 10 minutes 0.2% (the Owner chose the disk interval).
Overwriting one memfd in place instead of writing a new one: a crash during
the write would leave no complete RAM copy.
SIGSTOP for CPU workers everywhere: a cgroup freezes every thread at once
and reports when it is done, so it is used when there is one.

**Consequences.** A crash, the watchdog, a rail, eviction or the session TTL
loses at most one RAM interval of server-side work, and a reflopd restart
too. Measured on the Owner's machine with a 322 MiB state: a worker killed
7.5 minutes in lost 30 s of work (with a 5-minute disk interval and RAM
checkpoints off it lost 121 s at 7 minutes); the newest RAM checkpoint came
back after a SIGKILL of the worker and after a reflopd restart, bit for bit.
Training with RAM checkpoints every 30 s ran as fast as without (1.9 GiB
state: 19.7 against 19.6 steps per second; 322 MiB, three alternating runs
each: 68.0 against 67.8 on average). An 8 GiB state on the 12 GiB GPU
got its first checkpoint, after a 1.2 s pause, where it had none. SSD writes
are unchanged at the same disk interval, plus one write when a worker ends
with a newer RAM checkpoint. Each Guest with checkpoints on holds up to its
state's size in the Owner's RAM, twice that while the next one is written.
reflopd now holds Guest data as sealed memfds it does not map, and copies
it to disk in the kernel. Still open in issue #2: replay of the work since
the last checkpoint, rewinding what the Guest keeps on its own machine, and
recovery in a new Guest process. Tests: `ramckpt_test.go`,
`TestCheckpointIntervalEnforced`, `TestRAMCheckpointSettings`,
`TestCheckpointsRAMFlags`, `TestFreezeWaitsForTheKernel`,
`tests/security/corpus/test_checkpoint_targets.py`, `tests/client/test_checkpoints.py`.

## ADR-062: Owner commands reach every identity of a Guest by name

**Context.** Since 0.2.10 (ADR-047) a Guest paired with a GPU gets an identity
per GPU, named `alice@<gpu-uuid>`, and `reflopd users` lists each of them
under the name `alice`. `reflopd revoke`, `unpair` and `users delete` scoped
the name only when `--gpu` was given, so `reflopd unpair alice` answered `no
identity named "alice"`; `reflopd kill alice` and `reflopd usage alice` found
nothing either. A Guest paired before 0.2.10 and again with a GPU since has
both `alice` and `alice@gpu-…`: `reflopd revoke alice` revoked only the first,
said `revoked "alice"`, and left the GPU identity working. The 2026-11-28
benchmark's cleanup hit the first case and left a test Guest paired.
ADR-055 fixed the same naming for quotas.

**Decision.** (The Owner chose this on 2026-11-28.) Without `--gpu`, a Guest's
name means every identity of that Guest: the one named exactly so and each
`name@gpu-…` (`auth.OfGuest`). `revoke` revokes each one still active and
says which were already revoked. `unpair` names every identity it will
delete in its question and in the `--yes` refusal, then revokes and deletes
each. `users delete` is all or nothing: it deletes nothing while any of them
is active. `kill` ends the Guest's sessions on every GPU, and `usage NAME`
shows each of the Guest's identities. A full name (`alice@gpu-…`, as hints
print it) still selects that identity alone, and `--gpu` narrows a command
to one GPU's identity, which must exist.

**Alternatives.** Quotas' rule (ADR-055): the exact name, else the only GPU
identity, else refuse. For quotas a refusal costs nothing. For revoke it
leaves the GPU identity of a Guest who also has an old one working, and an
Owner cutting a Guest off in a hurry would have to run the command once per
GPU. Revoke every identity, but refuse `unpair` and `users delete` when there
are several: those delete data, but the question already lists them, and
`--yes` is the Owner's explicit choice.

**Consequences.** An Owner who means one GPU must pass `--gpu`; the
command's output and `unpair`'s question show every identity it reaches.
Names cannot contain `@` (`auth.NameRe`), so `alice` never matches
`alicex@gpu-…`. Tests: `TestRevokeReachesEveryIdentityOfAGuest`,
`TestUnpairAndDeleteReachEveryIdentityOfAGuest`,
`TestKillTargetsAGuestOnEveryGPU`, `TestOfGuest`.

## ADR-063: One live suite in benchmark/, publishing only sanitized runs

**Context.** The README's performance numbers came from an end-to-end suite
the maintainer ran from a Mac Guest against the Owner, kept in a separate
project: 18 suites of feature checks and benchmarks against a live reflopd,
including the Owner's controls over ssh. It installed reflop from PyPI,
cloned this repository for the C API suite, and defaulted to the
maintainer's host. The older harness in `benchmark/` measured an earlier
setup and was no longer what produced the published numbers. Because the
suite lived elsewhere, behaviour changes in 0.4.0 left four of its cases
asserting the old behaviour and kept 14 identity and quota cases from
running on 0.4.1. A run records the Owner's address and host names, user
paths, GPU UUIDs and the command lines of processes on the Owner's GPU, so
raw results cannot be published.

**Decision.** (The maintainer chose these on 2026-11-28.)

- The suite replaces the old harness in `benchmark/` (package `live`;
  `tests/e2e` would shadow a top-level `e2e` on pytest's path). Its old
  reports move to `benchmark/report/historical/`.
- It tests this checkout by default (editable install); `setup.sh --release
  X.Y.Z` tests the PyPI release, and the C API suite then builds libreflop
  from that tag (`git archive`).
- No Owner by default. `E2E_OWNER_SSH` names one; `E2E_LOCAL=1` runs Owner
  commands against a throwaway reflopd home and refuses
  `~/.local/share/reflop`. The guards treat `name@gpu-…` as `name`.
- Raw results stay gitignored. One sanitized run per release goes to
  `benchmark/report/<date>/` (`live.sanitize run`, then `live.report`), and
  CI checks the committed reports for addresses, home paths and GPU UUIDs.
- The old harness's like-for-like correctness check (GH#19) is ported as
  a15, which runs only where the Guest has the Owner's hardware.

**Alternatives.** Keeping both harnesses: two tools, two copies of the
workloads, and no clear answer to which produced a number. Testing the PyPI
release by default: failures show up only after a release. Keeping results
out of the repository: the README's numbers would have no data behind them.

**Consequences.** The suite never runs in CI (it needs a daemon and changes
the Owner's state); CI lints it and runs `tests/benchmark/`. A change to
behaviour a live case checks updates the case in the same pull request. The
sanitizer cannot know names a run never recorded, so a report is read before
it is committed. Checks of the old harness that the suite lacks are listed
in `benchmark/README.md` ("Not covered"); ADR-059's reference now lives in
`benchmark/live/helpers/reference_train.py`.

## ADR-064: `reflop test` scores a connection against native speed measured by the Owner

**Context.** The README's throughput numbers were measured over a LAN with a
4 ms round trip. A Guest on another connection gets different numbers, and
how much of the GPU's speed reaches them depends on their link and on the
kind of model (an LSTM is slow on reFLOP whatever the link). A Guest needs to
measure that on their own connection, quickly. "100%" has to be the model's
native speed on the Owner's GPU: most Guests (a Mac, a laptop) have no CUDA,
and their own GPU would be another device. reFLOP cannot estimate native time
from a graph (native PyTorch runs an LSTM as one cuDNN kernel, reFLOP as
thousands of nodes), and the worker's execute time is Python dispatch without
a device sync.

**Decision.** (The maintainer chose this on 2026-11-28.)

- `reflop test --<architecture>` (or `--all`) trains one of ten small models
  (`testzoo.py`) on the Guest's session: with `reflop.capture` and the data on
  the server, uploading each batch, and eagerly. It also measures the round
  trip and the upload speed. A spinner shows progress on a terminal.
- A new request, NativeBaseline (workload name, batch), makes the session's
  worker train reflopd's own copy of that model with plain PyTorch, timed the
  same way (`time_steps`), and report ms per step. The Guest sends no code:
  reflopd and the worker each check the name and the batch against fixed
  lists, and the model is the worker's. The worker restores the session's RNG
  streams and releases the run's memory.
- reflopd keeps each result in `<state>/native_baselines.json`, keyed by GPU
  UUID, torch and CUDA versions, driver, the session's numerics, ZOO_VERSION,
  workload and batch, and answers every later request (any Guest) from it.
  Without a cached result it measures only when no other session uses the
  device, and one measurement at a time per device; otherwise ERROR_BUSY, and
  the Guest's test shows its numbers without a score.
- Score = native ms / reFLOP ms, capped at 100%. The client and the worker
  carry byte-identical copies of `testzoo.py` (a test checks it); reflopd's
  lists and version match it (TestNativeZooVersionInSync). Servers advertise
  the `native_baseline` capability.

**Alternatives.** Comparing with CUDA on the Guest: most Guests have none,
and a different GPU says nothing about this one. A table of native times per
GPU model shipped with the client: every GPU, driver and runtime would need
an entry, and it would go stale. Measuring natively on every test: the same
GPU's native time does not change, and each run would cost the Owner GPU time
and slow down anyone else on the GPU.

**Consequences.** The score answers "how much of that GPU's speed do I get
over this connection", not "is this faster than my machine": the output also
gives absolute ms per step and samples per second for that. A new combination
costs the Owner about a second of GPU time once. A cached value can go stale
when something outside the key changes (clocks, power limits); the Owner
deletes the file to measure again. Older reflopd answers ERROR_PROTOCOL and
does not list the capability, so the client shows no score. Tests:
`baseline_test.go`, `tests/client/test_reflop_test.py`,
`tests/security/corpus/test_native_baseline.py`.

## ADR-065: Max pool indices carry a range when every window covers the input

**Context.** The pooling backward ops check their indices against the input
(I4). The indices come from the forward, inside the same program, so their
range was unknown and every check measured them on the device: one sync per
max pool per execute. The captured CNN, ResNet-18 and U-Net each stopped
once to three times per step. The indices are not always in range, though.
A window that lies entirely in the padding, which dilation allows
(`max_pool2d_with_indices` on a 1x1 input with kernel 2, padding 1,
dilation 2), leaves its index at the kernel's start value, past the input.
Of 2,144 small 2D configurations that PyTorch accepts, 66 returned such
indices on CPU or CUDA.

**Decision.**

- `max_pool2d/3d_with_indices` give their indices the range
  `[0, n)`, `n` the input's spatial numel, only when every window along
  every spatial dim holds an input element (`windows_cover_input`, from the
  kernel size, stride, padding, dilation and the validated output size).
  Otherwise the indices get no range and are measured where they are used,
  as before.
- `adaptive_max_pool2d/3d` always give theirs that range: an adaptive window
  runs from `floor(i * size / out)` to `ceil((i + 1) * size / out)` and is
  never empty.
- The values output gets no range: it has the input's dtype, which can be an
  integer type.
- A known range can now be a bound rather than the exact span (argmax and
  pooling indices). `bounds()` measures a tensor whose known range does not
  fit before refusing it, so a bound never refuses an index that is in range.

**Alternatives.** Giving every max pool's indices the range: wrong for the
empty windows above, and the backward would scatter outside its output.
Requiring padding and dilation that cannot produce an empty window:
refuses programs PyTorch runs. Measuring once per program and caching the
result: a per-execute check must not be cached (§3).

**Consequences.** Captured steps with max pools no longer synchronize for
their indices. Worker time per execute, RTX 5070, batch 128, in-process:
CNN 1.41 → 0.86 ms. The rule was checked against both kernels on about
16,600 configurations (2D and 3D, three dtypes, channels-last, NaN and
-inf inputs) with no index outside the input where it claims a range;
`test_window_rule_matches_the_kernels` repeats a smaller grid on every run.
A future PyTorch whose kernels start a window elsewhere would break the
rule; that test fails first.

## ADR-066: The runtime ships compiled bytecode

**Context.** Opening a session took 3.4 s, almost all of it the worker
starting (live run, 0.4.4). reflopd unpacks the runtime's wheels itself and
wrote no `.pyc` files, and the worker runs with `-B` from a read-only tree,
so every worker start compiled each Python module it imported again:
1,857 modules for a CUDA worker, about 2 s of the 3.3 s. `-B` only stops
Python from writing bytecode; it reads `.pyc` files that exist.

**Decision.**

- `Install` runs the runtime's own interpreter,
  `python -I -m compileall --invalidation-mode checked-hash`, over
  `lib/pythonX.Y` (standard library and site-packages) before the runtime
  is made read-only. `-d` records the final path, so tracebacks show it and
  not the temporary install directory. `READY.json` records
  `"bytecode": 1`.
- A runtime installed before gets its bytecode once, when reflopd starts
  and before the daemon confines itself (`EnsureBytecode`). Only the
  directories become writable while it runs: compileall adds `__pycache__`
  directories and new files and changes no existing file, so a runtime whose
  files are hard links into another home (benchmark local mode) leaves that
  home's files as they were. The runtime is sealed again afterwards.
- The worker package gets its bytecode when it is unpacked, with an
  installed runtime's interpreter.
- Files that do not compile (some wheels ship test files with deliberate
  syntax errors) keep only their source.

**Alternatives.** Timestamp-based `.pyc` files: valid only while the
source's mtime and size match, which unpacking does not keep stable, and
they do not tie the bytecode to the source's content. Unchecked-hash `.pyc`
files: Python would never compare them with their source. A bytecode cache
outside the runtime (`pycache_prefix`): one more writable location the worker
reads code from. A pre-started worker per device: removes the start from
the open path entirely, but holds GPU memory while idle and needs the
session's configuration after the worker started; not decided.
Calling `torch._C._set_deterministic_algorithms` instead of
`torch.use_deterministic_algorithms`, which imports `torch._inductor.config`
(and with it dynamo, sympy and DTensor): the import then happens at the
session's first graph instead, and took longer there (0.75 s against
0.50 s), because dynamo's first `disable()` also loads its trace rules.

**Consequences.** A checked-hash `.pyc` is used only while the SipHash of
its source matches (PEP 552), so it cannot differ from the `.py` next to it,
and the bytecode is generated on the Owner's machine from the verified
wheels, like the rest of the runtime. The runtime grows by about 140 MB
(6,296 files), and compiling takes about 2 s on a 16-core CPU. The worker
becomes ready in 1.36 s instead of 3.35 s (CUDA) and 1.13 s instead of
3.12 s (CPU), RTX 5070. What is left is mostly importing PyTorch (0.5 s) and
the `torch._dynamo` import that PyTorch's Python meta kernels trigger
(0.5 s).

## ADR-067: The fused LSTM and GRU cells are on by default

**Context.** reflopd turned the `rnn_fused` capability off by default
(PLAN.md O11), because it once covered `_cudnn_rnn`, whose reserve buffer
cannot be sized before it runs. ADR-051 has since banned `_cudnn_rnn`, and
`rnn_fused` covers only `_thnn_fused_lstm_cell`, `_thnn_fused_gru_cell` and
their backwards: elementwise CUDA kernels that combine a cell's gates. With
them off, the client records each cell as its parts (`reflop/decomp.py`),
3.2× the operators: 8,182 ATen calls per captured LSTM step at batch 128
against 2,550. That was most of the LSTM and GRU overhead in the 0.4.4 live
run (benchmark/report/2026-11-28-0.4.4, §2.4).

**Decision.** `rnn_fused` is on by default like the other Tier 2 groups.
An Owner turns it off with `[ops] capabilities = { rnn_fused = false }`.
reflopd offers a capability only while the Owner allows it: the list a
Guest sees (`reflop status`) follows the same toggles as the operators.

**Alternatives.** Keeping it off and documenting how to turn it on: almost
no Owner would, and LSTM and GRU would stay the slowest workloads for no
reason the tests found. A worker-side RNN loop or an IR loop construct
(BUGS.md P1) would gain more, but changes the protocol and the validators.

**Consequences.**

- Safety. The cells read no indices, draw no random numbers, and have
  fixed output shapes; the backward's workspace is `B × 4H` (LSTM) or
  `B × 5H` (GRU), known before allocation. The meta kernels and the CUDA
  kernels both refuse every wrong shape, and the meta-parity test runs 262
  mutated calls of the four ops (rank, size, dtype, layout, optionals) and
  checks that the worker decides each like the kernel. A workspace a Guest
  fills with inf, NaN, ±3e38, -0 or denormals gives wrong gradients and
  leaves the worker serving (`test_rnn_fused_cells.py`). Guests can reach
  four more CUDA kernels, also through the C API.
- Numerics. In float32 the fused kernels match the decomposition to
  1e-7 relative. Training the live suite's LSTM and GRU for 100 steps ends
  with parameters within 6.4e-7 (LSTM) and 4.0e-7 (GRU) of a CPU reference,
  as with the cells off. Under bfloat16 autocast the cells run in bfloat16,
  as natively; fused and decomposed results differ by rounding in either
  direction, both within 3e-2 of float32 relative to the largest value.
  Results are not bit-identical to an earlier daemon's.
- Speed, RTX 5070, Guest on the Owner: captured LSTM 37–38 → 16.8–16.9 ms
  per step and GRU 37–44 → 17.4–18.1 ms at batch 8, 32 and 128; eager
  LSTM 366–380 → 150–155 ms and GRU 368–371 → 149–153 ms. Clients need no
  change: they record the cells whenever the session offers the operators.
- CPU sessions are unchanged: the cells have CUDA kernels only, so a CPU
  worker offers neither the operators nor, now, the `rnn_fused` capability.

## ADR-068: The worker freezes its start-up heap out of the cyclic GC

**Context.** In the 0.4.4 and 0.4.5 live runs, each 20-step repeat of a
captured LSTM or GRU took either about 12–14 ms or 17–22 ms per step, with
nothing in between (GH#83). A slow repeat holds one ~110 ms step: a full
(generation 2) collection of CPython's cyclic garbage collector in the
worker. The worker tracks about 475k objects: ~186k from `import torch`,
~150k from what the session imports (PyTorch's meta kernels pull in
dynamo, the decompositions and `torch.distributed.tensor`), and the rest
from registered programs. A captured LSTM step allocates about 7,000
container objects that live just long enough to reach the old generation,
so CPython starts a full collection about every 26 steps. Each one walked
every object, took 75–116 ms on the Owner's RTX 5070 workstation, and
found nothing to free. The Guest process had no full collection during
captured runs.

**Decision.** The worker calls `gc.freeze()` once, after warm-up, the
session and the sandbox are set up and just before it reports ready
(`freeze_startup_heap` in `reflop_worker/main.py`). Everything alive then
moves to the permanent generation, which collections skip. Objects created
later, including registered programs and tensors, are collected as before.
There is no `gc.collect()` before the freeze: no cyclic garbage exists at
that point (measured 0), and a collection would add ~80 ms to each worker
start.

**Alternatives.** Also freezing after each new graph registration: full
collections drop to ~0.5 ms and LSTM steps to 14.7 ms. But objects frozen
later are never collected as cycles. Programs free cleanly today (0 cyclic
objects after dropping them), yet a cycle added to them later would leak
device memory until the worker exits. Turning the GC off in the worker and
collecting at chosen points: the cleanest step times, but cyclic garbage,
possibly holding GPU tensors, waits for the next collection, and that
collection costs ~100 ms again unless the heap is also frozen. Raising the
GC thresholds: full collections come less often but cost the same. The
user chose the start-up freeze alone (2026-11-29).

**Consequences.**

- Speed, captured, batch 128, a throwaway reflopd with a Guest on the
  Owner, 40 repeats of 20 steps: LSTM 17.7 → 15.1 ms and GRU 19.5 → 16.8 ms
  median, and repeats no longer split into two groups. Full collections
  now walk the ~159k objects of the registered programs: 4–12 ms about
  every 6–8 steps instead of ~100 ms. Other workloads should lose the
  same occasional ~100 ms pause, which means over many steps hide; that
  was not measured.
- Memory. The frozen objects live as long as the worker, which they did
  anyway. A frozen object that later becomes part of a garbage cycle is
  never freed; start-up objects do not churn, so this costs nothing
  measurable.
- Frozen objects are not finalized at interpreter exit, and some extension
  modules (triton's nanobind bindings) print leak warnings when that
  happens. Once ready, the worker always exits through `os._exit`, so they
  never reach reflopd's log.
- In-process sessions (`reflop.device(local=...)`) and the Guest's process
  are unchanged: reFLOP does not change the GC of the user's program.
- Security: none. The freeze changes when memory is reclaimed, not what
  the worker accepts or runs (I1–I13).
- Tests: `tests/e2e/test_worker_gc.py` checks that `main()` freezes once,
  unconditionally, before the ready message and never after it, and that
  the freeze moves the start-up heap out while later cycles are still
  collected.

## ADR-069: A connection that subscribes while sharing is paused gets the pause state

**Context.** reflopd broadcasts PAUSED, SUSPENDED, YIELDING and RESUMED
events to every connection subscribed at the time, and clients print them
(`reflop: server paused: ...`). A Guest that connected while sharing was
already paused got none of them. Its session opened, and its first request
waited in the session's queue with no message until `reflopd resume`
(GH#84).

**Decision.** When a connection subscribes to events (every client does,
right after it authenticates) and sharing is paused, reflopd sends that
connection one event at once: YIELDING during auto-yield, PAUSED
otherwise, with a text that says requests wait until the Owner resumes. If
a resume lands between the check and the send, reflopd sends RESUMED
after it, so the last event the connection sees matches the state.

**Alternatives.** A paused field in the server's replies, or a status the
client polls while a request waits: both change the protocol and need a new
client, and the client would still need wording for the notice. The
issue's proposal of a client-side notice is met by the event the client
already prints. Repeating the notice while a request keeps waiting: the
Guest already knows why, and it would fill the terminal during a long
pause.

**Consequences.**

- Works with every client that subscribes to events, 0.4 and older; a new
  client against an older daemon sees no change.
- A connection opened during a pause gets one extra event; nothing else in
  the protocol changes. Events stay informational: they never make the
  client act (§6.2, §12).
- A suspended session is always one opened before the pause, so a new
  connection never needs SUSPENDED.
- Tests: `events_test.go` (no event while running, PAUSED while paused,
  YIELDING during auto-yield, the subscription's request id, RESUMED after
  it) and the live case `a11/paused_before_connect`.

## ADR-070: Attention is one reflop.sdpa node, and the worker picks its kernel

**Context.** PyTorch runs `F.scaled_dot_product_attention` on a
PrivateUse1 device through its math decomposition: 23 recorded ops forward
and 26 backward for a causal call (17 and 25 without `is_causal`),
including a T × T causal mask built on the client, with the (B, H, L, S)
scores and probabilities as node outputs. The fused CUDA kernels are BANNED
because they crashed on Guest input (ADR-051), and PyTorch picks a fused
backend for a PrivateUse1 device only through a C++ `_fused_sdp_choice`
stub, which a Python backend cannot register (a Python `_fused_sdp_choice`
kernel for PrivateUse1 is never called). GH#74 asks for the server to build
the kernels' inputs and pick the backend. The user split it in two
(2026-11-29): stage 1, this ADR, adds the node pair and runs only kernels
already allowed; stage 2 adds the fused CUDA kernels under an allowlist.

**Decision.**

- Two reflop-native ops (ids 583 and 584, Tier 1, `FUNC RESTRICTED`,
  validator `sdpa`, CPU only in stage 1, see below): `reflop.sdpa(query, key, value, is_causal, scale) ->
  out` and `reflop.sdpa_backward(grad_out, query, key, value, is_causal,
  scale) -> (dq, dk, dv)`. Inputs are (B, H, L, E), (B, H, S, E) and
  (B, H, S, Ev) of one dtype among float16, bfloat16, float32 and float64,
  with no broadcasting; grad_out is (B, H, L, Ev). Outputs are contiguous.
  No mask, no dropout, no GQA.
- The backward takes grad_out and the inputs only. A kernel that needs the
  forward's out or logsumexp gets them from a forward the worker runs again
  inside the node (the user's option B): nothing a Guest built reaches a
  kernel argument the Guest could not already set, no state lives on the
  server between executes, and recovery, snapshots and capture need
  nothing extra. It costs one more forward per backward. (ADR-122: when
  the forward is in the same execute, its own state is used instead; still
  none between executes and none from the Guest.)
- The worker picks the kernel per call. On a CPU session it takes
  PyTorch's CPU flash kernel (`_scaled_dot_product_flash_attention_for_cpu`,
  already enabled) when Q, K and V share a head dim, no dim is empty (an
  empty sequence raises SIGFPE in that kernel, BUGS.md #37) and the scale
  is unset or positive and finite (with `is_causal`, PyTorch 2.15's kernel
  gives NaN for a scale <= 0; ADR-071 replaced this condition with a
  rewrite to a positive scale). Everything else, and every session with
  `deterministic` numerics, take the math path. The math path is `_scaled_dot_product_attention_math` and its
  autograd formulas written out op for op (the worker has no autograd,
  PLAN.md §9.3); forward and gradients equal PyTorch's math backend bit for
  bit, which the tests check for every dtype, causal or not, negative
  scales, L ≠ S and Ev ≠ E.
- V5 counts the scores the node keeps inside it (`cost.WORKSPACE`), sized
  for the math path whichever kernel runs: four (forward) or five
  (backward) (B, H, L, S) score tensors in the compute dtype plus one bool,
  the causal mask, float32 copies of float16/bfloat16 inputs and matmul's
  input copies. The FLOP estimate counts the backward as three forwards.
- The client records `reflop.sdpa` when every input is a reflop tensor of
  one session, the call fits the op, the server enables both ops, and the
  program has not limited SDPA to the math backend
  (`sdpa_kernel(SDPBackend.MATH)`, or the matching `torch.backends.cuda`
  switches). Otherwise it keeps the decomposition, unchanged; older
  daemons do not enable the ops, so no capability key is needed. The call
  is intercepted in `__torch_function__`, above autocast, so the client
  applies the autocast cast itself (`aten.scaled_dot_product_attention` is
  in the lower-precision list). An autograd Function records the backward;
  with `create_graph=True` it records the math gradients as ordinary
  differentiable ops instead, so double backward (a gradient penalty)
  works as with the decomposition.

**Alternatives.** Tagging the forward's logsumexp and keeping the backend,
inputs and RNG state on the server until the backward (GH#74's first
plan): no recomputation, but server state across executes that recovery
and snapshots lose. Validating a Guest-sent out and logsumexp: what ADR-051
rejected, since the kernels' crash conditions change between releases.
PyTorch's `_scaled_dot_product_fused_attention_overrideable` path: needs
the C++ stub. Running autograd on the worker for the math backward: equal
results, but the worker would build autograd graphs, which it never does.
A capability key for the ops: the enabled op ids already say it, and
stage 1 adds no kernel.

**Consequences.**

- Speed, in-process CPU worker (16 threads), median of 3 × 10 steps,
  decomposition (the path before) → reflop.sdpa: GPT (testzoo, b16, T 128)
  eager 94.6 → 85.8 ms, captured 42.6 → 41.4 ms; transformer (b64, T 64)
  eager 53.8 → 43.4 ms, captured 24.8 → 23.7 ms. One causal attention
  layer forward and backward (B 8, H 6, E 32): T 128 5.6 → 1.9 ms, T 512
  49.5 → 9.8 ms, T 1024 222 → 24 ms. On the math path the recomputed
  forward costs a little where nothing else is saved: GPT captured on a
  deterministic session 42.2 → 44.1 ms (eager still 94.7 → 85.9 ms).
  On CUDA (RTX 5070, in-process worker, b128) the recompute costs more:
  GPT captured 26.5 → 30.5 ms with peak memory 1219 → 944 MiB, eager
  69.6 → 68.1 ms; transformer captured 2.82 → 3.07 ms, eager 28.0 →
  25.9 ms. Captured steps are what Guests run, so the user chose
  (2026-11-29) to enable the ops on CPU workers only (`devices: [cpu]`):
  CUDA sessions keep the decomposition, unchanged, until stage 2. ADR-071
  enables them on CUDA with the fused kernels.
- Memory: the scores no longer live from the forward to the backward as
  saved tensors; the backward recomputes them. CPU flash never builds them.
- Results: on CPU sessions, rounding differs from the decomposition (CPU
  flash against math, ~1e-6 relative in float32); `deterministic` sessions
  keep the math backend's exact results, and CUDA sessions do not change.
- Security: no new kernel. CPU flash was already enabled and Guest-
  reachable through raw graphs; the op calls it only on the shapes above,
  so the SIGFPE of BUGS.md #37 cannot be reached through it.
- Not covered by the op, so still decomposed: masks, dropout, GQA (until ADR-136), other
  ranks and broadcast batch dims.
- Tests: `tests/security/corpus/test_sdpa_native.py` (both kernels against
  PyTorch's math, the kernel choice, V3/V4 rejections, V5 workspace, FLOPs,
  raw graphs through a worker) and `tests/client/test_sdpa.py` (one node
  each way, fallbacks, old server, autocast, capture, local placement,
  double backward); parity seeds in `parity_programs.DIRECT`.
- Stage 2 adds the fused CUDA kernels for the allowlisted calls, which
  needs V5 sized per kernel, an Owner switch, and CUDA fuzz and parity runs.

## ADR-071: reflop.sdpa runs the flash and efficient CUDA kernels on inputs the worker builds

**Context.** ADR-070 gave attention one node pair and left CUDA sessions on
the decomposition: on a GPU the node's math path, with the backward's
recomputed forward, made captured steps 9–15 % slower. The fused CUDA
kernels are BANNED as ops because they crashed on Guest input (ADR-051):
cuDNN on q, k or v one element off or not contiguous, efficient's backward
with dropout or an `out` with an empty last dim, efficient's forward on a
`value` head dim one off, and flash's backward takes Philox state the wire
cannot carry. GH#74 proposed that the server build their inputs instead.
The user's decisions (2026-11-29): backward option B (ADR-070), fused on by
default with deterministic sessions on math, both flash and efficient, and
drop the stage if GPU steps stay slower.

**Decision.**

- The worker may call `_scaled_dot_product_flash_attention` and
  `_scaled_dot_product_efficient_attention` (and their backwards) from
  `reflop.sdpa(_backward)` only; the ops stay BANNED, cuDNN attention stays
  out (its workspace size is known only to cuDNN). Every argument is the
  worker's: contiguous copies of q, k, v and grad_out, dropout 0, no mask
  or bias, and an out, logsumexp and Philox state from a forward the
  worker just ran (option B). Outputs are returned contiguous. (ADR-122:
  inputs whose layout the kernels take are passed as they are, every other
  one is copied, including a misaligned contiguous one, GH#187; an output
  only a transpose-and-clone reads stays in the kernel's layout; a backward
  takes the state of a forward in the same execute.)
- The allowlist (`natives.kernel`): not deterministic; no empty dim; float16,
  bfloat16 or float32; head dims of query and value multiples of 8 and at
  most 256; every tensor under 2**31 elements. Flash for float16/bfloat16
  when the head dims match, batch and heads are at most 65535 (flash puts
  them in CUDA grid dims y and z: "invalid argument" at 65536) and, with
  `is_causal`, L == S (flash aligns its causal mask bottom-right when
  L != S); efficient otherwise, for the dtypes the GPU has an efficient
  build for (before sm_80, a T4 for example, PyTorch has none for
  bfloat16: GH#235). Anything else takes the math path. The rule
  reads shapes, dtypes, `is_causal` (always a constant), the device and the
  session's numerics only, so V4/V5 decide the same kernel the run does.
  A test checks it against PyTorch's `can_use_flash_attention` /
  `can_use_efficient_attention` over the allowlist's edges.
- Scales: CUDA flash returns NaN for any scale <= 0, CPU flash for a causal
  call with one. Because a scale may arrive at run time (V4 sees 1.0), it
  does not choose the kernel; the worker rewrites the call instead:
  softmax(s q kᵀ) = softmax(|s| (-q) kᵀ) for s < 0 and softmax(1 (0 q) kᵀ)
  for s = 0, with dq multiplied back. Non-finite scales pass through.
- V5 sizes the chosen kernel: 1.5 × (copies of the inputs and grad_out,
  out before its copy, logsumexp per 128-row block, and for the backward
  float32 dq/dk/dv accumulators, the gradients before their copies and the
  row sums) + 32 MiB for the caching allocator's 2 MiB rounding. Over 85
  measured shapes on an RTX 5070 the kernels used at most 0.75 of the
  formula before the factor; a CUDA test asserts the estimate covers the
  measured peak.
- Owner switch: the Tier 2 capability `fused_attention` (on by default).
  The worker reports it when PyTorch's checks accept flash or efficient on
  its GPU (probed on tiny tensors at start, efficient once per dtype), and
  enables the two ops on a CUDA device only with it; reflopd drops them from a GPU slot's enabled
  ops when the Owner turns it off (`filterOps`). CPU sessions keep the ops.
- Client (replaces ADR-070's rule of always recording the op where it
  fits; the captured half was replaced in turn by ADR-072's measured
  choice): an eager call records `reflop.sdpa` wherever it fits, on every
  session, because recording 2 ops instead of ~49 outweighs any kernel
  (CPU worker, one layer, batch 32: 0.21–0.82× of the decomposition,
  deterministic sessions included). Inside `reflop.capture`'s recording
  (`sess.upload_log` set), only where the kernel beats the decomposition's
  replay: never on deterministic sessions or calls no fused kernel takes
  (the math path's recomputed forward lost everywhere, 1.04–1.95×); on a
  GPU float16/bfloat16 (flash) always and float32 (efficient) from 128
  tokens on; on a CPU session (CPU flash, matching head dims) bfloat16
  from 128 tokens and other dtypes from 256. Measured on one captured
  layer: GPU (batch 128, heads 4–8, head dims 32–64) float32 was 4–19 %
  slower below 128 tokens and 5–27 % faster from 128, bfloat16 faster at
  every length (0.26–0.77×) but a tie at 32 tokens with head dim 64; CPU
  (batch 32) float32 was up to 1.62× slower below 256 tokens and 0.25–0.43×
  at 256, bfloat16 up to 3× slower at 16–64 tokens and 0.20–0.83× from 128.

**Alternatives.** Passing strided q, k, v when their last dim is dense and
their strides aligned, as native PyTorch does, would save the copies, but
means validating the layouts that crashed the kernels (ADR-051's rejected
option); the copies stay. Choosing the kernel by the runtime scale: V5
would size one kernel and the run use another. Trusting PyTorch's
"stride overflows" check for 2**31-element tensors: it holds in 2.15, but
the rule should not depend on it. cuDNN attention: still not sizable.

**Consequences.**

- Speed (RTX 5070, in-process CUDA worker, batch 128, median of 5 × 20
  steps), decomposition → reflop.sdpa, captured / eager: GPT bfloat16
  autocast 19.06 → 9.10 / 71.1 → 52.9 ms (native fused 7.75, native math
  18.76), float32 26.51 → 24.33 / 70.2 → 62.2 ms (native 20.68);
  transformer (64 tokens) bfloat16 2.22 → 1.86 / 32.7 → 28.0 ms (native
  1.50), float32 2.82 → 2.83 (it keeps the decomposition when captured) /
  27.9 → 26.1 ms. Peak memory, captured: GPT bfloat16 890 → 532 MiB,
  float32 1219 → 883 MiB, transformer bfloat16 165 → 125 MiB. CPU worker
  (GPT b16, transformer b64): eager 9–25 % faster; captured steps that
  keep the decomposition differ only by run-to-run noise (about ±10 %).
- Results: fused kernels round differently from math (float16/bfloat16
  ~1e-2 relative, float32 ~1e-4 against float64); the efficient backward is
  not deterministic, which is why deterministic sessions take math.
- Security: two kernels re-admitted, reachable only with worker-built
  arguments inside the allowlist. Verified on the Owner's RTX 5070: the
  allowlist against `can_use_*`, results against float64 math for every
  dtype, causal or not, L != S, Ev != E and odd scales, batch and heads at
  65535/65536, 2**31-element tensors (refused by PyTorch, and now by the
  rule), V5 against measured memory, and a structure-aware fuzzer for the
  two ops (`graphgen.sdpa_case`, `REFLOP_FUZZ_GEN=sdpa`) run on CPU and
  CUDA. CI has no GPU: the CUDA tests (`test_sdpa_cuda.py`) and the CUDA
  fuzz run must be repeated locally on every PyTorch bump, as for the
  other CUDA seeds.
- Not covered, so decomposed: masks, dropout, GQA (until ADR-136), other ranks and
  broadcast batch dims; inside `reflop.capture` also deterministic
  sessions, calls no fused kernel takes, and the short sequences above.
  The thresholds come from one GPU (RTX 5070) and one CPU; other hardware
  may cross over elsewhere.
- Tests: `tests/security/corpus/test_sdpa_cuda.py`, the CPU tests of
  ADR-070, `capabilities_test.go` (the switch), and the fuzzer above.

## ADR-072: reflop.capture measures whether attention replays faster as reflop.sdpa or decomposed

**Context.** ADR-071 chose, for a captured step, between recording
`reflop.sdpa` and PyTorch's decomposition with fixed thresholds measured on
one GPU and one CPU (float32 from 128 tokens on a GPU, and so on). The
2026-11-29 live run (report 2026-11-29-fused-attention) found captured
float32 GPT at batch 32 8 % slower with the op, at 128 tokens, inside the
threshold; batch 8 and 128 were faster. Where the op wins depends on batch,
heads, tokens, dtype and the device, and other GPUs cross over elsewhere. The
user rejected tuning the thresholds and asked for the choice to be measured
(2026-11-30).

**Decision.**

- `Execute.timed` (new field 4) and capability `timed_execute`: the worker
  synchronizes the device before and after running the graph, so
  `duration_us` is that graph's device time alone. Untimed executes are
  unchanged and stay asynchronous.
- `reflop.capture` runs a trial when a plan it accepts calls attention with
  a signature (dtype, q, k and v shapes, `is_causal`) this session has not
  measured. Over the Guest's next calls, never extra steps: 5 timed replays
  of the plan recorded with `reflop.sdpa`; the step recorded again (2 calls)
  with those calls decomposed; 5 timed replays of that. The decomposition
  wins only if the median of its last 4 replays is at least 3 % below the
  op's (the first replay after a graph switch runs up to 13 % slower, so it
  is not counted): a near tie, or a trial blurred by another Guest on the
  GPU, keeps the op, which every eager measurement favoured. If the decomposed
  plan won, it stays; if the op won, the step is recorded again with it (2
  calls): the trial's steps rebound the model's state, so the earlier plan
  is never revived. The choice is cached per signature in the session
  (`Session.attention_choice`), and a later capture with the same shapes
  records with it directly. A signature already measured keeps its choice
  while another one is tried.
- The decomposed trial is skipped, and the op kept, when the op plan's V5
  peak plus the decomposition's saved scores (four float32 (B, H, L, S)
  copies per call) would pass 80 % of the device's memory or the Guest's
  quota: a trial that ran out of memory would fail the Guest's step.
- `reflop.capture(fn, attention="op" | "decomp")`, or
  `REFLOP_CAPTURE_ATTENTION` for every capture, pins the variant: no trial,
  no cached choice, the same graph on every run (reproducible runs, or ruling
  the trial out). `"auto"`, the default, runs the trial; another value is
  refused with a `ValueError`.
- Eager calls still always record the op (ADR-071). A daemon without
  `timed_execute` gets the op without a trial. ADR-071's captured-step
  thresholds are removed, deterministic sessions included: their math path
  is measured like any other.

**Alternatives.** Tuning ADR-071's thresholds on a finer grid (the user's
option 1): still a guess on other hardware. Removing the backward's
recomputed forward inside captured graphs (option 3): makes the op cheaper
but still needs a rule where the fused kernels do not win (float32 at 64
tokens). Timing replays on the client: one sync per replay over the
network adds jitter (±2.4 ms on the Guest's link) far above the 0.5 ms
differences measured. Alternating the two variants step by step: the first
replay after each switch is slower, which made a 5-sample choice a coin flip
for GPT batch 32 (20/40) where blocks chose right 30/30. Reviving the losing
trial's earlier plan when the op wins: its recorded handles and owners
predate the decomposed steps, so it could replay stale state.

**Consequences.**

- Choice (RTX 5070, in-process CUDA worker, steady captured step after the
  trial, against the two variants fixed): GPT float32 batch 8 2.874 ms, op
  (fixed op 2.880, decomposition 3.175); batch 32 5.940 ms, decomposition
  (5.918 / op 6.453); batch 128 24.24 ms, op (24.29 / 26.93); bfloat16
  batch 32 and 128 op (3.286 / 3.278, 9.099 / 9.081); transformer (64
  tokens) float32 batch 32 1.581 ms, op (1.579 / 1.741), batch 128 2.817
  ms, decomposition (2.828 / 3.222). Every trial matched the faster fixed
  variant within 0.5 %, and at transformer batch 32 it found the op 9 %
  faster where ADR-071's threshold kept the decomposition.
- Cost, once per signature and session: 5 timed replays per variant (each
  waits for the device on the worker; the Guest waits once, after the fifth,
  to read their times) and 2–4 steps recorded eagerly. Warm-up was 15–17 calls instead of 5,
  about 0–230 ms more in total for GPT.
- The trial's steps alternate kernels, so the first steps of a capture
  round differently (fused against math), and two runs can pick different
  variants and round differently from then on; results stay correct, and
  `attention="op"` or `"decomp"` makes runs repeat.
- On a shared GPU, another Guest's work during the trial adds noise; the
  margin keeps the op unless the decomposition clearly wins, and the cost of
  a wrong pick is the few percent between two correct variants.
- A Guest learns its own graphs' device time, which it could already
  measure by syncing; nothing else changes for other Guests. Timed
  executes give up overlap with the Guest's next request, only for those
  replays.
- Tests: `tests/client/test_capture_attention.py` (both outcomes with fixed
  timings, the 3 % margin, the fixed policies and the environment
  variable, caching, new shapes, no `timed_execute`, the memory guard, a
  failed timing, steps without attention, the flag reaching the worker,
  eager calls), `test_sdpa_cuda.py` (the worker waits for the device only
  when timed; a real trial on the GPU trains like eager steps).

## ADR-073: `import reflop` registers the device when no other accelerator has one

**Context.** PyTorch's autograd engine sizes its per-device ready queues
once, at the first backward of the process, by the largest device count of
the registered device types. The reflop device was registered at the first
`reflop.device()`. On a client without a GPU every count was 0 until then,
so a CPU backward before `reflop.device()` (even `torch.autograd.grad` on
two CPU tensors) left no queue for reflop:0, and every later backward on
reflop tensors failed `device_ready_queues_.size() INTERNAL ASSERT FAILED`
in engine.cpp. With CUDA or MPS the count is at least 1 and covers reflop:0.
The queues cannot be resized once the engine has started.

**Decision.**

- `import reflop` registers the device (`device.register_early`) when
  PyTorch sees no device of another accelerator. For CUDA the check counts
  visible GPUs through NVML (about 10 ms, CUDA stays uninitialized, it
  honours `CUDA_VISIBLE_DEVICES`); MPS and other accelerators use their own
  availability checks. Registering costs about 4 ms.
- With another accelerator, registration still waits for `reflop.device()`:
  once registered, reflop is PyTorch's accelerator and a local CUDA backward
  in the process fails (GH#55), which must not start at a bare import.
- A PrivateUse1 backend that is not reflop is left alone at import;
  `reflop.device()` refuses it as before.
- A backward that ran before `import reflop` on such a client cannot be
  repaired: backward on reflop tensors then raises a `ReflopError` that
  names the cause, instead of PyTorch's assert (`_backward.run`).

**Alternatives.** Registering at every import: breaks local CUDA backward
for anyone who imports reflop (GH#55). Probing the engine with a backward on
a placeholder reflop tensor at import or at `reflop.device()`: it starts the
engine's device threads early, and a process that forks afterwards cannot
run autograd in the child. Only the clear error, keeping the late
registration: leaves the common order (import, CPU work with autograd,
`reflop.device()`) broken.

**Consequences.** On clients without a GPU, `torch.accelerator` reports
reflop from `import reflop` on, and PrivateUse1 is taken at import. The
error path covers backward and `autograd.grad` with a reflop root; a
backward from a CPU root through reflop nodes still shows PyTorch's assert.
`reflop run` registers at start-up and was not affected.

## ADR-074: Guest-side state is copied at each checkpoint and rewound on recovery

**Context.** `reflop.recover()` (ADR-029) brings the server back to a
checkpoint: every server tensor and the server's RNG. What the Guest keeps
on its own machine kept going: a plain Adam or AdamW's step count (a CPU
tensor unless `capturable` or `fused`), the data loader's position, a
learning-rate scheduler, the CPU RNGs. After a recovery the optimizer's
moments were a checkpoint old and its step count was not, so the bias
correction no longer matched them, and training went on with different
numbers without an error (three steps after the cut moved a small model's
weights by about 1e-3 against an uninterrupted run). The only workaround was
`checkpoint_tag()`: at most 4 KiB, JSON, sent to the Owner. GH#2 idea 4.

**Decision.**

- `reflop.checkpoint_state({name: obj, ...}, rng=None)` names Guest-side
  objects with `state_dict()` and `load_state_dict()`. A new call replaces
  the set; `rng` (on by default when checkpoints are on) also covers the
  CPU RNGs: torch's (and local CUDA's once initialized), Python's `random`
  and numpy's global one.
- The copy is taken on the training thread right before the checkpoint's
  flush, in `AutoCheckpoint.maybe()`; nothing else runs in between, so it is
  the server's cut. reflop tensors in a `state_dict()` are kept by reference
  (the server restores them under their handles); local tensors are cloned,
  dicts, lists and tuples walked, other values deep-copied.
- The copy waits for the reply: a saved checkpoint keeps it under the
  server's generation, a skipped or refused one drops it, and a lost worker
  keeps it under the predicted generation (the last saved one + 1), since
  the server may have saved it before the worker ended.
- The client keeps every copy from the last disk interval plus two
  checkpoint intervals, and the newest one older than that: the server
  recovers from its disk copy, which can be older than its newest RAM
  checkpoint if reflopd dropped one (ADR-061). Without RAM checkpoints that
  is the newest copy and the one before it.
- `recover()` loads the copy whose generation the server returned, and
  drops newer ones (the server numbers the next checkpoint from the
  recovered one). It loads into a fresh copy, so the same checkpoint can be
  recovered twice. A module's reflop tensors that are the ones already
  restored are left out of its `load_state_dict()` to save server work.
- No copy for the recovered generation fails closed: with objects named,
  `recover()` raises `ReflopError` after the server side is recovered,
  instead of going on with state from another checkpoint. With only the
  RNGs, it warns once.

**Alternatives.** Rewinding through `checkpoint_tag()`: the state goes to
the Owner and is capped at 4 KiB. Sending the Guest-side state with the
checkpoint to the server: puts Guest data that never needed the Owner on the
Owner's disk and in its quota. A redo log and replay (GH#2 idea 1): keeps
every upload since the checkpoint on the Guest and needs deterministic
replay; with RAM checkpoints the loss is under about a minute, and a rewound
loader redoes those steps. Keeping only the newest copy: a recovery to an
older disk checkpoint would then fail, or worse, load the wrong copy.
State passed to `reflop.device(state=...)`, as first planned: the model and
optimizer usually exist only after `reflop.device()` returned.
Opt-in RNG rewinding: most programs would not turn it on, and shuffling
and augmentation would not repeat after a recovery.

**Consequences.** A Guest that names its optimizer, scheduler and loader
recovers to exactly the checkpoint's state; with a plain AdamW and the
in-process worker, the run matches an uninterrupted one bit for bit. The
copies stay in the Guest's process and are never sent anywhere; the
server and the protocol are unchanged. reflop tensors referenced by a
copy stay alive until it is dropped. Local tensors are copied at every
checkpoint, and several copies are kept, so large local state costs Guest
memory (a warning past 256 MiB per copy). PyTorch's `DataLoader` has no
`state_dict()`; torchdata's `StatefulDataLoader` or a small wrapper does.
`state_dict()` leaves that are reflop tensors must sit in dicts, lists or
tuples; one inside another object is deep-copied (a server clone). The
copies name reflop tensors by their `state_dict()` keys, which recovery in a
new process (GH#2 idea 5) can reuse. Tests:
`test_plain_adamw_recovers_bit_identical_with_checkpoint_state`,
`test_guest_objects_and_rngs_rewind_to_the_recovered_checkpoint`,
`test_no_copy_for_the_recovered_checkpoint_fails_closed`,
`test_copies_follow_the_checkpoints_they_belong_to` and the others in
`tests/client/test_checkpoints.py`.

## ADR-075: A new Guest process resumes from the checkpoint of an earlier one

**Context.** `reflop.recover()` (ADR-029, ADR-074) works only in the process
that lost its worker. When the Guest process itself ended, its checkpoint
could not be used: a normal end, Ctrl-C or an uncaught exception sent
`CloseSession`, which ends the session on purpose and deletes the
checkpoint; after a crash or a kill the session stayed detached on the
server, worker and GPU memory included, for the Owner's session TTL (30
minutes by default), and `RecoverSession` refused it as still running.
Resuming that detached session as it was would mix its newer server state
with the Guest's older copy. A new process also had no client handle table
and no Guest-side state. GH#2 idea 5.

**Decision.**

- `CloseSession` gets `keep_checkpoint`. With it, reflopd ends the session
  the way a crash does (`Session.close`, not `closeFinal`): the checkpoint
  stays for 24 hours and a RAM checkpoint is written to disk. Servers
  advertise the `keep_checkpoint` capability; older ones reject the field
  (strict decoding), so the client checks for it first. A Guest can already
  get the same result by dropping its connection and waiting out the TTL, so
  the field grants nothing new; it only frees the worker sooner.
- `reflop.resume(path, objects)` keeps a resume directory: `reflop-resume.json`
  names the server (key fingerprint), the identity, the device kind, the
  session that owns the checkpoint and the object names; `cut-<generation>.
  safetensors` holds ADR-074's Guest-side copy of each checkpoint a recovery
  may land on. A copy is written when its checkpoint is sent (the process
  may die before the reply), renamed or dropped by the reply, and pruned
  with the in-memory copies. reflop tensors are recorded by handle, storage
  shape and stride, and view; local tensors and numpy arrays as tensors;
  everything else as JSON of plain types. Nothing is pickled; reading
  rebuilds only those types.
- The first `resume()` (no manifest) creates the directory, writes the
  manifest at once (a directory that cannot be written fails there) and
  turns on `checkpoint_state` for the objects. A directory with copies but no
  manifest is refused rather than overwritten.
- In a new process, `resume()` checks the server, identity, device kind and
  names against the manifest, then on its own connection: ends its own fresh
  session on purpose, resumes the old session if it is detached and closes it
  with `keep_checkpoint`, opens a new session and recovers the old one into
  it. An old session still attached to a live process is refused. The
  restored tensors go into the given objects by `state_dict()` path: a
  reflop tensor of the object with the same storage shape, stride and dtype
  gets the restored handle in place (parameters keep their identity, so the
  optimizer's references stay valid); otherwise a new tensor wraps the
  handle. Then the Guest-side state is loaded as in ADR-074. Tensors made
  before `resume()` are marked lost.
- Once the server has handed the checkpoint over, the manifest is rewritten
  to the new session at once, and until `resume()` succeeds the session is
  closed with `keep_checkpoint`, so a failure after the takeover can be fixed
  and retried. An in-process `recover()` also updates the manifest, since the
  server moves the checkpoint to the recovering session.
- At exit, a process with a resume directory keeps the checkpoint (and the
  directory) only when an uncaught exception, Ctrl-C included, reached the
  top (`sys.excepthook`); a normal end deletes both, as before. A killed
  process never runs its exit code, and its session is taken over as above.

**Alternatives.** Client only: a crashed run waits out the TTL, and Ctrl-C or
an exception deletes the checkpoint. A `RecoverSession` flag that ends a
detached session itself: one round trip less, but a second way to end a
session; resume plus `CloseSession` reuses what exists. Resuming the live
detached session without a rollback: its server state is newer than the
Guest's copy. `torch.save` and `torch.load(weights_only=True)` for the files:
more types, but pickle-based. Keeping the checkpoint at every exit: a
finished run would hold the Owner's disk for a day.

**Consequences.** A Guest that names its objects continues after a crash,
a kill or Ctrl-C with the same values a run that never stopped would have
(checked against a throwaway reflopd on an RTX 5070: plain AdamW, BatchNorm
and dropout, five steps after the cut, bit for bit). Only programs that
build the same objects can resume; `state_dict()`s with other value types
are refused when `resume()` is called. A detached session is now freed when
the next run starts, not after the TTL. The server change is one field and
one branch; `RecoverSession`'s identity check (I7, I8) is unchanged. Tests:
`TestCloseSessionKeepCheckpoint`, `tests/client/test_resume.py`.

## ADR-076: The worker replays launch-bound captured programs as CUDA graphs

**Context.** A captured step (ADR-002) sends the same validated program on
every call, and the worker runs it node by node from Python. For programs
of many small kernels the host's time to launch them, not the GPU, sets the
step time: a captured LSTM step at batch 128 is 2,032 nodes, ~9.2 ms in the
worker, with the GPU busy ~5 ms (GH#20). PyTorch can record a stream of
kernels once as a CUDA graph and replay it with one launch. PLAN.md §8.7
keeps CUDA graph capture ops out of the opset: a Guest that controlled
capture could skip per-execute checks (R7, I4), hold device memory and
poison the context. That rule is about what a Guest may ask for; nothing
banned the worker from recording its own work. The user chose (2026-12-01)
to copy inputs and outputs rather than write server tensors in place, to
let the worker decide per program by measurement, to record only programs
whose checks can run before a replay, the memory rule below, and an Owner
switch that is on by default.

**Decision.**

- The worker may record a program it has validated (V1-V5) into a CUDA
  graph: the same node loop (`Executor.nodes`), the same PyTorch kernels.
  Guests send only FlopIR, as before, and cannot ask for capture; the opset
  is unchanged.
- Every per-execute check runs before every replay. A capture runs no
  kernel and cannot read device values, so only programs whose runtime
  checks are index-range checks are recorded (dim_index, advanced_index,
  embedding, embedding_backward, embedding_renorm, pool_indices,
  max_unpool, nll_loss, take, dataset_gather, bounds_check). Before each
  replay the worker runs those checks, and the range propagation that
  feeds them, with the same validator functions on meta tensors that carry
  the current inputs' shapes, strides and value ranges. An integer input
  whose range is unknown is measured on the device first, outside the
  capture (the sync the normal path's check would make). A check it cannot
  decide sends that execute to the normal path, which reads the values and
  refuses or runs as before. A program with any other runtime check is
  never recorded. (Since ADR-125 such checks, and index checks the
  capture cannot decide, are cuts: the program is recorded around them.)
- Server tensors are never changed in place (ADR-058). An input bound to a
  different tensor on each execute is copied into the graph's own buffer;
  an input bound to the same tensor every time (frozen weights, datasets)
  is read in place, and the graph is dropped when that tensor is freed or
  its dataset closes. "The same tensor" is checked through weak references
  since GH#228: comparing `id()` let a value sent inline, decoded into a
  new tensor each execute, take the id of the one freed after the last
  execute, so it looked like the same tensor. Outputs are copied out of the graph's memory pool
  before they become handles. Scalar bindings are compared with the
  recorded ones on every execute; a change takes the normal path and drops
  the graph.
- Per program of 32 nodes or more (since ADR-128 a foreach node counts
  once per tensor): 3 executes with the same scalars, then
  5 timed executes of the normal path (device sync around each). If the
  host queued those executes in under 95 % of their time, the device sets
  the pace and the program is never recorded. Otherwise the normal path's
  cached memory is released, the graph is recorded on one stream per
  worker (warm-up first, on the same stream, with the RNG state saved and
  restored so the Guest's random streams do not move), and 5 timed replays
  follow. The graph is kept only if the median of the last 4 replays is at
  least 3 % below the normal path's (ADR-072's rule). Each decision is
  logged on the worker's stderr.
- Memory: a capture needs room for the copied inputs, the program's V5
  peak (the pool), the output copies and, for the worker's first capture,
  68 MiB for PyTorch's stream pool. It is refused if that is more than half
  the device's free memory or would pass the Guest's device memory quota.
  At most 2 graphs per session (least recently used dropped; 4 since
  ADR-130). No capture
  while a checkpoint is being copied out.
- reflopd's `[ops] capabilities` table gets `cuda_graphs` (default true;
  GPU slots only), sent to the worker as `WorkerInit.cuda_graphs` (field
  12). In-process workers record only with `REFLOP_LOCAL_CUDA_GRAPHS=1`.
- `aten.arange` with integer arguments gives its output the exact value
  range, as argmax and randperm do (ADR-065): GPT's position ids no longer
  need a device sync in the embedding's check, and its program can be
  recorded.

**Alternatives.** Writing the graph's outputs into the next step's input
buffers (ping-pong) instead of copying: no copies, but handles would change
in place under checkpoint cuts and recorded value ranges. Splitting a graph
around checks that read device values: covers more programs, much more
code; no measured workload needed it. Always on without a trial: ResNet-18
lost 16-24 % to the copies and GPT 2-10 %. A Guest opt-in in
`reflop.capture`: the worker measures better than a Guest can guess. An
Owner-wide memory cap for all graphs: one more setting; an Owner who wants
the memory back turns `cuda_graphs` off. Capturing on CUDA's per-thread
stream to avoid the stream pool: CUDA refuses it ("operation would make the
legacy stream depend on a capturing blocking stream").

**Consequences.** On an RTX 5070 in a sandboxed throwaway reflopd (Guest on
the same machine over TLS), per step: LSTM b128 9.57 -> 5.34 ms, GRU b128
10.14 -> 5.37 ms, LSTM b8 8.90 -> 3.85 ms, MLP b32 0.336 -> 0.236 ms, CNN
b8 0.842 -> 0.539 ms; GPT b32 and ResNet-18 b32 are not recorded and run
as before. With 50 ms of round trip and a loss read every step the network
dominates (LSTM b128 62.8 -> 58.2 ms). Losses and final parameters are bit
for bit the normal path's wherever that path is deterministic, dropout
included. A worker that records a graph holds ~78 MiB more (LSTM b128 356
-> 434 MiB): 68 MiB is the stream pool, kept for the worker's life; the
graph's pool is about the normal path's cached memory. The worker's
seccomp filter needed no change. In the live suite (benchmark/report/
2026-12-02-0.6.0, Guest on a MacBook over Tailscale, 4.0 ms round trip,
all 698 cases pass or fail as expected), workers made 103 captures and
kept 74 graphs. They dropped 15 that were not faster (among them ResNet-18 and
GPT at batch 8 and the soak's GPT) and left 32 GPU-paced programs unrecorded. Per
execute on the server: LSTM 9.7-10.5 -> 3.9-5.0 ms, GRU 10.5-11.1 ->
3.3-5.2 ms, attention at batch 8 1.34 -> 0.81 ms, MLP 0.34 -> 0.15-0.19 ms.
Captured LSTM at batch 128 keeps 34.5 % of native speed on the Guest (0.4.5:
9.0 %), GRU 20.6 % (7.7 %). Steps under about 0.5 ms gain little on the
Guest, where the request path sets the step time. Kept graphs held 4-114
MiB; a dropped capture cost one slow 20-step repeat (GPT b8: 11 ms against
3.5) and, in the soak, 556 MiB until its trial ended and the stream pool
for the worker's life. Final losses of every LSTM, GRU, MLP and LoRA row are
bit for bit 0.4.5's. Tests:
`tests/security/corpus/test_cuda_graphs.py` (every replay checks its
indices, scalars, value checks, freed inputs, training bit for bit with
dropout, device-bound programs), the arange cases in
`test_executor_plans.py`, `TestCUDAGraphsSwitch`.

## ADR-077: One node per recurrent layer, run by a fixed worker loop

**Context.** PyTorch runs `nn.LSTM` and `nn.GRU` on a PrivateUse1 device one
timestep at a time: per step a matmul for the input, one for the hidden
state and the fused cell (ADR-067), and their backwards, about 30 recorded
ops. The live suite's two-layer LSTM (64 steps, hidden 128) sends 2,032
nodes per captured step. With CUDA graphs (ADR-076) the host no longer sets
the pace, the GPU does: the kernels are tiny (one per step and op), and a
captured LSTM step at batch 128 took 5.3 ms on an RTX 5070 against 1.7 ms
for native cuDNN. Eager steps took 130-140 ms, almost all of it the client
recording ops. `_cudnn_rnn` stays BANNED (ADR-051: its reserve buffer cannot
be sized before it runs). PERFORMANCE.md E4 proposed a fixed-purpose
sequence op; the user chose (2026-12-03) the variant whose backward takes
the forward's saved state back from the Guest, and accepted results that
differ from 0.6.0's at float32 rounding level.

**Decision.**

- Four reflop-native ops, Tier 2 capability `rnn_sequence` (on by default,
  CPU and GPU): `reflop.lstm(input, hx, cx, w_ih, w_hh, b_ih?, b_hh?,
  reverse)` returns the output (T, B, H), the last h and c, every step's
  cell state (T, B, H) and gate workspace (T, B, 4H);
  `reflop.lstm_backward(grad_output?, grad_hy?, grad_cy?, input, hx, cx,
  w_ih, w_hh, output, cs, workspace, reverse)` returns the gradients of the
  input, hx, cx, both weights and both biases. `reflop.gru` and
  `reflop.gru_backward` are the same with no cell state and a (T, B, 5H)
  workspace. One node is one layer in one direction.
- The worker runs a fixed loop (`natives.py`): the input projection of all
  T steps as one mm, then per step mm(h, W_hhᵀ) and the cell; the backward
  runs per step the cell backward and one addmm into its own copy of
  grad_output, then dW_ih, dW_hh, dx and the bias gradients over all steps
  as one mm or sum each. The cells are PyTorch's `_thnn_fused_*` CUDA
  kernels when the session has them (the Owner's `rnn_fused`), else
  written out with elementwise ops, as a CPU worker always does. Every
  argument is made contiguous first.
- The backward takes the cell states and workspace back from the Guest, as
  the unrolled layer's `_thnn_fused_*_backward` nodes always did (ADR-067).
  The validator (`rnn_sequence`) fixes every shape and the dtype: a 3-D
  float16/bfloat16/float32/float64 input with T, B, I, H >= 1 and T <=
  2**20, weights (G·H, I) and (G·H, H), states (B, H), both biases or none.
  The cells read no indices, so a forged state of the right shape gives
  wrong gradients and nothing else.
- V5 counts what the loop holds besides its outputs (`cost._rnn_workspace`):
  the input projection, each step's outputs until they are stacked (the
  backward: its grad_output copy, the gate gradients twice, the h stack), a
  contiguous copy of every non-contiguous argument, one step's temporaries,
  16 MiB of allocator rounding and, on a GPU, the 32 MiB workspace PyTorch's
  cuBLAS takes for each GEMM call. FLOPs count the matmuls and ~10
  elementwise ops per gate element.
- The client (`reflop/rnn.py`) intercepts `torch._VF.lstm`/`gru` in
  `__torch_function__`. Dropout between layers, the bidirectional
  concatenation, `batch_first` and the autocast casts stay ordinary
  recorded ops, in PyTorch's order. The backward goes through an autograd
  Function that passes None for outputs autograd did not reach; with
  `create_graph=True` it records the unrolled layer's gradients instead, so
  double backward works. Packed sequences, `proj_size`, empty dimensions,
  mixed dtypes and servers without the ops keep PyTorch's unrolled path.
- A program with one of these nodes may be recorded as a CUDA graph
  (ADR-076) however few nodes it has: each node launches a few kernels per
  timestep. The timed trial still decides.

**Alternatives.** The backward running the forward again instead of taking
the states from the Guest (what ADR-070 chose for attention, whose kernels
crashed on forged state): ~1.5x slower on the RNN part and no safer here,
since the cell kernels already take a Guest's workspace. `_cudnn_rnn`: still
unsizable. A general bounded loop construct in FlopIR (PERFORMANCE.md E4
"Scan"): a protocol and validator change for one model family. One node
for a whole multi-layer stack, with layer k+1 running a few steps behind
layer k on a second stream: measured 11-34 % faster than one node per
layer, but RNG inside a native op for the dropout between layers, streams
in the worker and a larger op; left for later (PERFORMANCE.md E4).

**Consequences.** Results are not bit for bit 0.6.0's: the batched input
projection and the weight gradients summed by one GEMM round differently,
by 2e-7 to 6e-7 relative in float32 (reFLOP and native cuDNN differ by
2e-4 to 5e-4, cuDNN uses TF32). They are deterministic. In float64 the ops
match PyTorch's own RNN to 1e-15. Speed (RTX 5070, in-process worker, CUDA
graphs on, the live suite's training step with SGD momentum): captured LSTM
3.83/4.76/5.31 -> 1.37/1.89/2.59 ms at batch 8/32/128, GRU 3.47/4.41/5.41 ->
1.39/1.70/2.56 ms; eager LSTM 134-141 -> 4.7-5.2 ms, GRU 129-137 -> 4.5-4.6
ms. In a sandboxed throwaway reflopd (Guest on the same machine over TLS)
the same: captured LSTM 3.87/4.71/5.13 -> 1.38/1.82/2.49 ms, GRU
3.33/4.40/5.31 -> 1.30/1.68/2.61 ms, eager LSTM at batch 128 121.6 -> 4.9
ms; on its server CPU session at batch 32, captured LSTM 33.5 -> 20.7 ms and
GRU 30.4 -> 16.6 ms, eager 361.5 -> 21.7 and 351.4 -> 18.2 ms. The worker's
seccomp filter needed no change. The worker records the new programs (54-57
nodes instead of 2,032-2,283) as CUDA graphs and keeps them (LSTM b128 4.35
-> 2.53 ms per execute); a kept graph holds 64-168 MiB, against 38-114 MiB
for the unrolled programs, since the loop's step outputs and the cuBLAS
workspace sit in its pool. Owners who want the unrolled path (and
0.6.0's exact results) turn `rnn_sequence` off. Tests:
`tests/security/corpus/test_rnn_sequence.py` (against PyTorch, every
validator rejection, forged and expanded states, V5, FLOPs),
`test_rnn_sequence_cuda.py` (fused and written-out cells, V5 against the
measured peak, a CUDA worker, the client, captured training as a CUDA graph
bit for bit), `tests/client/test_rnn.py`, the shim's autocast, parity seeds,
`graphgen.rnn_case` (`REFLOP_FUZZ_GEN=rnn`), `TestRNNSequenceSwitch`.

## ADR-078: A recurrent stack is one node, its layers overlapped inside CUDA graphs

**Context.** With one node per layer (ADR-077) a captured two-layer LSTM step
still runs its layers one after the other, and each layer's kernels are tiny
(at batch 8 a step's GEMM fills a fraction of the GPU's SMs). Layer k+1 could
start timestep t as soon as layer k has finished it, on a second stream.
PERFORMANCE.md E4 measured that on its own (11-34 % less time for the RNN
part); the user chose (2026-12-03) to build it in a separate change, to draw
the dropout masks between layers on the client and pass them in, and to use
a second stream only while a CUDA graph is captured. A single-stream variant
that runs both layers in the same kernels (one bmm for the hidden matmuls,
one fused cell over 2B rows) was correct but slower than one layer at a time
from batch 32 on.

**Decision.**

- Four reflop-native ops, ids 589-592, capability `rnn_sequence` (ADR-077):
  `reflop.lstm_stack(input, hx, cx, weights[], has_biases, dropout,
  masks[])` returns the top layer's output, h_n and c_n of every layer, the
  lower layers' outputs (L-1, T, B, H), and every layer's cell states and
  gate workspace; `reflop.lstm_stack_backward` returns the input, hx and cx
  gradients and one gradient per weight. `reflop.gru_stack` and
  `reflop.gru_stack_backward` are the same without cell states. Validator
  `rnn_stack`: 2 to 16 layers, every shape as one layer's (ADR-077) with
  later layers taking H features, weights in nn.Module order, and either no
  masks or one bool (T, B, H) mask per gap between layers. `dropout` may be
  a runtime scalar, so the loop checks it (0 < p < 1 with masks) before use.
- Dropout: the client draws each mask with `native_dropout` on zeros of the
  layer output's shape and dtype, the call `torch.dropout` makes on that
  output, in the same order; the mask does not depend on the values, so
  the masks are PyTorch's. The node applies them with
  `native_dropout_backward`, which computes what `native_dropout` returned,
  and draws no random numbers. Dropout 1 (no random numbers in PyTorch),
  bidirectional stacks and more than 16 layers keep one node per layer.
- On a GPU the loop runs in chunks of `chunk_len(T) = min(8, T // 8)`
  timesteps (at least 1); a CPU stack never overlaps and runs each layer
  whole. Layer 0 projects its whole input at once; each later layer
  projects a chunk of the layer below's output when it is done, and in the
  backward each lower layer takes its grad_output a chunk at a time from the
  layer above. The per-layer ops (ADR-077) are unchanged and give the same
  results as before.
- Overlap only while the worker warms up and captures a CUDA graph
  (ADR-076): `cudagraphs` sets `natives.OVERLAP` and makes the side
  streams (`prepare_streams`, at most 15, never the capture stream) before
  the warm-up. Layer k then runs on stream k and waits on an event for
  layer k-1's chunk; every side stream first waits for the current stream,
  and the current stream waits for all of them at the end. Every other
  execute runs the same kernels on the same data one layer after another, so
  graph and normal path give the same results bit for bit.
- Streams and memory: PyTorch's caching allocator keys a freed block to the
  stream that allocated it and reuses it there at once. So a tensor one
  stream reads and another made stays referenced until the join, and every
  stream makes the tensors it drops itself. (The LSTM backward's zero cell
  gradient, first made on the current stream and dropped by a side stream
  after one step, was overwritten under it in about 1 replay in 4.) V5
  counts every layer's buffers as live together, and one cuBLAS workspace
  and one rounding allowance per layer.

**Alternatives.** Dropout drawn inside the node: random numbers in a native
op and its own RNG semantics under graphs. Stacks only without dropout: most
stacked LSTMs use it. Two streams on every GPU execute: PyTorch's 68 MiB
stream pool for workers that never record a graph, and little gain where the
host sets the pace. Chunking every layer, the per-layer ops included, so all
paths round alike: 7-12 % slower without overlap. A chunk size from the
batch size: 8 was best or within 2 % at every measured size with overlap.

**Consequences.** Results of a stack differ from one node per layer in the
last bits of the layers above the first (chunked projections; 1e-8 to 1e-7
relative in float32), and match PyTorch's RNN to 1e-12 in float64. The masks
are the per-layer path's. Speed, RTX 5070, a sandboxed throwaway reflopd
with the Guest over TLS on loopback, captured training steps (SGD
momentum), one node per layer -> one stack node: the live suite's two-layer
LSTM 1.39/1.84/2.51 -> 1.01/1.50/2.52 ms at batch 8/32/128, GRU
1.33/1.73/2.59 -> 0.99/1.49/2.47 ms; a three-layer LSTM with dropout 0.3
2.07/2.76/3.86 -> 1.22/1.86/3.52 ms, GRU 1.95/2.59/3.87 -> 1.20/1.91/3.54
ms. Eager GPU steps record fewer ops (two-layer LSTM at batch 128 4.6 -> 4.3
ms in-process). A CPU stack runs each layer whole and costs what one node
per layer does. Without a graph, a GPU stack's chunks cost 5-7 % at batch
128 and up; RNN programs launch a few kernels per timestep and are recorded
as graphs. A kept graph holds more GPU memory: 106-428 MiB against 38-172
MiB for the same steps per layer, from one cuBLAS workspace per stream and
per-stream pools; the capture's memory rule (ADR-076) still applies. A
worker that records a stack's graph uses up to 15 more streams from
PyTorch's pool, which ADR-076 already pays for.

## ADR-079: The fused optimizers get contiguous tensors

**Context.** `reflop.fused_adam`, `fused_adamw`, `fused_sgd` and
`fused_adagrad` call PyTorch's `_fused_*_` kernels, which assume every
tensor in every list is contiguous. The natives passed the grads as bound
and cloned params and states with `clone()`, which keeps strides. An
expanded, transposed or sliced grad, or a transposed param, paired the
wrong elements. With `grad_scale` the kernels also unscale the grads in
place, so a grad bound to a handle changed, against ADR-058.

**Decision.** The natives clone params and states with
`memory_format=torch.contiguous_format`. Grads go through `.contiguous()`
(no copy for a contiguous grad) and are cloned when `grad_scale` is set.
V5 counts one copy of the grads at every fused optimizer node
(`cost.WORKSPACE`): input metas are always contiguous, so V5 cannot tell
when the copy happens.

**Alternatives.** Reject non-contiguous grads at V4: metas carry no
strides, so V4 cannot see them. Declare the grads as written
(`writes.py`) instead of cloning them with `grad_scale`: the same copy,
through more machinery. Count the grads' copy only with `grad_scale`: it
would miss the strided case.

**Consequences.** Results match PyTorch's optimizers for every layout
(`tests/security/corpus/test_fused_optim_layouts.py`). An ordinary step
(contiguous grads, no `grad_scale`) copies nothing more. V5 may overstate
the peak at an optimizer node by the size of its grads.

## ADR-080: Writes to a Guest are bounded, and events are queued per connection

**Context.** reflopd wrote to a Guest's connection with no deadline, and the
connection's writer lock was held for the whole write. A Guest that stopped
reading (a stopped process in the middle of a large result, or on purpose)
blocked every writer to that connection until it read again. Events were
written to each subscriber in turn by the caller of `publish`, so the
Owner's `pause`, `resume`, `say` and `stop`, auto-yield and the rails
waited on the slowest Guest.

**Decision.**

- Every write to a Guest goes through `stallWriter`: it writes in 16 KiB
  chunks (one TLS record) and sets a write deadline of 30 s (`writeStall`)
  before each, so only a link slower than about 550 bytes/s is cut off. A
  timed-out write cannot be retried: Go's TLS connection is unusable after
  one. A write error closes the
  transport (`abort`, without TLS close_notify, which would wait on the same
  peer); the read loop then ends the connection as usual, and its session
  is kept for the TTL like after a network loss.
- `publish` only queues an event. Each subscribed connection has a queue of
  64 events, written in order by its own goroutine. A full queue closes the
  connection rather than dropping events silently.
- Shutdown waits up to 2 s for SHUTDOWN to be written (`broadcaster.flush`)
  before closing the connections.

**Alternatives.** Drop events for a slow Guest and keep the connection: a
Guest could miss PAUSED or RESUMED and not know why its requests wait.
A write deadline only, with events still written synchronously: every
Owner command would still wait up to 30 s per stalled Guest. A longer
limit (120 s) keeps a stopped Guest's request alive longer, but exceeds the
CLI's 30 s timeout for Owner commands that still write to a Guest (Resume
answering held requests). A shorter one (10 s) cuts off a Guest paused
briefly in a debugger. The user chose 30 s (2026-12-03).

**Consequences.** Owner commands and broadcasts no longer wait on any
Guest. A Guest whose process is stopped for more than 30 s while reflopd
is sending it a result loses that request (SessionLostError), as on a
network loss; an idle stopped Guest is unaffected. Commands that answer a
Guest directly (Resume releasing held requests, a lost session's errors)
can still wait up to 30 s, once per stalled connection. Throughput of
large results is unchanged. Tests: `server/reflopd/internal/server/events_test.go`.

## ADR-081: The worker cannot change file metadata or other processes' limits

**Context.** The worker runs as the same uid as reflopd, the other workers
and (at Level 0) the Owner, with no PID namespace. Landlock confines which
files a worker may open, but has no access right for metadata: `chmod`
and `utimensat` on a path are checked only by file ownership, and
`fchmod` works on a read-only descriptor. The seccomp allowlist permitted
all of them, and permitted `prlimit64` and `sched_setaffinity` on any pid,
which the kernel allows between processes of the same uid.

**Decision.**

- `chmod`, `fchmod`, `fchmodat`, `fchmodat2`, `utimensat` and the older
  `utime`, `utimes` and `futimesat` fail with EPERM after warm-up. The
  worker code never calls them.
- `prlimit64` and `sched_setaffinity` are allowed only when the pid is 0
  (the caller) or the worker's own pid, and otherwise fail with EPERM.
  glibc's `getrlimit` and `setrlimit` use `prlimit64(0, ...)`.
- Isolation probes `prlimit_parent`, `setaffinity_parent`, `chmod:<path>`
  and `utime:<path>`, and cases in `TestWorkerSeccompFilter`.

**Alternatives.** Allow `fchmod` and `futimens` (the fd forms) on the
grounds that they need an open file: Landlock lets the worker open the
runtime and system libraries for reading, and both calls succeed on a
read-only descriptor of a file the uid owns. Allow `sched_setaffinity` on
the worker's own threads: seccomp cannot tell a thread id of the worker
from any other pid. A PID namespace would hide other processes, but needs
user namespaces, which are often unavailable; it can come later as an
extra layer.

**Consequences.** Setting the affinity of a single thread
(`pthread_setaffinity_np`, OpenMP's `OMP_PROC_BIND`) fails with EPERM
inside a worker; the worker environment sets no affinity variables, and
PyTorch does not pin threads by default. Code that copies file modes
(`shutil.copy`) would fail in a worker; the worker has none.

## ADR-082: Guest sessions need both Landlock and seccomp

**Context.** reflopd refused Guest sessions only when *neither* Landlock
nor seccomp worked. A kernel with seccomp but no Landlock (Landlock not
built in, or left out of the `lsm=` list, which some distribution kernels
still do) therefore served Guests with a worker that could open, read and
write every file the Owner's account can: seccomp limits which syscalls run,
not which paths they reach. Without seccomp, Landlock still confines files,
but the worker could exec, fork, ptrace and open sockets. Each layer covers
what the other cannot.

**Decision.**

- reflopd serves Guests only when both layers work: Landlock ABI ≥ 1 and
  seccomp-BPF. If either is missing it refuses Guest sessions with
  `PERMISSION_DENIED`, naming the missing layer, unless the Owner sets
  `--accept-weak-isolation` (or `[sandbox] accept_weak_isolation`).
- A Guest's worker fails closed: without accepted weak isolation it never
  starts without either layer, even if the session gate were bypassed.
  The Owner's device probe and self-test workers run no Guest input and
  use whatever layers the kernel has, so the daemon still starts and
  `reflopd status` and `doctor` still work on such a kernel.
- `reflopd up` refuses to install, `reflopd doctor` reports a critical
  problem, and `reflopd serve` logs the refusal at start-up when a layer is
  missing.

**Alternatives.** Require Landlock ABI ≥ 3 (truncate rights, kernel 6.2):
safer against truncating readable files, but turns away kernels from 5.13
to 6.1 that still confine opens. Keep the old rule and document the risk:
leaves the gap on kernels without Landlock in the LSM list. Deny paths with
seccomp alone: seccomp cannot inspect path strings safely.

**Consequences.** An Owner whose kernel lacks one layer must enable it or
accept weak isolation explicitly; this used to happen silently. Mainstream
distribution kernels and WSL2 ship both, so most Owners see no change.

## ADR-083: A release is signed only if the tag rebuilds it byte for byte

**Context.** `release.yml` builds `reflopd`, the wheel and the sdist and
writes `checksums.txt`. The job ran actions by moving tags (`@v4`),
GoReleaser as the newest 2.x, and the newest `build` and `hatchling` from
PyPI, with a write token kept in `.git/config`. A compromised release of any
of them could change a binary or the wheel and rewrite `checksums.txt`.
`sign-release.sh` checked only that the assets matched that file and that
the draft named the tag's commit, so the offline key would sign whatever CI
produced; `pypi.yml` ran the upload action from a branch.

**Decision.**

- `scripts/verify-release.sh` clones the tag, repeats the build of
  `.goreleaser.yaml` (its hooks and its `go build` flags, with the
  `go.mod` toolchain and the hashed Python tools) and compares: the wheel
  and the sdist byte for byte, each archive's `reflopd` with the rebuilt
  binary and its other files with the tag's, archives holding nothing else,
  and `checksums.txt` listing exactly these assets. `sign-release.sh` runs
  it and refuses to sign on any difference. Every 0.6.1 asset rebuilt to
  the same bytes on the maintainer's machine. ADR-180 compares the reflopd
  archives byte for byte too; until then only their files were compared.
- Every action in every workflow is pinned to a full commit SHA with its
  version as a comment; Dependabot opens a monthly PR to move them.
  GoReleaser is pinned to an exact version. The Python build tools are
  pinned by hash in `scripts/release-build-requirements.txt` and the client
  is built with `--no-isolation`. The release and PyPI jobs do not keep the
  token in `.git/config`.
- A test checks the pins, and that the rebuild matches `.goreleaser.yaml`'s
  flags, hooks and archive files.

**Alternatives.** Pinning alone: cheap, but still trusts the pinned tools
and the runner. Build and sign entirely on the maintainer's machine: drops
CI from the trust path, but the release then depends on that machine's
state with no second build to compare with. SLSA provenance from GitHub:
attests what CI built, not that it is what the tag builds.

**Consequences.** Signing needs Go and uv on the maintainer's machine and
takes about ten seconds to a minute longer. A change to the build in one
place and not the other, or a tool that stops building reproducibly, makes
signing fail until it is fixed; it fails closed. `.goreleaser.yaml` and
`verify-release.sh` must change together.

## ADR-084: The FLOP estimate charges every op for the work it does

**Context.** V5's FLOP estimate feeds the optional per-execute FLOP quota,
`GraphRegistered.flops` and reflopd's usage ledger. It had rules only for
matmuls, attention, RNNs, reductions, sorts, the cubic linalg ops and
forward convolution. The other 500 or so ops were charged by the size of
their outputs. A loss over a 1 GiB input, an `avg_pool2d` with a 64 x 64
window, `upsample_*_backward` to a small input or `_foreach_norm` over many
tensors cost one or a few elements. `_cdist_forward` over an input
expanded to 1024 x 262144 was charged 2.7e8 for about 5.6e11 FLOPs, and a
`convolution_backward` with 4096 output channels 3.2e6 for about 4.8e9.
Transposed convolutions, `embedding_bag` and FFTs were also charged far
below their cost. A Guest could stay under the quota and run far more than
it. The cubic rule went the other way: `triangular_solve` and
`cholesky_solve` took the right-hand side as the matrix, charging
k^3 for k right-hand sides.

**Decision.**

- Every op is charged at least the largest tensor it reads (an expanded
  input at its full size) or the total of its outputs.
- Gathers (`index`, `index_select`, `gather`, `take`, `embedding`, the
  `*_copy` slices), `searchsorted` and `bucketize` (a binary search per
  value), ops that read only a shape (`new_*`, `sym_*`) and views are
  charged by their outputs, since they read about as much as they return.
- Own rules: convolution 2 x MACs, with the input's size for a transposed
  one; its backward one forward per requested grad plus grad_output for
  the bias; `cdist` and `pdist` 2 (forward) or 4 (backward) per pair and
  feature; pools the window per output; `embedding_bag` the embedding dim
  per index; FFTs 5 n log2 n; the linalg solves n^3 per batch plus 2n per
  right-hand-side element; `_foreach_norm` the sum of its inputs.
- `matrix_exp` runs one squaring per doubling of the matrix's norm, which
  V5 cannot see. It is charged for the largest finite norm of its dtype:
  `ceil(log2(finfo.max)) + 5` matmuls (21 for float16, 133 for float32 and
  bfloat16, 1029 for float64), the most torch 2.15 ran in measurements.

**Alternatives.** Fixing only the two ops the sweep named: smaller, but
left the other output-charged ops just as open. Charging `matrix_exp` a
typical count (about 25 matmuls): cheaper for ordinary use, but a Guest
picks the values, so one matrix of large entries runs 40 times past it on
float64. Measuring device time instead of estimating FLOPs: exact, but the
quota is meant to refuse a graph before it runs.

**Consequences.** A graph's FLOP count rises where the old estimate was
low. In the reference models' training steps the MLP, transformer and LSTM
counts change by under 0.1%; ResNet-18 rises 1.6 times and a small U-Net
2.45 times, because a convolution's backward now counts about twice its
forward. An Owner who set the FLOP quota close to a CNN's old count may
need to raise it, and usage reports show more FLOPs for CNNs. A
`matrix_exp` on float64 counts about 40 times its typical cost.
`cummax` and `cummin` still count half the elements they touch.

## ADR-085: reflop.capture copies view arguments

**Context.** A view of a device tensor (`X[i]`, `X[a:b].t()`) has no
server handle of its own: its value is its base's handle followed by view
ops whose parameters, such as the index `i`, are attributes of graph
nodes. When such a view was a captured step's argument, the recorded graph
read the base with the position baked in, and the plan bound the base as a
fixed input. `_sig` compares only shapes and dtypes, so after two calls
with `X[0]`, `step(X[3])` replayed `X[0]` and returned its results with no
error. On a small MLP training step on the CPU worker, eager calls took
20 ms and replays 0.8 ms, so running every changed view eagerly would cost
a loop over dataset slices most of capture's gain.

**Decision.**

- Each call, recorded or replayed, copies every view argument into a new
  tensor (one `clone` per view, flushed before the step) and binds the
  copy's handle as that argument. The copy is seeded as the view's value
  in the base's view cache for the step's trace, so the step reads it.
  The graph no longer holds the view's position, and one plan serves every
  view of the same shape.
- A write through the view still goes to the base, as in eager mode, and
  `value_of` does not start a chain that reaches `as_strided` from the
  copy, since `as_strided` addresses the base's storage. A plan is pinned to
  a view argument's base and view chain when the step writes to the base,
  reads the base (directly, through `as_strided`, or as another argument),
  or the view requires grad (a backward in the step runs the view op's
  backward, such as `select_backward(..., i)`). A pinned plan replays only
  for the same base and chain; another view is recorded eagerly, and if
  the views keep changing the step warns that it runs eagerly.

**Alternatives.** Pin every view argument: no copies, but a loop over
`X[i]` runs eagerly every call (20 ms instead of 1.5 ms in the test
above) without a warning, since each call looks new. Refuse view arguments
with `CaptureError`: explicit, but breaks steps that run today, and the
`clone()` the user then adds costs the same as the copy. Pin a view that
repeats and copy one that changes: no copy for a fixed view, but two kinds
of plan, and a fixed view passed every call is rare. The user chose the
copy.

**Consequences.** A step with view arguments costs one more Execute and
a device copy of each view per call: on the MLP above, 1.5 ms per replay
instead of 0.8 ms with whole tensors, against 20 ms eager. Each distinct
view registers one small graph (the `clone` with the view's position), as
eager mode already does for its whole step. A step that writes a
different view every call stays eager; passing the whole tensor and a
device index tensor (`X[idx] += 1`) replays.

## ADR-086: reflop.capture replays write the arguments they are passed

**Context.** A captured plan stored the flush's outputs as they were for
the recording call: each output named a server handle and a client
storage. When the step wrote to a tensor argument in place, or a
`backward()` in it wrote an argument's `.grad`, the replay wrote into the
recorded argument's handle. `step(a)` then `step(b)` updated `a` twice and
never changed `b`, without an error. A returned argument was the recorded
tensor object, too. Separately, the graph reads a single input for two
arguments that are the same tensor, so a plan recorded as `step(p, p)`
replayed `step(p, q)` as `step(p, p)`.

**Decision.**

- When a plan is recorded, each output whose storage is a whole remote
  argument or an argument's `.grad` is marked with that reference, and so
  is each graph input that reads an argument's `.grad`. A replay writes
  into, and reads from, the storage of the call's own argument, rebinding
  its handle as the eager flush would, and bumps that storage's version.
- A returned argument, or a view of one, is rebuilt on the call's argument.
  Other returned tensors stay the same objects, as before.
- The plan stores, for each tensor argument, the first argument that is
  the same tensor (the same storage and view for remote tensors, the same
  memory and layout for CPU tensors). A call replays only with the same
  pattern, and only when every referenced argument is still a whole remote
  tensor (and has a `.grad`) of the recorded layout. Other calls are
  recorded eagerly, and the plan is kept.

**Alternatives.** Pin a plan to the arguments it writes, as ADR-085 pins
written views: simple, but a loop that alternates two buffers, or a
hand-written optimizer step that takes its parameters as arguments, would
run eagerly with no gain. Refuse steps that write their arguments with
`CaptureError`: breaks steps that work when called with one argument.
Rebinding costs nothing per replay beyond a few lookups.

**Consequences.** Steps that write, return or repeat their arguments are
correct for any argument of the recorded shape. A call that passes a new
pattern of repeated arguments, a view or CPU tensor where the plan wrote a
whole remote tensor, or an argument without a `.grad` where the plan reads
one, runs eagerly once and keeps the plan. Replay counts of the usual
training steps (model parameters held outside the arguments) are
unchanged.

## ADR-087: a remote tensor's strides are the server's layout

**Context.** The wire carries a tensor's dtype and shape, not its strides.
The worker validates a graph with contiguous metas for its inputs, and
uploads, fills, checkpoints and restored snapshots are contiguous. The
client, though, gave remote tensors PyTorch's strides: `x.to(dev)` of a
transpose kept the CPU strides, and `empty_strided`, channels_last
`empty` and lazy zeros kept the requested ones. Ops that read raw storage
through the client's strides (`as_strided`, `view` of a tensor whose
layout the client got wrong) ran on a different layout on the server:
wrong values or a server error. The worker checks `as_strided` against
the real storage, so this was never out of bounds.

**Decision.**

- Every client meta is the layout the server holds. Values carry true
  metas, and an op recorded on them gets its output meta from them.
- `x.to(dev)` of a CPU tensor is contiguous: it is uploaded contiguous,
  and the new tensor's strides are set to match. C++ `_to_copy` allocates
  with `empty_strided` and the source's strides and then calls `copy_`, so
  `copy_` from a CPU tensor into a fresh `empty_strided` tensor that is not
  reached through a reFLOP tensor's `__torch_function__` makes the target
  contiguous. A user's own `empty_strided(...).copy_(x)` and
  `x.to(dev, memory_format=...)` keep their layouts.
- A tensor with other strides gets them on the server: lazy zeros and
  fills are built in that layout, and a write into it (copy_, a chain of
  views, a dtype cast or expand) is laid out with a clone, a permute
  around a clone, or, when the layout has gaps, `as_strided_scatter` into
  a buffer.
- A handle restored contiguous (`reflop.recover()`, `reflop.resume()`,
  snapshots) is laid out again into the storage's layout.
- The worker validates each graph input as contiguous. A graph that reads
  a handle with other strides reads it through `as_strided` with the
  handle's own size, strides and offset, so validation sees the layout the
  kernels run on (a view: no copy, and the worker checks its bounds). A
  layout with gaps does not fit the input's validated storage and is read
  as before. (Since ADR-126 the worker binds such a handle as a contiguous
  copy when a node reads it directly.)
- `view` in a write's inverse is used only when both layouts are
  contiguous; otherwise `reshape`.

**Alternatives.** Uploads with PyTorch's strides: the upload costs one
more device copy, and PyTorch's meta kernels, which say a convolution's or
`reflection_pad2d`'s output is contiguous, disagree with the CPU kernels,
which return channels_last for channels_last inputs, so a channels_last
upload followed by a convolution and `flatten` failed on the server.
Strides on the wire, with the worker laying out inputs and outputs: closes
every case, but changes the protocol and the validator, and is left for
the kernel-layout bug. Contiguous metas for every new tensor: simplest,
but `empty_strided` and `memory_format` would stop doing what they ask.

**Consequences.** `x.to(dev).stride()` differs from PyTorch for a
non-contiguous `x` (as `.contiguous()`'s would), and a channels_last CPU
tensor is no longer channels_last on the device unless `.to()` is given
`memory_format`. Writing into a strided tensor costs one more device copy
than before; graphs of contiguous training steps are unchanged (same
nodes, executes and bytes on an MLP with SGD and Adam). Kernels whose
output layout differs from their meta kernel's (convolution and
`reflection_pad2d` on channels_last inputs) still give a server layout
the client does not know; that is tracked separately.

## ADR-088: kernel output layouts are the meta layouts

**Context.** V4 infers each node's output metas, strides included, with
PyTorch's meta kernels, and the client records the same (outmeta.py is
shared). Some CPU and CUDA kernels lay out their outputs otherwise
(GH#123): a convolution, its backward and `batch_norm`'s backward on
channels_last inputs return channels_last where the meta kernels say
contiguous; the CPU's pads, `channel_shuffle` and `max_unpool2d` follow
their input's layout; CUDA `pixel_unshuffle` and eval-mode `batch_norm`
backward return contiguous; CPU `_linalg_svd`'s Vh is column-major,
`nonzero_static` is contiguous and `_fft_r2c` orders its batch dims by
stride. The server then held a layout the client did not know: a later
`view` (`Flatten` after a channels_last convolution) failed at E3, and
`as_strided`, `.stride()` and views read other elements than PyTorch on the
same device. Only the dtype and shape of outputs were checked.

**Decision.**

- outmeta.py has rules for the known differences, checked against the
  kernels on both devices (test_outmeta.py compares strides, ignoring
  those of size-1 dims). With contiguous inputs, the rules make every op
  the corpus covers agree with its kernel.
- The executor checks the strides of every new output a node returns.
  Strides of size-1 dims and of empty tensors address nothing and are set
  on a view. Any other difference is copied into the validated layout
  where V5 counted the copy, and is an internal error (E3) elsewhere,
  fail-closed rather than a silent divergence or an uncounted allocation.
- V5 counts the copy (`ws = max(ws, output bytes)`; the kernel's workspace
  is freed by then) at nodes that read a tensor that is not contiguous,
  where kernels follow input layouts the meta kernels do not, and at the
  FFT kernels, whose layouts depend on the build (MKL or pocketfft). The
  CPU's `_fft_c2c` over every dim and `_fft_c2r` of a permuted input
  differ from their meta kernels and are left to this copy.
- Outputs that alias an input (in-place, `out=`, views) and natives are
  not checked: their layout is their input's, and writes are copied with
  `clone`.

**Alternatives.** Strides on the wire (ADR-087's alternative): the client
learns the layout only after the execute, but records metas, views and
later graphs before it, so it would need a round trip per op. Copying
every output into the meta layout: no rules needed, but a channels_last
ResNet-50 bf16 step on CUDA took 111.5 ms instead of 65.9 ms. Rules alone:
a kernel the rules miss (another build, a new PyTorch) diverges silently.
Counting the copy at every node: every graph's peak would grow by its
largest output, refusing graphs that fit. Copying without counting where
V5 did not: allocation past the Owner's memory limit.

**Consequences.** Channels_last models train and their outputs' strides
match PyTorch on the same device. A kernel that disagrees with its meta at
a node with contiguous inputs fails the execute instead of returning
wrong strides; with the rules no corpus op does. The client binds only
contiguous handles and reads others through `as_strided` (ADR-087), so
nodes with non-contiguous inputs are those V5 counts; if the Owner
disables `aten.as_strided`, a channels_last handle is bound directly and a
convolution on it fails rather than diverging. (Superseded by ADR-126: a
handle that is not contiguous and is read directly, from the client's
gapped layouts, from a protocol-level client, or with `aten.as_strided`
disabled, is bound as a contiguous copy and runs.) Checking strides costs
about 60 ns per output.

Amendment (GH#237): on CUDA a rule can depend on the GPU. Before sm_80
PyTorch runs bfloat16 convolutions on its native CUDA kernels instead of
cuDNN, and these write contiguous outputs and gradients; depthwise
channels-last convolutions stay on cuDNN. outmeta.py therefore takes the
session GPU's compute capability instead of a CUDA flag. The worker reads
it from its own device, and the client from the server's `DeviceInfo`.
A client that predates this predicts the sm_80 layout everywhere and, since
E1 checks only shapes and dtypes, would read a kept result at the wrong
strides. The client now sets `OpenSession.capability_metas`; reflopd passes
it to the worker in `WorkerInit`. Without it, V4 refuses a node of a rule
that reads the capability (`outmeta.BY_CAPABILITY`) when its layout on this
GPU differs from the sm_80 one, and says to update reflop. libreflop sets
the flag too: it never predicts layouts. Gating on `Hello.client_version`
was rejected: it never reaches the worker, and builds from a branch report
the released version.

## ADR-089: reflop update installs the signed wheel and moves nothing else

**Context.** Outside a uv project, `reflop update` installed the release's
wheel after checking it against the signed `checksums.txt`, except for a uv
tool, which reinstalled `reflop==X` from PyPI. In an activated venv with uv on PATH it ran
`uv pip install --upgrade <wheel>`; uv's `--upgrade` is eager, unlike pip's
default, and moved every dependency to its newest release (PyPI's torch over
the Guest's CUDA or CPU build). Version checks dropped pre-release
suffixes, so `0.7.0-rc1` counted as `0.7.0`.

**Decision.**

- A uv tool installs the release's wheel after checking it, from a file
  kept in `$XDG_DATA_HOME/reflop/wheels` (`~/.local/share/...`, mode 0700),
  as every other install that is not a uv project does. The tool's receipt
  points at the file, so `uv tool upgrade --reinstall` keeps working; other
  versions' wheels are removed after a successful install.
- `uv pip install` gets no `--upgrade`: a newer wheel file replaces the
  installed reflop on its own, and dependencies move only when the new
  release needs newer ones, as with pip.
- Versions are ordered as semver orders them (`0.7.0-rc.2 < 0.7.0-rc.10 <
  0.7.0`, build metadata ignored) in both `reflop update` and `reflopd
  update`. A `git describe` suffix (`v0.6.2-3-gabc[-dirty]`) counts as
  commits after its tag, so a development `reflopd` is not "updated" back
  to the tag it was built from.

**Alternatives.** Installing from a temporary file, as the fallback for a
release not yet on PyPI did: `uv tool upgrade --reinstall` and `--all`
then fail for reflop once the file is gone. `--upgrade-package reflop`
instead of no `--upgrade`: the same result with one more flag.

**Consequences.** `uv tool list` shows reflop installed from a local file.
`uv tool upgrade reflop` did not move to new releases before either (the
receipt pinned `==X`); `reflop update` is the way to update. About one
wheel's size stays on disk.

## ADR-090: tied parameters and deterministic decompositions on the Guest

**Context.** The live suite's a15 compares reFLOP training with native
PyTorch. Two of its failures were reFLOP's. (1) `nn.Module._apply`, behind
`.to()`, keeps a parameter shared by two modules only through `.data =` or
`torch.utils.swap_tensors`. A reFLOP tensor and a local tensor cannot trade
data, and PyTorch takes the swap path only behind a process-wide
`torch.__future__` flag or for traceable wrapper subclasses, which a reFLOP
tensor is not (it has no inner tensors). So `.to(reflop_device)` built one
Parameter per module: a GPT's tied embedding and output weights trained
apart. (2) Under `use_deterministic_algorithms`, PyTorch's Python code for
`F.interpolate` (bilinear, trilinear, bicubic), `F.pad(mode="replicate")`
and `F.max_pool3d(return_indices=True)` takes a decomposition on a CUDA
tensor, whose backward uses `index_put` instead of atomics. That choice
happens on the Guest, where a session's `deterministic` setting is not
set, so reFLOP recorded the fused kernels; their CUDA backward does not
repeat, and UNet drifted from native.

**Decision.**

- `import reflop` wraps `nn.Module._apply`. The outermost call notes which
  parameters sit in more than one (module, name) slot, converts each of
  them once when the conversion has a reFLOP tensor on either side, and
  afterwards puts the one new Parameter back in every slot of a group the
  conversion split. Modules without shared parameters, conversions without
  reFLOP tensors and the `torch.__future__` swap path are left as they were.
- On a session whose numerics have `deterministic` on and whose device is
  CUDA, `RemoteTensor.__torch_function__` sends those three functions to
  the decompositions PyTorch's own branch calls (`torch._decomp`).
  `F.pad` and `F.max_pool3d` mirror the branch directly. `F.interpolate`
  first runs on a meta tensor of the input's shape, away from other modes,
  and the single aten op it reaches gives the output size and scales; any
  other op (nearest, linear, antialias) keeps the fused path, as native
  does. A CPU session keeps the fused kernels, as native CPU does.

**Alternatives.** For tied weights: the swap path for reFLOP conversions,
which keeps Parameter identity, but `swap_tensors` raises where `.to()`
works today (weak references, a live autograd graph) and the flag is
process-wide; declaring a reFLOP tensor traceable (`__tensor_flatten__`),
a false claim to `torch.compile`; documenting a re-tie after `.to()`, as
torch_xla does, which leaves silent wrong results for anyone who misses it.
For the decompositions: turning the Guest's deterministic flag on around
the call, which is process-wide, races other threads, and misses `F.pad`
and `F.max_pool3d`, whose branch also needs `is_cuda`; a TorchFunctionMode
that swaps the inner fused call, which cannot work because the outer
function's own `__torch_function__` check catches the mode first; copying
`F.interpolate`'s size computation, which drifts with PyTorch.

**Consequences.** Parameters are still new objects after `.to()`, as
before; an optimizer made before the move still needs to be made after.
Deterministic CUDA sessions run these three functions as native does,
slower than the fused kernels. Interpolate costs one meta run per call on
such sessions. The client depends on private `torch._decomp` names
(`_upsample_linear`, `upsample_bicubic2d_default`, `_replication_pad`,
`max_pool3d_with_indices`); the tests catch a rename.


## ADR-091: pause and resume decisions are ordered, and the monitor never waits on a worker

**Context.** Pause, resume and auto-yield had four bugs, found in a sweep.
The GPU monitor ran resume and the release of held requests itself, and
both send to the worker with a blocking write that has no deadline, as did
the monitor's stats request. One worker that stopped reading its control
socket stopped auto-yield and rail checks for every session. A `resume`
could run while a `pause --now` was still suspending workers: it resumed a
worker the suspend was about to lock, which ended that session (against
ADR-030), or a late suspend left a worker locked while reflopd showed
nothing paused. A Guest that lost its connection mid-upload left its held
requests queued and its partial upload buffered in the worker, counted
against the host budget, until the session ended. And a snapshot reply
meant for a connection that had gone could be sent on the Guest's new
connection.

**Decision.**

- Every pause and resume, manual or from auto-yield, takes a number under a
  short lock (`pauseMu`) when it is decided. The slow part (suspend or
  resume of the workers) runs under a second lock (`suspendMu`), one at a
  time. The newest decision wins: a resume skips its work if a newer pause
  exists, checked before the workers are resumed and again before `paused`
  is cleared; a suspend skips if a newer resume exists. The audit log
  records a skipped resume as superseded.
- The monitor only decides. Suspend, resume and release run in goroutines,
  release one per session, and a session has at most one releaser at a
  time. A release stops when reflopd is paused again and keeps the rest of
  the held queue. The stats request is sent from a goroutine, one at a time
  per session; the monitor uses the last stats it has.
- When a Guest's connection ends, the session drops that connection's held
  requests, upload streams and routes, and tells the worker to drop the
  partial uploads with a new internal message, `UploadAbort`. The client
  already fails every pending request when it loses a connection and only
  reconnects with nothing pending, so nothing it waits for is lost. A
  dispatch or snapshot reply for a connection that is no longer the
  session's current one is dropped.

**Alternatives.** A deadline on every worker write: it bounds the wait but
still stalls the monitor for the deadline, and a slow but healthy worker
would be killed. One lock held across the whole of pause and resume: a
resume would wait behind a suspend that can take seconds per worker, and
the Owner's newest command would not win. Keeping a gone connection's held
requests for a reconnect: the client has already failed them, so they
would run for nobody. Letting the worker time out partial uploads itself:
the buffer stays counted until then.

**Consequences.** A quick pause, resume, pause leaves reflopd paused, as
the Owner's last command says, and a resume that a newer pause overtook
does nothing but log. A stuck worker no longer delays other sessions; it
is still caught by the existing watchdog. The worker protocol gains
`UploadAbort`; the worker ships inside reflopd, so the two never differ in
version. The Guest protocol is unchanged.

## ADR-092: the SSH forced command carries the daemon's layout

**Context.** sshd runs a forced command in a clean environment, and
`reflopd serve --stdio` resolved its run directory from that environment.
At Level 1 the command had no `REFLOP_SYSTEM=1`, so it looked in the
`reflop` user's XDG directories instead of `/run/reflop` and never found
the bridge socket: SSH pipe mode at Level 1 did not work. At Level 0 the
same mismatch happens when sshd's session gets another `XDG_RUNTIME_DIR`
than the daemon (no pam_systemd, or a daemon started from a desktop
session). Separately, `sudo reflopd --system <command>` went on as root
when the `reflop` user did not exist.

**Decision.**

- `invite --via ssh` writes `REFLOP_SYSTEM=1` in front of the forced
  command at Level 1, and `--run-dir <dir>` after it at both levels, `<dir>`
  being the run directory of the inviting process's layout. Both are
  shell-quoted like the reflopd path.
- `serve --stdio --run-dir <dir>` uses `<dir>` while it holds the bridge
  socket. When it does not and the directory sshd's session resolves does,
  that one is used. `--run-dir` must be a clean absolute path and is
  refused without `--stdio`.
- As root, `reflopd --system` refuses every command except `install` and
  `uninstall` when the `reflop` user does not exist. `doctor` fails when
  it runs as root at either level.

**Alternatives.** Only adding `REFLOP_SYSTEM=1`: fixes Level 1, leaves the
Level 0 mismatch. A fixed run directory that does not depend on
`XDG_RUNTIME_DIR`: changes where every existing Level 0 daemon puts its
sockets, and a fixed path under `/tmp` is the predictable directory
another bug is about. Writing the run directory with no fallback: a line
goes stale when the Owner moves the daemon, for example to a systemd user
session, and only a new invite would fix it. Rewriting existing
authorized_keys lines on upgrade: reflopd would edit a file it only appends
to today, for a case a new invite covers.

**Consequences.** The run directory is not a Guest input: it comes from the
Owner's authorized_keys, and sshd ignores what the Guest asks to run
(invariant I7 holds). Lines written before this change keep working where
they did; Level 1 SSH Guests need a new invite. An Owner who runs `sudo
reflopd --system` before the system install gets an error instead of
root-owned state.

## ADR-093: libreflop treats sizes from the server as untrusted

**Context.** libreflop runs inside the Guest's own program, so a fault in
it crashes that program. Two values it took from the server were used
unchecked. `reflop::Session::fetch<T>` sized its vector as `n / sizeof(T)`
but passed `n` as the capacity, so a size that is not a whole number of
`T` let the second fetch write past the vector. The upload chunk size in
the server's limits was converted to `int` as it came: a value of 2^63 or
more turned negative and panicked the upload loop. Separately,
`reflop_graph_input` returns `node` -2 on error, and every call that takes
a `reflop_value` read any negative node as graph input 0.

**Decision.**

- `fetch<T>` throws when the reported size is not a multiple of
  `sizeof(T)`, passes the vector's byte size as the capacity, and throws
  when the fetch returns another size than the query did.
- The client uses the server's upload chunk size only within what reflopd's
  own config accepts, 4 KiB to half of the 64 MiB frame. Any other value
  falls back to the 4 MiB default.
- `node` -1 is a graph input and `node` >= 0 a node output; anything below
  -1 is an error value, refused by `reflop_arg_tensor`, `reflop_arg_tensors`
  and `reflop_graph_output`. `reflop.h` documents it.

**Alternatives.** Failing the connect on an out-of-range chunk size: safer
against a misconfigured server, but a correct client has no use for the
value beyond picking a chunk, and the default always works. Resizing the
vector when the second fetch returns fewer bytes: hides a server that
reports one size and sends another. Changing the error value to a
separate flag in `reflop_value`: breaks the C ABI for a check callers can
already make.

**Consequences.** A hostile or broken server can make a fetch or a graph
fail but can no longer corrupt the Guest's memory through these paths. A
caller that ignored a failed `reflop_graph_input` now gets an error at the
next call instead of a graph that silently uses input 0.

## ADR-094: a libreflop session serializes its calls, and control requests time out

**Context.** libreflop exchanges requests and responses synchronously on
one connection with one reader. Nothing stopped two threads from using a
session at once: they raced on the request id and the reader, so a reply
could reach the wrong caller or be skipped, leaving its caller waiting for
good. A graph builder had the same race. Separately, no read had a time
limit: a server that kept the connection open but stopped answering
blocked every call, `reflop_close` and the C++ `Session` destructor
included. The Python client already shares a session between threads and
bounds its control requests.

**Decision.**

- Each session has a lock held for a whole request/response exchange, and
  each graph builder has a lock held for every call on it. Threads may
  share either. `reflop.h` and `clib/README.md` say so.
- The handshake (Hello, Authenticate) and `reflop_free` wait at most 60
  seconds, OpenSession 300 seconds, and CloseSession 60 seconds, as in the
  Python client. On a timeout the connection is closed, which unblocks the
  read on TLS and SSH alike, and every later call on the session returns
  the timeout error. `reflop_close` closes the connection whether or not
  the server answered, and within 60 seconds even when another thread's
  call still holds the session; that call fails with "the session is
  closed".
- Register, execute, upload and fetch have no time limit.
- A read or write failure also breaks the session for good: the stream may
  have stopped mid-frame.

**Alternatives.** Documenting that a session is single-threaded: keeps the
code as it was, but the Python client shares sessions, so C and C++ users
would assume the same and get silent data swaps. Pipelining requests from
several threads on one connection: more parallelism, but it needs a reader
goroutine that routes replies by request id, and the server runs one
session's requests in order anyway; a session per thread gives real
parallelism. A liveness check on long calls (a Ping after 30 seconds of
silence, failing after about 120): would bound execute and fetch too, but
reflopd delays reading under the upload-bandwidth quota and on a stalled
host, which would cause false timeouts, and the Python client has no such
check. A read deadline only on TLS: leaves SSH, where the common hang is.

**Consequences.** Threads sharing a session no longer get each other's
results; they wait for each other instead. `reflop_close` returns within
about 60 seconds whatever the server does. A server that hangs during an
execute or a fetch still blocks that call until another thread calls
`reflop_close` on the session.

## ADR-095: worker validation gaps closed, and strided arguments some kernels cannot take

**Context.** A review of the worker's validation found gaps that failed
open or let a check see the wrong value:

- the validator names in `opset.yaml` were never checked against the
  registry, so a misspelled name meant no validator;
- static validators and prechecks run at V4, where a scalar graph input is
  only a placeholder, so `pdist` could get a negative or NaN `p`;
- `Scalar[]` arguments given as `floats` or `ints` skipped
  `max_list_length`;
- `native_dropout` refused `p` outside [0, 1] only on the CPU, while the
  CUDA kernel returns wrong values for it;
- `check_worker.py`, the CI gate for I1 and I2, missed equivalent forms of
  the calls it bans (import aliases, `from` imports, `getattr` by another
  name, `os.exec*` and `os.spawn*`, write flags to `os.open`);
- `safetensors.parse_header` let errors other than `SafetensorsError`
  escape on damaged headers;
- the graph fuzzer never generated the fused natives or view wrappers, so
  it could not find bugs that need a strided input.

Once the fuzzer generated views, it found that several kernels read some
tensor arguments as if they were contiguous. Given an expanded or sliced
view there, they paired the wrong elements and gave wrong results: the
indices of `adaptive_max_pool3d_backward` and `max_unpool3d`, the indices,
offsets and bag sizes of the `_embedding_bag` family, the mean and rstd of
`native_layer_norm_backward`, `_weight_norm_interface` and its backward,
`_ctc_loss_backward`'s `neg_log_likelihood` and `_fused_rms_norm_backward`'s
`rstd`. Separately, the meta kernels of `uniform` and of `native_dropout`
with `train=False` keep an expanded or sliced input's strides, while the
kernels return a contiguous output, so the executor refused the node.

**Decision.**

- `codegen/gen.py` and `validators.py` at import both refuse an opset that
  names an unknown validator, and `check_static`/`check_runtime` raise
  ERROR_INTERNAL for one rather than skipping it.
- A node with a scalar graph input runs its static validator (unless it is
  in `validators.SCALAR_FREE`, which reads no scalar's value) and its
  precheck again at E2, after binding, before any kernel
  (`meta.recheck_scalars`). A failure is ERROR_RUNTIME_CHECK.
- `floats` and `ints` lists obey `max_list_length`.
- `native_dropout` refuses `p` outside [0, 1] on both devices.
- `check_worker.py` resolves import aliases to qualified names and bans by
  name and prefix; `tests/security/static/test_check_worker.py` holds a
  case for each evasion.
- `parse_header` maps every parse error to `SafetensorsError`.
- The graph fuzzer generates natives and wraps a quarter of tensor
  arguments in a view.
- `execute.CONTIGUOUS` lists, per op, the arguments its kernels read as if
  contiguous; the worker passes those contiguous before the kernel.
  `tests/security/corpus/test_strided_inputs.py` runs every parity seed
  with each tensor argument as a slice view and as an expand view, and
  requires the same result as the contiguous call and the strides V4
  infers. A new op or a PyTorch upgrade that reads an argument this way
  fails there. V5 already charges a copy of every non-contiguous input.
- `outmeta.py` gives `uniform` and `native_dropout` the output layout of
  `empty_like(input)`, as their kernels do.

**Alternatives.** Making every non-contiguous input contiguous before
every kernel, with an allowlist of ops that take views safely: simpler to
reason about, but it copies on ops that do not need it and changes the
layout that ops such as `as_strided` and `new_empty_strided` depend on;
the per-op table plus a sweep over the whole opset finds the same set and
keeps the cost where it is needed. Running every validator again at E2:
simpler, but most read only tensor metadata, which V4 already saw.
Dropping scalar graph inputs from ops with value checks: would break
programs that pass a learning rate or a `p` as a tensor.

**Consequences.** A misspelled validator fails the build and the worker's
start. Programs that bind a bad scalar at execute time get
ERROR_RUNTIME_CHECK instead of a wrong result. The ops in
`execute.CONTIGUOUS` pay a copy for a strided argument. The stride sweep
takes about 9 seconds on CPU and CUDA together. The fused natives
already pass their arguments contiguous (ADR-079).

Amendment (`_scaled_mm`): the FP8 kernels on an L4 and an H100 read a
sliced `self` and a sliced or expanded `bias` as compact; the RTX 5070
refuses or handles the same views. `mat2` must stay column-major, which a
plain `CONTIGUOUS` entry would undo, so `_scaled_mm` has its own PRE
(`execute._scaled_mm_compact`): `self`, `bias` and the scales go
contiguous, and `mat2` gets a compact column-major copy when its leading
dimension is padded. The stride sweep builds the views of a seed's
column-major argument in its own layout, so a padded `mat2` reaches the
kernel there.

## ADR-096: worker start-up and runtime unpacking clean up after themselves

**Context.** A code sweep found five problems in how reflopd unpacks a
runtime and starts a worker, and one open question about the CUDA driver.

- The runtime unpacker checked each archive entry's path as text. An
  archive could create a symlink and then write a later entry through it,
  outside the runtime directory. Archives are hash-checked, so this needed
  a bad archive, but nothing in the unpacker itself stopped it.
- A temporary directory left read-only by a stopped install made every
  later install fail, and the error from removing it was ignored.
- `SpawnWithFilter` cleaned up by hand on each error path. Some paths
  missed the sockets, the config pipe or the started process.
- `minorForBus` matched a GPU's bus id to `/proc/driver/nvidia/gpus` by
  suffix, so a GPU in PCI domain 1 matched the domain-0 GPU at the same
  bus, device and function, and the worker got that GPU's device node.
- The start-up probe's worker has a fixed name, so its cgroup leaf does
  too. A leaf left by a reflopd that stopped mid-probe made `mkdir` fail
  and reflopd refuse to start.
- The driver's checkpoint API works between processes of one uid without
  ptrace (ADR-030). A compromised worker has libcuda, the control device
  and unrestricted `ioctl`, so it might lock other CUDA processes.

**Decision.**

- The unpacker opens the runtime directory as an `os.Root` and does every
  mkdir, create, symlink and remove through it. An entry whose parent path
  goes through a symlink is refused. A file entry replaces a symlink of
  the same name. The textual check on symlink targets stays.
- Install and worker update make a leftover temporary directory writable,
  remove it, and fail if they cannot.
- `SpawnWithFilter` wraps every descriptor in an `*os.File` as soon as it
  exists and closes it with `defer`. One deferred cleanup kills and reaps
  the process and removes its cgroup unless the worker was handed off.
- Bus ids are parsed as domain, bus, device and function in hex and
  compared as numbers. nvidia-smi writes an 8-digit domain and `/proc` a
  4-digit one, so text comparison cannot work.
- `NewWorker` removes an existing leaf whose `cgroup.procs` is empty and
  creates it again. A leaf with processes is an error and is left alone.
- On the CUDA question, measured on driver 595 with a sandboxed worker
  and a CUDA process of the same uid outside it:
  `cuCheckpointProcessLock` fails with CUresult 304 under Landlock alone,
  under the user namespace alone, and under both. It succeeds only with
  neither, which reflopd allows only with `--accept-weak-isolation` on a
  host without user namespaces. That mode already gives the worker every
  file of the Owner's account, so the threat model records it and nothing
  else changes. The isolation probes gain `cuda_lock:<pid>`, run against a
  CUDA process of the same uid whenever a GPU is present.

**Alternatives.** Refusing every symlink in a runtime archive: the Python
build has about a thousand of them. A PID namespace for workers, as the
sweep suggested: it needs a user namespace, and a user namespace already
blocks the call. Filtering the driver's checkpoint ioctl in seccomp: the
command sits inside the driver's own control structure, which seccomp
cannot read. A random suffix on the probe's name: it fixes only the probe,
and leaves stale leaves behind.

**Consequences.** A runtime archive cannot write outside its directory
however its entries are ordered. A failed spawn releases everything it
took. Hosts with several PCI domains give each worker its own GPU. A
stale probe leaf no longer blocks start-up. In weak isolation without
user namespaces, a worker can still stop the Owner's other CUDA programs.

## ADR-097: CUDA graphs read resident datasets in place and let go of rebound inputs

**Context.** ADR-076 says a CUDA graph reads datasets in place. It never
did. The check pass built a meta stand-in for every input a check reads
with `real.stride()`, a `DatasetTensor` has no strides, and the error
turned the program off for good ("its checks need device values"). Had
that passed, the capture would have left the dataset's slot empty, because
only `torch.Tensor` inputs were kept as read-in-place inputs. So no
training step that reads its batch from a dataset was ever recorded. Two
more gaps showed up while fixing it:

- A dataset too large for the device is gathered on the host into a
  pinned buffer and copied to the device. A graph would record the copy
  from that one buffer, and a replay would not refill it. Today the
  capture fails on the gather's device-to-host index copy, but only by
  accident.
- The graph cache drops a graph when an input it reads in place is freed
  or its dataset closes. It did not when the handle was rebound
  (`KIND_REBIND`, a written input's commit) or restored over from a
  snapshot. The graph kept the old tensor alive until its program ran
  again or was evicted.

**Decision.**

- The check pass builds a dataset input's stand-in from its shape and
  dtype and gives it the value range scanned when the dataset was opened.
  `dataset_gather` is the only op that reads a dataset (graph.py), and its
  check needs only the length.
- A dataset input bound to the same dataset tensor on every execute is
  read in place, like a frozen weight. A program is not recorded if a
  dataset input changes between executes (a graph has no buffer to copy a
  dataset into) or if the dataset is kept on the host
  (`DatasetTensor.resident()`): the rule is explicit, not a failed capture.
- `Handles.replace` returns the tensor it replaced. `Executor.finish` and
  snapshot restore pass every replaced tensor to `GraphCache.released`,
  which drops the graphs that read one in place. It returns at once when no
  graph holds an input in place.

**Alternatives.** Copying dataset rows into a graph-owned buffer on every
replay: that is the normal path's gather, which the graph exists to avoid.
Recording host-kept datasets with the gather left outside the graph: it
splits a graph in two (ADR-076 rejected splitting). Checking rebound
inputs on the next run only, as before: the memory stays held for as long
as the program does not run.

**Consequences.** In the worker, a 35-node program that reads its batch
from a resident dataset (16 matmul and ReLU layers of width 64, weights
held as handles), RTX 5070: 0.208 -> 0.116 ms per execute at batch 32,
0.208 -> 0.119 ms at 128, 0.187 -> 0.118 ms at 512. The check after a
commit costs 0.1 us when no graph holds an input in place, and 4.7 us
with 200 rebound tensors when one does. Results and checks are unchanged:
every replay still checks the batch indices against the dataset's length.
Tests: `tests/security/corpus/test_cuda_graphs.py` (a dataset program is
recorded and checked on every replay, closing the dataset drops it, a
host-kept dataset and a different dataset each time are never recorded,
a rebind drops the graph).

## ADR-098: one node per bidirectional LSTM/GRU layer, its directions overlapped in a CUDA graph

**Context.** Since ADR-077 each direction of a bidirectional layer is one
`reflop.lstm`/`reflop.gru` node, and the client records the concatenation
of the two outputs. ADR-078 runs the layers of a unidirectional stack side
by side while the worker captures a CUDA graph. A bidirectional layer got
no overlap: its two directions are independent, but they ran one after
the other (GH#107). A prototype of a whole training step in a CUDA graph,
with the worker's own loops, made steps 38-43 % shorter at batch 8 and
20-21 % at batch 128 with the directions on two streams, bit for bit the
same results.

**Decision.**

- Four ops (593-596): `reflop.lstm_bidir`, `reflop.gru_bidir` and their
  backwards, capability `rnn_sequence`, validator `rnn_bidir`. One node is
  one bidirectional layer: `hx` (and `cx`) are (2, B, H), the weights come
  in nn.Module order (forward direction, then reverse), the output is (T,
  B, 2H) with the directions side by side, and the cell states and gate
  workspace are (2, T, B, ...). Dropout between layers stays a recorded op.
- Each direction runs exactly as `reflop.lstm`/`gru` runs it, so the node
  gives the per-direction nodes' results and the concatenation bit for
  bit; the backward adds the two input gradients.
- As in ADR-078, the reverse direction runs on a side stream only while
  the execute is warmed up and captured as a CUDA graph; every other
  execute runs both directions on the current stream. A program with a
  bidirectional node gets one side stream. Overlap is used at every batch
  size: the user accepted the extra graph memory (2026-12-06), as for
  stacks.
- V5 counts the node as two layers that both read the input and run at the
  same time, plus the copies of each direction's slice of the output and
  its gradient and both partial input gradients.
- The client records one node per layer when the server offers all four
  ops. A server without them gets one node per direction, as before.

**Alternatives.** The worker finding independent forward and reverse nodes
in a program and running them side by side, with no new ops: an existing
0.6 client would gain from a daemon update alone, but V5 would need a rule
for nodes that run at the same time, and the pairing would rest on the
order autograd records the backwards in. Rejected by the user
(2026-12-06). One node for a whole bidirectional stack: the next layer
needs both directions' whole output, so there is no wavefront to gain, and
it adds dropout masks and per-layer state to a node for no speed. Overlap
only up to batch 32, where most of the gain is: the user chose overlap at
every size.

**Consequences.** Captured training steps of a bidirectional classifier
(T=64, input 32, hidden 128, through the client and the in-process CUDA
worker, RTX 5070, median of 3 x 20 steps), main against this change:
LSTM, one layer, batch 8/32/128: 1.245/1.647/2.275 -> 0.727/1.013/2.054 ms;
two layers 2.510/3.418/5.014 -> 1.491/2.300/4.604 ms. GRU, one layer
1.180/1.531/2.336 -> 0.692/1.066/2.007 ms; two layers 2.384/3.188/5.063 ->
1.396/2.255/4.409 ms. Graph memory held per kept graph: LSTM one layer
40/64/138 -> 94/120/264 MiB, two layers 44/100/202 -> 96/154/344; GRU one
layer 70/64/168 -> 94/134/278, two layers 72/98/234 -> 98/168/384 (the side
stream's cuBLAS workspace and pool). Eager steps, which run both
directions on one stream, are 2-7 % shorter (fewer nodes). The live suite
gains a bidirectional LSTM workload. Tests:
`tests/security/corpus/test_rnn_bidir.py`, `test_rnn_bidir_cuda.py` (the
overlap changes nothing but the streams, V5 covers the measured peak
overlapped, captured training bit for bit, 150 replays race nothing),
`tests/client/test_rnn.py` (bit for bit against the per-direction nodes,
fallback, dropout, double backward, capture), fuzz `rnn_bidir_case`,
parity seeds.

## ADR-099: reflop.fetch_async, an explicit read that does not wait

**Context.** Captured steps are pipelined, but every host read (`.item()`,
`.cpu()`, `print`) waits a full round trip, and most training loops log the
loss every step (GH#110). Measured with a throwaway reflopd behind a proxy
that adds 25 ms each way: a captured MLP at batch 8 took 52.92 ms per step
when it read the loss every step, 5.85 ms every 10th step and 0.46 ms
never. The number of requests in flight is not the limit: about 775 were
pending at once, and the client is paced by the server.

**Decision.** A client-only API, `reflop.fetch_async(t)`, chosen by the user
(2026-12-06). It flushes the pending work as a read does, and sends a Fetch
for `t` at once: a value still being computed is stored under a temporary
handle in that execute (never returned inline, which would need the
execute's answer first), and the temporary handle is freed after the fetch
on the same connection. It returns an `AsyncRead`: `.result()` waits and
returns the CPU tensor `t.cpu()` would have returned at that point, and
`.done()` says whether it has arrived. Answers come in order, so when the
fetch's answer arrives every earlier request has been answered: the handle
records the session's pending error at that moment, and `.result()` raises
it (once for the session) instead of returning data that may be stale, as
ADR-033 requires of every read. A failure of a request sent after the read
is left for the next read. `.item()` and `.cpu()` keep PyTorch's blocking
behaviour. Tensors that are not on reFLOP come back as they are.

**Alternatives.** `t.to("cpu", non_blocking=True)` filled in later, as CUDA
does: no new API, but reading the tensor before a synchronize gives zeros or
half-written values with no error. Rejected by the user. Both: more surface
for the same gain. Several pending reads in one Fetch: the reads are already
pipelined, so batching them saves little. Several replays per request (the
issue's third idea): not needed while reads no longer wait.

**Consequences.** Same proxy, logging the loss every step with `fetch_async`
and taking each value once it has arrived: MLP b8 52.91 -> 0.58 ms per step
(0.39 without reading), LSTM b128 55.06 -> 2.90 ms (2.52). Over loopback it
costs about what reading every 10th step costs (MLP 0.24 against 0.20 ms
without reading): each read is one more request. No protocol or server
change. Tests: `tests/e2e/test_fetch_async.py` (returns before the answer,
values equal blocking reads, every kind of value, earlier and later
failures, temporary handles freed), in-process with delayed answers and
against a running reflopd.

## ADR-100: a cheaper eager recording path in the client

**Context.** Eager steps are bound by recording on the client (GH#109): in the
0.6.0 live run they kept a median 10.9 % of native throughput against 56.9 %
captured. A profile of eager training steps (in-process CPU worker, the live
suite's workloads) put about a third of the client's time in
`torch.utils._pytree`, which walked each op's arguments and outputs about
five times. Most of the rest was reading the C++ schema on every op
(argument defaults, alias info, tags), parsing each opset entry's argument
types, imports inside per-op functions, and running a meta kernel for every
step of a view chain each time the view was read or written. An earlier
attempt, a second cache for view metas (PR #50), saved 6–7 % and was
closed: its hits did more work, not less.

**Decision.** Only the client changes, and every change gives exactly what
the code it replaces gave:

- `reflop/_tree.py` flattens and maps plain tuples, lists and dicts itself, in
  pytree's order, and hands every other pytree node (`torch.Size`,
  namedtuples, structseqs, `OrderedDict`, registered types) to pytree.
- `normalize`, the argument encoder and the dispatcher read each overload's
  schema once: arguments and defaults (a fresh copy of a default list for
  every call), argument types, and the op's kind (view, in-place view,
  mutating, functional). `_SPECIALS` is still looked up on every op.
- A view carries the output metas of every step of its chain
  (`_rf_vmeta`), computed when the view is made. `value_of` and `write` use
  them and run no meta kernel. They hold only for the chain tuple and the
  storage meta object they were made with (checked by identity), so any
  code that gives a tensor another chain, or its storage another meta
  (`_upload_target`), falls back to running the meta kernels; so does a
  replay past a prefix that `reflop.capture` seeded with a contiguous copy.
- The meta cache key takes the common argument types by exact type; the
  key is the same.
- A trace node keeps only its name and encoded arguments, and the session
  scan of `__torch_dispatch__` tells auto placement whether any client
  tensor is present, so it does not walk the arguments again.

**Alternatives.** A cache for view metas (PR #50, and again here): a hit
costs about what the meta kernel does (1.3–2.2 µs), so it saves under 1 µs
per view; not built. A native extension that builds and encodes the graph:
of about 10 µs per recorded op, 2.5 µs is PyTorch's own dispatch to Python,
which it cannot remove, and it would cut at most about 20 % more, for
platform wheels, coupling to PyTorch's ABI and native builds that
`verify-release.sh` must reproduce byte for byte. The user chose to stop at
pure Python (2026-12-06). Freezing the garbage collector: a full collection
walks every object in the Guest's process and cost an eager GPT step about
a third of its recording time; `gc.freeze()` after setup removes it (GPT
b8: 13.5 → 9.6 ms), but it changes collection for the whole program and
objects that exist at the freeze are never collected. The user chose a tip
in the Guest guide over doing it in `reflop.device()` (2026-12-06).

**Consequences.** Client recording time per eager training step, main
`f4a6a19` against this change (`tests/perf/bench_eager_recording.py`,
in-process CPU worker, median of 7 × 30 steps, two alternating rounds):
MLP b8 1.94–2.03 → 0.94–1.07 ms, MLP b128 1.91–2.08 → 0.94–0.95,
attention b32 13.97–14.27 → 5.43–5.54, GPT b8 23.43–23.81 → 12.95–13.33,
CNN b32 3.69–3.76 → 1.90–1.96, ResNet-18 b8 14.80–14.85 → 7.93–7.99,
LoRA b32 4.20–4.25 → 1.88–1.94: 45–61 % less. Recorded graphs, values and
errors are unchanged. Tests: `tests/client/test_eager_recording.py`
(pytree parity on every node kind, schema reads and op kinds for every
opset overload, carried metas equal to recomputed ones for 20 view chains,
writes through them, and every case where they must not be used).


## ADR-101: Usage follows the identity, and reflopd shows alice@gpu0

**Context.** `reflopd unpair` and `reflopd users delete` deleted an identity,
its datasets, snapshots and quotas, but its usage stayed in `usage.json`
and in `reflopd usage` for ever. The ledger was keyed by identity name, so a
new Guest invited with a freed name inherited the old Guest's totals, and
`reflop usage` showed them to the new Guest. Separately, an identity paired
with a GPU is named `alice@<gpu-uuid>` (ADR-047), which `reflopd usage`,
`status`, `top`, `audit` and every message printed in full
(`alice@gpu-1a2b3c4d-…`); on a machine with one to eight GPUs the index says
which card it is.

**Decision.** (The Owner chose this on 2026-12-06.)

- The usage ledger is keyed by identity id (ledger version 2); each entry
  keeps the identity's stored name for display. The daemon drops the usage
  of every identity that no longer exists when it opens the ledger and
  whenever the Owner's commands make it reload, saves the ledger at once,
  and ignores usage booked afterwards for a dropped id (a connection that
  closes late). `users delete` and `unpair` tell a running daemon to reload,
  or edit the file of a stopped one. `reflopd usage`, with or without
  `--since`, lists only identities that exist. A read error of
  `identities.json` drops nothing (`auth.Store.All`).
- The audit log is not changed: `reflopd audit` keeps showing a deleted
  Guest's records until retention removes them. Audit-derived usage counts
  by the id each record carries, so a re-invited name does not pick up its
  predecessor's records.
- A version 1 ledger moves to ids when a daemon opens it. A name no identity
  holds is dropped. A name whose first use is older than the identity now
  holding it was used by a deleted Guest too; the two cannot be split, so
  the new identity gets what the audit log has for its id.
- reflopd shows a GPU identity as `alice@gpu<N>`, N being the card's physical
  index now (from the daemon, or from nvidia-smi when it is stopped):
  `users` (GPU column), `usage`, `status`, `top`, `audit`, `quota show` and
  the messages of `revoke`, `unpair`, `users delete`, `quota` and the daemon
  log. Wherever a name is taken, `alice@gpu0` means `alice --gpu 0`
  (`revoke`, `unpair`, `users delete`, `quota`, `usage`, `audit --name`,
  `kill`), and `--gpu` takes `gpu0` as well as `0`. `audit --name alice`
  covers every GPU, as `usage alice` does (ADR-062).

**Alternatives.** Rename stored identities to `alice@gpu0`: the name binds
state (quotas, audit records, the Guest's own copy) and an index can change
when cards are added or removed, so the name would point at the wrong card,
the problem ADR-047 avoided. Add a `--purge` flag that also rewrites the
audit log: the log is the Owner's record of what Guests did, and an
append-only log that the Owner's own tools rewrite is a worse record; the
Owner chose to keep it. A separate `reflopd usage forget` command: deleting
a Guest would still leave its usage behind unless the Owner remembered it.
Keep the name key and only filter the display: a re-invited name would
still inherit the old totals.

**Consequences.** `reflopd usage --json` keys identities by id; each entry
has `name` (the stored name). The live suite's helpers read it so. The
Guest's protocol is unchanged: `AuthResult` and `UsageReport` still carry the
stored name, and Guests see no physical index. An older reflopd reads a
version 2 ledger's ids as names, so after a downgrade `reflopd usage` shows
ids until `usage.json` is removed. Indexes in names change if cards are reordered; the UUID binding
does not. Tests: `TestLedgerForgetsDeletedIdentities`,
`TestForgetFileAndOpenDropDeleted`, `TestLedgerMigratesVersion1`,
`TestReloadForgetsDeletedIdentityUsage`,
`TestDeletedGuestLeavesUsageButNotTheAuditLog`, `TestShortName`,
`TestAllReportsReadErrors`, `TestKillTargetsAGuestOnEveryGPU`.

## ADR-102: `reflopd kill` names a Guest before a session, and settings.json is locked

**Context.** The 2026-12-03 code sweep found four Owner-command bugs.
`reflopd kill a` ended Guest `a`'s sessions and also every session whose id
starts with `a`, about one in sixteen of everyone else's; `reflopd revoke`
sent the same kill. `quota set`, `quota clear`, `rails set`, `yield`,
`checkpoints` and `users delete` each read `settings.json`, changed it and
renamed a new copy into place unlocked, so two at once lost one change and
both printed success. `Validate` checked only `max_sessions` among quota
values: a hand-written `execute_wall_ms` above about 9.2e12 overflowed the
watchdog's `time.Duration`, which then killed every execute of that Guest,
and a `[session] ttl` of 0 expired every detached session.

**Decision.**

- A kill target that names a paired identity (revoked ones too) or a
  running session's identity, by Guest name, as shown (`alice@gpu0`,
  ADR-101) or as stored, matches names only. Any other target is a session
  id prefix of at least 8 characters, what `reflopd status` prints; a
  shorter hex target is refused with that reason. `reflopd revoke` sends a
  names-only kill.
- `config.UpdateSettings` holds an exclusive `flock` on
  `settings.json.lock` around the read, the change and the write; every
  Owner command that writes `settings.json` uses it. The daemon only reads
  the file, which is replaced atomically, so it takes no lock.
- `Validate` applies the CLI's bounds to the config file
  (`max_sessions` ≤ 2^16, `execute_wall_ms` ≤ 2^40, `execute_flops` ≤ 2^62,
  shared as constants), and `session.ttl` and `yield.interval` must be
  positive. `invite --expires` must be positive.

**Alternatives.** A separate `kill --session` flag: names would still have
to win for bare targets, and scripts already pass 8-character prefixes,
which keep working. Requiring `session.ttl` of at least a minute and at
most 30 days (the sweep's proposal): short and long TTLs work as written,
and refusing them would stop an existing daemon from starting after an
update; only values that break are refused. Locking in the daemon too: it
never writes the file.

**Consequences.** A session id prefix shorter than 8 characters no longer
works with `reflopd kill`. A `reflopd.toml` with an out-of-range value now
stops reflopd from starting or reloading, with the key named; those values
did not work before either. Tests: `TestKillTargetsAGuestOnEveryGPU`,
`TestUpdateSettingsKeepsConcurrentChanges` (fails with the lock removed),
`TestConfigFileValuesAreRangeChecked`, `TestInviteRefusesNonPositiveExpiry`,
`TestDeleteIdentityKeepsDataWhenTheIdentityStays`,
`TestShortFieldsDoNotPanic`, `TestUsageDetailCoversEveryIdentity`,
`TestQuoteArgsEscapesSystemdExpansions`, `TestUserUnitPinsTheLayout`,
`TestSafetensorsEmptyTensorAtAnOffset` and the safetensors gap cases.

## ADR-103: The client checks the values a server sends back

**Context.** Fetch streams were bounded since SEC_SWEEP M3: each chunk must
match the size its metadata declares and the total is capped. A read
answered inline by an execute (`.cpu()`, `.item()` on a pending result) had
none of those checks (2026-12-03 sweep G-4). A server that sent a shape with
no data made the client run `torch.empty(shape)`: the server chose the size
of a Guest allocation (4 GiB from one small frame) and the Guest got
uninitialized memory back as the result, which a later upload would send to
the server. Too few entries, an unknown dtype or a wrong data length raised
IndexError, KeyError or a torch error. `reflop.load` and `reflop.resume`
paired the server's tensor list with names through `zip()` (sweep H-15),
which dropped names silently when the lists differed, and leaked the
handles restored for them.

**Decision.**

- `connection.server_meta` reads every TensorMeta from a server: a known
  dtype, no negative dimension, at most 64 of them, else ReflopError.
  Fetch streams, inline returns, snapshot descriptions and recovered
  sessions all use it.
- A tensor is built only from exactly the bytes its meta declares; an empty
  result is allowed only for a tensor with no elements.
- An execute must return as many tensors as it asked for inline.
- Every read, inline or fetched (`fetch_async` too), must have the dtype and
  shape the client recorded for it. (The Owner chose this on 2026-12-06.)
  The worker already refuses a kernel output that differs from its
  validated meta, and the client computes metas with the same generated
  rules (`outmeta.py`), so a server in good order never fails this check.
  The message suggests updating reflopd.
- `reflop.load` and `reflop.resume` refuse a description whose tensor list
  does not match its names (or repeats a name) instead of truncating it.

**Alternatives.** Check only the byte counts and return a well-formed
tensor of another dtype or shape as the server sent it: a client paired
with a reflopd older than an outmeta fix (GH#105's bool `pow` before 0.6.3)
keeps running, but with a value of another type than the program computed,
without notice. Count inline bytes against `max_response_bytes`: each one
now has the size the client planned within its frame budget, so the frame
cap already bounds them.

**Consequences.** A program that worked against an older reflopd only
because an operation came back with another dtype now stops with a
ReflopError naming both types; updating reflopd fixes it. Tests:
`tests/security/corpus/test_server_replies.py` (17 of its 19 cases fail on
the client before this change; the 2 that pass check honest replies).

## ADR-104: Durable atomic writes, and authorized_keys written where it points

**Context.** The 2026-12-03 code sweep found four places where a file was
written less safely than its callers assumed. `config.WriteFileAtomic`
synced the data and renamed it into place, but never synced the directory:
after a power loss the rename could be lost, and a `reflopd revoke` that
printed success could come back with the Guest active again. `selfupdate`
did not sync the new reflopd before replacing the old one. `sshpipe` wrote
`authorized_keys` with a rename, which replaced a symlinked file (a common
dotfiles setup) with a new 0600 file: a later revoke then left the Guest's
line in the real file, which sshd may still read. The client opened its key
file with `O_CREAT|O_TRUNC`, so a leftover readable file kept its mode with
the private key in it, and resume files went through a predictable
`<name>.tmp-<pid>` that was opened following links.

**Decision.**

- `WriteFileAtomic` syncs the directory after the rename (`config.SyncDir`;
  a filesystem that answers EINVAL needs no sync). `selfupdate.Install`
  syncs the binary before the rename and the directory after it.
- `sshpipe.Append` and `RemoveIdentity` resolve a symlinked
  `authorized_keys` and rewrite the file it points to, atomically and with
  that file's mode; a new file is 0600, and a link to nothing is refused.
- The client writes its private key, the resume manifest and resume
  checkpoint files into a new file from `mkstemp` (O_EXCL, 0600), syncs it
  and renames it over the old one. Generation numbers in resume file names
  are ASCII digits only.

**Alternatives.** Refuse a symlinked `authorized_keys`: safe, but it breaks
SSH pairing for Owners who keep their dotfiles in a repository, and sshd
itself follows the link. `fchmod` the existing key file instead of
replacing it: a crash mid-write would leave a truncated key, which the new
file avoids.

**Consequences.** Each atomic write costs one more fsync; none is on a
per-request path (uploads write a record once, at their start). Tests:
`TestAuthorizedKeysThroughASymlinkKeepsLinkAndMode`,
`tests/security/corpus/test_local_files.py` (three of its four cases fail
before this change; the fourth adds the missing test that a readable key
file is refused).

## ADR-105: Text that Guests or servers shape is cleaned before a terminal or a file shows it

**Context.** Invariant I9 has the client strip control sequences from
server strings, but the 2026-12-03 code sweep found gaps: `reflop test`
printed the server's device name and `reflop data push` its tensor names as
sent (H-8); `reflop init` put server strings between quotes in
`.reflop.toml`, so a name with `"]` and a newline added keys to a file
called safe to commit (H-9); the Python `sanitize` kept several Unicode
bidirectional controls and libreflop's kept all of them (H-13). On the
Owner's side, `reflopd audit`, `status` and `top` printed fields with `%v`,
and some fields hold text that Guest requests shaped, such as a worker's
error message (B-9).

**Decision.**

- One set of bidirectional controls is stripped everywhere: U+061C,
  U+200E-200F, U+202A-202E and U+2066-2069 (Python `sanitize`, libreflop's
  `sanitize`, reflopd's `clean`).
- reflopd's `clean` also drops C0 and C1 controls and DEL, and turns tabs and
  line breaks into spaces. `audit` cleans each printed record, `status` and
  `top` every string from the daemon. Without ESC no escape sequence can
  start, so the rest of a sequence is shown as plain text.
- The client sanitizes the device name in `reflop test`'s header and the
  tensor names in `reflop data push`.
- `reflop init` writes every string as a TOML basic string, escaping `"`,
  `\` and control characters.

**Alternatives.** Print audit fields with `%q`: safe, but every message
would gain quotes and escapes the Owner has to read through. Strip only the
characters known to be used in attacks (ESC, BEL): line breaks and bidi
controls still let a record pass for two or reorder what is shown.

**Consequences.** A worker error message with a newline shows as one line in
`reflopd audit`. Tests: `TestOwnerOutputDropsControlAndBidiCharacters`,
`TestSanitizeDropsBidiControls` (libreflop),
`tests/security/corpus/test_untrusted_text.py` (11 of its 17 cases fail
before this change; the other 6 check bidi controls the client already
stripped).

## ADR-106: Latency and overhead studies run on the Owner alone, with a delay proxy

**Context.** The live suite (ADR-063) measures one network at a time: the
link between the Guest and the Owner on the day of the run. Its reports could
not say how throughput changes with the round trip, or which layer (network,
reflopd, the client, the worker) a step's extra time comes from, because the
Guest's machine, the network and the release all changed between runs.

**Decision.** Two studies sit next to the live suite, outside CI:

- `benchmark/per-latency/` trains the live suite's 11 workloads at round trips
  of 0 to 100 ms, eager and captured, with the loss read every step, every 20
  and every 100 steps.
- `benchmark/overhead-breakdown/` times five setups at one round trip, each
  adding one layer: native PyTorch; the worker alone, fed a recorded session
  in-process; the client talking straight to a worker process; the same
  through reflopd; and through the network. The differences add up to the
  whole loss. Hooked runs split the client's and the worker's parts; they are
  used only for shares, and worker time that runs while the GPU is busy is
  not counted as loss.

Both start a throwaway reflopd from the checkout on a free loopback port, with
its own home and client home, and refuse to start while another process uses
the GPU. A user-space TCP proxy adds the round trip: it delays each chunk by
half the round trip in each direction and keeps requests in flight
overlapping. The worker started without reflopd and the replay use only the
worker package and benchmark code; nothing in `client/` or `server/` changed
for them.

**Alternatives.** `tc netem` would also model bandwidth, loss and TCP's
behaviour on a long link, but it needs root, and Ubuntu 24.04 does not let an
unprivileged user namespace get around that. Measuring over real networks
mixes the round trip with everything else that differs between them. A
profiler alone (CPU time per process) overstates layers that overlap: the
client, reflopd and the worker run at the same time, so only time on the
critical path is loss.

**Consequences.** The proxy models latency only, and the Guest shares the
CPU with reflopd and the worker. Results with private details removed are
committed under each study's `data/`; raw output stays in the gitignored
`results/`. The README's chart now comes from the per-latency study.

## ADR-107: reflopd's own directories, sockets and sandbox fail closed

**Context.** The 2026-12-03 code sweep found gaps in how reflopd treats its
own directories, sockets and sandbox. When the run directory
path is too long for a Unix socket and `XDG_RUNTIME_DIR` is unset, reflopd
uses `/tmp/reflop-<hash of the home path>`, a name another local user can
predict. `paths.Ensure` accepted that directory even when someone else
owned it, ignoring the `EPERM` from `chmod`; its owner could then replace
`control.sock` and `bridge.sock` or point `reflopd.pid` somewhere else.
Only the daemon checked who was on the other end of a socket (SO_PEERCRED);
`reflopd status` and SSH pipe mode did not check the daemon (B-2). Smaller
gaps in the same area (C-10): if Landlock confined the re-exec thread and
the seccomp step then failed, reflopd went on with one confined thread and
the rest unconfined; the daemon's seccomp denylist allowed `unshare`,
`chroot` and `process_madvise`; a worker could print a sandbox report line
after start-up and replace what reflopd recorded about its sandbox; one
stderr line over 1 MiB stopped the reader; the worker's boot string passed
its directory as a Go `%q` string, which is not a Python literal for every
path; and a runtime download had no timeout at all.

**Decision.**

- `Ensure` checks every directory it creates or finds: it must be a
  directory owned by the effective uid, and a symlink is followed only when
  it belongs to that uid too. Anything else stops reflopd with a message
  that names the directory and suggests `XDG_RUNTIME_DIR` or a shorter
  `REFLOP_HOME`. `chmod` errors are no longer ignored.
- `ControlClient` and `bridgeStdio` read SO_PEERCRED from the daemon's side
  and refuse a process that runs as neither this uid nor root.
- The pid file is written through `WriteFileAtomic` (temp file and rename),
  so it never follows a link at its path.
- `ReexecSandboxed` wraps an error that comes after Landlock or seccomp
  already applied in `ErrPartlySandboxed`, and `reflopd serve` stops on it.
  An error before either applied still only warns, as before, so hosts
  without Landlock keep starting (Guest sessions are refused there anyway,
  ADR-082).
- The daemon's denylist adds `unshare`, `chroot` and `process_madvise`.
  Workers get their namespaces from `clone(2)`, so nothing reflopd runs
  needs them.
- Only the first sandbox report on a worker's stderr counts. The helper
  writes it before it executes Python on every path, so a later one can
  only come from the worker; it is logged as output.
- Stderr lines over 1 MiB are cut, marked `[line cut]`, and reading goes on.
- The boot string passes the worker directory as hex and decodes it with
  `os.fsdecode`, so every byte reaches `sys.path` unchanged.
- A runtime download attempt that receives nothing (no response, or no
  body bytes) for 60 seconds ends, and `fetch` retries it. There is still no
  limit on the whole download, which is gigabytes on a slow link.

**Alternatives.** A random `/tmp` directory recorded in the state
directory would also stop another user from blocking the predictable name,
but every client would have to read that record first, and SSH pipe mode
already records the run directory in `authorized_keys` (ADR-092). Refusing
the directory closes the hijack; another user can still keep reflopd from
starting in that rare setup, and the message tells the Owner how to avoid
the fallback. Refusing symlinks outright would break Owners who link
`~/.local/share/reflop` to a larger disk. An overall download timeout would
fail slow but working links.

**Consequences.** A reflopd whose directories belong to another account,
for example left behind by an earlier root run, now refuses to start and
says which directory to fix. Tests: `TestCheckOwnedRefusesAnotherUsersDir`,
`TestEnsureRefusesARootOwnedRunDir`, `TestClientsRefuseADaemonOfAnotherUser`,
`TestDaemonFilterDeniesNamespaceSyscalls`,
`TestReexecSandboxedReportsAPartialSandbox`,
`TestReadStderrKeepsTheFirstReportAndLongLines`,
`TestBootCodeKeepsTheWorkerDirExact`, `TestFetchOnceEndsAStalledDownload`.

## ADR-108: Generic PyTorch device APIs on reFLOP: what works, and what refuses clearly

**Context.** Running real libraries on a reFLOP device (the network-latency
census, 2026-12-07) hit four gaps. Once reFLOP is PyTorch's current
accelerator, `torch.accelerator.empty_cache()`, `synchronize()` and the
memory statistics reach C++ allocator and stream hooks that a Python
backend cannot register, and fail with an internal assert; accelerate's
`free_memory()`, which `Trainer.train()` calls, is one caller.
`torch.Generator(device=<reflop device>)` fails with a message about
`PrivateUse1HooksInterface`: in PyTorch 2.15 the Python hooks
(`torch._C._acc.register_python_privateuseone_hook`) cover only
`is_available`, `has_primary_context` and `is_built`, so no Python backend
can provide a device generator (checked on 2.15.0). Views inside
`torch.inference_mode()` failed, and `torch.cat` onto a legacy empty tensor
was refused by V3, which broke Hugging Face's KV cache. On CUDA,
`_foreach_pow` with a float base and integer exponents returned the integer
dtype on its fast path, unlike the CPU, the meta kernel and `torch.pow`, so
the worker refused its own output.

**Decision.**

- `reflop/_torch_compat.py`, installed when the device registers, wraps
  `torch.accelerator` (and `torch.accelerator.memory`). While reFLOP is the
  current accelerator: `empty_cache()` and the `reset_` functions do
  nothing; `synchronize()` waits like `reflop.synchronize()`; the memory
  statistics raise a `ReflopError` that says the memory is on the server and
  points to `reflop.usage()`. Otherwise PyTorch's function runs.
- `torch.Generator` becomes a thin subclass whose constructor refuses the
  reFLOP device with `DeviceGeneratorError` (a `ReflopError` and a
  `NotImplementedError`, as PyTorch raised before) and returns an ordinary
  `torch._C.Generator` for every other device. Its metaclass keeps
  `isinstance` and `issubclass` true for generators PyTorch makes itself.
- A view of a normal tensor made inside `inference_mode` is built with
  inference mode off, as PyTorch does for its own views.
- V3 takes `cat`'s rank from the first input that is not a legacy empty
  tensor, as PyTorch's `cat` does; with only such inputs it still refuses a
  dim beyond rank 1.
- The worker runs `_foreach_pow.ScalarAndTensor` with a float base and an
  integer exponent as one `pow` per tensor (`execute.KERNELS`), which gives
  the dtype V4 validated; every other call keeps the fused kernel.

**Alternatives.** Device generators: a CPU generator handed out for the
reFLOP device, with seeded draws made on the client and uploaded, would let
timm's `ModelEmaV3` run, at the cost of upload bandwidth; server-side
generator state would need protocol, checkpoint and `reflop.seed` changes.
The user chose the clear error for now (2026-12-08). Memory statistics:
returning 0 would never break a caller but would report wrong numbers, and
real numbers need a new server request; the user chose the error.
`_foreach_pow`: copying CUDA's integer result would make CPU and CUDA
sessions disagree, and refusing the case would break code that works on the
CPU.

**Consequences.** `torch.Generator` is not `torch._C.Generator` after
`import reflop`: `type(g) is torch.Generator` is false for any generator,
and a class that subclasses `torch.Generator` gets the wrapper's
constructor. TorchScript and `torch.compile` still accept generators (both
checked). Tests: `tests/client/test_torch_compat.py`,
`tests/conformance/test_ops.py` (`test_cat_grows_from_a_legacy_empty_tensor`,
`test_views_inside_inference_mode`, `test_foreach_pow_scalar_base_matches_cpu`),
`tests/security/corpus/test_corpus.py`
(`test_cat_takes_its_rank_from_inputs_that_are_not_legacy_empty`).

## ADR-109: The client resumes a session after an idle drop; `reflop init` feeds placement; the shim chains

**Context.** The server keeps a dropped session for `[session] ttl` and
accepts `OpenSession.resume_session_id`, and the Guest guide said the client
reconnects. It never did: `Connection.request` and `upload` raised "connection
is closed" before `_send` could reach `_reconnect`, so any drop, even with
nothing in flight, lost the session for the program. Around that unreachable
code, the keepalive thread ended at the first drop, nothing ordered two
threads reconnecting, and a request racing `close()` could reopen the
connection (sweep G-5). Separately, `reflop init` wrote the round-trip time
and local speed to `.reflop.toml` and the docs said placement used them, but
nothing read the file (H-12); and `reflop run`'s `sitecustomize` hid the one
the interpreter would have loaded, and complained in every Python without
reflop that the program started (H-11).

**Decision.**

- A request on a dropped connection calls `_ensure_open`. It resumes the same
  session when the drop came with nothing in flight but keepalive pings, once
  per drop, under one lock that re-checks the state; otherwise it raises
  `SessionLostError`. A failed request means the program has not seen what
  the session did, so that session is never resumed.
- One keepalive thread pings every 30 seconds for the connection's life,
  skips a dropped connection (the program's next request reconnects) and
  ends when `close()` sets it to stop. `close()` marks the connection
  finished first, so nothing reconnects after it.
- `auto` placement reads `.reflop.toml` from the working directory once and
  uses its `local_flops` and `rtt_ms` for sessions on the pairing the file
  names; values that are not finite, or not above zero (local speed) or at
  least zero (round trip), are ignored.
- The shim runs the next `sitecustomize` on `sys.path` before its own, and
  says nothing when reflop is not installed in that interpreter unless
  `REFLOP_DEBUG` is set.
- `reflop run` exits 127 for a command that does not exist and 126 for one it
  cannot execute; the speed test names the pairing its session used.

**Alternatives.** Keeping "a drop loses the session" and deleting the dead
code: simpler, but an idle network blip would throw away all server state
although the server kept it. Resuming after a drop with requests in flight:
the client has already failed those requests, so the program would go on
from a state it never saw. Reading `.reflop.toml` for every pairing: its
round-trip time belongs to the server it measured. The user chose
reconnecting and using the measurements (2026-12-08).

**Consequences.** A resumed session keeps its tensors, and the program sees
no error. A session whose drop had a request in flight still needs
`reflop.recover()` or `reflop.resume`. A stale `.reflop.toml` can bias
`auto` placement until `reflop init` runs again; Python 3.10 has no
`tomllib`, so the defaults always apply there. Tests:
`tests/client/test_reconnect.py`, `tests/client/test_placement_measurements.py`,
`test_shim.py` (`test_shim_runs_the_sitecustomize_it_hides_and_is_quiet_without_reflop`,
`test_a_failing_hidden_sitecustomize_is_reported_not_fatal`), `test_run.py`
(`test_a_command_that_cannot_start_exits_like_a_shell`), `test_reflop_test.py`
(`test_header_names_the_pairing_the_session_used`).

## ADR-110: Release key rotation, downloads that stay on TLS, and a runtime lock without index confusion

**Context.** The 2026-12-03 code sweep found four gaps around releases and
installs. During a key rotation `RELEASE_SIGNERS` in `install.sh` must list
two keys, one per line; `install.sh` handled that, but `sign-release.sh`
and `pypi.yml` read the value with a one-line `sed` that found nothing, so
the documented rotation could not be completed, and `TestReleaseKeysInSync`
did not cover the key that README.md tells people to trust (D-4).
Downloads could follow a redirect to plain http in `reflop update` (urllib),
`reflopd update` and runtime installs (Go's default policy), and in
`install.sh` when only Wget is present (D-9). `install.sh -h` printed nothing
when piped to `sh`, and `REFLOP_PYTHON` was ignored whenever uv was present
(D-10). `codegen/lock_runtime.py` resolved with
`--index-strategy unsafe-best-match` over the PyTorch index and PyPI, the
pattern behind the 2022 torchtriton incident, and pinned the newest
python-build-standalone release without checking its provenance (D-11).

**Decision.**

- `sign-release.sh` and `pypi.yml` read `RELEASE_SIGNERS` with one awk
  program that prints a line per key. `TestReleaseSignersExtraction` runs it
  on install.sh and on a two-key file, and checks both files use it;
  `TestReleaseKeysInSync` also covers README.md. `pypi.yml` keeps the
  program inline because it checks out the release's own tag, where a new
  helper file would not exist.
- reflopd's downloads use `download.CheckRedirect`, and the Python updater a
  redirect handler: a redirect may go to https, or to http on this machine
  (a local test mirror), and nothing else. `install.sh` passes
  `--https-enforce=hard` to Wget2; GNU Wget 1.x has no such option for one
  file, so there the signature and SHA-256 checks are what hold, as they do
  everywhere.
- `install.sh` prints its help from a heredoc. `REFLOP_PYTHON` names a
  Python: a virtual environment's gets the client in that environment, any
  other makes the private venv, and an explicit one is never replaced by a
  uv tool. The message names the environment it used. The decision is the
  function `client_target`, tested with `REFLOP_INSTALL_TEST=1`.
- `lock_runtime.py` resolves a generated `pyproject.toml` in which torch
  comes from its PyTorch index, marked `explicit`, and every other package
  from PyPI only; each wheel file is taken from the index its name resolved
  from. It downloads each CPython build, checks its SHA-256 against
  SHA256SUMS and runs `gh attestation verify` against the project's
  repository, and prints the changed pins against the previous lock.

**Alternatives.** `--index-strategy first-index` with PyPI as the default
index resolved torch from PyPI (CUDA 13 wheels for the CPU and cu126
variants); with the PyTorch index first, it pinned the older copies the
PyTorch index mirrors (setuptools 78.1.0, which has a known CVE, instead of
84.2.1). The explicit index resolved exactly the pins `unsafe-best-match`
gives today, for all three variants (checked 2026-12-08). Taking nvidia-*
wheels from PyPI instead of the PyTorch index's links to pypi.nvidia.com:
the twelve files compared had the same SHA-256. A helper script for the
key extraction: `pypi.yml` would not find it when it backfills an older tag.

**Consequences.** Regenerating the lock needs the gh CLI (or
`REFLOP_LOCK_SKIP_ATTESTATION=1`, which warns) and downloads both CPython
builds. The next regeneration changes the URLs of the nvidia-* files to
files.pythonhosted.org, with the same bytes. GNU Wget 1.x can still follow
a redirect to http. Tests: `TestReleaseSignersExtraction`,
`TestReleaseKeysInSync`, `download` package tests,
`test_downloads_refuse_a_redirect_to_plain_http`,
`tests/client/test_install_script.py`.

## ADR-111: Worker execute edge cases: written intermediates in CUDA graphs, and results that must fit a frame

**Context.** The 2026-12-03 code sweep found two ways an execute could fail
after doing work. (F-6) Kernels that write to an argument run on a copy
(ADR-058), and the executor records which tensor each copy stands for so
that the commit can move handles to it. When the worker recorded a program
as a CUDA graph (ADR-076), it mapped each of those tensors to a graph input,
and raised `KeyError` for one that was a node output instead: `atan2.out`
into an intermediate, or training-mode batch norm on running statistics
computed in the program. The error escaped after the graph was set, left
the program in the capture state, and every later execute of it failed with
`ERROR_INTERNAL`. (F-7) E1 checked each returned output alone against
`max_fetch_bytes` (16 GiB), but all returned outputs travel in one
`ExecuteResult` frame of at most `max_frame_bytes` (64 MiB). A larger result
passed E1, the graph ran and committed (handles rebound, random streams
advanced), and sending the result then failed, so the Guest saw an error
for an execute whose side effects had happened.

**Decision.**

- Capture maps written copies to inputs inside its `try`, and keeps only
  those whose tensor is a graph input. A written node output has no handle
  to move, so it needs no commit. Any failure while recording turns the
  program's graph off for good; the program keeps the usual path.
- E1 sums the bytes of every `KIND_RETURN` output, plus a bound on the
  protobuf framing (64 bytes and 10 per dimension for each tensor, 4 KiB per
  frame), and refuses the execute with `ERROR_RESOURCE_LIMIT` when the sum
  exceeds `max_frame_bytes`, before anything runs. The client already
  inlines at most a quarter of a frame and stores the rest
  (`session._plan_returns`), so it never meets the refusal.

**Alternatives.** Splitting a large result over several frames: it would
change the protocol for a case the client already avoids by storing and
fetching. Checking the frame size after the graph runs and before the
commit: the graph would still run for nothing, and the worker would first
build a host copy of every returned tensor, which V5 does not count.

**Consequences.** A raw-protocol Guest gets a clear refusal and must use
`KIND_STORE` and `Fetch` for results that do not fit. Tests:
`test_a_written_intermediate_is_recorded` (`test_cuda_graphs.py`) and
`test_return_frame.py`.

## ADR-112: `reflop.synchronize()` waits for work in flight; the server path is tested in CI

**Context.** `Session.synchronize` flushed first, and the flush raised any
error that had already arrived before waiting for anything. The requests
sent after the failed one were still running on the server when the error
reached the Guest. In the live suite's pause-queue case (a11), locally, the
refusals of requests past the queue's bound arrived within milliseconds, so
`synchronize()` returned during the pause, and the reads after it were
refused too. `torch.cuda.synchronize()` always waits for the device first.

Several tests could not catch what they were meant to (2026-12-03 code
sweep, I-9 to I-12, F-9): the e2e tests' server cases needed a paired daemon
and never ran in CI; the graph fuzzer's memory property saw only storages
that aten calls return, so memory a kernel allocates inside could not fail
it; a live-suite case that timed out kept running beside the next ones; and
some live-suite checks passed whatever the product did.

**Decision.**

- `Session.synchronize` keeps the flush's error, waits for every request in
  flight, then raises it (the earliest); `reflop.synchronize()` waits for
  every session before it raises the first error. Reads still raise an
  error that has already arrived at once: they need the value now.
- CI's `server-e2e` job builds reflopd, starts it with the CPU runtime (the
  same cached, hash-checked download as the isolation job) on 127.0.0.1,
  pairs, and runs `tests/e2e` with `REFLOP_E2E=1`. It fails if a server case
  skips. The one server test that asked for a GPU asks for `auto`.
- On CUDA the graph fuzzer also reads the caching allocator's peak around
  each execute (`DeviceBytes`) and compares it with V5's estimate, allowing
  one cuBLAS workspace and the allocator's rounding. The CPU has no such
  counter: the PyTorch profiler's memory events were tried and missed the
  allocation they were meant to find.
- After a live-suite case times out, the `Suite` skips the cases left except
  those marked `always` (cleanup), stops the helper programs it started, and
  the suite exits, which ends the case's thread. The pause-queue case's
  child reads only after the Owner resumes, so the case also passes with
  released clients.
- `make test-cuda` runs the Python tests and the graph fuzzer on CUDA. CI
  has no GPU; GPU runners would be the user's decision.

**Alternatives.** For `synchronize()`: keep raising at once and document it
(it would not mean "nothing is in flight"), or wait with a time limit (its
behavior would depend on timing). The user chose to wait (2026-12-08). For
a timed-out case: run each Owner-changing case in a subprocess that can be
killed. That changes how every case shares a session with the suite.

**Consequences.** When an error is pending, `synchronize()` takes as long
as the work queued behind the failed request, which during an Owner pause
is until resume. CI's e2e job adds a daemon start and about a minute of
tests. PyTorch's cuBLAS takes a 32 MiB workspace for each GEMM call; V5
counts it only for reFLOP's RNN operators, so the fuzzer allows it. Tests:
`test_synchronize_waits_for_requests_in_flight_before_raising`,
`test_device_memory_v5_does_not_count_is_found`, and the live-suite checks
in `tests/benchmark/test_live_suite.py`.

## ADR-113: V5 counts CUDA math libraries' workspaces

**Context.** V5 estimates a graph's peak device memory from its tensors and
the few kernels with a `WORKSPACE` entry. On CUDA, PyTorch's cuBLAS takes a
32 MiB workspace from the caching allocator for every GEMM call
(`CUBLAS_WORKSPACE_CONFIG=:4096:8`, which reflopd sets, is that size) and
gives it back afterwards; V5 counted it only in reFLOP's RNN operators and
`cdist`. The CUDA fuzzer's allocator check (ADR-112) found it on every
matrix multiply. Measuring the linalg ops then showed much more: cuSOLVER's
QR workspace is sized by the matrix's rows, not its size (48 Mi elements up
to 256 rows, so 192 MiB for a 4x4 float32 matrix and 768 MiB for complex128,
and it grows with the columns: a 1x262144 float32 matrix asks for 8 GiB);
`svd` and `pinv` factor through that QR and hold about five copies of the
matrix; batched `eigh` takes a fixed 64 Ki elements per matrix plus about
5 n^2; `matrix_exp` up to 12 times its input. None of it was counted, so a
graph could pass the device-memory quota and the check against the GPU's
total, then fail with OUT_OF_MEMORY while running. Nothing is bypassed at
run time: the quota is a per-graph check of the estimate, about fairness.

**Decision.**

- On CUDA, every op whose kernel calls cuBLAS (`cost.CUBLAS`: the GEMM
  family, `affine_grid_generator` and the linalg ops) adds `GEMM_WORKSPACE`
  while it runs; the SDPA math path adds it too.
- The linalg ops get `WORKSPACE` entries (`cost.LINALG`): QR by the row
  bands above, plus 8192 elements per column past 2048 for at most 256
  rows; SVD as the QR of its tall orientation plus five copies and 256
  elements per row or column; `pinv` as SVD plus four copies, or as `eigh`
  plus four copies when hermitian; `eigh` per matrix 80 Ki + 6 n^2 + 1024 n
  elements; `inv` three copies; `matrix_exp` fifteen; the solves 1.25 times
  their inputs; 1 MiB more for each. The bounds come from measurements
  through the worker and of PyTorch directly on an RTX 5070 (torch 2.15,
  CUDA 13.2): float32 to complex128, sides from 1 to 262144, batches of 2
  to 1024, every mode. Each covers every point measured with at least 20 %
  to spare where the workspace is large, and more for small matrices.
- The CUDA fuzzer's allocator check no longer allows cuBLAS's workspace,
  only the allocator's rounding: 4 KiB per node and 512 bytes per tensor
  the graph takes or returns (fused optimizers take lists of them).

**Alternatives.** Counting the linalg workspaces in a later release (the
user chose to do it now). One generous multiple for every linalg op
(8 times the input and 1 GiB): it would refuse valid graphs on small GPUs
and quotas, and would still miss QR's 8 GiB for a 1 MiB input. Asking
cuSOLVER for its buffer sizes at V5: that means calling a native library
from validation with Guest-chosen shapes.

**Consequences.** The bounds are measured on one GPU, driver and cuSOLVER
version; another may size its workspaces differently, which the CUDA
fuzzer's allocator check and `test_linalg_memory_cuda.py` would show when
run there (`make test-cuda`). Graphs that multiply matrices on a GPU are
estimated 32 MiB higher, and a small QR, SVD or `pinv` at least 192 MiB
higher, so a Guest near the quota or the GPU's size is refused up front.
LAPACK's workspaces on the CPU are host memory, under the RAM rail, and
are still not counted. Tests: `test_linalg_memory_cuda.py`, the CUDA graph
fuzzer.

Amendment (GH#251): the QR bound depends on the GPU. A sweep of about 850
QR shapes on a T4, L4, A100, H100 and B200 found the RTX 5070 bound short
on all of them. Before sm_90 (T4, L4 and A100 gave identical numbers)
cuSOLVER takes the wide-matrix workspace at every row count, 48 Mi
elements or 32 Mi plus 8192 per column, plus about m * n: 640 MiB for a
1025x16384 float32 matrix against 112 MiB counted. The H100 and B200 took
up to 32 MiB more than counted, which the cuBLAS term hid. So
`cost._qr_words` takes the compute capability: sm_90, sm_100 and sm_120
get a bound fitted to their measurements (20 Mi plus about 2 m * n up to
1024 rows, then 20 Mi plus m * n, each with a quarter to spare), and
every other GPU, including one never measured and V5 run without CUDA,
gets the pre-sm90 bound, which is at least as large everywhere.
`CUBLAS_WORKSPACE_CONFIG` changes none of it. An alternative was one bound
for all GPUs: it would charge the H100 and B200 up to 5.7 times what they
use. `test_linalg_memory_cuda.py` keeps the worst points measured per GPU
and checks the bound against them without a GPU.

## ADR-114: `aminmax` over every element keeps its dims on CUDA

**Context.** The CUDA graph fuzzer (seed 12) found that on CUDA,
`aminmax` with `dim=None` and `keepdim=True` returns 0-d results for every
dtype. The CPU and the meta kernel return shape `[1] * self.dim()`, and
PyTorch warns that it resized a non-empty output. V4 validated the meta
shape, so E3 refused the worker's own output with `ERROR_INTERNAL`. It
failed closed, but the call works on the CPU. No other reduction differs
this way (checked: `sum`, `mean`, `amax`, `amin`, `var`, `std` and their
`_mean` forms, `logsumexp`, the norms, `any`, `all`, `argmax`, `argmin`,
`nansum`, `count_nonzero`).

**Decision.** The worker replaces the kernel (`execute.KERNELS`, as for
`_foreach_pow` in ADR-108). When `dim` is None, `keepdim` is true and the
input has at least one dim, it calls `aminmax` without `keepdim` and
reshapes both results to `[1] * self.dim()`. Every other call goes
straight to the kernel. The parity test's reference uses the same
replacement, as it already applies `execute.PRE`.

**Alternatives.** An `outmeta.py` rule that gives the 0-d shape on CUDA
would match native CUDA PyTorch. But then CPU and CUDA sessions would
return different shapes for the same program, and code written against
the documented `keepdim` behavior would break only on a GPU Owner.
ADR-108 made the same choice for `_foreach_pow`: follow the CPU.

**Consequences.** On a CUDA Owner, a Guest gets the CPU's shape, not the
one native CUDA PyTorch gives. Tests: `test_aminmax_keeps_dims_like_cpu`
(`tests/conformance/test_ops.py`), the parity seed `x.aminmax(keepdim=True)`
and the fuzz corpus case `aminmax-keepdim-all-dims.bin`.

## ADR-115: The sync tracer ships as a diagnostic; `_is_all_true` runs on the server

**Context.** Over a network, a step takes its loopback time plus one round
trip for each time the Guest waits for an answer. The 2026-12-07 census
(`research/network-latency/FINDINGS.md`) counted those waits in real
training code with a research tracer. Most came from library guards the
user never wrote: GradScaler's `found_inf` read, `Trainer`'s NaN filter,
`torch.distributions`' argument checks, Lightning's progress bar. Users
cannot find these without a tool. One of them was reFLOP's own cost:
`torch._is_all_true` is not in the opset, so each `torch.distributions`
check fetched the mask, ran it on the client, uploaded the 0-dim result,
and fetched it back for `bool()`. That made two round trips and an upload
where one round trip is enough.

**Decision.**

- `reflop._syncs` records each wait at the client's wait points: a read
  answered inline (`_execute`), a fetch, `synchronize()`, a control
  request (`Connection.call`) and a `fetch_async` value that has not
  arrived. Sending a request also goes through it. A wait counts as a round
  trip when a request was sent since the previous wait, as in the census.
  Each wait is recorded with:
  - the aten op that waited. While tracing is on, the dispatch entry is
    wrapped to keep it in a thread-local stack;
  - the innermost run of Python frames outside reflop, so code that reflop
    calls back (a step under `reflop.capture`) is named;
  - the time spent.
- `reflop.trace_syncs()` returns a context manager that prints a report at
  the end of the block. It has the totals, `sources` and `report()`.
  `REFLOP_TRACE_SYNCS=1` traces the whole program and reports at exit. The
  report adds a hint for the waits the census found a fix for.
- Off, the hooks cost one module attribute check per wait and per request
  sent. The dispatch wrapper exists only while a trace is active.
- `aten._is_all_true` and `aten._is_any_true` decompose on the client to
  `aten.all` and `aten.any`, which are in the opset. The result is the same
  0-dim bool tensor. A non-bool input raises `RuntimeError`, as PyTorch's
  kernel asserts.
- The Guest guide's "Round trips" section lists the common waits with
  their measured cost and the setting or rewrite that avoids each.

**Alternatives.** A `reflop doctor --syncs <script>` command: it would have
to run the program the way `reflop run` does. The environment variable
works with any launcher, `reflop run` included. Patching the
`concurrent.futures.Future` class the connection uses, as the research
prototype did, catches every `.result()`, but it also catches done
callbacks and the reader thread. Those have to be filtered out by stack
inspection, and the class is swapped for the whole program. Keeping a
result that ran on the client local while it is read right away (the
census's `torch.unique`): that touches the fallback's write rules
(ADR-034), so it is left for later.

**Consequences.** A wait reached through a path that does not use the
hooks is not counted. Today every blocking wait on a session goes through
them, except `reflop.capture`'s timed trial replays (once per captured
signature) and checkpoint requests. Upload flow control (a send that
blocks because too much is in flight) is not a wait the tracer sees. The
count of round trips does not depend on the transport, so an in-process
session (`local=`) finds the same waits as a server; the time waited does
depend on it. Tests: `tests/client/test_sync_trace.py`.

## ADR-116: Fewer host copies per transfer; no upload prefetch

**Context.** A step that uploads its batch runs at the link's speed
(GH#108), and reFLOP already sends as fast as plain ssh. Two cheaper things
were left. The Guest copied each tensor about six times on an upload and
about seven on a fetch, counting the frame read (sweep finding S4). And it
was not known whether an upload overlaps the server's work on the previous
step, which decides whether reFLOP needs to prefetch batches itself.

**Decision.**

- `tensor_bytes` copies the elements once into `bytes`
  (`ctypes.string_at`). A fetch copies the chunks once, with `memmove`,
  into the storage of a new `torch.empty` tensor. It used to join them,
  copy them to a `bytearray`, and clone the result. Frames are read into
  one buffer of the frame's size and parsed from it. A frame of 64 KiB or
  more is written as two writes, the header and then the body, instead of
  being joined into one copy. The dataset pack writer (`reflop data
  build`) copies tensors once as well.
- A numpy view is not used for either copy: sharing a tensor's memory with
  numpy makes its storage non-resizable, which would change the caller's
  tensor on an upload and the returned tensor on a fetch.
- An upload of 8 MiB or more computes its SHA-256 on another thread while
  its chunks are encoded and sent (`hashlib` releases the GIL), and the
  final chunk waits for it. The frames and the hash are the same bytes as
  before.
- No prefetch in reFLOP. Measured with `benchmark/upload-overlap` (100
  Mbit/s, 5 ms round trip): uploads already overlap the server's work by
  95% at 256 KiB, 1 MiB and 8 MiB per step, including batches larger than
  the link buffers. They add up only when the loop reads a value between
  the step and the next upload. The Guest guide shows the order that
  avoids that.

**Alternatives.** Encoding upload frames by hand around the tensor bytes
would avoid the per-chunk copy and the protobuf copy. But that is a second
encoder for a protocol message. (ADR-121 adopted it later, to fill a
10 Gbit/s link.) The protobuf runtime only accepts `bytes`
for the data field, so the per-chunk slice stays. Compression is a
separate decision (GH#108): it needs a codec, decompression limits on the
server and a threat-model review.

**Consequences.** Measured with the client's own code paths on 256 MiB:
uploads take 290 → 144 ms of client CPU, fetches 186 → 125 ms. Peak host
memory per transfer drops by one or two copies of the tensor. Over loopback
to a throwaway reflopd, a step that uploads 64 MiB took 144 → 107 ms. Over a
WAN link the link still dominates. Tests: `tests/client/test_transfer_copies.py`.

## ADR-117: Generated frame checks and batched graph copies in the worker

**Context.** With a captured step replayed as a CUDA graph (ADR-076), a small
model's step is set by the worker's own CPU time, not by its kernels
(GH#106: about 0.2 ms per MLP execute, the worker busy the whole time). The
overhead breakdown (`benchmark/overhead-breakdown`, 2026-12-07) and a
profile of its recorded sessions showed where that time went:

- The invariant I11 checks (`wire.check_no_unknown`, `wire.check_enums`)
  walked every request twice with `ListFields()`, which builds a list of
  every set field and copies each `bytes` field into Python: 0.69 ms per
  ResNet-18 step (618 messages per execute), about a quarter of the worker's
  time on captured MLP and CNN steps, and a copy of the tensor data of every
  upload chunk (21.8 ms for a 64 MiB frame).
- Around each graph replay, every changing input was copied into the
  graph's buffer with its own `copy_` and every output cloned out of the
  graph's pool with its own `clone()`: 31 kernel launches for the MLP step.
- `Executor.bind` and `finish` read protobuf enum constants through class
  attributes and converted shapes to tuples for every binding.

**Decision.**

- `codegen/gen.py` generates `reflop_worker/wire_generated.py` from the
  worker's protobuf modules: one function per message type that rejects
  unknown fields (`UnknownFieldSet`) and undeclared enum values in the
  message, then calls the function of each set message field. It reads only
  message and enum fields, each by a literal attribute (I2), takes a oneof's
  member from one `WhichOneof` call, and never reads a scalar or `bytes`
  field. `wire.check_frame` runs both checks in one pass, and the main loop
  uses it; `check_no_unknown` and `check_enums` remain. A message type with
  no generated function is refused. The generator stops on a map field or a
  field named after a Python keyword. `gen.py --check` keeps the file
  current, like the op table.
- A graph replay copies all changing inputs with one `torch._foreach_copy_`
  into the graph's buffers. It copies the outputs out of the pool by
  allocating them with `torch.empty_like` and filling them with one more
  `torch._foreach_copy_`. That is what `clone()` does (`empty_like`, then
  `copy_`), so the outputs keep the same strides and are new tensors, as
  before. Which graph tensors are copied, each once, and which outputs pass
  an input through, is worked out at the capture instead of per replay.
- `bind` and `finish` read the kinds from module constants and compare
  `torch.Size` with the input's shape tuple directly. Every check stays,
  with the same errors.

**Alternatives.**

- Comparing `ByteSize()` before and after `DiscardUnknownFields()` detects
  unknown fields exactly in C, but it encodes the whole frame twice: 3.4 ms
  for a 4 MiB upload chunk.
- A per-type plan walked with `getattr(msg, name)` was as fast, but a
  `getattr` with a runtime name is what I2's static check bans in worker
  code, with no exceptions. Generated code reads the same fields by
  literal name.
- Closed enums (protobuf editions) would turn undeclared values into
  unknown fields during parsing, but that changes the schema for reflopd and
  the client.
- The scalar re-checks (ADR-095) were left alone. Running them once per
  program would cache a per-execute check (R7), and one `inference_mode`
  around the loop instead of one per node saves 0.6 µs a node.
- Handing the graph's pool tensors to handles instead of copying them out
  would save the output copies. It is not done, because it needs proof that
  nothing still holds the previous value: a pending fetch, the snapshot
  writer, or another handle.
- E12, a static memory arena per program (PERFORMANCE.md), was measured and
  not built. A cached CUDA allocation costs 0.34-0.42 µs, and the tensor
  object over arena memory would cost as much as the one it replaces.

**Consequences.** Measured by replaying the overhead breakdown's 22
recorded sessions in an in-process worker (`replay.py`: the worker alone,
with an infinitely fast Guest and link). The worker from `main` and this
change alternated for 3 rounds, on an idle RTX 5070. Median ms per step,
reading the loss every 20 steps:

| Workload | before | after | change |
|---|---:|---:|---:|
| MLP | 0.197 | 0.101 | −49 % |
| Attention | 1.674 | 1.098 | −34 % |
| LoRA MLP | 0.316 | 0.238 | −25 % |
| CNN | 0.518 | 0.452 | −13 % |
| ResNet-18 | 3.934 | 3.415 | −13 % |
| Autoencoder | 0.265 | 0.238 | −10 % |
| LSTM, GRU, BiLSTM, GPT, U-Net | | | 0 to −7 % |

The eager sessions show the same changes. Reading the loss after every step,
every workload is 2-30 % faster. The attention step's graph is now kept:
its replay used to be judged "not faster" than the normal path. The I11
checks of a ResNet-18 execute take 143 µs instead of 664, and an upload
chunk of any size takes about 1 µs instead of time that grows with its
bytes. What the worker accepts and refuses does not change. Tests:
`tests/security/corpus/test_wire_checks.py` (the generated checks against
a plain `ListFields` walk on random message trees with unknown fields and
undeclared enum values planted at any depth, hand-made frames, and a check
for every message type), plus the existing CUDA graph corpus, which runs
every captured program with graphs on and off.

## ADR-118: Optimizers take the foreach path on reflop tensors

**Context.** Eager steps are bound by recording on the client (GH#109,
ADR-100). A probe of 0.7.3 found that most of a large model's eager AdamW
step was spent recording its optimizer. PyTorch's optimizers with
`foreach=None` (the default), and `clip_grad_norm_` and `clip_grad_value_`,
use the foreach implementation (one `_foreach_*` op for all parameters) only
when `type(p)` is in an allow-list: `torch.optim.optimizer._foreach_supported_types`
(`Tensor`, `Parameter`) for the optimizers, `torch.utils._foreach_utils._foreach_supported_types`
(`Tensor`) for the clipping functions. A reflop parameter is a
`RemoteTensor`, so each of them ran its per-parameter loop. An AdamW step
on ResNet-18 recorded 766 ops instead of 278, and GPT's `clip_grad_norm_`
110 instead of 8. On CUDA, native PyTorch's default is foreach, which rounds
differently from the loop for the Adam family, so a reFLOP Guest's default
Adam and AdamW did not match native CUDA bit for bit (GPT: up to 3.6e-4
after 10 steps).

**Decision.** `_torch_compat.install()` (run when the backend is registered)
adds `RemoteTensor` to both lists. PyTorch adds its own tensor subclass,
`DTensor`, to the same two lists the same way. A list that a PyTorch version
lacks is skipped, which leaves the loop. Only reflop tensors are affected; a
`foreach` or `fused` argument the Guest passes still decides.

`aten._foreach_copy_` (Rprop's foreach step and ASGD's capturable one) is
not in the opset. It would have run on the client CPU, or failed where local
fallback is off, so the client records it as one `copy_` per pair, each on
`copy_`'s own path.

**Alternatives.**

- A Guest-guide tip to pass `foreach=True`. It needs no code, but helps only
  Guests who read it, and the default would keep differing from native CUDA.
- Leaving the default, with more per-op trimming in the client (ADR-100's
  path): the probe put a cheaper in-place path and a `detach` fast path at
  2-4 % of an eager ResNet-18 step each.
- Adding `_foreach_copy` to the opset. It would save a node per parameter
  for Rprop only, against a new server op.

**Consequences.** The foreach ops were already in the opset (RESTRICTED,
with the `foreach_lengths` check) and reachable with `foreach=True`, so the
server accepts nothing new. Measured on an idle RTX 5070 through a
throwaway reflopd over loopback, default AdamW, batch 32, loss read every 20
steps, before and after alternating for 2 rounds (ms per step):

| Workload | eager before | eager after | captured before | captured after |
|---|---:|---:|---:|---:|
| MLP | 2.80 | 2.08 (−26 %) | 0.23-0.81 | 0.19-0.51 (−17 to −40 % per round) |
| CNN | 5.02 | 3.68 (−27 %) | | |
| ResNet-18 | 23.42 | 15.15 (−35 %) | 6.64 | 5.02 (−24 %) |
| GPT | 22.46 | 15.31 (−32 %) | 7.15 | 6.02 (−16 %) |
| LoRA MLP | 4.91 | 3.63 (−26 %) | 0.43 | 0.28 (−35 %) |

Captured steps used `AdamW(capturable=True)`, which `reflop.capture` needs.
Through that reflopd, the default Adam and AdamW on a GPU session give the
same parameters bit for bit as native CUDA (MLP, GPT; 10 steps). Results
change in the last bits against earlier reFLOP runs for the optimizers whose
loop and foreach paths round differently: on CUDA the Adam family, NAdam,
RAdam, Adagrad and ASGD; on the server CPU Adam with `capturable=True`,
NAdam, RAdam and ASGD (up to 3.4e-6 after 3-10 steps). Native PyTorch on the
CPU picks the loop, so a server-CPU comparison passes `foreach=True` to the
native optimizer (Guest guide, "Numerics"). Tests:
`tests/client/test_foreach_optimizers.py` (both lists, the ops an SGD step
and `clip_grad_norm_` record, every built-in optimizer's default step
against native PyTorch's foreach step on the session's device bit for bit
with no client fallback, and `_foreach_copy_`).

The live suite's a15 reference (`reference_train.py`) forced the
single-tensor code, to match reFLOP before this change. It asks for foreach
now (`reflop_optimizer`), so it keeps matching reFLOP; a15's plain momentum
SGD gave the same results either way, but Nesterov SGD leaves another
`.grad` behind. `tests/benchmark/test_live_suite.py` holds the reference to
reFLOP for eight optimizers on the CPU.

## ADR-119: A read that waited long on the GPU sleeps on a blocking event next time

**Context.** A worker kept a CPU core busy for as long as its GPU was
behind (GH#178). a14's captured CNN at batch 128, the loss read every 5
steps: one worker used 0.97 cores, and eight concurrent workers 7.9 cores
in all, though the GPU set the pace. A py-spy profile of the worker
(`--native`, the worker started as reflopd starts it) put 39 % of its time
in the host copy of the read (`.cpu()`), inside libcuda, `clock_gettime`
and mutex calls: CUDA's default spin while it waits for the work queued
before the copy. The rest was real work (op dispatch and kernel launches).
Reads take two paths: a fetch of a stored value (`Session.fetch`) and a
value an execute returns inline (`Executor.finish`, `tensor_bytes`).

**Decision.** `reflop_worker/hostwait.py` keeps, per CUDA session, how long
the last read waited: from just before its first host copy of a device
tensor to the end of that copy. If that wait was longer than 500 µs, the
next read first records an event made with `torch.cuda.Event(blocking=True)`
on the current stream and waits on it, which puts the thread to sleep
until the queued work is done; the copy after it is then quick. Shorter
waits keep CUDA's spin. Both read paths share the session's state. The copy
is unchanged: `.cpu()` remains what orders the read after the work, and
the extra wait only comes before it.

**Alternatives.**

- Always waiting on a blocking event. A blocking wait wakes up about
  45 µs late; a small captured step that reads its loss every step lost
  11–13 % (MLP b32 3880 → 3375 steps/s, LoRA b32 2563 → 2276).
- Spinning on `Event.query()` in Python for a while, then blocking. The
  loop holds the GIL, which `.cpu()` and `Event.synchronize()` release, so
  the worker's reader thread waited: small steps lost 7–10 % even with
  the copy issued first into pinned memory.
- `cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync)` for the whole
  context. PyTorch has no API for it, and ctypes is allowed only in
  `sandbox.py` (ADR-004).
- A 1000 µs threshold. It cost at most 1–2 % but kept spinning for waits of
  0.5–1 ms, such as the CNN b128 step read every step (0.91 cores).

**Consequences.** Measured with the worker started as reflopd starts it
(`benchmark/overhead-breakdown/direct.py`), `main`'s worker against this
change, 3 alternating rounds, idle RTX 5070, median steps per second and
worker CPU cores:

| Case | steps/s before | after | worker cores before | after |
|---|---:|---:|---:|---:|
| CNN b128, read every 5 steps | 718.2 | 716.0 (−0.3 %) | 0.96 | 0.53 |
| CNN b128, read every step | 611.4 | 596.9 (−2.4 %) | 0.91 | 0.51 |
| ResNet-18 b32, every 5 | 263.7 | 261.2 (−0.9 %) | 0.98 | 0.76 |
| ResNet-18 b32, every step | 210.7 | 205.6 (−2.4 %) | 0.93 | 0.65 |
| MLP b32, every step | 3974.0 | 3958.4 (−0.4 %) | 0.73 | 0.73 |
| MLP b32, every 20 | 8250.6 | 8301.4 (+0.6 %) | 0.89 | 0.87 |
| LoRA b32, every step | 2568.2 | 2582.8 (+0.6 %) | 0.80 | 0.80 |

Through a throwaway reflopd over loopback, a14 with 8 Guests: the workers
used 0.72 cores in all instead of 7.9, at 92.6k samples/s instead of 93.0k.
Small steps keep spinning and do not change. A read after a long wait
returns up to about 45 µs later than before, which over a network is a
small part of the round trip. Other waits in the worker (data-dependent
checks, snapshot writers) still spin. Tests: `tests/client/test_host_wait.py`
(the decisions, with a fake event; on CUDA, a fetched value and a returned
value after a busy GPU, each through its own path, exact).

Amendment (GH#207): the checkpoint and snapshot writer (ADR-029, ADR-061)
also waited on the GPU with a spinning event: its first wait lasts until
the GPU reaches the cut. With 1 GiB to copy and the GPU about 390 ms
behind, its thread used 533 ms of CPU; with `torch.cuda.Event(blocking=True)`
for its ring events it used 140 ms, at the same wall time, and on an idle
GPU both took about 140 ms. The writer runs on its own thread, off every
read path, so the 45 µs late wake-up costs nothing a Guest waits for, and
it blocks always rather than adaptively. The data-dependent checks were
measured too, on the 22 recorded workloads of
`benchmark/overhead-breakdown`: about 1–2 µs each, CPU equal to wall,
because the range of an index is known in nearly every step. A check on an
index without a known range waits for the GPU once and stores the range,
so they keep spinning. `test_a_checkpoint_write_sleeps_while_the_gpu_catches_up`
fails if the writer spins.

## ADR-120: An update writes its tensor's own memory when nothing else reads it (buffer donation)

**Context.** The wire form is functional (PLAN.md §4): `p.add_(u)` reaches
the server as `add`, its output rebinding `p`'s handle, and every result was
a new tensor. The handle kept the old one until the execute committed, so an
update held both. An AdamW step held the old and new weights and both
moments at once, plus a new tensor for each foreach operation in its chain.
Qwen2.5-0.5B full fine-tuning (bf16, batch 2 × 512 tokens, the worker
alone): peak allocated 9.51 GB against 4.76 GB natively; at batch 4 it ran
out of memory on a 12 GB GPU, where native PyTorch peaks at 6.50 GB (the
2026-12-10 LLM fine-tuning study, `benchmark/llm-lora`). PLAN.md §9.3
planned buffer donation; it was never built. Three things rely on server
tensors not changing in place: checkpoint cuts copy the tensors they hold
in the background (ADR-029, ADR-058), the bounds checks reuse value ranges
stored on integer tensors (`validators.set_range`), and the CUDA graph
cache reads in place the inputs that are the same tensor every time
(ADR-076).

**Decision.** A node may write its result into the memory of its `self`
argument, with the op's in-place twin, when nothing else can see that
memory.

- `opset.yaml` marks 132 elementwise ops `inplace: true`: unary and binary
  math, activations, `lerp`, `addcmul`, `addcdiv`, `clamp`, `copy` and the
  optimizers' foreach ops. `codegen/gen.py` writes `INPLACE` (op id →
  `aten.<name>_.<overload>`, a literal reference, I2) and refuses the mark
  on an op flagged IDX, RNG, DDS, ALLOC, ENUM, UNINIT, CLIENT or BANNED, or
  whose first argument is not `self`. Guests still send only functional ops.
- When the program is compiled, per node: `self` (or each tensor of a `self`
  list) is read for the last time there, is not a program output or another
  argument of the node, has the output's dtype, shape and inferred strides,
  and is floating point or complex, and the tensors it would write hold at
  least 1 MiB in all. Integer tensors are never written, so their stored
  ranges stay true (I4).
- On every execute, before the node runs: the tensor's storage has no other
  tensor (`torch._C._storage_Use_Count`; this rules out views), it starts at
  offset 0 with the expected strides, and no other live value of its alias
  class is the same Python object. An alias class joins the values around
  each node that may hand back an argument itself (`contiguous`, `to`: an
  aliasing schema), a native op, or an op that writes its arguments; a value
  in a class of more than 64 is never donated. For a graph input also: its
  handle is rebound by this execute, binds no other input, is the only
  handle holding its tensor, and no snapshot or checkpoint is being
  written.
- A recorded CUDA graph runs without donation. An input whose handle the
  execute rebinds is never taken for "the same tensor every time", although
  donation keeps its tensor object: the graph copies it in. A graph that
  reads a tensor in place and sees it updated by donation elsewhere reads
  the new values, as it would read a new tensor.
- When an execute fails after a donated node wrote a handle's memory, the
  worker drops those handles: they hold neither the old value nor the new
  one. The error ends "N stored tensor(s) it was updating in place are
  lost"; binding one later fails with ERROR_UNKNOWN_HANDLE "is lost: an
  execute that was updating it in place failed" (ADR-123 widened it to
  "updating or replacing it"). The user chose this on
  2026-12-10.

**Alternatives.**

- Donating only a program's intermediate values, never a handle's memory:
  failures stay atomic, but the 0.5B step peaks at 8.57 GB instead of 5.73.
- That by default, and full donation as a Guest's session option: a second
  path and a setting for the same result.
- Counting Python references (`sys.getrefcount`) to find other holders of a
  tensor: the count depends on the interpreter; a later CPython that counts
  fewer references would let a shared tensor through.
- Donating integer tensors and clearing their stored range: optimizer
  state is floating point, and the ranges spare index checks a device
  read.
- No size floor: the checks cost about 0.3 µs per node and execute, which
  on small tensors saves no memory worth it. Without it the plan path of
  the recorded sessions (CUDA graphs off) ran 6–10 % slower; MLP +9 %.
- A static rule refusing any value an aliasing op reads: it refused views,
  which the storage count already handles, and left 0.94 GB of the 0.5B
  step undonated.

**Consequences.** Qwen2.5-0.5B full fine-tuning, bf16, 512 tokens, the
worker alone (`benchmark/overhead-breakdown/direct.py`), peak allocated /
reserved:

| batch | native | before | after |
|---|---|---|---|
| 2 | 4.76 / 6.63 GB | 9.51 / 10.79 GB | 5.73 / 7.56 GB |
| 4 | 6.50 / 7.77 GB | out of memory | 7.47 / 9.13 GB |

Captured (`reflop.capture`) the same; LoRA is unchanged (its allocated peak
already matched native). Through a throwaway reflopd, nvidia-smi's peak
(CUDA context included), eager and captured: 7.8 GB at batch 2 and 9.3 GB
at batch 4 (native 7.0 and 7.8 GB), where both ran out of memory before.

The worker's own time per step, `benchmark/overhead-breakdown/replay.py` on
the 22 recorded sessions of 2026-12-07 (11 models, eager and captured, loss
read every step and every 20), `main` against this change alternating, 3
rounds, idle RTX 5070: from −2.2 % to +3.9 %, most within +0–2 % (MLP and
autoencoder ±0.5 %, ResNet-18 −2.2 to +0.7 %, GPT +0.5 to +1.2 %). With CUDA
graphs turned off, the plan path costs 0–3 % more, MLP 6 % (about 14 µs a
step: the per-execute and per-node checks).

The losses are bit for bit those of before, and `test_donation.py` checks
every twin against its op on CPU and CUDA in float32, bfloat16 and float16.
A failed execute is no longer atomic for the tensors it was updating in
place: the Guest guide says so. `reflop.recover()` does not bring them back
while the session runs (reflopd recovers only a lost session); the Guest
reloads them from a saved state or creates them again. Native PyTorch leaves those tensors half-updated with no error.
ADR-058's "server tensors never change in place" now means: never while
anything else can see them. The V5 peak estimate still counts every output
as new memory, an overestimate. Guarded capture (research R10) would need
the old values until its last guard and must run without donation.

## ADR-121: Large uploads without per-chunk copies or serial hashing (GH#182)

**Context.** On a 10 Gbit/s link an upload of model weights reached only
4.4–5.6 Gbit/s; on 1 Gbit/s it ran at the line rate (the 2026-12-10 LLM
fine-tuning study). Measured on one machine (RTX 5070), with a
throwaway reflopd and no proxy, 1 GiB uploaded in tensors of 4 MiB, 64 MiB or
1 GiB took 1.7 s (5 Gbit/s) whatever the tensor size. CPU time per GiB on each
hop:

- The worker, one thread at 90 % busy, 1.57 s: per 4 MiB chunk, three copies
  of the frame in `Channel._read_exact` (append, slice, `bytes`), the
  protobuf field read, a copy into the upload buffer, and the SHA-256
  (385 ms/GiB), all on the request thread; then, for a CUDA session, one
  pageable copy of the whole tensor to the device after the last chunk
  (250 ms/GiB, during which nothing is received).
- reflopd, 2.1 s across its threads: per frame a buffer grown 1 → 2 → 4 MiB
  (allocated, zeroed and copied), protobuf decode and encode (one copy each)
  and another copy to put the header in front, so about 19 MiB allocated
  per 4 MiB chunk and the garbage collector busy. The relay alone carried
  13 Gbit/s.
- The Guest, 1.2–1.7 s on its main thread: `tensor_bytes` (one copy of the
  tensor), the chunk slice, the `UploadTensor` field, `Envelope(upload_tensor=u)`
  (a deep copy), the serialization, and TLS.

**Decision.**

- Worker. A frame of 1 MiB or more is read straight into one buffer of its
  size (`recv_into`), parsed from it. An upload of 8 MiB or more is hashed
  on a helper thread fed its chunks in order (at most 8 queued), so hashing
  overlaps receiving; the digest is still checked before the handle exists.
  A floating-point or complex upload of 8 MiB or more to a CUDA session is
  copied to its device memory chunk by chunk as it arrives
  (`uploads.DeviceStream`), from the chunk's bytes while they are still in
  the CPU's cache; no host buffer of the tensor's size is held, so such an
  upload no longer counts against the worker's host memory budget. Integer
  and bool uploads keep the host buffer: their value range is measured there
  (`validators.measure`) and bools are canonicalized there. An upload that
  fails or is aborted ends its helper thread.
- reflopd (`pkg/wire`). A connection reads each client frame into one
  reused buffer (`ReadFrameReused`): it is kept only once a frame has filled
  it, so it holds what a peer actually sent, never a declared length, and
  never more than 8 MiB; larger frames get their own buffer, grown as bytes
  arrive as before (SEC_SWEEP M1). This is safe because decoding copies every
  field. `Reader.Read` (frames from the worker) does the same. `Writer.Write`
  encodes into a pooled buffer with the header in front, and `WriteFrame`
  writes a payload of 64 KiB or more after its header instead of copying both
  into a new buffer.
- Guest. An upload reads its chunks from the tensor's own memory
  (`session.tensor_view`, a ctypes view; no copy for a contiguous CPU tensor,
  and the tensor's storage stays resizable), and every chunk is sent before
  `conn.upload` returns. Each chunk's frame is encoded by hand
  (`connection.upload_frame`): the serialized envelope and `UploadTensor`
  fields up to the data field's length prefix, then the chunk's bytes, so a
  chunk is never copied into a protobuf message. Protobuf accepts fields in
  any order, and the frame parses to the same message as one built and
  serialized; this reverses ADR-116's note that hand-encoding was rejected
  as a second encoder (the user's call, 2026-12-10).

**Alternatives.**

- An `Envelope` per chunk, as before, without the deep copy and the copy of
  the whole tensor: no second encoder, but the Guest spends 1.0 s of CPU per
  GiB and the upload stops at 8.9 Gbit/s (6.3 Gbit/s in 4 MiB tensors), below
  a 10 Gbit/s link.
- Pinned staging buffers filled with `Tensor.copy_` and asynchronous copies
  to the device: the host copy runs on PyTorch's intra-op thread pool, whose
  threads then spin; measured 15 CPU seconds per GiB on the worker.
- Dropping the worker's SHA-256 check (TLS already protects the bytes in
  transit): it also catches a client or relay bug that reorders or drops a
  chunk, and on a helper thread it costs no time on the critical path.
- Allocating the whole declared frame once its first MiB has arrived in
  reflopd: fewer copies on the first frame, but a peer could make reflopd
  hold 64 times what it sent.
- A cheaper TLS cipher: a security decision, and decryption is not the
  limit (0.12 s/GiB in reflopd).

**Consequences.** The same machine, no proxy, 1 GiB uploaded and waited
for (`reflop.synchronize`), median of 3:

| tensors | before | after | CPU per GiB after: Guest / reflopd / worker |
|---|---|---|---|
| 256 × 4 MiB | 5.1 Gbit/s | 12.1 Gbit/s | 0.61 / 0.63 / 0.68 s |
| 16 × 64 MiB | 4.9 Gbit/s | 12.6 Gbit/s | 0.20 / 0.68 / 0.39 s |
| 1 × 1 GiB | 5.0 Gbit/s | 14.6 Gbit/s | 0.19 / 0.67 / 0.40 s |

Before, the three took 1.2–1.7, 2.1 and 1.5–1.6 s. The relay alone (TLS
read, decode, encode, write to a Unix socket) went from 13 to about 20
Gbit/s. Tensors under 8 MiB keep the hash on the request thread and the host
buffer, so 4 MiB tensors gain less. Through `benchmark/per-latency/delay_proxy.py`
capped at 10 Gbit/s (`benchmark/llm-lora --upload-probe`), the weights of
Qwen2.5-0.5B (0.99 GB) upload in 0.82 s at 0 ms and 0.95 s at 100 ms (was
1.8 s), and those of Qwen2.5-1.5B (3.16 GB) in 2.54 s and 2.64 s (was 4.4 s):
the line rate. At 1 Gbit/s nothing changes (8.0 s and 25.4 s).

The bytes a Guest sends parse to the same messages; the worker checks the
same digest. A floating-point upload to a CUDA session now runs out of
device memory at its first chunk instead of its last, and is no longer
refused by the worker's host memory budget, which it does not use; the
cgroup limits are unchanged. reflopd keeps up to 8 MiB per connection
between frames, and its encoder keeps a pool of buffers of up to 8 MiB.

Dataset chunks (`PackChunk`) are encoded the same way since ADR-131.

## ADR-122: Validated rewrites of how a program runs (E7), and the layouts the fused attention kernels take (GH#187)

**Context.** E7 of the performance roadmap: rewrite a validated program into
a faster plan without changing what it computes. Measured first (2026-12-10,
RTX 5070, the 22 recorded sessions of `benchmark/overhead-breakdown` replayed
on the worker under torch.profiler, against native PyTorch's kernels for the
same steps):

- The generic rewrites gain nothing on these workloads: no program has a
  dead node, and the only pure duplicates are GPT's causal mask built once
  per layer (about 0.5 % of its step). The client already prunes.
- Attention pays for copies native PyTorch does not make. Per layer,
  `reflop.sdpa(_backward)` copied q, k, v, grad_out, the output and the
  three gradients into contiguous tensors (ADR-071), and the client's
  `.transpose(1, 2).contiguous()` after attention recorded a clone of each
  (PyTorch's kernels return (B, L, H, E) memory, where that clone is a
  no-op natively). GPT trained eagerly ran 68 copy kernels per step where
  native runs 4 (420 µs, 7 % of its GPU time); the attention workload 34
  against 2.
- The backward runs the forward kernel again (option B, ADR-070), about
  300 µs per GPT step.

While testing strided inputs we found GH#187: `.contiguous()` returns a
contiguous tensor as it is, whatever its start address, so a view that
starts one element into its storage reached the flash kernel, which failed
with "misaligned address" and lost the worker's CUDA context (the Guest's
own session); the efficient kernel refused it, and refuses strides that are
not a multiple of 16 bytes even on size-1 dims.

**Decision.** A rewrite plan per registered graph (`rewrites.plan`, after
V4, before V5); only `Executor.compile` reads it. The wire graph, its hash
and every check are unchanged.

- Copy elision. A clone whose argument comes from a node, is read for the
  last time by the clone and is not a program output may hand on that
  argument instead of copying it. It does so at run time only when the
  argument has the dtype, shape and strides V4 gave the clone, starts at
  offset 0, fills its storage exactly and is the only tensor on that
  storage (the storage use count, as buffer donation checks it, ADR-120).
  Integer clones always copy (their verified value ranges take another
  path). Otherwise the clone copies as before.
- Attention outputs in the kernel's layout. An output of
  `reflop.sdpa(_backward)` whose one reader is a transpose or permute,
  whose one reader in turn is such a clone to `contiguous_format`, is not
  copied to contiguous: nothing else reads its strides, and the clone then
  finds the transposed view already contiguous (copy elided) or copies it.
- Attention state kept for the backward (the user's decision, 2026-12-10).
  A `reflop.sdpa_backward` that reads the same query, key and value values
  and the same `is_causal` and scale as a `reflop.sdpa` earlier in the same
  program takes the output, logsumexp and Philox state that forward
  computed instead of running the forward kernel again, if the forward ran
  a fused kernel on those same tensor objects (checked when it runs). The
  state is the worker's own and lives only within the execute; the Guest
  never supplies it, so ADR-070's reason for option B stands. It is held
  from the forward node to the backward node, and V5 counts it there
  (`rewrites.held_bytes`: the output and logsumexp, each rounded up to
  2 MiB, plus 2 MiB). Only the first matching backward of a forward reuses
  it; the math path keeps no state.
- Fused kernel inputs (the user's decision, 2026-12-10; this changes part
  of ADR-071 and fixes GH#187). A tensor reaches the flash or efficient
  kernel as it is only when its start address and every stride (size-1
  dims included) are multiples of 16 bytes, its last stride is 1, its
  elements span less than 2**31, and it is contiguous or the (batch,
  sequence, heads, head dim) rows PyTorch's attention modules pass,
  transposed to (B, H, L, E): stride(H) ≥ E, stride(L) ≥ H·stride(H),
  stride(B) ≥ L·stride(L). Anything else gets a fresh contiguous copy,
  which always meets the rule (the allocator aligns it, and E is a
  multiple of 8). CPU flash keeps contiguous inputs.

**Alternatives.**

- Changing `reflop.sdpa`'s output meta to the kernel's (B, L, H, E) layout,
  so the client would not record the clone at all: the client and the
  worker must agree on strides (GH#123), so it needs a capability and both
  sides to change, for the same result as eliding the clone on the worker.
- Keeping the backward's forward recompute (option B as it was): 4–5 %
  slower GPT steps; chosen against by the user, since the kept state never
  leaves the execute.
- Keeping contiguous copies of every fused-kernel input and fixing only
  GH#187's alignment: about 4 % slower attention steps. The strided path
  gives bit-identical results (`tests/security/corpus/test_sdpa_layouts.py`
  over every layout the rule takes and the ones it refuses).
- Pattern rewrites of the decomposed attention (`_safe_softmax`'s all/where,
  the per-layer causal mask): about 4 % of GPT's captured step at best, and
  `reflop.capture`'s trial now picks the fused op for that step anyway.

**Consequences.** Worker alone (`benchmark/overhead-breakdown` replay, CUDA
graphs on), main against this change, median of 3 alternating rounds:
GPT trained eagerly 6.10 → 5.43 ms per step (−11 %), GPT captured with
the fused op 6.12 → 5.29 ms (−13.5 %, now faster than the decomposition's
5.59, so `reflop.capture`'s trial picks the op for the 4-layer GPT at batch
32 in float32, where it kept the decomposition before), the attention
workload −18 to −21 % captured and eager, ResNet-18 and U-Net −3 to −4 %;
MLP, CNN, LoRA, autoencoder and the recurrent models within the spread of
the rounds (they have no attention and little to elide). With the client in
its own process (`DirectConnection`, no reflopd): captured attention 1.18 →
0.96 ms (−19 %), captured GPT 5.76 → 5.59 ms (−3 %, the op now chosen);
eager steps, paced by the client's recording, gain less (attention −5 %, GPT
within noise).

Values: the attention workload's losses are the same bits as before with
CUDA graphs on and off; every layout the rule takes gives the same forward
and gradients as contiguous copies; the copy elision and the raw outputs
never change a value (`tests/security/corpus/test_rewrites.py`, which also
covers each refusal). A misaligned attention input no longer loses the
session. The sdpa fuzzer (`graphgen.sdpa_case`) now builds some inputs
through view ops, as an offset view or as sliced (B, L, H·E + pad) rows
transposed; 4 seeds × 1250 cases on CUDA pass. Memory: copies elided and inputs not copied only lower the use; the
kept attention state raises V5's peak by at most its held bytes between the
forward and the backward (about what native PyTorch's autograd keeps).
`cudagraphs.check_pass` unpacks the executor's plans, so it reads the new
plan field too.

## ADR-123: Memory a step no longer needs is let go of before the step runs

**Context.** After buffer donation (ADR-120), full fine-tuning of
Qwen2.5-0.5B (bf16, batch 2 × 512 tokens, AdamW, gradient checkpointing,
the worker alone) still peaked at 5.72 GB allocated against 4.76 GB
natively: one copy of the weights' size too many. A census of the live
device tensors at the peak (the optimizer's `_foreach_sqrt`) found it in a
different place in each kind of step:

- After the first step: the previous step's gradients. The client sent the
  frees of tensors dropped while a step was recorded only after that step's
  execute, so the gradients `zero_grad(set_to_none=True)` let go of stayed
  on the server through the next step.
- In the first step: the weights. Every upload of 8 MiB or more to a GPU
  ended as a reshaped view of a byte buffer (ADR-121's device stream), and a
  view made outside inference mode keeps its base tensor alive. With two
  tensors on its storage no uploaded weight was ever donated, so weight
  decay's `_foreach_mul` made a new copy of all of them. Uploads to a CPU
  session had the same base.
- In `reflop.capture` replays: the gradients again. A replay rebinds the
  same gradient handles, which the step never reads, and the worker kept the
  old tensors until the commit so that a failed execute would leave them as
  they were. While the second call was recorded, the plan of the first,
  kept only for comparison, also held the first call's gradients.
- Smaller: about 168 updates of intermediate views per step were not
  donated, because the executor loop's locals still held the previous
  node's arguments (the view's base) when `_donate` counted the tensors on
  the storage. ADR-122 cleared them before the copy elision check only.

**Decision.**

- Client: before it sends an execute, the session sends the pending frees
  of every handle that execute does not bind or write
  (`Session.send_frees_before`, in eager flushes and capture replays); the
  others still go out after it. `reflop.capture` keeps the previous call's
  plan without its outputs (`owners`), which only replays use.
- Worker: an upload is made with its own dtype and shape and written through
  a byte view that dies with the stream; the host path returns a `detach()`
  of the received bytes, the same memory without the view's base. Every
  uploaded tensor is alone on its storage.
- Worker: the executor loop clears its locals before `_donate` as it does
  before `_elided`.
- Worker: before the program runs, an execute lets go of the tensor of each
  handle it rebinds without binding it, when that tensor holds at least
  1 MiB (`DONATE_MIN_BYTES`), is alone on its storage, is held by no other
  handle, and no snapshot or checkpoint is being written
  (`Executor.release_overwritten`). The commit gives the handle its new
  tensor. If the execute fails, those handles are lost, as the handles a
  donated node wrote are (ADR-120): the error ends "N stored tensor(s) it
  was replacing are lost", and binding one later fails with
  ERROR_UNKNOWN_HANDLE "is lost: an execute that was updating or replacing
  it failed" (the wording ADR-120 gave, widened). The user chose this on
  2026-12-10 over the alternatives below.

**Alternatives.**

- Replays storing such outputs under new handles and freeing the old ones
  before the execute (client only): the same memory, but after a failed
  replay the client's tensor names a handle that never existed, and the
  error says only "unknown handle" (GH#180's confusion).
- Leaving replays as they were: captured steps keep one gradient set more
  than eager ones (942 MiB for Qwen2.5-0.5B, about 3 GB for 1.5B).
- Counting the attention state a forward keeps (ADR-122) as a known holder,
  so the clone of the forward's output is elided too (E7.3 in the local
  performance notes): it elides 88 of 98 such clones in the attention
  workload against 66, and 1280 of 1296 in GPT against 960, but no step got
  measurably faster (the copies are one (B, L, H, E) tensor per layer). Not
  built: it would loosen the use-count check for nothing measurable.

**Consequences.** Full fine-tuning of Qwen2.5-0.5B through a direct worker,
peak allocated (native PyTorch in brackets): eager batch 2 5.72 → 4.76 GB
(4.76), batch 4 7.46 → 6.51 (6.50); captured batch 2 5.72 → 4.77, batch 4
7.46 → 6.52. LoRA at batch 4, eager: 4.74 → 4.71 (4.71). Losses are the
same bits as before in every run, and step times did not change (captured
batch 2: 185–188 ms before, 182–186 after). Worker alone over the 22
recorded workloads: within the spread of shuffled rounds, and GPU kernel
time per step equal or lower (U-Net 4.58 → 4.53 ms, ResNet-18 3.51 → 3.49).
Through a throwaway reflopd (`nvidia-smi`, the CUDA context included), main
against this change: batch 2 8.20 → 6.89 GB eager and 8.20 → 6.90 captured
(native 7.0), batch 4 10.13 → 8.12 and 9.54 → 8.13 (native 7.8); step times
equal within 1 %.
A failed execute can now lose tensors it was replacing without reading, not
only those it was updating in place; in a captured training step those are
the gradients, which an eager step with `zero_grad(set_to_none=True)` would
have dropped too.

Amendment (GH#210): tensors under `DONATE_MIN_BYTES` are let go of too
when the program's previous execute was long enough to pay for it
(ADR-134).

## ADR-124: reflop.gcapture, capture with a plan per signature and guarded reads

**Context.** `reflop.capture` replays a step only when two calls in a row
record the same graph with the same constants. It refuses every Hugging
Face decoder step, because transformers reads a value from the device (its
mask checks) and branches on it. It also records again on every switch
between shapes (dynamic padding, multi-scale images), so A–B–A never
replays. Measured on `benchmark/llm-lora` (RTX 5070), a captured step is
1.8–2.9 times as fast as an eager one, so those steps lose most of what
capture gives. The study and spike X7 are in `research/completed/guarded-capture/`
(PLAN.md, FINDINGS.md); the user took decisions 1–9 there on 2026-12-10 and
2026-12-11.

**Decision.**

- A separate, opt-in `reflop.gcapture`. `reflop.capture` keeps its
  behavior, so a bug in the new path reaches only steps that chose it.
- A plan per signature (shapes, dtypes and Python values of the
  arguments), kept in an LRU of `max_plans` (8). A signature gets a plan
  after two recordings on consecutive calls with it agree. When evictions
  reach `max_plans`, gcapture warns once and suggests padding to a few
  lengths.
- Guards. While a step records, each host read of at most 4096 bytes made
  before the program's first write of a stored tensor, first random op and
  first op run on the client is logged with the value Python got. A plan
  needs two recordings that agree on the graph and on every value read.
  Each read then becomes a node `reflop.guard(t, expected)` (op 597) in the
  replay program. A read that changes every call (a loss, a count) is data,
  not a branch: that step stays eager and gcapture says why.
- Worker. A guard compares the bytes of its input with the expected value,
  so NaN equals the same NaN and -0.0 differs from 0.0. Validation requires
  the same dtype and shape and at most 4096 bytes; a random op before the
  program's last guard is refused. Up to the last guard nothing writes a
  buffer the session can see: no buffer donation (ADR-120) and no early
  release (ADR-123). A failed guard answers `ERROR_GUARD_FAILED`, commits
  nothing and fences the session: every request except `ClearGuardFence`,
  frees, uploads, graph registrations and pings fails with
  `ERROR_GUARD_FENCED` until the client sends `ClearGuardFence`. Once the
  last guard holds, the worker sends a non-final `GuardsPassed` frame on
  the execute's stream. Workers list the `guarded_capture` capability;
  against one without it, gcapture records no guards and a read splits the
  step as under `reflop.capture`.
- A guarded program is never recorded as a CUDA graph: the guard is a
  runtime check outside `GRAPH_CHECKS`, and it reads a device value.
  (Superseded by ADR-125: the guards are cuts between graphs.)
- Client. Replays go out without waiting for their guards and are
  journaled. Any other device work (recording an op, a read, a checkpoint,
  a seed, another step's replay) first waits until every journaled replay
  has passed its guards, through `GuardsPassed` or the result. If one has
  failed, the client takes the journal, acknowledges the fence, runs that
  call eagerly, and runs every later journaled call again from the
  client's state (a replay or a recording). The tensors those calls
  returned get the new values. A replay rebinds the plan's `.grad` tensors,
  so a step's kept tensors show the plan that ran last. A step that returns
  Python values waits for its guards before returning. A plan whose guards
  fail on more than half of at least 8 replays is dropped, and its
  signature runs eagerly for a cooldown that doubles each time. A CPU
  argument changed in place after the call cannot be run again; that raises
  `CaptureError`.

**Alternatives.**

- Folding guards into `reflop.capture`: every Hugging Face step faster
  without a code change, but every capture user takes the new failure path.
- Waiting for each guarded replay's result before the next request: no
  fence, but one round trip per step over a network.
- Journaling and resending every request after a failed guard: not correct
  in general, because device work recorded after call N reads state that
  N's eager rerun then changes.
- Guards anywhere, with RNG state restored and writes undone after a
  failure: more coverage (GradScaler's `found_inf` after the backward),
  much more to verify. Left for later.
- Choosing between recorded variants on the server (a nested graph): the
  measured workloads do not need it yet.
- CUDA graphs for the part after the last guard, or for segments: planned
  as a follow-up from `main`; built as segments in ADR-125.

**Consequences.** On the X7 harness, with transformers unpatched, every
workload's losses and final parameters under `reflop.gcapture` match eager
bit for bit (CUDA, 200 steps each). The fixed-shape Hugging Face workloads
replay 100 % of steps after warm-up. Buckets of 32 replay 99.5 %. Padding
flipped at random (`llm_pad_flip`) replays 96.3 %: 8 failed guards, each
run eagerly. Padding to each batch's longest sequence replays 11 % and
warns. Speed, `benchmark/llm-lora` Qwen2.5-0.5B LoRA on the in-process CUDA
worker (RTX 5070, bf16, batch 4 × 512, transformers unpatched, 3 shuffled
rounds of 5 repeats, median ms per step): eager 1033.9, `reflop.gcapture`
359.4, `reflop.capture` with the check patched out 358.6 (+0.2 %, 2.88
times as fast as eager); every replay's guard held.
A failed guard costs the replay up to its guard, a round trip and the
eager call. A read of a replay's result waits for its guards, which it did
anyway. New server surface: one op that compares data with data, the fence
state, two error codes and three messages; `tests/security/corpus/test_guard.py`
covers each, `test_meta_parity.py` the op.

## ADR-125: CUDA graphs around the checks that need device values (cuts)

**Context.** ADR-076 records a captured program as one CUDA graph only if
every runtime check is an index check (`GRAPH_CHECKS`) that the worker can
decide before each replay from shapes and known value ranges. A guarded
program (ADR-124) has `reflop.guard`, which reads a device value, so no
gcapture'd step ever ran as a graph. Neither did the Hugging Face steps
under `reflop.capture` with the packed-sequence check patched out:
transformers pads the labels with `F.pad(labels, (0, 1), value=-100)`,
`constant_pad_nd` gave its output no range, and even a measured range
(-100, hi) does not prove `nll_loss`'s target check, which allows
`ignore_index` = -100 but nothing else below 0. Their position ids,
`arange(n) + 0`, lost their range at the add for the same reason. The
user chose on 2026-12-11 to do both: keep sentinels apart in the ranges,
and record the program in pieces around the checks that still need the
device ("guards are cuts").

**Decision.**

- A value range is (lo, hi) or (lo, hi, nxt): every value is lo or in
  [nxt, hi]. An upload whose minimum is negative is measured on the host
  in that form when there is a gap above the minimum (at most 2**24
  elements). `bounds()` accepts the range when lo is the allowed sentinel
  and [nxt, hi] is in bounds. A cat or a pad joins ranges in this form.
- `constant_pad_nd` gives an integer output its input's range joined with
  the pad value, when the value is an int, or a finite float with an
  integer value (as `F.pad` sends), that the dtype holds. `add.Tensor` and
  `sub.Tensor` of an integer tensor and Python ints (other, alpha) move
  every bound by +-other * alpha when no bound, other, alpha or their
  product passes the dtype (integer kernels wrap). Anything else gives no
  range, and the check measures as before.
- Cuts. A node whose runtime check is outside `GRAPH_CHECKS` (a guard,
  `binary_cross_entropy`'s input check, ...) is a cut, and so is an index
  check that the check pass at the capture cannot decide. Consecutive cuts
  form a group. The program is recorded as the graphs between the groups,
  all in one memory pool; a program with more than 8 groups, with a cut
  that copies a written argument or carries attention state, or with fewer
  than 32 nodes outside the cuts (a foreach node counting once per tensor,
  ADR-128) is not recorded.
- On each replay the check pass runs every other check before anything
  runs, as in ADR-076. The graphs replay in order, and each cut group runs
  between them eagerly, its own checks on the real values. Before a group
  runs, the value range of each integer tensor it reads is set from this
  execute's check pass or cleared: a tensor in the graph's pool still
  carries the range of the values recorded at the capture or of an earlier
  replay, and a check that trusted it would let an out-of-bounds index
  through. A group's new outputs are copied into the buffers the later
  graphs read. A failed check raises as on the normal path: up to the last
  guard nothing the session can see has been written (ADR-124), so a
  failed guard commits nothing and fences the session. The last guard's
  post hook (release of the replaced handles, `GuardsPassed`) runs in its
  group, and is held off during the warm-up and the capture.
- A capture that fails on a `ReflopError` (a guard that failed on that
  execute's values) leaves the program free to be recorded later; any
  other failure keeps the normal path, as before.

**Alternatives.**

- Recording only the part after the last guard: simpler, but the prefix
  before the guards (embeddings, masks) runs eagerly every step, and an
  undecidable index check later in the program would still block it.
- Measuring the labels on every replay instead of keeping the sentinel
  apart: one device read per step, which is what graphs remove.
- Keeping the ranges a capture saw on pool tensors: wrong once the values
  change; shown by a test in which the stale range lets the embedding
  kernel read out of bounds (a CUDA device-side assert).
- A conditional node (CUDA graph `if`) for guards: PyTorch does not expose
  it, and the failure path still has to stop before any commit.

**Consequences.** On the X7 harness with the in-process CUDA worker (RTX
5070, 100 steps per workload, transformers unpatched), every workload's
losses and final parameters under `reflop.capture` and `reflop.gcapture`
with graphs on are the same bits as eager and as with graphs off. Every
Hugging Face program under gcapture is recorded with only its guards as
cuts (1 or 2 cut groups). Per step, tiny Qwen-style decoder (4 x 128
tokens, 300 steps, graphs off -> on): `llm_nomask` 4.67 -> 1.91 ms,
`llm_mask_full` 4.75 -> 2.03, `llm_pad_max` 4.91 -> 2.19,
`llm_pad_bucket32` 5.36 -> 3.18 (4 plans share 2 graphs), and under
`reflop.capture` with the check patched out 5.01 -> 2.24 (0 cuts). Per
execute on the worker, about 1.3 ms instead of 3.7. A step whose shapes
change with its data (`bool_mask`: a loss over `logits[mask]`) has a new
program for most counts; each is now recorded around its `index_put` and
dropped again by the 2-graph LRU, so it took 6.24 ms per step instead of
5.68 over 300 steps (`multiscale` already did this with three sizes). The
Qwen2.5-0.5B LoRA step is not recorded (it would need about 6.9 GB, more
than half the free memory; it is GPU-bound) and stays at 357 ms. More
programs keep graphs, each holding its pool (34-42 MiB for these). New
tests: `test_cuda_graphs.py` (cuts, a failed guard in a graph replay,
an undecidable index check refused on replay), `test_executor_plans.py`
(sentinel, pad and shift ranges, with property tests), `test_guard.py`.

## ADR-126: a handle that is not contiguous is bound as a contiguous copy (GH#218)

**Context.** The wire has no strides, so V4 validates every graph input
as contiguous (ADR-087), and the executor refuses a kernel output whose
strides differ from the validated ones where V5 counted no copy
(ADR-088). E1 bound a handle's tensor as it was. A handle stored with
other strides and then read directly by `clone`, `add` or `neg` gave an
output in the handle's layout, and the execute failed with an E3
`ERROR_INTERNAL`. The nightly sequence fuzzer found it in a stored
transposed output. The real client sends it too: it reads a dense
strided handle through `as_strided`, but binds a handle whose layout has
gaps (`torch.empty_strided((2, 3), (1, 4))`) directly, so `e + 1` on such
a tensor failed after a flush. The issue first agreed on refusing every
non-contiguous handle binding with `ERROR_BINDING`; probing the client
tests showed that this would break working programs (8 tests, 20
bindings: gapped handles bound directly, dense strided ones bound and
then viewed). The user chose on 2026-12-11 to copy instead.

**Decision.**

- For each program, compile() records which graph inputs a node reads as
  a value (`direct`) and which it reads as the `self` argument of
  `as_strided` (`viewed`). An input that is only a graph output is in
  neither.
- E1 binds a handle that is not contiguous (`is_contiguous`, which
  ignores the strides of size-1 dims) and is in `direct` as a contiguous
  copy, the layout V4 validated. One tensor bound to several inputs gets
  one copy, so the kernels see the same aliasing. The copy keeps an
  integer tensor's verified value range (same values). An input read only
  through `as_strided` is bound as it is: the view addresses the handle's
  own storage in the layout the client knows, and the worker checks its
  bounds against that storage. An input read both ways is refused with
  `ERROR_BINDING`; the client never sends it.
- Memory: V5 counts every tensor input's contiguous bytes as live for the
  whole execute, and the handle's tensor was allocated before the
  execute, so the copy is within the peak V5 checked against the device
  and the quota at registration. An out-of-memory error during the copy
  is `ERROR_OUT_OF_MEMORY` at E1.
- Writes: a kernel that writes an argument writes a copy (ADR-058) and
  the commit points every handle that held the original at it. For an
  input bound through a contiguous copy, finish() maps the copy back to
  the tensor the handle holds before the commit, so the write is not
  lost; the handle then holds a contiguous tensor.
- Buffer donation (ADR-120) never writes the copy: no handle holds it.
  The CUDA graph cache treats a copied input as changing on every execute
  and copies it in.

**Alternatives.**

- Refusing a non-contiguous direct binding with `ERROR_BINDING` (the
  issue's first option): breaks the client's gapped tensors, which work
  for most ops today, unless the client also copied them first.
- Refusing at E1 and making the client lay out gapped handles itself:
  two changes, and older clients keep failing.
- Strides on the wire (ADR-087's alternative): closes every case, but
  changes the protocol and V4.
- A separate slot so that an input read both ways gets its own tensor
  for `as_strided` and a copy for the direct reads: more invasive for a
  request only a protocol-level client sends.

**Consequences.** The real client's gapped tensors run every op, and a
protocol-level request that binds a stored non-contiguous output runs
with the values PyTorch gives, instead of an internal error. Such a
binding costs one device copy per execute; contiguous handles and those
read through `as_strided` cost one `is_contiguous` per binding. The E3
check of ADR-088 still guards every kernel output. New tests:
`test_noncontiguous_binding.py`, the batch_norm write through a copy in
`test_in_place_writes.py`, the CUDA graph case in `test_cuda_graphs.py`,
`test_remote_strides.py`, and `corpus/seq/noncontiguous-handle-binding.bin`.

## ADR-127: fused optimizers take a tensor learning rate (GH#190)

**Context.** `torch.optim.Adam`, `AdamW`, `SGD` and `Adagrad` with
`fused=True` call the `tensor_lr` overload of their fused kernel when
`lr` is a tensor (`aten._fused_adam_.tensor_lr` and the others). The
client mapped only the `.default` overloads to `reflop.fused_*`, so the
`tensor_lr` call fell back to the Guest's CPU: every parameter, gradient
and state was fetched, updated on the CPU and uploaded again, each step.
The step read values, so `reflop.capture` refused it, although the Guest
guide recommends a tensor learning rate for capture. PyTorch's CPU
`tensor_lr` kernels read `lr` with `item()`; its CUDA kernels read it on
the device as one float32: they refuse another dtype but do not check
the size, so an empty `lr` reads past its storage (probed on CUDA with
PyTorch 2.15).

**Decision.**

- Four new ops, `reflop.fused_{adam,adamw,sgd,adagrad}.tensor_lr` (ids
  598-601), the `.default` schemas with `Tensor lr`. The worker runs them
  with the same natives as `.default`, which pass `lr` through to
  `torch._fused_*_`; the cost function and the copies of every list
  (ADR-079) are the same.
- V4 requires `lr` to be a tensor of exactly one float32 element and
  refuses a scalar graph input bound to it, which would reach the kernel
  as a Python number.
- The ops are not `inplace` (ADR-120): like `.default`, they write copies
  and return them.
- The client sends a one-element float32 reFLOP tensor `lr` as it is, so
  the step reads nothing. A CPU tensor, another dtype or size, or a server
  without the new ops (`op_enabled`) gets the `.default` op with
  `float(lr.item())`: one read per step for a reFLOP tensor, but no CPU
  fallback.

**Alternatives.**

- Reading `lr` on the client and sending the `.default` op, with no new
  ops: no CPU fallback, but one read per step, so `reflop.capture` still
  refuses the step. Rejected by the user.
- Casting a float64 or bfloat16 reFLOP `lr` to float32 on the server
  before the op: no read, but a rate PyTorch's own CUDA kernel refuses;
  the read keeps the result exact.

**Consequences.** A fused optimizer with a tensor learning rate runs on
the server, replays under `reflop.capture`, and a schedule that sets the
rate in place (`lr.fill_`) needs no re-capture. A Guest that uses these
ops needs a reflopd that has them; with an older one the client falls
back to the float path. New tests: the four `tensor_lr` parity seeds
(strict, `parity.py`), the bad-`lr` cases in `test_kernel_bounds.py`,
`test_fused_tensor_lr_refuses_a_scalar_input` in `test_corpus.py`, the
`FUSED` grad_scale seeds in `test_in_place_writes.py`, and
`test_fused_tensor_lr_*` in `tests/e2e/test_features.py`.

## ADR-128: a foreach node counts once per tensor toward the graph size (GH#219)

**Context.** ADR-076 records a captured program as a CUDA graph only if it
has at least 32 nodes (`MIN_NODES`): under that, the replay saves too
little launch work to pay for the copies around it. Since ADR-118 an
optimizer step is a few foreach nodes over all the parameters instead of
a few nodes per parameter, so small models fell under the limit. The live
suite's captured autoencoder step (momentum SGD, 8 parameters) became
programs of 26 and 20 nodes, which were not recorded, and the step got
slower than with the 0.7.3 client. Each foreach node still launches about
one kernel per tensor, so the node count no longer measured the launch
work a graph saves.

**Decision.** When the worker checks a program against `MIN_NODES`, a
node whose op is an `aten._foreach_*` op counts as the length of its
longest list of tensors (at least 1); every other node counts as 1. Only
that comparison changes. The memory limits, the BUSY rule, the cut limits
and the timed trial (a graph is kept only if it is at least 3 % faster)
are the same, so a program the weighting lets through is still dropped
when its graph is not faster.

**Alternatives.**

- Lowering `MIN_NODES`: also lets through small programs with no foreach
  node, where the trial costs more than it gains. Rejected by the user.
- Making every program with a foreach node eligible: a foreach node over
  one or two tensors saves no more than any other node. Rejected by the
  user.

**Consequences.** The autoencoder step is recorded again. In
`benchmark/per-latency` at RTT 0, captured, batch 32 (RTX 5070), it went
from 0.374 to 0.276 ms per step when the loss is read every 20 steps and
from 0.302 to 0.253 ms every 100 steps, the 0.7.3 client's 0.25-0.27 ms.
MLP, CNN and ResNet-18 have 32 nodes or more anyway and are recorded or
refused as before. New test:
`test_foreach_optimizer_step_stays_eligible_for_a_cuda_graph` in
`tests/e2e/test_features.py`.

## ADR-129: large `torch.unique` runs on the server as existing ops (GH#199)

**Context.** `aten._unique2` (`torch.unique`) and
`aten.unique_consecutive` are not in the opset, so the client ran them on
its CPU: it fetched the input and uploaded every output. A census of the 65
programs in `research/network-latency/phase0` found `_unique2` to be the
only op that still falls back to the Guest, and its outputs are used on the
server (as an index), never read. Keeping the outputs on the Guest
(ADR-034 placement) would therefore save nothing.

**Decision.** `decomp.py` rewrites both ops with ops the opset has: `sort`,
a comparison of neighbours, `nonzero` (the two-phase form of ADR-012, whose
count is the one read), `cumsum` for the inverse and `index_select` for the
values. Each NaN is a run of its own and NaN runs are numbered in input
order, as in PyTorch. The rewrite applies only from
`decomp.UNIQUE_SERVER_MIN` (16384) elements up. Below that the old
fallback is faster on a fast link, so it stays. `unique_consecutive` with
`dim`, the legacy `aten._unique`, `unique(dim=...)` and complex inputs keep
the fallback.

**Alternatives.**

- Always rewriting: about 0.4 ms slower per call below 16k elements on
  loopback (the census `shapes:unique` step went from 2.8 to 3.2 ms at RTT
  0 and from 23.5 to 24.2 ms at RTT 20). Rejected by the user in favour of
  the size gate.
- New worker ops (`unique_count`, `unique_static`): fewer recorded ops,
  but new opset surface for no measured gain. Rejected by the user.
- Keeping the outputs on the Guest (ADR-034): the census found no program
  that reads them.

**Consequences.** Both paths make one blocking read. Per call on loopback
(in-process, CUDA, int64 with `return_inverse`): 1.27 to 1.06-1.21 ms at
16384 elements, 1.64 to 1.14 ms at 64k, 4.5 to 1.2 ms at 262k and 111 to
4.0 ms at 4M. Over a slower link the gain grows, because the input and the
outputs no longer cross it. Two results can differ from a native CPU run.
Which of -0.0 and 0.0 stands for their run follows the server's sort,
which on CUDA picks +0.0. On a CPU server, native unique numbers NaN runs
in an order of its own at large sizes, and the rewrite numbers them in
input order. Below the threshold results are as before. New tests in
`tests/client/test_sync_trace.py`.

## ADR-130: four CUDA graphs per session, the extra two inside the quota (GH#203)

**Context.** ADR-076 keeps at most 2 CUDA graphs per session and drops the
least recently used. A captured step whose shapes cycle has one program
per shape: a CNN trained at three image sizes, a decoder with sequences
padded to four length buckets. With 2 slots, a new shape dropped a graph
that was needed again a step later, and the program was recorded again,
up to `MAX_TRIES` times, then left on the normal path for good. A graph's
memory pool is reserved, not allocated, so the per-capture quota check
(`memory_allocated + need <= quota`) does not see the pools of the graphs
already held.

**Decision.** `MAX_GRAPHS` is 4. Before recording, the worker drops least
recently used graphs while 4 are held, or while 2 or more are held, the
Guest has a device memory quota, and the allocated memory plus every held
graph's pool (`Entry.held`, the reserved memory its capture added) plus
the new graph's need exceeds that quota. With 0 or 1 graphs held, the
rules are those of ADR-076, so nothing that was recorded before is
refused now.

**Alternatives.** Each was measured (in-process CUDA worker, RTX 5070,
2000 steps unless noted) and dropped:

- Admit a new graph only if its program recurs at least twice as often as
  the least recently used graph's, or that one is stale: `bool_mask` (a
  loss over `logits[mask]`, about 20 programs) went from 35 to 26 drops,
  with no change in step time.
- No new try after a drop by the LRU: half the drops, no change in step
  time.
- Record only programs that recur at least every 16 executes: the common
  mask counts recur that often, so the drops stayed.
- 8 graphs: no gain over 4 on these workloads.
- 4 graphs without the quota rule: a session could hold 4 pools outside
  its quota instead of 2. Rejected by the user.
- Leave as is.

**Consequences.** Per step, graphs off / 2 graphs / 4 graphs:
`multiscale` (three sizes) under `reflop.gcapture` 0.85 / 0.61 / 0.44 ms
and under `reflop.capture` 3.70 / 3.40 / 3.21 ms; `llm_pad_bucket32`
(four length buckets, 1000 steps) under gcapture 5.90 / 4.07 / 3.18 ms.
`mlp` and `llm_nomask` (one program) are unchanged. Steps with dozens of
shapes are about the same as with 2 graphs and still 2-6 % slower than
with graphs off (`bool_mask`, `llm_pad_longest`): each program is
recorded at most twice, but recurs too rarely to pay back the recording.
A session can hold twice as much graph memory as before when it has no
quota, or when the quota has room (34-56 MiB per graph in these
workloads). New tests in `tests/security/corpus/test_cuda_graphs.py`.

## ADR-131: Dataset push: chunks stored off the read loop, read and hashed ahead on the Guest (GH#206)

**Context.** U1.1 (ADR-121) asked whether dataset pushes, like tensor
uploads, run below a fast link. Measured on one machine with a throwaway
reflopd and no proxy, a 1 GiB pack (4 MiB chunks) pushed in 1.93 s, about
4.4 Gbit/s; 256 tensors of 4 MiB uploaded at 10.4–10.9 Gbit/s on the same
machine. The chunks took 1.5 s and the commit 0.43 s (its whole-shard
SHA-256). Two serial loops set the pace:

- reflopd stored each chunk on the connection's read loop: `PutChunk`
  hashes it and writes it to disk, and only then is the next frame read,
  decrypted and decoded.
- The Guest's main thread spent 1.5 s of CPU per GiB: reading each chunk,
  its SHA-256 (0.39 s), an `Envelope(pack_chunk=...)` built around the
  bytes (two copies, 0.23 s), serialization (0.08 s) and the TLS writes.

Either fix alone gained little, because the other loop still set the pace.
The reflopd change alone measured 4.5 Gbit/s.

**Decision.**

- reflopd. A connection's dataset requests (`PackBegin`, `PackChunk`,
  `PackCommit`, list, delete) go to one goroutine of its own (`dataLoop`,
  started by the first one) through a queue of 2, so the read loop goes on
  to the next frame while a chunk is hashed and written. They are served in
  the order they arrived, as before. A chunk longer than the store's chunk
  size is refused before it is queued. When the queue is full, the read
  loop waits. The identity is checked again before each queued request
  runs, and a revoked one ends the connection. When the connection closes,
  queued requests are dropped, and a push run again resumes from the
  chunks the store has.
- Guest. `reflop data push` reads and hashes the next two chunks on one
  helper thread (file reads and hashlib release the GIL), and encodes each
  chunk's frame by hand (`connection.pack_chunk_frame`, through
  `Connection.pack_chunk`) like ADR-121's uploads: the envelope and
  `PackChunk` fields, the data field's length prefix, then the chunk's
  bytes, written without joining them. The frame parses to the same
  message as the one built and serialized. This is a second hand-encoded
  message type; the user chose it over keeping one.

**Alternatives.**

- No change, closing the issue as measured: pushes stay at 4.4 Gbit/s.
- The reflopd queue alone: 4.5 Gbit/s, no gain.
- The Guest change alone: 6.1–6.6 Gbit/s; reflopd's read loop then sets the
  pace.
- A deeper queue in reflopd: 1 and 4 measured the same as 2.
- Dropping the commit's whole-shard SHA-256, now 44 % of a push: it binds
  the blob to the manifest, and stays.

**Consequences.** The same machine, 1 GiB pack, median of 3:

| reflopd / Guest | time | Gbit/s | CPU per GiB: Guest main thread / reflopd |
|---|---|---|---|
| before / before | 1.93 s | 4.45 | 1.5 / 1.5 s |
| after / before | 1.90 s | 4.5 | 1.5 / 1.5 s |
| before / after | 1.30 s | 6.6 | 0.2 / 1.45 s |
| after / after | 0.99 s | 8.7 | 0.2 / 1.37 s |

The commit is 0.44 s of each. Tensor uploads are unchanged. The wire
protocol and every check in the store are unchanged. A connection can now
hold up to three chunks plus the frame being read instead of one frame:
12 MiB plus the frame at the default 4 MiB chunk, and at most 1.5 GiB plus
the frame when the Owner raises `upload_chunk_bytes` to its maximum. The
push holds two chunks read ahead. New tests: the Go test
`TestDatasetChunksAreStoredOffTheReadLoop`, and in
`tests/client/test_transfer_copies.py` the frame test and a push through a
fake server.


## ADR-132: `reflop test` has a workload for reflop.gcapture (GH#194)

**Context.** None of the ten `reflop test` models (ADR-064) reads a device
value in its step, so the test never covered `reflop.gcapture` (ADR-124):
its guards, and the replays sent before their guards are confirmed. Most
Hugging Face decoder models do read one. With an `attention_mask`,
transformers checks on the host whether the batch has any padding, and
`reflop.capture` refuses such a step. A Guest who trains one of those had
no test that matched their step.

**Decision.**

- testzoo has an eleventh workload, `padded`: the 4-layer GPT of `gpt`, on
  right-padded batches (token 0 is padding, rows of 32 to 128 tokens, label
  -100 on padding). Its forward reads `(idx != PAD).all()` on the host and
  takes either the causal path or attention with a padding mask, as
  transformers does. Row 0 of every batch is padded, so the step always
  takes the masked path.
- `Workload.guarded` marks it. `reflop test` wraps a guarded workload's
  step in `reflop.gcapture` instead of `reflop.capture` and names the
  wrapper in its output. The native baseline runs the same step with plain
  PyTorch, so it pays the same read as a device sync.
- The batch stays the same on every step, so the guard holds on every
  replay. Real padded training also takes the masked path on nearly every
  batch. The cost of a failed guard (an eager step) is not part of the
  score.
- `ZOO_VERSION` stays 1. The ten existing models compute what they did
  before (`SelfAttention` and `Block` take an optional mask that only
  `padded` passes), and a new name gets a cache key of its own, so the
  cached baselines stay valid.
- An older reflopd refuses the unknown name with `ERROR_PROTOCOL`. The
  client then prints the times without a score and asks for an update.
  This matches how it treats a reflopd without native baselines.

**Alternatives.**

- Alternating padded and unpadded batches, so that guards fail and plans
  are replaced during the test. The score would then mix replays with eager
  steps and depend on the alternation chosen. The replan path is covered by
  `tests/client/test_gcapture.py` and the X7 study.
- Running every workload under `reflop.gcapture`. On a step without reads
  it does the same as `reflop.capture`, minus the attention trial, and
  would change the existing scores.
- Bumping `ZOO_VERSION`: every Owner would measure all baselines again for
  no change in the models.

**Consequences.** On an RTX 5070 with the Guest on the same machine, batch
32, `padded` kept 94% of native speed (6.32 against 5.91 ms per step), 93%
uploading each batch and 25% eager. On the server's CPU at batch 8 it kept
89%. `reflop test --all` took 37 s there with eleven models. The new test
`test_guarded_workload_replays_under_gcapture` checks that the workload
runs under `reflop.gcapture` and that every replay checks its guard and
none fails.

## ADR-133: BatchNorm running statistics are copied together (GH#209)

**Context.** A training-mode BatchNorm writes its running mean and
variance, so the worker runs it on copies (ADR-058). Each copy was a
`clone()` at its node: two allocations and two kernel launches per
BatchNorm layer, 42 for ResNet-18, every eager step. A CUDA graph replay
does not pay them, an eager step does.

**Decision.** `writes.precopied` lists, per BatchNorm node with a literal
true training flag, the graph inputs it writes that no earlier node wrote.
`Executor.compile` groups the BatchNorm nodes of each run of nodes without
a runtime check and gives the first node of the run every such input of
the run. That node allocates them with `empty_like` and copies them in one
`torch._foreach_copy_`. Each later node takes its ready copy only if the
tensor in its argument is the very tensor the copy was made from;
otherwise it clones as before. A runtime check ends a run, because a
recorded program is cut into CUDA graphs only there, so a run never spans
two graphs. An input that some node may donate (ADR-120) is left out and
copied at its own node. V5 charges these copies from the start of the
execute instead of at their nodes.

**Alternatives.**

- One `_foreach_copy_` for the whole program: it would cross the cuts of
  a captured program and copy before a runtime check that might refuse
  the execute.
- Keeping the statistics in place (no copies): it breaks checkpoint cuts
  and failed executes (ADR-058).

**Consequences.** Shuffled replay of the recorded workloads, `main` against
this change, 6 rounds (16 more for the CNN), RTX 5070: ResNet-18 eager
reading every step −2.5 % step time, every 20 steps −0.6 %; U-Net eager
every step −0.9 %; captured ResNet-18 and U-Net ±0.3 %; the CNN (two
BatchNorm layers) within noise. On the CPU, copying 2 tensors took
5.6 µs against 5.69, 6 tensors 9.8 µs against 16.2, 42 tensors 52 µs
against 114. A program's V5 peak can be up to the size of its running
statistics higher than before, which for BatchNorm is two vectors of the
channel count per layer. `test_in_place_writes.py` checks that a run's copies
are made in one launch, that a runtime check ends a run, and that V5
charges the copies from the start.

## ADR-134: small replaced tensors are let go of when the step can pay for it (GH#210)

**Context.** `Executor.release_overwritten` (ADR-123) lets go of a
handle's old tensor before an execute that rebinds the handle without
reading it, but only from `DONATE_MIN_BYTES` (1 MiB) up. A captured LoRA
step of Qwen2.5-0.5B (batch 4 × 512, gradient checkpointing, RTX 5070)
rebinds 337 fp32 adapter gradients, about 33 MiB in all, each under
1 MiB. They stayed allocated next to the new ones, so the step peaked
at 4741 MiB against 4707 natively. Lowering the floor to 0 closed the
gap, but made the small recorded steps 1.7–3.0 % slower at a read
every step (CNN, LoRA, MLP, ResNet-18, attention, BiLSTM; 8 shuffled
rounds). Most of that cost was the scan over every handle that proves
no other handle holds the tensor, not the release itself
(`GraphCache.released` takes 1–3 µs).

**Decision.** A tensor under `DONATE_MIN_BYTES` is let go of when the
program's previous execute took at least `SMALL_RELEASE_US` (400 µs) per
such tensor, so releasing costs at most 0.1 % of it. Each one costs about
0.4 µs, net of the work the commit no longer does. `Program.last_us`
holds the duration the previous execute reported (host time from the
start of the execute to its result, replays included). A program's first
execute releases no small tensor. A small tensor also needs to be alone
on its storage and to have no reference besides the handle table:
`sys.getrefcount` against the count measured at import (`_ALONE_REFS`).
That rules out another handle, a CUDA graph or any other holder without
the scan. Tensors of 1 MiB or more take the path ADR-123 gave them. A
failed execute loses the released handles as before.

**Alternatives.**

- Floor 0 for everything: native parity, 1.7–3.0 % slower small steps.
  Scrapped.
- Small tensors only when the step is bound by the device, judged by how
  long the last read waited (`HostWait.last_s`). That signal never fires
  for the LoRA step: its read waited 9.5 ms of a 338 ms step. On the
  recordings the longest wait was 47 ms.
- A threshold per program computed at compile time from the graph: it
  would guess at a step's length that the previous execute measures.
- Leaving the 33 MiB (0.7 % of the peak) and documenting it.

**Consequences.** Qwen2.5-0.5B LoRA, captured, batch 4: 4741 → 4707 MiB
from step 4 (native 4707), 338.4 ms a step both ways, the same losses. At
batch 1 without checkpointing (68 ms a step, 135 ms needed) nothing small
is released and the step stays 33 MiB above native. Shuffled replay of the
22 recorded workloads, `main` against this change, 6 rounds: within noise,
because no steady-state step is long enough (GPT needs 20.8 ms for its
52 small gradients and takes 6.5). The outliers re-run for 10 rounds
were within ±0.6 %, and on the captured CNN `release_overwritten` took
35 ns longer a call (4.0 µs). `test_release_overwritten.py` checks that a
small tensor is released after a long enough execute and kept after a
shorter one, and kept while another handle, a view or any other reference
holds it.

## ADR-135: sort.stable, bincount and histc (GH#240)

**Context.** `torch.sort(stable=True)`, `torch.bincount` and `torch.histc`
fell back to the client CPU. `sort.stable` is a plain sort. The other two
need more. `bincount`'s output length is the largest value plus one, which
only the data knows. `histc` computes each element's bin from its value,
and PyTorch's CPU kernel does that in the input dtype and clamps only the
bin that equals `bins`. In float16 and bfloat16 the bin index rounds, and
with enough bins (from 259 in bfloat16) it lands past the end: the kernel
writes outside its histogram. A range that is too wide for
the dtype overflows the width to infinity, and one that rounds to a single
value makes the width zero; both give NaN or out-of-range bins, which C++
casts to an int64 without a defined result. PyTorch's CUDA kernel refuses
float16 and bfloat16. It widens a constant input's range by 1 in float32,
which rounds back to the value past 2^24, and then bins with a zero width.

**Decision.**

- `aten.sort.stable` (602) is tier 0 with the sort cost.
- `aten.bincount` (603) is `DDS` and `CLIENT`. The client sends two
  natives. `reflop.bincount_size(t, minlength)` (605) returns
  `max(t) + 1` clamped to at least `minlength`, after the E2 check that
  every value lies in [0, INT64_MAX), and the client reads it, one round
  trip as for `nonzero` (ADR-012). An empty input needs no read: the
  length is `minlength`. `reflop.bincount_static(t, weights, size)` (606)
  is `IDX` and `ALLOC`; E2 checks every value lies in [0, size) before it
  runs. It is `torch.bincount` with `minlength=size`, except on the CPU
  with weights, where `scatter_add_` is faster (4.0–8.6 ms against
  5.3–11.2 at 10^7 values), and on CUDA past 2^31 bins. PyTorch's CUDA
  kernel recomputes each bin as `value * size / size` in int64; past
  about 3.04e9 bins that product overflows for values in range, and the
  bin goes negative: an atomic add before the output. `scatter_add_`
  indexes with the value itself. The values must be a 1-D integer tensor other
  than bool; the output dtype follows PyTorch (int64 without weights, float32
  for float32 weights, else float64; int64 for an empty input).
- `aten.histc` (604) is `ALLOC` and `RESTRICTED`. Float16 and bfloat16
  are binned in float32 and the counts cast back, on both devices. The
  worker refuses integer and bool inputs, which CUDA would bin and CPU
  refuses. For the arithmetic K the kernel uses (float32, or float64 for
  float64 input), V4 refuses more than 2^20 bins (2^40 for float64), a
  range that is not finite or not increasing in K, a width that is not a
  normal number of K, and a width times bins above half of K's largest
  value. Under those limits `(x - min) * bins / (max - min)` is less than
  `bins + 1` for every x in the range, so the bin after the kernel's clamp
  is in bounds (the proof is in `validators.py`). When `min == max`, E2
  measures the data's range with `aminmax`, widens a constant input the
  way the CPU kernel does (one ulp, or 1 if that is wider), and checks the
  result the same way.

**Alternatives.**

- No size native: the client reads `max()` with an existing op and
  sends `bincount_static`. The read then carries no check that the values
  are non-negative, and an empty input needs its own path.
- Keep `bincount` on the client CPU, as before.
- Refuse more than 2^31 bins instead of the CUDA `scatter_add_` path:
  simpler, but it refuses calls that run correctly another way.
- histc on float16 and bfloat16 in the input dtype, refusing more than
  256 or 2048 bins: matches PyTorch's CPU counts but keeps its rounding,
  and CUDA refuses those dtypes anyway.
- A clamp of the bin index inside our own histc kernel: a new kernel to
  keep in step with both of PyTorch's, against limits on arguments only.

**Consequences.** All three run on the server. `bincount` on a non-empty
tensor costs a round trip. `histc` on float16 and bfloat16 can return
counts that differ from PyTorch's CPU kernel at bin edges; they are the
float32 counts. A `histc` call PyTorch runs with a range or a bin count past the
limits is refused with a message that names the limit. The PyTorch bugs are
tracked in an `external` issue. `test_histc_bincount.py` runs every refused case, the
bfloat16 and float16 1024-bin case and a constant input past 2^24 on CPU
and CUDA; a test lowers the CUDA threshold and checks the bincount kernel does
not run past it; `test_bincount_e2e.py` checks the single read and the fallback
on a server without the natives.

## ADR-136: LoRA training at native VRAM: unread outputs freed, GQA on reflop.sdpa, `__torch_function__` in backward (GH#254)

**Context.** Qwen2.5-0.5B LoRA training (`benchmark/llm-lora`) peaked
420–485 MiB above native PyTorch on the same GPU, eager and captured. Two
causes, found from CUDA memory snapshots of a local session:

- The executor freed a slot after its last reader, but an output that no
  node reads and the graph does not return stayed in the session's slot
  table until the execute ended. Under activation checkpointing,
  `native_dropout`'s bool mask is such an output: the forward runs under
  `no_grad`, so nothing reads it, and 24 layers' masks accumulated
  (144 × 1.75 MiB and 24 × 9.5 MiB at batch 4). `cost.analyze` already
  counts these outputs as freed at once, so the real peak was above the
  one V5 planned.
- transformers 5 passes `enable_gqa=True` to SDPA for grouped-query models
  (Qwen2.5: 14 query heads, 2 key/value heads). ADR-070 left GQA to PyTorch's
  math decomposition, which keeps the (B, H, L, S) scores: 24 × 14 MiB
  without checkpointing at batch 1.

Moving GQA onto `reflop.sdpa` exposed a third problem. With non-reentrant
activation checkpointing, the backward reran the block on PyTorch's autograd
thread and `torch.utils.checkpoint` refused it: the recompute saved the
decomposition's tensors, the forward had saved `reflop.sdpa`'s. A reFLOP
backward ran through `_disabled_torch_function_impl`, and the autograd engine
copies that thread-local state to its thread, so Python code there skipped
`RemoteTensor.__torch_function__` and every path that lives in it. Models
without GQA already failed this way under non-reentrant checkpointing.

**Decision.**

- `Executor.compile` adds each node's unread outputs to the slots it frees
  after the node runs, as `cost.analyze` charges them. Fewer live references
  can only let more buffer donations (ADR-120) through; the dropped output is
  never read, so that is safe.
- `enable_gqa=True` runs on `reflop.sdpa`: key and value are repeated to
  the query's heads with `expand` and `reshape`, which is `repeat_interleave`
  on dim 1, PyTorch's own GQA. The client records it; the wire, the
  worker and the opset do not change. Query heads must be a multiple of the
  key/value heads, as PyTorch requires.
- On torch 2.13 and later, `backward()` and `autograd.grad()` on reFLOP
  tensors skip one `__torch_function__` hop
  (`torch._C._skip_one_hop_torch_function`) instead of disabling it, so the
  autograd thread keeps it. `Tensor.backward` is mapped to
  `torch.autograd.backward` first, since its body is a second hop. On older
  torch the backward runs as before, and GQA keeps the decomposition there.

**Alternatives.**

- Free unread outputs in the kernel wrappers, or not store them: more
  paths to change (SIMPLE, SIMPLE_MULTI, FULL, write-backs), for the same
  result.
- GQA as a worker-side option of `reflop.sdpa`: new op arguments and
  validators for something the client can express with two views.
- Decompose SDPA whenever saved-tensor hooks are active (inside a
  checkpoint): consistent, but every checkpointed model would lose
  `reflop.sdpa`, and the other `__torch_function__` paths (RNNs,
  determinism) would still differ in a recompute.
- Rebuild the body of `torch.autograd.backward`/`grad` around the private
  `_engine_run_backward` to support torch before 2.13: fragile across
  releases.

**Consequences.** LoRA on Qwen2.5-0.5B (RTX 5070, local session, LoRA
dropout 0.05) peaks at native VRAM: 4707 MiB at batch 4 with gradient
checkpointing, eager and captured (native 4707), and 3038 MiB at batch 1
without (native 3037; captured 3071, the known batch-1 capture overhead).
Steps are faster: batch 4 captured 352 → 266 ms, eager about 1015 → 880 ms.
Inside `reflop.capture`, a GQA call is now an attention signature, so the
ADR-072 trial times it once. Custom Function backwards, hooks and checkpoint
recomputes on the autograd thread now go through `__torch_function__`, as
their forward did. Tests: `test_executor_plans.py` (unread outputs freed),
`test_sdpa.py` (GQA on one node, non-reentrant checkpoint with and without
GQA).

## ADR-137: runtime checks that guard only a CPU kernel

**Context.** `aten.grid_sampler_2d_backward` on the CPU, with border or
reflection padding, ended the worker on a grid holding NaN, or with
reflection padding ±inf, including a finite value that overflows to ±inf
when the kernel scales it to the input size. The CUDA kernel runs the same inputs. A runtime
check makes its node a full plan instead of a simple one. On CUDA it
also cuts a captured program into separate graphs (`cudagraphs.cut_nodes`)
and ends a run of BatchNorm copies (ADR-133). A check that only matters
on the CPU would then cost CUDA sessions.

**Decision.** The op's validator `grid_sampler_backward` refuses, at E2
with `ERROR_RUNTIME_CHECK`, a CPU grid with any NaN or infinite value under
border padding, and under reflection padding any coordinate that is NaN or
infinite once scaled to the input size as the kernel does it (its formula
for each `align_corners`, in the grid's dtype: float16 and bfloat16 round
the scale and each step to that dtype, as the kernel does). This covers every interpolation mode.
Zeros padding and empty grids are not read. A large finite value that
stays finite once scaled is clipped safely and runs. `validators.CPU_ONLY` lists
runtime validators that guard only a CPU kernel. `has_runtime(op, device)`
reports them only for a CPU device, and `Executor.compile` passes the
session's device. A CUDA plan for the op stays a simple node and is
captured as before. The validator also returns early for a tensor that is
not on the CPU.

**Alternatives.**

- Run the check on every device: correct, but each backward of
  `grid_sample` would cut a captured CUDA program, for a kernel that is
  safe there.
- Replace NaN with a number before the kernel: it changes results that
  CUDA computes without it, and copies the grid.
- Refuse only the exact inputs that fault (bilinear, NaN after clipping):
  nearest and bicubic clip NaN to 0 today, but checking every mode does
  not depend on that staying true. Border padding clips ±inf safely, and
  refusing it too keeps the rule one sentence. A finite grid is the only
  input PyTorch's documentation describes.

**Consequences.** CUDA sessions see no change in behavior, plan shape or
speed. On the CPU, the backward of `F.grid_sample` with border or
reflection padding reads its grid once more, and a non-finite grid is
refused instead of ending the worker. Under reflection padding the check
scales the grid once more (one copy of each coordinate). `test_corpus.py`
runs the faulting inputs, including values that overflow when scaled, on
both devices: refused on the CPU, run on CUDA. The CUDA kernels go out of
bounds on another input, a coordinate that reaches 2^31 under zeros padding;
ADR-179 clamps it.

## ADR-139: CPU grid_sampler_2d in a wider dtype when its index cannot reach

**Context.** PyTorch's vectorized CPU kernels for `grid_sampler_2d` and its
backward (`GridSamplerKernel.cpp`) index the input with an integer the
width of the input dtype: int16 for float16 and bfloat16. An input plane
of more than 32768 elements wraps the offset, and so does gathering a
strided grid whose width stride passes about 2000. PyTorch falls back to
a scalar path for large offsets only for float32. Under border and
reflection padding the kernels also clip each coordinate to `size - 1`
rounded to the input dtype and then skip the bounds mask; where `size - 1`
is not exact in the dtype it can round up to `size` (from width 260 in
bfloat16, 2052 in float16, past 2^24 in float32). The forward then reads
outside the input, and the backward adds outside `grad_input`: the worker
returned wrong values or aborted with heap corruption. The 3-d CPU kernels
are scalar with int64 offsets and check every index, and the CUDA kernels
check bounds.

**Decision.** On the CPU, `execute.KERNELS` runs both ops through
`cost.grid_sampler_dtype`. When the kernel can index the input in its own
dtype, the op runs unchanged. Otherwise the worker copies the tensor
arguments to float32 (float64 for a float32 input), contiguous, runs the
kernel there, and rounds the results back to the input dtype. float16 and
bfloat16 qualify only when every input offset, `grid.stride(2)` times 63
(wider than any vector of halves) and `H * W - 1` fit int16, and, under
border or reflection padding, `H - 1` and `W - 1` are exact in the dtype.
float32 qualifies when, under those paddings, they are exact in float32.
`cost.WORKSPACE` charges the copies when the decision is to widen.

**Alternatives.**

- Refuse these inputs: a 260-wide bfloat16 image is ordinary, and the
  program sampling it would fail.
- Always run float16 and bfloat16 in float32: correct, but it copies
  every call, including the inputs the kernel handles.
- Call the 3-d kernel on a one-deep volume: it is scalar and slower, and
  the backward's output shapes would need reshaping back.

**Consequences.** Inputs the kernel can index run as before, with no copy
and the same results. The others run at the speed of the wider dtype, with
copies V5 counts, and their results are the wider computation rounded
once, which can differ from what the native half kernel would give in
range. CUDA is unchanged. `test_grid_sampler_bounds.py` runs each case
that read or wrote out of bounds and compares it with the wider
computation.

## ADR-138: owner commands start from the settings in force; Level 1 update restarts the service (GH#275, GH#277)

**Context.** `quota set`, `rails set` and `checkpoints on|off` write
`settings.json`, whose entries replace the matching ones in `reflopd.toml`
(a quota per Guest name, the whole `[rails]` and `[checkpoints]`). They
started from `settings.json` or the defaults, so changing one value dropped
every other value set only in `reflopd.toml`. `quota set` with every quota
`unlimited` deleted the stored entry, which let the `reflopd.toml` quota
apply again. Separately, `sudo reflopd --system update` ran as the `reflop`
user like every other `--system` command, so it could not replace the
root-owned service binary, and it replaced the caller's copy when that was
writable.

**Decision.**

- The three commands start from the value in force: `settings.json` if it
  has one, else `reflopd.toml` (`config.LoadFile`), else the default.
  `quota set` stores an empty entry when the result is no quota but
  `reflopd.toml` has one, so the command takes effect. `quota clear` deletes
  what `quota set` stored and says when `reflopd.toml` still sets a quota.
  `rails set` needs `--force` only for a value below the default and lower
  than the value in force, compared as numbers; a value that was already
  below the default was confirmed when it was set.
- `--system update` stays root. It replaces
  `/usr/local/lib/reflop/reflopd`, compares versions against that binary,
  runs its `runtime install` as `reflop` (as `install --system` does), and
  restarts `reflopd.service`. Without root it refuses and names the sudo
  command. The runtime it installs is the one `serve` picks: over the GPUs
  in `[devices] cuda` or the unit's `--gpu`, and `REFLOP_RUNTIME_VARIANT`
  or `--variant`. The old binary is read before the swap; if the runtime
  install or the restart fails, or `status` does not report the new version
  within two minutes, the old binary goes back and is restarted. To ask
  for that status, root accepts the `reflop` account behind the control
  socket on the Level 1 layout only; every other client still accepts only
  its own uid or root (root controls the `reflop` account anyway). The new
  binary gets the unit's `--gpu` only if its `runtime install --help` lists
  the flag, so a downgrade to a release without it still installs.
- A reflopd holds a shared `flock` on `.<id>.inuse` next to the runtime it
  serves, for its whole life. `runtime prune` removes a runtime only under
  an exclusive non-blocking lock on that file, so it never removes one a
  daemon runs, whatever that daemon's flags were.
- An unreadable `usage.json` (GH#273) is moved aside only after the rebuild
  from the audit log succeeded; a partial read of the log stops the start
  and leaves the file. The copies keep per-Guest totals after
  `users delete`, like the audit records ADR-101 keeps, and are deleted
  after the same `[audit] retention_days`.

**Alternatives.**

- Write the merged result into `reflopd.toml`: the file is the Owner's,
  with their comments, and reflopd never writes it.
- Have `quota clear` store an empty override: then `clear` would hide a
  quota the Owner can still see in `reflopd.toml`. Saying so leaves the
  file in charge of what it sets.
- Leave `--system update` to a manual `install --system` again: that
  rewrites the unit and user setup for a binary swap.

**Consequences.** A value set in `reflopd.toml` survives every command
that changes another one. A Level 1 update is one command, and the service
runs the new binary and runtime when it returns. Tests:
`TestSettingsCommandsKeepConfigFileValues`, `TestUpdateCheckComparesTheVersion`,
`TestSystemUpdateNeedsRoot`, `TestSystemRefusesRootWithoutTheReflopUser`
(update stays root), `TestFinishLevel1RestoresOnFailure`,
`TestServeChoiceUsesConfiguredGPUs`, `TestRootAcceptsTheSystemServiceAccount`,
`TestHasFlag`, `TestRuntimePruneKeepsARuntimeMarkedInUse`,
`TestOpenRefusesAPartialAuditRebuild` and `TestPruneRecovered`.

## ADR-140: Worker checks for integer losses, copying views and passed-through arguments

**Context.** A review of the worker found three places where the
worker's view of an op differs from what its kernel does:

- The CPU `smooth_l1_loss` and `huber_loss` kernels and their backwards
  compute in the promoted dtype of their tensors and cast `beta` or
  `delta` to it. The meta kernels accept integer tensors. With integer
  tensors, a `beta` below 1 truncates to 0, and the vectorized
  `smooth_l1_loss_backward` then divides by it: SIGFPE, and the session's
  worker is gone.
- `reshape`, `flatten` and `contiguous` are views by schema
  (`is_view`), so V5 counted their outputs as free. Given an input they
  cannot view, such as a transpose, they copy it. A chain of them could
  allocate many times what V5 had counted.
- `conj_physical` of a real tensor returns its argument itself, although
  its schema declares no alias. Buffer donation (ADR-120) and clone
  elision (ADR-122) take an op without an aliasing return to give new
  tensors, so they could write a tensor a handle still held (GH#261).

**Decision.**

- `prechecks.py` refuses the four loss ops at V4 unless the promoted
  dtype of their tensors is floating point. A floating input with an
  integer target still runs, in floating point, as in PyTorch.
- V5 takes a view-by-schema node as a view only when every output's meta
  tensor shares a storage with one of its tensor inputs
  (`cost.views`). Otherwise it counts the outputs as new memory and does
  not keep the inputs alive for them (`alias_last_use`). No view op in the
  opset has a meta override, so the meta storages are PyTorch's own.
- `execute.RETURNS_ARGUMENT` lists the ops whose kernel can return an
  argument though their schema says otherwise; `_fresh` treats them as
  aliasing, so they join their arguments' alias class. A scan of the
  parity corpus found only `conj_physical` (and `native_dropout` on an
  empty tensor, which holds no memory to write).

**Alternatives.**

- Run integer losses in float: PyTorch's own CPU forward kernels refuse
  integer inputs, so nothing a program sends needs them.
- Count every view-by-schema output as a copy: correct, but it overcounts
  every real reshape and would refuse programs that fit.
- Give `conj_physical` a kernel that copies a real input: a copy per call
  for an op whose result is the input; joining the alias class costs
  nothing at run time.

**Consequences.** A program that took integer loss inputs, which the
CPU kernels either refused or crashed on, is refused at V4. A program
whose reshapes copy now needs the memory they use, and may be refused by
a quota it used to pass. `conj_physical` of a real handle is no longer
written in place. A new op that returns an argument without saying so in
its schema needs an entry in `RETURNS_ARGUMENT`. Tests:
`test_integer_losses_are_refused`,
`test_a_floating_loss_with_an_integer_target_still_runs`,
`test_views_that_copy_count_their_output` and
`test_conj_physical_of_a_real_handle_is_not_written`.

## ADR-141: Session attach under the connection's lock; the client's drop, recover and resume paths

**Context.** A review of how sessions attach to connections found one
reflopd race and three client bugs around a dropped connection:

- `clientConn.close` detached the session it saw in `c.session`, once.
  The connection's loop sets `c.session` after `openSession` or
  `resume` returns. When Reload closed a revoked identity's connection in
  that window, the session stayed attached to the closed connection. The
  TTL reaper ends only detached sessions, so nothing ended it, and its
  worker kept its memory. A new session added to `srv.sessions` after
  Reload or Unpair had collected the identity's sessions escaped the
  revocation the same way. `c.session` was also read and written on two
  goroutines without a lock.
- `reflop.recover()` after a drop opened a new session and asked to
  recover the old one, which reflopd still kept for its client: refused
  ("still running"), and `conn.session_id` named the new, empty session,
  so a second `recover()` could not work either (GH#268).
- The client's reconnect spent its one resume on a dial that failed and
  raised the wrong error; it let other threads send before the session
  was resumed; and a request could see a drop before the client had
  decided whether the drop could be resumed (GH#269).
- A `reflop.resume` that failed after the takeover left the objects on
  the closed session's handles, and a damaged copy raised a safetensors
  error instead of `ReflopError` (GH#270).

**Decision.**

- `clientConn` guards `session` with a mutex and a `closed` flag. `close`
  sets the flag and detaches the session under it; `attach` fails once
  the flag is set. A resumed session that cannot attach is detached
  again, for its client or the TTL; a new one is ended, since no client
  knows its id.
- `addSession` registers a session only if its identity is active,
  checked under `s.mu`, the lock Reload holds while it collects the
  revoked identity's sessions. `openSession` ends a refused session.
- In the client, `new_session` after a drop resumes the waiting session
  and closes it with `keep_checkpoint`, as `reflop.resume`'s takeover
  does, before it opens the new one. A failed `recover()` ends the new
  session and names the old one again (`abandon_session`).
- A reconnect counts its resume only after the dial works; a failed dial
  raises `SessionLostError` with its cause. While a reconnect or
  `new_session` opens the session, `_opening` sends other threads'
  requests to `_ensure_open`, where they wait for the reconnect lock.
  The read loop sets `_resumable` and then `closed` under the lock that
  requests register under.
- `reflop.resume` calls `_adopt_new` on any failure after the takeover,
  and turns errors from reading or decoding a copy into `ReflopError`.

**Alternatives.**

- Let reflopd's `RecoverSession` end a detached session of the same
  identity: it would also fix GH#268, but only with a new reflopd, and it
  would give RecoverSession a second job. The client already does the
  same thing for `reflop.resume`.
- Check the identity in `resume` as well as in `addSession`: the session
  being resumed is already in `srv.sessions`, so Reload finds it.
- Keep the resumed session attached and let the next request fail: the
  connection is closed, so there is no next request.

**Consequences.** A session can no longer outlive a closed connection or
a revocation that raced its opening. `reflop.recover()` works after a
dropped connection and can be retried after a failure. A request during
a reconnect waits for it, instead of reaching the new connection before
its session. Tests: `TestResumeOnClosedConnLeavesSessionDetached`,
`TestCloseRacesResume`, `TestAddSessionRefusesRevokedIdentity`,
`test_a_failed_dial_keeps_the_resume`,
`test_requests_wait_until_the_session_is_resumed`,
`test_a_drop_is_marked_with_its_resumability`,
`test_a_new_session_after_a_drop_ends_the_waiting_one`,
`test_a_failed_recover_can_be_retried` and
`test_a_failed_resume_leaves_no_dead_handles`.

## ADR-142: Client recording: CPU fallbacks, capture keys and view writes

**Context.** The 2026-12-13 sweep found five client recording bugs
(GH#264, GH#265, GH#266, GH#267, GH#272):

- A complex op the client runs on its own CPU (polar, a fallback) ran
  inside `__torch_dispatch__`, where PyTorch excludes the Conjugate,
  Negative and ZeroTensor keys. The kernel read a conjugate view's
  memory without the conjugation.
- `reflop.capture` and `reflop.gcapture` keyed a plan on shapes, dtypes
  and types only. A call that changed only `requires_grad`, grad mode,
  reflop autocast or the arguments' session replayed the old plan.
- `pack_padded_sequence` uploaded `batch_sizes`, which PyTorch keeps on
  the CPU, and `pad_packed_sequence` then failed.
- Smaller gaps: an output meta kept a conj or neg bit that the server
  had already resolved; `masked_select` of 0-d tensors; writes through
  `expand` views that broadcast nothing and through `unfold` or
  `as_strided` views of a non-contiguous base; no autocast promote
  policy; no `_batch_norm_with_update`.
- `reflop.dataset(device=...)` used session 0 unless given a
  `torch.device` with an index.

**Decision.**

- `_run_locally` puts the Conjugate, Negative and ZeroTensor keys back
  for the CPU kernel (`_ForceDispatchKeyGuard`). Output metas lose the
  conj and neg bits (`_plain_meta`).
- The capture key adds grad mode, inference mode, reflop autocast and its
  dtype, and per tensor `requires_grad` and the session. `train()` and
  `eval()` stay out: the key cannot see module state, and the guide says
  to capture one step per mode. A call with a CPU argument made under
  `torch.inference_mode()` runs eagerly: recording reads version
  counters, which such tensors lack. A gcapture rerun after a failed
  guard restores the call's inference mode and autocast dtype, and is
  charged to the plan the call replayed. It enters inference mode first,
  because `inference_mode(False)` turns grad mode on, and then restores
  the call's dispatch sets and grad mode.
- `_CPU_OUTPUTS` lists outputs that stay on the CPU after a client CPU
  kernel: `batch_sizes` of the two packed-sequence ops.
- A write through a view of a non-contiguous base scatters
  (`as_strided_scatter`) into the storage the view's offsets address: the
  input of the first of the chain's same-storage steps (slice, transpose,
  unfold and the like) that lead to it, when that input is contiguous at
  offset 0 and has the view's dtype. Inversion then goes on from there,
  so a `conj()` or `view_as_real` step before it is inverted as usual.
  A write through a view whose elements overlap (unfold with a step below
  its size) raises PyTorch's "single memory location" error in both
  scatter paths: PyTorch's own result depends on kernel order, and a
  scatter would give a different one. Strides that interleave without
  overlapping pass; up to 4M elements the check counts distinct offsets,
  and a larger view of such a layout is refused. An empty view always
  passes.
- Autocast registers the CUDA promote list (`AT_FORALL_PROMOTE`): mixed
  floating inputs on the reflop device run in float32, whatever their
  order; float64 inputs and CPU tensors do not count, as in
  `at::autocast::prioritize`, and are not cast. PyTorch raises for a
  float16 input before a float32 one under bfloat16 autocast; reFLOP
  runs both orders in float32.
- `_batch_norm_with_update` records as training batch norm and returns an
  empty uint8 reserve, as the CPU kernel does.
- `session.of_device` resolves an index, a string or a `torch.device`,
  and raises `ValueError` for another device type or a device that is not
  open. `reflop.dataset` and `reflop.numerics` use it.

**Alternatives.**

- Run complex fallbacks after resolving conjugation (`resolve_conj`)
  first: one copy per input, and it misses the Negative and ZeroTensor
  keys.
- Key capture on `train()`/`eval()` by walking modules: the step's
  modules are not known to capture.
- Reproduce PyTorch's result for overlapping in-place writes: it is
  undefined behavior in PyTorch, which raises for most ops on such views.

**Consequences.** Complex ops on the client CPU, packed sequences and the
listed view writes match PyTorch on the CPU. A captured step re-captures
when grad mode, autocast, `requires_grad` or the session changes. A write
through an overlapping view raises where it gave a wrong value. Tests:
`test_complex_ops_on_the_client_cpu_keep_the_conjugation`,
`test_pack_padded_sequence_of_reflop_tensors`,
`tests/e2e/test_capture_state.py` and
`tests/e2e/test_client_recording.py`.

## ADR-143: Repository triage through a GitHub App and Actions

**Context.** reFLOP needs repository triage when contributors open issues
and PRs. The installed GitHub App has webhooks disabled. External PRs must
never run code where the App's credentials are available.

**Decision.** GitHub Actions sends repository events to a Python bot checked
out from `main`. The bot reads only GitHub metadata and uses a short-lived
App token limited to issues and pull requests on this repository. GitHub's
native issue links support the draft and linked-issue gate. CODEOWNERS
defines the security-sensitive paths that the bot flags and GitHub uses for
required review. Duplicate suggestions use local term scoring and a reFLOP
synonym list.

**Alternatives.** A webhook service would need a listener and its own
credential handling. Running this job with normal PR CI would combine
untrusted code and App credentials. A general-purpose embedding service
would add a dependency and send issue and PR text to another service.

**Consequences.** The branch ruleset must require code owner approval before
GitHub can enforce security review. The privileged job handles metadata
only. Separate workflows can later run correctness and performance tests on
isolated runners. See [the maintainer guide](REPOSITORY_BOT.md) for setup and
overrides.

The credentialed Python step loads the bot package by filename in isolated
mode. (Superseded by ADR-145: the gate comments instead of closing, and
labels come from changed paths only.)

## ADR-144: Draft external PRs and start CodeRabbit when CI starts

**Context.** A fork PR can open as ready. GitHub's fork workflow approval
gates Actions runs, while CodeRabbit receives PR events independently.

**Decision.** The bot closes external PRs without an open issue link
(superseded by ADR-145: it comments instead). For linked PRs that have
never been drafts, a separate job handles conversion
using a short-lived GitHub job token. GitHub requires contents write access
for the mutation. The job runs without a checkout or the App key and checks
the current PR state and any maintainer exemption before converting.

CodeRabbit's hosted configuration uses a positive label to opt in to
review. The bot applies that label after GitHub reports that the
repository's PR CI workflow has started, and checks that the PR still
points to the approved head before labeling it. GitHub requires approval
for CI runs from all external contributors.

**Alternatives.** Closing ready PRs solely for their initial draft state
made contributors reopen otherwise valid PRs. Calling CodeRabbit's API
from a separate workflow would require another credential.

**Consequences.** Pull request metadata and the CodeRabbit opt-in are
handled by the trusted bot workflow. CodeRabbit reviews the PR head it
sees when it processes the label. Its automatic reviews of later pushes
are disabled so the bot can request another review when CI starts for
the new head.

## ADR-145: Ask for an issue link instead of closing, and label by path only

**Context.** ADR-143 and ADR-144 closed external PRs that lacked an open
issue link. A newcomer's one-line fix was closed like a large change, and
keeping the close safe took most of the bot's state handling: rechecking
after the close, reopening a stale close, and recovering a maintainer
exemption that arrived after it. The auto-labeler also guessed component
and type labels from title and description words. Broad terms such as
"add", "support" and "error" made those guesses wrong often enough that
maintainers had to correct them by hand.

**Decision.** The gate never closes a PR. When an external PR has no open
issue link, the bot posts one editable comment. It asks whether an issue
exists, explains how to link it, and asks the contributor to open an issue
first if there is none. The bot removes the comment once GitHub reports a
link. External PRs that open as ready are drafted whether or not they are
linked (changed by ADR-146: only unlinked PRs are drafted). Labels come from changed paths only: component prefixes, plus
`documentation` and `dependencies` from their path lists. Titles and
descriptions add no labels, and issues get no automatic labels.

**Alternatives.** Keeping the close, with an exemption for small or
documentation-only changes, would keep the reopen logic and still close
valid work. A keyword list narrowed to fewer terms would still mislabel
free text.

**Consequences.** PRs without a link stay open until a maintainer acts.
The comment, together with CI approval, CodeRabbit's label and code owner
review, keeps unreviewed work from moving forward. The bot no longer reads
close or reopen history. A link added through the Development sidebar
fires no PR event, so the comment clears on the next push, edit or
`/reflop-bot recheck` (ADR-147 adds CI start). Maintainers label issues
themselves.

## ADR-146: Draft only external PRs without an issue link

**Context.** ADR-145 drafted every external PR that opened as ready,
linked or not. A contributor who had already linked an issue still had to
mark the PR ready again, although nothing remained for them to fix.

**Decision.** The bot requests draft conversion only for an external PR
with no open issue link in this repository. The draft job checks the link
again just before converting, so a link present at that check keeps the PR
as its author left it. A link added between that check and the conversion
still leaves a draft, which the contributor marks ready as the comment
says. The issue-link comment says the PR stays a draft until an
issue is linked and tells the contributor to click **Ready for review**
afterwards. As before, the bot drafts a PR at most once.

**Alternatives.** Drafting again whenever an unlinked PR is marked ready
would make the bot undo the contributor's action each time.

**Consequences.** A draft on an external PR often means a missing issue
link, but not always: authors can open linked PRs as drafts, and a PR the
bot drafted stays a draft after linking until its author marks it ready.
A contributor who marks an unlinked PR ready before linking keeps it
ready. The comment then asks them to convert it back to a draft until the
issue is linked, and switches back to the draft wording if they do.

## ADR-147: Clear the issue-link comment when CI starts

**Context.** A link added through the Development sidebar fires no PR
event, so the issue-link comment stayed until the contributor pushed or
edited the description. In a test, a contributor also wrote `Closes #N`
in a PR comment. GitHub records that as a mention, not a link, and the
comment's wording did not say where the keyword belongs.

**Decision.** When GitHub starts CI for a PR, the review-label job checks
whether the bot's issue-link comment is present and, if so, whether the
PR is now linked. A linked PR loses the comment. The job never posts the
comment or changes its wording; triage still does that. The comment now
asks for the keyword in the pull request description.

**Alternatives.** Counting `Closes #N` in the author's comments as a link
would make the bot disagree with GitHub: the Development sidebar would
show no link, and merging would not close the issue.

**Consequences.** By the time a maintainer approves CI, a stale comment
for a sidebar link is gone. The check costs one GraphQL query per CI start,
only on PRs that carry the comment. If the check fails, the job logs it and
still records the CI approval and applies the CodeRabbit label.

## ADR-148: Pre-release tags are -aN, -bN or -rcN, and the Python files use the PEP 440 version

**Context.** GoReleaser and the reflopd updater take semver tags, so a
pre-release is tagged `v0.9.0-rc1`. The client's Python build (hatchling)
normalizes the version to PEP 440 and names the files
`reflop-0.9.0rc1-py3-none-any.whl` and `reflop-0.9.0rc1.tar.gz`. Every
place that names those files used the tag's form instead: `release.yml`'s
asset check failed after the draft was created, `pypi.yml` and `install.sh`
found no wheel, and `reflop update --version v0.9.0-rc1` refused the
release (GH#280). Semver allows pre-releases such as `-rc.1`, `-beta1` or
`+build` whose PEP 440 forms differ more (`rc1`, `b1`, a local version that
PyPI refuses).

**Decision.** A release tag is `vX.Y.Z`, or a pre-release `vX.Y.Z-aN`,
`-bN` or `-rcN`, with no leading zeros. For these tags the PEP 440 version
is the tag's version without the hyphen, so every place that names the
Python files drops it: `release.yml`, `pypi.yml`, `install.sh` and
`reflop update` (`update.python_version`). The four share one tag
pattern, and a test keeps them equal. `release.yml` checks the tag before
anything else, so a tag outside the pattern never creates a draft;
`install.sh` and `reflop update` refuse it with a message naming the form.
reflopd's archives keep the tag's version, as before.

**Alternatives.** A full semver-to-PEP 440 mapping (`-alpha.1` to `a1`,
`-rc.1` to `rc1`) in shell, Python and both workflows: more code in four
places for tag forms reFLOP has never used. Reading the file names from the signed
`checksums.txt`: the updater would then have to bind the wheel's version
to the tag some other way, or a replayed older `checksums.txt` could offer
an older wheel.

**Consequences.** Tags like `v0.9.0-rc.1` or `v0.9.0-beta1` are refused
before a draft exists; tag `v0.9.0-rc1` instead. The client's
`__version__` keeps the tag's form (`0.9.0-rc1`), while its installed
metadata has `0.9.0rc1`; `reflop update` compares the metadata with the
PEP 440 form, and pins in its messages (`uv add reflop==0.9.0rc1`) use it
too. No pre-release has shipped, so no published tag is affected.

## ADR-149: Duplicate suggestions compare issues with issues and PRs with PRs

**Context.** The duplicate detector compared every new issue or PR with
both earlier issues and earlier PRs. An external PR must link an issue
(ADR-145), and that issue usually shares the PR's words, so the detector
suggested the PR's own linked issue as a possible duplicate. PR #310, which
closes #271, got a comment naming #271.

**Decision.** The detector compares an issue only with earlier issues and
a PR only with earlier PRs. PRs come from `/pulls`. Issues come from
`/issues` without the pull requests that endpoint also lists. The
candidate limit (300) counts earlier items of that kind. The comment
names the kind ("These earlier pull requests may cover the same work.")
and links to `/pull/N` or `/issues/N`.

**Alternatives.** Leaving out only the issues a PR links: the PR would
still get issue suggestions, and those belong on the linked issue, where
the detector already runs. Suggesting PRs on issues: every external PR
must link an issue, so the earlier work already has an issue, and the
detector suggests that issue instead.

**Consequences.** A PR gets suggestions only when it resembles an earlier
PR. A suggestion comment already on a PR or an issue is rewritten or
removed the next time the item is opened, edited, reopened or rechecked.
Tests: `test_duplicate_suggestions_name_only_items_of_the_same_kind`,
`test_duplicate_candidates_count_only_earlier_items_of_the_same_kind`.
 

## ADR-150: The security selftest names extra worker sockets from /proc only

**Context.** `reflopd selftest --security` counts the worker's sockets and
fails if there are more than the control and fd-pass socketpairs. Under
gVisor (Modal) every worker held one more AF_UNIX socket, and the check
said only "only the two inherited sockets are open" (GH#241). An Owner could
not tell whether the socket came from the CUDA driver or something else.
The guess in the issue was a client connection from libcuda to a daemon on
the host.

**Decision.** When the check fails, the selftest prints one line per extra
socket: its fd and what `/proc/<worker>/net` says about it. For a Unix
socket that is the type, state and bound path; for TCP, UDP and raw
sockets the addresses and TCP state; for netlink the protocol. The check
itself still fails, and it now also fails when the worker's fd list cannot
be read; before, an unreadable list counted as no sockets and passed. The worker names its sockets, and on
Linux a newline in an abstract name adds a row of its own to
`/proc/net/unix`, so any field of the line may hold bytes the worker
chose. The whole line is made printable: trailing NUL bytes (gVisor pads
abstract names with them) are dropped, and any other byte that is not
printable is shown as `\xNN`. A path is otherwise printed exactly.

**Alternatives.** Also naming the peer: duplicate the worker's socket into
reflopd with `pidfd_getfd`, then read `getpeername` and `SO_PEERCRED`. That
would show the daemon a client socket is connected to, which `/proc` does
not, but reflopd would take a file descriptor out of a sandboxed worker,
which it never does now. Rejected for that reason.

**Consequences.** A Modal T4 run of this change (2026-12-14) showed the
socket: `fd 18: unix seqpacket, listening, path @cuda-uvmfd-5-119`. It is
the CUDA driver's listener under an abstract name, not a connection to the
host. On Linux, abstract names belong to a network namespace, and each
worker has its own. On a host with reflopd's seccomp filter the driver cannot create it
and runs without it. (Superseded by ADR-204: newer drivers create it before the
filter is installed, and the check accepts it.) A Unix client socket that connected without binding
would still show no peer. The Owner guide says gVisor-based hosts give
weaker isolation and must not serve Guests. Tests:
`TestDescribeSocketNamesEachKind`, `TestExtraSocketsSkipsTheInheritedPair`,
`TestSocketPathsArePrintable`, `TestOpenSocketsFailsClosed`.

## ADR-151: A run moves to another Owner through the Guest's own files

**Context.** GH#164 proposed a way to continue a checkpoint on a
different Owner: fetch it from Owner A, check Owner B's capabilities,
upload it to B and resume there, with `reflop.resume` no longer bound to
A's server key. A checkpoint lives on A's disk
(`snapshots/<identity>/checkpoints/<session>.safetensors`), and the
Guest's resume directory holds only handle names and Guest-side state. An
Owner cannot copy that file to B: identity ids are random per server,
and the resume directory pins A's key fingerprint and identity. A Guest
can already move the run, though: resume on A, download the model with
`reflop.fetch(state_dict, path)`, and load it on B. Only the optimizer did
not work, because `reflop.fetch` downloaded only the top level of a dict.
An optimizer's `state_dict()` keeps its tensors two levels down, so they
came back still on the server, and with a path they were left out of the
file without an error.

**Decision.** reFLOP gets no move command. The Guest guide documents the
move by hand ("Moving a run to another Owner"). `reflop.fetch` without a
path now walks nested dicts, lists and tuples and downloads every tensor in
them, so `torch.save(reflop.fetch(opt.state_dict()), ...)` works. With a
path, a dict holding a dict, list or tuple raises `TypeError`: a
safetensors file holds one flat dict of tensors, and the inner tensors
used to be dropped without a word.

**Alternatives.** A move in the client (`reflop.resume(..., move=True)`):
it would only automate the steps a Guest can write in a few lines, and
moving runs between Owners is a step toward PLAN N3 that belongs to
services built on reFLOP, not to the engine. Opt-in copies of each
checkpoint on the Guest's disk, so a move works with A offline: every
checkpoint would download the whole state and compete with training for
the link; a Guest who needs that can call `reflop.fetch` on their own
schedule. Flattening nested dicts into the safetensors file: the file
would no longer load back with `load_state_dict()`.

**Consequences.** Moving costs one download and one upload through the
Guest's link, and Owner A must be online. The server's RNG does not move:
B continues from its own seed, so a moved run is a valid continuation,
not a bit-exact one; the guide says so. A caller that passed a nested dict
with a path now gets `TypeError` where it used to get a file without the
inner tensors. No protocol or server change; I8 is unchanged (each Owner
sees only its own identity's checkpoints). Tests:
`test_a_run_moves_to_another_owner_through_the_guest`,
`test_fetch_walks_nested_containers` in `tests/client/test_resume.py`.

## ADR-152: reflop.recover() rolls a running session back to its checkpoint

**Context.** Since buffer donation (ADR-120, ADR-123), an execute that fails
after writing a handle's memory in place loses that handle: a later read
says "is lost". The Guest could only load the tensors from a named snapshot
(`reflop.load`) or create them again. `reflop.recover()` did not help while
the session still ran: reflopd refused a second session on the connection
("this connection already has a session") and a `RecoverSession` of a
running session ("still running"). GH#214 asked for the lost handles to be
restored from the automatic checkpoint, within the session. Two more gaps
showed up. A checkpoint cut after the failure leaves the lost handles out,
and a recovery would land on it. And closing a running session to recover
it destroys the session when the Owner turns out to hold no checkpoint: a
RAM checkpoint can be dropped under RAM pressure before it reaches the disk
(ADR-061).

**Decision.** (The user chose the server-side check on 2026-12-14.)

- `CloseSession.require_checkpoint`, only with `keep_checkpoint`: reflopd
  ends the session as a crash does only when it holds a checkpoint of it,
  in RAM or on disk. Otherwise it answers `ERROR_UNKNOWN_SESSION` ("the
  session keeps running") and the session goes on as before. A held RAM
  checkpoint is pinned (`Session.ramHold`), so RAM pressure cannot drop it,
  and written to disk before the worker ends: if that write fails (a full
  disk, the identity's quota) or takes longer than 60 s, reflopd refuses
  the same way and the session keeps running. The close would write that
  checkpoint anyway, so this adds no disk writes. Servers advertise
  `require_checkpoint`.
- `reflop.recover()` first sends that close when the server advertises it,
  then opens a new session and recovers the old one, as after a lost
  worker. A session whose worker already ended is closed already, so the
  close changes nothing there. A dropped connection keeps the GH#268 path.
  On an older reflopd a running session still fails, with an error that
  says the Owner needs to update.
- The whole session goes back, not only the lost handles. ADR-074 then
  rewinds the Guest-side state to the same checkpoint.
- The worker skips a checkpoint while its handle table has lost handles
  that the client has not freed or reused, with a reason the client shows
  once. The skip ends when the client frees them (the Guest dropped the
  tensors), when a load reuses the handles, or after a recovery.
- The lost-handle errors name `reflop.recover()` first.

**Alternatives.** Restoring only the lost handles from the checkpoint into
the running session (the issue's idea): those tensors would be up to an
interval older than the rest of the state, an optimizer's moments a minute
behind its parameters, and training would go on without an error; it also
needed a new request that reads a checkpoint into a live worker. A client
that closes the session whenever it saw a saved checkpoint (no protocol
change): the user rejected it, because a RAM checkpoint dropped before its
disk copy then costs the whole session. A `RecoverSession` flag that ends
the running session itself: a second way to end a session, the alternative
ADR-075 already turned down. Refusing checkpoints only in the client, which
sees the lost-handle error: the client does not know which handles the
error lost, and a load or a free that ends the condition happens on the
server.

**Consequences.** A recovery undoes the work since the last saved
checkpoint: usually under one interval, 1 minute by default with RAM
checkpoints, more when checkpoints were skipped (a GPU without room for the
copy, ADR-061). It needs the Owner to have checkpoints on. While lost tensors are still held, no new checkpoint is
taken, so a worker crash in that time goes back further. The lost-handle
record is bounded by the handle limit and cleared when full, so past that
many lost handles a checkpoint can again leave some out. The skip and the
new error texts are worker changes, so they need the updated reflopd. I1 to
I13 are unchanged: the new field only makes an existing close refuse more,
and a Guest could already end its own session. Tests:
`TestCloseSessionRequireCheckpoint` (Go, including a checkpoint that cannot be written);
`test_recover_rolls_a_running_session_back_after_lost_tensors`,
`test_recover_rolls_a_running_session_back`,
`test_recover_leaves_a_running_session_without_a_checkpoint_running`,
`test_recover_on_an_older_server_says_it_cannot_roll_back`,
`test_freeing_lost_tensors_lets_checkpoints_resume` in
`tests/client/test_checkpoints.py`; `tests/e2e/test_recover_running.py`
through reflopd. Checked by hand against a throwaway reflopd with RAM
checkpoints every 30 s: refusal before the first checkpoint, rollback after
a lost tensor, and no checkpoint while the lost tensor was held.


## ADR-153: The CUDA shim exposes one logical device in Python

**Context.** In GH#316 the shim reported one CUDA device and could run tensor
math, but basic setup calls entered the Guest CUDA runtime. An explicit
`cuda:1` silently selected the same worker as `cuda:0`. The CUDA alias
namespaces also disagreed about the seed, and the function mode only ran on
the startup thread.

**Decision.** Keep `cuda:0` as the only logical CUDA ordinal. Check explicit
ordinals before connecting. Use the selected worker's negotiated metadata
for its name, CUDA compute capability and the generic accelerator dtype set.
Track the effective seed at session open and after acknowledged reseeds, and
report an error if checkpoint recovery restored RNG state with an unknown
seed. Use PyTorch's default-device context and AMP state, and install the
function mode on each Python thread. The single-device DataParallel path uses
PyTorch's own forward and transfers its inputs through the shim. The worker
protocol, validation and sandbox are unchanged.

**Alternatives.** Delegating setup calls to the Guest CUDA runtime would use
a different device or fail on a CUDA-less Guest. A fake CUDA device object
would give native extensions an unusable CUDA identity. Registering an
extra remote device for each ordinal would change the advertised topology
and let scripts select sessions they did not configure.

**Consequences.** Tensor placement is observable as `reflop:0`. The shim
implements logical initialization and placement through Python APIs.
True CUDA resource access still depends on the Guest runtime or a separate
reFLOP API. The [compatibility reference](TORCH_COMPATIBILITY.md) records
the remaining surface.

## ADR-154: The CUDA shim explains unsupported setup calls

**Context.** After ADR-153, three setup calls in GH#316 still reached native
PyTorch paths for CUDA checkpoint storage, pinned DataLoader batches and the
CUDA device properties object. On a CUDA-less Guest those calls failed with
errors from CUDA or the PrivateUse1 allocator.

**Decision.** Reject direct CUDA destinations and applied CUDA dictionary
remaps passed to `torch.load`,
`DataLoader(pin_memory=True)` at iteration, and full CUDA device property
queries in the Python shim. Report the CPU checkpoint path, pageable batches
and the supported device queries in the errors. Validate CUDA ordinals first
where a call takes a device.

**Alternatives.** Moving checkpoint tensors one by one can break shared
storage and view semantics. Automatically using pageable batches changes
pinning semantics and can skip custom hooks. A properties proxy would have a
different type and could expose only the fields the worker supplies.

**Consequences.** The errors arrive before reading a directly mapped
checkpoint, starting loader workers or opening a reFLOP session for a
property query. CPU loading uses PyTorch's existing deserializer on the
Guest. The call sites need the documented workarounds. Subprocess tests
exercise the failures and CPU paths through `reflop run`.

## ADR-155: Report unsupported PyTorch calls in the run shim

**Context.** In GH#319, the first call to a compiled model reached the
Guest CUDA driver through Dynamo's RNG-state query. A device-properties
query during metrics logging produced a second traceback. Other APIs in
the compatibility inventory reached the Guest driver, returned local
resource information, or failed with a PrivateUse1 error.

**Decision.** Reject enabled `torch.compile` before invoking Dynamo under
`reflop run`, including calls on CPU-only functions. Keep PyTorch's
`disable=True` path for eager execution. At supported Python interception
points, raise `ReflopError` for requests that need native CUDA resources or
Owner controls. Keep normal CPU paths and Guest build queries. A feature
probe can report false when the logical device lacks the feature. Refuse
pointer and DLPack access on remote tensors. Preserve the native
`torch.Stream` and `torch.Event` types for code that checks their identity.

**Alternatives.** Checking the model or its inputs cannot identify CUDA
factories inside a function before Dynamo runs. Catching a driver error
after calling Dynamo permits the earlier CUDA probe and can hide its cause.
Changing CUDA availability for the whole process breaks scripts that use
the logical device. Patching native bindings wholesale changes PyTorch
internals and cannot cover code calling CUDA directly.

**Consequences.** The shim reports errors without starting a reFLOP session
for unsupported CUDA setup and runtime requests. CPU-only compilation can
run in a separate process without the shim. The generic stream and event
constructors still follow PyTorch's native CUDA behavior when a CUDA
device is passed. The worker continues to validate opset graphs and execute
them in its sandbox.

## ADR-156: The CUDA shim supports checkpoint placement, pinned loaders and device properties

**Context.** ADR-154 made three CUDA setup calls in GH#316 raise errors:
`torch.load` with a CUDA destination, `DataLoader(pin_memory=True)` and
`torch.cuda.get_device_properties()`. Unmodified training scripts use all
three, so each one needed a code change before the script ran under
`reflop run`.

**Decision.** `torch.load` keeps every storage that PyTorch would place on
CUDA (a CUDA string, `torch.device`, dictionary remap, or a CUDA tag with no
`map_location`) on the Guest CPU while it deserializes. After the load the
shim walks dictionaries, lists and tuples. It uploads each such storage
once and rebuilds its tensors as views of the uploaded base, so shared
storage, views, tied weights and `nn.Parameter` survive. While the load
runs, a thread-local function mode records the tensors PyTorch rebuilds.
If a marked storage has a rebuilt tensor the walk did not reach (sparse,
quantized or inside another object), an object the walk did not visit also
holds a reached tensor (its reference count exceeds the walked holders), or a conjugate or negative-bit view
shares it with other tensors, the load raises `ReflopError` before
uploading anything. The check uses no CUDA-only PyTorch binding.
TorchScript archives reach `torch.jit.load` with the caller's
`map_location`.
Ordinals other than `cuda:0` raise as before. A `map_location` that cannot
send a storage to CUDA (a callable or a non-CUDA device) goes to PyTorch
unchanged; a dictionary is always staged, because it can leave a saved CUDA
location unmapped. With no `map_location` or a dictionary, a load that
PyTorch refuses because of the wrapping callable (wrapper subclasses,
NumPy-backed device tensors) runs again without it.

Inside a DataLoader's pinning step, `Tensor.pin_memory()` on a CPU tensor
returns the tensor unchanged, so the loader yields pageable batches and
custom `pin_memory()` hooks still run. Explicit pinning outside a loader
still raises.

`DeviceInfo` gains optional static hardware fields: SM count, thread and
register limits, warp size, shared-memory and L2 sizes, clock rates, bus
width, and the integrated and multi-GPU board flags. The worker fills them
from `torch.cuda.get_device_properties`. The shim returns a read-only object
with the native attribute names and repr. Reading a field the Owner did not
report, or a withheld identifier (UUID, PCI ids, LUID, node mask), raises
`MissingDevicePropertyError`, a `ReflopError` that is also an
`AttributeError`.

**Alternatives.** Moving each loaded tensor with `.cuda()` breaks shared
storage and views. A custom unpickler would duplicate PyTorch's
deserializer and its `weights_only` checks. Allocating pinned pages needs a
local CUDA driver, which a Guest may lack. Returning a native
`_CudaDeviceProperties` is not possible without a local CUDA device.
Sending the UUID or PCI ids would identify the Owner's hardware across
Guests and sessions without helping any computation.

**Consequences.** Checkpoints still deserialize on the Guest with PyTorch's
own loader; the Owner receives only tensors, as for any upload, and the
worker protocol and validation are unchanged. Shared storage costs one upload
of the base, and views are rebuilt with `as_strided`. Batches report
`is_pinned()` as false. Guests see the Owner GPU's static hardware
properties, which add little to the name and capability they already
received. Older Owners omit the new fields, and reading one raises. The
property object is not a `_CudaDeviceProperties` instance.

## ADR-157: The CUDA shim answers runtime queries for the one logical device

**Context.** GH#316's compatibility review left 43 correctness-limited and
11 transport-limited calls that have a meaning on one CUDA device: CUDA
build queries, legacy CUDA tensor types, NVTX, the sync-debug mode, the
private device bindings and initialization, the CUDA status helpers, and
`torch.cuda.comm` and `torch.nn.parallel` data movement. ADR-155 made them
raise `ReflopError`, or a CPU build of PyTorch raised its own error. Each
can return what PyTorch returns on a machine with one CUDA device.

**Decision.** The worker reports its PyTorch's CUDA build in a new
`DeviceInfo.cuda_build`: the compiled CUDA version, the target
architectures, the cuDNN and NCCL versions, flash-attention availability
and, on ROCm, hipBLASLt. The shim answers `torch.backends.cudnn.version()`
and `is_available()`, `torch.backends.cuda.is_flash_attention_available()`,
`torch.cuda.get_arch_list()` (and so `get_gencode_flags()`),
`torch.cuda.nccl.version()`, `torch.backends.cudnn.is_acceptable()` and
the matching `torch._C` bindings from that report. A CPU device reports
no CUDA build. Without a report (an older Owner) the calls keep PyTorch's
answer for the Guest's binary, so scripts that ran before still run. The
client checks the architecture list's characters and sanitizes the NCCL
suffix. This overrides PLAN.md §14, which keeps the server's versions out
of the client: the shim does not use them, it passes them to the program
that asked.

The legacy `torch.cuda.<Dtype>Tensor` classes become classes whose
constructor overloads (sizes, sequence, tensor alias, none) build reFLOP
tensors, whose `isinstance` matches a reFLOP tensor of the dtype, and which
`Tensor.type()` and `torch.set_default_tensor_type()` accept as PyTorch's
types. The legacy storage classes keep raising.

The private bindings `_cuda_getDevice`, `_cuda_getDeviceCount`,
`_cuda_setDevice`, `_cuda_exchangeDevice`, `_cuda_maybeExchangeDevice`,
`_cuda_hasPrimaryContext`, `_cuda_isInBadFork` and `_cuda_synchronize`, and
`torch.cuda._lazy_init()`, act on the logical device. Every PyTorch
function that calls `_lazy_init()` and then native code is either already
handled by the shim or raises at its own entry point. Adding
`_cuda_getDeviceCount` to a CPU build would flip `torch.cuda._is_compiled()`,
which Dynamo reads at import, so `_is_compiled()` keeps its earlier answer.
A child forked while a session is open is a bad fork: it gets PyTorch's
"Cannot re-initialize CUDA in forked subprocess" from `init`, `_lazy_init`,
`synchronize` and every placement on the logical device, and it does not
reseed or synchronize the parent's session. The check sits outside the
placement fast path: the fork hook clears the cached session so the next
placement takes the slow path.

On a Guest without the NVTX library or a CUDA runtime module (CPU builds),
NVTX returns what NVTX returns with no profiler attached (-2 for push and
pop, 0 for a range handle), and `torch.cuda.CudaError` names the code
without CUDA's description.

`torch.cuda.set_sync_debug_mode()` uses the sync tracer's dispatch hook
(ADR-115), which is installed only while the mode is on. It reports the
ops that wait for the server where native PyTorch reports a GPU
synchronization: scalar reads, blocking copies to the CPU, `allclose`, and
data-dependent output sizes (`nonzero`, boolean-mask indexing,
`masked_select`, `unique`, `repeat_interleave` without `output_size`). It
skips what native skips: `torch.equal`, non-blocking copies and
`torch.cuda.synchronize()`. The error is a `RuntimeError` that `repr()` lets
through, as native `repr` does.

`torch._C._broadcast`, `_broadcast_coalesced`, `_scatter`, `_gather` and
their `_out` forms are implemented for the one device: a broadcast to the
tensor's own device returns the tensor, scatter chunks are views, gather
concatenates into a new tensor, and a CPU source is copied. PyTorch's
Python `comm`, `replicate`, `Broadcast` and `ReduceAddCoalesced` run on top
unchanged. `Scatter.forward` copies without background streams, which the
reflop device does not have. Any second device raises the ordinal error.

**Alternatives.** Answering the build queries from the Guest's binary
reports the wrong cuDNN and NCCL, or none on a macOS Guest, for the device
that runs the work. Raising for an older Owner would break scripts that
call `cudnn.is_available()` during setup. Reporting a blocking upload in
sync-debug mode, as native does for pageable memory, would report a wait
that reFLOP does not make. Using a native `tensortype` for the legacy
classes is not possible: PyTorch builds those for its own backends only.

**Consequences.** Guests learn the Owner's cuDNN and NCCL versions and CUDA
targets, which follow from the PyTorch version that `RuntimeInfo` already
reports (THREAT_MODEL residual risks). Older Owners keep the Guest's
answers until they update. `tensor.type()` without an argument still names
the reflop device, like `tensor.device`. No call adds work to the placement
or dispatch fast paths while the sync-debug mode is off.

## ADR-158: The CUDA shim reaches the session worker's RNG state and allocator, but not its statistics

**Context.** GH#316 category 4 lists the CUDA RNG state (11 calls),
`empty_cache()` (3) and the session allocator's counters, resets and backend
(53). Under `reflop run` they raised `ReflopError` (ADR-155). One worker
serves each session (PLAN.md), so the worker's default generator and its
CUDA caching allocator are the session's own. A call that reads one of
them must come after the ops the program queued before it, which means
flushing those ops and waiting for the Owner's answer.

**Decision.** A new request, `SessionRuntime`, carries one fixed operation
to the session's worker, which serves it in order after the session's
earlier requests. Servers that list the `session_runtime` capability
accept it. reflopd forwards it like `Reseed`. The operations are:

- **Get and set the RNG state** of the generator the session's device uses
  (the CUDA default generator, or the CPU one on a CPU Owner). The Guest
  flushes its queued ops and waits for the answer. The worker refuses a
  state over 64 KiB before making a tensor, tries every state on a scratch
  generator before the session's generator takes it, and returns the
  generator's initial seed, which the client keeps for
  `torch.cuda.initial_seed()`. The shim replaces `torch.cuda.get_rng_state`
  and `set_rng_state`; PyTorch's `_all` forms call them through the module.
  `_get_rng_state_offset` and `_set_rng_state_offset` read and rewrite bytes
  8 to 16 of the 16-byte CUDA state. `torch.accelerator.random.get_rng_state`
  answers for a reflop device with or without the shim.
- **Reset** the peak or accumulated device or host statistics, and **empty
  the cache**. These neither flush nor wait: the Guest cannot read the
  statistics (below), so a reset's place in the order is not observable,
  and emptying the cache releases only blocks nothing uses. A CPU device,
  or an Owner without the capability, has nothing to reset or empty.

`DeviceInfo.allocator_backend` reports the worker's allocator for
`torch.cuda.get_allocator_backend()`, with no request. The shim provides
the `torch._C` bindings that PyTorch's Python functions call, so their
argument checks and deprecation warnings stay PyTorch's.
`torch.cuda.memory` and `torch.cuda.random` import `is_initialized`,
`_lazy_init`, `device_count` and `current_device` by value. The shim points
those copies at its own functions too.

The allocator statistics (`memory_allocated()`, `max_memory_allocated()`,
`memory_reserved()`, `memory_stats()`, `memory_summary()`, the host
statistics and the `torch.accelerator` equivalents) keep raising
`ReflopError`. An exact value includes the queued ops, so each read is a
round trip, like `.item()`. Measured on an RTX 5070 through a loopback
reflopd, for a small MLP training step (median of 7 rounds of 100 steps at
0 ms, 5 rounds of 30 steps at 20 ms, variants in shuffled order):

| Round trip | No query | `memory_allocated()` each step | `.item()` each step |
|---|---:|---:|---:|
| 0 ms | 1.58 ms | 2.52 ms (1.59x) | 2.11 ms (1.34x) |
| 20 ms | 2.31 ms | 24.26 ms (10.5x) | 23.99 ms (10.4x) |

A loop that logs memory every step would be more than 1.5 times slower,
the project's limit for a supported call, so the user chose to leave the
statistics out (2026-12-15).

**Alternatives.** Exact statistics with a round trip per read (the table
above): rejected for the slowdown. The last statistics the worker reported,
without a wait: fast, but the number would miss queued ops, a wrong
result. Statistics piggybacked on every execute result: every workload
would pay for them. A Python generator object standing in for the CUDA
generator: `torch.cuda.default_generators` must hold PyTorch's C++ type, and
independent generators are a separate GH#316 group. Flushing before a reset:
it would cut the Guest's batching for an effect nobody can observe.

**Consequences.** Saving and restoring the CUDA RNG state, for example in a
checkpoint, replays the same random draws as on a GPU: a state set on the
worker reproduced native CUDA's dropout mask bit for bit. Each RNG read or
write costs one round trip. The worker's CUDA graph replay (ADR-076)
picks up a state set between replays, as PyTorch's graph-safe generator
does. A Guest can empty its worker's cache, which only slows that worker's
next allocations. Allocator statistics stay unsupported, and the
compatibility reference says why. Older Owners: the RNG calls raise, and
resets and `empty_cache()` do nothing.

## ADR-159: A forked child cannot use the sessions its parent opened

**Context.** GH#325. The client had no fork handling outside the CUDA shim
(ADR-157). A process forked while a session was open got copies of the
parent's sessions, and of their connections, which still used the parent's
socket or ssh pipes. In the child, `reflop.device()` returned the parent's
session. An op on a tensor made before the fork wrote to the parent's TLS
stream. The parent then lost its connection ("bad record mac"), and the
child waited for a reply that the parent's reader thread received. Tensors
the child dropped queued frees of the parent's handles. A child that ended
through the interpreter (an `os.fork()` child that returns, not a
`multiprocessing` worker, which ends with `os._exit`) ran the exit hook,
which closed every session, the parent's included. With the in-process
worker, closing also deleted the parent's snapshot and checkpoint
directory.

**Decision.** `os.register_at_fork` hooks, installed when the client loads,
act in the child only:

- The session module takes the inherited sessions out of the registry.
  `reflop.device()` then opens a session of the child's own, and the exit
  hook closes only those. Each inherited session's lock is replaced by one
  that raises `ForkedSessionError` (a `ReflopError`) when taken. Every op,
  flush, upload and fetch takes it, so the child's first use of the session
  or its tensors raises. Dropping a tensor queues no free.
  `reflop.fetch_async` results that had not arrived at the fork raise
  instead of waiting. The registry's own lock is replaced in the child, in
  case another thread held it at the fork.
- The connection module marks every connection the parent opened: requests
  raise `ForkedSessionError`, it never reconnects, and `close()` does
  nothing, so the child neither ends the parent's session nor shuts its
  socket down nor kills its ssh. The child's copies of the socket or pipe
  descriptors are pointed at `/dev/null` with `dup2`. A buffered write
  flushed at the child's exit cannot reach the parent's stream, and the
  parent's descriptors stay open.
- `session.in_bad_fork()` stays true in the child and in its own children,
  as PyTorch's flag for a CUDA context does. The shim's
  `torch.cuda._is_in_bad_fork()` and its forked-subprocess errors now read
  it, so `reflop run` behaves as before (ADR-157).

The child-side checks are attributes set on the inherited objects, so the
parent runs the same code as before the fix.

**Alternatives.** Comparing `os.getpid()` with the opening process on every
request and op: one more call on the hot path of every program to catch a
case that the fork hook already sees. Reconnecting the child to the same
server session: two processes would then share one worker and its handles.
Refusing `reflop.device()` in a forked child, as CUDA does: a child that
wants its own session would have to use `spawn` even though nothing it
needs is shared. Under `reflop run` the child still gets CUDA's error,
because the program asked for CUDA semantics.

**Consequences.** A fork-start `DataLoader` whose workers do CPU work keeps
working, and the parent's session and tensors are intact whatever the child
does. A child that touches the parent's session or tensors gets an error
naming `reflop.device()` and the `spawn` start method. Each fork also costs
one walk over the open sessions and connections. Workers forked from
`multiprocessing` with a session open can open their own sessions, one
worker on the Owner each, as `spawn` workers already could.

## ADR-160: CUDA streams and events under the shim are names for points in the session's order

**Context.** GH#316 category 4 lists 37 stream and event calls:
`torch.cuda.Stream` and `Event` with their methods, `torch.cuda.stream()`,
`current_stream()`, `default_stream()`, `set_stream()`,
`Tensor.record_stream()`, `torch.Stream`/`torch.Event` with
`device="cuda"`, the `torch.accelerator` stream calls and the private
`_cuda_getCurrentStream`, `_cuda_getDefaultStream` and `_cuda_setStream`
bindings. Under `reflop run` they raised `ReflopError` (ADR-155). A
session's worker runs every request on one CUDA stream, in the order the
Guest sent them, and a Guest has no CUDA of its own.

**Decision.** Streams are names on the Guest, and all of a session's work
runs in submission order on the worker's one stream (the user's call,
2026-12-15). Every dependency a program can express between streams, with
an event, `wait_stream()` or a synchronize, points from work submitted
earlier to work submitted later. Submission order keeps all of them, so a
program that orders its streams gets native results. `wait_event()`,
`wait_stream()` and `record_stream()` have nothing left to do and return.
The current stream is per thread, as in PyTorch. Each priority level hands
out 32 stream ids in turn, the way PyTorch's stream pool does, and
priorities are clamped to PyTorch's range (0 to -3).

PyTorch's `torch.cuda.Stream` wraps a native stream even when it is built
from explicit ids, which needs a CUDA device. The shim replaces
`torch.cuda.Stream` and `Event` (and their `torch.cuda.streams` names) with
subclasses of the generic `torch.Stream` and `torch.Event`, which hold only
ids. PyTorch's own `current_stream()`, `default_stream()`, `set_stream()`
and `stream()` stay in place and call the shim's `torch._C` bindings.
`torch.Stream` and `torch.Event` are C types whose constructors cannot be
changed, so the shim replaces those names with subclasses whose `isinstance`
and `issubclass` checks answer for the native classes; with a CUDA or
reFLOP device they return the shim's stream or event, and other devices get
the native object (the user's call).

A stream or event stands for a point in the session's request order. An
event's `record()` keeps the work queued so far and the requests in flight,
and sends nothing; the flush that later sends that work fixes which
requests the event covers. `query()` and `synchronize()` treat the work up
to that point as done once the Owner has answered every request carrying
it, as the shim's `torch.cuda.synchronize()` does (ADR-112). That is not GPU
completion: the worker answers an execute once its kernels are queued, so
these calls can return while the GPU still runs them. Reads and later work
still come after it, so no value is ever wrong, but a Guest clock read after
`synchronize()` measures less than on a GPU; timing events measure GPU time.
The user chose this meaning (2026-12-15) over waiting for the GPU in
`synchronize()`, which would cost a GPU-bound loop that synchronizes each
step its overlap and change the shipped `torch.cuda.synchronize()`. If the
work is still queued on the Guest, `query()` sends it without waiting, so a
program that polls sees it finish. `Event.synchronize()` waits only for the
requests up to its point. An event recorded behind `reflop.gcapture()`
replays whose guards are not confirmed covers the calls a failed guard runs
again, and `query()` is false until those guards answer.

An event made with `enable_timing=True` is recorded by the worker (the
user's call). Its `record()` sends the queued ops, then a `SessionRuntime`
request (`OP_RECORD_EVENT`, capability `session_events`) that records a
CUDA event on the worker's stream after them. Neither waits. Its
`elapsed_time()` asks the worker for the time between two events
(`OP_EVENT_ELAPSED`), a round trip; the worker synchronizes both events
first, because CUDA refuses the time of an event the GPU has not reached.
A CPU Owner reads its clock instead: it runs each kernel before it
answers. The Guest picks the event ids. The worker keeps at most 65,536 per
session and refuses an unknown id, and ids of events the program dropped
ride on the next event request, which the worker frees first. Native
handles (`cuda_stream`, `cuda_event`, `ipc_handle()`, `from_ipc_handle()`,
`ExternalStream`, `get_stream_from_external()`) stay unsupported
(category 5).

Measured on an RTX 5070 through a loopback reflopd, for a small MLP training
step (median of 7 rounds of 100 steps at 0 ms, 5 rounds of 30 steps at
20 ms, variants in shuffled order):

| Round trip | `loss.item()` each step | with a timing event pair each step |
|---|---:|---:|
| 0 ms | 2.00 ms | 2.10 ms (1.05x) |
| 20 ms | 24.15 ms | 23.33 ms |

A plain event recorded and waited on each step cost nothing measurable.

**Alternatives.** Real worker streams with dependency markers: work on
different streams could overlap, but the executor, buffer donation, the
bounds checks, checkpoint cuts and the worker's CUDA graphs all assume one
stream, and memory freed on one stream could be reused while another still
reads it. Timing events read from the Guest's clock: the time would include
the network, a wrong number. Keeping `elapsed_time()` an error: the group
would stay open. Leaving `torch.Stream(device="cuda")` alone: it gives a
native error or an unusable local object. A timing event placed inside the
graph instead of between executes: no split, but it would need a new
operator in every executor path and in the worker's captured graphs.

**Consequences.** Programs that use side streams, prefetch on a copy
stream or time their steps with CUDA events run unchanged and get native
results; their streams do not overlap on the Owner. A timing event splits
the queued work into two executes, so inside `reflop.capture()` it ends the
recorded step and that step runs eagerly. The measured time includes any
time the GPU waited for the Guest's requests, as a native time includes
time the GPU waited for the host to launch kernels. Code that compares
`type(x) is torch.Stream` sees the shim's class. An Owner older than
reFLOP 0.8.8 cannot record timing events: `record()` on one raises
`ReflopError`, and other streams and events work. The CUDA allocator
statistics left unsupported by ADR-158 moved to the policy-limits issue
(#327).

## ADR-161: Clearing cuBLAS workspaces under the shim does nothing, because the worker caches none

**Context.** GH#316 category 4 lists `torch._C._cuda_clearCublasWorkspaces`.
PyTorch's `torch.compile` CUDA-graph trees call it before and after
recording, and a Guest may call it to release memory. Under `reflop run` a
CPU-only Guest PyTorch has no such binding, so the call raised
`AttributeError`; a CUDA build cleared the Guest's own, unused caches. The
worker's CUDA graphs (ADR-076) warm up on one side stream and then capture
on the same stream. The question was whether a clear on the worker could
free memory such a graph still uses.

In PyTorch 2.15 (`d0f2af8b66`) the clear empties two maps of cached
workspaces, one for cuBLAS and one for cuBLASLt, keyed by handle and
stream. They are filled only when `TORCH_CUBLAS_WORKSPACE_CACHE=1`. By
default every cuBLAS and cuBLASLt call allocates its own workspace from the
caching allocator (during capture, from the graph's private pool, which the
graph keeps), so there is nothing cached to clear. The worker's environment
is built by `supervisor.Env` and never sets the variable, nor passes on the
Owner's. On an RTX 5070, the worker's own capture path (warm-up and
capture of an `addmm` on its side stream) left nothing for the clear to free
in the worker's environment, and left one block with the cache turned on. A
script repeating those steps showed what that block is: the 32 MiB workspace
the warm-up cached on the capture stream, which the recorded graph had baked
in. After the clear, a tensor allocated on that stream got the same address,
and replays of the graph overwrote 106,496 of its float32 values.

**Decision.** The shim's `torch._C._cuda_clearCublasWorkspaces()` returns
without sending anything (the user's call, 2026-12-16). On the worker the
clear would free nothing, so the result is the same, and like native
PyTorch it does not initialize CUDA or open a session. A test runs the
worker's own capture path in a process with the worker's environment and
checks that a clear frees nothing; as a control, the same run with the
cache on must free a block. A Go test checks that `supervisor.Env` sets no
`TORCH_CUBLAS*` variable even when the Owner's environment does.

**Alternatives.** Forward the clear to the worker as an ordered
`SessionRuntime` request without a reply, like `empty_cache()`: the same
result today, but a new request a Guest can send, which would become the
memory overwrite above if the worker's PyTorch ever cached workspaces.
Forward it and drop the session's recorded graphs first: safe, but every
call would make the worker record its graphs again. Keep the error:
programs that call it, such as `torch.compile`'s CUDA-graph trees, fail.

**Consequences.** One call leaves category 4; what remains there is
`torch.compile(backend="eager")` (W6). If a future PyTorch caches cuBLAS
workspaces by default, the worker test fails and this decision has to be
made again. Owners need no update: nothing is sent.

## ADR-162: A CUDA graph under the shim is the session's recorded work, registered at capture end and executed at each replay

**Context.** GH#316 category 2 lists 52 calls of `torch.cuda.CUDAGraph`,
`torch.cuda.graph`, `make_graphed_callables`, graph pools and graph
lifecycle hooks, and 4 graph annotation calls. Category 3 lists 6 graph debug
calls (`enable_debug_mode`, `debug_dump`, `get_graph_data`). Under
`reflop run` they raised `ReflopError`, and `is_current_stream_capturing()`
always returned false. A Guest has no CUDA, but the client already records
device work and sends it later as one graph (FlopIR). Natively, a capture
runs nothing; a replay reads the memory of the tensors the graph reads as it
is then, and writes the tensors the capture made and those it changed in
place. While testing, an existing bug turned up: torch 2.15's optimizers call
`torch.accelerator.current_stream().is_capturing()` on every `step()`, which
reached native CUDA on the shim's logical stream (ADR-160), so `Adam.step()`
raised under `reflop run` with torch 2.15 (and raised `ReflopError` before
0.8.8; #333).

**Decision.** The user's calls (2026-12-16), each the first of three
options:

1. A capture is the session's recording with the sending left out.
   `capture_begin()` flushes earlier work and puts the session in capture
   mode: its flush, fetch and free paths are replaced by ones that refuse or
   hold, as instance attributes, so the ordinary paths carry no check.
   `Storage.set` is swapped for the same span and keeps the value each tensor
   made before the capture had at its first write. `capture_end()` builds the
   trace with the ordinary flush, marked record-only, so no `Execute` is sent;
   then every tensor gets back its pre-capture value, and tensors the capture
   made become lazily zero (or keep an uploaded handle). `instantiate()`
   registers the graph. `replay()` flushes queued work, then sends one
   `Execute`: each input bound to its tensor's current handle, each written
   tensor rebound (or stored, the first time). A lazily zero tensor made before
   the capture that the capture reads is filled outside the graph, so replays
   read it instead of zeroing it. A tensor dropped inside the capture that the
   graph reads keeps its handle until the graph is reset or destroyed.
   `make_graphed_callables` is PyTorch 2.15's code with reFLOP tensor identity
   in place of `data_ptr()`. Hooks, pools, `keep_graph`, `reset()` and
   `torch.accelerator.Graph` follow PyTorch's Python. The logical streams get
   `is_capturing()`, which fixes the optimizer bug above.
2. Graph debug data comes from the Guest's own reFLOP graph: `debug_dump()`
   writes Graphviz DOT, one node per operation, and `get_graph_data()` returns
   PyTorch's layout with one `kernel` node per operation, the op's name as
   `kernel_name` and no launch dimensions. The `keep_graph` rules are
   PyTorch's.
3. Graph annotations behave as natively without `cuda-bindings`:
   `is_available()` is false, `mark_kernels()` records nothing, the
   registries stay empty, and `torch.cuda.graph(enable_annotations=True)`
   captures without them; options that need CUPTI raise PyTorch's errors.

Inside a capture, host reads, waits (`synchronize()`, seeds, RNG state,
timing events) and `reflop.capture` replays raise `ReflopError`, as native
CUDA raises "operation not permitted when stream is capturing"; the capture
then fails and changes nothing. One capture is underway at a time, and it
ends on the logical stream it began on, and on the thread that began it
unless `capture_error_mode` is `"relaxed"`. Raw graph handles stay category 5.
`register_generator_state()` raises: it needs explicit CUDA generators (W8),
and random ops on the default generator draw new values at every replay.

**Alternatives.** For the core design: build on `reflop.capture`, which runs
the step while recording it, so a captured `optimizer.step()` would be
applied once more than natively (correctness 2, security 5, performance 4;
recommendation 1); or keep the error (2/5/5, 1). For debug data: dump the
worker's real CUDA graph behind a W7 Owner opt-in, a new request that
exposes worker addresses and kernels, and the worker does not always make a
CUDA graph (4/3/4, 2); or keep the error and move the calls to #327
(2/5/5, 2). For annotations: record Guest-side annotations keyed by reFLOP
node index, keys no profiler knows (3/5/4, 2); or keep the error (2/5/5, 1).

**Consequences.** 62 calls leave categories 2 and 3; the two
`register_generator_state` entries move to the explicit-generator group
(W8). `docs/TORCH_COMPATIBILITY.md` lists 268 entries (20 / 128 / 36 / 84).
Nothing changes on the Owner: no request kind, no capability, and an older
reflopd runs the graphs. Known differences from a GPU, documented in the
Guest guide: a CPU tensor uploaded inside a capture is a constant of the
graph; work on every stream goes into the graph (ADR-160 runs all streams in
order); tensors the capture made read as zeros before the first replay
(natively, undefined); pools never make graphs share memory, and a graph
keeps the tensors it reads alive (natively, a later read may see reused or
freed memory); the built graph holds at most `max_nodes` operations, and
the trace recorded during a capture, dead operations included, at most
the larger of that and the client's flush size (20,000), so a capture
with many discarded results may need splitting even when its graph would
fit. A replay costs
what a `reflop.capture` replay costs: one `Execute`. Outside a capture,
ordinary work pays three attribute checks: two per flush (a capture that
began while the flush waited for the lock, and the record-only plan) and one
when a lazily zero tensor is first read. Per operation it pays nothing.

## ADR-163: A loop that reads nothing back is flushed at the end of an optimizer step

**Context.** #329: a training loop with no host read ran 2.5–5x slower
than the same loop reading `loss.item()` every step. Without a read, the
trace was flushed only at `FLUSH_NODES` (20,000), which cuts the steps at a
different point every time, so each flush was a graph the worker had never
seen. A new graph costs about 100 µs per node to register on the worker,
82% of it V4 meta inference. A flush size that is a multiple of the step,
or any cut at the same point of every step, recovered all of it.

**Decision.** The client registers a global `torch.optim` step post-hook
when its first session opens. At the end of each optimizer step, a session
that holds the optimizer's parameters (so a CPU optimizer's step never raises
another session's error) flushes its trace when no flush other than a length cut happened during the
step (the program read nothing) and either 300 nodes are pending
(`STEP_FLUSH_NODES`, `REFLOP_STEP_FLUSH_NODES`) or a length cut happened
inside the step (a step longer than `FLUSH_NODES`, whose cuts then fall at
the same points of every step). Nothing is flushed while `reflop.capture`,
`reflop.gcapture` or a CUDA graph capture records. 300 was the fastest of
1 (every step), 300, 1000, 3000 and 10,000 on the CPU worker; on an RTX 5070
loopback, 300 beat 1000 by 0.1–0.2 ms per step.

**Alternatives.** Memoize per-node meta inference in the worker: it would
also speed up programs whose graphs never repeat, but it sits in the
validation path, where only structural results may be reused and never a
per-execute check; it remains a separate idea in `PERFORMANCE.md`. Flush
after every optimizer step: about 15% slower than 300 for small steps (one
request per step). Detect the step period from the trace: more code for the
same result as the optimizer hook.

**Consequences.** Measured on the RTX 5070 loopback (MLP 256-512-512-10,
batch 64, median of 5 shuffled rounds, ms per step): no read with SGD 5.80 →
1.13, with Adam 8.82 → 1.90; `loss.item()` every step 1.74 → 1.71, every 5
steps 1.32 → 1.33 (unchanged: those loops are flushed by their reads and
the hook does nothing). The hook costs one Python call per optimizer step; the sessions of an
optimizer's parameters are found once and kept until its groups change.
Loops without a `torch.optim` optimizer are not covered; they can call
`reflop.step_boundary()`. Nothing changes on the Owner.

## ADR-164: torch.compile under the shim traces reFLOP tensors with Dynamo and runs their graphs through reFLOP

**Context.** GH#316 lists default `torch.compile(fn)` on CUDA tensors and
`backend="eager"` among the calls `reflop run` does not support: ADR-155
rejects every enabled compile before Dynamo starts. Dynamo cannot trace a
`RemoteTensor` as it is: the class has its own `__torch_dispatch__` and is
not a traceable wrapper subclass, so Dynamo treats it as a Python object and
inlines reFLOP's whole dispatch path, which fails. Once Dynamo wraps a
`RemoteTensor` as a plain tensor (a fake tensor on `reflop:0`), it records
the user's torch calls as for any device. `backend="eager"` and
`"aot_eager"` then gave the same loss and gradients as eager code on an RTX
5070 Owner. Inductor cannot lower the reflop device ("no scheduling
registered for device reflop"), and running Guest-generated code on the
Owner would break I1.

**Decision.** The user's call (2026-12-16), option A. The first enabled
`torch.compile` under the shim installs a small Dynamo integration
(`reflop/_shim_compile.py`); a program that never compiles keeps the plain
shim:

- Dynamo wraps a `RemoteTensor` as a plain tensor (`VariableBuilder._wrap`,
  `infer_subclass_type`), and AOTAutograd accepts it as a tangent
  (`__coerce_same_metadata_as_tangent__`).
- Dynamo skips the `reflop` package (`trace_rules.add`): the dispatch behind
  each op and the shim run as written, also in the eager parts between graph
  breaks. Dynamo still inlines every function named `__torch_function__`,
  so the shim's cuda-to-reflop mode gets a variant that maps devices with
  constants while compiling, including the `cuda:1` error.
- Inductor's wrapper hands a graph that holds reFLOP tensors back as
  Dynamo's own graph module, which runs through reFLOP's dispatch like the
  uncompiled code. Other backends compile it as asked. Every graph that holds
  reFLOP tensors checks at each call that its tensors belong to the shim's
  session: every session is `reflop:0` to Dynamo's guards.
- A CPU-only graph compiles with the requested backend, and
  `torch.cuda.is_available()` gives the Guest's own answer on that thread
  while it compiles. Triton is reported missing on the Guest. Dynamo's
  current-stream prologue asks the shim's logical stream (ADR-160).
- Two shim fixes Dynamo needs: `_exchange_device` and
  `_maybe_exchange_device` are separate functions (Dynamo keeps one handler
  per function), and the autocast constructor keeps its signature.

The integration checks that the PyTorch internals it hooks exist and raises
`ReflopError` otherwise. It was tested with PyTorch 2.10 and 2.15 (CPU and
CUDA builds); the client does not import on PyTorch older than 2.10.

**Alternatives.** Rated by the user (correctness, security, performance,
recommendation): A, 4/5/4, 5. B, run reFLOP graphs through AOTAutograd
(as `aot_eager`), 3/5/2, 1: it bypasses reFLOP's `__torch_function__` paths
(one node for attention, recurrent layers, deterministic algorithms) and
measured 1.47x. C, keep the error for Inductor and move the default-compile
entries to the policy-limits issue #327, 5/5/5, 2: `torch.compile(model)`,
the common form, would keep failing. Running Inductor's code on the Owner
breaks I1 and was not offered. Replacing compile with eager execution
without Dynamo was rejected on 2026-12-15 (no graph breaks, guards or
`fullgraph` errors). Making `RemoteTensor` a traceable wrapper subclass
would make AOTAutograd trace reFLOP's dispatch on fake inner tensors.

**Consequences.** Measured on an RTX 5070 loopback (three 512-wide linear
layers with GELU, attention and Adam, batch 8x16, median of 5 shuffled
rounds, ms per step): uncompiled 4.096, default `torch.compile` 4.083,
`backend="eager"` 4.092, `"aot_eager"` 5.903. Compiling gives no speedup on
reFLOP tensors; `reflop.capture` remains the way to make a step faster.
Inductor's `mode` and `options` do nothing for reFLOP graphs. Compiling a
frame reads and restores the CUDA RNG state (Dynamo's own bookkeeping), a
`SessionRuntime` round trip that an Owner older than 0.8.6 refuses.
Outside `reflop run`, `torch.compile` on reFLOP tensors is still
unsupported. The hooks are PyTorch internals and may move in a later
release; the subprocess tests in `tests/client/test_shim.py` run every
backend, graph breaks, `fullgraph`, recompiles, optimizer steps, autocast
and the session check. The Owner receives the same opset graphs as for
uncompiled code. ADR-155's rejection of enabled compilation no longer
applies.

## ADR-165: a contiguous handle with other size-1 strides is bound as a view with new-tensor strides (GH#340)

**Context.** V4 validates every graph input with the strides of a new
contiguous tensor (ADR-087), and E1 binds a handle that is not contiguous
as a contiguous copy (ADR-126). `is_contiguous` ignores the strides of
size-1 dims, so a handle such as a `[2, 8, 1, 1]` weight with strides
`[8, 1, 8, 8]` passed as it was. Nothing is read through those strides,
but kernels choose their output's memory format from them: a convolution
reads that weight as channels-last and wrote a channels-last output where
V4 had validated a contiguous one, and the execute failed with an E3
`ERROR_INTERNAL`. In-process sessions on PyTorch 2.11 hit it in the U-Net
of `tests/e2e/test_models.py`: 2.11's meta kernel for
`convolution_backward` gives channels-last gradients when `grad_output` is
channels-last, though the CPU kernel's are contiguous; outmeta's rule kept
the weight gradient's channels-last size-1 strides, AdamW carried them into
the weight, and the next forward failed. Sessions on an Owner fail the same
way on PyTorch 2.15, CPU and CUDA, for a stored tensor with such strides,
for example `w.permute(0, 3, 1, 2).clone()` of a `[2, 1, 1, 8]` tensor
read by a later convolution. It fails closed: no wrong values.

**Decision.**

- compile() records, per program, the directly read graph inputs with a
  size-1 or empty dim, and the strides of a new contiguous tensor of that
  shape. E1 binds a contiguous handle whose strides differ from those as an
  `as_strided` view with them: the same storage and offset, no copy. The
  view keeps an integer tensor's verified value range and is registered
  like ADR-126's copies: one view for a tensor bound to several inputs, a
  write to it is committed to the handle that holds the original, and the
  CUDA graph cache copies it in. An input bound to the same tensor but read
  only through `as_strided` gets the view too: it addresses the same
  storage, and a kernel that writes the view's copy then updates every slot
  that reads it, as when all of them held the handle's tensor.
- The convolution rules in `outmeta.py` give their outputs the exact
  strides of a new tensor in the memory format the kernel writes, size-1
  dims included, as the CPU and CUDA kernels do. On PyTorch 2.11 the client
  then records the gradient strides native PyTorch gives, and no handle
  gets such strides from that meta kernel. `test_outmeta.py` compares every
  stride for the convolutions.

**Alternatives.**

- Only the outmeta fix: closes the 2.11 path, but a Guest can still store
  such a tensor on any version, and the convolution fails.
- Making every stored output canonical at the commit: costs a stride check
  per stored output on every execute, and misses tensors stored by other
  paths.
- Documenting which PyTorch versions in-process sessions need (the
  issue's second option): leaves the Owner-side failure.

**Consequences.** A graph with no directly read input that has a size-1
or empty dim pays one truthiness check per bound tensor (about 8 ns);
otherwise such inputs pay a set lookup and a stride comparison, and a view
when their strides differ. A handle bound through a view is not donated
(ADR-120), since the handle still holds the original. New tests: in
`test_noncontiguous_binding.py`, `test_in_place_writes.py`,
`test_remote_strides.py`, and the two GH#340 cases in `test_outmeta.py`;
the U-Net case of `tests/e2e/test_models.py` passes on PyTorch 2.11.

## ADR-166: on a PyTorch newer than the pinned runtime, the worker keeps the pinned kernels' refusals (GH#343)

**Context.** V4's prechecks refuse what the kernels of the worker's pinned
runtime (`PINNED_TORCH`, PyTorch 2.15) refuse. CI installs the newest
PyTorch for the worker and security-corpus tests on purpose, to see kernel
changes before a runtime bump, and an in-process session runs the worker
on the Guest's PyTorch. PyTorch 2.16 accepts two calls the 2.15 kernels
refuse: `arange` with a complex dtype, and `huber_loss_backward` with
mixed float32 and float64 arguments. The meta-parity test reported them as
false rejections. Owner workers run 2.15 and are not affected.

**Decision.** The user's call (2026-12-17), option A. The worker keeps
refusing them on every PyTorch. `test_meta_parity.py` lists such refusals
in `NEWER`, by op and message, and accepts them only when the running
PyTorch's minor version is newer than `PINNED_TORCH`'s; there it checks
them like `DELIBERATE`, so an entry that no longer matches a refusal
fails. A runtime bump moves each entry into the prechecks or removes it.

**Alternatives.** Rated by the user (correctness, security, performance,
recommendation): A, 4/5/5, 5. B, accept the calls when the running
PyTorch is 2.16 or newer, 5/3/5, 2: V4 would trust kernels of a version
the worker is not validated on (no CUDA parity run, mixed-dtype output
metas unchecked). C, pin the worker and corpus CI jobs to the pinned
runtime and test the client on the newest in a new job, 4/5/5, 2: it
drops the early warning ci.yml keeps on purpose.

**Consequences.** On PyTorch 2.16 an in-process session refuses those two
calls where native PyTorch runs them, as an Owner does. CI passes on 2.16,
and the next runtime bump finds the list to resolve.

## ADR-167: Owner allowances, and the worker allocator's own settings, under reflop run (GH#316 W7a)

**Context.** GH#316's category 3 holds 128 PyTorch calls that would show
host-wide or other tenants' information, or let a Guest use the shared GPU
beyond its session. Without a policy they could never be supported, and
GH#316 could never close. The user's policy (2026-12-15): a call counts as
supported when it works as native once the Owner turns it on; it stays off
by default; the error says that the Owner has to turn it on and names the
command, and differs from the "reflopd too old" and "not supported" errors;
reflopd and the worker refuse it when it is off. This first part (W7a)
covers 24 of them: whole-GPU memory (5), NVML telemetry (5), the
per-process memory fraction (6), the caching allocator switch (6) and
`torch.cuda._sleep` (2). reflopd already ran `nvidia-smi` (about 20 ms a
run on an RTX 5070); native telemetry needs `nvidia-ml-py` on the Guest.

**Decision.** The user's calls (2026-12-17, each option A):
1. Allowances are per Guest (per pairing, as quotas): `reflopd allow
   <name> <allowance>...` and `reflopd disallow`, stored in `settings.json`,
   or an `[allow]` table in `reflopd.toml` that `settings.json` replaces per
   name. Unknown names are refused in either file.
2. A few allowances named by what they show or use, not one per PyTorch
   group or one "trusted" switch: `gpu-info` (whole-GPU memory and
   telemetry) and `sleep` here; later parts add theirs.
3. Audit: `allowances_changed` when the Owner changes them (written by the
   CLI), and `allowance_used` once per allowance per session.
4. Calls that act only on the Guest's own worker and show nothing new need
   no allowance, with the reason recorded here: the memory fraction (it can
   only lower what the worker's allocator reserves; V5 and the quotas are
   unchanged) and the caching switch (it slows only that worker; its
   `cudaFree` synchronizes only the worker's own context). `_sleep` holds
   the shared GPU, so it is an allowance.
5. `mem_get_info` and `accelerator.get_memory_info` are an ordered worker
   query per call (`SessionRuntime.OP_MEM_GET_INFO`): exact, after the
   Guest's queued allocations, one round trip, like `.item()`. They are
   typically called once to size a batch, unlike the allocator statistics
   that stay unsupported (ADR-158).
6. Telemetry: `GetGpuTelemetry` answers with an `nvidia-smi` sample, then
   reflopd pushes one about every second as a `KIND_GPU_TELEMETRY` event
   while the connection keeps a session on that GPU and the allowance
   holds. The client answers from the latest sample, asking again when it
   is over 3 s old (a reconnect). One sampler per GPU, at most one run per
   second whatever the number of Guests, counting failed runs; a request
   within a second of the last run gets that sample. The allowance is
   checked again after each run, right before a sample is sent, so a
   revocation applied during a run sends nothing more.

The handshake lists `owner_allow` (this reflopd knows allowances) and
`allow:<name>` for each allowance of the identity, so the client tells
"not allowed" from "too old" before sending anything. The list is a
snapshot of the connection's start: the client still asks reflopd when an
allowance is missing from it (`_sleep` then waits for the answer), since
the Owner may have allowed it since and a recovered session's worker has
it; reflopd's and the worker's checks decide. The worker capability
`session_allocator` covers the new `SessionRuntime` ops. reflopd checks the
allowance in force on each request (`ERROR_PERMISSION_DENIED`), so
`disallow` applies at once; `WorkerInit.owner_allowed` gives the worker the
allowances at session start for its own check. A new allowance reaches
sessions opened after it. The fraction and caching settings are kept by the
client and sent again to a worker that replaces the session's
(`reflop.recover`, `reflop.resume`). The worker's own memory decisions (CUDA
graph room, checkpoint staging, dataset copies) follow the fraction, it
records no CUDA graph while caching is off, and its out-of-memory error
names a fraction the Guest set.

**Alternatives.** Rated by the user (correctness, security, performance,
recommendation). Scope: daemon-wide like `[ops] capabilities`, 5/3/5, 2
(one switch opens it to every Guest, also later ones); both, a daemon
default with per-Guest overrides, 5/4/5, 3; no switch, everything on by
default, 5/1–2/3, 1 (every Guest would see the Owner's and other Guests'
GPU use, and tuning and an uncapped sleep would hold the shared GPU; it
would also reverse the 2026-12-15 policy). Granularity: one per PyTorch
group, 5/5/5, 3; one "trusted Guest" switch, 5/2/5, 1. Audit: every call,
5/5/3, 2; Owner changes only, 5/3/5, 3. Self-only groups behind an
allowance too, 3/5/5, 3. `mem_get_info` from the last pushed sample,
2/4/5, 2 (misses the Guest's own allocations); kept unsupported with the
statistics (GH#327), 2/5/5, 2. Telemetry with a round trip and a fresh
`nvidia-smi` per call, 4/4/2, 2; with NVML loaded into reflopd through
purego for unrounded values, 5/3/5, 3.

**Consequences.** 24 category 3 calls are supported; 104 remain (tuning,
allocator snapshots and memory pools, green contexts: W7b–W7d). Telemetry
can be up to about a second old, memory comes in MiB and power in 10 mW
steps (`nvidia-smi`'s resolution), and a value the GPU does not report
raises `RuntimeError`. Under `reflop run`, a CUDA graph capture with
caching off works where native CUDA fails, since the capture records
reFLOP work and the worker then records no CUDA graph. reflopd now runs
`nvidia-smi` in response to Guest requests, rate-limited per GPU, with a
fixed query and no Guest-chosen argument.

`disallow` applies at once only once the running reflopd has reloaded:
`reflopd allow` and `disallow` report a reload the daemon refused (the
change stays saved, and running the command again retries it). Deleting an
identity (`reflopd users delete`) deletes its allowances, so a later Guest
paired under the same name starts with none. An older reflopd refuses a
configuration with allowances saved: going back means taking them out
first (Owner guide).

## ADR-168: TunableOp under reflop run, with the Owner's tuning allowance and signed results files (GH#316 W7b)

**Context.** GH#316's category 3 has 58 PyTorch calls that tune the
worker's kernels: TunableOp (`torch.cuda.tunable`, its `torch._C`
bindings and its results files), the cuBLAS and cuBLASLt workspace sizes,
and the cuDNN benchmark limit. Under `reflop run` they raised
`ReflopError`, or were missing on a Guest without CUDA. Measured on an RTX
5070 (torch 2.15.0+cu132): TunableOp tunes on CUDA (a 512 x 512 matmul took
59 ms the first time, 0.06 ms after); with the tuning limits at 10^6 one
GEMM held the GPU for minutes; `read_file` accepts any solution name, and a
made-up `Gemm_Cublaslt_id_99999_tile_9999_...` reached cuBLASLt's algorithm
configuration (it did not crash, but nothing documents that cuBLASLt checks
every field); a 256 MiB cuBLAS workspace raised one matmul's peak to 260 MiB
while V5 charged a fixed 32 MiB; while tuning, a GEMM whose shape is new
allocates outside V5: copies of its operands and result filling a rotating
buffer of the size the Guest sets (up to about 2 GiB), or one copy of the
result without a buffer, and about 7.5 more copies of the result with the
numerical check on, whatever the number of candidates (an 8192 x 8192
GEMM used 2146 MiB where V5 charged 288). Tuning is skipped during a CUDA graph capture,
deterministic mode does not stop it, and `PYTORCH_TUNABLEOP_*` variables
take precedence over the API. The cuDNN benchmark mode itself is already a
Guest numerics switch (`allowedNumerics`).

**Decision.** The user's calls (2026-12-17, each option A):
1. Only turning TunableOp on needs an allowance, `tuning` (ADR-167): tuning
   holds the shared GPU for as long as the Guest's limits say. The values
   are PyTorch's, with no cap, as for `sleep`; `execute_wall_ms`, pause and
   kill still apply. Every other setting takes effect only while TunableOp
   is on, or acts on the Guest's own worker, so it needs none.
2. A results file stays the Guest's, in PyTorch's format, and the worker
   loads only results it found for that identity. Each result the worker
   reports carries an HMAC-SHA256 over the record, the worker's
   validators and its GPU's name and compute capability. The key is reflopd's, derived per identity from its server
   key (`WorkerInit.tuning_key`). The client writes the MACs to
   `<file>.reflop-sig` beside the file. `read_file` loads records whose MAC
   matches and records with the `Default` solution, which names no
   algorithm, and refuses the file naming the first other record. When
   TunableOp is first turned on, the file it would read (PyTorch reads it
   at first use) is loaded the same way, but other records are skipped
   with a warning.
   Taking `tuning` away applies to running sessions too: when a reload
   changes an identity's allowances, reflopd sends each of its running
   workers an `OwnerAllowed` message, and a worker that lost `tuning`
   turns TunableOp off at once, so its GEMMs use PyTorch's default kernels
   again; given back, it turns TunableOp on again if the Guest had it on.
   The worker's own checks of the other allowances follow the same
   message. A worker that replaces the session's after the Owner took
   `tuning` away gets the other settings; turning TunableOp on there is
   refused with a warning, and the Guest process then records TunableOp
   as off until `enable(True)` is called again (pinned on by
   `PYTORCH_TUNABLEOP_ENABLED=1`, it stays recorded on and is tried again
   at the next recover or resume). Only the missing allowance is handled
   so; any other error is raised.
3. The workspace sizes need no allowance: V5 charges each cuBLAS call the
   larger of the two sizes the session uses. While TunableOp tunes, it also
   charges each GEMM what tuning it allocates (`cost.tuning_bytes`): with a
   rotating buffer of R bytes (`get_rotating_buffer_size()`, what PyTorch
   uses after its own checks), R plus its operands and result, otherwise
   its result, plus 8 times its result with the numerical check on. For a
   cuBLAS op or an op with GEMMs inside (the RNN natives, cdist, sdpa),
   the operands are its inputs plus its own temporaries and the result its
   outputs plus its temporaries, since an inner GEMM may read a temporary
   (affine_grid's base grid) or write an output (cdist, an RNN backward's
   weight gradients). This over-bounds on purpose: the temporaries include
   cuBLAS and cuSOLVER workspaces, which no GEMM reads or writes, and with
   the numerical check they are charged nine times (about 340 MiB too
   much for a 4096 x 4096 cdist). It costs only quota headroom, and only
   while TunableOp tunes. A program registered before a change is
   analyzed again, and checked against the device and the quota, before
   its next execute or registration; a program that fails that check is
   checked again every time.

How it works. The settings live in the Guest process, as PyTorch keeps
them per process, and go to the session's worker with `SessionRuntime`
`OP_SET_TUNING` (only the fields set, in the session's order, without a
round trip); recover and resume send them again. `PYTORCH_TUNABLEOP_*` in
the Guest's environment pin the settings PyTorch's C++ reads before its
API (`ENABLED=1`, `TUNING=0`, `RECORD_UNTUNED=1`, `WILDCARD_FALLBACK=1`,
the numeric limits, `NUMERICAL_CHECK=1`) and name the files. Getters
answer from the process; values the worker computes (the defaults, the
rotating buffer in bytes, the validators) are asked once per change. A
worker that replaces the session's also reads the files read before. The
process writes the results file at exit, with all the worker's results,
when TunableOp found any it had not read (records skipped as unsigned
count as not read), waiting at most 5 seconds and sending no queued work; GEMMs recorded untuned are
appended to `tunableop_untuned0.csv` (or `PYTORCH_TUNABLEOP_UNTUNED_FILENAME`).
`torch.backends.cudnn.benchmark_limit` is installed on the module, which
otherwise holds the bindings it found at import. `tune_gemm_in_file` is
PyTorch's own Python over these calls; `mgpu_tune_gemm_in_file` stays
unsupported (several devices). The worker records its CUDA graphs again
when TunableOp goes on or off, a workspace size changes or results are
loaded or cleared, not when only the tuning limits or the dynamic dims mask
change: those affect only shapes not tuned yet, which are tuned in the eager
runs before a graph is recorded. The mask stack is the Guest process's,
not each thread's. TunableOp reads results only from a path, and a worker's
Python writes only through descriptors reflopd passes (R6): reflopd passes a
fresh file in the worker's own scratch directory as fd 6
(`supervisor.TuningLoadFile`), which the sandbox helper now keeps open with
fds 3 and 4. The worker checks that the descriptor is still the file at
that path before each load. The worker checks every value before it
changes anything, PyTorch's positive tolerances included, and V5's charge
and the recorded graphs follow what PyTorch uses even if PyTorch refuses a
value midway. On the Guest, the settings lock is never held across a
request, so it cannot cross the session lock recovery holds. The worker's own TunableOp files (results at
exit, untuned records) are in its scratch directory, its working directory,
which is per session.

**Alternatives.** Rated by the user (correctness, security, performance,
recommendation). Gating: an allowance plus worker caps on the tuning
duration and iterations, 4/5/5, 3 (getters would report values the worker
does not use); no allowance, 5/2/5, 1 (any Guest could hold the shared GPU,
against the `sleep` precedent). Results files: accept any record as PyTorch
does, 5/2/5, 2 (Guest-chosen algorithm configurations into cuBLASLt, the
#155 class if it misses a check); leave `read_file` unsupported and move it
to GH#327, 2/5/5, 2. Workspaces: behind the `tuning` allowance, 5/5/5, 3
(harmless calls would fail on a default Owner, against ADR-167's decision
4); only sizes up to the defaults with V5 unchanged, 3/5/5, 2. Not asked:
charging tuning's copies in V5 follows from decision 3; a per-request
file descriptor over the fd channel, instead of one at spawn, would need
reflopd to read each tuning request.

**Consequences.** 58 more category 3 calls are supported (46 left:
allocator snapshots, memory pools, green contexts; W7c, W7d). A results
file edited by hand, or written by native PyTorch on the same kind of GPU,
loads only its `Default` records; a file loses its signatures when the
Owner's server key changes, and TunableOp then tunes again. Results tuned
before a recover or resume are found again only from a file. While
TunableOp tunes, V5 counts tuning's copies for every cuBLAS call,
including calls whose shape is already tuned, so a Guest near its quota
fits less. The caching allocator rounds the buffer's many small copies up
(about 80 MiB more for a 512 MiB buffer of 576 KiB operands, measured),
which V5 does not count for any tensor. Turning TunableOp on reads the
results file when TunableOp is turned on, where PyTorch reads it at the
first GEMM; a `set_filename()` after `enable()` reads the new file when
the first one was not there, and nothing is read while untuned GEMMs are
recorded, as in PyTorch. A Guest's results in
`get_results()` carry the Owner's PyTorch and cuBLASLt versions and GPU
name, which `torch.cuda.get_device_name()` already shows.

## ADR-169: allocator history, snapshots and memory pools under reflop run (GH#316 W7c)

**Context.** GH#316's category 3 had 29 calls on the CUDA caching
allocator's diagnostics and pools: `torch.cuda.memory._record_memory_history`,
`_snapshot`, `_dump_snapshot`, `memory_snapshot`, the memory metadata calls,
the OOM observer, `torch.cuda.MemPool` and `use_mem_pool`, and their
`torch._C` bindings. Under `reflop run` they raised `ReflopError` or were
missing on a Guest without CUDA. Measured on an RTX 5070 (torch 2.15.0+cu132):
a native snapshot holds real addresses, the process's C++ and Python frames
(Owner paths) and stream pointers, and its OOM entries carry the whole GPU's
free memory; the worker's frames would show the executor, not the Guest's
code; capturing a Python stack on the Guest costs about 0.4 µs; recording
history without stacks costs the worker about 0.36 µs per allocation (only
while on) and about 60 bytes per entry; a live `MemPool`'s cache survives
`empty_cache()`; `_cuda_beginAllocateCurrentStreamToPool` works only during a
capture; the innermost `use_mem_pool` wins; with a memory fraction set the
observer's total is the fraction's limit.

**Decision.** The user's calls (2026-12-17, each option A):
1. Snapshots and history are the session worker's own, redacted, with the
   Guest's frames and no allowance (ADR-167 decision 4: they show only the
   Guest's own worker). The worker records with `context=None` and at most
   1,000,000 entries. A snapshot shifts every address by a random
   per-session multiple of 2 MiB, numbers streams in the order they appear,
   shows the worker's own pools as the default pool, keeps a fixed set of
   typed allocator settings, and must fit one frame. The Guest gives each
   op it records a site: an interned (memory metadata, Python stack) pair,
   kept in the Guest process (I12); the worker sets the site's number as
   the thread's memory metadata while the op's node runs, so trace entries
   come back with it, and remembers the site of each stored handle for the
   snapshot's blocks. The Guest rebuilds PyTorch's snapshot dictionary with
   its own frames, following PyTorch's rules for which entries carry frames
   under each `context` (a free under `"alloc"` shows its allocation's).
2. Memory pools are real pools of the worker's allocator. A thread's
   `use_mem_pool` block tags the ops it records with the pool's number,
   and the worker runs those nodes with the pool begun for its thread. Pool
   ids are `(0, n)`, numbered with `graph_pool_handle()`. `use_count`
   counts the object, open blocks and CUDA graphs that captured into or
   retained the pool. A trace keeps the pool object alive, and a dropped
   pool is released on the Owner with the next frees, after the work that
   used it; it stays the session's until the Owner confirms, and a refused
   release is sent again. A session holds at most 1,024 pools; the cache of
   pools without `use_on_oom` is subtracted from the worker's free-memory
   estimates (`allocator.held_by_pools`). A program with pool tags reuses
   no buffer (donation, clone elision), which would leave memory in another
   pool, and its outputs' lazy conj/neg bits resolve in their node's pool.
   Inside a `torch.cuda.graph()` capture pools stay tokens (ADR-162).
   `_cuda_getAllocator()` is a token for the default allocator.
3. `_cuda_getCheckpointState`, `_cuda_setCheckpointPoolState`,
   `_cuda_CUDAAllocator_AllocatorState`, `_cuda_checkPoolLiveAllocations`,
   `_cuda_annotateMemory` and `_cuda_allocationTraceback` move to the
   policy-limits issue #327: they take native pointers or restore the
   allocator's pool state, and only Inductor's CUDA graph trees use them,
   which never run under `reflop run` (ADR-164).
   `torch.cuda.memory._annotate_tensor()` works by tensor instead.
4. The whole GPU's free memory (OOM observer argument, OOM trace entries)
   is the real value with `gpu-info` and 0 without it. The worker checks the
   allowances it has; reflopd zeroes it again in `deliver` unless the
   configuration in force allows `gpu-info`, and records the session's
   first such disclosure as a use of `gpu-info` (`allowance_used`). Observers run on the Guest
   thread that is about to raise the OOM error (`_syncs.wait`,
   `Session.raise_failed`), with the worker allocator's size, total and
   free memory. The record goes only with the error that caught that OOM.
   A callback that raises is reported as a warning, and the OOM error is
   still raised.

How it works. SessionRuntime ops 20–27 (capability `session_memory`):
record history, snapshot, create and release pools, annotate, and three
tag ops. An execute's sites and pools travel in `OP_TAG_NEXT_EXECUTE`
right before it with a nonce the Execute carries (`tag_nonce`); an
upload's go in `OP_TAG_NEXT_UPLOAD`, naming its handle. reflopd never holds
or refuses these two, nor `OP_CREATE_MEM_POOL`, while the Owner has paused
(uploads go on while paused, a held execute must find its tags later, a
tag must not overtake the create of its pool, and a create allocates
nothing), and only when they release no pool. The worker keeps tags keyed
by nonce or handle: as many as reflopd can hold requests (4,096 per kind)
and at most 4M sites and pools in all, the oldest dropped.
While any wait, an instance attribute stands in for `execute` or `upload`;
a request without tags runs untagged and leaves the others waiting. Frees
with sites go as `OP_FREE_TAGGED`. A pool create the worker refuses (its
limit) is forgotten by the Guest, and releases go in batches of at most
1,024; a release that cannot be sent waits for the next frees.
A trace entry shows frames by the context it was recorded with, as PyTorch
keeps them. On
the Guest, the hooks (`record_values`, `_upload`, `release`, `_execute`,
`_send_frees`) are instance attributes installed only while history is on,
a pool block is open or the session has pools. A tagged execute builds its
graph once more on the Guest to map trace nodes to graph nodes. Recover and
resume send the history settings and the live pools (empty) again. The
worker always takes the allocator's whole snapshot and filters pools
itself: PyTorch 2.14's snapshot binding drops a reference to each item of
its pool-id tuple (fixed in 2.15), and the cu126 runtime pins 2.14.1. A
handle's site holds only while it keeps the storage it was recorded with.

**Alternatives.** Rated by the user (correctness, security, performance,
recommendation). Snapshots: behind an `allocator-debug` allowance, 4/5/5, 3
(the Owner must act for a self-only feature); frames always empty, 3/4/5,
2; move to #327, 1/5/5, 1. Pools: tokens only, as CUDA graph pools are,
3/5/5, 2 (no isolation, empty pool snapshots); move to #327, 1/5/5, 1. The
six calls: category 5, 3/5/5, 3; synthetic `data_ptr` values, 2/3/4, 1.
`device_free`: the observer needs `gpu-info`, 4/5/5, 3; always real,
5/2/5, 1. Not asked: the tags first rode on `Execute`, `UploadTensor` and
`Free` as fields, but checking for them cost about 0.1 µs per execute
(16.04 → 16.19 µs in a shuffled A/B against main, main against a copy of
itself identical), against the rule that an enhancement may not slow the
supported workload; in separate requests the worker's execute path is
main's (16.31 vs 16.42 µs, within noise).

**Consequences.** 23 more category 3 calls are supported and 6 move to
#327; 17 are left (green contexts, W7d). C++ frames are never shown, also
with `stacks="all"`. A tensor dropped before its work was sent is freed
after the last op that reads it, so its free shows that op's line. Memory
the worker uses for itself shows in the default pool with no frames.
External annotations, host segments and host traces are always empty. An
observer runs when the error reaches the Guest, which can be after later
lines ran. While history is on, each op costs the Guest a stack capture
and each tagged execute a second graph build.

## ADR-170: CUDA green contexts under reflop run (GH#316 W7d)

**Context.** GH#316's category 3 had 17 calls on CUDA green contexts:
`torch.cuda.green_contexts.GreenContext` (constructor, `create`, `split`,
`Stream`, `set_context`, `pop_context`, `max_workqueue_concurrency`),
`SMPartition.from_device` and `split`, `is_localization_supported`, and the
`torch.cuda.GreenContext` aliases. Under `reflop run` they raised
`ReflopError`. A green context limits the kernels on its streams to a set of
SMs; PyTorch 2.15 builds them with `cuda.bindings`, which the worker runtime
ships (13.5 in cu132, 12.9 in cu126). W4 made Guest streams names for points
in the session's order, run on one worker stream (ADR-160). Measured on an
RTX 5070 (48 SMs, driver 595.71, CUDA 13.2, torch 2.15.0+cu132): a 4096²
matmul takes 1.17 ms on all SMs and 6.85 / 3.42 / 2.30 ms on 8 / 16 / 24 SMs
through the shim; a green context takes about 5 MiB of device memory and a
stream about 0.5 MiB, both outside the caching allocator; and
`cuGreenCtxDestroy` does not give the context's memory back (about 4 MiB stays
per context created and destroyed, in raw driver calls as through PyTorch), so
a program that makes and drops contexts in a loop grows the process's GPU
memory without bound. The API changed across the PyTorch versions Guests
run: 2.10 and 2.11 have `create(num_sms, device_id=0)` on a C++ class, 2.12
and 2.13 add workqueue options, 2.14 is a Python class with deprecated
`set_context`, 2.15 adds `SMPartition`, `split` and locality domains.

**Decision.** The user's calls (2026-12-17, each option A, asked in Korean
with ratings):
1. Real green contexts in the worker (correctness 4, security 4,
   performance 4; recommendation 4). A Guest `GreenContext` is a green
   context of the session's worker, made with the driver calls PyTorch
   2.15 uses. Ops a thread records while one of its streams is current
   carry the context's number in `Tags.contexts`, sent as ADR-169 sends
   sites and pools (`OP_TAG_NEXT_EXECUTE`, bound by nonce), so an untagged
   execute takes main's path. The worker runs such a node on the context's
   stream: before it, that stream waits for the session's stream; at the
   next node elsewhere and at the end, the session's stream waits for it.
   The order of ADR-160 holds and nothing overlaps, so a block the caching
   allocator frees on one stream is reused there only after the other
   stream's earlier work. Tagged executes never use worker CUDA graphs.
   Inside a `torch.cuda.graph()` capture the ops carry no context, and
   replays of it and of `reflop.capture` and `reflop.gcapture` steps send an
   untagged execute: they run on all SMs.
2. Workqueue options as native (5/3/5; 4): `workqueue_scope="balanced"`,
   `workqueue_concurrency_limit` and `max_workqueue_concurrency()` work
   with no allowance, knowing a balanced context shares hardware queues
   with other tenants' balanced contexts on the GPU.

How it works. SessionRuntime ops 28–31 (capability
`session_green_contexts`): `OP_GREEN_CONTEXT_INFO` (the lower of the
driver's and `cuda.bindings`' CUDA versions, the device's SM resource,
locality domains, the workqueue limit), `OP_CREATE_GREEN_CONTEXT`,
`OP_SM_PARTITIONS` and `OP_RELEASE_GREEN_CONTEXTS`. An `SMPartition` is a
list of steps from the whole device (`SmStep`: a split by count, a split
into groups taking one or the remainder, a context's own resource) that the
worker evaluates each time, so it holds no partition objects and a recover
needs nothing for them. The Guest checks arguments as PyTorch does and
raises PyTorch's errors for a worker whose CUDA is too old (12.8 for green
contexts, 13.1 for splits and workqueues, 13.4 for locality); what the
driver refuses comes back as `green_error` and is raised as PyTorch's
`RuntimeError`. The worker never destroys a native context while the
session lasts: contexts with the same settings (canonical steps, scope,
limit) share one native context and one stream, a dropped one serves the
next with its settings, and a session makes at most 64, counting any the
worker had to destroy after a later call failed (`ERROR_RESOURCE_LIMIT`),
about 350 MiB at most. At most 4,096 Guest contexts are alive at once. A
Guest stream of context n has id 2^40 + 64n + slot (`Stream()` hands out 32
in turn, as PyTorch's pool does; slot 0 is `set_context`'s); the Guest's
record hook is installed only while some thread's current stream is a
context's (`_shim_streams.on_green`). A dropped context is released with
the next frees, after the work that used it (a trace keeps it), and reflopd
holds a request that releases contexts while paused. Recover and resume
make the live contexts again, oldest first, waiting for each; one the new
worker refuses is left out with a `RuntimeWarning`, and the ops on its
streams run on all SMs. Recover records the checkpoint's new owner and
rewinds the Guest's objects even when making contexts again fails, and
applies the allocator settings before it makes them. A thread whose
current stream is a context's keeps that context alive, and so do a
stream saved by `with stream:` and a stream wrapper rebuilt from its id
(`current_stream()`). A context made
from another's resource (`ctx.sm_partition`) has that one's settings, so a
chain of them shares one native context. Releases of pools and contexts
apply before any op, also one the worker answers early. An execute whose
tags the worker refused (an unknown pool or context) or dropped (more
waited than reflopd can hold requests) is refused instead of running
untagged, outside its pools and contexts; this changes ADR-169 for sites
and pools too. On older PyTorch the shim
keeps that version's API: `create`'s signature, only the attributes the
installed class has, `set_context`'s deprecation warning only where
PyTorch has it.

**Alternatives.** Rated by the user (correctness, security, performance,
recommendation). Native-looking objects without `cuda.bindings` on the
Owner, as CUDA graph annotations are answered (ADR-162), 3/5/5, 3: no SM
limit, so a program measuring its partitions sees nothing change. Objects
without an SM limit, 2/5/5, 2. Move to #327, 1/5/5, 1. Workqueue options
behind a new Owner allowance, 4/5/5, 3; workqueue options to #327, 3/5/5, 2.
Not asked: destroying native contexts when the Guest drops them, as
PyTorch does, would let a loop grow the worker's GPU memory outside every
quota (the driver keeps it); real overlap between green streams was ruled
out with ADR-160 (donation and allocator reuse across streams).

**Consequences.** The 17 calls are supported; category 3 of GH#316 has none
left besides the 6 in #327. A small MLP training step on a green context's
stream took 3.29 ms against 2.78 ms on the session's stream (loopback,
shuffled rounds, 1.18x), for the tags, the second graph build of a tagged
execute and no worker CUDA graph; programs without green contexts pay
nothing. Contexts with the same settings are one context on the Owner,
which a program cannot tell apart, since their work never overlaps. A
program that needs more than 64 different settings in one session gets
`ReflopError`. In replays of a graph capture, `reflop.capture` or
`reflop.gcapture` a context's SM limit does not apply. Each context's
stream keeps its own caching-allocator cache, as any CUDA stream does, so a
GEMM's cuBLAS workspace stays cached there (the worker runs without
`TORCH_CUBLAS_WORKSPACE_CACHE`, ADR-161, so nothing stays allocated;
measured: 8 green streams, 272 MiB reserved, 0 allocated); `empty_cache()`
and the allocator's retry after an OOM free it.

## ADR-171: explicit CUDA generators under reflop run (GH#316 W8a)

**Context.** `torch.Generator(device="cuda")` under `reflop run`, and
`torch.Generator(device=<reflop device>)`, raised `ReflopError`: a graph's
`Generator` arguments had to be None ("generators are server-managed"), so
every random op drew from the session's default generator (ADR-158). PyTorch
2.15 lets only C++ backends provide device generators, and it hands a
backend's dispatch a new Python wrapper of the same C++ generator, so an
object made in Python cannot carry anything to the op that uses it (checked:
the wrapper in `__torch_dispatch__` is not the object the program holds).
`CUDAGraph.register_generator_state` (2 rows) depended on such generators.

**Decision.** The user's call (2026-12-17, W8 decision 1, option A;
correctness 5, security 4, performance 5; recommendation 5): real
per-session generators of the worker.
- The Guest object is a `torch._C.Generator` subclass on the CPU whose own
  seed is the worker generator's id, a random 63-bit number; any wrapper of
  it reads that id back with `initial_seed()`. Its Python methods act on the
  worker (`OP_GENERATOR`, capability `session_generators`): create,
  `manual_seed`, `get_state`/`set_state`, `get_offset`/`set_offset`,
  `clone_state`, `graphsafe_get_state`/`graphsafe_set_state` and, where the
  Guest's PyTorch has it, `philox_state`. `device` reports `cuda:0` under the
  shim, the reflop device otherwise.
- A graph node's `Generator` argument is `Arg.generator`, the id
  (`graph.GenRef`, at most 64 per graph). The worker looks each one up
  before `bind` allocates anything and puts it in an extra slot of the
  execute's scalar list (`Executor.generators_of`, behind the same
  `prog.e2` test as the scalar rechecks, so other programs' execute path is
  unchanged); an id the session does not hold fails the execute before it
  runs. Programs that
  name one are never recorded as worker CUDA graphs.
- State changes are in order with queued ops; calls that return a value or
  whose argument the worker checks wait for it. A bad state is tried on a
  scratch generator first. A session holds at most 1,024, also after a
  checkpoint restore adds the generators it saved.
- A dropped generator is released with the next frees, after its work (the
  trace keeps the object). A checkpoint saves each generator's state
  (`__reflop__/rng/gen/<id>`); restore checks and loads them with the
  default generators'. After recover or resume the client sends its live
  generators and their seeds (`ACTION_SYNC`): the worker keeps the restored
  ones, makes the rest from their seeds and drops the others.
- `register_generator_state` takes such a generator (and refuses another
  device's, as natively): every replay is an execute of the captured graph,
  which draws from the generator and advances it.
- `random_(low, high)` and `torch.randint` with a generator go to a new
  opset op, `aten.randint.low_generator` (id 607, the same precheck as
  `randint.low`), which draws what `random_` draws natively. Ops reFLOP runs
  on the Guest's CPU (`randperm.generator`, `cauchy`, `log_normal`,
  `geometric`, `poisson`, `randint_like`), `random_()` without bounds and
  `random_(low, None)` on an int64 tensor (kernels reFLOP does not have)
  refuse a session generator with
  `UnsupportedOperatorError`: the local stand-in's state is not the
  generator's. Against an older reflopd, `torch.Generator` raises
  `DeviceGeneratorError` (a `NotImplementedError`), as before. A CPU generator on a reFLOP op raises PyTorch's
  `RuntimeError`. Reference meta kernels that refuse any generator
  (`exponential`) are retried without it on the Guest: a meta kernel draws
  nothing.

**Alternatives.** Rated by the user. Guest-side emulation, a seed drawn from
a Guest CPU generator for each call onto the default generator, 2/5/4, 2:
the numbers differ from native. Move to #327, 1/5/5, 1. Not asked: making
the token CPU generator's state follow the Guest's seed (so local fallbacks
would draw something seeded) changes `initial_seed()`, which must stay the
id; adding `aten.randperm.generator` to the opset is left for later.

**Consequences.** The 3 calls are supported. Measured in-process on an RTX
5070 (torch 2.15): `randn`, `uniform_`, `bernoulli`, `multinomial`,
`exponential_`, the state and the offset match a native CUDA generator
seeded alike. Generators that shared a state (`graphsafe_get_state`) are
restored from a checkpoint as separate copies. After `reflop.resume()` in a
new process the program's generators are new objects, which a checkpoint
cannot name. Programs that draw from an explicit generator run without
worker CUDA graphs, so a step loop on one runs the eager plan each time.
The generator's id is part of the graph, so code that makes a new
generator for each call (diffusers pipelines) registers new graphs for
that call; binding generators as graph inputs (`GraphInput.KIND_GENERATOR`,
unused so far) would keep the hash and is left for later.

From the GitHub CodeRabbit review: the Guest object is a CPU generator, so
the shim's torch-function mode raises PyTorch's "Expected a 'cpu' device
type for generator" for a CPU op given it (none of the op's tensors is a
reFLOP tensor; a factory, with no tensor, names a reFLOP device or the
default device is one),
and every path that runs an op on the Guest's CPU (also
`placement("local")`) refuses it. `initial_seed()` reads the seed from the
worker's state (its first 8 bytes, for CUDA and CPU generators), so it is
right after `set_state`, a graph-safe share or a recovery; the Guest keeps
a seed only to make a generator again after a recovery that restored no
state for it, updated under the session lock in request order and shared
by generators that share a state (`graphsafe_get_state`), and taken from
the worker's answer to the sync after a recovery (a restored state's own
seed). The Guest
counts live generators against the same 1,024, so the worker never refuses
a construction that a later sync of the table would carry, and the sync
after a recovery is answered, so a refusal fails the recovery. A
`torch.cuda.graph()` capture keeps the generators its ops name alive until
the graph is reset, registered or not, and `register_generator_state`
takes one of the reflop device as well. Two findings outside generators
were fixed with them, both older than this change: a random op whose
outputs nothing read before a flush was left out of the graph, so its
generator (the default one too) did not advance, and random ops are now
roots of the graph (a flush with nothing else to send gives the last one's
output a temporary handle, freed at once; a `reflop.capture` step of only
such draws runs them as eager work and stays eager; a `torch.cuda.graph()`
capture of only such draws still leaves them out); a `random_` into an
overlapping destination is refused before its draw is recorded; `random_(lo, hi)` on a non-contiguous destination drew
in its logical order, and now draws in its memory order, as PyTorch's
TensorIterator does. Not done: outside `reflop run` no torch-function mode sees a CPU op, so a
generator of the reflop device given to one draws from its CPU stand-in
(a mode for every call would cost every program); an Owner downgraded to a reflopd older than
0.9.0 restores a checkpoint's tensors but not its generators (executes
that name them are refused, and its next checkpoint no longer holds their
states); and `session_generators` in `[ops] capabilities` hides the
capability from Guests without refusing it on the worker, as for every
`session_` capability, which are protocol features, not Owner toggles
(the toggles are the Tier 2 groups the Owner guide lists).

## ADR-172: conjugate views, attention eligibility and sparse layouts under reflop run (GH#316 W8b)

**Context.** GH#316's category 2 still held, among others, the conjugate
bit of `conj()` views (2 rows), the three `torch.backends.cuda.can_use_*_attention`
checks (3) and sparse, nested and quantized layouts (5). The client stores a
`conj()` view as a materialized `conj_physical` step of the view chain (the
wrapper and its meta cannot carry PyTorch's bit), so values were right but
`is_conj()` was always `False` and `as_strided` on such a view was refused,
because `as_strided` addresses the storage and the conjugated step has a
storage of its own. Under reFLOP the worker, not PyTorch's dispatcher,
chooses the attention kernel (`natives.kernel`, ADR-071). reFLOP graphs hold
strided tensors only.

**Decision.** The user's calls (2026-12-18, W8 decisions 2, 4 and 5, each
option A; asked in Korean with ratings):
- Conjugate views (5/5/5; 5): `RemoteTensor.__torch_function__` answers
  `is_conj`, `resolve_conj` and `view_as_real` (one membership test shared
  with the backward calls, which had one of their own, so other calls pay
  nothing new). The bit is the
  parity of conjugating steps in the view chain, for complex dtypes: views
  keep it, `clone`, copies and arithmetic drop it, two `conj()` cancel, as
  natively. `resolve_conj` of such a view is a clone; `view_as_real` refuses
  it with PyTorch's message. `as_strided` on it applies to the chain
  without its conjugating steps, then conjugates once more if they were
  odd in number, which is what PyTorch's bit does. A `conj()` step reports a
  new tensor's contiguous layout with offset 0, not its source's, so this
  holds only when what every `conj()` in the chain conjugates has that
  layout in its storage (a view, reshape or unsqueeze of the whole tensor,
  or an `as_strided` of it): `as_strided` on the `conj()` of a slice, step
  or transpose is refused, even under a second `conj()`, since arguments taken from its `stride()` or
  `storage_offset()` would read other elements than natively, and so is
  `as_strided_` on any `conj()` view.
- Attention eligibility (4/5/5; 5): for reflop tensors the checks say
  whether the worker's `reflop.sdpa` runs that kernel for the params: the
  worker's rule, evaluated on the Guest from the shapes, dtypes, the
  session's deterministic setting and the worker's probe, which the worker
  now reports as capabilities (`sdpa_flash`, `sdpa_efficient_<dtype>`):
  strings, which older clients ignore, where new `DeviceInfo` fields would
  fail their unknown-field check. Key and value count at the query's heads,
  as `sdpa()` repeats them for `enable_gqa`, which before PyTorch 2.13 reFLOP
  decomposes. A mask or dropout (reFLOP computes those with separate ops),
  shapes that do not fit `reflop.sdpa`, an Owner that disabled it, and cuDNN
  attention (never run) give `False`. A test checks the Guest's rule
  against the worker's over a grid. reflopd offers an identity that may
  use several GPUs the `sdpa_` capabilities only if all of them report
  the same set. The `debug` reason tells an older reflopd (it reports
  `fused_attention` but no `sdpa_` capability) from a device that runs no
  fused attention kernel.
  Found on the way: a `torch.nn.attention.bias.CausalBias` mask sent its
  uninitialized buffer as the mask, giving wrong values (since reflop.sdpa
  existed); `sdpa()` now runs it as `is_causal` (upper-left, or square) or
  with its materialized mask, never through its own dispatch, which names
  fused kernels reFLOP does not offer; with `is_causal=True` it raises
  PyTorch's `ValueError`.
  No round trip. `debug=True` gives each reason as a warning. Other tensors
  get PyTorch's answer.
- From the GitHub CodeRabbit review of PR #352:
  - `can_use_*` reads a `CausalBias` mask as `sdpa()` runs it, and a
    session on the Owner's CPU answers `False`.
  - reflopd offers an identity with several GPUs no `sdpa_` capability
    unless all of them report the same set. Otherwise the shared ones
    could predict a fallback kernel where the chosen GPU runs flash, a
    wrong yes; this way the answer is a wrong no.
  - `as_strided` on a view of a `conj()` that changes the dtype after
    the `conj()` (`.imag`) is refused, since moving the `conj()` past it would change the
    values.
  - The view `as_strided` makes from a `conj()` view keeps the chain's
    metas, so a second `as_strided` can check its layout.
  - `reflop.gcapture` treats a rerun result whose conjugate bit differs
    from the tensor it handed out as it treats one of another shape.
  - The errors and the guide say `clone()`: `resolve_conj()` keeps the
    view when the `conj()` steps are even in number.
- Sparse, nested and quantized layouts move to #327 (1/5/5; 4): they need
  new graph layouts and a bounds check of every Guest index before any
  kernel reads it (#155-class risk). The errors link the issue.

**Alternatives.** Rated by the user. Conjugate views: PyTorch's real bit on
the wrapper, 3/5/5, 2 (the wrapper and the meta would disagree, and
PyTorch's conjugate fallback could compute wrong values); keep or move to
#327, 2/5/5, 1. Attention: PyTorch's own checks on the worker, 4/4/2, 2 (a
round trip each, and tensors of the real size or strides); #327, 2/5/5, 1.
Layouts: implement them, 5/3/4, 2; CPU stand-ins, 2/5/3, 1.

**Consequences.** Five more category 2 calls are supported, and five move
to #327; the profiler (5) is left (W8c). Where PyTorch would allow both
flash and efficient attention, only the kernel reFLOP runs answers `True`.
An Owner that does not report its probe answers `False`. `is_neg()` stays
`False`, also for the negated view that `.imag` of a conjugate view gives
natively.

## ADR-173: CUDA profiling under reflop run (GH#316 W8c)

**Context.** The last category 2 group of GH#316 was CUDA profiling (5 rows):
`torch.profiler.profile(activities=[CPU, CUDA])`,
`torch.autograd.profiler.profile(use_device="cuda")` and
`torch.cuda.profiler.profile`, `start` and `stop`. Under `reflop run` they
raised `ReflopError`. The Guest has no CUDA, so its profiler sees only its
CPU; the kernels run in the session's worker. Checked on the RTX 5070: the
worker can run PyTorch's profiler with CUDA activity inside its sandbox
(CUPTI activity records), and returns kernel names, times and streams.

**Decision.** The user's call (2026-12-18, W8 decision 3, option A;
correctness 4, security 4, performance 4; recommendation 4): the worker
records its own kernels only while the Guest profiles.
- `OP_PROFILE_START` and `OP_PROFILE_STOP` (capability `session_profiler`):
  the worker runs `torch.profiler.profile(activities=[CUDA])` between them,
  synchronizes so the work sent before each is inside, and returns
  `KernelRecord`s (name up to 1,024 bytes of UTF-8, start since the start,
  duration, streams numbered in order of appearance), at most 200,000 a
  cycle and one frame's worth (`max_frame_bytes` less 64 KiB), the rest
  counted and reported to the Guest as a warning. The start reply says how
  long the worker waited for earlier GPU work before it started. A CPU
  worker records nothing.
- The Guest strips CUDA from its own profiler's activities (keeping CPU,
  or CPU alone when only CUDA was asked and then dropping those events),
  starts the worker after its own trace starts and stops it before its own
  trace stops, for each cycle of a schedule. The kernels become
  `FunctionEvent`s with `device_type=CUDA` in the cycle's events (merged
  whenever PyTorch builds them, `_ensure_function_events`), so
  `key_averages()` shows CUDA time; `export_chrome_trace()` adds them on a
  "reFLOP GPU 0" track (aligned on a CPU op found both in the trace and in
  the events; with CUDA activity alone, the Guest's CPU entries are left
  out of both). Their times are placed on the Guest's clock at the start
  request's midpoint after the worker's wait (half a round trip of error):
  the Guest synchronizes the session before it times the start, so the
  worker does not reach the start late behind work already sent (one more
  round trip per cycle). Durations are exact. The names are sanitized. A
  failed start or stop turns the Guest's profiler off too, and an error
  inside the block is the one raised; an earlier error raised at the stop
  still stops the worker's profiler. The dict form of an activity
  (`{ProfilerActivity.CUDA: [...]}`) counts as naming CUDA; an empty type
  list (or a `ProfilerActivityConfig` with an empty one) does not, and
  alone it leaves the Guest's CPU recorded (PyTorch needs one activity);
  `torch.autograd.profiler.profile(use_device="cuda", use_cpu=False)`
  records the Guest's CPU internally and drops it, as `profile()` does; a
  failed stop under a failing block is reported as a warning that never
  raises (stderr where warnings are errors); `toggle_collection_dynamic`
  for CUDA activity is refused (the worker records each whole cycle); the
  legacy profile keeps its own `use_device` (only its events say CUDA), so
  its exit never synchronizes the device; any other type list records all of the worker's CUDA
  activity (its records carry no category to filter on). The Chrome trace
  places the kernels at the trace's own start event, not by matching ops,
  which with `acc_events` hold earlier cycles too; a CUDA-only trace drops
  the Guest's CPU entries also in a cycle with no kernels. With default
  activities the worker's kernels are recorded only when the session is
  already open on an Owner that can, so a default `profile()` never fails
  where it worked before; naming CUDA activity needs it.
- `torch.autograd.profiler.profile(use_device="cuda")` does the same,
  including its `export_chrome_trace()` (the hook is on the legacy export,
  which the Kineto export calls).
- `torch.cuda.profiler.start`, `stop` and `profile` do nothing: they
  control an external profiler attached to the process, and none can attach
  to the Owner's GPU from the Guest (with none attached they do nothing
  natively too). `cudart` stays refused.

**Alternatives.** Rated by the user. One device event per execute from the
execute's device time, 3/5/4, 3 (no kernels). CUDA profiling to #327 with
`start`/`stop` as no-ops, 2/5/5, 2.

**Consequences.** The 5 calls are supported, and every category 2–4 group
of GH#316 is supported or in #327 (the last PR closes it). Profiling costs
a round trip at each cycle's start and stop and the worker's profiler
overhead while it records; nothing when no profile records CUDA. Kernel
times are approximate across machines. Memory, shapes and stacks of the
worker's activity are not recorded.


## ADR-174: reflopd tells a client too old for it to update (GH#356)

**Context.** Clients decode every server message strictly and refuse a field
they do not know (I11 on the client side; libreflop through `pkg/wire`).
0.8.6 added optional `DeviceInfo` fields 7–22 to `AuthResult` (ADR-156).
ADR-156 covered a new client against an old Owner (the fields read as
absent), but not an old client against a new Owner: every client older than
0.8.6 fails against reflopd 0.8.6 or newer with "server message has unknown
fields", which does not say what to do. Checked on the RTX 5070 against
reflopd 0.9.0: clients 0.8.2–0.8.5 fail at authentication; 0.8.6–0.9.0
train eager and captured and run `reflop run`'s session-runtime calls.
Releases since 0.8.6 differ in speed and compatibility only, so an old
client has no reason to stay old (the user, 2026-12-18).

**Decision.**
- reflopd keeps `MinClientVersion` (0.8.6) and checks `Hello.client_kind`
  and `Hello.client_version`, which every client already sends. A `python`
  or `c` client whose release (the leading `X.Y.Z`, so `0.8.6rc1` counts as
  0.8.6) is older gets `ERROR_UNSUPPORTED_VERSION` in reply to `Hello`, with
  a message that names its version and the minimum and says how to update
  (`reflop update` or `pip install -U reflop`; a newer libreflop). Every
  released client shows the text of an error that answers `Hello`, so this
  reaches clients that are already installed. The refusal comes before
  pairing and authentication, so an old client is also told before it
  pairs. reflopd logs the refused kind and version (quoted, length-capped).
- Another kind, or a version that does not parse, is served as before: the
  version is unauthenticated and informational, and the check is a better
  message, not access control.
- A change that sends older clients a field they do not know raises
  `MinClientVersion` in the same change; the review checklist and the
  compatibility guide say so.
- The client's own "server message has unknown fields" error now says that
  the Owner's reflopd is probably newer and how to update, for a mismatch
  the server's check misses. It still refuses the message.

**Alternatives.**
- Send the new fields only to clients that read them (a client capability
  or version gate on each field): old clients keep working, but every new
  field needs its gate, and the reply differs by client version.
  Releases differ only in speed and compatibility, so the user chose
  updating.
- Let clients skip unknown fields in some messages: weakens fail-closed
  decoding, and does nothing for clients already released.
- Only document "update the client": old clients still get the unclear
  error.

**Consequences.** Guests on 0.8.5 or older are told to update instead of
getting an unknown-fields error; their Owners' logs name them. Clients from
0.8.6 on are unaffected. A future server field that older clients cannot
decode costs a `MinClientVersion` bump and a CHANGELOG line, not a silent
break. Owners on reflopd 0.8.6–0.9.0 still send the old error until they
update reflopd.

## ADR-175: attribute reads skip RemoteTensor.__torch_function__'s session work

**Context.** Every call on a reFLOP tensor passes `RemoteTensor.__torch_function__`,
which finds the call's session, confirms a guarded session's guards
(ADR-124), and sets the thread's active session around the call so that
C++ composites put the tensors they create in that session. Counted per
eager step on the RTX 5070: 97 (CNN) to 484 (GPT) calls, most of them
attribute access that creates no tensor: the optimizer's `p.grad` reads and
writes and `grad.is_sparse` (60–310 a step), `.dtype`, `.shape`,
`.requires_grad`, `dim()`, `size()`. They paid for all of it. A prototype
that skipped it made eager steps 1.4–4.2 % faster (8 shuffled rounds).

**Decision.** The user's call (2026-12-18, option A; correctness 5, security
5, performance 5; recommendation 5): `__torch_function__` starts with a fast
path for a fixed list of calls that create no tensor (`grad` get and set,
`requires_grad` get and set, `dtype`, `shape`, `is_sparse`, `is_leaf`,
`ndim`, `layout`, `dim()`, `size()`, `numel()`). When no reFLOP tensor in
the call belongs to a guarded session, it calls the C++ implementation
directly; otherwise the call takes the full path and confirms the guards
as before. A test checks that no call on the list is handled anywhere else
in `__torch_function__`, and that `RemoteTensor` overrides none of them
(`device` and `data` are overridden and never reach the hook as such).

**Alternatives.** Rated by the user.
- Build backward's gradient seed (`ones_like`, `numel`) outside the hook:
  4/5/2, 2. About 0.3 % (estimated), and it must follow PyTorch's
  `_make_grads`.
- Keep the hook as it is after #359: 5/5/2, 2.
- Run backward without the hook, as before GH#254: 2/5/3, 1. Brings back
  GH#254's recompute mismatch and VRAM growth.

**Consequences.** Eager steps spend less time in the hook; the measured
change is in the PR and in `PERFORMANCE.md`. Captured steps do not rerun
Python, so they are unchanged. A call added to the list later must create
no tensor and must not be special-cased in `__torch_function__`; the test
enforces the second.

## ADR-176: a tensor copied for one input cannot also be bound to an as_strided-only input (GH#345)

**Context.** E1 binds a non-contiguous tensor that a node reads directly as a
contiguous copy (ADR-126). An input read only through `as_strided` is bound to
the tensor as it is, because the view addresses the tensor's own storage in
its own layout. When one tensor was bound to both kinds of input, a kernel
that wrote the copy (a copy of the copy, ADR-058) was adopted only by the
slots that held the copy: the `as_strided` input kept the tensor as bound,
and a later read through it in the same graph returned the values from
before the write. The commit was right; only the rest of the graph saw stale
values. Reproduced on CPU and CUDA with `atan2.out` into a `(2, 3)` handle
with strides `(1, 2)`, then `as_strided` over the same handle bound again.
Only a protocol-level request reaches it: the Python client binds a handle
once per graph. libreflop passes the caller's handles as given. One input
read both ways was already refused (ADR-126).

**Decision.** The user's call (2026-12-18, option A; correctness 4, security
5, performance 5; recommendation 5): E1 refuses with `ERROR_BINDING` an
execute in which an input read only through `as_strided` is bound to a
tensor another input reads as a contiguous copy, whether or not the graph
writes it, before any kernel runs. It is the same tensor whether it comes
through one handle twice or through two handles that hold the same tensor
(a graph output bound to an input is stored as it is). The check runs only
when the execute made a contiguous copy. A view with new-tensor strides
(ADR-165) shares the tensor's storage, so `as_strided` inputs keep moving to
it as before.

Two handles over one storage that are different tensors (views of each
other) are not affected: each handle is its own value, a write points only
the written handle at its copy (ADR-058), and the other handle reads its own
values in the graph and after the commit.

**Alternatives.** Rated by the user.
- Refuse only when a node writes the copy (in `writes.adopt`, E3): 4/5/5, 3.
  Refuses only the graphs that would read stale values, but fails after
  earlier nodes ran.
- Support it: keep a copy of the tensor's storage for the `as_strided`
  inputs and copy each write into it: 5/3/4, 1. Same values as native, but
  an allocation V5's counted peak does not include and more code on the
  write path, for a request no reFLOP client sends.

**Consequences.** Such a request fails at E1 with a message that names the
input, where it used to return stale values. Executes without a contiguous
copy run no new code. Test: `test_noncontiguous_binding.py`.

## ADR-177: the step-end flush keeps splitting read-every-N loops, and finds an optimizer's parameters by identity (GH#329 follow-ups)

**Context.** ADR-163 (GH#329, PR #335) flushes a session at the end of an
optimizer step when nothing was read during the step and at least
`STEP_FLUSH_NODES` (300) nodes are pending. A review found four follow-ups.
(1) A loop that reads every N steps, with N steps over 300 nodes, is sent as
several graphs a period instead of one; an in-process CPU A/B measured it 3–4.5 %
slower. (2) The test that a captured step is not split passed with the capture
guard removed. (3) The optimizer's sessions are cached by each group's list id,
size and end parameters, which misses a parameter replaced inside a list. (4)
The Guest guide left out the flush after a step cut at 20,000 nodes.

**Decision.**
- (1) No change. On the RTX 5070 through a loopback reflopd (MLP 256-512-512-10,
  batch 64, 7 shuffled rounds of 1,000 steps, same-code control within 1 %),
  turning the step flush off made reads every 20 and 50 steps 9.5–19.1 %
  slower (SGD) and 11.9–14.9 % (Adam), and every 5 and 10 steps 0–3 %: the GPU
  runs each step-aligned graph while the client records the next steps, and one
  graph a period runs only after the read asks for it. The in-process CPU worker
  is synchronous, so it cannot show that overlap. Every period sends the same
  graphs, so nothing is registered again. A test keeps it.
- (2) The tests capture a step with two optimizers, under `reflop.capture`,
  `reflop.gcapture` and `torch.cuda.graph()` (under `reflop run`): the first
  optimizer's step ends inside the step. Each fails without its guard. The
  `gcap_rec` check was dropped: gcapture records with `upload_log` set, so it
  never decided anything.
- (3) The user's call (2026-12-19, option A; correctness 5, security 5,
  performance 4; recommendation 4): the cache keeps the parameters themselves and
  compares them with `operator.is_` at each step, never `==` (a tensor's `==`
  records an op and reads it back). Measured on the hook: 0.5 → 1.3 µs per step
  with 150 parameters, 0.5 → 6.6 µs with 1,000. The cache holds the
  parameters strongly: a parameter replaced in a stateless optimizer stays alive
  until its next step (an optimizer with per-parameter state, Adam or momentum
  SGD, already keeps it in `optimizer.state`). Weak references were measured at
  3.2 µs per step with 150 parameters and 19 µs with 1,000, more than the option
  the user rated lower.
- (4) The guide's table row and text name the cut-step flush and the read-every-N
  overlap.

**Alternatives.** For (1): flush at a step end only when the next step would
cross `FLUSH_NODES`, or learn the read period and leave the period to the read:
one graph a period, which is the slower case above. A prototype of the second
also stopped step flushes for hundreds of steps after a single read. For (3),
rated by the user: a tuple of every parameter id (5/5/3, 2: 2.8 µs at 150
parameters, 15.6 µs at 1,000); keep the old key and document the limit (4/5/5,
3: a CPU optimizer could still flush a session it no longer uses, and raise that
session's error at its step).

**Consequences.** Step-end flushes behave as in 0.8.9; an optimizer whose
parameters are swapped in place finds its sessions again at its next step.
Tests: `tests/client/test_step_flush.py`.

## ADR-178: linalg_lu_solve's pivots are checked before the kernel, and every integer tensor input is reviewed

**Context.** `aten.linalg_lu_solve.default` (op 553) takes `pivots`, the row
interchanges `lu_factor` returns: for row i of each system, the 1-based row it
was swapped with. PyTorch checks them against `[1, n]` in its CPU kernel only.
Both CUDA paths, cuBLAS `getrsBatched` (small systems and batches) and the
triangular path through `unpack_pivots` (the rest), swap at whatever row a
pivot names, for every dtype and every `left`/`adjoint` form. The opset entry
had no `IDX` flag and only the `linalg` matrix-size check, so the worker ran
any pivot values on CUDA.

The bounds checks (I4) also rest on stored value ranges: an integer tensor's
range, once measured, is reused instead of reading the device again, because
integer server tensors are never written in place (buffer donation writes
floating-point tensors only, ADR-120). That holds only while no kernel writes
outside its own outputs, which is what an unchecked index lets a kernel do.

**Decision.**
- Op 553 is flagged `IDX` and gets its own validator, `lu_solve`. V4 requires
  int32 pivots of shape `LU.shape[:-1]` (as PyTorch does) and keeps the
  matrix-size limit. At E2, on every device, every pivot of every batch element
  must be in `[1, n]` (`n = LU.size(-2)`), through `validators.bounds`: a
  stored or uploaded range decides without a device read, pivots computed in
  the graph are measured once. Out-of-range values are refused with
  `ERROR_INDEX_OUT_OF_BOUNDS` before the kernel.
- The stored ranges stay as they are. The user's call (2026-12-20, option A;
  correctness 5, security 4, performance 5; recommendation 5): keep the range
  cache and make the assumption under it checked. `test_integer_ranges.py`
  fails on any op that takes an integer tensor (in a parity seed, or through
  an argument named like an index) with no runtime validator, unless the op is
  in its `REVIEWED` table with the reason its integers are not positions (data
  such as bitwise operands, or `searchsorted`'s `sorter`, which PyTorch checks
  on the host on both devices). Every op flagged `IDX` must have a runtime
  validator.
- The same file runs every parity seed with an integer tensor argument, with
  that tensor (whole, first or last element) set to the dtype's limits, the
  int32 edges, -1 and the operands' size and a little past it: about 5,200
  cases per device. The worker must refuse each before the kernel or PyTorch's
  CPU kernel must accept it; on CUDA the values must also match the CPU
  kernel's. lu_solve was the only op that failed it.

**Alternatives.** Rated by the user.
- Measure a device tensor's range at every check, keeping stored ranges only
  for host tensors: 5/5/2, 2. A later out-of-bounds write could not leave a
  stale range behind, but each index check costs a device synchronization:
  0.2 µs → 14.7 µs per check on an idle RTX 5070, and +2.3 % on an execute of
  two 2048² matmuls, an embedding and an `index_select` (shuffled A/B, a
  same-code control within 0.1 %); more for eager steps of many small graphs.
- Measure again only after a non-`IDX` op with an integer output: 5/4/4, 1. An
  out-of-bounds write lands in another tensor, not in the op's output, so this
  would not see it.

**Consequences.** lu_solve with pivots out of range fails at E2 on every
device; valid pivots give the same results as before, and those from an
`lu_factor` in the same graph cost one device read. A new op that takes an
integer tensor needs a runtime validator or a reviewed reason before
`test_integer_ranges.py` passes. Tests: `test_lu_solve_pivots.py`,
`test_integer_ranges.py`, the fuzz corpus case
`lu-solve-pivots-out-of-range.bin`.

## ADR-179: inputs some kernels read outside of, or leave unwritten

**Context.** Six calls passed V1–V5 and then read outside their inputs or
returned memory the kernel never wrote:

- `_pdist_forward` reads `size(0) * size(1)` elements whatever the later
  dimensions are. With a later dimension of 0 the input has no elements, so
  every read is past it: past a fresh empty input (a crash), or past an empty
  view at the end of another tensor's storage (the memory that follows).
- `binary_cross_entropy` (forward): `prechecks._bce` checked `weight` against
  `self` but never `target`. The CPU kernel allocates the loss in `self`'s
  shape and writes only the elements `target` broadcasts to, so a `target`
  of shape `[0, 4, 5]` for a `[4, 5]` `self` returned the loss unwritten.
- The CUDA grid samplers (2-d and 3-d, forward and backward) unnormalize a
  float32, float16 or bfloat16 grid coordinate in float32 and take one equal
  to 2^31 as in range: `safe_downgrade_to_int_range` compares with
  `INT_MAX - 1`, which rounds to 2^31 in float32. Under zeros padding nothing
  clips the coordinate first, and the corner index wraps around to an
  address outside the input. Border and reflection padding
  clip first; float64 grids compare in float64.
- The CPU flash attention forward allocates its output with the query's
  strides and writes each row as `head_dim` contiguous elements. With a
  query whose head dimension is not innermost (a permuted view), most of the
  output was never written.
- A CPU generator state with `left` and `next` each in range but
  `left + next > 625` passed PyTorch's own check (`mt19937::is_valid` checks
  them apart). The draws before the next twist read past the generator's
  624 words. Reached through `OP_SET_RNG_STATE`, an explicit generator's
  `ACTION_SET_STATE` and a checkpoint's RNG state.
- The CUDA fused Adam, AdamW and Adagrad kernels read each `state_steps`
  tensor as one float32 whatever its dtype; V4 checked only that it has one
  element.

**Decision.**
- `_pdist_forward`: V4 refuses an input with `size(0) >= 2`, `size(1) >= 1`
  and a 0 among the later dimensions (`prechecks._pdist`). The user's call
  (2026-12-20, option A; correctness 5, security 5, performance 5;
  recommendation 5). Later dimensions of 1 or more hold at least the
  elements the kernel reads, so other inputs of rank 3 or more, which
  PyTorch's op takes directly, still run.
- `binary_cross_entropy`: the forward's `target` must broadcast to `self`,
  as the backward's already had to.
- CUDA grid samplers: under zeros padding, a float32, float16 or bfloat16
  grid is clamped from above before the kernel (`execute._safe_grid`,
  `cost.grid_clamp`). A coordinate's bound unnormalizes to at least
  `size - 1 + 8 + size / 2^20`, past every tap of the last pixel (bicubic
  reaches two) and float32's rounding, so a clamped coordinate samples
  nothing, as before; it is rounded up in the grid's dtype and is never
  above `2^31 - 2^12` once unnormalized. One bound, the largest, serves every
  coordinate when it stays under that along each (it does unless one extent
  is small and another very large); otherwise each coordinate gets its own.
  Bilinear and nearest sample nothing for any coordinate past the input, so
  a plain clamp (one op) gives their results. Bicubic's weights for a
  coordinate that unnormalizes to infinity (an infinite one, or a finite one
  past float32's range) are NaN in PyTorch, so under bicubic only the band
  from the bound to a coordinate that unnormalizes to about 2^32 is moved
  (`cost.grid_band`); past it the kernels already send a coordinate
  outside. NaN coordinates are never changed. The user's
  call (2026-12-20, option A; correctness 5, security 5, performance 4;
  recommendation 5). Only an extent above about 2.139 billion (bfloat16;
  2.147 billion for float32) has a bound that reaches inside the input.
  V5 charges the clamped copy.
- CPU flash attention: the forward's `query`, `key` and `value`, and the
  backward's `grad_out`, `query`, `key` and `value` besides `out`, are in
  `execute.CONTIGUOUS`: a strided one is passed as a contiguous copy. The
  Python client sends contiguous tensors, so its calls copy nothing. The
  forward's output keeps the query's strides in V4, so the executor copies
  it into them while the input copies are still held; V5 charges the two
  together (`cost.held_copy_bytes`).
- CPU generator states: the worker reads `left` and `next` from the state's
  head (the layout both the 5048- and 5056-byte states share) and refuses
  `left + next > 625` before PyTorch sees the state, at all three places
  (`generators.cpu_state_error`). Every state mt19937 itself reaches has
  `left + next` of 625, or 1 right after seeding.
- Fused optimizers: each `state_steps` tensor must be float32
  (`natives._steps`), the dtype PyTorch's fused optimizers keep.

**Alternatives.** Rated by the user.
- `_pdist_forward`: refuse rank above 2, as `torch.pdist` does: 4/5/5, 3.
  Simpler, but it refuses direct calls PyTorch runs.
- Grid samplers: refuse a grid with a coordinate past 2^30 at E2: 4/5/3, 2.
  A device synchronization per call, +1.4 % on a 16×64×128² convolution
  followed by `grid_sample` (RTX 5070, shuffled A/B, a same-code control
  within 0.1 %), and an error where PyTorch returns zeros for a coordinate
  far outside the input.

**Consequences.** The refused calls fail at V4 with a message naming the
input; CPU generator states that draw past their words fail with
`ERROR_BINDING` (`ERROR_PROTOCOL` from a checkpoint). A CUDA `grid_sample`
under zeros padding runs one more small kernel (bicubic three, on inputs
about as wide as they are high): measured on the RTX 5070, the same
convolution step +0.3 % (1.619 → 1.624 ms), and a 2×3×32×32 call on its own
3.3 → 6.8 µs bilinear, 12.3 → 15.5 µs bicubic (launch-bound).
Results are unchanged. Tests: `test_kernel_input_shapes.py`,
`test_empty_inputs.py` (every parity seed's tensor arguments as empty views
inside a storage filled with two patterns: outputs that differ read outside
the empty input; it found the `binary_cross_entropy` case),
`test_worker_generators.py`, `test_snapshots.py`, and the parity test, which
now compares CPU flash attention values when `dropout_p` is 0.

## ADR-180: a reflopd archive is signed only if it is the archive the tag builds

**Context.** ADR-083 compared the wheel and the sdist byte for byte, but each
reflopd archive only by the files GNU tar listed and extracted from it; the
rebuild made no archive. `reflopd update` reads the archive with Go's
`archive/tar`, and tar readers do not agree on every header: extension
headers, unusual type flags, number encodings and data after the end of the
archive. So the bytes the offline key signed for the archives were never
compared with anything the tag builds, and the check did not read them as
`reflopd update` does. Three smaller gaps on the same path:

- `reflopd update --force` without `--version` installed whatever release
  the unsigned `/releases/latest` redirect named, including an older one.
- `pypi.yml` checked out the tag by its bare name. `actions/checkout`
  prefers a branch of that name, and that checkout supplies the release key.
- `release.yml` restored the Go caches that CI runs on `main` saved.

**Decision.**

- `.goreleaser.yaml` fixes every archive file's owner and group (`root`),
  mode (0644, and 0755 for `reflopd`) and mtime (the commit date). They
  were the runner's user and the checkout time. GoReleaser writes the
  archive with `archive/tar` and `compress/gzip` at best compression, so it
  is now the same bytes on any machine.
- `selfupdate.WriteArchive` writes that archive. `verify-release.sh` builds
  `releasearchive` from its own checkout, writes the archive from the
  rebuilt binary and the tag's files, and refuses to sign unless CI's
  archive is identical. Checked against GoReleaser v2.20.3 on a scratch tag,
  for both architectures: the same bytes.
- `selfupdate.ReadArchive` accepts only that layout: one gzip member with
  nothing after it; ustar headers with every number in `archive/tar`'s octal
  form and a valid checksum; regular files only, exactly `CHANGELOG.md`,
  `LICENSE`, `NOTICE`, `README.md` and `reflopd` in that order, with no link
  name or name prefix; zeros after the last file. Such an archive uses none of the
  headers tar readers disagree on. `reflopd update` reads archives with
  it, and `verify-release.sh` reads each archive with it before comparing
  bytes, for a precise message. Every archive of 0.1.6 to 0.9.1, on both
  architectures, has this layout, so `--version` still installs any signed
  release.
- `reflopd update --force` with no `--version` refuses a latest release older
  than the running one. `--check` and a plain `update` say that it is older.
  Only `--version` downgrades.
- `pypi.yml` checks out `refs/tags/$TAG`. `release.yml` sets up Go without a
  cache.

**Alternatives.** Rated by the user (correctness/security/performance,
recommendation).

- The strict reader alone, 5/4/5, 3. The archive's bytes would still not be
  compared, and the docs' "the same bytes" would have to say "the same
  files".
- The byte comparison alone, 4/4/5, 3. `reflopd update` would still read
  archives loosely.
- `install.sh --server` also checks the listing (`tar -tvzf`, five regular
  files), 4/5/5, 3. Not built: busybox tar and bsdtar print listings
  differently. Every archive signed from now on has the bytes the tag
  builds, and GNU tar reads that layout as Go does (checked on every signed
  archive).

**Consequences.** Files in the archives belong to `root:root` and carry the
commit time. They belonged to the runner (uid 1001) and carried the checkout
time. Extracting as root now gives root-owned files. Signing builds one more
small Go program. A GoReleaser upgrade that writes archives differently makes
signing fail until `WriteArchive` follows it, so it fails closed. Tests:
`selfupdate/archive_test.go`; `TestUpdateForceDoesNotDowngradeToTheLatest`;
`tests/security/static/test_release_pipeline.py`. That file's verify-release
cases include two archives GNU tar reads as the honest files, and it checks the
`pypi.yml` ref, the release jobs' caches and the `.goreleaser.yaml`
`info` fields against `WriteArchive`.

## ADR-181: reflopd forwards the worker's requests undecoded and bounds what it decodes

**Context.** reflopd decoded every frame in full before it looked at it,
including before "open a session first" and, after authentication, up to
`max_frame_bytes` (64 MiB by default). Protobuf decoding turns a tiny
repeated message, two bytes on the wire, into a Go struct of about a hundred
bytes, so what a frame took in reflopd's heap was not bounded by its size,
and while a pause held a request the queue counted its encoded bytes. Two
smaller gaps: an authenticated connection could stop in the
middle of a frame and keep its partial frame buffered with no deadline, and a
Guest frame of exactly `max_frame_bytes` reached the worker a few bytes over
its limit, which ended the session.

**Decision.**

- A frame is read in two steps (`request.go`). A walk of the top level finds
  the request id, the end flag and the body, and refuses unknown or repeated
  top-level fields (I11 at the top).
- Graphs, executes, uploads, fetches, frees, reseeds and fence clears are
  forwarded to the worker as the Guest encoded them, wrapped with the
  session's request id. The worker decodes them and checks them in full
  (I11, ADR-117) in its own cgroup under its own limits. What reflopd needs
  from them (an execute's datasets and graph hash, a graph's node and op
  counts for the audit record, an upload's final flag) is read by walking
  the encoding with the protobuf merge rules.
- Every other body is decoded only when `wire.DecodedCost` puts its decoded
  form within 4 × its bytes plus 1 MiB. `DecodedCost` walks the encoding with
  the message descriptors: messages and repeated elements at a fixed cost,
  bytes and strings at their length. Before authentication only Hello, Pair
  and Authenticate are decoded.
- Held requests are counted by what they hold: a forwarded body by its
  bytes, a decoded one by its estimated size. A held body is copied out of
  the connection's read buffer.
- Once a frame's length is read on an authenticated connection, each read of
  its payload must make progress within 30 s (`readStall`). Between frames
  there is no deadline.
- The worker reads frames up to `max_frame_bytes` plus 1 MiB, the slack
  reflopd's writer to it already had. Frames it sends stay within
  `max_frame_bytes`.

**Alternatives.**
- Decode everything as before, after a cost walk with one bound for every
  kind (correctness, security, performance: 3, 3, 3). Legitimate graphs
  decode to dozens of times their bytes, so a bound tight enough to protect
  reflopd would refuse large graphs. A loose one would protect little, and
  the second decode in the worker stays.
- Count the decoded size only in the held queue: leaves the transient decode
  of every frame.

Forwarding rates 4, 5, 5, so it was chosen without asking (the user's rule
for this run, 2026-12-21).

**Consequences.** A malformed forwarded body is refused by the worker, which
treats it as a protocol error of that session, instead of by reflopd. A
client never sends one. reflopd's own work per request drops, because it no
longer decodes and re-encodes the largest messages. Measured in-process on
the per-request path (shuffled A/B against main, main-vs-main control within
2 %): an execute of 24 bindings goes from 11.5 µs to 0.44 µs, and a 4 MiB upload
chunk from 360 µs to 234 µs. A frame of empty nodes or bindings now allocates
under three times its bytes in reflopd. Tests: `server/frame_decode_test.go` (amplifying frames through a real
connection, pre-authentication frames, the stall deadline, strict top-level
parsing, forwarded bodies against decoding, the walked field numbers, held
bytes; `FuzzParseFrame`, in the nightly fuzz job) and
`tests/security/corpus/test_worker_frame_limit.py`.

## ADR-182: connection limits per Guest and per source, an idle limit, and no small-order keys

**Context.** `max_connections` (256) was the only limit on authenticated
connections, and they had no idle limit. So one paired Guest could open
every slot and keep it, and every other Guest's connection was then refused
before its handshake. Before authentication, the limit of 16 connections per
source counted each exact address, and one IPv6 host holds a whole /64. The
failed-handshake audit limiter swept its whole table on each failure once it
held more than 4,096 sources. A public key of small order (for example the
identity point) was accepted, and anyone can make a valid signature for such
a key.

**Decision.**

- `[limits] max_connections_per_identity` (default 32, range 1–65,536): an
  authenticated connection past it is refused with `ERROR_BUSY` before
  `AuthResult`, and the Owner's log names the Guest. SSH-pipe connections
  count the same way. A connection that has just paired authenticates even
  at the limit: its invite is used up and its key saved by then, and the
  client keeps the pairing only once it authenticates.
- Unauthenticated connections hold at most half of `max_connections`, so the
  rest stays with Guests that authenticated. When they hold their half, a new
  connection closes the one that has handshaken longest (its TCP connection,
  so a TLS close cannot wait), instead of being refused, and takes over its
  slot and counts at once, so the totals never grow while the victim's
  handler exits; at most half of `max_connections` evicted handlers may still
  be exiting at once (a failed authentication waits 500 ms), past which a new
  connection is refused. Authentication commits the admission before `AuthResult`,
  under the same lock as eviction, so a Guest never gets a success for a
  connection that eviction has already closed: a real handshake
  takes milliseconds, so peers that never finish one must replace the whole
  half faster than that to keep a Guest out. The 16 per source count
  an IPv4 address (IPv4-mapped included) or an IPv6 /64 as one source
  (`sourceKey`), here and in the audit limiter.
- An authenticated connection with no session and no event subscription is
  closed after 5 minutes without a frame. The Python client pings every 30 s
  (since 0.7.2), so only a connection that sends nothing is closed. A
  connection with a session keeps no deadline between frames, so idle
  libreflop programs are not cut off.
- The failure limiter's per-source table is capped at 16,384 entries and swept
  at most every 10 s; a source with no room is limited by the global bucket.
- `auth` refuses public keys whose y coordinate, reduced mod p, is that of a
  point of order 1, 2, 4 or 8. That covers every encoding libsodium refuses,
  non-canonical ones included. Pairing, adding an SSH Guest's key and
  authenticating all check it. No new dependency.

**Alternatives.** Chosen without asking under the user's rule for this run
(2026-12-21): every chosen option rates at least 4 on correctness, security
and performance.
- A smaller per-Guest default (8): leaves less room for a Guest with several
  training processes; 32 of 256 still leaves room for eight Guests. 5/4/5.
- An idle limit for every authenticated connection: would close libreflop
  programs that hold a session and wait; they do not ping. 3/5/5.
- Grouping IPv4 by /24: Guests behind one LAN or NAT would share 16
  handshakes. 3/4/5.
- A cap on handshaking connections without eviction: a full half would
  refuse every new Guest just as a full `max_connections` did. 5/3/5.
- `filippo.io/edwards25519` for the order check: a new module for one check.
  5/4/5.

**Consequences.** A Guest that runs more than 32 processes with sessions at
once needs the Owner to raise `max_connections_per_identity`. An SSH Guest's
`ssh -N` connections never reach reflopd; OWNER_GUIDE suggests sshd settings
for them. Tests: `TestAdmission`, `TestAdmissionAcrossManyAddresses`,
`TestConnectionsPerIdentity`, `TestIdleConnectionWithoutSessionIsClosed`,
`TestFailLimiterTableIsBounded`, `TestPreAuthEvictsTheOldestHandshake`,
`TestLostSessionStartsTheIdleLimit`, `auth/smallorder_test.go`. A refused
small-order pairing uses its invite up, like any failed attempt. On `main` one
IPv6 /64 took all 256 slots without authenticating; now it takes 16.

## ADR-183: eviction needs a full GPU, sessions are reserved, and the GPU stays reclaimed

**Context.** Five gaps in how sessions share a GPU:

- ADR-022 ends the oldest detached session on a GPU when a running request
  fails for lack of memory. A session can set its own allocator fraction to
  0 (ADR-167), and then every allocation fails on an empty GPU. Each failure
  counted as "the GPU is full".
- `max_sessions` was checked before the worker spawned, which takes
  seconds, and not again. Opens sent at once all passed.
- `pause --now` and auto-yield's suspend freed the GPU, but new GPU sessions
  and uploads went on, and took the memory back.
- Device-memory and FLOP quotas reached a worker only at its start.
- Auto-yield took any GPU process that was not a session's worker for the
  Owner's, so a Guest's worker still starting counted.

**Decision.**

- Before ending another Guest's detached session for a failed allocation of
  `size` bytes, reflopd reads the GPU's memory with nvidia-smi itself, and
  goes on only when the GPU has no more than `size` + 256 MiB free. It does
  not trust the worker's report for this. One Guest's failures end at most
  one detached session every 30 s, and the same check guards eviction when
  a new session cannot start. A failed reading means no eviction. The
  victim is claimed while still detached before the reading: a client that
  resumes it meanwhile waits for the outcome (at most 20 s) and then
  attaches, or is told it ended. After a running request's failure, the
  reading and the eviction run on their own goroutine, never on the one
  that reads the worker's responses.
- `max_sessions` reserves the slot before the spawn (`reserveSession`); the
  reservation turns into the session under the same lock that puts it in the
  table, or is given back when the open fails.
- `suspendAll` marks the GPU reclaimed until resume. Until then a new GPU
  session is refused with `ERROR_PAUSED` and told to wait for resume. Uploads
  to GPU sessions are held like executes, within the same held-queue limits;
  CPU sessions' uploads go on. A GPU session whose worker was still starting
  when the GPU was reclaimed is refused when it would join the table, under
  the lock that `suspendAll`'s snapshot takes. A plain `pause` is unchanged.
- `OwnerAllowed` carries the identity's device-memory and FLOP quotas. On
  each reload reflopd sends it to every running worker whose allowances or
  quotas changed, and the worker applies them to its next graph. An older
  reflopd sends no quota fields, and the worker keeps what it has.
- A worker's pid counts as reflopd's from the moment it forks (the seccomp
  filter step), not only once its session is in the table.

**Alternatives.** Chosen without asking under the user's rule for this run
(2026-12-21); each chosen option rates at least 4 on correctness, security
and performance. Ratings in the same order:
- Trust the worker's `device_free`: a compromised worker could still claim a
  full GPU (3/3/5).
- No eviction for a session with a fraction below 1: misses quotas and
  other self-limits (3/4/5).
- Hold `OpenSession` until resume instead of refusing: a request would wait
  for an unbounded time, with no worker (4/5/4).
- Only document that quotas bind new sessions (5/3/5).

**Consequences.** An eviction costs one nvidia-smi call, only when a
detached session would be ended. A Guest opening a GPU session during
`pause --now` gets an error instead of a session. Large uploads during a
reclaim can fill the session's held queue and get `ERROR_PAUSED`, as
executes do. Tests: `eviction_test.go` (`TestOOMOnAFreeGPUDoesNotEvict`,
`TestEvictionsAreRateLimitedPerGuest`, `TestMaxSessionsCountsStartingSessions`),
`reclaim_test.go`, `TestQuotaChangesReachRunningWorkers`,
`test_corpus.py::test_quota_change_reaches_a_running_session`.

## ADR-184: the wall-clock quota sees GPU work; ending and stopping cannot be held up

**Context.** Five gaps around ending work:

- reflopd's watchdog timed an execute from dispatch to reply. The worker
  replies once the kernels are queued, so the GPU work of an execute whose
  outputs stay on the device was never counted. A Guest the Owner limited
  with `execute_wall_ms` could keep the GPU busy far past it.
- Kill, SIGSTOP and the suspend helper addressed a worker by number, which
  could belong to another process once the worker was reaped.
- `reflopd stop` ended sessions one at a time. Ending one answers its
  pending requests on its connection, and a Guest reading a large reply
  slowly holds that connection's writer, so the shutdown waited on it and
  the sessions after it never ended.
- `closeFinal` deleted a session's checkpoint only after the session had
  left the table, and RecoverSession refused only sessions still in it.
- `finishRAM` used a pending checkpoint's memfd without the session lock
  while `lost` could close it.

**Decision.**

- The worker learns the identity's `execute_wall_ms` (`Limits` at start,
  `OwnerAllowed` when it changes). On a CUDA session with a limit, it records
  a timing event before and after each execute. `GpuWatch`, a thread, takes
  them in order. Once an execute has finished, the events' own elapsed time
  decides, so neither the thread's polling nor a late look counts. While it
  still runs, the thread counts time from its start event in short steps, and
  a step longer than 250 ms (the process was stopped: `pause --now`, a frozen
  cgroup) counts as nothing. A second thread notices when the process was
  stopped; before judging on event time the watch waits for that thread's
  next tick (200 ms at most), so a stop that ended just before is seen; with
  no tick in that time, event time is not trusted. An execute that
  overlapped a stop is judged on its polled time,
  with one poll step of slack, or not at all if it was never polled; only
  the Owner stops a worker. A failure of the thread itself ends the worker
  too, so the limit never silently stops applying. Past the limit the worker
  reports `ERROR_TIMEOUT` (from a thread waited on for 2 s at most) and exits
  with status 7, which stops its kernels. reflopd names the reason from the
  frame or from the exit status, whichever it sees first. reflopd treats
  that like its own watchdog: a `watchdog` audit record (`gpu: true`) and the
  session ended. Without a limit nothing is recorded.
- Workers are signalled through the pidfd Go keeps for them. The process
  group is signalled by number only before the waiter has marked the worker
  exited. The waiter waits with `WNOWAIT`, marks, then reaps, so until the
  mark the pid cannot be reused. The suspend helper runs inside `WithPID`,
  which holds off reaping meanwhile and refuses an exited worker.
- Shutdown ends every session at once (`closeSessionsForShutdown`). After
  10 s it closes every connection, which ends a write stuck on a slow
  reader, and then waits for the sessions.
- `closeFinal` marks the session (`endingFinal`) before it leaves the table,
  and clears the mark once the checkpoint is deleted. RecoverSession refuses
  a marked session.
- `finishRAM` takes the memfd out of the pending write under the session
  lock, with its RAM reservation, before it seals it. On its own error
  paths it closes the memfd and gives the reservation back.

**Alternatives.** Chosen without asking under the user's rule for this run
(2026-12-21); the chosen options rate at least 4 on correctness, security
and performance.
- Synchronize the device before answering each execute while a wall limit
  is set: the simplest exact fix, but limited Guests would lose all overlap
  of CPU and GPU work. 5/5/3.
- Time GPU busy time per session instead of per execute: a Guest training
  steadily keeps the GPU busy for hours, legitimately. 3/4/5.

**Consequences.** A limited CUDA session records two events per execute and
runs one thread. A worker that has been compromised could stop its own
watchdog; such a worker already controls its GPU work. Shutdown takes at
most about 10 s more than its slowest worker to end. Tests:
`tests/security/corpus/test_gpu_watchdog.py` (fake events: queued executes
timed from their own start, a suspension not charged, no limit; and a real
CUDA execute answered long before its GPU work ends, which a 150 ms limit
ends and a 60 s limit does not), `server/gpuwatch_test.go` (watchdog fatal,
the limit reaching the worker, kill-then-recover refused, `finishRAM`
against `clearWrite` under `-race`, shutdown with a slow reader),
`supervisor/withpid_test.go`. On `main` the race detector reports the
`finishRAM` race.

## ADR-185: the worker filter checks fcntl, ioctl and fallocate arguments; a disk rail for scratch

**Context.** The worker's seccomp filter allowed `fcntl`, `ioctl` and
`fallocate` with any argument, and Landlock mediates none of what they do
here:

- `fcntl(F_SETOWN)`, `F_SETOWN_EX` and the socket ioctls `FIOSETOWN` and
  `SIOCSPGRP` name a process to receive SIGIO, and `F_SETSIG` picks the
  signal. The kernel checks only that the uids match, and without a PID
  namespace every pid is reachable. Landlock scopes these signals from
  ABI 6 (kernel 6.12); on older kernels the filter's "signals only to
  itself" did not hold.
- `fcntl(F_SETLEASE)` needs only ownership of the file, not a writable
  descriptor. A lease on a file every worker opens (the runtime, the
  worker package) holds up other processes' opens of it.
- `FS_IOC_SETFLAGS` and `FS_IOC_FSSETXATTR` change inode flags of files
  the worker's uid owns, through a read-only descriptor.
- The control socket is made by reflopd in the host's network namespace,
  and socket ioctls act in the socket's namespace: `SIOCGIFCONF` on it
  lists the host's interfaces and addresses.
- `RLIMIT_FSIZE`, set to the space above the disk floor, bounds one file.
  `fallocate(FALLOC_FL_KEEP_SIZE)` allocates past it, and a second file
  does the same with plain writes. Nothing watched scratch while a worker
  ran.

**Decision.**

- `fcntl`: an allowlist of commands (`fcntlAllowed`). `F_SETOWN`,
  `F_SETOWN_EX`, `F_SETSIG`, `F_SETLEASE`, `F_NOTIFY` and any command not
  listed fail with `EPERM`. With no owner, `O_ASYNC` signals nobody.
- `ioctl`: commands whose type byte is 0x89 (sockets), 0x8b (wireless),
  `f`, `X`, `v` or 0x94 (inode flags, extended attributes, generation
  numbers, cloning, filesystem commands) fail with `EPERM`. The GPU
  driver's ioctls and the C library's tty and `FIO*` ones are other types.
  The check is the first block of the filter.
- `fallocate`: mode 0 only, which respects `RLIMIT_FSIZE`.
- A disk rail in the monitor: every 500 ms tick, one `statfs` of the
  scratch filesystem. Under the floor (space, or free inodes under the
  same percentage), each session whose scratch holds more than 1 GiB of
  allocated blocks or 100,000 entries ends (audit `rail_hit`, rail
  `disk`). The rail kills the worker, waits for it to exit and removes its
  scratch itself, then ends the session in the background, so a client
  that reads its error slowly holds up neither the space nor the next
  session; the floor is read again before each one, so the rail stops once
  space is back. Scratch counts the directory (allocated blocks, once per
  inode however many links; every entry) and the files from it the worker
  holds open after unlinking them (`/proc/<pid>/fd`, by their last path,
  so a store file the worker was passed does not count). An entry the walk
  cannot read, a deleted file from scratch the worker still maps, or an fd
  table reflopd cannot read counts as over. A failed `statfs` counts as
  under the floor. Directories are read 256 entries at a time. Scratch
  removal makes each directory usable first (a worker may `mkdir` one
  without read permission), after the worker has exited. A lost session's
  scratch is removed before its newest RAM checkpoint is written to disk.
- Below Landlock ABI 6, `reflopd doctor` warns and `reflopd up` prints a
  note; Guests are still served.
- NVML in a CUDA worker, and `/proc/self/net` when user namespaces are
  unavailable, are documented as residual risks of a compromised worker.

**Alternatives.** Asked the user (2026-12-21):
- Refuse Guest workers below Landlock ABI 6. Rejected: Owners on Ubuntu
  22.04 and 24.04 (GA kernels), Debian 12 and RHEL 9 would stop serving on
  update, and seccomp now covers the signal path on every kernel.
- A size-limited tmpfs for scratch. Rejected: it is RAM, and it needs a
  mount namespace, which hosts without user namespaces do not have.
- Deny `fallocate` modes and document the many-files case. Rejected: the
  floor would still not hold.
- Deny reading `libnvidia-ml` through Landlock. Rejected: the same data is
  reachable through the driver's ioctls, and features could break.
- Narrow the `/proc/<pid>` rule to the paths CUDA needs. Rejected for now:
  the CUDA driver's start-up depends on it.
- An `fcntl` denylist instead of an allowlist: fails open on commands new
  kernels add.

**Consequences.** `ioctl` costs the same as before (68.5 ns against 68.2 ns
on `main`, `main` against `main` 68.3/68.2, shuffled, 15 rounds). An `fcntl`
costs about 9 ns more (64.1 against 54.7 ns), because the kernel can no
longer cache an allow for it; the worker's Python makes none while serving.
The rail reacts; it does not reserve space. Several sessions each just
under the allowance, and what workers write within one tick, can take the
disk below the floor by that much, so the floor (20 GiB by default, at
least 1 GiB) is headroom against those, not a guarantee. Writes to
descriptors reflopd passes (snapshots, checkpoints) are bounded by
reflopd's size checks, not by this rail. A session the rail ends keeps its
newest RAM checkpoint only if the disk is above the floor once its scratch
is gone; otherwise that write is refused like any other under the floor,
and RecoverSession finds the last checkpoint on disk. Tests: `TestWorkerSeccompFilter`
(new cases), six probes in `server/worker/testprobes/_probes.py`
(`sigio_owner_pipe`, `sigio_owner_socket`, `lease_runtime`, `ifconf`,
`setflags`, `fallocate_keep_size`), `server/diskrail_test.go` (held
unlinked and mapped files, store files outside scratch, unreadable
directories, hard links, batched reads),
`cli/doctor_test.go`. On `main` every new probe reports a hole.

## ADR-186: weak isolation waives only missing layers; no serving as root; probes through spawnWorker

**Context.** GH#367:

- `--accept-weak-isolation` is documented as "serve Guests even if Landlock
  or seccomp is unavailable". In the code it also stopped requiring the
  layers the kernel has, so with the flag a layer that failed to build or
  apply started the worker without it (logged only). `up` writes the flag
  into the user service, where it stays, and neither `doctor` nor `status`
  showed it.
- `reflopd up` and `serve` ran as root outside Level 1. Workers then ran as
  uid 0 in their user namespace, with every capability there and root's
  standing toward the GPU driver and toward signalling other processes.
- `selftest --security` passed its Landlock check at ABI 0
  (`Landlock || ABI == 0`) and checked no namespaces or cgroup.
- The sandbox helper closed every descriptor above 6 before `exec` with
  `close_range`. The Go runtime's netpoller has its epoll descriptor in that
  range; if the runtime polled before `exec`, the helper died
  (`epollwait on fd N failed with 9`) and the worker did not start.
- The isolation probes built their own `supervisor.Spec` with both layers
  forced on, so they never tested `spawnWorker`; their PR path filter left
  out most of reflopd; seven probes were blocked by file permissions or
  Yama with no sandbox at all; and the documented count did not match CI.

**Decision.**

- `workerLayers`: a worker requires every layer the kernel has, whatever
  the flag says; a Guest's worker also requires the missing ones unless
  weak isolation is accepted (so it fails instead of running without
  them). The seccomp filter's build failure always stops the worker.
- `doctor` shows weak isolation from the config or a service unit's command
  line, as a warning while a layer is missing; `status` lists it with the
  sandbox layers.
- `up` and `serve` refuse euid 0 (Level 1 drops to the `reflop` user
  before). The user chose this (2026-12-21). Rejected: run workers as an
  unprivileged uid when reflopd is root (file ownership, devices and uid
  mapping all change); warn only.
- The self-test fails Landlock at ABI 0, notes an unscoped Landlock (ABI
  below 6), and checks the worker's own user and network namespaces and
  cgroup when reflopd gives it them.
- The helper uses `CLOSE_RANGE_CLOEXEC` (fallback: `FD_CLOEXEC` one by one):
  the descriptors go at `exec`, and the Go runtime keeps its own until then.
- The probe test builds reflopd as `serve` does (`New`, `Prepare`) and
  starts each probe worker through `spawnWorker` as a Guest's.
  `TestIsolationProbesNeedTheSandbox` runs every probe with no sandbox and
  requires it to succeed. Replaced: `read_etc_shadow`, `signal_init`,
  `mount`, `setuid0`, `ptrace_parent`, `open_dev_mem`, `open_dev_sda`,
  `open_dev_input`, `connect_loopback` (blocked without a sandbox, or by a
  refused connection) by a signal to and `/proc/<pid>/environ` of a process
  of the same user, `setuid` to the own uid, a mount in a fresh user
  namespace, `PTRACE_TRACEME`, `/dev/ptmx` and other nodes any user may
  open, and a connection to a listener the test starts. The workflow runs
  for any PR that touches `server/reflopd`, the worker or `go.mod`.

**Alternatives.** Keep a test-only spawn path and add a separate wiring
test: two paths to keep in step. Run the probes on every PR: most PRs do not
touch the sandbox, and the job installs a runtime.

**Consequences.** An Owner who ran reflopd as root at Level 0 must run it as
a normal user or install Level 1. On a kernel with both layers the flag
changes nothing. Making the isolation job a required check is a repository
setting, left to the Owner. With NVIDIA driver 595 the CUDA driver opens a
listening `@cuda-uvmfd` socket in every GPU worker, which fails the
self-test's socket check on `main` too: GH#382 (accepted since ADR-204). Tests:
`server/selftest_test.go` (`TestWorkerLayers`, `TestSelftestLandlockCheck`),
`cli/doctor_test.go` (`TestDoctorWeakIsolation`, `TestRefuseRoot`),
`sandbox/sandbox_test.go` (`TestHelperPassesOnlyTheWorkerFDs`), the probe
tests.

## ADR-187: the audit log is bounded per record, per Guest and by the disk floor

**Context.** Every Guest request reflopd refuses, or the worker answers with
an error, writes audit records. The records had no size bound, no rate
limit and no disk floor, and were kept 30 days, so a Guest's requests could
grow the log much faster than they themselves took bandwidth. The reader
stopped a day file at the first line over 4 MiB, which hid the rest of the
day from `reflopd audit` and stopped a usage-ledger rebuild. A worker's
stderr lines (1 MiB each, 200 kept) and its fatal message (any length) were
held, logged and audited as sent.

**Decision.**

- A record holds at most 16 KiB: string fields over 2000 bytes are cut, and
  a record still too large keeps only its event and the size it had.
- Records with an identity id are limited per identity to 200 a second,
  2000 at once (a token bucket). Not limited: `session_open`, `execute`
  and `disconnect` (the usage ledger is rebuilt from them; an execute costs
  worker time, and sessions and connections are limited per Guest), the rails', the Owner's
  actions, session ends and checkpoints, and records without an identity
  (the Owner's, before authentication).
- While the audit directory's filesystem is under the disk floor (read at
  most once a second; an error counts as under it), only the rails', kills,
  the watchdog, session ends, pairing and allowance changes, pause and
  resume, and records without an identity are written.
- A dropped record is `audit.ErrDropped` to the caller, not success: the
  first use of an allowance (ADR-167) is audited at a later use instead.
- What is left out is counted per identity: one `audit_dropped` record
  (count, of which events, how many under the floor, since when) once a
  minute while it lasts, and for every identity at shutdown. The monitor
  flushes them each tick.
- The reader skips a line longer than 1 MiB instead of failing.
- reflopd keeps at most 64 KiB of a worker's latest stderr lines, cuts a
  line at 4 KiB, logs at most 200 lines every 10 s (the rest counted), and
  cuts a worker's fatal message to 2000 characters before logging and
  auditing it.

**Alternatives.** Asked the user (2026-12-21). Rejected: merge identical
records per minute into one with a count (keeps more, but holds state per
kind of record and is harder to read back); refuse a Guest's requests once
its records pass a limit (keeps the log complete, but slows a legitimate
program that makes many errors). Limiting `execute` records too was
rejected here: a fast training loop can pass 200 executes a second, and
usage would be undercounted on a rebuild.

**Consequences.** Under a flood of refused requests the log keeps the first
2000 records and then 200 a second, plus a count. `execute` records still
grow with the work a Guest does; the disk floor stops them. A test that
forced a partial scan with an over-long line now uses an unreadable day
file. Tests: `audit/audit_test.go`, `supervisor/stderr_test.go`
(`TestReadStderrBounds`), `usage/usage_test.go`.
## ADR-188: storage accounting: one quota, bounded uploads, snapshot writes through a pipe, a disk-write budget

**Context.** The storage quota and the disk floor had gaps:

- A manifest could name one shard content (sha256) twice with two sizes.
  The quota counted the last size, an upload wrote the first, and a stored
  blob was never compared with a declared size at commit.
- Each `PackBegin` writes a `.begin` file holding the manifest. These files
  counted against neither the quota nor the disk floor, had no limit in
  number, and any chunk sent, valid or not, kept them alive.
- `PackBegin` built every shard's missing-chunk list before it checked the
  disk floor, so declared sizes alone decided how much memory it took.
- Datasets and snapshots were two halves of one quota that did not see each
  other.
- A second `SnapshotCut` for one write re-reserved and left the first
  reservation counted; announced sizes could make the reservation sums wrap.
- The worker kept a writable descriptor to the snapshot or checkpoint file
  after reflopd's size check, the rename and any unlink.
- Snapshots had no bound on how often they were written to disk, a session's
  first checkpoint went to disk at once whatever the identity's other
  sessions had written, and a failed memfd turned a RAM checkpoint into an
  early disk one.
- reflopd's safetensors parser accepted headers the worker's refuses.

**Decision.**

- One sha256, one size in a manifest; at commit a stored blob must have the
  declared size.
- At most 16 uploads in progress per identity; `.begin` files count against
  the quota and the disk floor (always checked, also when every shard is
  stored); only a chunk that validates refreshes an upload's age.
- `PackBegin` bounds the chunks its lists will hold (4M, one list per
  shard, a repeated content counted each time) from the declared sizes
  before building any list.
- One quota: the store's check adds what the identity holds outside it
  (snapshots, checkpoints, writes in progress, `Store.Other`), and a
  snapshot reservation adds what the store holds and has reserved, under
  the store's lock for the identity (`Store.WithReserved`), so neither side
  admits a write between the other's check and its own. The store's lock is
  always taken before the server's. A write in progress counts by its
  reservation only, not also by its temporary file; a pending shard counts
  the largest size declared for it or its partial file's bytes, and pack
  records count. Unfinished write files a previous run left are removed at
  start (not by `reflopd selftest`, which may run beside a daemon). A RAM
  checkpoint written out for recovery counts the store by its bytes on disk,
  not uploads' declared sizes, so an upload cannot cost it.
- One cut per write; announcements over 1 PiB, or zero, are refused.
- The worker's disk target is a pipe's write end. On the cut, reflopd copies
  exactly the announced bytes from the pipe into its own descriptor of the
  file (`io.CopyN`, which splices on Linux), then closes both; publish waits
  for the copy (a minute at most once the worker reports done).
- A disk-write budget per identity for snapshots and checkpoints: about one
  full state of the session's device (GPU memory, host RAM for CPU) per
  `MinCheckpointInterval`, two at once; past it, `ERROR_QUOTA` with the wait.
  The checkpoint disk interval holds across the identity's sessions, and a
  failed memfd refuses a checkpoint whose disk interval has not passed.
  A RAM checkpoint reflopd writes out itself is charged to the budget but
  never refused (recovery needs it, ADR-152); the budget may go into debt
  of one burst, which later snapshots wait out. Two sessions of one
  identity that both start a disk checkpoint at once may both write: the
  budget, not the interval, bounds the bytes.
- The Go parser refuses invalid UTF-8, unpaired surrogate escapes, null or
  non-integer shape and offset elements, duplicate keys inside an entry,
  a second or non-string-map `__metadata__`, names over 256 bytes and huge
  dims beside a zero one; it accepts JSON whitespace after the object, and
  lone surrogates inside `__metadata__`, as the worker's does.

**Alternatives.** Asked the user (2026-12-21). For the descriptor: a sealed
memfd the worker fills and reflopd copies (RAM equal to the state for each
write), or only documenting it. For snapshots: a minimum interval between
snapshots (stops legitimate back-to-back saves), or fixing checkpoints only.
Refusing duplicate shard contents was rejected: a dataset may hold two equal
shards. A direct `splice` loop was measured and was slower than `io.CopyN`.

**Consequences.** Writing a 512 MiB state from a Python writer and syncing,
on this NVMe disk, took 0.165 s through the pipe against 0.135 s into the file
directly (direct against direct 0.135/0.136; shuffled, 6 rounds): about 65 ms
per GiB more, on snapshot and disk-checkpoint writes only, which also copy
the state off the GPU. A Guest that saved full states back to back is
refused past the budget. Tests: `store/accounting_test.go`,
`server/storage_test.go`, `tests/security/corpus/test_safetensors_parity.py`,
`store/store_test.go` (quota test now counts `.begin` files).

## ADR-189: V5 counts measured kernel temporaries; unused outputs freed in time

**Context.** V5 (the peak device-memory estimate, ADR-044) counted inputs,
outputs, written copies, input copies and the workspaces of ADR-113, but not
what many kernels allocate inside: broadcast index tensors in `index_put`
(an (N,1) and a (1,N) index walk N*N positions), the elementwise loss of
`mse_loss`, `smooth_l1_loss` and `huber_loss` with a reduction, the sort
scratch of `median`, `mode`, `sort` and `randperm`, the int64 casts of the
counting natives and integer `cumsum`, FFT plans of awkward lengths, and
TunableOp's rotating copies of a small GEMM (each operand a separate,
512-byte-rounded allocation). The executor's loop locals kept a node's
unused output alive through the next kernel, though V5 counts it freed. The
runtime checks of `binary_cross_entropy`, `bernoulli`, `normal`,
`multinomial` and the sentinel index path built full-size masks.

**Decision.**

- `KERNEL_TEMPORARIES` in `cost.py`: a rule per kernel from GPU
  measurements (RTX 5070, torch 2.15, every dtype class at 4M and 16M
  elements), each the largest bytes per element measured, rounded up, plus
  1 MiB; the CPU kernels take less and are charged the same.
  `index_put`/`_unsafe_index_put` over the indices' broadcast size (52 bytes
  with accumulate plus the expanded values; 8 per index to expand without);
  the three losses over the broadcast shape (2, 2 and 1 element sizes);
  `median`/`nanmedian` 25 + 2 element sizes; `mode` 17 + 2 (1-D) or 8 + 1
  (along a dim); `sort` 17 + 1; `randperm`(`_seeded`) 25 + 2; `nonzero_count`
  and `mask_count` 9; `cumsum` of integers below int64 8; `masked_scatter` 9
  per mask element; `multinomial` 4 + 1; `embedding_renorm` 49 and
  `embedding_dense_backward` 41 per index; `scatter_reduce` mean one count
  per source element; FFTs 2 input sizes, 5 for an odd real length or a
  complex length with a prime factor over 7, 11 for a real one.
- `tuning_bytes`: rotating / (A + B + C) + 1 copies, each rounded to 512-byte
  blocks (A and B within one more block). For the GEMMs inside attention,
  the RNN ops and `cdist`, whose sizes V5 knows only as an upper bound, each
  op bounds A + B + C below (`gemm_floor`): attention's math path a
  scores-shaped tensor (every one of its GEMMs holds one), an RNN G x
  (min(I, H) + B) elements (a weight-shaped and a gate-shaped tensor),
  `cdist` its one GEMM's exact sizes; the fused attention kernels run no
  GEMM. The copies' bytes are convex in A + B + C, so the larger of the two
  ends is charged. A `cdist` of a (26, 1) and a (7, 1) input under a 60 MiB
  buffer took 77 MiB beyond V5 before, and V5 now charges no more than it
  uses (#388's review).
- `_fft_c2r` is judged by the real output's length (its last argument), as
  a real transform: 11 input sizes for a prime length, 5 for an odd one.
- The losses' temporaries are sized in the promoted dtype of input and
  target (a float16 input with a float64 target keeps float64).
- The executor clears its loop locals (`out`, `flat`, `t`, `kw`, `v`, and on
  the full path `r`, `wr`) after each node, as the donation path did.
  Shuffled A/B, 10 rounds, a 2000-node CPU graph: 1029 ns a node against
  995/1019 for `main` against `main`, inside the noise.
- The runtime checks use `aminmax`/`amin` (a NaN or infinity shows in the
  bounds); the sentinel index check counts values under `lo` or from `hi`
  up against the sentinel's count, one mask at a time.

**Alternatives.** A generic "broadcast shape of all tensor arguments" rule
for every op: it would charge ops that never materialize the broadcast.
Charging only on CUDA: the CPU budget is host RAM and the CPU kernels also
allocate, less.

**Deferred (no option reached 4 on correctness, security and
performance; the search is bounded since ADR-203).** cuDNN convolution workspaces: with
the Guest's `cudnn_benchmark` the search takes most of the free memory
(8.6 GiB for one convolution on a 12 GiB card, measured), and
`CUDNN_CONV_WSCAP_DBG` does not cap it in this PyTorch. Requiring an Owner
allowance costs Guests the speed (performance 3); charging the free memory
refuses every convolution under a quota (correctness 2). TunableOp's copies
are still leaked by PyTorch after an OOM mid-tuning; V5 now charges them,
so that OOM should not come from the Guest's own estimate.

**Consequences.** Graphs near a device-memory quota with these kernels may
now be refused (CHANGELOG lists the rates). Tests:
`tests/security/corpus/test_v5_temporaries_cuda.py` (33 cases; 26 of the
first 29 fail on 0.9.3), `test_tunableop.py` (a 1x1 GEMM with a 1 MiB buffer took
164 MiB beyond V5 on `main`).

## ADR-190: the Owner's operator switches refuse unknown names and reach dtypes

**Context.** `[ops] disabled` took any string and `[ops.capabilities]` any
key, and reflopd ignored a name it did not know: a misspelt entry, or an
operator without its overload (`aten.mm`), loaded and turned nothing off
(GH#364). `complex = false` and `fp8 = false` removed the operators flagged
with the group, but the worker's own capability set, which gates dtypes,
still held them: tensors of those dtypes were accepted. And a reload did not
reach running sessions, which get their operator set when the worker starts,
without saying so.

**Decision.**

- At load, `[ops] disabled` names must be in the opset and
  `[ops.capabilities]` keys must be a Tier 2 switch (the default keys) or a
  protocol capability a worker reports (`session_*`, `timed_execute`,
  `guarded_capture`, `sdpa_flash`, `sdpa_efficient_*`), which `false` only
  hides from Guests, as before (ADR-171). Anything else is an error, as for
  `[allow]`: reflopd does not start, and a reload fails and keeps the
  previous configuration. The message names the entry, the overload when the
  name lacks one, and the closest known name within a quarter of its length.
  Refusing (rather than warning) was chosen 4/5/5 against 5/3/5: an Owner
  who disabled an operator in response to an advisory must not believe it
  off when it is not; the cost is a daemon that stops at an update until a
  name that never took effect is fixed, which the CHANGELOG puts first.
- `WorkerInit.capabilities_off` (field 16) carries the Tier 2 switches the
  Owner turned off, to session workers only. The worker drops them from its
  capability set, so the dtype gates follow: graph metas and dtype
  arguments already checked that set, and uploads and restores now check it
  too. The device probe gets none: its operator table is what the device
  supports, so a reload that turns a capability back on finds its
  operators there. Uploads and restores refuse only what the Owner turned
  off: float8 storage needs no float8 compute, and a CPU session or a GPU
  before sm_89 has no `fp8` capability. Guests are not told of the dtypes
  the worker refuses (the device info they get drops them).
- `WorkerInit.enabled_ops_restricted` (field 17) says the operator list is
  the whole set even when it is empty: an Owner who disabled every operator
  the device offers had none disabled, since an empty list meant "no
  restriction" (that predates this ADR).
- A reload that changes `[ops]` logs that the running sessions keep their
  set until they end; the Owner guide says `reflopd kill` ends them. It also
  bumps a generation each session worker records when it takes its set: a
  session whose worker started before the reload, and so is neither counted
  nor reached by `reflopd kill`, is refused at publication (`ERROR_BUSY`,
  "open it again").
  Pushing the new set to running workers was not done: a worker's
  registered graphs and captured programs were validated against the old
  set, and a session would need to drop them.

**Consequences.** A configuration that loaded before may be refused: the
CHANGELOG's first upgrade note. `reflopd doctor` does not list the switched
off operators yet. Tests: `config/config_test.go`
(`TestOpsNamesMustBeKnown`, `TestKnownCapabilitiesCoverTheOpset`),
`server/capabilities_test.go` (`TestCapabilitiesOffReachTheWorker`,
`TestOpsReload`), `tests/security/corpus/test_capabilities_off.py` (4 of 6
fail without the worker change), `test_capability_names.py` (reflopd's
lists cover every capability the worker reports).

## ADR-191: registration limits and error paths: outputs counted, literal operands checked, an all-or-nothing commit

**Context.** Registration and a few execute paths had gaps that a Guest
could use against its own worker:

- V4 had no bound on a node's outputs: `chunk(x[2, 0], 2**31, 1)` (53
  bytes) or `unbind`/`split` of a large input meta made the meta kernel
  build billions of tensors, growing the worker until its cgroup killed it.
- When a node's tensor arguments were all literal numbers, V4's call
  computed on the CPU without the runtime checks E2 gives a kernel:
  `div(-2**63, -1, rounding_mode="trunc")` raised SIGFPE at register.
- CUDA `matrix_exp` never returned for a matrix whose 1-norm is infinite
  (an infinite entry, or finite columns whose sum overflows): its squaring
  count saturates. The FLOP quota charged it a few thousand FLOPs.
- CUDA `multinomial` with finite probabilities whose row sum overflows
  tripped a device assert, ending the worker's CUDA context.
- The commit stored outputs one by one and allocated on the way (resolving
  a lazy conjugate or negative bit, copying a returned tensor to the
  host): an out-of-memory error there left earlier outputs stored and lost
  a released handle without saying so.
- Donation compared `self`'s strides with the output's validated layout
  only for a read output; for an unread one an overlapping `self` (an
  expand) reached the in-place twin, which refused to write.
- `OP_ANNOTATE_MEMORY` with the caching allocator off raised a raw error
  (I11).
- V4 accepted calls the kernels refuse: `mode` over an empty dim, `roll`
  of an empty tensor with mismatched lists, `smooth_l1_loss` with a
  negative beta, `fused_sgd` with momentum and no buffers, and on CUDA the
  anti-aliased bilinear upsampling of batch 0. `avg_pool3d` lacked
  `avg_pool2d`'s int32 rule. `log_sigmoid_backward`'s CPU output takes
  `buffer`'s broadcast too, which V4 did not (GH#372).

**Decision.**

- `chunk`, `split.Tensor` and `unbind(_copy)` have their output count
  computed from their arguments before the meta call (the same formulas as
  PyTorch, checked against it): at most `max_list_length` (65,536 by
  default). A graph's nodes return at most twice `max_nodes` tensors. Ops
  with list arguments return a few tensors per list entry, each list within
  V3's `max_list_length`, so they are bounded per node by their lists (and
  per graph by the count above), not by this cap.
- A node with a literal number in a `Tensor` slot, no tensor argument and
  no scalar graph input runs its runtime validator before V4's call.
- `matrix_exp` has its own validator: `linalg`'s static rule, and at E2
  the 1-norm (largest column sum of absolute values, in the input's dtype)
  must be finite, on every device.
- `multinomial`'s row sums in the input's dtype must be finite as well as
  positive.
- `finish` resolves every output and copies every returned tensor before
  the first handle changes; an OOM there becomes `ERROR_OUT_OF_MEMORY` with
  the lost handles named, as for a kernel's.
- Donation refuses an unread output whose `self` meta has internal
  overlap.
- An annotation the allocator refuses is `ERROR_BINDING`.
- New V4 rules for the calls above; `log_sigmoid_backward`'s CPU output
  meta is the broadcast of all three arguments.
- Not done: bounding the program cache by size (65,536 programs, each up to
  `max_nodes` nodes). The client does not re-register a graph the worker
  evicted, so any budget tight enough to matter would fail real programs;
  the worker's cgroup bounds it meanwhile.

**Consequences.** A graph with a node of more than 65,536 outputs is
refused (the Owner's `max_list_length` raises it). Tests:
`tests/security/corpus/test_registration_limits.py` (46 cases; on 0.9.3
the output counts grow the worker past a 3 GiB cap, CUDA `matrix_exp`
hangs, and 27 of the other 30 fail), the parity seeds that reach each new
rule (`test_meta_parity.py`).


## ADR-192: the client follows no links in packs and checkouts, and checks dataset listings

**Context.** Three client paths took a file name or a size from somebody
else. `reflop data push` joined the manifest's `file` field to the pack's
directory, followed symbolic links, and read whatever chunk size and chunk
numbers the server asked for. `reflop init` opened `.reflop.toml` for
writing through a link a checkout could contain, and `auto` placement read
that file whole, whatever it was. `reflop.dataset` used the server's
listing unchecked: an unknown dtype or an impossible shape raised
`KeyError` or a PyTorch error, and `loader` allocated 8 bytes for each
sample the server claimed.

**Decision.**

- One helper (`_files.open_regular`) opens such files: `O_NOFOLLOW`, then
  `fstat` on the open descriptor must say regular file. `O_NONBLOCK` keeps
  a named pipe from blocking the open.
- `read_manifest` accepts only a regular `manifest.json` that names shard i
  `shard-%05d.safetensors`, with a size and a SHA-256 in the ranges reflopd
  accepts. A push opens shards by index, never by the manifest's text, and
  checks the size again on every open.
- The server's chunk size must be from 4 KiB to 512 MiB, the range
  `upload_chunk_bytes` can have. Shards and chunks must exist in the pack
  and come in ascending order without repeats, as reflopd lists them. A
  read never asks for more than the shard has left.
- `reflop init` refuses a `.reflop.toml` that is not a regular file before
  it connects, then writes a new file with the old one's permissions and
  renames it. A link made between that check and the rename is replaced, not
  followed. If the server's capability and device lists would make the file
  larger than placement reads, they are left out. `$` and backticks in
  strings are written as TOML escapes: the values read back the same, and
  the text holds nothing a shell expands.
- `auto` placement ignores a `.reflop.toml` that is a link, not a regular
  file, or over 64 KiB.
- A listing's tensors go through `server_meta`; names must match the
  TensorPack rule and be unique, every first dimension must equal
  `num_samples`, and there must be at least one tensor.
- `loader(shuffle=True)` refuses a permutation larger than a quarter of
  the machine's memory. Without shuffling it makes each batch's indices
  when they are needed.

**Alternatives.** Resolving links and accepting those that stay inside the
pack: nothing writes such packs, and the check would race with the open.
Replacing a linked `.reflop.toml` with a file: safe, but it silently
detaches a link the user made. Hashing every shard before sending it: it
reads the whole pack twice, and reflopd checks the hash anyway. A fixed cap
on `num_samples`: it refuses large datasets on machines that can hold their
indices. Checking the count against the listing's `bytes`: the server
chooses both. A shuffle that needs no permutation in memory: it changes the
order existing seeds give.

**Consequences.** Packs with linked shards must be copied or hard-linked. A
hard link inside a pack is not detected, since it is a regular file like
any other: git cannot store one, but an archive tool that creates one to a
file outside the directory it extracts into would get past this check. A push costs one `fstat` more
per chunk: no measurable difference at the default 4 MiB (110.6 ms for
256 MiB without a network, 108.2 and 109.1 ms for two runs of the code
before), about 2 µs per chunk at 64 KiB. Tests:
`tests/security/corpus/test_client_data_paths.py`.

## ADR-193: a server's replies have a size, a count and a time limit, and its text is one line

**Context.** The client checked what a reply says, but not always what it
costs or how it reads. A fetch kept every frame until the last one, whatever
each carried, so its memory followed the number of frames and not the bytes.
A frame's buffer was allocated from its length before any of it arrived. The
handshake had no time limit. `sanitize()` kept newlines, and several strings
did not go through it: invite addresses in errors and debug lines, green-context
errors, TunableOp results, snapshot metadata. TunableOp results were written
to the Guest's files as they came. Counts the worker limits (kernels of a
profile, events of a snapshot) were not checked by the client. Some malformed
values still raised something other than `ReflopError`.

**Decision.**

- A fetch chunk below 4 KiB, the smallest `upload_chunk_bytes`, is accepted
  only as the last one of its tensor, and an empty one only for a tensor
  without elements.
- A frame up to 8 MiB is read into one buffer of its size, as before. A
  larger one's buffer starts at 8 MiB and doubles when the bytes received
  have filled it.
- A timer closes the connection when the handshake (Hello, Pair,
  Authenticate, Unpair) takes over 60 s, or 180 s over ssh. It limits the
  whole handshake, since a limit for each read could be met one byte at a time.
- `sanitize()` replaces newlines unless it is asked to keep them, which only
  the CLI's own error line does. The strings above go through it, and so does
  every `REFLOP_DEBUG` line.
- For a server that refuses the client's version, the client says how to
  update and quotes the server's message after that.
- `reflop pair` refuses an invite address that is not printable text without
  spaces, or over TLS not `host:port`.
- TunableOp results, validators and untuned GEMMs are checked against the
  rules the worker applies to the ones a Guest sends (ADR-168). If one breaks
  them, nothing is written and the program's end says why.
- A profile cycle returns at most 200,000 kernels and a snapshot at most
  1,000,000 events and as many blocks. The allocator settings of a snapshot
  are the worker's keys with values of their types.
- `reflop.resume` deletes copies later than the server's checkpoint only once
  the copy with the server's number was found and read. The window in which
  copies are kept is at most 24 hours, the longest interval reflopd allows.
- A tensor with more elements than PyTorch can count, a time that is no date, a
  generator state of the wrong size and a resume file with nesting or numbers
  nothing can hold raise `ReflopError`.

**Alternatives.** Counting a fetch's frames against the size it declares: the
same bound, and it needs the server's chunk size, which is the server's word.
Joining chunks as they arrive: a copy of every fetched tensor. A timeout on
each socket read: it does not end a handshake that trickles. Refusing newlines
in server text: messages from PyTorch's kernels hold some. Dropping single bad
TunableOp records: a file with silent gaps.

**Consequences.** Every limit but one is at or above what a reflopd since
0.1.6 sends. The exception is a snapshot of a session with more than 1,000,000
segments and blocks: the worker limits only the events, and the client refuses the
snapshot, since each block becomes a Python dict. The solution names in a TunableOp results file stay the Owner's choice,
and the Guest guide says so. Reading a 200-byte frame costs the same as before
(6.0 us, against 5.9 and 6.0 for two runs of the code before), and so does one of 4 MiB
(143 us). A frame of 64 MiB, the default limit, takes 14.0 ms against 13.7 and
13.8, and one of 500 MiB 135 ms against 125 and 120, without a network. The
fetch check costs 0.13 us more per chunk. Tests:
`tests/security/corpus/test_client_reply_bounds.py`, `tests/client/test_resume.py`.

## ADR-194: libreflop takes one frame for an answer, checks a fetched tensor against its handle, and returns its own failures

**Context.** libreflop runs inside somebody else's C or C++ program. It kept
every frame of an answer to any request, though only a fetch has more than
one. It read a field of the server's device list without checking that the
device was there, and Go ends the whole program for a panic that leaves an
exported function. A fetch was checked against the size the server declared
but not against the handle, so a smaller tensor was a success that filled part
of the caller's buffer. Without `HOME` the configuration was looked up under
the current directory. A failed `reflop_op_end` left `*out` as it was.

**Decision.**

- A request other than a fetch ends at its first frame, which must be of the
  kind that request has. The frame that says a graph's guards held (ADR-124)
  is skipped once, for an execute only: an execute ends with its result, where
  it used to end at that frame and missed an error after it. A fetch follows ADR-193: a chunk below 4 KiB is
  accepted only as the last one of the tensor, and the answer ends with it.
- An answer that is refused ends the session. The rest of it may still be
  coming, and a server that sends it does not read the next request, so that
  call would wait for ever. A session that ended answers no size query either.
- The session keeps the dtype and shape of the handles it made (it kept their
  sizes), and a fetched tensor must have them. About other handles it knows
  nothing; the header says to compare `*nbytes`.
- Every exported function that takes arguments turns a panic into an error
  return. A panic inside an exchange also closes that session, whose stream
  may stop in the middle of a frame.
- Without `HOME` the home directory comes from the account database. One that
  is not an absolute path is an error. `REFLOP_CLIENT_HOME` and
  `XDG_CONFIG_HOME` are used as given, as in the Python client.
- `reflop_op_end` sets `*out` to the value `reflop_graph_input` returns on an
  error, which every call refuses.
- A newline in the server's text becomes a space, as in ADR-193.

**Alternatives.** A cap on the bytes of one answer: it needs a number, and
one frame is all these answers have. Filling the rest of the caller's buffer
with zeros after a short fetch: wrong results that still look like success.
Clearing the outputs of every failed call: `reflop_execute` may be given the
same array for inputs and outputs, and its caller still needs those handles.

**Consequences.** A fetch from a server whose tensor differs from the graph's
declaration is now an error; reflopd checks declarations when it registers the
graph, so this does not happen with one. Go cannot recover from everything:
running out of memory still ends the program. Tests: `clib/go/reply_test.go`,
`clib/tests/api.cpp`.

## ADR-195: SSH pipe mode takes only the route from the user's ssh configuration, and its keys stay on ssh

**Context.** The clients ran the user's ssh with options that override single
settings. Options cannot take back what a configuration file adds to a list:
the file's `SendEnv` variables were sent, and its `IdentityFile` keys were
offered after the reFLOP key. `KnownHostsCommand`, `VerifyHostKeyDNS` and a
shared connection (`ControlPath`) could stand in for the pinned host key. On
the other side, reflopd recorded how a key was registered but did not use it:
a key added with `invite --via ssh` also logged in on the TLS address, past
whatever the Owner's sshd sets for it. And sshd may pass a Guest's environment
variables to the shell that starts the forced command.

**Decision.**

- Both clients run ssh with `-F none`. Before that, `ssh -G` prints the user's
  settings for the target, and the ones that say how to reach it are passed as
  options, quoted and escaped so that ssh reads them as it printed them:
  `HostName`, `Port` and `User` always; the proxy, bind addresses,
  timeouts, address family, ciphers, MACs and key exchange when they differ
  from ssh's defaults. `HostKeyAlgorithms` is left out: with a list given by
  name, ssh no longer asks for the type of the pinned key first.
  `RevokedHostKeys` and `RequiredRSASize`, which only refuse keys, are kept.
- `ProxyJump` becomes the `ProxyCommand` ssh makes of it, without `-F none`:
  the jump hosts are the user's own, with the user's keys and settings.
- `ssh -G` prints known-hosts files without their quotes. A new name starts
  with `/` or `~`; other words belong to the name before them.
- A pairing without pinned host keys (before 0.1.6) also keeps the settings
  that say which host keys to trust.
- If `ssh -G` fails, the client reports what ssh said and does not connect.
- On TLS, reflopd refuses a key registered for ssh, after checking its
  signature. The client gets the usual message; the audit log has the reason.
  A key paired over TLS still works through ssh, where the Owner added a line
  for it.
- `invite --via ssh` and `doctor` run `sshd -T` for the account and warn about
  `AcceptEnv` names beyond `LANG`, `LANGUAGE`, `LC_*`, `COLORTERM` and
  `NO_COLOR`, and about `PermitUserEnvironment`. sshd wants a host key for
  this and gets a new one, so root is not needed. The answer is for a client
  on this machine and this machine's sshd, and the messages say so; if
  `sshd_config` has `Match` rules for addresses, both say
  that those were not checked.
- At Level 1, `doctor` names keys in the account's file that reflopd did not
  add, and the guide shows how to keep that file out of the service's reach.

**Alternatives.** More options on top of the user's configuration:
`SendEnv=-*` on the command line removes nothing, since the file is read
later, and `IdentityFile` has no way to say "only this one". Ignoring the
configuration altogether: breaks every Guest behind a jump host or an alias.
Starting the forced command through `env -i`: variables such as `LD_PRELOAD`
and `BASH_ENV` have acted by then. Binding TLS keys to TLS as well: a
host-wide key registered over TLS and later invited for ssh would stop
working, and nothing is gained, since the Owner added its line.

**Consequences.** Two more `ssh -G` runs for each connection, a few
milliseconds each. A `REFLOP_SSH_COMMAND` wrapper must pass `-G` on. ssh still
shows its version string and the login name of the target. Tests:
`tests/security/corpus/test_ssh_isolation.py`, `clib/go/sshargs_test.go`,
`sshpipe/sshd_test.go`, `TestAnSSHKeyStaysOnSSH`.

## ADR-196: Messages for Guests leave out the Owner's paths and free GPU memory; shared baselines come from unchanged sessions

**Context.** Some errors passed a server-side error on as it was, with the path
of the file that failed, which holds the Owner's account name. One of them
could reach a peer that had not paired: a Pair sent while `identities.json`
could not be read. Two worker messages (a restore and a background checkpoint
that do not fit) gave the whole GPU's free memory, which ADR-167 keeps behind
`gpu-info`. And a native baseline (ADR-064) is measured in the asking Guest's
worker but answers every Guest: with the caching allocator off, one model
measured 12 times slower, and that number was kept.

**Decision.**

- `sendErr` replaces reflopd's directories with `<state>`, `<config>`,
  `<runtime>`, `<run>` and `<scratch>`, and the home directory with `~`. The
  rest of the message stays, since it helps the Guest to report the problem.
  Text in quotes is mostly the Guest's own and is not compared with the
  directories: whether a guess comes back replaced would confirm it. An
  absolute path in quotes becomes `<path>`, whatever it is.
- Before the invite is checked, a Pair is answered with one of two fixed
  messages. The log and the audit record have the reason.
- The bridge of SSH pipe mode reports a missing daemon, or a socket that
  another user runs, without its path or uid.
- The worker's two messages name what the operation needs, not what is free. A
  Guest with `gpu-info` reads that with `torch.cuda.mem_get_info()`.
- reflopd marks a session once it forwards a SessionRuntime request that can
  change the worker's speed. Operations known not to are listed, so a new one
  counts as changing it. A baseline from a marked session, or one during which
  another session opened on the device, is answered but not cached.
- Values must be finite, positive and as many as the test returns, for the
  same workload and batch. reflopd sets the time of the measurement.

**Alternatives.** Putting the session's settings into the cache key: more
entries that only their own Guest would use. Resetting the settings for the
run and restoring them after: every new setting would need its own code, and
one that is forgotten would be wrong for every Guest without a sign. Giving
the free memory only with `gpu-info`: the worker writes the text and may not
have heard yet that the Owner took the allowance back. A fresh
worker for each baseline: seconds of startup and a second CUDA context. Fixed
texts for all errors: the Guest could no longer tell the Owner what failed.

**Consequences.** A Guest that sets the caching allocator, a memory fraction or
tuning and then runs `reflop test` measures its baseline each time (about a
second and a half). Baselines cached before this change stay; delete
`native_baselines.json` to measure again. Free memory can still be estimated by
allocating until it fails. Tests: `hidepaths_test.go`,
`TestNativeBaselineSharesOnlyCleanMeasurements`,
`tests/security/corpus/test_free_memory_text.py`.

## ADR-197: An unopened reflop:0 raises when several sessions are open

**Context.** An index without a session raised, except 0, which meant the
session opened last. With sessions on two Owners' servers, data addressed to
device 0 went to one of them
([#365](https://github.com/reflopai/reflop/issues/365)). Library code reached
the same path: C++ calls every session `reflop:0` (ADR-015), so
`clip_grad_norm_`, which groups gradients by device in C++, sent the clip
coefficient to the last session, or to session 0 if that was open.

Index 0 also has a harmless source. In `.to("reflop")` on a CPU tensor and in
`torch.tensor(..., device="reflop")`, C++ fills in index 0 before reFLOP sees
the device, and PyTorch's Python device guard has no way to report another
one. Factories such as `torch.ones` keep the missing index.

**Decision.**

- With one session opened by the program, `reflop:0` still means that session.
- With several, and none of them device 0, it raises and lists the open
  devices. A device without an index then still means the session opened last,
  where PyTorch passes it on as such. With device 0 open, it means 0.
- `torch._C._group_tensors_by_device_and_dtype` is wrapped: when a session
  other than 0 is open, reflop tensors are grouped by their own session, under
  its index. `clip_grad_norm_`, `GradScaler` and the optimizers then name the
  right session, and each foreach call stays within one.
- The context of a backward call (ADR-053) also holds between two nodes, on the
  thread that called `backward()` and on the engine's own (it is inside a graph
  task, `torch._C._current_graph_task_id()`). There PyTorch makes tensors on
  `reflop:0`; they went to the session opened last.
- One engine thread serves all backward calls of the program. With several
  sessions open, a hook on the root's node tells each call its graph task, so
  calls made at the same time from different threads keep their own sessions.
  ADR-053 used the most recent call's.
- A tensor copied to the client (`.cpu()`, `copy_`, an assignment into a client
  tensor) keeps its session on its autograd node, and its gradient goes back
  there. Before, it went to the session of the backward call's root, or, with a
  loss computed on the client, to device 0 or the session opened last.
- Where a gradient enters a session's part of the graph, from the client or by a
  move from another session, the session is noted on the nodes of that part. A
  tensor that a backward formula makes on the device, and a gradient that a custom
  autograd function returns on the client, go to the noted session, else to the
  root's. This walks the part once per backward, and only with several sessions
  open.
- A failed op in a backward leaves a placeholder that raises when read (ADR-053).
  Copying one to the client, for a leaf there, raised on the engine's thread and
  ended the program. The copy is now NaN, and the error is raised as ADR-053 says.

**Alternatives.** For the gradients, an autograd function around each copy to the
client: it changes the graph the program sees and misses copies made in C++.
Looking for the session from each formula's node, by its nearest leaf: a part of
the graph whose inputs come from the client has no leaf on the device. Raising
with one session too: `.to("reflop")` would fail after `reflop.device(1)`. Wrapping `torch.Tensor.to` and the constructors to
see the string the program wrote: a cost on every call for every device, and
code that holds the original method would miss it. Real C++ indexes for each
session: autograd relies on one device (ADR-015).

**Consequences.** Programs with several sessions and no device 0 must name the
device in `.to()`. With device 0 open, a plain `"reflop"` there means 0. With
only session 0 open, the grouping wrapper costs one set comparison. Inside a
backward, `reflop:0` written by the program (in a hook or a custom function on
the device's side) means the session of that part of the graph. Tests:
`tests/security/corpus/test_unopened_device.py`,
`tests/client/test_backward_failure.py`.

## ADR-198: Runtime files have a known size, and wheels unpack inside the runtime

**Context.** Every runtime file is pinned by SHA-256, but the hash is checked
after the download, and `lock.json` gave no size: a mirror could fill the disk
first, or send one byte a minute and never trip the stall timer. ADR-096
confined the Python archive to its directory and checked symlink targets as
text. A target that goes through another symlink and then up (`a/../../x`)
passed that check and pointed outside, and the wheel step wrote with plain file
calls that follow it ([#366](https://github.com/reflopai/reflop/issues/366)).

**Decision.**

- `lock.json` has a `size` for every file (`codegen/lock_runtime.py` asks for
  it with a HEAD request). A download writes no more than that, refuses a
  different `Content-Length`, and starts only if the disk has room for all
  missing files; a damaged file is deleted before its replacement comes. An
  attempt that receives less than 256 KiB in 60 s ends, and the next one
  resumes. Installs share the downloads, so a second one waits for the first.
- A symlink may start with `..` but not climb after a name. Wheels are written
  through an `os.Root` of the runtime, refuse a path through a symlink and
  replace a symlink instead of following it.
- `install --system` checks an existing account: a system uid (below `UID_MIN`,
  or in the `SYS_UID_*` range of `/etc/login.defs`) and the home
  `/var/lib/reflop`. Its shell is not checked, since SSH pipe mode at Level 1
  needs one. An account it creates gets a comment that says so, and
  `uninstall --purge` deletes only such an account.
- `doctor` shows the running daemon's addresses, else the unit's `--listen`,
  else the configuration, and uses the daemon's own test for loopback. A daemon
  that runs but does not answer is a warning, not "not running".

**Alternatives.** Resolving each symlink through `os.Root`: a link can be
created before its target exists, so the check would have to run again at the
end. A fixed limit per file: torch wheels are near 1 GiB, so it would say little
for the small ones. A total time limit: slow links need hours. A marker file for
the account: the service owns its directories and could write one.

**Consequences.** A link slower than about 4 KiB/s can no longer install a
runtime. `--purge` keeps accounts of earlier installs and prints the command.
The hash still decides what is installed; a wrong size only stops a download.
Tests: `fetch_test.go`, `untar_test.go`, `TestDoctorSaysWhereReflopdListens`,
`TestDoctorAsksTheDaemon`, `TestTheServiceAccountIsChecked`.

## ADR-199: The worker check is an allowlist, and the fuzzers reach the features they skipped

**Context.** `check_worker.py`, the CI gate for I1 and I2, listed what worker
code must not do. A list like that knows only the forms somebody thought of. The
fuzzers had gaps of the same kind: integers stayed near their seed, a size of 0
came only last, several dtypes and all optional CUDA features were never used,
and nothing in Go fuzzed the handshake, the held requests or `PackBegin`.
[#369](https://github.com/reflopai/reflop/issues/369) lists tests of the client
that prove less than the threat model said.

**Decision.**

- A worker file may import only the modules in `ALLOWED` and name only the
  members listed there. A module is never a value, so it cannot reach a variable,
  a container or an argument under a name the check does not see. The builtins a
  worker file may use are a list too. Both lists are reviewed like code. There
  are no exceptions beside them. The unused `semgrep.yml` mirror is gone.
- The graph fuzzer draws integers up to the ends of their types, 0 in any
  position, and every wire dtype. On CUDA, odd seeds run with cuDNN
  benchmarking, TunableOp and a memory fraction. The sequence fuzzer sends
  `SessionRuntime`, `ClearGuardFence`, refused `NativeBaseline` requests and
  the Owner's changes of allowances and quotas, and checks the state they may
  change.
- Go fuzzers run whole handshakes and held queues against a model of the right
  answers, and check the invariants of `PackBegin` and of the decoded-size
  estimate.
- The client tests run real client processes against a recording server, over
  TLS and ssh.

What the wider fuzzers found is fixed here:

- V5 counts what PyTorch's CPU resize kernels allocate: tables for each axis
  that changes, the antialiased filters at the scale the kernel uses
  (`align_corners` nearly doubles it for two outputs), and the image between the
  two passes. The antialiased backward has a filter in every thread. The FLOP
  estimate covers what an
  antialiased resize computes, which grows with input height x output width.
- V5 sizes TunableOp's copies by the smallest GEMM an op runs (ADR-189 used all
  of the op's inputs). `matrix_exp` of a 3 x 3 matrix took 749 MB, charged 93.
- `_embedding_bag_backward` refuses a gradient without rows when there are
  indices, and `_fft_r2c` refuses bfloat16 on the CPU.
- V4 refuses an antialiased resize on the CPU when the window of its last output
  starts past the input: the kernel reads there. A `scales` argument that does
  not fit the sizes causes it, and float32 rounding between two large sizes.
  `F.interpolate` never passes such a scale.
- The integer range of a bool tensor is measured on its bytes, not on an int64
  copy.
- `addmv` with an empty matrix has the shape PyTorch gives it, which depends on
  whether `beta` is 0. The client sends `beta` as a literal there, since the
  worker checks a runtime input as 1.0. A client before 0.9.6 that passes
  `beta=0.0` gets an error in this case. An input whose
  strides differ from a new tensor's only in a dimension of size 1 is laid out
  again, since kernels copy those strides to their outputs.
- A refused generator request changes no generator.

**Alternatives.** More banned forms in the old check: each evasion needs its own
rule. An import hook in the worker at run time: PyTorch itself imports lazily.
For the client, a proxy in front of a real reflopd: it sees only TLS records.
Measuring TunableOp's memory instead of bounding it: V5 answers before anything
is allocated.

**Consequences.** Using a new PyTorch function in the worker takes a line in
`ALLOWED`. A new text field in a client message fails
`test_every_text_field_a_client_can_send_is_listed` until somebody writes down
why it may leave the Guest. Large CPU resizes and small tuned GEMMs are charged
more than before, so a graph near a device-memory quota can be refused where it
ran. CI spends about two more minutes on the Go fuzzers. Tests:
`test_host_temporaries.py`, `test_resize_bounds.py`, `test_tunableop.py`,
`test_kernel_bounds.py`,
`test_client_traffic.py`, `state_fuzz_test.go`.

## ADR-200: A memory quota stays per graph, the GPU's UUID stays in pairings, and releases carry install.sh

**Context.** [#370](https://github.com/reflopai/reflop/issues/370) lists places
where the guides said something the code does not do. Two of them could be
solved in the code instead.

**Decision.**

- `--device-memory` stays a limit on one graph's estimated peak. The guides now
  say so, and that it reserves nothing for others.
- The invite and every login keep carrying the paired GPU's UUID. The guides now
  say that the Guest learns it.
- Each release carries `install.sh`, covered by the signed `checksums.txt`.
  `verify-release.sh` compares it with the tag's before signing. The README
  shows how to check it with `ssh-keygen` and then run it, for people who do not
  want to trust the web host behind `curl … | sh`.
- The guides say that a TLS invite is a bearer secret, and that an SSH invite
  holds none and is valid for 365 days.
- `scripts/release_notes.py` takes a release's text from CHANGELOG.md. The
  release job fails if the draft does not hold it
  ([#403](https://github.com/reflopai/reflop/issues/403)).

**Alternatives.** A limit on everything an identity holds: allocations inside an
execute would have to be counted across sessions and workers, and a running step
could fail halfway. It is a feature of its own, not a correction. A hash of the
UUID per Owner: a protocol change that breaks existing pairings, while a paired
Guest can already tell a card by its name and properties and by the server's key.

**Consequences.** `install.sh` in a release is the version of that tag. It
installs the latest release unless `--version` is given. Tests:
`test_release_pipeline.py`, `test_release_notes.py`.

## ADR-201: The isolation probes run on every PR and are required

**Context.** `isolation.yml` ran for PRs that touch reflopd, the worker or
`go.mod`, and on every push to `main`. A PR could be merged with the probes red,
because the ruleset on `main` did not name them. GitHub keeps a required check
that a path filter skips as "expected", so naming them would have blocked every
other PR.

**Decision.** The workflow has no path filter. Its two jobs, "Sandbox probes (user
namespaces on)" and "(off)", are required checks on `main`. This replaces the
choice in ADR-186 not to run them on every PR.

**Alternatives.** Keep the filter and add a job that reports success when the
probes do not apply: the list of paths is then part of what protects `main`, and
it has missed a file before. Leave them optional: a sandbox regression could be
merged and found after.

**Consequences.** Every PR runs two more jobs of about two and a half minutes,
beside the longer Python job, so a PR does not take longer. A runner image
that cannot run the probes under the full sandbox blocks merging until it is
fixed, since strict mode fails there. Test:
`tests/security/static/test_required_checks.py`.

## ADR-202: A session's programs are bounded by host RAM, and an unloaded one comes back

**Context.** The worker keeps every registered graph as a validated program,
at most `max_graphs_per_session` (65,536) of them. A count says little about
RAM: a program keeps 1.7 to 2.4 KB per node, or 53 KB for an `unbind` into 64
tensors, so an 80,000-node program is about 190 MB. A session that kept
registering new graphs grew until its worker's `memory.max` killed it, with all
its tensors. A Guest can do that on purpose, to its own session only; a long
program whose shapes keep changing does it by accident.

**Decision.** The programs a session keeps loaded may use a quarter of the
worker's host RAM budget, and at least 256 MiB. Past that the worker unloads the
oldest ones and keeps only their encoded graphs, a fiftieth of the size or less.
An execute of an unloaded program validates the graph again, V1 to V5, and then
runs. That is done before the worker's GPU timer for an `execute_wall_ms` quota
starts (ADR-184). reflopd's own deadline runs from dispatch to reply and counts
it, as it counts a registration the client sends just before an execute. Its CUDA graph is dropped with it and recorded again. The encoded graphs
have a budget too, a quarter of the first; past it, or past the count, the oldest
is forgotten and its execute gets `ERROR_UNKNOWN_GRAPH`, as before.

The size is an estimate from the program's nodes, its tensor metas and its
encoded bytes. A test compares it with the RAM the process really gains.

**Alternatives.** Forget the program and let the client register it again:
the client sends requests without waiting, so by the time it reads the error the
requests after it have failed too, and clients already installed would never
retry. Refuse new graphs past the budget: a session that works today would stop.
Order the programs by last use: every execute would pay for it. The oldest
registered goes first instead, and a program that comes back counts as new, so
one in steady use is validated again only once per budget of new graphs.

**Consequences.** Nothing changes in the protocol or in the client. An execute
of a loaded program runs the same code as before. Against `main` in
seven shuffled rounds on the CPU, registering 1,500 nodes took 111.7 ms (112.4 on
`main`) and an execute 11.67 µs (11.64), within noise. Registering keeps the encoded
bytes that the hash is computed from, about 2% more RAM per program. A session
that cycles through more programs than the budget holds pays the validation
again for each; before, it had the RAM or lost its worker. Tests:
`tests/security/corpus/test_program_budget.py`,
`test_an_unloaded_program_drops_its_graph_and_records_again`.

## ADR-203: cuDNN's convolution search runs in bounded memory

**Context.** With the Guest's `cudnn_benchmark` on, PyTorch times cuDNN's
algorithms the first time it sees a convolution. It gives them the largest
workspace any of them can use and the GPU still has: 8.6 GiB for one convolution
on a 12 GiB card (ADR-189). For that moment other sessions and the Owner's
programs can run out of memory. V5 does not count it, because only cuDNN knows
the size.

**Decision.** A session with `cudnn_benchmark` on makes each search under a
lower limit on its own allocator: what the worker reserves at that moment, plus
twice the convolution's tensors, plus 512 MiB. cuDNN's algorithms that need more
are left out. A convolution that does not fit runs again with four times the
room, and then with no limit but the Guest's own.

PyTorch keeps cuDNN's choice by shape, which a program fixes, and by the
alignment of the tensors up to 32 bytes, which it does not: an input can be a
stored slice of another tensor, and four alignments of one input started four new
searches. So a wrapper around the kernel (`cudnn_search.py`) looks at the
addresses at each call, and sets the limit for an alignment that did not run yet,
until a call succeeds. PyTorch keeps the choices of the 10,000 convolutions used
last and searches again for the others, so after every 4,000 such first calls
the wrappers forget what ran. A call without the limit follows one of the same
convolution, with at most 8,000 others in between.

"Does not fit" is an out-of-memory error, or the plain `RuntimeError` PyTorch
raises when each algorithm ran out of memory. Any other error is the kernel's
answer.

**Alternatives.** A limit on the whole session, at its memory quota: the quota
is per graph (ADR-200), so sessions that hold more would fail. An Owner allowance
for `cudnn_benchmark`: Guests lose the speed until the Owner acts. Counting the
free memory in V5: every convolution under a quota would be refused. 256 MiB
instead of 512: a 5x5 convolution then ran in 1.58 ms instead of 0.93. No look at the
addresses (the wrapper leaves the plan after the first call): a Guest that stores
slices gets searches without the limit, one per alignment. Finding the graphs
that can store such a tensor instead: kernels also return parts of a larger
buffer, which the graph does not show.

**Consequences.** Measured on an RTX 5070 with torch 2.15, 11 convolutions from
ResNet, U-Net, VAE and 3D models in float32 and float16, forward and backward:
the search reserved at most 978 MiB, against up to 4,332 MiB where the test itself
stopped it at 4,500. The algorithm chosen was as fast: in seven shuffled rounds
of new processes, three backward convolutions took 4.593, 1.786 and 14.274 ms with
the limit and 4.593, 1.786 and 14.269 ms without. Where the limit leaves an
algorithm out, another one can be chosen, whose results differ a little (at most
5e-4 of the largest value in three cases measured). A benchmark can already
choose differently from one process to the next. A convolution whose every
algorithm needs more than the room still takes what the GPU has, and so does one
whose chosen algorithm no longer fits later: PyTorch then searches again inside
the kernel. Sessions without `cudnn_benchmark` run as before. With it, the look at
the addresses costs about 0.2 us per convolution: in six shuffled rounds of new
processes, 20 convolutions of 8x64x56x56 took 2,840 us (2,838 before) and 20 of
1x4x9x9, 126.9 us (122.6). A replayed CUDA graph does not run it.
Test: `tests/security/corpus/test_cudnn_search_cuda.py`.

## ADR-204: The security self-test accepts the CUDA driver's own listener

**Context.** `reflopd selftest --security` failed on NVIDIA driver 595.71.05 with
every sandbox layer in place (GH#382). `cuInit` opens a listening Unix seqpacket
socket with an abstract name, `cuda-uvmfd-<n>-<pid>` and a NUL, and a worker
initializes CUDA before its seccomp filter is installed. `<n>` is the inode of the
pid namespace, or -1 when the process cannot read it, as in a worker under
Landlock. The check allowed two sockets, the ones reflopd passes on, so it failed
on each host with such a driver. A check that always fails hides a real failure.

**Decision.** In a GPU worker the check accepts one more socket: a listening Unix
seqpacket socket whose name is exactly the driver's, with the worker's own pid
at the end. It compares the fields of the socket's row in `/proc/net/unix`, not
the printed description, because a name can hold any bytes. Both spellings of the
last NUL count (`@` on Linux, the byte itself under gVisor). A second such socket,
one in a CPU worker, or an inode with two rows (a newline in a name can forge a
row) fails, as does every other socket. The kernel must also name the socket
`UNIX` (`system.sockprotoname`; gVisor has no such name): another process of the
network namespace could forge the one row of, say, a TCP socket. The two sockets reflopd passes on are now
known by their fd: before, any two sockets passed.

The listener gives a Guest nothing. With user namespaces it is in the worker's own
empty network namespace. Without them, seccomp denies `connect` to every worker,
and Landlock scopes abstract sockets from ABI 6.

**Alternatives.** Keep failing and document the driver versions: Owners learn to
ignore the check. Accept every `@cuda-` name or every listener: more than the
driver needs. Close the socket after CUDA starts: the driver owns the fd and may
use it. Install seccomp before `cuInit`: the driver needs calls the filter
denies.

**Consequences.** The check is now called `only the expected sockets are open`. If
a driver changes the name, the check fails again until reflopd knows the new one.
Verified on an RTX 5070 with driver 595.71.05. Tests:
`TestExtraSocketsAcceptsOnlyTheDriversListener`,
`TestExtraSocketsAcceptsOneDriverListener`, `TestDriverListenerAsLinuxPrintsIt`,
`TestForgedRowDoesNotExcuseATCPSocket`.

## ADR-205: libreflop lifts the guard fence with an explicit call

**Context.** After a failed `reflop.guard` a session answers every execute and
fetch with ERROR_GUARD_FENCED until its client sends `ClearGuardFence` (ADR-124).
The Python client does that itself when it falls back to eager execution.
libreflop had no way to send it, so one failed guard cost the session and every
tensor in it (GH#395).

**Decision.** `reflop_clear_guard(session)`, in C++ `Session::clear_guard()`.

- The caller asks for it. libreflop cannot do it on its own: a program that sent
  more work before it saw the failure would then run that work on tensors the
  failed graph never made.
- It waits its turn behind the calls before it, and it lifts the fence for every
  thread that uses the session, because the fence belongs to the session.
- Without a failed guard it does nothing.
- It has no time limit, like execute. A timeout closes the session, and keeping
  the session's tensors is what the call is for. `reflop_close` from another thread
  still ends the wait.

**Alternatives.** Clear the fence inside the next `reflop_execute`: it hides the
failure from the other threads. Give the guard's error its own return code as
well: useful, but the code in the message already tells it apart, and the
function's return values would change.

**Consequences.** No protocol or server change. An older `reflopd` answers the
call too: the Python client has sent the same message since 0.8.0. Tests:
`TestClearGuardLiftsTheFence`, `clib/tests/guard.cpp` (run by
`make -C clib check`, now also in CI against a real `reflopd`).

## ADR-206: V5 counts the buffers of CPU convolutions and the keys of an attention backward

**Context.** Two of V5's estimates were too low, so a Guest could pass a quota
the Owner had set.

- Attention backwards take `grad_out` before the query. The FLOP rule read the
  first two tensors as query and key, so it charged target x target. A backward
  with one query and 4,096 keys was charged 512 FLOPs for about 2.6 million.
  Only `reflop.sdpa_backward` was right.
- Convolutions on the CPU were charged nothing beyond their output. oneDNN keeps
  reordered copies, which came to twice the estimate at most in ordinary shapes.
  PyTorch's own kernels, used for float64 and, on many CPUs, for float16 and
  bfloat16, unfold the input: a copy of the whole window for every position, 49
  times the input for a 7x7 kernel.

**Decision.**

- Every attention op is charged by query length x key length, with the value's
  width counted on its own. A backward costs 2.5 forwards, `reflop.sdpa_backward`
  still 3. `cummax` and `cummin` are charged 3 per element instead of 1.
- V5 asks PyTorch which backend a CPU convolution takes
  (`torch._C._select_conv_backend`, on tensors of one element expanded to the
  shapes) and charges what that kernel was measured to hold. For oneDNN: input,
  weight and output with channels rounded up to 16, with a second copy of the
  input for gradients. For the others: the unfolded input, for one sample or the
  whole batch as the kernel does it, a buffer per thread for gradients, and
  float32 sums for half precision.
- Buffers a kernel frees before it takes the next ones are counted together: one
  gradient's and the other's, one group's and the next one's. In a process that
  has run for a while, malloc serves large blocks from its heap and does not give
  them back. CI showed it (232 MiB held, 160 needed at once), and a worker is
  such a process.
- oneDNN also unfolds, one sample per thread, for shapes its block kernels do not
  take: many groups, large kernels, some dilations, or an old CPU. Which ones
  depends on the CPU, so the rule reads `torch.backends.cpu.get_cpu_capability`.
- Both functions only answer a question, so they join `ALLOWED` in
  `check_worker.py` (ADR-199).
- The resize rule (ADR-199) charges a uint8 image four channels only where the
  kernel unpacks to four: with AVX2 and on ARM. Without AVX2, one channel was
  charged four times what it takes.

**Alternatives.** Always charge the unfolded input: 9 times the input for the 3x3
convolutions everyone uses. Copy oneDNN's selection code: it changes with each
release. Run one convolution at registration and measure it: V5 answers before
anything is allocated.

**Consequences.** The rule is an estimate. On 4,904 random shapes with one
thread, half of them with a malloc that gives nothing back, 7 used more than
their charge plus 6 MiB, by 20 MiB at most. That was one CPU (Zen 5); which
kernel runs depends on the CPU, most of all for float16 and bfloat16, and CI's
machines corrected the rule three times. It errs high: an ordinary float32
convolution is charged two to three times what it holds beyond its output, and
one with few channels more, since oneDNN rounds them up to 16 only sometimes. A
CPU graph near a device-memory quota can be refused where it ran. FLOPs in
`reflopd usage` rise for attention backwards on the CPU. CUDA memory estimates
do not change. Tests: `test_host_temporaries.py`, `test_flop_estimate.py`.
