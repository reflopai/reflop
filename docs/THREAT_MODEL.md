# reFLOP threat model

reFLOP lets people the Owner does not fully trust (Guests) use the Owner's GPU.
This document states what it defends, against whom, how each defense is
enforced, how it is tested, and what remains possible. It expands
[PLAN.md §2–§3](PLAN.md#2-threat-model).

## Actors and trust

| Actor | Trust | Notes |
|---|---|---|
| Owner | trusted | owns the GPU machine, runs `reflopd` |
| `reflopd` and `reflop-worker` | trusted code, assumed to have bugs | defense in depth around both |
| Guest (client) | **untrusted** | may be malicious, careless or compromised; may skip the reFLOP client and write raw protocol messages |
| Network | untrusted | eavesdropping, tampering, replay, impersonation |
| Server machine | compromise considered unlikely | the client defends itself anyway |
| Other local accounts on the Owner's machine | untrusted | reflopd refuses a directory of its own that another account owns, and the control and SSH bridge sockets are checked with SO_PEERCRED on both ends (ADR-107) |

## Assets

| Asset | Threats |
|---|---|
| Owner's files, processes, account and OS | code execution, file read/write, privilege escalation, persistence |
| Machine availability (disk, host RAM, process table) | disk fill, RAM exhaustion, fork bombs |
| GPU time for the Owner | a Guest monopolizing the GPU |
| Guest-to-Guest isolation | one Guest reading or changing another's tensors or datasets |
| Guest data at rest (snapshots, checkpoints) | another identity reading it; a session revived after the Owner ended it |
| The Owner's disk endurance | checkpoints writing the Guest's state over and over (ADR-029) |
| Guest machines | a malicious or impersonated server attacking the client |
| The connection | MITM, replay, impersonation |

## Attack surface

A Guest can influence the server only through:

1. the handshake (Hello, Pair, Authenticate),
2. protobuf requests (register graph, execute, upload, fetch, free, datasets, snapshots,
   checkpoints, session recovery, native baselines, clearing a guard fence, the
   session worker's RNG state, allocator resets, timing events, memory
   fraction and caching switch, cuBLAS workspace sizes, cuDNN benchmark
   limit, TunableOp settings and the TunableOp results its workers signed,
   and, only with the Owner's allowance for the identity, whole-GPU memory,
   GPU telemetry, a sleep kernel and turning TunableOp on),
3. raw tensor bytes with an explicit dtype and shape,
4. TensorPack uploads (safetensors shards and a JSON manifest).

There is no request that carries code, a file path, a shell command, a package,
a kernel, or a pickled object. Anything else reaching the server is a defect.

Under `reflop run`, PyTorch checkpoint loading runs on the Guest. A load
with a CUDA destination deserializes on the Guest CPU, then sends the dense
tensors through the existing tensor upload protocol, as a later model or
tensor transfer does (ADR-156). The Owner receives tensor data, never the
checkpoint file or its pickled objects.
`torch.compile` under `reflop run` traces and compiles on the Guest only. A
graph that holds reFLOP tensors runs through the ordinary client dispatch,
so the Owner receives the same opset graphs as for uncompiled code and
never compiled code (ADR-164). The shim rejects unsupported CUDA resource
requests at the Guest's Python entry points. The Owner enforces isolation
by accepting only validated opset graphs and tensor data.

## Invariants and how they hold

| ID | Invariant | Enforcement | Verified by |
|---|---|---|---|
| I1 | the server never runs client-supplied bytes as code | the worker has no code path that loads code; the op table refers to PyTorch kernels by literal name in generated source | `tests/security/static/check_worker.py` (CI) lets a worker file import only listed modules and name only listed members and builtins, and keeps modules out of variables, containers and arguments; `eval`, the pickle family, `torch.load`, `torch.compile`, process creation, new sockets and dynamic attribute access are refused because nobody listed them, under any name (ADR-199). It does not see what a listed function does with its arguments: the sandbox (I5) holds there. `test_check_worker.py` holds a case for each evasion |
| I2 | dispatch is integer id → static table | `ops_generated.py` is generated from `opset.yaml`, and the frame checks (`wire_generated.py`) from the protobuf schema; no `getattr` with a runtime name | the same static check |
| I3 | full validation before any device allocation | V1 strict decode, V2 structure (DAG order, whitelist, capability, arity), V3 schema (types, enums, dim ranges, sizes with checked arithmetic), V4 meta inference, V5 peak memory vs device size and quotas; a node with a scalar graph input repeats its value checks at E2, before any kernel (ADR-095) | the corpus tests in `tests/security/corpus` (about 8,300 with their parameters), the meta/kernel parity test (about 97,000 calls over 570 ops on CPU and 99,000 over 576 on CUDA, ADR-042/043/049), the structure-aware graph fuzzer (5,000 cases per CI run, 200,000 nightly, ADR-044) and the request-sequence fuzzer (400 per CI run, 10,000 nightly, ADR-049); both fuzzers and the parity test also run on CUDA on an Owner machine, there also in sessions with cuDNN benchmarking, TunableOp, a memory fraction and other tuning on (ADR-199). Integer arguments and values reach the ends of their types, sizes include 0 in any position |
| I4 | data-dependent indices are bounds-checked before the kernel | per-op validators (`validators.py`) run before each IDX op, on every device, including `linalg_lu_solve`'s pivots, which only PyTorch's CPU kernel checks (ADR-178); value ranges of integer server tensors, which are never changed in place (buffer donation writes floating-point tensors only, ADR-120), are proven on the host where possible, otherwise measured on the device; a stored range stays true only while no kernel writes outside its outputs, so every op that takes an integer tensor has a runtime validator or a reviewed reason why its integers are not positions (`REVIEWED`, ADR-178); a range is exact bounds or, to keep a sentinel such as `ignore_index` apart, a minimum plus bounds for every other value (ADR-125), and it carries through pads with an integer value and adds of a Python int only where nothing can wrap; a CUDA graph's cut group gets the ranges of the integer tensors it reads set again from the current execute, or cleared, before it runs (ADR-125); an index argument that a kernel reads as if it were contiguous is passed as a contiguous copy, so the kernel reads the values that were checked (`execute.CONTIGUOUS`, ADR-095); `histc` computes its bin from the value, so the worker bins float16 and bfloat16 in float32 and refuses a range or bin count it cannot bin exactly in the arithmetic used, and CUDA `bincount` past 2^31 bins, whose kernel overflows its bin arithmetic, counts with `scatter_add_` instead (ADR-135) | an out-of-bounds case (−1, size, INT64_MAX, INT64_MIN) per IDX op in the corpus; every parity seed's integer tensors set to out-of-range values on CPU and CUDA, and the review of integer inputs (`test_integer_ranges.py`); pivots out of `[1, n]` for both CUDA paths (`test_lu_solve_pivots.py`); sentinel rules (`ignore_index`, `padding_idx`); sentinel, pad and shift ranges and a stale range in a graph replay (`test_executor_plans.py`, `test_cuda_graphs.py`); `test_integer_tensors_are_never_written` (`test_donation.py`); `test_strided_inputs.py` and `test_contiguous_reads.py` for arguments read as contiguous; `test_histc_bincount.py` |
| I5 | one sandboxed worker per (identity, session), no network | Landlock applied by `reflopd __sandbox-exec` before `exec`; seccomp allowlist installed after warm-up on all threads; user+network namespaces when allowed; cgroup per worker | 37 probes (40 where the runner has `/dev/net/tun`, `/dev/fuse` and `XDG_RUNTIME_DIR`) inside Guest workers that reflopd's own `spawnWorker` starts, and 3 more on a host with a GPU (`server/worker/testprobes/`, run by `.github/workflows/isolation.yml` for every PR that touches reflopd or the worker; see `tests/security/isolation/README.md`). Each probe also runs with no sandbox and must succeed there, so none passes for another reason. `TestWorkerSeccompFilter` |
| I6 | client formats are data only | strict protobuf (unknown fields and enum values rejected), raw bytes with checked sizes, our own safetensors parsers in Go and Python, schema-checked JSON manifests | corpus decode and data cases; Go fuzzing of framing, decoded sizes, the handshake, held requests, safetensors, manifests and `PackBegin`, the last four against a model or invariants of what must be refused (ADR-199); the worker's request-sequence fuzzer, which damages uploads, dataset shards, manifests, snapshots and checkpoints (ADR-049) |
| I7 | no shell, no OS accounts per Guest, no Guest-chosen paths | daemon mode has no shell at all; SSH mode uses `restrict,command=…`; storage paths are content hashes under reflopd's directories | `reflopd doctor` scan of `authorized_keys`; manifest path-traversal cases |
| I8 | handles and datasets are per identity | a worker serves one session, so other sessions' handles do not exist in it; datasets live under the identity's id and are opened by reflopd, which passes file descriptors | cross-session and cross-identity tests (corpus, store tests) |
| I9 | the client deserializes no executable formats, writes nowhere the server chooses, strips control sequences | protobuf and raw bytes only; checkpoints are safetensors; `sanitize()` on every server string, which also puts it on one line (ADR-193); TunableOp result files get only records TunableOp itself could have written; `reflop init` writes a new file and renames it, never through a link (ADR-192) | `test_client_traffic.py`: a whole client run against a server that answers with path-like names writes only in the Guest's own directories and unpickles nothing, and no client module can unpickle or evaluate; `test_client_protection.py`, `test_client_data_paths.py`, `test_client_reply_bounds.py` |
| I10 | `opset.yaml` is the single source of truth | `codegen/gen.py` generates the worker table, the client mapping, the Go table and `docs/OPSET.md` (and, from the protobuf schema, the worker's frame checks) | `gen.py --check` in CI |
| I11 | fail closed | unknown fields, ops, dtypes, versions, devices, attributes and enum values are rejected; every frame is checked by a function generated per message type, which refuses a type it has no check for (ADR-117); `chunk`, `split.Tensor` and `unbind(_copy)`, whose output count follows from their arguments, return at most `max_list_length` tensors, counted before the meta kernel builds them (an op with list arguments is bounded through each list's length, V3); a graph's nodes return at most twice `max_nodes` tensors, counted as V4 goes; V4 computes on a node whose tensor arguments are all literal numbers only after the kernel's runtime checks (ADR-191) | corpus decode, structure and schema cases; `test_wire_checks.py`, which holds the generated checks to a plain walk of every set field on random message trees with unknown fields and undeclared enum values planted at random depths; the graph fuzzer, which also requires every error to be structured |
| I12 | the client sends no environment, paths, hostnames, secrets or source | the encoder serializes only graphs, tensors and protocol fields; `reflop data push` reads only the pack's `manifest.json` and its `shard-NNNNN.safetensors` files, each a regular file and not a symbolic link, and refuses a request for anything else (ADR-192) | `test_client_traffic.py` records every byte a client sends, over TLS and over ssh, while it pairs, trains, saves, resumes, pushes a dataset, runs a script under `reflop run` and unpairs, and lists every text field a client message has; it also meets a server whose key is not the pinned one, which is sent nothing (libreflop: `TestAServerWithAnotherKeyIsSentNothing`). `test_client_data_paths.py`, `test_ssh_isolation.py` |
| I13 | no uninitialized memory | `empty*` and `new_empty*` outputs are zero-filled; the `log_alpha` entries `_ctc_loss` leaves unwritten are set to `-inf` (ADR-049); kernels that leave part of an output unwritten for some inputs get only inputs they write in full: `binary_cross_entropy`'s target must broadcast to `self`, and the CPU flash attention forward gets contiguous inputs (ADR-179) | UNINIT cases in the corpus, which dirty the allocator first; `test_ctc_log_alpha_unwritten`; `test_kernel_input_shapes.py`; the parity test compares CPU flash attention values |

## Sandbox layers

| Layer | Level 0 (rootless) | Level 1 (`install --system`) |
|---|---|---|
| Account | the Owner | system user `reflop` (no shell, no home of its own) |
| no_new_privs | yes | yes |
| Landlock | worker: read-only runtime, system libraries and device topology; read-write only its scratch directory and its own `/proc/<pid>`; device nodes of its GPU; TCP (and UDP on newer kernels) denied; abstract Unix sockets and signals scoped (ABI ≥ 6) | same |
| seccomp | worker allowlist: no `execve`, no process creation, no new sockets of any family, no `connect`/`bind`, no `ptrace`, mount, namespaces, eBPF, perf, keyrings, `userfaultfd`, `io_uring`; signals, resource limits and CPU affinity only for itself; `fcntl` only by an allowlist of commands (no SIGIO owner or signal, no leases), `ioctl` without socket, wireless or inode-flag commands, `fallocate` in mode 0 only; no changes to file mode, times or inode flags. Fails closed: if the filter cannot be built, sent or installed, the worker never starts | same |
| Namespaces | user + empty network namespace when unprivileged ones are allowed | same |
| cgroup | per-worker leaf under a delegated scope: `pids.max`, OOM kills the whole worker, a shared `memory.max` that tracks the host-RAM floor, and a per-worker `memory.max` (its use plus 7/8 of the free headroom, lifted while suspended), so the worker that grows is the one killed (ADR-035) | delegated from the system unit |
| reflopd itself | Landlock (system read-only, its own directories read-write, TCP bind only on its ports) and a seccomp denylist, applied by re-exec; a failure after part of it applied stops reflopd (ADR-107); its own cgroup's `memory.max` is host RAM less the floor, so reflopd alone never takes the floor, and what it holds per request stays near the request's bytes (ADR-181) | plus systemd hardening |
| Environment | an explicit allowlist (no Owner variables) | same |

Two details found on real hardware shaped the policy (ADR-004): the CUDA driver
writes `/proc/self/task/<tid>/comm` during initialization, so a worker may write
its own `/proc/<pid>`; and Landlock rules apply to inodes, so workers are
started through `/proc/self/exe`, which keeps working after the binary on disk
is replaced.

Landlock does not mediate file metadata: on its own it would let a worker
`chmod` or `utime` any file the Owner's account owns, including files it may
only read. The seccomp filter therefore denies every chmod and utime call
(ADR-081), and every ioctl that sets inode flags or extended attributes
(ADR-185). Calls that take a pid (`prlimit64`, `sched_setaffinity`) are
limited to the worker itself, because without a PID namespace other pids
are reflopd, other Guests' workers and the Owner's processes. The same
holds for the ways to name a process for SIGIO (`fcntl` `F_SETOWN`,
`F_SETOWN_EX`, `F_SETSIG`; `ioctl` `FIOSETOWN`, `SIOCSPGRP`): the filter
refuses them, because Landlock scopes signals only from ABI 6 (kernel
6.12). On older kernels `reflopd doctor` warns that seccomp is the only
layer for signals. File leases, which need only ownership of a file, are
refused too: a worker could otherwise hold up other workers' opens of the
shared runtime (ADR-185).

If Landlock or seccomp is unavailable, reflopd refuses Guest sessions unless
the Owner passes `--accept-weak-isolation` (ADR-082). The flag waives only
the layers the kernel lacks: every layer the kernel has is required for every
worker, and a worker whose layer fails to apply does not start (ADR-186).
`reflopd doctor` and `reflopd status` show the mode, also when the flag sits
in a service unit. reflopd does not serve as root outside Level 1: its
workers would run as uid 0 in their user namespace (ADR-186). One layer does not
cover for the other: without Landlock a worker can read and write every
file the Owner's account can, and without seccomp it can exec, fork and
open sockets. Without Landlock and without user namespaces, a worker can
also use the CUDA driver's checkpoint API on any CUDA process of the
Owner's account: lock it, which stops its GPU work, or move its GPU memory
to host memory (ADR-096). gVisor-based hosts (Modal, GKE Sandbox) have
neither Landlock nor a seccomp check reflopd accepts, so they run only in
this weak mode, and `reflopd selftest --security` fails there. It checks a live
worker from the outside: no_new_privs, seccomp, no capabilities, the
environment, its open sockets (naming each one a worker should not hold,
ADR-150), a Landlock domain (failing on a kernel without Landlock), and its
own user, network namespaces and cgroup when reflopd gives it them. In a GPU
worker it accepts one socket reflopd did not open: the listener the CUDA driver
opens before the seccomp filter is installed. No other worker can connect to it,
unless user namespaces, seccomp and Landlock's scoping (ABI 6) are all missing
(ADR-204).

## Repository automation

External pull requests can supply text and file paths to the
[repository bot](REPOSITORY_BOT.md). The privileged workflow runs code
and policy from `main` and reads those inputs through the GitHub API.
The credentialed Python step imports the standard library and the code-owned
bot package directly.
It uses a repository-scoped App token for issue and PR operations and
checks live repository permissions before accepting maintainer commands.
Only the draft-conversion job receives a GitHub job token with contents
write access. This job runs inline commands without a checkout or the
App key. Code owner approval for sensitive paths is enforced only while the
branch ruleset requires it; the ruleset is a repository setting, not a file here.
PR builds run in the separate CI workflow. The bot checks GitHub's CI start
event and the current PR head before it applies the CodeRabbit review label.

## Network and identity

- Daemon mode: TLS 1.3. The client pins the SHA-256 of the server's
  SubjectPublicKeyInfo, learned from the invite, and checks it before sending a
  byte, then again inside the protocol.
- Client authentication: Ed25519 over `"reflop-auth-v1\0" ‖ server nonce ‖
  server key fingerprint ‖ public key`. The nonce prevents replay; the
  fingerprint prevents relaying a signature to another server.
- Pairing: an HMAC with the invite's one-time secret over the same binding,
  plus a signature by the new key. An invite is consumed by its first use,
  successful or not. That is saved to disk before the request is checked; if it
  cannot be saved, the attempt is refused unchecked.
- An invite code for TLS is a bearer secret: whoever redeems it first becomes
  that Guest. It is valid until it is used or expires (24 hours by default). An
  SSH invite holds no secret, is valid for 365 days, and is of use only with
  the key the Owner registered.
- GPU invitations bind the redeemed identity to the Owner's stored GPU UUID.
  The daemon checks that scope when opening or resuming a session. Each GPU
  pairing has its own identity and storage namespace. The optional remote CPU
  belongs to that same pairing. Existing host-wide identities retain their
  prior access. A GPU UUID identifies a card and the pinned daemon key
  authenticates the endpoint.
- Pairing aliases live on the Guest. `reflop status` checks the pinned
  daemon key and authenticates the saved identity before reporting the
  advertised device as online. The check opens no compute session (ADR-048).
- Unpair (ADR-025): accepted only after authentication, and it revokes only
  the connection's own identity. A Guest can give up its own access, never
  another's, and it deletes no data; deletion is the Owner's `reflopd
  unpair`. Before authentication it is refused like any other request.
- Before authentication: frames are capped at 64 KiB, and buffers grow only
  as bytes arrive. Only Hello, Pair and Authenticate are decoded; any other
  request is refused unread. Every connection counts against
  `max_connections` from the moment it is accepted. Connections that have not
  authenticated hold at most half of `max_connections`; when they do, the one
  that has handshaken longest is closed to make room for a new one, so peers
  that never finish a handshake cannot keep a Guest from starting one. One
  source (an IPv4 address or an IPv6 /64) holds at most 16 of them. Audit records for failed
  handshakes are rate-limited per source and in total, and the per-source
  table is bounded (ADR-182).
- After authentication: one Guest holds at most
  `max_connections_per_identity` (32) connections, so while that is below
  `max_connections` (256) no Guest can take every slot. A connection that has
  just paired may authenticate even at the limit, so its pairing completes. A connection with no session and no event subscription is closed after
  5 minutes without a request. Public keys of small order, which anyone can
  sign for, are refused at pairing, `reflopd invite --via ssh --key` and authentication
  (ADR-182).
- Decoding (ADR-181): graphs, executes, uploads, fetches, frees, reseeds and
  fence clears are forwarded to the worker as the Guest encoded them, and the
  worker decodes and checks them in its own cgroup. reflopd decodes any other
  request only after a walk of its encoding shows that the decoded form stays
  within 4 × its bytes plus 1 MiB. Once a frame has started, its bytes must
  keep arriving: a connection that stops inside a frame for 30 s is closed.
- SSH mode: `restrict` and a forced command, with the reflopd path and
  `REFLOP_HOME` shell-quoted; inside the pipe the same signature check runs,
  and the key must belong to the identity in the forced command.
  `SSH_ORIGINAL_COMMAND` is ignored except for the one value the client sends.
  The invite carries sshd's host keys. The client writes them to a known_hosts
  file of its own under a `HostKeyAlias` tied to the server's reFLOP key and
  runs ssh with `StrictHostKeyChecking=yes` and without a configuration file
  (`-F none`), so neither the user's known_hosts nor their ssh_config can
  vouch for another host. From the configuration it takes only what reaches
  the host: address, port, user, jump host or ProxyCommand, timeouts and
  ciphers. The Guest's other keys, agent, `SendEnv` and shared connections
  stay out (ADR-195). Guests paired before 0.1.6
  have no recorded keys and rely on their own known_hosts, still strictly.
  ssh's stderr, which also carries reflopd's stderr from the server, is
  untrusted: the client keeps only its last 8 lines of 300 bytes, sanitizes
  them, and shows them in connection errors without parsing them (ADR-026).
- A key registered with `invite --via ssh` is refused on the TLS listener, so
  what the Owner's sshd sets for it (`from=`, `Match`, a removed line) cannot
  be passed by. sshd hands the variables its `AcceptEnv` names to the Owner's
  shell before the forced command starts, and nothing in the command can undo
  that: `reflopd invite --via ssh` and `reflopd doctor` ask sshd and warn when
  it takes more than language and color settings (ADR-195).
- Errors for a Guest name none of the Owner's directories: reflopd replaces its
  own and the home directory (`<state>`, `~`). A peer that has not passed an
  invite's check is told only that the invite was refused or that the server
  cannot pair now, and SSH pipe mode without a daemon only that reflopd is not
  running. The log has the details (ADR-196).
- Revocation takes effect on the next request: keys are dropped and sessions killed.
  A session still being opened or resumed when the identity is revoked is
  ended too: reflopd registers a session only while its identity is active,
  and a connection closed meanwhile takes no session (ADR-141).

## Safety rails

Rails protect the machine, not fairness, and are always on: disk free floor
max(10%, 20 GiB) (uploads and snapshots that would cross it are refused; the
audit log keeps records of at most 16 KiB; a Guest's records come from a
bucket of 2000 refilled at 200 a second, apart from session opens and ends,
executes, disconnects, checkpoints and the Owner's and rails' records; under
the floor only the Owner's and rails' records, kills, the watchdog's,
session ends and evictions, pairing and allowance changes, pause and resume,
and records with no Guest identity are written; `audit_dropped` counts the
rest, ADR-187;
while the scratch filesystem is under it, a session whose worker's scratch
holds more than 1 GiB or 100,000 files ends, checked twice a second,
ADR-185), host RAM floor 4 GiB, 4096 processes/threads per worker,
protocol sanity limits, and a peak-memory estimate against the GPU's total
memory. The estimate keeps a view's base alive as long as the view, and
counts the copy a non-contiguous view output needs when it is returned or
fetched (ADR-044). A view by schema that copies an input it cannot view
(`reshape`, `flatten` or `contiguous` of a transpose) is counted as a new
output (ADR-140). It also counts the contiguous copy a kernel makes of a
non-contiguous input, at the input's full size, so an expanded one-element
tensor is charged as the copy `mm` or `convolution` makes of it, and the
buffers the CUDA `cdist` and `pdist` backwards fill, and on CUDA what the
math libraries take besides the outputs: cuBLAS's 32 MiB workspace per
matrix multiply and cuSOLVER's linalg workspaces (ADR-113), and the
temporaries measured for broadcast `index_put` and losses with a reduction,
the sort-based kernels, the counting natives, integer `cumsum`,
`masked_scatter`, `embedding_renorm` and its backward, `scatter_reduce`'s
mean, FFTs of awkward lengths and TunableOp's rotating copies (ADR-189). On
the CPU it counts what convolutions hold: oneDNN's reordered copies, and the
unfolded input of the other kernels, one copy per element of the window
(ADR-206).
The executor frees an unused output before the next kernel, as V5 counts
it, and the runtime checks reduce without full-size temporaries. The graph
fuzzer checks that no execute holds more; on CUDA it also reads the
allocator's peak, which counts what a kernel allocates inside (ADR-112).
cuDNN's convolution workspaces are not counted, since only cuDNN knows their
size. With the Guest's `cudnn_benchmark` on, the search a convolution's first
run makes is held to twice the convolution's tensors plus 512 MiB; one that
cannot run in that gets four times as much, and then what the GPU has
(ADR-203). No setting turns a rail off: the minimums are 1% and 1 GiB of disk,
512 MiB of RAM and 64 processes, going below the defaults needs `--force`,
and every protocol limit has a range that excludes 0. If host memory cannot
be read, worker memory is frozen and no new worker starts.

While the Owner has paused execution, reflopd holds each session's requests
until resume. A session can hold at most 4096 requests and twice
`max_frame_bytes`, and all sessions together at most 1 GiB; past that a
request is answered with `ERROR_PAUSED` instead of queued, so a Guest that
keeps sending during a pause cannot grow reflopd until its cgroup OOM-kills
it (#15). Held requests are counted by the memory they hold: a forwarded
body by its bytes, a decoded one by its estimated decoded size (ADR-181).

A connection's dataset requests are stored by a goroutine of their own
behind a queue of 2 (ADR-131). A chunk longer than the store's chunk size
is refused before it is queued, so a connection holds at most three chunks
plus the frame being read, and a full queue stops the read loop. The
identity is checked again before each queued request runs.

Quotas (device memory, sessions, wall clock per execute, FLOPs per execute,
storage, upload bandwidth) are optional and off by default. The upload
bandwidth quota counts every frame an authenticated Guest sends, on all of
the identity's connections (ADR-054). 0 is rejected as
a quota value, because an unset quota means no limit; `unlimited` removes one.
The storage quota counts uploads still in progress (their files included,
at most 16 at once), and uploads with no progress for 7 days are deleted.
Snapshots and checkpoints count against it too, and so do their writes in
progress, and both halves count each other: the worker announces a write's
exact size before writing, and reflopd reserves it against the disk rail and
the quota or refuses it (ADR-028, ADR-188). The worker writes through a pipe,
never into the file: reflopd copies exactly the announced bytes and closes
it, so nothing more reaches the disk (ADR-188). One shard content has one
size, and a stored one is checked against it. Snapshots and checkpoints
written to disk share one budget per identity: about one full state of the
session's device every 5 minutes, two at once (ADR-188). A RAM checkpoint
reflopd writes out for recovery is charged but never refused, so it may
reach the disk before that; its quota check counts the store's bytes on
disk, not uploads' declared sizes, so an upload cannot cost it.
The FLOP quota counts V5's estimate. It charges each op at least the
largest tensor it reads, at its expanded size, or what it writes, and more
for ops that do more work. `matrix_exp` is charged for the largest norm its
dtype can hold, since its cost depends on the values (ADR-084); a matrix
whose 1-norm is not finite in its dtype is refused at E2, since the CUDA
kernel's squaring loop has no end for it (ADR-191). An attention backward is
charged for every query against every key (ADR-206).

Checkpoints are off unless the Owner turns them on, and then at most one per
session per interval: on disk never more often than every 5 minutes, also
across the identity's sessions (two sessions that start a checkpoint at the
same moment can both pass; the disk-write budget bounds their bytes)
(ADR-029, ADR-188), in RAM never more often than
every 30 seconds (ADR-061). A RAM checkpoint that cannot be made does not go
to disk before that interval.

## Client protection

| Threat | Mitigation |
|---|---|
| server impersonation, MITM | pinned key; a mismatch is a hard failure |
| unintended transfer to another paired Owner | implicit CPU placement uses the selected session's pinned server key and authenticated Guest identity (ADR-038). Explicit device indexes are checked before session selection (ADR-046), except that `reflop:0` inside a backward means the session of that part of the graph (ADR-053, ADR-197). With several sessions open, `reflop:0` without a session raises, as any other index does. A device without an index (`torch.zeros(..., device="reflop")`) still means the session opened last when none is device 0: with two Owners, name the device, or pass what `reflop.device()` returned. Library code that groups tensors by device keeps each in its own session. A gradient that comes back from the client goes to the session its tensor was copied from (ADR-197). With device 0 open, `.to("reflop")` on a CPU tensor means `reflop:0`, not the session opened last: PyTorch passes both the same way. |
| deserialization attacks | protobuf and raw tensor bytes only; safetensors for checkpoints |
| size bombs | a frame cap the server cannot raise past 1 GiB; every fetch chunk is checked against the size its metadata declares, and a response is capped at 16 GiB, and a chunk smaller than 4 KiB is accepted only as a tensor's last, so the number of frames kept follows the bytes sent; a frame over 8 MiB is allocated as its bytes arrive; one profile cycle holds at most 200,000 kernels and a memory snapshot 1,000,000 events and as many blocks (ADR-193); libreflop keeps one frame of an answer that is not a fetch (ADR-194); a dataset listing is checked like other tensor metadata, and a shuffled epoch whose indices would take more than a quarter of the Guest's memory is refused (ADR-192) |
| a server that stalls | the time from the connection to the end of the handshake is limited: 60 s over TLS, 180 s over ssh, whose ProxyCommand may ask the user to log in (ADR-193). After it, a request waits as long as the server's work takes |
| a reply that ends the host program | libreflop returns an error for a panic of its own instead of ending the C or C++ program it is part of, and checks that a fetched tensor has its handle's dtype and shape (ADR-194) |
| path injection | the client never builds a path from a server's text. A checkpoint's number names a file in the `reflop.resume` directory (`cut-N.safetensors`); it is an integer, and later copies are deleted only once the copy with the server's number was found and read (ADR-193) |
| files from other people | in a TensorPack or a checkout somebody else made, the client follows no symbolic link: `reflop data push` refuses a linked manifest or shard and a manifest that names any other file, `reflop init` refuses to replace a `.reflop.toml` that is a link, and `auto` placement reads one only if it is a regular file of at most 64 KiB (ADR-192). A hard link is not detected, and the content of a pack is not checked: a push sends the shards the pack has |
| terminal injection | ANSI, OSC, C0/C1 and bidi controls removed from every server string, and newlines replaced, so its text cannot pass for a line of the client's own. How to update is said by the client; the server's words on it are quoted. An invite's addresses are plain text without spaces (ADR-193) |
| server-initiated actions | events are fixed-schema and only printed |
| information leaks | no environment, paths, hostnames, source or telemetry are sent. Over ssh the server also sees what any ssh client shows: its version string, the address and the login name in the target (ADR-195) |
| key theft | macOS Keychain (written through stdin, never a command line), or a 0600 file the client refuses to use if others can read it. SSH mode always uses the file |
| tampered releases | trust root of `curl … \| sh`: the web host that serves `install.sh` (reflop.ai, or GitHub), since the script is fetched without a check and carries the release key. The signed release also holds `install.sh`, and the README shows how to check it with `ssh-keygen` before running it. From there on: `checksums.txt` carries an OpenSSH signature made with an offline key that never touches GitHub; `install.sh`, `reflopd update` and `reflop update` refuse a release without a valid one. Before signing, `sign-release.sh` rebuilds every asset from the tag on the maintainer's machine, the reflopd archives included, and signs only if CI's assets are the same bytes, so a compromised CI runner, action or build tool cannot get a tampered file signed; CI pins every action to a commit, GoReleaser to a version and the Python build tools to hashes, and the release job restores no cache (ADR-083, ADR-180). `reflopd update` reads an archive only in the layout the release build writes, which uses none of the headers tar readers disagree on, and `--force` never installs a release older than the running one; only `--version` downgrades (ADR-180). The client on PyPI is uploaded from the published release by `pypi.yml`, which checks out the release's tag (`refs/tags/`, never a branch of the same name), then checks that signature and each file's SHA-256 (ADR-021, ADR-180). During a key rotation `RELEASE_SIGNERS` lists both keys, and `install.sh`, `sign-release.sh` and `pypi.yml` read it the same way (ADR-110). Downloads by `install.sh` (with curl or Wget2), `reflopd update`, `reflop update` and runtime installs refuse a redirect to plain http; the signature and checksums do not depend on that |

## Residual risks

| Risk | Status |
|---|---|
| Bugs in whitelisted PyTorch, CUDA or driver code | reachable by design. Validation and bounds checks narrow the inputs; the sandbox limits what a successful exploit gains. Cannot be reduced to zero |
| Meta kernels disagreeing with real kernels | V4 refuses what the session's device kernel would refuse (`prechecks.py`) and gives each output the shape and dtype that kernel returns (`outmeta.py`, ADR-049); the parity test fails on any difference it finds. At run time, outputs that later operators consume are still checked against the validated shape and dtype; a mismatch is an error. New outputs' strides are checked too (ADR-088): a different layout is copied into the validated one only where V5 counted the copy, and is an error elsewhere. V4 validates graph inputs as contiguous, so E1 binds a non-contiguous handle that a node reads directly as a contiguous copy, inside the input bytes V5 already counts; a handle read through `as_strided` addresses its own storage and is bound as it is, and one read both ways is refused (ADR-126); a contiguous handle whose size-1 dims have other strides, which kernels read as a memory format, is bound as a view with a new tensor's strides (ADR-165). The fused CUDA attention and cuDNN RNN kernels crashed on inputs a Guest controls and are `BANNED` (ADR-051). `reflop.sdpa(_backward)` calls the flash and efficient attention kernels only with arguments the worker builds or checks: an input passes as it is only if its start address and every stride (size-1 dims included) are multiples of 16 bytes, its last stride is 1, its elements span less than 2**31 and it is contiguous or (B, L, H, E) rows seen as (B, H, L, E), and is otherwise copied into a fresh contiguous tensor (a misaligned one made flash fault and lose the worker's CUDA context, GH#187, ADR-122); no dropout, mask or bias; a positive scale; and an out, logsumexp and Philox state from a forward the worker ran itself, in the same node or earlier in the same execute on the same tensors, never from the Guest; and only inside a static allowlist of shapes and dtypes that V5 sizes per kernel; the Owner can turn it off (`fused_attention`, ADR-071). `reflop.lstm`/`reflop.gru` (ADR-077) run a fixed worker loop over matmuls and the `_thnn_fused_*` cells (the written-out cells without `rnn_fused`) on contiguous copies, with every shape fixed by V4 and at most 2**20 steps; their backwards take the forward's cell states and gate workspace from the Guest, as the cell backwards always did (ADR-067), so a forged value gives wrong gradients only (`rnn_sequence`). `reflop.lstm_stack`/`gru_stack` (ADR-078) run 2-16 such layers in one node with dropout masks the Guest sends (no random numbers in the node); only while the worker captures a CUDA graph do the layers run on side streams, which fork from and join the current stream inside the node. `reflop.lstm_bidir`/`gru_bidir` (ADR-098) run the two directions of one bidirectional layer in one node, each exactly as `reflop.lstm`/`gru` runs it, the reverse one on a side stream only while the worker captures a CUDA graph; V5 counts both directions' workspace at once. CI has no GPU, so its CUDA tests and fuzz run locally on every PyTorch bump |
| Kernels that trust their inputs' shapes | `_ctc_loss_backward` reads `grad`, `neg_log_likelihood` and `log_alpha` without checking them (a short `log_alpha` crashes the CPU kernel). PyTorch has no meta kernel for it; the worker's own checks every input shape exactly before V4 passes (ADR-032). The meta kernels of `select_backward`, `diagonal_backward` and `slice_backward` check nothing, so V4 runs the forward view on `input_sizes` instead (ADR-040). So do those of `select_scatter`, `slice_scatter`, `diagonal_scatter` and `as_strided_scatter`, which V4 runs as clone, view and shape check (ADR-041). The pooling backward ops, `_log_softmax_backward_data`, `_weight_norm_interface` and its backward, the embedding_bag backward ops, `embedding_dense_backward` and `_embedding_bag` read or write out of bounds on inconsistent shapes; V4 requires the shapes autograd passes (ADR-042). So do the cdist/pdist backward, FFT, batch/layer/group norm, grid sampler and fused optimizer ops (the CUDA kernels of the `.tensor_lr` overloads read `lr` as one float32 without checking its size, so an empty `lr` reads past its storage; V4 requires exactly one float32 element and refuses a scalar input there, ADR-127), and CUDA `binary_cross_entropy` gets a runtime value check because its device assert ends the CUDA context (ADR-043), as do `bernoulli`'s probabilities and `normal`'s std (ADR-049). The CPU `_upsample_bilinear2d_aa` reads the input at the start of each output's window, so V4 refuses a call whose last window starts past the input (ADR-199). The CPU `grid_sampler_2d_backward` writes out of bounds on a NaN grid coordinate with border or reflection padding, so on the CPU its grid must be finite there, and under reflection also once scaled to the input size (ADR-137). The CPU 2-d grid sampler kernels index float16 and bfloat16 inputs with an int16 and clip border and reflection coordinates to a rounded `size - 1`, so the worker runs inputs they cannot index in float32, or float64 for float32 (ADR-139). The CPU `smooth_l1_loss` and `huber_loss` kernels and their backwards cast `beta` or `delta` to an integer dtype, and the backward then divides by zero (SIGFPE), so V4 refuses them unless their promoted dtype is floating point (ADR-140). The CPU flash attention kernels (`_scaled_dot_product_flash_attention_for_cpu` and its backward) index every input by the query's batch and heads and the key's sequence, and divide by the head count; their meta kernels check nothing, so V4 requires the exact shapes and dtypes the forward produces, non-empty heads, and non-empty sequences in the forward (`prechecks._cpu_flash`). Their forward also writes each output row as if the query's head dimension were innermost, so the worker passes the forward's query, key and value, and the backward's inputs, as contiguous copies (ADR-179). `_pdist_forward` reads `size(0) * size(1)` elements whatever its later dimensions are, so V4 refuses a later dimension of 0; `test_empty_inputs.py` runs every parity seed with each tensor argument as an empty view inside a patterned storage and fails on a kernel that reads outside it. The CUDA grid samplers under zeros padding index outside the input for a coordinate that unnormalizes to exactly 2^31 in float32, so the worker clamps a float32, float16 or bfloat16 grid's coordinates from above to a value still past the input; the results do not change (ADR-179). The CUDA fused Adam, AdamW and Adagrad kernels read each `state_steps` tensor as one float32, so V4 requires float32 (ADR-179). A differential test runs about 97,000 recorded and mutated calls on CPU and 99,000 on CUDA against PyTorch's kernels (`test_meta_parity.py`, #21). It fails on any crash, value or output shape difference, and on any call V4 accepts and the kernel rejects (I3); `prechecks.py` holds the rules that refuse those calls in V4 (ADR-049). Some kernels also read an argument as if it were contiguous, whatever its strides. Given a view expanded to stride 0 or sliced, they read past its elements and use what follows in memory as values, indices or rows to write: the fused optimizers (`reflop.fused_adam`, `fused_adamw`, `fused_sgd`, `fused_adagrad`) with their params, states and grads, and the index, offset and statistics arguments of the ops in `execute.CONTIGUOUS`, such as the `_embedding_bag` family's indices, offsets, `offset2bag`, bag sizes and `maximum_indices`, `max_unpool3d`'s and `adaptive_max_pool3d_backward`'s indices, the layer norm and RMS norm backward statistics, `median.dim` and `nanmedian.dim`, the CPU flash attention backward's `out`, and `_scaled_mm`'s `self` and `bias` on some GPUs (L4, H100). Validators check a view's values, so their bounds checks (I4) hold only if the kernel reads those same values. The fused optimizer natives therefore make every tensor in their lists contiguous (ADR-079), and the worker passes each argument named in `execute.CONTIGUOUS` as a contiguous copy before the kernel (ADR-095), and `_scaled_mm`'s `mat2` as a compact column-major copy; V5 charges those copies. This relies on the list being complete: an op added to the opset, or a PyTorch upgrade, whose kernel reads an argument this way and is not listed reopens the hole. `test_strided_inputs.py` runs every parity seed with each tensor argument as a slice view and as an expand view over a storage that continues with other values, and fails on such a kernel; `test_contiguous_reads.py` and `test_fused_optim_layouts.py` keep the cases found so far (GHSA-pp27-x7rp-x34p, GHSA-crhc-x7c4-22cc, GHSA-xwwf-vg4q-p82m) |
| Timing side channels between Guests on one GPU | out of scope |
| GPU properties shown to Guests | a paired Guest sees the Owner GPU's name, compute capability, memory size and static hardware properties (SM count, cache and shared-memory sizes, clock rates, bus width) for `torch.cuda.get_device_properties()`. The worker never sends the UUID or PCI ids. The Guest does learn the UUID of the card they are paired with: the invite and every login carry it (see "Pairing" above), so they can recognize the card. Live telemetry reaches only a Guest the Owner allowed `gpu-info` (see "Owner allowances"). The client strips control characters from the name before showing it (ADR-156) |
| CUDA build shown to Guests | a paired Guest sees the versions of the Owner worker's CUDA, cuDNN and NCCL, its CUDA target architectures and whether it has flash attention, for the CUDA build queries under `reflop run`. These follow from the PyTorch version `RuntimeInfo` already reports. The handshake also tells them reflopd's version and the NVIDIA driver's. No paths or library locations are sent, and the client checks the architecture list's characters (ADR-157). It also sees, as capabilities, which fused attention kernels the worker's reflop.sdpa runs (flash, and the efficient kernel's dtypes; ADR-172), which follow from the GPU and that PyTorch |
| Guest-set RNG state | `torch.cuda.set_rng_state()` under `reflop run` sends a Guest-chosen generator state to the session's worker (`SessionRuntime`). The worker refuses a state over 64 KiB before making a tensor and checks every state on a scratch generator before the session's generator takes it, so a bad state changes nothing. PyTorch's check of a CPU (Mersenne Twister) state lets through states whose draws read past the generator's 624 words, so the worker first refuses a CPU state whose `left + next` is over 625 (ADR-179). It is the session's own generator; one worker serves one session. The Guest could already set it with a seed. The allocator resets and `empty_cache()` act on the session worker's own allocator, and `DeviceInfo` names the worker's allocator backend (ADR-158) |
| Guest timing events | `torch.cuda.Event(enable_timing=True)` under `reflop run` makes the session's worker record a CUDA event between the Guest's executes and report the GPU time between two of them (`SessionRuntime`, ADR-160). The Guest picks the event ids; the worker keeps them in the session's own table, at most 65,536 at once (`ERROR_RESOURCE_LIMIT` beyond), and refuses an id it does not hold. The time covers the session's own work and any idle time between its requests, as a timed execute (ADR-072) already reports. Streams are names on the Guest: the worker still runs every request in order on one stream |
| Owner allowances | `reflopd allow <guest> gpu-info\|sleep\|tuning` (ADR-167, ADR-168) lets one identity use calls that cross the session's boundary on purpose. `gpu-info` shows the whole GPU: free and used memory and NVML telemetry (utilization, memory activity, temperature, power, SM clock), which reveal when the Owner and other Guests use the GPU and how much memory they hold; it is a side channel the Owner opens knowingly. Without it no message holds the figure either: a restore or a background checkpoint that does not fit says what it needs, not what is free (ADR-196). A Guest can still find out roughly how much is free by allocating until it fails. `sleep` lets a Guest queue a kernel that spins for a Guest-chosen number of cycles, so one request can hold GPU time for minutes; `reflopd kill` still ends it, as for any kernel. Nothing is allowed by default. reflopd checks the allowance in force on every such request (`ERROR_PERMISSION_DENIED`), so `reflopd disallow` applies as soon as the running reflopd has reloaded (the command reports a reload it refused), telemetry is checked again after each `nvidia-smi` run before a sample is sent, and the worker checks the allowances its session started with. Deleting an identity deletes its allowances, so a Guest paired later under the same name does not inherit them. Telemetry comes from reflopd running `nvidia-smi --id=<the session's GPU>` with a fixed query, at most once a second per GPU whatever the number of Guests, and only while an allowed connection follows it; the Guest chooses no argument. Changes and each session's first use are audited. The memory fraction and the caching switch need no allowance: they act on the session worker's own allocator, a fraction can only lower what it reserves (V5 and the Owner's quotas are checked as before), and the worker records no CUDA graph while caching is off. `tuning` lets a Guest turn TunableOp on, which times candidate kernels for each new GEMM shape for as long as the Guest's limits say (minutes with raised limits); `reflopd kill` and `execute_wall_ms` still end it. `reflopd disallow` reaches running workers: reflopd sends them the identity's allowances after a reload (`OwnerAllowed`), and a worker without `tuning` turns TunableOp off (back on if `tuning` is given back and the Guest had it on; a worker that replaces it meanwhile starts with it off). The other tuning settings need no allowance. V5 charges each cuBLAS call the cuBLAS workspace the Guest set and, while TunableOp tunes, the copies tuning makes for each GEMM (the rotating buffer, up to about 2 GiB, plus the operands, or a copy of the result, and 8 copies of the result with the numerical check), so the Owner's quotas hold; a program counted before a change is counted again before it runs |
| Allocator history, snapshots and memory pools (ADR-169) | the Guest records and reads its session worker's CUDA allocator, and makes pools in it, with no allowance: one worker serves one session, so the allocator holds only that Guest's memory and the worker's own (cuBLAS workspace, server-side CUDA graphs). A snapshot leaves out what belongs to the Owner's machine: addresses are shifted by a random per-session multiple of 2 MiB, stream pointers become small numbers, the worker's own pools read as the default pool, the worker never records stacks (so no Owner paths or code), allocator settings are a fixed set of typed keys, and the whole GPU's free memory in OOM entries and OOM errors is 0 unless the Owner allows `gpu-info`, checked by the worker and again by reflopd against the configuration in force. The Guest's stacks and memory metadata stay on the Guest (I12): each op carries only a site number, sent in a separate request before a tagged execute (bound to it by a nonce), upload (by its handle) or free, so untagged requests take exactly the old path and tags never reach another request; reflopd forwards the tags and pool creates even while paused (never one that also releases pools), and the worker keeps at most 4,096 tags waiting for each kind and 4M sites and pools in all. History is capped at 1,000,000 entries and a snapshot at one frame; a session holds at most 1,024 pools, each checked before an execute or upload uses it, and a pool's cache counts toward the worker's free-memory estimates. Calls that take native pointers or restore the allocator's pool state stay unsupported by policy (#327) |
| CUDA green contexts (ADR-170) | the Guest makes real green contexts on its session's worker and runs ops on their streams, with no allowance: a context only narrows the SMs the session's own kernels may use. The worker runs those ops in the session's order (each context's stream waits for the session's stream and the other way round), so they never overlap the session's other work and the caching allocator never reuses a block across streams before the other stream's earlier work. An SM partition is a list of steps the worker evaluates with the CUDA driver (at most 16 steps and 256 groups a split); contexts are numbered by the Guest and checked before an execute runs (`Tags.contexts`, sent like W7c's tags). A context with the `balanced` workqueue scope shares hardware work queues with other tenants' balanced contexts, as natively (the user's decision, 2026-12-17). Each native context takes about 5 MiB of device memory outside the allocator and the driver keeps it after `cuGreenCtxDestroy` (measured: about 4 MiB per context created and destroyed, driver 595.71), so the worker never destroys one during the session, contexts with the same settings share one, and a session makes at most 64 (`ERROR_RESOURCE_LIMIT`); at most 4,096 Guest contexts are alive at once. reflopd holds a request that releases contexts while paused, behind the work that uses them. An execute whose tags the worker refused or had to drop is refused, never run outside its pools and contexts |
| Guest profiling (ADR-173) | while a Guest's profile records, its session worker runs PyTorch's profiler with CUDA activity (CUPTI's activity records, no counters) and returns the names, relative times, durations and stream numbers of its own kernels, at most 200,000 a cycle and 1,024 bytes a name; no stacks, addresses or paths. One worker serves one session, so the kernels are the session's own and the worker's own work for it. The client strips control characters from the names. A second start while recording is refused |
| Explicit generators (ADR-171) | a Guest makes generators of its session's worker and names them in graphs by a 63-bit id it chooses (`Arg.generator`). The worker keeps them in the session's own table (at most 1,024), and binds every generator a graph names before each execute, so an execute naming one the session does not hold runs nothing; a graph names at most 64. A generator is a few bytes of host state, or about 5 KB for a CPU one. A Guest-set state is checked on a scratch generator first (and refused over 64 KiB, and on the CPU when its draws would read past the generator, ADR-179), so a bad state never reaches the session's. Programs that name a generator are never recorded as worker CUDA graphs. Checkpoints keep their states under reserved keys, checked on restore like the default generators'; a restore that would take the table past 1,024 is refused. reflopd holds a request that releases generators while paused |
| TunableOp results files (ADR-168) | a result names a cuBLASLt algorithm configuration that TunableOp hands cuBLASLt as is, and PyTorch's `read_file` takes any name. The worker loads only results it signed itself: an HMAC-SHA256 over the record, its PyTorch and cuBLASLt validators and the GPU's name and compute capability, keyed per identity from reflopd's server key, kept by the Guest beside the file. Records naming the default kernel need no signature; any other record is refused (or skipped, when TunableOp reads its file at first use). Fields are printable ASCII without commas, at most 512 bytes, at most 65,536 records. Signatures are compared blinded, so their timing tells the Guest nothing. To load results, TunableOp needs a file path, and a worker's Python writes only through descriptors reflopd passes: reflopd opens a fresh file in the worker's own scratch directory (`O_NOFOLLOW`) and passes it as fd 6, which the sandbox helper keeps open with fds 3 and 4; the worker checks before each load that the descriptor is still the file at that path. The worker's TunableOp writes its own results and untuned records into that per-session scratch directory |
| Guest `torch.compile` | `torch.compile` under `reflop run` (ADR-164) adds no request kind and nothing to the worker. Dynamo and any compiler backend run in the Guest's process; a graph that holds reFLOP tensors runs through the client's ordinary dispatch, which sends opset graphs as uncompiled code does. Inductor output is never sent: it is not used for such graphs, and no request carries code (I1). Compiling a frame reads and restores the session generator's state (`SessionRuntime`), as `torch.cuda.get_rng_state()` and `set_rng_state()` do |
| Guest CUDA graphs | `torch.cuda.CUDAGraph` under `reflop run` (ADR-162) adds no request kind and nothing to the worker. A capture is built on the Guest into an ordinary graph (`RegisterGraph`), and each replay is an ordinary `Execute` of it, validated, bounds-checked and charged against the quotas every time, like any other. A replayed graph is bounded by `max_nodes` like any other graph. `debug_dump()` and `get_graph_data()` describe the graph the Guest built and send nothing to the Owner. |
| Another local account taking reflopd's run directory first | only when the home path is too long for a socket and `XDG_RUNTIME_DIR` is unset, so reflopd falls back to a predictable `/tmp/reflop-<hash>`. reflopd then refuses to start instead of using it (ADR-107): another account can keep it from starting, not take it over. Setting `XDG_RUNTIME_DIR` avoids the fallback |
| A Guest exhausting host RAM for others | each worker's own `memory.max` sits below the shared limit, so a worker that grows hits its own limit and is OOM-killed alone. Two workers growing within the same 500 ms tick can still reach the shared limit together, and then the kernel picks the larger. The worker's own checks bound the host buffers of uploads in progress together and keep fetches at about two copies of the data (ADR-035); a floating-point upload to a GPU session holds no host buffer and is written to device memory as it arrives (ADR-121). The graphs a session registers use at most about a third of its budget; past that the worker keeps them encoded, or forgets the oldest (ADR-202) |
| A Guest exhausting GPU memory for others | by design without quotas; others get `OUT_OF_MEMORY`, nothing crashes. PyTorch's OOM text is trimmed so it does not reveal other tenants' processes. A failed allocation while running may end the oldest detached session on that GPU, only when reflopd itself measures the GPU as nearly full (a session's own memory fraction or quota cannot trigger it) and at most once per 30 s per Guest; a graph rejected as larger than the device never does (ADR-022, ADR-183). After `pause --now` or auto-yield's suspend, new GPU sessions are refused and GPU uploads are held until resume. Quota changes reach running sessions, and `max_sessions` counts sessions still starting (ADR-183) |
| What a compromised worker sees of the GPU and the host | a worker holds its GPU's device nodes, so native code in it can query NVML (or the driver's ioctls directly): whole-GPU memory and utilization, other processes' GPU memory by pid, and the UUIDs of all GPUs it can see. reFLOP otherwise gives the first two only to a Guest allowed `gpu-info`, and only the UUID of the card a Guest is paired with. Only a GPU partition (MIG) would close it. Without user namespaces the worker shares the host's network namespace, so `/proc/self/net` lists the host's sockets and routes; with them it sees an empty namespace. The seccomp filter refuses socket ioctls, so the control socket does not list the host's interfaces (ADR-185) |
| A worker's scratch under the disk floor | the disk rail ends a session whose scratch passes 1 GiB or 100,000 files while the disk is under the floor, counting files the worker holds open after unlinking them (ADR-185). It reacts and reserves nothing: several sessions each just under that, and what workers write within one 500 ms tick, can take the disk below the floor by that much. The floor (20 GiB by default, at least 1 GiB) is headroom against that, not a guarantee. A session it ends keeps its newest RAM checkpoint only if the disk is above the floor once its scratch is removed |
| Escape at Level 0 lands in the Owner's account | Level 1 moves it to an empty account |
| The Owner sees Guests' data | by design (non-goal N1) |
| Checkpoints wearing the Owner's SSD | Owner opt-in, off by default; a hard 5-minute floor on the interval, enforced by reflopd; a red worst-case warning every time they are turned on; the disk rail and quotas bound the space. The write volume itself is the cost the Owner accepts (ADR-029) |
| Kernels that write to their arguments | `native_batch_norm` (training) and `_native_batch_norm_legit` update their running statistics, and `atan2.out` writes its `out`. The worker runs them on copies and points the handles at the copies when the execute commits (ADR-058), so server tensors never change in place: a checkpoint cut stays consistent and a failed execute changes no handle. A write to an input bound through a contiguous copy (ADR-126) or a view with new-tensor strides (ADR-165) is committed to the handle that holds the original; E1 refuses a tensor bound through a copy and also to an input read only through `as_strided`, which would not see the write (ADR-176). E1 also refuses an execute whose returned values would not fit in its one result frame, which used to fail only after the commit (ADR-111). The commit itself allocates nothing: resolving a lazy conjugate or negative view and copying returned tensors to the host come before the first handle changes, so an out-of-memory error there stores nothing and names the handles it was replacing as lost (ADR-191). A write that would resize its tensor is refused at V4. `test_in_place_writes.py` fails when a new opset entry writes an argument, until it is reviewed |
| Buffer donation writing a tensor something else still reads | the worker writes a rebound or intermediate value's buffer in place only when the node reads it for the last time and nothing else can see it: its storage has no other tensor, no other live value of the graph is the same object, no other handle holds it, no other input binds its handle, and no snapshot or checkpoint is being written (ADR-120). Integer tensors are never written, so the value ranges the bounds checks reuse stay true (I4), as long as no kernel writes outside its outputs: every index an op takes is checked before its kernel (ADR-178). The in-place kernels are generated literal references (I2), each checked bit for bit against its op. An execute that fails after such a write loses the handles it wrote, with an error that says so, instead of leaving them half-updated; until the client frees or reuses them, the worker skips checkpoints, so `reflop.recover()` does not land on a checkpoint without them (the record of lost handles is bounded by the session's handle limit and cleared when full, ADR-152). An op whose kernel returns an argument itself though its schema declares no alias (`conj_physical` of a real tensor, `execute.RETURNS_ARGUMENT`) joins its arguments' alias class, so neither donation nor clone elision writes through it (GH#261, ADR-140). An execute also lets go, before it runs, of the tensor of a handle it rebinds without binding it, under the same conditions (at least 1 MiB, alone on its storage, held by no other handle, no snapshot or checkpoint being written); a failure loses those handles the same way (ADR-123). A smaller tensor is let go of only when the program's previous execute was long enough to pay for it and nothing but the handle table refers to it, by Python reference count against the count measured at import (ADR-134). Uploaded tensors are alone on their storage, so the use count sees every other holder | `test_donation.py`, which also runs each condition's failure case; `test_release_overwritten.py`; `test_an_uploaded_tensor_is_alone_on_its_storage` (`test_upload_stream.py`) |
| A failed guard leaving a half-run step, or work queued behind it running on a wrong guess | `reflop.guard` (ADR-124) compares a tensor's bytes with a value the client sent, both data, of the same dtype and shape and at most 4096 bytes. Up to a program's last guard nothing writes a buffer the session can see (no buffer donation, no early release) and no random op runs (refused at validation), so a failed guard commits nothing and leaves the generator as it was. The session is then fenced: every request that runs the program or saves or replaces state fails with `ERROR_GUARD_FENCED` until the client sends `ClearGuardFence`; frees, uploads, graph registrations and pings still pass. In a CUDA graph replay the guards run between the graphs, eagerly, with the same comparison and the same fence (ADR-125). Every other check still runs on every execute, before and after the guards (I3, I4) | `test_guard.py`; the guard's case in `test_meta_parity.py` |
| A checkpoint doubling the Guest's GPU memory for a moment | the worker refuses a background cut when the GPU lacks that much free memory, so a checkpoint never pushes another Guest into OUT_OF_MEMORY; references are dropped tensor by tensor as they are copied. When reflopd allows a stall (the checkpoint that goes to disk), the worker copies before it serves any request instead, which needs no second copy; the watchdog does not count that pause (ADR-061) |
| RAM checkpoints (ADR-061) holding Guest data in the Owner's RAM | reflopd creates each memfd, seals it (no write, grow or shrink, also through the worker's descriptor) and checks its size before keeping it; it never maps it and copies it to disk in the kernel (`sendfile`). The pages count against the RAM rail (the writing worker's cgroup, then the shared one); reflopd reserves the size first, caps all RAM checkpoints at half of the workers' budget and drops them before any worker is limited or killed. An end on purpose drops them unwritten. The disk copy is parsed in full on recovery like any checkpoint (I6) |
| A revived session the Owner ended | kill, revoke, unpair and CloseSession delete the session's checkpoint, and RecoverSession refuses the session from the moment it leaves the session table until the checkpoint is gone (ADR-184); a late write of that session is never published; RecoverSession reads only the calling identity's own directory and checks the file in full (Go and Python parsers) before anything is allocated |
| The suspend helper (ADR-030) | it runs four CUDA driver calls on one pid. The driver's checkpoint API works between processes of one user without ptrace, so the helper is limited to reflop workers: reflopd passes only its own workers' pids, and the helper refuses any process whose parent is not its own parent or whose command line is not the worker's. It reads no Guest data; the driver moves GPU memory into the worker's own host memory. A worker cannot call the API on another process itself: the driver refuses it under Landlock or in the worker's user namespace (isolation probe `cuda_lock`, ADR-096) |
| Native baselines for `reflop test` (ADR-064) | a Guest can make its own session's worker train one of reflopd's built-in test models natively for about a second. The request is a name and a batch size, both checked against fixed lists by reflopd and again by the worker before anything is allocated; the model code is reflopd's (`testzoo.py`), and the run restores the session's RNG streams. reflopd caches each result, so a GPU is measured once per model, batch, numerics and runtime, and it measures only while no other session uses the device. A result is kept for other Guests only if the session never changed its worker's allocator, tuning, recording or green contexts, no other session opened during the run, and the values are ones the test could return; any other result goes to the Guest that asked and is measured again next time (ADR-196). A compromised worker can still report a wrong but possible time. The cost a Guest can cause is a few seconds of GPU time per new combination, inside its own worker's limits |
| A tampered compute runtime | `lock.json`, embedded in reflopd, pins every runtime file by SHA-256, so an install gets exactly the reviewed bytes. When the lock is regenerated, `codegen/lock_runtime.py` resolves torch only from its PyTorch index and every other package only from PyPI, so a package published under a name the other index hosts is never picked; it verifies the CPython build's GitHub provenance attestation and prints every changed pin for review (ADR-110) |
| A tampered client on PyPI | `pip` and `uv` do not check the offline signature. Only `pypi.yml`, through Trusted Publishing and the `pypi` GitHub environment, can upload, and only signed files. Someone who controls the PyPI account or the repository's Actions could still upload a different file; the upload action is pinned to a commit (ADR-083). `install.sh` and `reflop update` check the signature on the Guest's machine |

## Known limitations

1. The server sees Guest data and models in plaintext. reFLOP protects the
   Owner's machine from Guests; it does not protect Guests' data from the Owner.
2. Bugs in whitelisted kernels (PyTorch, CUDA libraries, the GPU driver) remain
   an attack surface. The sandbox limits the blast radius; it cannot make it zero.
3. No arbitrary CPU programs, no custom CUDA or Triton kernels, no server-side
   media decoding.
4. Results can differ bitwise from local runs (TF32, non-deterministic GPU kernels).
5. GPU timing side channels between Guests are out of scope.
6. Killing a worker (watchdog, rail, or the Owner) loses that session's state.
   With checkpoints, which the Owner must allow, a Guest loses only the work
   since the last one and recovers in the same process; what the Guest keeps
   on its own machine is rewound only for the objects it names
   (`reflop.checkpoint_state`, ADR-074), from copies that never leave it.
   `reflop.resume` (ADR-075) continues in a new process of the same identity;
   its local files are JSON and safetensors, never unpickled. Long jobs can also `reflop.save`
   periodically. `reflopd pause --now` suspends GPU workers instead of killing
   them when host RAM allows, and freezes CPU workers.
7. At Level 0 a sandbox escape would land in the Owner's account. Level 1 is stronger.
8. Guests can starve each other of GPU memory. That is by design; contention
   produces errors, not damage. A `--device-memory` quota limits one graph's
   estimated peak, not the tensors a Guest keeps between graphs, so it does not
   reserve memory for others.
9. `MemoryDenyWriteExecute` cannot be set on the Level 1 unit: it is inherited
   by workers, and CUDA and PyTorch need writable and executable mappings.
