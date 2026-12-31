# Changelog

## Unreleased

### Added

- The `reflop` package contains an agent skill for Guests, a short guide that coding
  agents can load: when to use `reflop run` or `reflop.device()`, how to avoid round
  trips, capture, checkpoints, what does not work and what to do for each error. Agents
  do not look inside installed packages, so link it into your project once:
  `uvx library-skills --claude`, a third-party tool
  ([#431](https://github.com/reflopai/reflop/issues/431)).

## 0.9.8 (2026-12-25)

### Upgrade notes

- Owners: update `reflopd` for the quota and pairing fixes below. The pinned runtime is
  the one from 0.9.7, so nothing else is downloaded.
- Owners coming from 0.9.6 or older get that runtime as a new one: run
  `reflopd runtime install`, then `reflopd stop && reflopd up`. Restarting only the
  systemd user service does not start on a new runtime
  ([#429](https://github.com/reflopai/reflop/issues/429)).
- Guests: update the client for the fixes to in-place and `out=` operators and to
  shifts. A program that relied on the silent cast now gets PyTorch's error.
- 0.9.7 and 0.9.8 clients and Owners work together.

### Security

- The FLOP quota charged most attention backwards for the wrong tensor. With few
  queries and many keys, a backward counted as almost nothing and passed any
  quota. The quota is off by default, and `execute_wall_ms` was not affected
  (ADR-206).
- The device-memory quota counts what convolutions hold on a CPU session beyond
  their output. A float64 convolution with a 7x7 kernel took 49 times its input,
  uncounted. A CPU graph close to its quota can now be refused where it ran
  before (ADR-206).
- `reflopd` checks a pairing request only after it has saved that the invite is used
  up, and refuses the request if it cannot save that. A write error was ignored
  after a failed attempt, so the invite could be tried again. Pairing still
  needed the invite's secret.

### Documentation

- The Guest guide shows how to redo the steps after `reflop.recover()` when the
  input can be read only once, such as a stream: a small wrapper keeps the recent
  batches on your machine. reFLOP itself will not replay them
  ([#98](https://github.com/reflopai/reflop/issues/98)).

- The benchmarks were run again on 0.9.8 (one RTX 5070 machine): the README charts
  (training by model, Qwen2.5 LoRA, the projection for larger models),
  `benchmark/per-latency`, `benchmark/llm-lora`, `benchmark/overhead-breakdown`,
  `benchmark/upload-overlap` and `benchmark/client-ab`, with the figures in
  GUEST_GUIDE and OWNER_GUIDE. Speed is the same as in 0.9.0 or slightly better:
  eager steps are about 2% faster side by side, which takes back what 0.9.0 had
  lost against 0.8.2.
  "Other GPUs" (Modal, 0.8.1) was not rerun.
- The live suite ran on 0.9.8 with Guest and Owner on one machine, published as
  `benchmark/report/2026-12-25-0.9.8-local`: 1092 pass, 1 failure, 137 documented
  failures and 3 skips. The failure is not new in 0.9.8: after an error that surfaces
  late, the next unrelated computation fails with `UNKNOWN_HANDLE`
  ([#427](https://github.com/reflopai/reflop/issues/427)).

### Fixed

- An in-process CUDA session works with the `torch.cuda` shim of `reflop run` in the
  same process. `torch.cuda.empty_cache()`, setting the RNG state, resetting peak
  statistics, timed events and `torch.profiler` never returned, and a session opened
  after the shim was installed failed. The worker now runs with PyTorch's own
  functions. Profiling CUDA there raises, because PyTorch records one profile per
  process. A real `reflopd` was not affected
  ([#422](https://github.com/reflopai/reflop/issues/422)).
- `x << y` and `x >> y` work between a bool tensor and an integer, as in native
  PyTorch. `x <<= y` and `x >>= y` work; they were refused for every type. No
  `reflopd` update is needed
  ([#417](https://github.com/reflopai/reflop/issues/417)).
- The device-memory quota no longer counts too much for resizing a uint8 image with
  fewer than four channels on an x86 CPU without AVX2 (up to four times the memory
  used). A graph that fits could be refused (ADR-206).
- An in-process CUDA session (`reflop.device(local="cuda")`) can measure the native
  baseline that `reflop test` compares with. It runs in a process of its own,
  because PyTorch cannot run a CUDA backward where the reFLOP device is registered
  ([#418](https://github.com/reflopai/reflop/issues/418)).
- An in-place or `out=` operator raises where native PyTorch does because its result
  cannot be cast to the tensor's type: `i += 1.5` on an integer tensor, `b += 1` on
  a bool one, a complex result into a float. It cast the result without a word, so
  the program went on with wrong values. No `reflopd` update is needed
  ([#421](https://github.com/reflopai/reflop/issues/421)).
- `torch.sum`, `nansum`, `mean`, `prod`, `cumsum` and `cumprod` with an `out=` of
  another type compute in that type, as in native PyTorch. They computed in the
  input's type and cast the result, which could round differently.

### Tests

- 0.9.7 was checked on rented T4, L4, A100 and H100 GPUs: no reFLOP bug found. The
  corrected tests no longer assume an RTX 5070.
- `tests/modal/` copies the whole source tree into the image; a missing file had
  stopped pytest before the first test. `--pytest-parts N` runs the tests as
  parallel processes, in fewer GPU minutes, and `--fit-budget` counts egress.

## 0.9.7 (2026-12-24)

### Upgrade notes

- Owners: the pinned runtime has a new id because one package moved, `filelock`
  4.2.10 to 4.3.3. Run `reflopd runtime install`, then restart. It downloads only
  that package (0.2 MB) if the download cache is still there, and the whole
  runtime again after a `reflopd runtime prune`. The advisories fixed in 4.3.0 are in
  code the worker never runs
  ([#368](https://github.com/reflopai/reflop/issues/368)).
- Guests: the client no longer installs beside `protobuf` 5.29.0 to 5.29.5, 6.30 or
  6.31.0. A crafted message can crash their pure-Python parser.

### Security

- The graphs a session registers are bounded by host RAM, not only by count. A
  session that kept registering new graphs grew until its worker was killed. The
  worker now unloads the oldest ones and validates one again when it is used
  (ADR-202).
- With a Guest's `torch.backends.cudnn.benchmark` on, the first run of a
  convolution could take most of the GPU's free memory for a moment, so that
  other sessions ran out. The search is now held to twice the convolution's
  tensors plus 512 MiB, unless the convolution cannot run in that (ADR-203).

### Added

- `reflopd doctor` lists what `[ops]` in `reflopd.toml` switches off: the
  operators, each group with the number of operators it removes, and the
  capabilities hidden from Guests
  ([#389](https://github.com/reflopai/reflop/issues/389)).
- libreflop: `reflop_clear_guard(session)`, in C++ `Session::clear_guard()`. After a
  failed `reflop.guard` a session refused all work until it was closed, and its
  tensors were lost. This call lets it go on with them
  ([#395](https://github.com/reflopai/reflop/issues/395)).

### Fixed

- `reflopd selftest --security` failed on every GPU host with NVIDIA driver 595,
  because the driver opens a listening socket of its own in each GPU worker. The
  check accepts exactly that socket and is now called `only the expected sockets
  are open` ([#382](https://github.com/reflopai/reflop/issues/382), ADR-204).
- When `nvidia-smi` failed, a Guest that asked for GPU telemetry again could make
  `reflopd` run it more often than once per interval. The time of the last run is
  now kept when the last subscriber leaves
  ([#378](https://github.com/reflopai/reflop/issues/378)).
- Placeholders such as `<server>` in the tables of the published benchmark reports
  show on GitHub again instead of disappearing as HTML tags, and
  `live.sanitize` also removes the paths of temporary directories
  ([#402](https://github.com/reflopai/reflop/issues/402)).
- `reflop.resume` works with `safetensors` 0.4 to 0.5, which the client accepts.
  They store no unsigned or complex tensors, and NumPy's random state has one, so
  no resume file could be written. It also restores a conjugated tensor with its
  values and a 0-d NumPy array with its shape. An older reflop refuses a directory
  written with such a `safetensors` and leaves its checkpoint alone
  ([#368](https://github.com/reflopai/reflop/issues/368)).
- `reflop.fetch(obj, path)` wrote a conjugated tensor (`t.conj()`) with the values
  from before the conjugation.

### Tests

- The isolation probes run on every pull request and are required before a merge
  (ADR-201).

## 0.9.6 (2026-12-23)

### Upgrade notes

- V5 now charges the memory PyTorch's CPU resize kernels and TunableOp's
  trial runs of small matrix products take. A graph close to its memory
  limit (the free memory, or a `--device-memory` quota) can be refused where it
  ran before.

### Security

- The worker counts the memory of CPU resizes (`upsample_*`), including the
  antialiased ones, and of TunableOp's copies for small matrix products inside
  an operator, against the graph's limits (ADR-199).
- `_embedding_bag_backward` refuses a gradient without rows for a bag that has
  indices, before the kernel runs (ADR-199).
- On an Owner's CPU, an antialiased resize whose scale points past the input is
  refused before the kernel runs (ADR-199).
- The CI check that keeps code loading out of the worker is now an allowlist of
  modules, members and builtins (ADR-199).
- Each release carries its `install.sh`, covered by the signed `checksums.txt`.
  The README shows how to check the script before running it (ADR-200).

### Fixed

- `torch.addmv` with an empty matrix and `beta` other than 0 returned an error
  (Guest and Owner both need this version). So did some elementwise operators on
  a transposed tensor with dimensions of size 1.
- A refused generator request could leave a generator's state changed.
- `torch.fft.rfft` of a bfloat16 tensor on an Owner's CPU gives an error, as in
  PyTorch. An empty one returned a dtype PyTorch cannot use.
- The page of a release on GitHub shows the text of this file, upgrade notes
  included. It held a list of commits until edited by hand
  ([#403](https://github.com/reflopai/reflop/issues/403)).

### Documentation

- The guides now say what the code does: a `--device-memory` quota limits one
  graph's estimated peak and not all the memory a Guest holds, a Guest learns
  the UUID of the GPU they are paired with, a TLS invite is a bearer secret, and
  an SSH invite is valid for 365 days. The README counts 598 operators
  ([#370](https://github.com/reflopai/reflop/issues/370)).

### Tests

- New Go fuzzers for the handshake, held requests, `PackBegin` and decoded
  sizes. The worker fuzzers cover more sizes, dtypes, integers and the optional
  CUDA features (ADR-199).
- Client tests record what leaves the Guest over TLS and ssh, and connect to a
  server whose key is not the pinned one
  ([#369](https://github.com/reflopai/reflop/issues/369)).

## 0.9.5 (2026-12-23)

### Upgrade notes

- `reflop data push` refuses a pack whose `manifest.json` or shards are
  symbolic links, or whose manifest names a file other than the pack's
  `shard-NNNNN.safetensors`. Packs built by `reflop data build` or
  `write_pack` are not affected.
- Owners: speed baselines measured before 0.9.5 stay in use. To have them
  measured again, stop reflopd, delete `native_baselines.json` in its state
  directory (`~/.local/share/reflop` by default) and start it again.
- `reflop init` refuses to write `.reflop.toml` when it is a symbolic link,
  and `auto` placement ignores one that is a link or over 64 KiB.
- `ds.loader(shuffle=True)` refuses a dataset whose index permutation
  (8 bytes per sample) would take more than a quarter of the machine's
  memory. Use `shuffle=False`, or draw indices yourself with `ds.batch()`.
- Connecting, pairing and unpairing give up when the server does not finish
  the handshake within 60 s (180 s over ssh). They waited without a limit.
- Server messages appear on one line: a newline in one becomes a space.
- `reflop pair` refuses an invite whose address holds spaces or control
  characters, or over TLS is not `host:port`.
- libreflop: `reflop_fetch` fails when the tensor's dtype or shape is not that
  of a handle the session made, and a failed `reflop_op_end` sets `*out` to a
  value every call refuses.
- SSH pipe mode: the client and libreflop run ssh without your ssh
  configuration and take from it only what reaches the host (`HostName`,
  `Port`, `User`, `ProxyJump`, `ProxyCommand`, timeouts, bind addresses,
  ciphers). A `REFLOP_SSH_COMMAND` program must answer `ssh -G`.
- reflopd refuses a key registered with `invite --via ssh` on its TLS address.
  The reFLOP clients never use one there.
- Owners who use SSH pipe mode at Level 1: move the Guests' key lines to a file
  that only root can write, as the Owner guide now shows ("Level 1").
- Most of the Security changes below are in the client and libreflop. Guests get
  them with `reflop update` or `pip install -U reflop`, and C++ programs when
  libreflop is built again.
- `sudo reflopd uninstall --system --purge` keeps a `reflop` account that an
  earlier version created and prints the `userdel` command: only accounts
  created from this version on carry a note that says so.
- With several sessions open and none of them device 0, `reflop:0` raises
  `RuntimeError` instead of meaning the session opened last. So do
  `.to("reflop")` and `torch.tensor(..., device="reflop")`, which PyTorch passes
  on as `reflop:0`: name the device. Nothing changes with one session.

### Security

- Local files and dataset listings on the client (ADR-192): a push reads
  only regular files inside the pack and sends only chunks the pack has,
  whatever chunk size and list the server gives; `reflop init` writes a new
  file and renames it, and writes `$` and backticks in server strings as
  TOML escapes; a dataset listing with an unknown dtype, an impossible
  shape, a bad tensor name or a sample count its tensors do not have raises
  `ReflopError`; an unshuffled `loader` no longer builds the whole index
  range.
- Limits on a server's replies (ADR-193): a fetch accepts chunks below 4 KiB
  only at the end of a tensor, a large frame is allocated as it arrives, and
  profiles and memory snapshots have a maximum number of entries. Invite
  addresses, green-context errors, TunableOp results, snapshot metadata and
  debug lines are sanitized like other server text. TunableOp files are
  written only with records TunableOp could have written, `reflop.resume`
  deletes later copies only once the server's checkpoint has one, and more
  malformed replies and resume files raise `ReflopError`.
- libreflop (ADR-194): an answer that is not a fetch is one frame of the
  expected kind, an answer that is refused ends the session, a device entry
  without a device is skipped, a failure inside the library is an error return
  and no longer ends the program, and without `HOME` the configuration is
  found through the account database, never under the current directory.
- SSH pipe mode (ADR-195): the server is offered only the reFLOP key and gets
  no environment variables; settings such as `KnownHostsCommand` or a shared
  connection cannot replace the pinned host key; a key registered for ssh
  stays on ssh; `reflopd invite --via ssh` and `reflopd doctor` warn when sshd
  lets clients set environment variables beyond language and colors, and
  doctor at Level 1 names keys reflopd did not add.
- What Guests see of the Owner's machine (ADR-196): errors no longer contain
  reflopd's directories or the Owner's home directory; a pairing attempt
  while the identity file cannot be read, and SSH pipe mode without a running
  daemon, get a fixed message; a checkpoint or restore that does not fit no
  longer names the GPU's free memory; and a native baseline is kept for other
  Guests only when the session's settings and other sessions could not have
  changed it.
- Runtime installation (ADR-198,
  [#366](https://github.com/reflopai/reflop/issues/366)): `lock.json` gives each
  file's size, and a download stops there, is refused when the server offers
  another length, checks the free disk space first and ends when it only
  trickles; wheels are written through the same confined root as the Python
  archive, and a symlink whose text climbs up after a name is refused.
- `sudo reflopd install --system` refuses an existing account named `reflop`
  that is not a system account with the home `/var/lib/reflop`, and
  `uninstall --system --purge` deletes only an account that install created.

### Fixed

- Tensors no longer reach a session the program did not name (ADR-197,
  [#365](https://github.com/reflopai/reflop/issues/365)): an unopened
  `reflop:0` raises when several sessions are open, and
  `clip_grad_norm_` no longer sends the clip coefficient to another session.
  With a loss computed on the client (`out.cpu()`), each gradient goes back to
  the session its tensor came from; it went to device 0 or the session opened
  last.
  Backward calls made at the same time in different sessions keep apart.
  The optimizers' foreach implementations now also work on parameters in
  several sessions.
- An op that fails during a backward no longer ends the program when the
  gradient goes back to a leaf on the client; that gradient is NaN.
- `reflopd doctor` reports the addresses the running daemon listens on, or its
  service unit's `--listen`, instead of those in `reflopd.toml`, and calls only
  a loopback IP or `localhost` loopback. It also sees that the daemon runs; it
  always said "the daemon is not running".
- Two runtime installs at the same time (`reflopd up` beside
  `reflopd runtime install`) take turns instead of sharing half-written
  downloads.

## 0.9.4 (2026-12-22)

### Upgrade notes

- **A `reflopd.toml` whose `[ops] disabled` or `[ops.capabilities]` names an
  operator or capability reflopd does not know is now refused**: reflopd
  does not start (and a reload keeps the previous configuration) until the
  name is fixed. Such an entry loaded before and turned nothing off. The
  error names the entry and the closest known name; operator names carry
  their overload (`aten.mm.default`).
- `complex = false` and `fp8 = false` in `[ops.capabilities]` now also
  refuse tensors of those dtypes (uploads, restores, graph inputs, outputs
  and dtype arguments), not only the operators in the group.
- `chunk`, `split` and `unbind` may return at most `max_list_length`
  tensors (65,536 by default; they were unbounded), and a graph's nodes at
  most twice `max_nodes`. `matrix_exp` refuses a matrix whose
  1-norm is not finite, and `multinomial` probabilities whose row sum
  overflows. V4 now refuses `mode` over an empty dim, `smooth_l1_loss`
  with a negative beta, `fused_sgd` with momentum and no buffers, and on a
  GPU the anti-aliased bilinear upsampling of batch 0, as PyTorch's kernels
  do.
- The device-memory estimate (V5) now counts kernel temporaries it missed,
  so a graph near a Guest's `--device-memory` quota (or the GPU's size) may
  be refused where it ran before. Per element of the input, about:
  `index_put` with accumulate 52 bytes and without it 8 per index it must
  expand (over the indices' broadcast size); `mse_loss` and `smooth_l1_loss`
  with a reduction 2 element sizes, `huber_loss` 1 (over the broadcast
  shape); `median`/`nanmedian` 25 + 2 element sizes; 1-D `mode` 17 + 2;
  `sort` 17 + 1; `randperm` 25 + 2; the counting natives 9; integer
  `cumsum` 8; `masked_scatter` 9 per mask element; `embedding_renorm` 49 and
  `embedding_dense_backward` 41 per index; FFTs 2 to 11 input sizes; and
  TunableOp's rotating copies by their real count, also for the GEMMs
  inside attention, RNN and `cdist` operations.
- Snapshots and checkpoints written to disk share a budget per Guest of
  about one full state of the session's device every 5 minutes (two at
  once); a `reflop.save` past it fails with `ERROR_QUOTA` and says how long
  to wait. A session's first checkpoint keeps the disk interval of the
  Guest's other sessions.
- A Guest may have at most 16 dataset uploads in progress, and a manifest
  that gives one shard content two sizes is refused.
- `reflopd up` and `reflopd serve` refuse to run as root outside Level 1:
  workers would run as root. Run reflopd as a normal user, or install the
  system service (`sudo reflopd install --system`).
- `--accept-weak-isolation` (and `accept_weak_isolation`) now waives only
  the sandbox layers the kernel lacks. A layer the kernel has is required
  for every worker, and a worker whose layer fails to apply does not start.
- On kernels before 6.12 (Landlock ABI below 6), `reflopd doctor` now warns
  that Landlock does not scope signals there, and `reflopd up` says so.
  Guests are still served: seccomp keeps a worker's signals to itself.

### Security

- The Owner's operator switches (ADR-190): unknown names in `[ops]` are
  refused at load; the dtype capabilities now also apply to tensor dtypes;
  a reload that changes `[ops]` logs that running sessions keep their
  operator set, and refuses a session that was starting (GH#364); an Owner
  who disables every operator a device offers now gets none enabled.
- Registration limits and error paths (ADR-191): a node's outputs are
  counted before they are built; literal operands get the runtime checks
  before V4 computes on them; `matrix_exp` and `multinomial` check their
  values; a failed commit changes no handle; donation checks an unread
  output's layout; an annotation the allocator refuses is a structured
  error. V4 gives `log_sigmoid_backward` on a CPU session the shape its
  kernel returns when `buffer` broadcasts the call (GH#372).
- V5 counts the temporaries of broadcast `index_put` and of losses with a
  reduction, of sort-based and counting kernels, FFTs and TunableOp's
  rotating copies, measured on the GPU (ADR-189); the executor frees a
  node's unused output before the next kernel; the runtime checks of
  `binary_cross_entropy`, `bernoulli`, `normal` and `multinomial` reduce
  without full-size temporaries.
- Storage accounting (ADR-188): the worker writes snapshots and checkpoints
  through a pipe, and reflopd copies exactly the announced bytes into the
  file; one cut per write, and announced sizes are bounded; datasets and
  snapshots count against one storage quota; upload `.begin` files count
  against the quota and the disk floor, at most 16 per Guest, and a rejected
  chunk no longer keeps an upload alive; `PackBegin` bounds the chunks it
  lists (4M) before building the lists; a stored shard's size is checked
  against the manifest; reflopd's safetensors parser refuses what the
  worker's refuses.
- The worker's seccomp filter checks the arguments of `fcntl`, `ioctl` and
  `fallocate` (ADR-185). `fcntl` takes only listed commands: no SIGIO owner
  or signal (`F_SETOWN`, `F_SETOWN_EX`, `F_SETSIG`), no leases, no
  directory notification. `ioctl` refuses socket, wireless and
  inode-flag commands (`FIOSETOWN`, `SIOCSPGRP`, `SIOCGIFCONF`,
  `FS_IOC_SETFLAGS`, …). `fallocate` takes mode 0 only. Six new isolation
  probes check these inside real workers.
- A disk rail for worker scratch: while the scratch filesystem is under the
  disk free floor (space or inodes), a session whose scratch holds more
  than 1 GiB or 100,000 files ends, and its scratch is removed (audit
  `rail_hit`, rail `disk`). reflopd checks the floor twice a second.
- The audit log is bounded (ADR-187): a record holds at most 16 KiB (longer
  texts are cut); each Guest's records come from a bucket that holds 2000
  and refills at 200 a second, apart from session opens and ends, executes,
  disconnects, checkpoints, and the Owner's and rails' records; and while
  the disk is under its free floor only the Owner's and rails' records,
  kills, the watchdog's, session ends and evictions, pairing and allowance
  changes, pause and resume, and records with no Guest identity (before
  authentication) are written (ADR-187 lists them). What is
  left out is counted in an `audit_dropped` record once a minute. The audit reader
  skips a line too long to read instead of stopping. reflopd keeps the last
  64 KiB of a worker's error output, logs at most 200 of its lines every
  10 seconds, and cuts a worker's fatal message to 2000 characters.
- `reflopd doctor` and `reflopd status` show when weak isolation is
  accepted, in the config or in the service unit (GH#367, ADR-186).
- `reflopd selftest --security` fails its Landlock check on a kernel
  without Landlock (it printed `ok … (abi 0)`), and checks the worker's own
  user and network namespaces and cgroup (GH#367).
- The sandbox helper marks inherited descriptors close-on-exec instead of
  closing them before `exec`: closing the Go runtime's own epoll descriptor
  could kill the helper, and the worker did not start (GH#367).
- The isolation probes start their workers through reflopd's own
  `spawnWorker` as a Guest's, run for every PR that touches reflopd or the
  worker, and each must succeed with no sandbox: probes that file
  permissions or Yama blocked anyway were replaced (GH#367).

## 0.9.3 (2026-12-21)

### Upgrade notes

- One Guest may hold at most 32 connections at once
  (`[limits] max_connections_per_identity`), and an authenticated connection
  with no session and no event subscription closes after 5 minutes without
  a request. The Python client pings every 30 seconds, so it is not affected.
- After `reflopd pause --now` (or auto-yield's suspend), new GPU sessions are
  refused and uploads to GPU sessions wait until `reflopd resume`.
- Device-memory, FLOP and wall-clock quotas now reach running sessions when
  reflopd reloads.
- `execute_wall_ms` counts an execute's GPU work too: an execute near the
  limit may be ended where it was not before.

### Security

- reflopd no longer decodes graphs, executes, uploads, fetches, frees,
  reseeds and fence clears: it forwards them to the worker as the Guest
  encoded them, and the worker decodes and checks them in its own cgroup
  (ADR-181). Any other request is decoded only when its decoded form stays
  within 4 × its bytes plus 1 MiB, and before authentication only Hello,
  Pair and Authenticate are decoded. Requests held during a pause are
  counted by the memory they hold. A connection that stops sending in the
  middle of a frame is closed after 30 s. reflopd's own work per execute
  drops from about 11 µs to under 1 µs.

- A Guest frame of exactly `max_frame_bytes` reaches the worker: the worker
  reads the few bytes reflopd's wrapper adds. It used to refuse the frame
  and end the session.

- One Guest may hold at most `[limits] max_connections_per_identity`
  connections at once (32 by default; ADR-182); a connection past it is
  refused with `ERROR_BUSY`. Connections that have not authenticated hold at
  most half of `max_connections`, and when they do the oldest is closed for a
  new one; the 16 per source now count an IPv6 /64 as one source. A connection with no session and no event
  subscription is closed after 5 minutes without a request (the Python
  client pings every 30 s). The failed-handshake audit limiter keeps a
  bounded table. Public keys of small order are refused at pairing, at
  `reflopd invite --via ssh --key` and at authentication.

- A failed allocation ends another Guest's detached session only when
  reflopd measures the GPU as nearly full, and at most once per 30 s for
  one Guest's failures (ADR-183). An allocation refused by a session's own
  memory fraction or quota no longer ends other sessions.
- `max_sessions` counts sessions still starting, so opens sent at once
  cannot pass it.
- After `pause --now` or auto-yield's suspend, new GPU sessions are refused
  with `ERROR_PAUSED` and uploads to GPU sessions are held until resume.
  A plain `pause` holds every session request but uploads, as before.
- Device-memory and FLOP quotas set while a session runs reach its worker
  at the next reload; they used to bind only sessions opened later.
- With auto-yield on, a Guest's worker that is still starting no longer
  counts as the Owner using the GPU.

- `execute_wall_ms` counts the GPU work of an execute that is answered once
  its kernels are queued: a CUDA worker times each execute's GPU work and
  ends its session past the limit (ADR-184). It used to see only the time
  until the reply.
- A session ended with `reflopd kill`, revoke, unpair or CloseSession can no
  longer be recovered while its checkpoint is being deleted.
- `reflopd stop` ends every session at once and, after 10 s, closes every
  connection, so a Guest reading a large reply slowly no longer holds up
  the shutdown (or keeps other sessions' RAM checkpoints from the disk).
- Workers are signalled through a pidfd, or by number only while they
  cannot have been reaped, and the suspend helper gets a worker's pid only
  while it cannot be reaped.
- Fixed a data race between finishing a RAM checkpoint and a session
  ending at the same time.

## 0.9.2 (2026-12-21)

### Security

- `torch.linalg.lu_solve` checks its pivots on every device: each must be
  in `[1, n]`, or the call is refused with an index-out-of-bounds error
  before the kernel runs (ADR-178). PyTorch checks them only in its CPU
  kernel. Pivots from `torch.linalg.lu_factor` are always in range, so
  programs that pass them run as before.

- The worker refuses or adjusts inputs some PyTorch kernels mishandle,
  before the kernel runs (ADR-179):
  - `_pdist_forward` with a later dimension of size 0 is refused (rank 3
    and more is otherwise still accepted, as PyTorch accepts it);
  - `binary_cross_entropy` requires its target to broadcast to `self`, as
    its backward already did;
  - on CUDA, `grid_sample` under zeros padding clamps grid coordinates that
    lie past the input to a value still past it, with the same results;
  - the CPU flash attention kernels get contiguous inputs;
  - a CPU generator state is refused when its draws would leave the
    generator's state words;
  - the fused Adam, AdamW and Adagrad steps (`state_steps`) must be float32,
    as PyTorch's fused optimizers keep them.

- The release check before signing compares each reflopd archive byte for
  byte with the archive the tag builds, as it already did for the wheel and
  the sdist (ADR-180). Before, it compared the files GNU tar extracted from
  it. `reflopd update` reads an archive only in the layout the release
  build writes. Files in the archives now belong to `root:root` and carry
  the commit time. `pypi.yml` checks out the release's tag
  (`refs/tags/`), and the release job restores no cache.

- `reflopd update --force` no longer installs a "latest" release older than
  the running reflopd; `--check` and `reflopd update` say when the latest
  release is older. Downgrade with `reflopd update --version vX.Y.Z`
  (ADR-180).

- reflopd and libreflop are built with Go 1.27.5 (was 1.27.4), which fixes
  four standard-library advisories that `govulncheck` reports as called:
  GO-2026-7038 (`encoding/json`), GO-2026-7049, GO-2026-7051 and
  GO-2026-7052 (`net/http`) (#363).

## 0.9.1 (2026-12-19)

- The flush at the end of an optimizer step (GH#329) finds the optimizer's
  sessions again when a parameter is replaced inside a parameter group's list
  (`params[1] = q`); it used to notice only a new list or new ends, so it could
  flush a session the optimizer no longer used (#329 follow-ups, ADR-177).
  Loops that read every few steps keep their step-end flushes: measured on an
  RTX 5070, sending each period as one graph was 9-19 % slower at reads every
  20-50 steps. The Guest guide now says when a cut step is flushed.

- The worker refuses at binding an execute that binds one non-contiguous
  tensor to an input a node reads directly and to another input read only
  through `as_strided` (#345, ADR-176). A node that wrote the first input
  was not seen by the `as_strided` read later in the same graph, which
  returned the old values. Only a hand-built request could send it: the
  Python client binds a handle once per graph.

- Eager steps spend less time in reFLOP's `__torch_function__`: attribute
  reads and writes that create no tensor (`p.grad`, `.shape`, `.dtype`,
  `dim()`, ...), most of its calls in a training step, skip its session
  work unless the session is guarded (ADR-175).
  Against 0.9.0's client (RTX 5070, shuffled A/B): BiLSTM -4.7 %, GRU
  -2.5 %, LSTM -1.9 %, ResNet-18 -1.8 %, U-Net -1.7 %; -1.4 % over 11
  workloads, none slower.

- Eager steps are about 1-4 % faster on short steps than in 0.9.0 (LSTM
  -3.9 %, CNN -2.2 %, LoRA MLP -2.0 %, ResNet-18 -1.4 %; RTX 5070, shuffled
  A/B against the previous client). The client builds the signature of
  `Tensor.backward` once instead of on every backward, and clears a stray
  conjugate or negative bit from an op's outputs in the same pass that
  wraps them instead of a second one. Both costs came in with 0.8.3
  (GH#254, GH#267); `benchmark/client-ab` found the slowdown.

- reflopd tells a Guest whose client is too old for it to update, instead
  of letting it fail (#356, ADR-174). Clients older than 0.8.6 could not
  connect to reflopd 0.8.6 or newer: they refused the GPU properties that
  0.8.6 added to the handshake, with "server message has unknown fields".
  reflopd now answers such a client's first message with
  "[UNSUPPORTED_VERSION]: this reflop client (0.8.2) is too old for this
  server, which needs 0.8.6 or newer. Update it with `reflop update` or
  `pip install -U reflop`, then try again.", which clients already
  released show, and logs the version it refused. libreflop older than
  0.8.6 gets the same. The client's own unknown-fields error now also says
  to update.
  
- New benchmark study `benchmark/client-ab`: eager training steps with
  two releases of the Guest client side by side, each against its own
  release's reflopd, in shuffled rounds with a same-release control.
  Between 0.8.2 and 0.9.0 the eager step time rose by about 1-6 % on
  short steps (CNN, recurrent models, LoRA MLP, attention; +1.9 % over
  all workloads) and by about the noise on GPT, U-Net and ResNet-18.

- The benchmarks were run again on 0.9.0 (RTX 5070): the README charts
  (training by model, Qwen2.5 LoRA, the projection for larger models),
  `benchmark/per-latency`, `benchmark/llm-lora`,
  `benchmark/overhead-breakdown` and `benchmark/upload-overlap`, with the
  figures in GUEST_GUIDE and OWNER_GUIDE. The per-latency and LoRA studies
  ran at 1 Gbit/s (the README charts) and again at 10 Gbit/s, which gave
  the same results. The LoRA study now runs every model at batch 2.
  Qwen2.5 LoRA with `reflop.gcapture` keeps 74–85% of native speed at a
  100 ms round trip for 1.5B and 3B (3B: 85%, was 76% under 0.8.2), mostly
  from grouped-query attention running on the server's attention op since
  0.8.3. "Other GPUs" (Modal) was not rerun.

- The live suite ran on 0.9.0 with Guest and Owner on one machine, and is
  published as `benchmark/report/2026-12-18-0.9.0-local` (1093 pass, 137
  documented failures, 3 skips, no failures), including all 499 calls of
  the `reflop run` review (a16).

## 0.9.0 (2026-12-18)

- Under `reflop run`, more PyTorch CUDA calls work (GH#316, ADR-167):
  - `torch.cuda.set_per_process_memory_fraction()`,
    `get_per_process_memory_fraction()`, `caching_allocator_enable()` and
    `caching_allocator_disabled()` act on your session's own worker, as in
    a CUDA process of your own.
  - Calls that show the whole GPU or keep it busy now work when the Owner
    allows them for you with the new `reflopd allow` command, and say what
    to ask for when not: `gpu-info` gives `torch.cuda.mem_get_info()`,
    `torch.accelerator.get_memory_info()` and the NVML telemetry calls
    (`utilization()`, `memory_usage()`, `temperature()`, `power_draw()`,
    `clock_rate()`, `device_memory_used()`, no `nvidia-ml-py` needed), and
    `sleep` gives `torch.cuda._sleep()`. Nothing is allowed by default.
  - Owners: `reflopd allow <guest> gpu-info` and `reflopd disallow`, or an
    `[allow]` table in `reflopd.toml`. `gpu-info` shows that Guest when the
    GPU is busy and how much memory every process holds; turn it on for a
    Guest you trust with that, or on a GPU nobody else uses. Changes and
    each session's first use are in `reflopd audit`. If the running
    reflopd cannot apply a change, the command says so. `reflopd users
    delete` also removes the Guest's allowances. See "Allowing more to a
    Guest" in the Owner guide, which also says how to go back to an older
    reflopd.
- Under `reflop run`, `torch.cuda.tunable` (TunableOp) works, with its
  `torch._C` bindings, `tune_gemm_in_file()` and the `PYTORCH_TUNABLEOP_*`
  variables (GH#316, ADR-168). Turning it on needs the Owner's new `tuning`
  allowance (`reflopd allow <guest> tuning`), because tuning holds the GPU;
  the other settings work for everyone. Results files stay on your machine:
  reFLOP writes them when your program ends, as PyTorch does, with a
  `<file>.reflop-sig` file beside them, and `read_file()` loads only results
  the Owner's workers found for you (plus `Default` records), since a
  solution name is an algorithm setting the Owner's cuBLASLt would run. The
  cuBLAS and cuBLASLt workspace sizes (`torch._C._cuda_setCublasWorkspaceSize()`
  and the rest) and `torch.backends.cudnn.benchmark_limit` work too and
  count toward the Owner's memory quota, as do the copies TunableOp makes
  while it tunes. `mgpu_tune_gemm_in_file()` stays unsupported.
- Under `reflop run`, PyTorch's memory history and snapshots work on your
  session's worker (GH#316, ADR-169): `torch.cuda.memory._record_memory_history()`,
  `_snapshot()`, `_dump_snapshot()` (for pytorch.org/memory_viz),
  `memory_snapshot()`, `_set_memory_metadata()`, `_annotate_tensor()` and
  `torch._C._cuda_attach_out_of_memory_observer()`. The frames are your
  program's own Python lines and stay on your machine; the Owner sends
  addresses shifted per session and none of its own stacks or paths. The
  whole GPU's free memory in out-of-memory reports is 0 unless the Owner
  allows you `gpu-info`. `torch.cuda.MemPool()` and `use_mem_pool()` make
  and use real pools of your worker's allocator. No allowance is needed:
  these show and change only your own worker. The calls that take native
  pointers or restore the allocator's pool state
  (`_cuda_getCheckpointState`, `_cuda_setCheckpointPoolState`,
  `_cuda_checkPoolLiveAllocations`, `_cuda_annotateMemory`,
  `_cuda_allocationTraceback`) stay unsupported by policy (#327).
- Under `reflop run`, CUDA green contexts work (GH#316, ADR-170):
  `torch.cuda.green_contexts.GreenContext` with `num_sms`, an
  `SMPartition` or a workqueue scope, `GreenContext.split()`, `Stream()`,
  `sm_count`, `sm_partition`, `max_workqueue_concurrency()`, the
  deprecated `set_context()` and `pop_context()`, `SMPartition.from_device()`
  and `split()`, `is_localization_supported()` and
  `get_num_locality_domains()`. They are real green contexts of your
  session's worker: ops on a context's stream run on its SMs only, still in
  the order your program submits them (replays of `torch.cuda.graph()`,
  `reflop.capture` and `reflop.gcapture` run on all SMs). No allowance is
  needed. The Owner's
  CUDA driver decides what is available, with PyTorch's own errors. Since
  the driver keeps a context's memory until the worker exits, a session
  makes contexts with at most 64 different settings.

- `torch.Generator(device="cuda")` under `reflop run`, and
  `torch.Generator(device=<reflop device>)`, make a generator of your
  session's worker (GH#316, ADR-171). Random ops given it draw on the
  Owner exactly what the same generator draws on that device natively, and
  its methods (`manual_seed()`, `get_state()`, `set_state()`,
  `clone_state()`, the graph-safe and offset calls) act on the Owner.
  Checkpoints keep their states for `reflop.recover()`, and
  `torch.cuda.CUDAGraph.register_generator_state()` takes them, and
  `torch.randint` and `random_(low, high)` draw from them (a new opset op,
  `aten.randint.low_generator`). Ops reFLOP runs on your CPU (`randperm`,
  `cauchy_`, `log_normal_`, `geometric_`, `poisson`, `randint_like`),
  `random_()` without bounds and `random_(low, None)` on an int64 tensor
  refuse such a generator, and an op on your CPU raises PyTorch's
  `RuntimeError` for it, as natively. A session holds at most 1,024. They
  used to raise `ReflopError`.

  These need reflopd and the client from this release.
- `is_conj()`, `torch.is_conj()`, `resolve_conj()` and `view_as_real()` on
  a `conj()` view of a reFLOP tensor behave as PyTorch's conjugate bit makes
  them, and `as_strided` on the `conj()` of a whole tensor gives PyTorch's
  values instead of raising (GH#316, ADR-172). Before, `is_conj()` was
  always `False`.
- Under `reflop run`, `torch.backends.cuda.can_use_flash_attention()`,
  `can_use_efficient_attention()` and `can_use_cudnn_attention()` on CUDA
  tensors say whether the Owner's worker runs that attention kernel for the
  params (GH#316, ADR-172). The Owner reports which fused kernels its GPU
  runs (with several GPUs, only if all run the same ones); an older
  reflopd's answer is `False`, and so is a server CPU session's.
- `F.scaled_dot_product_attention` with a `torch.nn.attention.bias`
  causal mask (`causal_upper_left`, `causal_lower_right`) on reFLOP tensors
  gave wrong values: the mask's uninitialized buffer was sent. It now runs
  as `is_causal=True` or with the materialized mask.
- Under `reflop run`, `torch.profiler.profile` with CUDA activity and
  `torch.autograd.profiler.profile(use_device="cuda")` record the Owner
  worker's kernels while they profile (GH#316, ADR-173): they join the
  profile as CUDA events, in `key_averages()` and in
  `export_chrome_trace()`. `torch.cuda.profiler.start()`, `stop()` and
  `profile()` do nothing. They used to raise `ReflopError`.
- Under `reflop run`, the private bindings behind limited CUDA calls
  (`torch._C._cuda_memoryStats`, `_cuda_hostMemoryStats`,
  `_cuda_getCurrentRawStream`, `_cuda_getStreamFromExternal`, the BLAS and
  solver handles, `_cuda_ipc_collect`, the raw and custom allocators,
  `_cuda_init` and the jiterator launcher) and
  `torch.cuda._sanitizer.enable_cuda_sanitizer()` raise `ReflopError`, as
  their public calls do, and `TORCH_CUDA_SANITIZER` is ignored with a
  warning. They used to run on your own CUDA runtime: they returned your
  machine's values, raised CUDA errors, crashed
  (`_cuda_cudaCachingAllocator_raw_alloc`), or, for the sanitizer, checked
  nothing. `torch.quantize_per_tensor`, `quantize_per_tensor_dynamic` and
  `quantize_per_channel` on a reFLOP tensor now name issue #327 like the
  other quantized calls.
- The live benchmark has a section for every PyTorch call of the
  `reflop run` compatibility review (GH#330, `a16_torch_calls`): each
  supported call must give PyTorch's result and each limited one must
  fail as documented.
- Sparse, nested and quantized tensors on the reFLOP device stay
  unsupported, now by policy (#327), and the error links the issue.
- `x.random_(low, None)` and `random_()` on a reFLOP tensor drew from the
  wrong range or failed: floating-point tensors drew up to 2**24 or were
  refused, `random_()` on a float raised `AttributeError`, and int64 and
  bool tensors raised. They now draw up to the largest integer the dtype
  holds exactly, inclusive, as PyTorch does, except on int64, which draws
  up to 2**63 - 2.
- A random op whose result your program dropped before it was sent
  (`torch.rand(4, device="cuda")` on a line of its own, or a dropout output
  nothing read) did not run, so the generator did not advance and later
  draws differed from native PyTorch. Random ops now always run (found by
  the GH#330 benchmark).
- `random_(low, high)` on a non-contiguous reFLOP tensor (a transpose or a
  permute) put the draws in other elements than PyTorch does; it now
  fills the tensor in its memory order, as PyTorch does.

## 0.8.9 (2026-12-17)

- `reflop run` works with PyTorch 2.16 (GH#343). PyTorch 2.16 removed
  `torch.jit.load`, which the shim wrapped when it started, so on 2.16
  `reflop run` printed `shim not installed: module 'torch.jit' has no
  attribute 'load'` and CUDA calls failed in native PyTorch. The shim now
  wraps `torch.jit.load` only where it exists. An in-process session
  (`reflop.device(local=...)`) on PyTorch 2.16 still refuses `torch.arange`
  with a complex dtype and `huber_loss`'s backward with mixed float32 and
  float64 arguments, as Owners, which run PyTorch 2.15, do (ADR-166).

- A convolution whose weight was a stored tensor of shape `[N, C, 1, 1]`
  with channels-last strides (`[C, 1, C, C]`) failed with
  `[INTERNAL/E3_EXECUTE] ... output has strides ..., validated ...`
  (GH#340, ADR-165). Such a tensor counts as contiguous, but the
  convolution read it as channels-last and wrote its output in a layout
  the server had not checked. It happened on any Owner, for example for
  `x.permute(0, 3, 1, 2).clone()` used as a weight, and on PyTorch 2.11 in
  in-process sessions (`reflop.device(local=...)`) when training a model
  whose last layer is a 1x1 convolution, as PyTorch 2.11 reports the
  weight's gradient with those strides. The server now gives such a
  tensor the strides of a new contiguous tensor, without copying it, and
  on PyTorch 2.11 the client records the gradient strides native PyTorch
  gives. No wrong values were returned. The fix is in the server: Owners
  update reflopd to 0.8.9.

- The client now requires PyTorch 2.10 or newer, the oldest version it
  works with (GH#337). It declared 2.6, so pip and uv would install it next
  to PyTorch 2.6–2.9, and then `import reflop` failed with an `ImportError`
  for a private PyTorch function that did not say which PyTorch it needed.
  With an older PyTorch already installed, `import reflop` now succeeds,
  `reflop.device()` raises a `ReflopError` that names the version it needs,
  and `reflop doctor` reports the failure. Before 2.10, PyTorch cannot
  register a device backend from Python, so supporting 2.6–2.9 needs native
  code; `research/older-pytorch` plans it. Three things failed on PyTorch
  2.10–2.12 and are fixed: on a deterministic session `F.max_pool3d` raised
  an `AttributeError` (it now runs the fused kernel, as native PyTorch of
  those versions does), `torch.cuda.get_arch_list()` under `reflop run`
  raised for an Owner older than 0.8.6 on a CPU-only PyTorch (it now returns
  `[]`), and a pinned `DataLoader` under `reflop run` raised on 2.10 (its
  batches now stay in pageable memory, as on newer PyTorch). CI also runs
  the client tests on PyTorch 2.10, so a change that breaks the oldest
  supported version is caught.

- `reflop run` supports `torch.compile` (GH#316, ADR-164), with any
  backend, as a decorator, through `torch.compiler.compile()` and through
  `nn.Module.compile()`. Dynamo traces the function as on a GPU (guards,
  recompiles, graph breaks, `fullgraph=True`), and a graph that holds tensors
  of the CUDA device runs through reFLOP as the uncompiled code would, so it
  gives the results of eager PyTorch and no speedup. Inductor, the default
  backend, generates code only for functions that use CPU tensors alone; the
  Owner never receives compiled code. Before, enabled `torch.compile` raised
  `ReflopError` under `reflop run`. Needs an Owner running reFLOP 0.8.6 or
  newer.

- A training loop that never reads a value back (no `.item()` or `.cpu()`)
  is about 3–5x faster (#329, ADR-163). Its work used to be sent every
  20,000 operations, cutting the steps at a different point each time, so
  every send was a graph the server had to check and compile from scratch.
  It is now sent at the end of an optimizer step once 300 operations are
  pending (`REFLOP_STEP_FLUSH_NODES`), so every send repeats a graph the
  server already has. On an RTX 5070, a small MLP step went from 5.8 to
  1.1 ms with SGD and from 8.8 to 1.9 ms with Adam. Loops that read a value
  every step are unchanged.

- `reflop run` supports CUDA graphs (GH#316, ADR-162):
  `torch.cuda.CUDAGraph`, `torch.cuda.graph()`,
  `torch.cuda.make_graphed_callables()`, `torch.accelerator.Graph`,
  `graph_pool_handle()`, `is_current_stream_capturing()`, the graph
  lifecycle hooks, `debug_dump()` and `get_graph_data()`. A capture records
  the work without running it and sends it to the Owner as one graph; each
  `replay()` runs it with a single request, reading the graph's inputs as
  they are then and writing every tensor the capture wrote, as on a GPU. A
  whole training step with a `capturable=True` optimizer can be captured.
  Reading a value or synchronizing inside a capture raises `ReflopError`.
  Debug data describes the reFLOP graph the Guest built, not the Owner's CUDA
  kernels, and graph annotations behave as on a machine without
  `cuda-bindings`. Owners need no update.

- Under `reflop run` with PyTorch 2.15, `Adam.step()` and the other
  optimizers that check for CUDA graph capture work. Each `step()` asks the
  current CUDA stream whether it is capturing, and on the logical stream that
  question raised a CUDA error (`ReflopError` before 0.8.8) (#333).

- Under `reflop run`, `torch._C._cuda_clearCublasWorkspaces()` returns
  without doing anything, as it would on the Owner's worker, which keeps no
  cached cuBLAS workspaces (GH#316, ADR-161). Before, it raised
  `AttributeError` on a Guest whose PyTorch has no CUDA, such as macOS.

## 0.8.8 (2026-12-16)

- `reflop run` supports CUDA streams and events (GH#316, ADR-160).
  `torch.cuda.Stream`, `torch.cuda.stream()`, `current_stream()`,
  `set_stream()`, `wait_stream()`, `wait_event()`, `record_stream()` and
  `torch.cuda.Event` with `record()`, `query()` and `synchronize()` work, as
  do `torch.Stream(device="cuda")`, `torch.Event(device="cuda")` and
  `torch.accelerator.current_stream()`. The session's worker runs every
  stream's work in the order the program sent it, so a program that orders
  its streams gets the same results as on a GPU, without overlap.
  `Event(enable_timing=True)` is recorded on the Owner's GPU and
  `elapsed_time()` reports the GPU time between two events. `query()` and
  `synchronize()`, like `torch.cuda.synchronize()` under the shim, report
  work as done once the Owner has answered for it, which can be before the
  GPU finishes, so a Guest clock read after them is not GPU time. Owners
  need the new reflopd for timing events. The CUDA allocator statistics stay
  unsupported on purpose (#327).

- Under `reflop run`, `torch.cuda.get_rng_state()`, `set_rng_state()`, the
  allocator resets and `empty_cache()` no longer hang when a
  `reflop.gcapture` guard has failed and its call is still to run again.
  Since 0.8.6 they could wait for the session lock that the rerun's backward
  needed (ADR-160).

## 0.8.7 (2026-12-15)

- A process forked while a reFLOP session is open no longer uses the
  parent's session. Before, the child could break the parent's connection,
  free the parent's tensors or close its session at exit. Now the child
  gets `ReflopError` when it uses the parent's session or its tensors, and
  `reflop.device()` in the child opens a session of its own. Fork-start
  `DataLoader` workers that do CPU work are not affected (GH#325, ADR-159).

## 0.8.6 (2026-12-15)

- `reflop run` raises `ReflopError` before unsupported CUDA runtime calls
  reach the Guest driver. `torch.compile` fails before Dynamo traces the
  model and honors `disable=True`. CUDA allocator, stream, event, graph,
  RNG-state and other runtime calls now explain the compatibility limit.
  reFLOP tensors also reject local pointers and DLPack sharing (GH#319,
  ADR-155).

- `reflop run` supports the CUDA setup calls it used to reject.
  `torch.load(map_location="cuda")` places a checkpoint's dense tensors on
  reFLOP and keeps shared storage, views, tied weights and parameters.
  `DataLoader(pin_memory=True)` yields unpinned batches.
  `torch.cuda.get_device_properties()` reports the Owner GPU's static
  hardware properties, such as the SM count and cache sizes, but not its
  UUID or PCI ids. Owners need the new reflopd to report the extra
  properties (GH#316, ADR-156).

- `reflop run` supports more CUDA calls that have a meaning on one logical
  device (GH#316, ADR-157). CUDA build queries such as
  `torch.backends.cudnn.version()`, `torch.cuda.get_arch_list()` and
  `torch.cuda.nccl.version()` describe the Owner's worker. Legacy types
  such as `torch.cuda.FloatTensor` construct reFLOP tensors and work with
  `tensor.type()` and `torch.set_default_tensor_type()`. `torch.cuda.comm`
  and `torch.nn.parallel` broadcast, scatter, gather and replicate work on
  the one device. `torch.cuda.set_sync_debug_mode()` reports operations
  that wait for the server. NVTX markers, `torch.cuda.check_error()`, the
  private device bindings such as `torch._C._cuda_getDeviceCount()` and
  `torch.cuda._lazy_init()` also work. A process forked with a session open
  gets PyTorch's forked-subprocess error instead of the parent's
  connection. Owners need the new reflopd to report their CUDA build.

- `reflop run` supports the CUDA RNG state and the allocator calls that need
  no answer from the Owner (GH#316, ADR-158). `torch.cuda.get_rng_state()`,
  `set_rng_state()`, their `_all` forms and
  `torch.accelerator.random.get_rng_state()` read and set the state of the
  session's generator on the Owner, so restoring a state replays the same
  draws. Each such call waits for the Owner, like `.item()`.
  `torch.cuda.reset_peak_memory_stats()` and the other resets,
  `torch.cuda.empty_cache()` and `torch.cuda.get_allocator_backend()` act on
  the session's own worker without waiting. Allocator statistics such as
  `torch.cuda.memory_allocated()` still raise: each read would be a round
  trip to the Owner. Owners need the new reflopd.

## 0.8.5 (2026-12-15)

- `reflop run` accepts CUDA device queries and guards, the CUDA default
  device, CUDA RNG aliases and one-device `DataParallel`. Device factories and
  transfers map CUDA on Python threads, and invalid CUDA ordinals raise a
  reFLOP error. The Guest guide links to the remaining compatibility limits
  (GH#316, ADR-153).

- `reflop run` raises reFLOP errors for explicit CUDA checkpoint destinations,
  pinned DataLoaders and full CUDA device properties. The messages point to
  CPU checkpoint loading, `pin_memory=False`, and supported device queries
  (GH#316, ADR-154).

## 0.8.4 (2026-12-14)

- `reflop.recover()` works on a session that is still running: it goes
  back to the last checkpoint, the whole session and the Guest-side state
  with it (GH#214, ADR-152). Use it when a failed request lost tensors it
  was updating in place, which before could only be loaded from a named
  snapshot or created again. If the Owner holds no checkpoint, or cannot
  write it to disk before the worker ends, reflopd refuses the new
  `CloseSession.require_checkpoint` and the session keeps running. While
  lost tensors are still held, checkpoints are skipped, so a recovery does
  not land on one that lacks them. The lost-tensor errors now name
  `reflop.recover()`. Needs the updated reflopd.

- `reflop.fetch` downloads tensors inside nested dicts, lists and tuples,
  so `torch.save(reflop.fetch(opt.state_dict()), "opt.pt")` saves an
  optimizer's state. It used to download only the top level and return
  the optimizer's moments still on the server. With a path, a nested dict
  now raises `TypeError` instead of writing a file without its inner
  tensors (ADR-151). The Guest guide shows how to move a run to another
  Owner: resume on the first, download the state, load it on the second
  (GH#164).

- `reflopd selftest --security` names each extra socket when it fails "only
  the two inherited sockets are open": the fd, family, type, state, and
  bound path or addresses, read from `/proc` (GH#241, ADR-150). Under
  gVisor it is the CUDA driver's `@cuda-uvmfd-…` listener. The Owner
  guide now says that gVisor-based hosts such as Modal and GKE Sandbox
  lack Landlock and reflopd's seccomp check, and that
  `--accept-weak-isolation` there is for testing, not for serving Guests.

- `reflop update` installs the wheel with uv in any venv when uv is on
  PATH, activated or not. In a venv made by `uv venv`, which has no pip,
  `.venv/bin/reflop update` used to fail with "No module named pip" after
  downloading and checking the wheel (GH#271). With neither uv nor pip,
  it now says so before it downloads anything.

- The release workflows, `install.sh` and `reflop update` find a
  pre-release's Python files (GH#280, ADR-148). The build names
  v0.9.0-rc1's Python files `reflop-0.9.0rc1-…` (PEP 440), while
  `release.yml`, `pypi.yml`, `install.sh` and `reflop update` looked for
  `reflop-0.9.0-rc1-…` and failed. A pre-release tag must now be
  `vX.Y.Z-aN`, `-bN` or `-rcN`. `release.yml` refuses any other tag before
  it creates a draft, and `install.sh` and `reflop update` refuse it too. No
  pre-release has shipped, so no published release is affected.

- The reFLOP GitHub App labels external PRs by changed paths, flags changes
  that need code owner review, and suggests earlier issues for an issue and
  earlier PRs for a PR. When an
  external PR has no open issue link, the bot comments to ask for one or for
  a new issue, and a separate job converts the PR to a draft; the bot never
  closes it. Linked PRs keep their ready or draft state. CodeRabbit reviews
  start after GitHub starts PR CI.

## 0.8.3 (2026-12-13)

- Complex ops that run on the client CPU (such as `torch.polar` and the
  fallbacks) read conjugate views correctly. They read the memory without
  the conjugation before (GH#264).

- `reflop.capture` and `reflop.gcapture` record again when an argument's
  `requires_grad` or reFLOP device changes, or when grad mode,
  `torch.inference_mode()` or `torch.autocast("reflop")` changes. They
  replayed the old plan before (GH#265). A call with a CPU argument made
  under `torch.inference_mode()` runs eagerly.

- `pack_padded_sequence` of reFLOP tensors keeps `batch_sizes` on the CPU,
  as PyTorch does, so `pad_packed_sequence` and packed RNNs work (GH#266).

- Fixes to recording (GH#267, ADR-142): `masked_select` of 0-d tensors;
  writes through `expand` views that broadcast nothing and through
  `unfold` or `as_strided` views of a slice; views of a conjugate result
  such as `lu_solve(adjoint=True)`; `_batch_norm_with_update`; and
  `torch.autocast("reflop")` now promotes mixed inputs of `dot`,
  `addcmul`, `atan2` and the rest of CUDA's promote list, in any argument
  order, leaving CPU tensors uncast. A write through
  a view whose elements overlap raises PyTorch's "single memory location"
  error instead of giving a wrong value.

- `reflop.dataset(name, device=...)` and `reflop.numerics` take an index,
  a string such as `"reflop:1"` or a `torch.device`, and raise
  `ValueError` for any other device. `reflop.dataset` used session 0 for
  an index or a string before (GH#272).

- reflopd no longer leaves a session attached to a connection that was
  closed while the session opened or resumed, where the TTL never ended
  it. It also ends a session opened while its identity was being revoked
  (ADR-141).

- `reflop.recover()` works after a dropped connection: it ends the
  session that waits on the server, keeping its checkpoint, and recovers
  it into a new one. A failed `recover()` can be retried (GH#268).

- After an idle drop, a reconnect that cannot reach the server raises
  `reflop.SessionLostError` with the cause, and the next request tries
  again. Requests from other threads wait until the session is resumed
  (GH#269).

- A `reflop.resume` that fails after taking over the earlier run leaves
  no object on the closed session's handles, and a damaged copy in the
  directory raises `ReflopError` (GH#270).

- The worker refuses `F.smooth_l1_loss`, `F.huber_loss` and their
  backwards on integer inputs at validation. With integer inputs the CPU
  backward could end the session's worker (ADR-140). A floating input
  with an integer target still runs.

- Memory estimates count `reshape`, `flatten` and `contiguous` as copies
  when their input cannot be viewed (a transpose), as the kernels do. A
  program that relied on the lower estimate may now hit its memory quota
  (ADR-140).

- `torch.conj_physical` of a real tensor no longer lets a later in-place
  update write the tensor's handle (GH#261, ADR-140).

- The backwards of `torch.cdist` and `torch.pdist` refuse a negative or
  NaN `p`, as the forwards do, including a `p` bound from a scalar input
  (GH#262).

- The attention backward on the math path returns zero query gradients
  when there are no keys, with any scale, as PyTorch does. An infinite or
  NaN scale gave NaN (GH#263).

- `F.grid_sample` and its backward on the CPU run float16 and bfloat16
  inputs in float32, and float32 inputs in float64, when PyTorch's 2-d
  kernel cannot index them in their own dtype: a plane over 32768
  elements, a strided grid, or, under border or reflection padding, a
  width or height whose last index rounds up in the dtype (from 260 in
  bfloat16). Those inputs gave wrong results or ended the session's
  worker (ADR-139). Other inputs and CUDA are unchanged.

- The backward of `F.grid_sample` with `padding_mode="border"` or
  `"reflection"` on a grid with NaN or infinite values is refused with a
  runtime-check error on the CPU instead of ending the session's worker
  (ADR-137). Under reflection, so is a value too large to scale to the
  input size in the grid's dtype (float16 overflows near 65504). CUDA is unchanged.

- LoRA training uses the same GPU memory as native PyTorch (GH#254,
  ADR-136). Qwen2.5-0.5B LoRA peaked 420–485 MiB above native; it now
  matches (4707 MiB at batch 4 with gradient checkpointing, eager and
  captured) and steps are faster (captured 352 → 266 ms). The worker frees
  an output nobody reads (dropout masks under activation checkpointing)
  as soon as its node has run. `F.scaled_dot_product_attention` with
  `enable_gqa=True` runs on the server's attention op instead of PyTorch's
  math decomposition. With torch 2.13 or later, non-reentrant activation
  checkpointing (`torch.utils.checkpoint(..., use_reentrant=False)`, the
  transformers default) works with attention: the recompute in the
  backward used to take another path than the forward and failed.

- reflopd fixes (GH#273–GH#279, GH#281; ADR-138):
  - A `usage.json` cut short by a crash no longer stops reflopd from
    starting. It is moved aside as `usage.json.unreadable-<time>` and usage
    is rebuilt from the audit log, as when the file is missing, and the
    daemon logs where it went. The ledger is written atomically. If the
    audit log cannot be read in full, reflopd does not start and leaves the
    file in place. A ledger from a newer reflopd is refused and never moved.
    Two recoveries in the same second keep both copies, and copies are
    deleted after `[audit] retention_days`.
  - A dataset manifest whose shard counts wrap a 64-bit sum to
    `num_samples` is refused.
  - `quota set`, `rails set` and `checkpoints on|off` start from the values
    in force. They used to start from the defaults and drop a value set only
    in `reflopd.toml`. `quota set` with every quota `unlimited` now also
    overrides a quota from `reflopd.toml`; `quota clear` removes what
    `quota set` stored and says when `reflopd.toml` still sets a quota.
    `rails set` needs `--force` only for a value below the default and
    lower than the current one, compared as numbers.
  - `runtime prune` keeps every runtime a running reflopd uses (it holds a
    lock on a marker file next to it) and the one
    `REFLOP_RUNTIME_VARIANT`, `[devices] cuda` or the installed service's
    `--variant` and `--gpu` pick. It refuses to remove every runtime without
    `--force`.
  - `sudo reflopd --system update` replaces the Level 1 service binary in
    `/usr/local/lib/reflop`, installs the runtime the new release pins as
    the `reflop` user, and restarts the service. It used to run as `reflop`
    and fail. The runtime is the one `serve` picks for the GPUs the service
    serves; `runtime install` has a new `--gpu` flag for the same choice. If
    the runtime install or the restart fails, or the new version is not
    serving within two minutes, the old binary is put back and restarted. `update --check --version X` reports an update only when X is
    newer.
  - A worker killed by the cgroup's memory limit is reported as
    out of memory again. The kill count was read after the worker's cgroup
    was removed.
  - `invite --address` takes precedence over `advertise` in `reflopd.toml`.
    An address without a port or with an empty one, or an invite with no
    address at all, is refused before the one-time invite is created. A bad
    `advertise` entry no longer blocks an explicit `--address`.
  - A `[devices] cuda` index that matches no GPU stops reflopd from
    starting, like `up --gpu` does. It used to serve fewer GPUs, or the CPU
    only.

- New ops (GH#240, ADR-135): `torch.sort(..., stable=True)`,
  `torch.bincount` and `torch.histc` run on the server. `bincount` reads
  its output length from the server first, one round trip, as `nonzero`
  does. `histc` on float16 and bfloat16 counts in float32 and casts the
  result back, so it can return counts that differ from PyTorch's CPU
  kernel, which bins in the input dtype. The worker refuses a `histc`
  range that is not finite, that rounds to an empty range in the input's
  precision, or whose width times the bin count overflows, and more than
  2^20 bins (2^40 for float64). Integer inputs to `histc` are refused.

- The benchmarks were run again on 0.8.2 (RTX 5070): the README charts
  (training by model, Qwen2.5 LoRA, the latency projection),
  `benchmark/per-latency`, `benchmark/llm-lora`,
  `benchmark/overhead-breakdown` and `benchmark/upload-overlap`, with the
  figures in GUEST_GUIDE and OWNER_GUIDE. The per-latency and LoRA
  studies ran at 1 Gbit/s (the README charts) and again at 10 Gbit/s,
  which gave the same results. New: `benchmark/per-latency/run.py
  --mbit` caps the link's bandwidth at every round-trip time.
  `benchmark/overhead-breakdown` now keeps only its newest run; earlier
  runs are in git history.

- The live suite ran on 0.8.2 with Guest and Owner on one machine, and is
  published as `benchmark/report/2026-12-13-0.8.2-local` (717 pass, 14
  documented failures, 3 skips, no failures).

## 0.8.2 (2026-12-12)

- A captured step lets go of the small tensors it replaces (each under
  1 MiB, such as LoRA gradients) before it runs, when its previous run
  was long enough that this costs at most 0.1 % of it (ADR-134, GH#210).
  A captured Qwen2.5-0.5B LoRA step at batch 4 peaked at 4741 MiB on an
  RTX 5070; it now peaks at 4707 MiB, the same as native PyTorch, at the
  same step time. Shorter steps keep those tensors until the commit, as
  before.
- The worker copies the BatchNorm running statistics a training step
  writes in one launch at the first BatchNorm node, not one clone per
  tensor at each node (ADR-133, GH#209). ResNet-18 eager steps that read
  every step got 2.5 % faster on an RTX 5070, U-Net 0.9 %. V5 counts
  those copies from the start of the execute.
- The checkpoint and snapshot writer sleeps while it waits for the GPU to
  reach the cut instead of spinning a CPU core (ADR-119 amendment,
  GH#207). With the GPU 390 ms behind, the writer thread used 140 ms of
  CPU instead of 533 ms, at the same wall time.
- Data-dependent shape checks enter `torch.inference_mode` once per
  execute, not once per node (GH#208).
- V5 sizes cuSOLVER's QR workspace (`linalg_qr`, and `svd` and `pinv`,
  which factor through it) by the GPU's compute capability (ADR-113,
  GH#251). The bound had been measured on an RTX 5070 only. On a T4, L4
  and A100 cuSOLVER takes up to 5.7 times that (640 MiB for a 1025x16384
  float32 matrix), so a graph that passed V5 could fail with
  OUT_OF_MEMORY while running; on an H100 and a B200 it took up to 32 MiB
  more. Those three GPUs (sm_90, sm_100, sm_120) keep a fitted bound,
  slightly higher than before; every other GPU gets the larger one
  measured on the T4, L4 and A100.
- `_scaled_mm` gets `self`, `bias` and the scales as contiguous copies and
  `mat2` as a compact column-major copy (ADR-095). On an L4 and an H100
  the FP8 kernels read a sliced `self` or a sliced or expanded `bias` as
  if it were compact: they returned another result, and for an expanded
  `bias` they read past its storage into other memory of the same worker.
  An argument that is already compact is not copied.
  `tests/security/corpus/test_strided_inputs.py` now also passes `mat2`
  with a padded leading dimension. Found on Modal L4 and H100.
- Tests: `test_meta_parity.py` passes on GPUs without FP8 (T4, A100). There
  the worker refuses every float8 tensor before an op's own rule runs, so
  the test no longer expects those rules to refuse a float8 case. The op
  census in `spikes/` used by `tests/e2e/test_models.py` now removes its
  hooks on the client after each run; left in place, they made
  `tests/client/test_sync_trace.py` fail when it ran later in the same
  process (GH#239). `test_outmeta.py` accepts a contiguous bfloat16 3-D convolution
  output on CPUs without oneDNN bfloat16 support, as some CI runners are:
  the worker copies it into channels-last, as it does for float16.
- A channels-last bfloat16 convolution runs on a T4 and other GPUs older
  than sm_80. PyTorch runs it there on its native CUDA kernels, not cuDNN,
  and these return a contiguous result, but the worker and the client
  expected channels-last, so the worker refused the kernel's output. Both
  now take the GPU's compute capability into account (the client reads it
  from the server). Checked on a Modal T4 (GH#237). Before sm_80, a
  channels-last bfloat16 depthwise convolution still fails in cuDNN, as it
  does in plain PyTorch.
- Protocol: `OpenSession.capability_metas` says the client computes output
  layouts from the GPU's compute capability. A client that does not set it
  (0.8.1 and earlier) would expect the wrong layout for those convolutions
  and read their results at the wrong strides, so on a GPU older than sm_80
  the server refuses them for that client and asks it to update reflop.
- `_int_mm` on CUDA is refused in validation unless `self.size(0)` is a
  multiple of 32. cuBLASLt has no int8 kernel for many other shapes, and
  which ones depends on the GPU: a T4, L4 and A100 refused every other
  `self.size(0)`. The worker accepted any `self.size(0)` above 16, so a
  shape such as (33, 32) × (32, 32) failed in the kernel instead of in
  validation. Checked on Modal T4, L4, A100 and H100 (GH#236).
- `tests/modal/` takes `--pytest-args` to run chosen tests instead of a
  named set.
- `reflop.sdpa` in bfloat16 runs on a T4 and other GPUs older than sm_80.
  PyTorch has no memory-efficient attention kernel for bfloat16 there, but
  the worker checked that kernel with float32 only and then used it for
  every dtype, so a bfloat16 call failed with "cutlassF: no kernel found to
  launch". The worker now checks each dtype once at start, and bfloat16
  takes the math path on these GPUs. Checked on a Modal T4 (GH#235).
- `_embedding_bag_dense_backward` gets a contiguous copy of `offset2bag`
  (ADR-095). Called directly with `offset2bag` as an expanded view, the
  CUDA kernel in sum and mean mode read past the view and took what
  followed in memory as bag numbers, then read `grad` and `bag_size` at
  those rows: an illegal memory access that ended the session, or a
  gradient built from other memory of the same worker.
  `_embedding_bag_backward` was not affected, because ATen refuses a
  strided `offset2bag` there. The graph fuzzer found it on CUDA with seeds
  120 and 121.
- `reflopd up` starts on an Owner with two or more GPUs. reflopd
  shows each worker only its own card, which CUDA numbers 0, but the
  worker opened the card's index on the Owner's machine, so every card
  after the first failed its self-test with "invalid device ordinal". The
  worker now opens the one card it sees. Guests still name the card by its
  index (`cuda:1`), and requests are checked against that index. Checked
  on a two-GPU machine: sessions on both cards from one process,
  per-GPU quotas and revoking one card (GH#234).
- `tests/modal/` tests a release on rented [Modal](https://modal.com) GPUs:
  the release's `install.sh --server` and reflopd in a Modal Sandbox, the
  PyPI client on the Owner's machine as the Guest, through a Modal tunnel.
  It runs the self-test, the tag's tests against that reflopd, Guest
  workloads against a native reference, the session lifecycle, multi-GPU
  serving and the per-latency benchmark. A budget ledger with a hard ceiling
  reserves each Sandbox's worst-case cost before it starts. Nothing runs in
  CI. 0.8.1 was run on T4, L4, A100 40GB, H100 and B200; the findings are
  GH#234 to GH#241.
- The README's benchmark section has a per-GPU chart (T4, L4, A100 40GB,
  H100, B200 next to the RTX 5070), drawn by
  `benchmark/per-latency/gpus.py`.
- `tests/modal/` tests an unreleased commit with `--source REF` (built in
  the Sandbox from that ref), runs only the `reflop.sdpa` corpus with
  `--pytest-set sdpa`, and has a `loop` stage that repeats the op workloads
  on one GPU over loopback for `--loop-minutes`. The budget ceiling is the
  $30 Modal spending cap.

## 0.8.1 (2026-12-11)

- `reflop test --padded` (also part of `--all`) trains a small GPT on
  right-padded batches under `reflop.gcapture`. Its step reads on the host
  whether the batch has padding, as transformers models do, so the test
  covers guarded replays, which the other models never reach. An older
  reflopd does not know the model; the test then prints the times without
  a score and asks for an update (GH#194, ADR-132).
- `reflop data push` is about twice as fast on a fast link. On one machine
  with no network in between, a 1 GiB dataset pushed in 0.99 s instead of
  1.93 s. reflopd now stores a chunk while it reads the next one, and the
  client reads and hashes the next chunks on a helper thread and no longer
  copies each chunk into a protobuf message. A connection may now hold up
  to three dataset chunks in reflopd (12 MiB at the default chunk size)
  (GH#206, ADR-131).
- The worker could lose the CUDA graph of a step that sends a small CPU
  tensor (sent inline, up to 1 MiB) on every call. It told inputs apart
  by `id()`, and the tensor decoded on one execute could get the id of the
  one freed after the previous execute. The input then looked like the
  same tensor every time, was read in place, and the graph was dropped on
  the next execute, recorded again, and finally turned off. Inputs are
  now compared through weak references. Results were never wrong: before
  every replay, the worker checks that such an input is the same object.
  This also fixes the flaky CUDA test `test_changed_scalars_take_the_normal_path`
  (GH#228, GH#215).
- A captured step that cycles through a few shapes, such as multi-scale
  image training or sequences padded to length buckets, lost its CUDA
  graphs: a session kept two, so each new shape dropped one and recorded
  it again. A session now keeps four. Measured on an RTX 5070, a
  three-size CNN under `reflop.gcapture` went from 0.61 to 0.44 ms per
  step and a small decoder with four length buckets from 4.07 to 3.18 ms.
  The third and fourth graphs count the memory every held graph keeps
  toward the Guest's device memory quota; the first two are recorded as
  before (GH#203, ADR-130).
- `torch.unique` and `torch.unique_consecutive` on a reFLOP tensor of
  16384 elements or more now run on the server. They used to run on your
  CPU: the client downloaded the input and uploaded every output. On a
  4M-element tensor a call took 4 ms instead of 111 ms on the same
  machine, and the gain is larger over a network. Smaller tensors still
  run on your CPU, which is faster for them. With `dim=` and for complex
  tensors nothing changes (GH#199, ADR-129).
- A captured training step of a small model, such as the live suite's
  autoencoder with momentum SGD, was no longer replayed as a CUDA graph
  since 0.8.0 and took 15-25 % longer per step. The optimizer now updates
  all parameters in one operation (ADR-118), so the step had fewer
  operations than the 32 the server needs before it tries a graph. The
  server now counts such an operation once per tensor it updates, and the
  autoencoder step is back to 0.25-0.28 ms (GH#219, ADR-128).
- `Adam`, `AdamW`, `SGD` and `Adagrad` with `fused=True` and a learning
  rate given as a reFLOP tensor ran their whole step on your machine's
  CPU, every step: PyTorch calls the `tensor_lr` form of the fused kernel
  for a tensor `lr`, and reFLOP handled only the float one.
  `reflop.capture` refused such a step. The server now runs it as one
  operation that reads the learning rate on the device (four new ops,
  `reflop.fused_{adam,adamw,sgd,adagrad}.tensor_lr`), so the step needs
  no read and replays under `reflop.capture`, and setting a new rate in
  place (`lr.fill_(...)`) needs no re-capture. The server requires `lr` to
  be one float32 element. Against a reflopd without these ops, or with a
  CPU or non-float32 `lr`, the client reads `lr` once per step and uses
  the float op, as before but without the CPU fallback (GH#190, ADR-127).
- Reading a value that a failed step would have produced, such as
  `loss.item()` after a step that ran out of device memory, raised
  `UNKNOWN_HANDLE` instead of the step's own error when the step was still
  running as the read went out. The read now raises the step's error
  (`torch.OutOfMemoryError` stays one), as `reflop.fetch_async` already
  did (GH#180).
- A reFLOP tensor laid out with gaps, such as
  `torch.empty_strided((2, 3), (1, 4), device=dev)`, failed with an
  internal server error when `+`, `clone` or `neg` read it after a flush.
  The server now gives an operation that reads a stored tensor which is
  not contiguous a contiguous copy of it, the layout the server checked
  the program against (GH#218, ADR-126). The same request built from the
  protocol, which the nightly fuzzer sent, now runs too.
- The graph fuzzer no longer fails every case after one whose
  `reflop.guard` fails. It now checks that the guard fences the session,
  then clears the fence as the client does (#217). The nightly fuzz run
  had failed since 0.8.0 because of this; the worker was not at fault.
- The benchmarks were run again on 0.8.0 (RTX 5070): the README charts
  (training by model, Qwen2.5 LoRA with `reflop.gcapture` and 3B, the
  latency projection), `benchmark/per-latency`, `benchmark/llm-lora`,
  `benchmark/overhead-breakdown` and `benchmark/upload-overlap`, with the
  figures in GUEST_GUIDE and OWNER_GUIDE. New:
  `benchmark/overhead-breakdown/report.py` prints the tables and draws the
  graphs from a run. The rerun found that a small captured step can lose
  its CUDA graph since the foreach optimizer path (#219).

- The live suite ran on 0.8.0 with Guest and Owner on one machine, and is
  published as `benchmark/report/2026-12-11-0.8.0-local` (716 pass, 14
  documented failures, 3 skips). Its one failure was the suite's own: the
  a11 usage check looked up the `alice@gpu0` name `reflopd status` shows
  among stored names, which never matched since 0.7.1 (#220). Fixed.

## 0.8.0 (2026-12-11)

- Steps under `reflop.gcapture` now run as CUDA graphs on the server. A
  check that needs values on the GPU (a guard, `binary_cross_entropy`'s
  input check) used to keep the whole program out of graphs; now the
  program is recorded as graphs around it, and it runs between them with
  its check, on every replay. Labels padded with `-100` and position ids
  like `arange(n) + offset` no longer need a read on the GPU for their
  index checks, so Hugging Face steps under `reflop.capture` (with the
  packed-sequence check patched out) are recorded too. On a small test
  decoder (RTX 5070, in-process worker) a gcapture'd step took 1.9 ms
  instead of 4.7, with the same bits. A step whose shapes change with its
  data can be recorded and dropped again more often (ADR-125).

- New: `reflop.gcapture`, a `reflop.capture` for steps that read a value to
  choose a branch or whose shapes change between batches. Hugging Face
  models train under it with transformers unmodified: their mask checks
  become guards, which the server checks next to the GPU on every replay.
  A failed guard changes nothing, and that call runs eagerly. It keeps a
  plan for each argument signature (8 by default), so batches padded to a
  few lengths replay too. Results are the same bits as eager.
  Qwen2.5-0.5B LoRA took 359 ms per step instead of 1034
  eagerly (RTX 5070, in-process worker). `reflop.capture` is unchanged
  (ADR-124, GUEST_GUIDE "reflop.gcapture"). `reflop.trace_syncs` and the
  error `reflop.capture` raises for a read now point to it, and
  `benchmark/llm-lora/train.py` has `--mode gcapture`.

- Full fine-tuning needs no more GPU memory than native PyTorch. For
  Qwen2.5-0.5B (bf16, batch 2 × 512, AdamW) the peak was one copy of the
  weights' size above native; it is now 4.8 GB, as natively, eager or with
  `reflop.capture`, and 6.5 GB at batch 4, also as natively. Three things kept that copy:
  the client freed the tensors a step dropped (the gradients
  `zero_grad(set_to_none=True)` lets go of) only after the next step's
  request, so the old and new gradients met on the server; every uploaded
  weight of 8 MiB or more could not be updated in its own memory, so the
  first optimizer step copied them all; and a captured step's replay kept
  the old gradients until it finished. Now frees go out before the request
  that no longer needs them, uploads are plain tensors, and a request lets
  go of a tensor it replaces without reading before it runs. Results are bit
  for bit the same and steps are as fast. As with buffer donation, a
  request that fails can now also lose the tensors it was replacing, such
  as a captured step's gradients; the error says how many (ADR-123).

- A misaligned attention input no longer ends the session. Query, key or
  value given as a view that starts part-way into a 16-byte block (for
  example one element into a tensor) reached PyTorch's flash attention
  kernel unchanged, because it was already contiguous; on fp16 and bf16 the
  kernel failed with "misaligned address", which lost the worker's GPU
  context, and on fp32 the efficient kernel refused it. The server now
  copies any input whose address or strides the fused kernels do not take
  (GH#187, ADR-122).

- Attention steps on a GPU run fewer copies and one fused kernel less.
  On the server alone (RTX 5070, batch 32) a captured attention step takes
  18–21 % less time and a 4-layer GPT step 11–13 % less; with the client in
  the loop, captured attention steps took 19 % less and captured GPT steps
  3 % less. The server
  passes query, key and value to the fused attention kernels as they are when
  their layout allows it (the (batch, sequence, heads, head dim) rows models
  produce), keeps the kernels' output layout where only a
  `.transpose(1, 2).contiguous()` reads it and skips that copy, and, when a
  step's forward and backward attention are in the same request, the
  backward uses the forward's saved state instead of running the forward
  kernel again. Results are bit for bit the same, except that GPT-style
  models captured in float32 may now use the fused kernels where the
  measured decomposition was faster before. The server holds that state
  from forward to backward: about the attention output's size per layer,
  as native PyTorch's autograd does (ADR-122).

- Uploads keep up with a 10 Gbit/s link. They stopped at 4.4–5.6 Gbit/s,
  limited by copies and hashing on the client, reflopd and the worker, not
  by the link. On one machine 1 GiB now uploads at 12–15 Gbit/s (was 5);
  through a 10 Gbit/s link the weights of Qwen2.5-1.5B (3.16 GB) take 2.5 s
  instead of 4.4. The client sends each chunk straight from the tensor's
  memory, reflopd reuses its frame buffers, and the worker hashes a large
  upload on a helper thread and, in a GPU session, copies a floating-point
  upload to the GPU as its chunks arrive. The bytes on the wire parse to the
  same messages and the server checks the same SHA-256 (GH#182, ADR-121).

- An update writes its tensor's own GPU memory when nothing else reads it
  (buffer donation). The server used to keep the old and the new copy of
  every tensor an execute updates until it finished, so an optimizer step
  held the weights and both AdamW moments twice. Full fine-tuning of
  Qwen2.5-0.5B (bf16, batch 2 × 512) peaked at 5.7 GB of GPU memory instead of
  9.5 GB (native PyTorch: 4.8 GB; 4.8 GB with ADR-123 above), and batch 4 now fits a 12 GB GPU. Results
  are bit for bit the same. One thing changes: a request that fails after
  writing such a tensor (for example out of memory in `opt.step()`) drops
  it, and the error says how many tensors were lost, where before they kept
  their old values. Integer tensors are never written in place (ADR-120).

## 0.7.4 (2026-12-10)

- The README's benchmark charts and notes moved out of "Fast steady-state
  training" into their own, much shorter "Benchmark" section, with each note
  under its chart and a subheading per benchmark. The chart images hold only
  the bars: their titles, dates, setup and legend are now README text. The
  projection chart stops at 50B (100B, 500B and 1T were dropped as
  unrealistic).
- A new study, `benchmark/llm-lora`, fine-tunes Hugging Face LLMs (Qwen2.5,
  SmolLM3, Qwen3) with LoRA or in full, natively and through a throwaway
  reflopd, eager and captured, over round trips of 0–100 ms at 1 and
  10 Gbit/s. On an RTX 5070, captured LoRA on Qwen2.5-1.5B kept 82% of
  native speed at 5 ms and 73% at 100 ms with the loss read every step; eager
  kept 40–45%. The README has a second chart with these numbers, a third
  that projects them to larger models (marked as not measured), and shorter
  benchmark notes. transformers reads a value from the GPU in
  every forward of these models to check for packed sequences, which
  `reflop.capture` refuses; the study replaces the check with its answer, and
  the Guest guide's round-trip table shows how. The delay proxy of
  `benchmark/per-latency` can now change its round trip and rate while
  connections are open (`--control`) and size its queue to the link
  (`--bdp-window`).
- A worker no longer keeps a CPU core busy while it waits for a busy GPU.
  When a read waited long the last time, the worker sleeps until the GPU is
  done instead of spinning; short waits still spin, so small steps keep
  their speed. Eight Guests training a captured CNN at once used 0.72 CPU
  cores in their workers instead of 7.9, at the same throughput; a single
  GPU-bound Guest's worker uses about half a core instead of one (ADR-119).
- Optimizers and `clip_grad_norm_`/`clip_grad_value_` take PyTorch's
  foreach path on reflop tensors, as native PyTorch does on CUDA. PyTorch
  picks it only for tensor types it knows, and a reFLOP parameter was not
  one, so every optimizer ran one operation per parameter. An eager AdamW
  step through a real reflopd now takes 26–35% less time (ResNet-18 batch 32
  23.4 to 15.1 ms, GPT 22.5 to 15.3 ms); a captured one with
  `capturable=True` 16–35% less. The default `Adam` and `AdamW` on a GPU
  session now give the same parameters bit for bit as native CUDA; before,
  they differed in the last bits. `torch._foreach_copy_`, which Rprop's
  foreach step uses, runs as one copy per tensor on the server instead of on
  your CPU (ADR-118).
- The live suite's native reference for a15 runs optimizers with foreach,
  as reFLOP now does (ADR-118). It still forced the single-tensor code,
  which a15's momentum SGD did not notice but Nesterov SGD would.
- The per-latency study was run again on 0.7.3, and the README's chart, the
  study's graphs and the Guest guide's latency numbers now come from that run.
  Captured steps on loopback take up to 28% less time than in 0.7.1 (MLP 0.23 to
  0.17 ms, ResNet-18 4.1 to 3.5 ms), from the worker's lower CPU time per step
  (ADR-117); eager steps are unchanged. Captured attention now runs at the same
  speed in every session. `benchmark/per-latency/plot.py` draws the graphs and
  the README's chart from a run's results.

## 0.7.3 (2026-12-09)

- The worker spends less CPU time on each step. It checks every request
  for unknown fields and enum values (invariant I11) with code generated
  per message type, which never copies tensor data: 143 µs instead of 664
  for a ResNet-18 step's request, about 1 µs instead of 21 ms for a 64 MiB
  upload chunk. A step replayed as a CUDA graph copies its inputs in and its
  outputs out with one launch each, instead of one per tensor. Measured in
  the worker alone, a captured step takes 49 % less time for a small MLP,
  34 % less for attention, 25 % for LoRA, and 13 % for a CNN and ResNet-18.
  What the worker accepts and refuses does not change (ADR-117).
- Uploads and fetches copy tensor data fewer times on the Guest, and a large
  upload hashes its bytes while it sends them. A 256 MiB upload takes 144 ms
  of client CPU instead of 290 ms, and a fetch 125 ms instead of 186 ms. Over
  loopback to a real reflopd, a step that uploads 64 MiB went from 144 ms to
  107 ms. The bytes sent and received do not change, and a fetched tensor is
  an ordinary tensor of its own, as before (ADR-116).
- The Guest guide shows how to upload a batch every step without paying for
  it twice: send `uint8` and convert on the server, and upload the next batch
  before reading a value. Uploads already run while the server works. A read
  in the middle of the loop made the two add up (ADR-116).
- `reflop.trace_syncs()` and `REFLOP_TRACE_SYNCS=1` show where a program
  waits for the server. For each place that waits, the report gives the
  round trips, the time spent waiting, the line and library call that made
  the wait, and how to avoid it when that is known. The Guest guide has a
  new "Round trips" section with the common waits in real training code
  and the setting or rewrite that removes each (ADR-115).
- `torch.distributions` checks its arguments and samples in one round trip
  instead of two, and uploads nothing: `torch._is_all_true` and
  `torch._is_any_true` run on the server. They used to run on the client,
  which fetched the mask, uploaded the result and fetched it again
  (ADR-115).
- On a GPU, `torch.aminmax` over the whole tensor with `keepdim=True`
  returns results that keep every dim as 1, as on the CPU. The worker
  refused its own output with an internal error, because CUDA's kernel
  returns 0-d results there (ADR-114).

## 0.7.2 (2026-12-08)

- On a GPU, the peak-memory estimate (V5) counts what CUDA's math
  libraries take besides a kernel's outputs: the 32 MiB workspace cuBLAS
  takes for every matrix multiply (`mm`, `bmm`, `addmm`, `matmul`, linear
  layers, the linalg ops), and cuSOLVER's workspaces and the temporaries of
  `qr`, `svd`, `pinv`, `eigh`, `inv`, `matrix_exp` and the solves. They were
  counted as nothing: a QR of a 4x4 matrix took 192 MiB (complex128: 768
  MiB), one of a 1x262144 float32 matrix asked for 8 GiB, and a
  `matrix_exp` of a 2048x2048 complex128 matrix took 800 MiB more than the
  estimate. Such graphs got past the `--device-memory` quota and the check
  against the GPU's size and then failed with out-of-memory while running;
  now they are refused when registered, with the quota error or, when the
  GPU is too small, the out-of-memory error. Estimates (and the peak `reflop usage` reports) grow by 32 MiB
  for graphs that multiply matrices on a GPU. CPU sessions are unchanged
  (ADR-113).
- `reflop.synchronize()` waits for every request still in flight before it
  raises an earlier request's error, as `torch.cuda.synchronize()` does:
  whether it returns or raises, nothing is running on the server afterwards.
  It used to raise an error that had already arrived at once, while requests
  sent after the failed one kept running. Reads (`.item()`, `.cpu()`) still
  raise such an error at once (ADR-112).
- CI runs the end-to-end tests through a real reflopd: a throwaway daemon
  serving the runner's CPU, with its sandbox and the pinned runtime. Their
  server cases only ran by hand before. `make test-cuda` runs the Python
  tests and the graph fuzzer on CUDA, which CI has no GPU for.
- On CUDA, the graph fuzzer also checks the allocator's peak against the
  peak-memory estimate, so memory a kernel allocates inside (such as `mm`'s
  copy of an expanded input) is checked too.
- The live suite: after a case times out, its suite skips the cases left
  (cleanup still runs) and stops the programs the case started, instead of
  running on beside it. Checks that could not fail now can: using a tensor
  of a closed session must raise, `auto` placement must run each mixed op
  where the cost model says, deleting all snapshots must delete some, and
  quota 0 must be refused. The Keychain cleanup of the `e2e-*` identities
  uses the client's own account name. The pause-queue case reads only after
  the Owner resumes.
- `test_every_fp8_op_runs_float8` passes on CUDA: the `movedim` case moved a
  dimension to one a 3-D tensor does not have, so no float8 case of it ran.

- Four kernels get a contiguous copy of an argument they read as if it
  were contiguous, as others have since 0.6.4 (ADR-095). Through a view
  expanded along its last dimension, the CUDA backward of `embedding_bag`
  in max mode read `maximum_indices` past the view and wrote the gradient
  at the rows it found there: an illegal memory access that ended the
  session, or writes out of bounds in the worker's GPU memory. On the CPU,
  `median` and `nanmedian` along a dimension, and the CPU flash-attention
  backward's `out`, read past such a view and returned the worker's heap
  memory as values. The strided-argument test now expands every dimension
  over a storage that goes on with other values, and covers `embedding_bag`
  in max mode.
- On a GPU worker, a captured step in which an operator writes into a value
  the step computed (`torch.atan2(a, b, out=t)` with `t` from the same step,
  or training-mode batch norm with running statistics computed in the step)
  failed on every call from the moment the worker tried to record it as a
  CUDA graph. Now it is recorded, and any failure while recording keeps the
  step on the usual path (ADR-111).
- An execute whose returned values together would not fit in one protocol
  frame (`max_frame_bytes`, 64 MiB by default) is refused with
  `ERROR_RESOURCE_LIMIT` before it runs. It used to run, rebind its handles
  and advance the random streams, then fail with an internal error when the
  result was sent. The Python client already stores and fetches large
  results, so only Guests that speak the protocol directly could hit this
  (ADR-111).

- Rotating the release key works: during a rotation `RELEASE_SIGNERS` lists
  two keys, and `scripts/sign-release.sh` and the PyPI workflow now read
  both (they read nothing and refused to sign or upload). A test checks the
  key shown in README.md too (ADR-110).
- `reflop update`, `reflopd update`, runtime installs and `install.sh` (with
  curl or Wget2) refuse a redirect to plain http. Releases were and are
  verified by signature and checksum regardless.
- `curl … | sh -s -- --help` prints the installer's help (it printed
  nothing). `REFLOP_PYTHON` now always decides where the client goes: into
  that Python's virtual environment, or a private venv made with it, never a
  uv tool; the installer names the environment it used.
- `codegen/lock_runtime.py`, which pins the compute runtime, resolves torch
  only from the PyTorch index and everything else only from PyPI, verifies
  the CPython build's provenance attestation, and prints the changed pins.
- A client whose connection drops while it waits for nothing reconnects to
  the same session at its next request, as the Guest guide said; it used to
  raise `SessionLostError` and lose the session although the server kept it.
  A drop with requests in flight still loses the session. Keepalive pings go
  on after a reconnect, and nothing reconnects after `reflop.close()`
  (ADR-109).
- `auto` placement uses the local speed and round-trip time that `reflop
  init` measured (`.reflop.toml` in the working directory) for the pairing it
  measured; the file was written but never read.
- `reflop run` keeps the interpreter's own `sitecustomize` (Debian's apport
  hook, conda, coverage) working, and Pythons without reflop that the
  command starts no longer print "shim not installed". A command that does
  not exist exits with 127, one that is not executable with 126.
- `reflop test` names the pairing it measured when `REFLOP_SERVER` chose
  another than the default.
- `torch.cat` onto a legacy empty tensor (`torch.tensor([])`) along a dim that
  only the other inputs have is accepted, as in PyTorch. Hugging Face's
  `DynamicCache` does this on every step, so `model.generate()` with the KV
  cache failed on a reFLOP device at its first step.
- Views of a reFLOP tensor inside `torch.inference_mode()` work, and like
  PyTorch's they are normal tensors; they raised "Cannot set version_counter
  for inference tensor" (torchvision's `accuracy()`, evaluation loops).
- `torch.accelerator.empty_cache()`, `synchronize()` and the `reset_` memory
  functions work on the reFLOP device (accelerate's `free_memory()`, which
  `Trainer.train()` calls, hit an internal assert). The memory statistics,
  and `torch.Generator(device=<reflop device>)`, raise a `ReflopError` that
  says why and what to use instead (ADR-108).
- On CUDA, `torch._foreach_pow(2.0, [integer tensors])` returns float, as on
  the CPU and as `torch.pow` does; the worker refused CUDA's integer result.
- reflopd checks that each of its directories belongs to the account it runs
  as, and stops with a message naming the directory when one does not. The
  run directory can fall back to a predictable name under `/tmp` when the
  home path is long and `XDG_RUNTIME_DIR` is unset; it used to be accepted
  even when another local user had created it. `reflopd` commands and SSH
  pipe mode refuse a socket served by another user, and the pid file is
  written without following a link (ADR-107).
- reflopd stops instead of serving when its own sandbox applied only in
  part, and its seccomp denylist adds `unshare`, `chroot` and
  `process_madvise`. Only a worker's first sandbox report counts, a stderr
  line over 1 MiB no longer stops the reader, the worker directory reaches
  Python unchanged, and a runtime download that receives nothing for 60
  seconds is retried instead of hanging (ADR-107).
- `benchmark/per-latency/` and `benchmark/overhead-breakdown/` (ADR-106):
  throughput against round-trip time (0 to 100 ms, through a delay proxy) and
  where a training step's extra time goes (network, reflopd, the client, the
  worker), both against a throwaway reflopd on the Owner. The README's chart
  now shows the share of native speed kept at 5, 20, 50 and 100 ms; the Guest
  and Owner guides summarize both studies.

## 0.7.1 (2026-12-06)

Fixes from the 2026-12-03 code sweep, and Guest identities that leave
`reflopd usage` when they are deleted and are shown as `alice@gpu0`. Update
both the daemon and the client. The protocol is unchanged, but this client
checks that every value read back has the dtype and shape it computed: with
a reflopd older than an operation's result-type fix it now raises a
`ReflopError` that asks for a reflopd update, where it used to return the
other type without notice. Three things behave differently for Owners:
`reflopd usage --json` keys identities by id (each entry has its `name`);
`reflopd kill` takes a session id of at least 8 characters, and a target
that names a Guest only reaches that Guest; and the first start converts
`usage.json` to a format older reflopd versions read as ids.

- reflopd and libreflop are built with Go 1.27.4 (was 1.27.3), which fixes
  GO-2026-6859 in `net/http`. reflopd runs no HTTP server, so the bug could
  not be reached, but released binaries no longer carry the flagged
  standard library.
- `reflopd audit`, `status` and `top` drop control characters, line breaks
  and Unicode bidirectional controls from what they print. Audit records
  carry text that Guest requests shape (a worker's error message, for one),
  which could otherwise move the cursor, set the terminal title, look like
  extra lines or show text in another order.
- The client strips every Unicode bidirectional control from server text
  (U+061C, U+200E-200F, U+202A-202E, U+2066-2069); it kept U+202A-202C,
  U+200E-200F and U+061C, and libreflop kept them all. `reflop test` and
  `reflop data push` sanitize the device and tensor names they print, and
  `reflop init` writes server strings into `.reflop.toml` as TOML strings: a
  quote or newline in a device name could end the string and add keys to the
  file.
- reflopd's atomic writes (`identities.json`, `settings.json`, the server
  key, dataset records) also sync the directory after the rename, so a
  `reflopd revoke` that printed success cannot come back undone after a
  power loss. `reflopd update` syncs the new binary before it replaces the
  old one.
- A symlinked `~/.ssh/authorized_keys` stays a symlink: `reflopd invite
  --via ssh`, `revoke` and `unpair` change the file it points to, which is
  the one sshd reads, and keep its mode. Before, the link was replaced by a
  new file and a revoke left the Guest's line in the real one. A link to a
  missing file is refused.
- `reflop key --write-file` writes the private key into a new 0600 file
  that replaces the old one. Over an existing readable file the key used to
  keep that file's mode while the command said "mode 0600".
- The resume directory's files are written through new temporary files
  instead of a predictable name, and a file such as `cut-².safetensors` in
  the directory no longer stops `reflop.resume` with a ValueError.
- The client checks values a server sends back. A read answered inline
  (`.cpu()`, `.item()`) must carry exactly the bytes its dtype and shape
  need: a server could make the Guest allocate a tensor of any size, or get
  uninitialized memory back as a result, by sending a shape without data.
  Every read, inline or fetched, must also have the dtype and shape the
  client computed for it. A snapshot's description (`reflop.load`) and a
  recovered session's tensor list (`reflop.resume`) must match their names.
  A mismatch, an unknown dtype or a wrong count raises `ReflopError`
  instead of returning a wrong tensor or a raw KeyError, IndexError or torch
  error (ADR-103).
- `reflopd kill <name>` no longer ends other Guests' sessions whose id
  starts with that name (a Guest named `a` or `cafe`). A target that names a
  Guest matches only that Guest, and a session id needs at least the 8
  characters `reflopd status` prints. `reflopd revoke` ends only the revoked
  Guest's sessions.
- Owner commands that change `settings.json` (`quota set`, `quota clear`,
  `rails set`, `yield`, `checkpoints`, `users delete`) take a lock, so two
  running at once no longer lose one of the changes.
- `reflopd.toml` values are range-checked like `reflopd quota set`: an
  `execute_wall_ms` above 2^40 (larger values overflowed and killed every
  execute of the Guest), `execute_flops` above 2^62, and a `[session] ttl`
  or `[yield] interval` of 0 or less are refused. `invite --expires` must be
  positive.
- `reflopd usage alice` shows the per-device detail of every GPU alice is
  paired with, not only the first. `reflopd status`, `top` and `audit` no
  longer crash on a short field. `reflopd users delete` deletes the identity
  before its data, so a failed delete keeps the data. The user unit written
  by `reflopd up` escapes `%` and `$` in its command line and keeps
  `REFLOP_HOME` and the `XDG_*` directories the CLI used. Dataset and
  snapshot files with unreferenced bytes between tensors are refused, as the
  safetensors format requires.
- Deleting a Guest with `reflopd unpair` or `reflopd users delete` now also
  removes it from `reflopd usage` (and `usage.json`) for good. Usage is kept
  per identity rather than per name, so a new Guest invited with a freed name
  starts from zero instead of inheriting the old Guest's totals. The audit
  log still keeps the deleted Guest's history (`reflopd audit --name alice`).
  The first start of this reflopd moves `usage.json` to the new format and
  drops Guests that were already deleted (ADR-101).
- reflopd shows a Guest paired with GPU 0 as `alice@gpu0` instead of
  `alice@gpu-<uuid>`: in `reflopd users`, `usage`, `status`, `top`, `audit`,
  `quota show`, command messages and the daemon log. Commands take that name
  too (`reflopd revoke alice@gpu0` is `reflopd revoke alice --gpu 0`), and
  `--gpu` takes `gpu0` as well as `0`. Pairings stay bound to the card's
  UUID, so they still follow the card if the indexes change.
  `reflopd usage --json` now keys identities by id, each with its `name`.
- `benchmark/report/2026-12-06-0.7.0-high-latency/` publishes a live run of
  0.7.0 against 0.6.0 at a higher latency, on purpose: the Guest's round trip
  to the GPU was 15.5 ms, about four times the LAN runs' 4.0 ms. 698 pass,
  14 xfail, 0 fail. With one round trip per 20 timed steps taken out,
  captured steps cost the same as in 0.6.0; eager steps took 17–46 % less
  time on most workloads, and a captured LSTM step at batch 128 took 3.08 ms
  (0.6.0: 5.02). GPT's final losses moved by up to 1.5e-4, from 0.6.4's
  tied-weight fix. The README keeps its numbers from the low-latency 0.6.0
  run; the Guest guide describes what the longer round trip cost, and the
  live suite's README says how higher-latency reports are published.

## 0.7.0 (2026-12-06)

New in the client: `reflop.fetch_async`, faster eager steps, and one
operation per bidirectional LSTM or GRU layer. New in the daemon: the two
bidirectional RNN operators, CUDA graph replay for captured steps that read
a dataset, and a fix for CUDA graphs that kept rebound tensors alive.
Update both the daemon and the client to get all of it. The protocol is
unchanged: every 0.6 and 0.5 client works with this daemon, and this client
works with 0.6 daemons, which keep one operation per RNN direction.

- `reflop test --all` prints the upload and eager scores as numbers on a
  terminal too, each with its colored dot, as the capture column does. Before,
  those two columns showed only the dots unless the output was piped.
- Eager steps take less client time: recording an operation walks its
  arguments without `torch.utils._pytree`, reads each operator's schema
  once, and reads or writes through a view without running meta kernels
  again. Client recording time per eager training step fell 45-61 %
  (in-process CPU worker: MLP at batch 8 from 1.9-2.0 to 0.9-1.1 ms,
  ResNet-18 at batch 8 from 14.8 to 7.9 ms, GPT at batch 8 from 23.4-23.8
  to 13.0-13.3 ms). Recorded graphs and values are unchanged (ADR-100).
  Client only. `tests/perf/bench_eager_recording.py` measures it.
- The Guest guide shows how `gc.freeze()` after building a large model
  cuts the time Python's garbage collector takes in eager steps.
- `reflop.fetch_async(t)` starts reading a tensor and returns at once;
  `.result()` gives the exact value, `.done()` says whether it arrived. A
  loop can log its loss every step without waiting a round trip each time:
  at 50 ms round trip a captured MLP step went from 52.9 ms with `.item()`
  every step to 0.58 ms. A request that failed before the read makes
  `.result()` raise, as every read does (ADR-099). Client only; works with
  every 0.6 daemon.
- A bidirectional LSTM or GRU layer is one operation (`reflop.lstm_bidir`,
  `reflop.gru_bidir`), and inside a captured step's CUDA graph its two
  directions run at the same time. Captured training of a bidirectional
  classifier took 29-42 % less time per step at batch 8 and 32 and 8-14 %
  at batch 128, for 24-150 MiB more graph memory. Update both the daemon
  and the client; either one alone keeps one operation per direction
  (ADR-098).
- Captured training steps that read their batch from a dataset now get
  CUDA graph replay, as ADR-076 meant: a bug turned every such program
  off. In the worker, a 35-node program reading a resident dataset went
  from 0.21 to 0.12 ms per execute. A dataset kept on the host is not
  recorded (ADR-097).
- A CUDA graph no longer keeps a tensor alive after its handle is rebound
  or restored over from a snapshot.
- The live suite (`benchmark/`) could reach the live reflopd and the
  Guest's real identity:
  - In local mode (`E2E_LOCAL=1`), the worker-kill helpers looked in the
    live `reflopd.service` cgroup and matched workers by a session id
    prefix. They now need the full session id and, in local mode,
    `E2E_OWNER_CGROUP`.
  - Local mode checked only the Owner side. It now stops before any Guest
    traffic unless `REFLOP_CLIENT_HOME` is a throwaway home whose pairings
    all pin the throwaway daemon's key.
  - Scripts run on the Owner went through a fixed, shared `/tmp/reflop-e2e`
    that another local user could create first and fill. They now go to a
    private `mktemp -d` directory.
  - a10 left the Guest's private key in `~/.config/reflop/id_ed25519`
    (outside the macOS Keychain). It now deletes the file it wrote.
  - a01 published the first 60 characters of the Guest's SSH public key.
    It now records the key's type and length, and the published reports
    are scrubbed. `live.sanitize` also replaces SSH keys, invite codes,
    MagicDNS names, shortened GPU UUIDs, `/root` and Windows home
    directories and the local host name, and `check` reads every text file
    of every report.

## 0.6.4 (2026-12-06)

Fixes in the client, the daemon, the worker and libreflop. Update both the
daemon and the client: the worker's validation and kernel-argument fixes,
the GPU monitor, pause and resume, and worker start-up are in `reflopd`;
shared parameters and deterministic decompositions are in the client.
libreflop users rebuild it from source. The protocol is unchanged: every
0.6 and 0.5 client works with this daemon, and this client works with 0.6
daemons, without the daemon's fixes.

- Unpacking a runtime could follow a symlink that an earlier entry of the
  same archive created, and write a later entry outside the runtime
  directory. Every unpacking step now goes through the runtime directory
  (Go's `os.Root`), an entry whose path passes through a symlink is
  refused, and a file replaces a symlink of the same name instead of
  writing through it (ADR-096).
- A runtime install or worker update stopped part-way left a read-only
  temporary directory, and every later attempt failed on it. It is now
  made writable and removed, and a failure to remove it is reported.
- A worker that failed to start, for example because its cgroup could not
  be created, left its sockets and pipes open until the garbage collector
  ran, and could leave the half-started process behind. Every failure now
  closes them and kills and reaps the process (ADR-096).
- On a host with GPUs in more than one PCI domain, a worker could be given
  the device node of another GPU at the same bus address. PCI addresses
  are now compared in full, domain included (ADR-096).
- A worker cgroup left by a reflopd that stopped during its start-up probe
  made the next start fail. An empty leftover is now removed; one that
  still holds processes is reported (ADR-096).
- The threat model now states that with `--accept-weak-isolation`, on a
  host with neither Landlock nor user namespaces, a worker can lock other
  CUDA processes of the Owner's account through the driver's checkpoint
  API. The default sandbox blocks this; a new isolation probe checks it
  (ADR-096).
- `model.to(reflop_device)` split a parameter shared by two modules, such
  as a language model's tied embedding and output weights, into one
  parameter per module, and the copies trained apart: silently wrong
  results. Moving back to the CPU split it the same way. A shared
  parameter now stays one parameter in both directions, and it is uploaded
  once (ADR-090).
- On a session opened with `numerics={"deterministic": True}` on a GPU,
  `F.interpolate` (bilinear, trilinear, bicubic), `F.pad(mode="replicate")`
  and `F.max_pool3d(return_indices=True)` recorded the fused kernel, whose
  backward adds with atomics and does not repeat. They now record the
  deterministic decomposition native PyTorch takes on CUDA, so results
  repeat and match native training (ADR-090).
- The live suite's a15 reference runs LSTM and GRU without cuDNN, as
  reFLOP's worker does, and compares like with like.
- One Guest worker that stopped reading its control socket stopped
  auto-yield and rail checks for every session, because the GPU monitor
  waited on it to resume, release or report stats. The monitor no longer
  waits on any worker (ADR-091).
- A `reflopd resume` given while `pause --now` was still suspending workers
  could end a session, or leave a worker suspended while reflopd showed
  nothing paused. Pause and resume now take effect in the order given; the
  last one wins (ADR-091).
- When a Guest's connection dropped mid-upload, its queued requests and the
  partial upload stayed with the session, and the upload kept counting
  against the host RAM budget, until the session ended. They are now
  dropped with the connection (ADR-091).
- A snapshot reply meant for a Guest's old connection could be sent on its
  new one. It is now dropped.
- SSH pipe mode at Level 1 never reached the daemon: the forced command
  `sudo reflopd --system invite --via ssh` wrote lacked `REFLOP_SYSTEM=1`,
  and the Guest got "reflopd is not running". The line now carries it and
  the daemon's run directory (`--run-dir`), which also fixes Level 0 when
  sshd's session has another `XDG_RUNTIME_DIR` than the daemon. Lines
  written before still lack both: invite Level 1 SSH Guests again
  (ADR-092).
- `sudo reflopd --system serve` (or `up`, `invite`, …) ran as root when the
  `reflop` user did not exist, and left root-owned files in the service's
  directories. It now refuses and says to run `sudo reflopd install
  --system`. `reflopd doctor` flags root at Level 1 too.
- libreflop: `reflop::Session::fetch<T>` wrote past its vector when the
  server reported a size that is not a whole number of `T`, and trusted a
  size that changed between the size query and the fetch. It now throws in
  both cases and passes the vector's real size as the capacity (ADR-093).
- libreflop: an upload chunk size from the server above 2^63 crashed the
  host program, and one above a frame failed every large upload. Only
  sizes an honest reflopd can send (4 KiB to half a frame) are used; others
  fall back to 4 MiB (ADR-093).
- libreflop: `reflop_connect`, `reflop_upload` and `reflop_register` with a
  NULL `out` crashed after doing the work. They now return -1 first.
- libreflop: the error value of `reflop_graph_input` (`node` -2) was read as
  graph input 0, so an unchecked failure built a graph on the wrong tensor.
  `reflop_arg_tensor`, `reflop_arg_tensors` and `reflop_graph_output` now
  refuse it (ADR-093).
- libreflop: moving a `reflop::Graph` dropped its input and output counts,
  so `Session::run` asked for no outputs. Move assignment now exists and
  frees the graph it replaces.
- libreflop: two threads using one session raced on the request id and
  the one reader, so a reply could go to the wrong caller (two fetches
  could swap their data) or a caller could wait forever. Threads sharing a
  graph builder raced the same way. Calls on one session, and on one
  builder, now run one at a time (ADR-094).
- libreflop: a server that stopped answering blocked every call forever,
  `reflop_close` and the C++ `Session` destructor included. The handshake,
  `reflop_free` and `reflop_close` now wait at most 60 seconds (opening
  the session, 300), as in the Python client, and `reflop_close` closes the
  connection either way (ADR-094).
- libreflop: SSH sessions left a zombie `ssh` process and a pipe behind,
  and ssh's own errors were discarded, so `Permission denied (publickey)`
  read as "connection lost: EOF". ssh is now reaped, and its last lines,
  sanitized, are part of the error, as in the Python client.
- Some kernels read an index, offset or statistics argument as if it were
  contiguous, so an expanded or sliced view there gave wrong results:
  `adaptive_max_pool3d_backward`, `max_unpool3d`, `_embedding_bag` and its
  backwards, `native_layer_norm_backward`, `_weight_norm_interface` and its
  backward, `_ctc_loss_backward` and `_fused_rms_norm_backward`. The worker
  now passes those arguments contiguous, and a test over the whole opset
  catches new cases (ADR-095).
- `aten.uniform` and `aten.native_dropout` with `train=False` on an
  expanded or sliced input failed with an internal error. They now run.
- A scalar graph input, such as `p` given as a tensor, skipped the value
  checks that a literal gets, so `pdist` ran with a negative or NaN `p`.
  Those checks now run again once the value is known, before any kernel
  (ADR-095).
- On CUDA, `native_dropout` accepted `p` outside [0, 1] and returned wrong
  values. It is now refused on both devices.
- `Scalar[]` arguments given as lists of floats or ints skipped the list
  length limit. They now obey it.
- A damaged safetensors header could fail with an internal error instead
  of a data error. It is now a data error.
- The opset's validator names are checked against the worker's validators
  at build time and at start; an unknown name used to mean no check.
- `check_worker.py`, the CI check that the worker never runs client bytes
  as code, now resolves import aliases and catches more equivalent forms of
  the calls it bans.

## 0.6.3 (2026-12-05)

Fixes in the client, the worker and the updaters. Update both the daemon
and the client: the FLOP estimate, `_foreach_*.ScalarList` and the output
layout check are in the worker, which ships inside `reflopd`; strides,
`reflop.capture` and `reflop update` are in the client. The protocol is
unchanged: every 0.6 and 0.5 client works with this daemon, and this client
works with 0.6 daemons, without the worker's fixes.

- `reflopd yield` with no flags shows the auto-yield setting (off, on, or
  on with `--suspend`), from `reflopd.toml` and what `yield --auto/--off`
  saved.
- The live suite (`benchmark/`) left the Owner changed: its cleanup ran
  `reflopd resume` and `reflopd yield --off` after every run, undoing a
  pause or auto-yield the Owner had set, and a12 left the checkpoint disk
  interval at 5 minutes. It now saves the pause state, the auto-yield mode
  and the checkpoint setting before the first change and restores exactly
  those, only where they differ. It never turns checkpoints on to restore
  their interval and never changes an auto-yield mode it cannot read
  (reflopd 0.6.2 and older: a11's auto-yield cases skip). A setting it did
  not restore is printed at the end of `run_full.sh`.
- `reflop update` in an activated venv with `uv` installed upgraded every
  dependency to its newest release: torch from PyPI over a CUDA or CPU
  build, numpy across a major version. It now installs the new wheel
  without `--upgrade`, so other packages move only when the release needs
  newer ones, as with pip (ADR-089).
- A pre-release (`0.7.0-rc1`) counted as equal to its release, so
  `reflop update` and `reflopd update` said "up to date" when `0.7.0`
  shipped. Versions are now ordered as semver orders them; a `reflopd`
  built from a `git describe` version (`v0.6.2-3-gabc`) still counts as
  newer than its tag.
- For a `uv tool` install, `reflop update` installs the release's verified
  wheel file, like every other install that is not a uv project. The wheel
  is kept in
  `~/.local/share/reflop/wheels`, so `uv tool upgrade --reinstall` keeps
  working (ADR-089).
- Ops whose kernels lay out their outputs otherwise than PyTorch's meta
  kernels left the server holding a layout the client did not know
  (GH#123): a channels_last model failed at `Flatten` after a convolution
  with an internal error, and `.stride()`, `view` and `as_strided` of the
  outputs of channels_last convolutions and their backward, `batch_norm`'s
  backward, pads, `channel_shuffle`, `max_unpool2d`, `pixel_unshuffle`,
  `linalg.svd`, `nonzero_static` and `fft.rfftn` disagreed with PyTorch on
  the same device. The client now records the kernels' layouts, and the
  worker checks each output's strides: a different layout is copied into
  the recorded one where the memory estimate counts the copy, and fails
  the execute otherwise (ADR-088).
- Every `_foreach_*.ScalarList` op (`torch._foreach_mul(xs, [2.0, 3.0])`
  and the in-place forms) failed with an internal error on every execute,
  and so did `Adam`, `NAdam` and `RAdam` with `foreach=True`, whose step
  sizes are such a list (GH#126). The client sends each element as a
  scalar graph input; the executor now reads them from the bound scalars.
- The worker's FLOP estimate, which the per-execute FLOP quota and
  `reflopd usage` count, covers the work each op does (ADR-084). It charged
  most ops by the size of their output, so a loss over a large input, a
  pool with a large window, a distance matrix over an expanded input or a
  convolution's backward with many channels counted far less than they
  ran, and a Guest could get past the quota with them. Every op now counts
  at least the largest tensor it reads or what it writes; convolutions and
  their backward, transposed convolutions, `cdist`, `pdist`, pools,
  `embedding_bag`, FFTs, `matrix_exp` and the linalg solves have their own
  rules. Training steps of MLP, transformer and LSTM models count within
  0.1% of before; CNN steps count about 1.6 to 2.5 times more, because a
  convolution's backward now counts about twice its forward.
- `reflop.capture` with a view of a device tensor as an argument
  (`step(X[i])`, `step(X[a:b].t())`) returned the recorded view's results
  for every later view of the same shape: after two calls with `X[0]`,
  `step(X[3])` computed on `X[0]` without an error. The view's position was
  baked into the graph. Each call now copies a view argument into a tensor
  of its own that the replay binds, so loops over slices of a dataset on
  the server keep replaying (ADR-085). A step whose graph still depends on
  the view's position replays only for the same view and runs other views
  eagerly: it writes to the tensor the view belongs to, reads that tensor,
  or takes a view that requires grad.
- `reflop.capture` replays wrote to the arguments of the recording call. A
  step that changes its argument in place (`w.add_(1)`) and is called as
  `step(a)` then `step(b)` changed `a` again and left `b` as it was; a
  `backward()` inside the step added the gradient to the recorded
  argument's `.grad`; and a step that returned its argument returned the
  recorded one. A plan recorded with the same tensor passed twice,
  `step(p, p)`, computed `step(p, p)` when called as `step(p, q)`. A replay
  now writes and returns the arguments it is passed and their `.grad`, and
  replays only when the same arguments repeat as in the recording; other
  calls run eagerly (ADR-086).
- A reFLOP tensor's strides could differ from the layout on the server.
  `x.to(dev)` of a transposed or channels_last tensor reported the CPU
  strides, but the server stored it contiguous. `torch.empty_strided`,
  `torch.empty(..., memory_format=torch.channels_last)` and the zeros of a
  new tensor were contiguous on the server too. `as_strided` then read the
  wrong elements without an error, and `view` of a tensor copied from a
  transpose, or of a strided tensor after a flush, failed on the server. Now `x.to(dev)` gives a contiguous tensor
  whose strides say so, as `.contiguous()` would, and the other tensors
  keep the layout they report on the server, also after `reflop.recover()`
  and `reflop.resume()` (ADR-087). `x.to(dev, memory_format=...)` keeps the
  format asked for.
- `torch.pow` of a bool tensor with a bool exponent (`torch.pow(x, False)`),
  and `torch._foreach_pow` with bool tensors and bool exponents, failed with
  an INTERNAL error. PyTorch's meta kernels say the result is int64, but the
  CPU and CUDA kernels return bool, so the worker refused the kernel's
  output. The client and the worker now expect bool, as native PyTorch
  returns (GH#105).

## 0.6.2 (2026-12-04)

Fixes in the daemon and the worker. Update the daemon; the client changes
only its version, and every 0.6 and 0.5 client works with this daemon.

- A Guest that stops reading its connection, for example a process stopped
  with Ctrl-Z during a large result, no longer holds up the Owner's
  `pause`, `resume`, `say` and `stop`, auto-yield or the rails (ADR-080).
  Writes to a Guest time out after 30 s without progress; that connection
  is closed and its session kept for the TTL, as after a network loss.
  Events are queued per connection.
- reflopd serves Guest sessions only when both Landlock and seccomp work
  (ADR-082). It used to need only one of them. On a kernel missing one,
  `reflopd up` refuses to install, `reflopd doctor` reports it as
  critical, and sessions get `PERMISSION_DENIED` naming the missing layer,
  unless the Owner sets `--accept-weak-isolation` (`[sandbox]
  accept_weak_isolation`). Mainstream distribution kernels and WSL2 have
  both, so most Owners see no change.
- The worker's seccomp filter refuses `chmod`/`utime`-family calls and
  `prlimit64`/`sched_setaffinity` on any process but the worker itself
  (ADR-081). The worker never makes these calls.
- Integer `div` with `rounding_mode="trunc"` of the type's minimum by -1
  is refused with a runtime-check error on the CPU instead of ending the
  session's worker. CUDA is unchanged.
- The fused optimizers (`reflop.fused_adam` and the others) get contiguous
  tensors (ADR-079). A transposed, sliced or expanded grad or parameter
  gave wrong results, and with `grad_scale` the step changed the grads in
  place.
- The peak-memory estimate counts the contiguous copy a kernel such as
  `mm`, `convolution` or `cdist` makes of a non-contiguous input, and the
  buffers the CUDA `cdist` and `pdist` backwards fill. A graph that passed
  the estimate could use much more device memory than it and than the
  Guest's `device_memory` quota. Ordinary models' estimates barely change.
- Releases: `scripts/sign-release.sh` rebuilds every asset from the tag
  and signs only if CI built the same bytes (ADR-083). Workflows pin every
  action to a commit, GoReleaser to a version and the Python build tools
  to hashes. This is the first release signed that way.

## 0.6.1 (2026-12-03)

LSTM and GRU layers run as one operation each, and a stack of them as one
operation with its layers overlapped on the GPU. Update both the client
and the daemon for the gain; every 0.6 and 0.5 client and daemon still
work together (a client sends the new operations only to a daemon that
offers them).

- `nn.LSTM` and `nn.GRU` on reFLOP tensors send each layer (and each
  direction of a bidirectional layer) as one operation, `reflop.lstm` /
  `reflop.gru`, and one for its backward, instead of about 30 operations
  per timestep (ADR-077). The worker runs the timesteps in a fixed loop: the
  input projection of all timesteps as one matmul, then per step a matmul
  and PyTorch's fused cell. The forward returns each step's cell state and
  gate workspace and the backward takes them back, as the per-timestep cell
  backwards always did; every shape is fixed before any kernel runs, so a
  forged state gives only wrong gradients. Packed sequences, `proj_size` and
  mixed dtypes run one timestep at a time as before.
- A unidirectional stack of 2 to 16 layers is one operation,
  `reflop.lstm_stack` / `reflop.gru_stack` (ADR-078). While the worker
  records a captured step as a CUDA graph, the layers run side by side on
  streams of their own, each a few timesteps behind the one below; every
  other execute runs the same kernels one layer after another, so the
  results are the same bit for bit. Dropout masks between layers are drawn
  on the client with the same calls PyTorch makes, so they are PyTorch's
  masks, and the operation itself draws no random numbers.
- Measured on the Owner (RTX 5070, the Guest on the same machine over TLS,
  a sandboxed reflopd, captured training steps of the live suite's
  two-layer models over 64 timesteps): LSTM 3.87/4.71/5.13 ms in 0.6.0 →
  1.01/1.50/2.52 ms at batch 8/32/128, GRU 3.33/4.40/5.31 →
  0.99/1.49/2.47 ms (native cuDNN: about 0.5/0.6/1.7 and 0.3/0.3/1.0 ms).
  Eager steps: LSTM at batch 128 121.6 → 4.9 ms. A three-layer LSTM with
  dropout 0.3 took 1.22/1.86/3.52 ms. On a server CPU session at batch
  32, eager LSTM steps took 21.7 ms instead of 361.5. The live suite from
  the MacBook Guest has not been run on this release yet.
- Results round differently from 0.6.0 in the last bits (about 1e-7
  relative in float32, from the order of the sums; reFLOP and native cuDNN
  differ by about 3e-4). They are the same from run to run, and match
  PyTorch's own RNN to 1e-12 in float64. Gradients of gradients
  (`create_graph=True`) work as before.
- GPU memory: a kept CUDA graph of a stack holds more (106–428 MiB in these
  runs against 38–172 MiB one layer at a time): each stream gets its own
  cuBLAS workspace and memory pool. The capture's memory rule (half the
  free GPU memory, the Guest's quota) still applies.
- Owners: the new capability `rnn_sequence` (on by default) turns all of
  this off with `capabilities = { rnn_sequence = false }` in `[ops]`, which
  also gives back 0.6.0's exact results. With `rnn_fused = false` the
  operations write the cells out instead of calling the fused kernels.
- A captured program with one of these operations may be recorded as a
  CUDA graph however few operations it has (ADR-076 asked for 32).

## 0.6.0 (2026-12-02)

Captured steps replay as CUDA graphs on the GPU. Update the daemon; every
0.5 and 0.4 client works with it, and the client changes only for
in-process sessions.

- A GPU worker may record a Guest's captured step (`reflop.capture`) as a
  CUDA graph and replay it with one launch, instead of launching each of
  its kernels from Python (ADR-076). Guests cannot ask for it and send only
  FlopIR as before; the opset still has no CUDA graph ops. The worker
  records only programs it has validated, and only those whose runtime
  checks are index-range checks. Before every replay it runs those checks
  on stand-in tensors that carry the current inputs' shapes and value
  ranges, so an out-of-range index is refused with the same error as
  without a graph. A program with any other runtime check is never
  recorded. Inputs that change between steps are copied into the graph's
  buffers and outputs are copied out of it, so server tensors are still
  never written in place. Results are bit-identical to the usual path,
  dropout included.
- The worker decides per program by measuring: after 3 executes with the
  same Python numbers, it times 5 executes the usual way and skips programs
  the GPU paces; otherwise it records the graph, times 5 replays and keeps
  the graph only if it is at least 3 % faster. Each decision is a `cuda
  graph:` line in the daemon log.
- Measured live (RTX 5070, Guest on a MacBook over Tailscale, batch 128,
  data on the server) against 0.4.5: a captured LSTM step takes 5.02 ms
  instead of 19.16 and keeps 34.5 % of native speed instead of 9.0 %; GRU
  5.23 ms instead of 14.05 (20.6 % instead of 7.7 %). The worker's log puts
  a factor of about 2 of that on the graphs (LSTM 10.47 → 5.03 ms per
  execute on the server), the rest on 0.4.6 and 0.5.1. At batch 8 and 32,
  captured attention steps take 40 % less time and the CNN 23–31 % less.
  GPU-bound steps (GPT, ResNet-18, the U-Net, and large batches) are not
  recorded and are unchanged. Steps under about 0.5 ms (MLP, LoRA) get
  faster on the server but gain little on the Guest, where the request
  sets the step time.
- GPU memory: a kept graph held 4–114 MiB in that run, at most two per
  session, and a worker's first graph adds 68 MiB for PyTorch's stream
  pool until the worker exits. A graph is recorded only if it fits in half
  the GPU's free memory and in the Guest's device memory quota.
- Owners: the new capability `cuda_graphs` (on by default, GPU sessions
  only) turns this off with `capabilities = { cuda_graphs = false }` in
  `[ops]`. reflopd passes it to the worker in `WorkerInit.cuda_graphs`
  (field 12). In-process sessions (`reflop.device(local="cuda")`) record
  graphs only with `REFLOP_LOCAL_CUDA_GRAPHS=1`.
- `aten.arange` with integer arguments gives its output an exact value
  range, as argmax and randperm do (ADR-065). An embedding indexed by
  position ids from `arange`, as in GPT, no longer waits for the GPU to
  measure them before its bounds check.
- `benchmark/report/2026-12-02-0.6.0/` publishes the live run of this
  change against 0.4.5; the README and the Guest and Owner guides take
  their numbers from it.

## 0.5.1 (2026-12-01)

Faster captured steps for recurrent models. Update both the client and the
daemon for the whole gain; every 0.5 and 0.4 client and daemon still work
together.

- The client records fewer views. Each output of `unbind`, `split` and
  `split_with_sizes` is recorded as the one view it is (`select` or
  `slice`); before, the whole op was recorded again for every output read,
  so an LSTM step ran 128 `unbind`s of 64 views each to use one view of
  each. `t(t(x))` and a transpose undone by the next one, which autograd
  makes for every linear layer's weight gradient, are no longer recorded at
  all. A captured LSTM step at batch 128 goes from 2,550 to 2,032 operations
  (#101).
- The worker's executor spends less time per operation: it calls PyTorch's
  C++ entry point directly, runs operations with several outputs on its
  short path, and leaves out keyword arguments equal to their defaults
  there. Every per-execute check still runs (#101).
- Worker time per captured step at batch 128 (RTX 5070): LSTM and GRU about
  30 % shorter, LoRA 9 %, MLP 7 %; models whose steps are bound by the GPU
  (GPT, ResNet-18, the U-Net) are unchanged. Results are bit-identical to
  0.5.0.
- README: a picture of the Owner and the Guest replaces the table at the
  top, and the opening sections are reworded (#100).

## 0.5.0 (2026-11-30)

Recovery that puts back everything, also in a new process. Update the
client for both; update the daemon for `reflop.resume`. Every 0.4 client and
daemon still work together, and a 0.5.0 client works with a 0.4 daemon
except for `reflop.resume`.

- `reflop.checkpoint_state({"model": ..., "optimizer": ..., "loader": ...})`
  rewinds state the Guest keeps on its own machine when `reflop.recover()`
  continues from a checkpoint. Before, only the server was rewound: a plain
  Adam or AdamW kept its newer step count against the restored moments, so
  training went on with slightly wrong numbers and no error, and the data
  loader and schedulers kept going. At each checkpoint the client copies
  the objects' `state_dict()`s (reFLOP tensors stay on the server), keeps
  one copy per checkpoint the server might come back to, and loads the
  matching one; without a match `recover()` raises instead of mixing state.
  The CPU random number generators (torch, Python's `random`, numpy's
  global one) are rewound too, unless `rng=False`. Client only (ADR-074).
- `reflop.resume("runs/exp1", {...})` continues a run in a new process
  after a crash, a kill or Ctrl-C. The first run writes each checkpoint's
  Guest-side copy to the directory (JSON and safetensors, nothing pickled);
  the next run ends the earlier session if it still waits on the server,
  recovers its checkpoint, puts the restored tensors back into the model and
  optimizer by their `state_dict()` names and loads the rest. An uncaught
  exception or Ctrl-C keeps the checkpoint for 24 hours; a normal end
  deletes it as before. Needs reflopd 0.5.0: `CloseSession` can now keep the
  session's checkpoint (`keep_checkpoint` capability, ADR-075).
- Replaying the steps after a checkpoint is on hold (#98): the rewound loop
  redoes them.

## 0.4.8 (2026-11-30)

Fixes for the worker's input checks and for the Python client on machines
without a GPU. Update the daemon for the worker fixes and the client for the
client fix; every 0.4 client and daemon still work together.

- The worker refuses CPU flash attention calls
  (`_scaled_dot_product_flash_attention_for_cpu` and its backward) whose
  shapes are not the ones the forward produces: query `(B, H, L, E)`, key
  and value `(B, H, S, E)`, one dtype, a non-empty head count, non-empty
  sequences in the forward, and in the backward `out`, `grad_out` and
  `logsumexp` of the forward's shapes. PyTorch's kernels trust these shapes:
  inconsistent ones made them read or write past an input, or end the
  worker. Only a raw graph sends these ops (the client records
  `reflop.sdpa`), and only to a CPU session.
- On a GPU session, `embedding_renorm` with an empty embedding dim is
  refused. PyTorch's CUDA kernel read through the empty weight's null data
  pointer, which ended the session's CUDA context.
- The worker refuses, at registration, calls PyTorch's kernels refuse only
  after allocating their output: bitwise ops and shifts with a float or
  complex result (shifts also on bool), `heaviside` with two dtypes,
  `embedding_renorm` with a weight that is not 2-D, `adaptive_avg_pool1d`
  with an empty length, and `avg_pool1d` with a size past int32.
- On a machine without a GPU, a backward that ran before `reflop.device()`
  (even one on CPU tensors) made every later backward on reFLOP tensors
  fail with `device_ready_queues_.size() INTERNAL ASSERT FAILED`. `import
  reflop` now registers the device when PyTorch sees no other accelerator
  (about 4 ms, plus 10 ms to count CUDA GPUs without initializing CUDA).
  With a GPU, registration still waits for `reflop.device()`, so a local
  CUDA backward keeps working until then (GH#55). A backward that ran
  before `import reflop` still cannot be repaired; reFLOP now raises a
  `ReflopError` that says so (ADR-073).
- The meta/kernel parity test covers 106 more operators (GH#87), about
  91,000 cases on CPU and 93,500 on CUDA.

## 0.4.7 (2026-11-30)

Attention runs as one server-chosen operation, with PyTorch's fused kernels
on the GPU, and `reflop.capture` measures which graph replays faster. Update
both the client and the daemon to get it; every 0.4 client and daemon still
work together (an older daemon keeps PyTorch's math decomposition, and an
older client sends what it did before).

- `F.scaled_dot_product_attention` on reFLOP tensors (no mask, no dropout,
  no GQA, 4-D inputs of one floating dtype) records one `reflop.sdpa`
  operation instead of PyTorch's math decomposition, about 25 recorded ops,
  and its backward one more. The worker picks the kernel and builds every
  argument it passes: on a GPU, flash attention for float16 and bfloat16 and
  memory-efficient attention for float32, when head dims are multiples of 8
  up to 256; on a server CPU session, PyTorch's CPU flash kernel; otherwise
  PyTorch's math, written out to give the same results bit for bit. The
  backward recomputes what a kernel needs, so nothing a Guest built reaches
  a fused kernel, and the kernels stay banned as ops (ADR-070, ADR-071,
  GH#74). On an RTX 5070 at batch 128, a captured step of the 4-layer GPT
  takes 9.1 ms instead of 19.0 under bfloat16 autocast (native: 7.8 ms) and
  24.2 ms instead of 26.9 in float32, with 24-40 % less peak memory; eager
  attention steps take 8-25 % less time. Fused kernels round differently
  from math; a session opened with `numerics={"deterministic": True}` keeps
  PyTorch's math. Gradients of gradients still work.
- Inside `reflop.capture`, the first steps of a new attention shape time
  the one operation against the decomposition on the session's device and
  keep the faster (the decomposition only if it is at least 3 % faster).
  This takes about 10 more calls once per shape and session, during the
  Guest's own steps. It replaces fixed thresholds that made captured
  float32 GPT at batch 32 8 % slower (ADR-072).
  `reflop.capture(step, attention="op" | "decomp")` or
  `REFLOP_CAPTURE_ATTENTION` pins one graph for runs that must repeat.
- Protocol: `Execute.timed` asks the worker to wait for the device around
  a graph, so the reported time is that graph's own; daemons that support
  it list `timed_execute`.
- Owners: the new Tier 2 capability `fused_attention` (on by default) lets
  Guests' attention run the fused CUDA kernels; `capabilities = {
  fused_attention = false }` keeps it on the decomposition, on GPUs only.
- `benchmark/report/2026-11-29-fused-attention/` publishes a b01/b02 live
  run of this change against 0.4.5.

## 0.4.6 (2026-11-29)

Captured LSTM and GRU steps run at one steady speed, and a Guest that
connects while sharing is paused is told so. Update the daemon; the client
has no changes besides its version number, and every 0.4 client and daemon
work together.

- A Guest that connects while the Owner has paused sharing (`reflopd
  pause`, `pause --now` or auto-yield) is told so at once: `reflop: server
  paused: the Owner has paused GPU sharing; your requests wait until the
  Owner resumes it`. reflopd sent the pause event only to Guests connected
  when the Owner paused, so a Guest that connected later waited on its
  first request with no message until `reflopd resume` (GH#84). Daemon
  only: every client already prints these events (ADR-069).
- Captured LSTM and GRU steps no longer switch between two speeds. The
  worker's Python garbage collector walked about 475k objects, most of
  them left by PyTorch and the session's start-up, which took ~100 ms
  about every 26 steps, so each 20-step repeat came out either fast or
  slow (GH#83). The worker now freezes its start-up objects out of the
  collector once, before it reports ready. Captured steps at batch 128 on
  an RTX 5070: LSTM 17.7 → 15.1 ms and GRU 19.5 → 16.8 ms (median of 40
  repeats). Other workloads should lose the same occasional pause; that
  was not measured (ADR-068). Daemon only.
- `benchmark/report/2026-11-28-0.4.5/` publishes the 0.4.5 live run against
  0.4.4; the README and the Guest guide take their numbers from it. In the
  live suite, the report now joins native and reFLOP matmul rows, and a04
  compares optimizer parameters in float64, so Adamax on an x86 Guest no
  longer fails when its float32 reference lands on the other side of a
  ReLU tie.

## 0.4.5 (2026-11-28)

LSTM and GRU train 2.2–2.5× faster, and workers start in 1.4 s instead of
3.4 s. Update the daemon; the client has no changes besides its version
number, and every 0.4 client and daemon work together.

- The fused LSTM and GRU cells (`rnn_fused`: `_thnn_fused_lstm_cell`,
  `_thnn_fused_gru_cell` and their backwards) are on by default, like the
  other Tier 2 groups. They were off because the capability once covered
  `_cudnn_rnn`, which is banned since ADR-051; without them the client
  records each cell as its parts, three times the operators. Captured
  steps at batch 8 to 128 on an RTX 5070: LSTM 37–38 → 17 ms, GRU 37–44 →
  17–18 ms; eager steps take about 2.4× less time. Results match the
  decomposition to 1e-7 in float32 and differ by rounding in bfloat16, so
  LSTM and GRU results are not bit-identical to 0.4.4's. Owners who want
  the old behaviour set `[ops] capabilities = { rnn_fused = false }`
  (ADR-067).
- A session lists only the capabilities the Owner allows: `reflop status`
  showed `rnn_fused` while the Owner's configuration turned its operators
  off. A server CPU device no longer lists it at all (the cells have CUDA
  kernels only).
- The compute runtime ships compiled bytecode. reflopd unpacked the
  PyTorch wheels without `.pyc` files, so every worker start compiled each
  module it imported again. Workers now become ready in 1.36 s instead of
  3.35 s (CUDA) and 1.13 s instead of 3.12 s (CPU); opening a session
  takes about 1.3 s. A runtime installed before gets its bytecode once,
  when reflopd 0.4.5 first starts (about 2 s, 140 MB); the `.pyc` files
  are checked against their source's hash on every import (ADR-066).
- `benchmark/report/2026-11-28-0.4.4/` publishes the 0.4.4 live run against
  0.4.1, with what explained the slow LSTM and GRU and the 3.4 s session
  open. The README takes its numbers from it.

## 0.4.4 (2026-11-28)

Faster captured steps for models with max pooling. Update the daemon; the
client has no changes besides its version number, and every 0.4 client and
daemon work together.

- The worker no longer stops the GPU to check pooling indices. A max pool's
  indices are positions in its input whenever every pooling window holds an
  input element, which the worker now works out from the kernel size,
  stride, padding and dilation; the backward's bounds check then needs no
  device synchronization. A window that lies entirely in the padding
  (possible with dilation) still has its indices measured and refused: both
  PyTorch kernels return an index past the input there (ADR-065). Captured
  CNN, ResNet-18 and U-Net steps synchronized one to three times per step
  for this; the CNN's worker time per step at batch 128 on an RTX 5070 fell
  from 1.41 to 0.86 ms (part of GH#20).
- A bounds check whose known range is only a bound (argmax, pooling indices)
  measures the index before refusing it, so a bound alone no longer refuses
  an index that is in range.
- Live suite: opening a session is split into handshake, worker start and
  first op, and `b03` measures the link with plain ssh next to reFLOP's own
  transfers (`link_baseline`, needs `E2E_OWNER_SSH`).

## 0.4.3 (2026-11-28)

Shorter `reflop test` output. Client only: a 0.4.2 daemon is all it needs.

- `reflop test` now leads with a rating: great (70% or more of native speed),
  okay (30 to 70%) or slow (under 30%), in green, yellow or red on a terminal.
  Uploading each batch and eager training take one line each, with a short
  tip only where they cost much more than `reflop.capture`. `--all` prints
  one row per architecture, best first, with colored dots for upload and
  eager (percentages when output is not a terminal or `NO_COLOR` is set).

## 0.4.2 (2026-11-28)

`reflop test`, which scores your connection against native speed on the
server's GPU, and Owner commands that reach a GPU-paired Guest by name.
Update both: the daemon measures and keeps the native times, and an older
daemon gives `reflop test` no score. The 0.4 clients and daemons otherwise
work together.

- `reflop test --<architecture>` measures how fast a model of that kind trains
  over your connection, as a share of the same model trained natively on the
  server's GPU (ADR-064). Pick `--mlp`, `--cnn`, `--resnet`, `--unet`, `--lstm`,
  `--gru`, `--transformer`, `--gpt`, `--lora` or `--autoencoder` (about 10
  seconds each), or `--all` (about 2 minutes). It prints the round trip and
  upload speed it measured, the score with `reflop.capture` and the data on
  the server, with each batch uploaded, and without capture, and what costs
  the most. Nothing runs on your machine's GPU.
- reflopd answers the new NativeBaseline request: the session's worker trains
  reflopd's own copy of the chosen built-in model natively and reports its
  time. reflopd keeps each result in `native_baselines.json`, keyed by GPU,
  runtime, driver, numerics, model and batch, and serves it to every Guest
  after that; it measures only while no other session uses the device.
  Update both: a reflopd older than 0.4.2 gives `reflop test` no score.
- `reflopd revoke`, `unpair`, `users delete`, `kill` and `usage` take a
  Guest's name as `reflopd users` shows it (ADR-062). Since 0.2.10 a Guest
  paired with a GPU has an identity per GPU, named `alice@gpu-…`, and these
  commands answered `no identity named "alice"` unless you passed `--gpu`.
  Without `--gpu` they now act on every identity of the Guest: `reflopd revoke
  alice` revokes alice on every GPU, including an identity from before
  0.2.10, which was the only one revoked before. `unpair` lists what it will
  delete before asking. `users delete` deletes nothing while any of them is
  still active. `--gpu` still narrows a command to one GPU.
- `benchmark/` is now the live suite that produced the README's numbers:
  19 suites of end-to-end tests and benchmarks against a real reflopd,
  including the Owner's controls (ADR-063). It tests this checkout by
  default (`./benchmark/setup.sh --release X.Y.Z` tests a release), touches
  an Owner only when told which, and never a live reflopd in local mode.
  `python -m live.report` writes the comparison of two runs, and
  `python -m live.sanitize` removes addresses, host names and paths before
  one is published. The 0.4.1 run is in `benchmark/report/2026-11-28/`. The
  older harness (`benchmark/scripts/`, `bench/`) is removed; its reports are
  in `benchmark/report/historical/`.

## 0.4.1 (2026-11-27)

Faster executes on the server. Update the daemon. The client has no
changes besides its version number, and every 0.4 client and daemon work
together.

- The worker spends less time in Python per graph node. It kept every
  intermediate value in a dictionary keyed by a Python object and rebuilt
  each node's arguments on every execute. Now values live in numbered
  slots, constant arguments are set up once per graph, and nodes that need
  no runtime check, fix-up, copy or zeroing take a shorter path. Every
  check still runs, and results are the same bit for bit. Replaying
  captured steps on an RTX 5070 at batch 128, steps take 21–25% less time
  for the MLP, LSTM, GRU, transformer, GPT, LoRA and autoencoder benchmark
  models, and 6–11% less for the CNN, U-Net and ResNet-18 (part of GH#20).
- Tests: the sequence fuzzer now sends graphs whose output type promotion
  makes `complex32`, a dtype the wire format cannot carry. It stopped with
  a `KeyError` before any of them reached the worker. The worker refuses
  them, as it should.

## 0.4.0 (2026-11-27)

Checkpoints kept in RAM between disk writes, checkpoints for sessions whose
state fills the GPU, CPU sessions that survive `pause --now`, and fixes for
`copy_` and `reflop.capture` that gave wrong results without an error.
Update both: the daemon for the checkpoint and pause changes, the client for
the `copy_` and capture fixes. Each works with the other's 0.3.x. One
behavior change: a `reflop.capture` step that reads a tensor's value inside
the step on two calls in a row now raises `reflop.CaptureError` instead of
replaying only part of the step.

- Checkpoints are kept in RAM between disk writes (issue #2, ADR-061). With
  `reflopd checkpoints on`, a session's newest checkpoint is now taken every
  minute (`--ram-interval`, at least 30 s) and kept in the Owner's RAM; reflopd
  writes it to disk every `--interval` as before, when the session's worker
  ends, and when reflopd stops. A worker crash, the watchdog, a rail, eviction
  or a reflopd restart now loses at most a minute of work, not up to the disk
  interval, with no more disk writes. RAM checkpoints together use at most
  half of the RAM workers may use and are dropped first when the RAM rail
  needs the memory. `--ram=false` turns them off. Update both: the client
  then uses the shorter interval and says where checkpoints go.
- A session whose state fills the GPU gets checkpoints. They were skipped
  every time, for lack of room for a second copy; now the checkpoint that
  goes to disk copies the state while the session's requests wait (8 GiB:
  about 1.2 s, once per disk interval), and the Guest is told once.
- `reflopd pause --now` freezes CPU sessions instead of killing them, and
  `reflopd resume` thaws them.
- `b.copy_(a)` between two reFLOP tensors copies `a`. Once `a` had been
  sent to the server, `b` was made to point at `a`'s server tensor instead:
  changing `a` afterwards (`a.add_(1)`) changed `b` too, and when `a` was
  freed, the next read of `b` failed with `UNKNOWN_HANDLE`. `torch.optim.LBFGS`
  failed that way on its second step (GH#61); it now matches native PyTorch.
- `b.copy_(cpu_tensor)` into a reFLOP tensor frees the server tensor it
  replaces. Each such copy kept one server tensor until the session closed
  (non-capturable ASGD did this every step), and `reflop.recover()` could
  then mark `b` as lost.
- `reflop.capture` no longer skips part of a step. When a step read a value
  on your machine partway through (`.item()`, `.cpu()`, `if t:`), or recorded
  more than 20,000 operations, replays ran only the work after that point and
  silently dropped the rest. A step that reads a value on two calls in a row
  now raises `reflop.CaptureError` with the reason, as drifting Python scalars
  do; non-capturable `ASGD` and `LBFGS` steps are refused this way (GH#62).
  While capture records a step, it keeps the step in one graph up to the
  server's `max_nodes` (1,000,000 by default), so long steps replay whole. A
  step longer than that runs eagerly, with a warning.
- Under `reflop.capture`, `buf.copy_(x)` from a CPU argument `x` updates
  `buf` on every replay. Replays used to leave `buf` as the second call wrote
  it, though values computed from it inside the step were right.

## 0.3.2 (2026-11-26)

Fixes for the worker and the Python client, and session numerics the
client can ask for. Update the daemon for the worker fixes and the client
for the rest; they work with each other's previous versions, and
`numerics=` works with every reflopd.

- `reflop.device(numerics={...})` opens a session with the numerics you
  ask for (`tf32_matmul`, `tf32_cudnn`, `deterministic`,
  `cudnn_benchmark`); the ones you leave out keep the Owner's defaults.
  `reflop.numerics(device)` reports what a session runs with. reflopd
  already accepted these requests, but the client never sent them. A
  server that does not apply a requested setting makes `reflop.device()`
  raise.
- An in-process session (`reflop.device(local=...)`) no longer leaves its
  numerics in your process. It applied its TF32, cuDNN benchmark and
  deterministic switches to the whole process and kept them, so native
  PyTorch code that ran afterwards, and later in-process sessions, used
  them too. Each request now runs with the session's switches, and yours
  are back when it returns.
- Benchmark: the correctness suite compares like with like (GH#19).
  Remote CUDA runs are checked against native CUDA on the Owner's GPU,
  in a separate process, under the session's numerics, with deterministic
  algorithms on both sides, BatchNorm on PyTorch's own CUDA kernel (the one
  the worker runs) and single-tensor optimizers (as reFLOP's tensors get);
  they were checked against the CPU. Server-CPU runs
  are checked against native CPU with the worker's thread count
  (`server_cpu_threads`, PyTorch's default when unset). The ResNet-18
  failures were not reFLOP's: on the CPU the reference ran on 4 threads
  against the worker's 16 (and, in the original run, on a Mac against an
  x86 Owner); on CUDA, native PyTorch picks cuDNN's BatchNorm, which sums
  in another order, and ResNet-18 at batch 8 turns that 1e-7 into 1.9% by
  the second step, native against native. On the Owner, all 40
  correctness cases now pass, ResNet-18 bit for bit on both devices.
- The worker no longer changes server tensors in place. Training-mode
  `native_batch_norm`, which clients up to 0.2.3 send for every BatchNorm
  forward, wrote the new running statistics into the bound tensors, and so
  did `_native_batch_norm_legit`; a checkpoint written at the time could
  save statistics from a later step, or half of each. The kernels now
  write copies, and the statistics' handles point at the copies when the
  execute finishes, so old clients' training keeps updating its statistics.
  A failed execute no longer leaves them half updated (GH#49).
- The worker refuses an `atan2.out` whose `out` has another shape than the
  result. It resized the stored tensor bound to `out`. The Python client
  never sends `atan2.out`.
- An operation the server lacks no longer fails when its decomposition uses
  another operation the server lacks. `threshold_backward` (ReLU's backward), for
  example, failed with "aten.to.dtype is not available on this server", even
  under the default `"auto"` placement. A view operation reached from inside a
  decomposition, such as `to.dtype`, now decomposes on the client, so
  `threshold_backward` runs on the server, also under `"remote"`. Under
  `"auto"`, any decomposition that still cannot run on the server runs the
  whole operation on your CPU, with the usual one-time warning (GH#56).

## 0.3.1 (2026-11-25)

Fixes for the Python client, the daemon's quotas and the worker. Update the
client and the daemon; they work with each other's previous versions.
Owners who set quotas without `--gpu` since 0.2.10: run `reflopd quota
show` after updating (see the quota entry below).

- The `--upload-bandwidth` quota limits every byte a Guest sends (tensor
  uploads, tensors sent with a graph, datasets, graphs), on all of the
  Guest's connections together. It used to apply to dataset uploads only, so
  training that uploads a batch every step was not limited (GH#17).
- `reflopd quota set alice` (and `quota clear`) without `--gpu` now reaches
  a Guest paired with one GPU, and says which GPU. Since 0.2.10 it stored
  the quota under the plain name, which no GPU pairing has, so the quota
  limited nobody. A Guest paired with several GPUs needs `--gpu`, and a name
  no pairing has is refused. Check `reflopd quota show`: quotas stored that
  way are marked "limits nobody"; clear them and set them again.
- C API: `reflop_fetch` with `buf == NULL` (a size query) answers from the
  handle's known size, without downloading the tensor (114 ms for 64 MiB
  before, on a local connection).
- The worker refuses an `_embedding_bag_backward` whose offsets have one
  entry more than the bags (the `include_last_offset` layout) but whose last
  offset is less than the number of indices. The CPU kernel read past the
  end of `grad` for it. `nn.EmbeddingBag` training sends the last offset
  equal to the number of indices and is not affected.
- The parity tests generate the same inputs in every run.
- Threads can share a reFLOP device. Each session records and runs one
  operation at a time, so a thread that flushes (for example `.item()`)
  while another records no longer crashes with `IndexError`.
- `torch.linalg.inv`, `solve` and `cholesky` (and `Tensor.inverse`) run on
  the server. The client fetches the small `info` tensor and raises
  PyTorch's own `LinAlgError` for a singular or non-positive-definite
  matrix. They used to be refused, or to run on your machine under the
  default placement.
- An error in backward (an operation the server cannot run, a lost session,
  a tensor hook that raises) is raised by `.backward()` or
  `torch.autograd.grad()`. It used to abort the process with `terminate
  called without an active exception`. Gradients the failed operation would
  have produced raise the same error when read.
- Backward follows the caller's `placement()`: under `"local"` it no longer
  runs on the server, and under `"remote"` it no longer falls back to your
  machine. Tensors that backward creates go to the session of the tensor
  `.backward()` was called on.
- Known limits: a local CUDA backward in a process that uses reFLOP still
  fails inside PyTorch, and an exception from a `grad_fn` or module backward
  hook still ends the process. See "What works and what does not" in the
  Guest guide.
- A 0-dim tensor from another session joins an operation the way a 0-dim
  CPU tensor joins one on CUDA, so `clip_grad_norm_` works on a model that
  is not in session 0. A 0-dim tensor that needs a gradient, or that the
  operation writes to, still raises the "different server sessions" error.

## 0.3.0 (2026-11-25)

The worker checks more of what a Guest sends (ADR-049 to ADR-051). Update
the daemon and the client together: an older client works with this daemon,
but on a server-CPU session this client needs this daemon for eval-mode
BatchNorm with gradients (an older daemon fails it with an internal error).

- The worker refuses during validation, before it allocates anything, the
  operator calls that a kernel would refuse after allocating or crash on.
  It also predicts the exact output shapes and dtypes of each device's
  kernels, and the client records the same ones. EmbeddingBag's backward,
  a BatchNorm as a model's first layer and `F.logsigmoid`'s backward on
  CUDA used to fail with an internal or binding error and now match PyTorch.
- Operators that allocate from their arguments, such as `arange`, take
  literal values, not scalar graph inputs. The Python client already sends
  literals.
- Float8 tensors are accepted only by the operators whose CUDA kernels take
  them; `docs/OPSET.md` marks them `FP8`.
- The fused CUDA attention kernels and `_cudnn_rnn` are refused, because
  they crash on malformed input. The Python client never sent them.
- `_ctc_loss` no longer returns uninitialized memory in `log_alpha`.
- Gathering from a dataset with several shards no longer copies the whole
  dataset in host memory, and a dataset the worker refuses always closes
  its files.
- A snapshot or checkpoint with an invalid RNG state or too many dimensions
  is refused before anything is restored.
- New tests compare the worker's checks with PyTorch's kernels on CPU and
  CUDA, and a new fuzzer drives uploads, fetches, datasets, snapshots and
  checkpoints, nightly as well.

## 0.2.11 (2026-11-24)

- New GPU pairings use short names like `nvidia-mx450` and `nvidia-h100-2`.
  Change a saved name with `reflop rename <old> <new>`.
- `reflop status` shows whether each pairing is online in a compact table.
- When a TLS connection is refused during pairing, the client shows how to
  allow the refused port through UFW on the Owner's machine.

## 0.2.10 (2026-11-24)

- Owners can list cards with `reflopd gpu list`, choose which ones to share
  with `reflopd up --gpu`, and create a separate invite for each card.
- Guests can pair with multiple GPUs on one daemon, list their pairings with
  `reflop status`, and select a default for new sessions with `reflop use`.
- Existing pairings keep their access. Update both the daemon and the Guest
  client to use GPU-specific invites.

## 0.2.9 (2026-11-24)

This patch strengthens worker validation and fixes in-process CUDA checkpoint
corruption and explicit session selection. The wire protocol and supported
operator list are unchanged.

- The worker checks more operator arguments before allocating outputs and
  validates additional inputs before launching their kernels.
- Graph memory estimates account for storage held alive by views and for
  copies made when returning non-contiguous views.
- CI compares worker validation with native PyTorch kernels and fuzzes graph
  registration and execution. A longer fuzz run is scheduled nightly.
- Serialization handles one-element strided tensors in TensorPack uploads
  and worker results and snapshots.
- Reopening an in-process CUDA session no longer corrupts snapshots or
  checkpoints. Closing or replacing the local worker now waits for the
  writer and unregisters its staging buffers before releasing them.
- `reflop.device(index)` accepts integer indexes from 0 through 127 and
  rejects invalid indexes before looking up or opening a session.

## 0.2.8 (2026-11-23)

This patch fixes complex `conj()` views and backward through `select` and
`diagonal`, and makes reflopd check seven view and scatter operators before it
allocates memory. Owners: update reflopd for the backward fix and the checks.
The `conj()` fix is in the Guest client and works with an older daemon.

- `conj()` on a complex reFLOP tensor gives conjugated values. Before, arithmetic
  on the view could return the unconjugated input, and reading the view,
  `resolve_conj()`, `.imag`, `@` and `view_as_real` raised errors. Writes
  through a `conj()` view reach its base. `torch.conj_physical` runs on the
  server instead of the client CPU.
- `as_strided` on a `conj()` view raises `UnsupportedOperatorError`, as do
  views that set PyTorch's negative bit (`torch._neg_view`).
- reflopd's worker applies the conjugate and negative bits before it stores,
  returns or snapshots a tensor. A graph that ends in `aten._conj` no longer
  fails when its result is read.
- The in-process worker (`reflop.device(local=...)`, `reflop verify`) runs with
  the dispatch state of a worker process. Its results no longer change when a
  flush starts inside PyTorch dispatch, as `.cpu()` does.
- Backward through `select` and `diagonal` works on every dim. reflopd checked
  the dims of `select_backward` and `diagonal_backward` against `grad_output`,
  which has fewer dims than the input. So `x[:, 0].sum().backward()`,
  `x[..., -1]`, `.real`, `.imag` and most `diagonal(dim1, dim2)` grads were
  rejected with `INVALID_GRAPH`. Owners: update reflopd.
- reflopd now rejects a `select_backward`, `diagonal_backward` or
  `slice_backward` with an out-of-range index, identical diagonal dims, or a
  `grad_output` that does not fit `input_sizes` at registration. Before, these
  graphs registered, and the kernel allocated its output before it raised.
- reflopd also rejects a `select_scatter`, `slice_scatter`, `diagonal_scatter`
  or `as_strided_scatter` that PyTorch's kernel would refuse at
  registration: a bad index, dims or offset, a `src` of the wrong shape, an
  `as_strided` view past the end of storage, or one that writes an element
  twice through a zero stride. It accepts everything else PyTorch accepts.

## 0.2.7 (2026-11-22)

This patch fixes seeding, large tensor reads, and CPU placement in the Guest
client. It works with your existing daemon.

- `reflop.seed(n)` seeds all open sessions and applies the same seed to future
  sessions. A CPU session opened by `placement("remote-cpu")` leaves the
  default session in place, so calls such as `reflop.load(name)` still use it.
- Reading a large unflushed tensor with `.cpu()` downloads it in chunks when
  the result is too large for an inline response.
- `placement("remote-cpu")` uses the selected device's Owner and Guest
  identity when it opens or reuses a CPU session. If the selected Owner
  offers no CPU device, the operation raises an error.

## 0.2.6 (2026-11-21)

A Guest can no longer get another Guest's session killed by using up host
RAM, and operations that run on the client no longer lose their writes to
reFLOP tensors. Owners: update reflopd for the memory fix; the placement fix
is in the Guest client.

Updating from 0.2.0 still needs the version named (see 0.2.1). From 0.2.1 or
later, plain `update` works.

Owner:

- One Guest can no longer get another Guest's session killed by using up
  host RAM (#16). Workers shared one cgroup memory limit, so when it was
  reached the kernel killed the largest worker, which was not always the one
  growing. Each worker now also gets its own limit, what it uses plus 7/8 of
  the pool's free headroom, which the RAM rail updates twice a second; a
  worker that keeps growing reaches its own limit first and is the one
  killed. Suspended workers have no limit of their own while their GPU memory
  is in host RAM. A new worker's budget is the free headroom, not the whole
  pool.
- Inside the worker, all uploads in progress count together against the
  host budget (each one allocates its whole buffer up front, so parallel
  uploads could each take a full budget), finishing an upload no longer
  copies the data twice more (about 3x the tensor at the peak), and a fetch
  holds about two copies of the data instead of four. Needs the Owner to
  update reflopd.

Guest:

- An operation that runs on the client and writes to a reFLOP tensor updates
  it. Running locally works on fetched copies of the inputs, and an in-place
  operation, an `out=` argument or a write through a view changed only the
  copy: the tensor silently kept its old value. In the default `"auto"`
  placement this happened when the cost model ran such an operation locally
  (`x.scatter_add_(0, index, src)` with a small `x` and large client
  tensors); under `placement("local")` it happened for every in-place
  operation, so training there never updated its parameters. Writing
  operations now run their functional form (locally when placement says so)
  and write the result back, and views of a reFLOP tensor stay views of it,
  also under `"local"` (ADR-034).

## 0.2.5 (2026-11-21)

A value read after a request that failed on the server is never returned
stale. Only the Guest client changes; reflopd is the same apart from its
version. The README and the Guest guide have the 21 November benchmark
numbers.

Updating from 0.2.0 still needs the version named (see 0.2.1). From 0.2.1 or
later, plain `update` works.

Guest:

- A value read after a request that failed on the server is never returned
  stale. Executes are sent without waiting; when one failed (an index out of
  range found at run time, an out-of-memory error, a binding error), the
  tensors it would have written kept their old contents, and the next
  `.item()`, `.cpu()` or similar returned that old data with no error. The
  error surfaced one read later. A `reflop.capture` step whose replay failed
  returned the previous call's loss exactly (benchmark B2). Now every read
  that waits for the server, and `reflop.save` and `reflop.load`, raises an
  earlier failure first. `print(t)` still never raises; it shows the error,
  and the next read raises it (ADR-033).

## 0.2.4 (2026-11-21)

CTC loss training works, and BatchNorm statistics are updated when the
forward's output is not used. Owners: update reflopd for CTC training; the
BatchNorm fixes are in the Guest client only.

Updating from 0.2.0 still needs the version named (see 0.2.1). From 0.2.1 or
later, plain `update` works.

Owner:

- reflopd validates and runs the CTC loss backward (`_ctc_loss_backward`).
  Before, it rejected every such graph, because PyTorch has no meta kernel for
  it. The worker now supplies one, and it first checks every input shape
  exactly: PyTorch's backward kernels read `grad`, `neg_log_likelihood` and
  `log_alpha` unchecked, and a short `log_alpha` crashes the CPU kernel
  (ADR-032).

Guest:

- Training with `F.ctc_loss` works: `.backward()` used to abort the process
  (`terminate called without an active exception`), with int lengths too. It
  needs this client and a reflopd from this release; an older reflopd rejects
  the backward with "cannot be validated (no meta kernel)".
- BatchNorm's `running_mean` and `running_var` are updated when the forward
  pass's output is not used, as in a BN recalibration loop. Before, only
  `num_batches_tracked` went up. `native_batch_norm` does not mark the
  statistics as written in its schema, so the client treated it as a pure
  function, and the statistics changed only through the kernel's in-place
  side effect on the server, which is skipped when the output is unused. The
  client now records the update itself. Eager training steps with many BN
  layers are a few percent slower (ResNet-18: about 3%).
- BatchNorm in eval mode with gradients (fine-tuning with frozen statistics)
  works in a server-CPU session. It failed with "output is torch.float32[0],
  validated torch.float32[8]": PyTorch's CPU kernel returns empty saved
  statistics in eval mode, its meta kernel full ones.

## 0.2.3 (2026-11-21)

Guest fixes: default-dtype `randint`/`randperm`, `reflop.capture` after a shape
change, `F.ctc_loss` with tensor lengths, and CUDA autocast under `reflop run`.
Only the Guest client changes; reflopd is the same apart from its version.

Updating from 0.2.0 still needs the version named (see 0.2.1). From 0.2.1 or
later, plain `update` works.

Guest:

- `torch.randint` and `torch.randperm` on the reFLOP device work with their
  default dtype (int64). Before, they failed with `KeyError: 4`; an explicit
  `dtype=torch.int32` worked.
- `reflop.capture` captures again when the arguments' shapes change. Before,
  the second call with a new batch shape (a smaller last batch, say) replayed
  the old graph and failed with a BINDING error ("bound tensor is
  [16,784], the graph expects [32,784]").
- `F.ctc_loss` with lengths given as tensors works. Before, it raised
  `NotImplementedError` (no meta kernel). The lengths are read on the client,
  so lengths on the reFLOP device cost one fetch. The CTC backward pass still
  does not work on reFLOP.
- Under `reflop run`, `torch.autocast("cuda", ...)` (also
  `torch.amp.autocast` and `torch.cuda.amp.autocast`) runs on the reFLOP
  device. Before, float16 did nothing and bfloat16 raised "Torch not compiled
  with CUDA enabled". `torch.cuda.is_bf16_supported()` asks the server, and
  `torch.is_autocast_enabled("cuda")` and `torch.get_autocast_dtype("cuda")`
  report the reFLOP device.
- `reflop run` with a local worker (`REFLOP_LOCAL=cpu`, for tests and
  diagnostics) no longer deadlocks on the first `.cuda()` after
  `torch.manual_seed`.

## 0.2.2 (2026-11-19)

reflopd bounds the requests it holds while execution is paused (#15), and the
Go module moved to github.com/reflopai/reflop.

Updating from 0.2.0 still needs the version named:
`reflopd update --version v0.2.2` and `reflop update --version v0.2.2` (see
0.2.1). From 0.2.1, plain `update` works.

Owner:

- Requests a Guest sends while execution is paused are now bounded: at most
  4096 requests and twice `max_frame_bytes` per session, and 1 GiB for all
  sessions together. Past that, a request is answered with `ERROR_PAUSED`.
  Before, the queue had no limit, and a Guest that kept sending during a pause
  (including one started by `yield --auto`) could grow reflopd until its
  cgroup OOM-killed it, ending every session (#15).
- A session that ends during a pause now answers its held requests with
  `SESSION_LOST`; before, they were never answered.
- Requests sent while `resume` is still forwarding held ones queue behind
  them instead of overtaking them.

Development:

- The Go module path is now `github.com/reflopai/reflop`, matching the
  repository's new home. Go code that imports reflop packages needs the new
  path; the generated protobuf code was regenerated with the same protoc
  29.5 and protoc-gen-go 1.36.12.
- The client caches operator names on the dispatch path instead of
  formatting them several times per traced op.

## 0.2.1 (2026-11-19)

The sandbox isolation probes now run in CI (#3, ADR-031), and every link
points at the repository's new home, github.com/reflopai/reflop.

Owner and Guest:

- `reflopd update`, `reflop update` and `install.sh` download releases from
  github.com/reflopai/reflop.
- reflopd and the client at 0.2.0 or older cannot find this release by
  themselves: they fail with "could not determine the latest release",
  because they read the version from GitHub's redirect and the old address
  now redirects to the new one first. Name the version instead:
  `reflopd update --version v0.2.1` and `reflop update --version v0.2.1`.
  Both still check the signature. From 0.2.1 on, plain `update` works again.

Development:

- CI runs the sandbox isolation probes inside real sandboxed workers, with
  user namespaces off and on, on sandbox pull requests, every push to `main`
  and nightly (#3, ADR-031). In strict mode (`REFLOP_TEST_STRICT=1`) the test
  fails instead of skipping when Landlock, seccomp or the runtime is missing,
  and when a probe target does not exist.
- The CUDA isolation probes skip when the installed runtime has no CUDA,
  instead of failing.

## 0.2.0 (2026-11-18)

Session state survives more failures (#2, ADR-028, ADR-029, ADR-030).

Owner:

- `reflopd pause --now` no longer ends sessions: it suspends each GPU worker,
  moving its GPU memory to host RAM, and `reflopd resume` brings it back. A
  worker is still killed when host RAM is short, a kernel does not finish
  within 10 seconds, the driver is older than 550, or it runs on the CPU.
  `pause --now` reports what it did. `reflopd yield --auto --suspend`
  (off by default) also suspends while auto-yield pauses Guests.
- `reflopd checkpoints on|off [--interval]` lets Guests checkpoint their
  sessions. Off by default; the interval defaults to 10 minutes and can never
  be shorter than 5. Checkpoints write the Guest's whole state to disk each
  time, which wears SSDs, and double that state's GPU memory while they are
  copied: turning them on prints the worst case in red.
- Snapshots are now synced to disk before they count as saved, never replace
  the previous file on a failed write, and count against the disk rail and
  the storage quota while they are written. A restore adds all of its tensors
  or none.

Client:

- `reflop.save(name, state_dict)`, `reflop.load(name)`, `reflop.snapshots()`
  and `reflop.delete_snapshot(name)` keep tensors on the server.
- `reflop.device(checkpoint=True)` checkpoints the session at step boundaries,
  at the Owner's interval or a longer `checkpoint_interval`, and warns in
  yellow that the state's GPU memory doubles during a checkpoint. After a
  `SessionLostError`, `reflop.recover()` continues from the last checkpoint
  and returns the value set with `reflop.checkpoint_tag()`.

## 0.1.14 (2026-11-17)

On macOS, `reflop run` keeps OpenMP on one thread (#7, ADR-027).

Client:

- On macOS, `reflop run` sets `OMP_NUM_THREADS=1` for the program unless the
  variable is already set, and says so when it starts. PyTorch on macOS ships
  its own OpenMP runtime; a second one in the same process (scikit-learn,
  xgboost, conda, Homebrew) can crash or hang the program. A value you set,
  even an empty one, is kept. Linux and `import reflop` are unchanged; for
  `python train.py` on a Mac, set the variable yourself.
- `reflop doctor` lists the OpenMP runtimes your packages install and the
  ones loaded with torch, and names the package each came from. On macOS two
  loaded runtimes fail the check; a second installed one is a new `WARN` line,
  which does not change the exit status.
- After a crash on macOS, `reflop run` points at `reflop doctor` when OpenMP
  was already on one thread, and at `OMP_NUM_THREADS=1` when you chose more.

## 0.1.13 (2026-11-17)

`reflop run` and the client no longer fail silently (#8).

Client:

- When a signal kills the program `reflop run` started, reflop names the
  signal and exits with 128 + n, as a shell would. Before, it printed nothing
  and exited 245 for a segfault. Only the program name is printed, not its
  arguments. On macOS a crash also points at the OpenMP workaround (#7).
- `reflop run` sets `PYTHONFAULTHANDLER=1` for the program unless it is
  already set, so a native crash prints the Python stack of every thread.
- `reflop run` no longer dies on Ctrl-C or `Ctrl-\` before the program does, so
  the program's traceback is not lost. A SIGTERM sent to reflop is passed on
  to the program.
- With `REFLOP_DEBUG=1`, `reflop run` prints the program's pid, and
  `kill -USR1 <pid>` or `Ctrl-\` prints the Python stack of every thread
  without stopping it. This finds where a hung program is stuck.
- `REFLOP_DEBUG=1` also logs each connection step to stderr: the ssh command
  or TLS address, handshake, authentication, session open, reconnects, and
  why a connection ended. `REFLOP_DEBUG=0` now turns it off. It is documented
  in the Guest guide (Troubleshooting) and in `reflop run --help`.
- In SSH pipe mode, connection errors now end with the last lines ssh wrote
  to stderr, such as `Permission denied (publickey)` or `Connection refused`,
  sanitized and bounded (ADR-026). Before, they were thrown away.
- At exit, the client waits up to 5 seconds for requests still in flight and
  prints any error from them that was never raised. Before, a script whose last
  steps failed on the server could end with status 0 and no message.

## 0.1.12 (2026-11-15)

Unpairing (#6, ADR-025). A Guest can now pair again with a server it was
paired with, once both sides have unpaired, in either order.

reflopd:

- New `reflopd unpair <name>`: `revoke` and `users delete` in one step. It
  asks first, because it deletes the Guest's datasets and snapshots; pass
  `--yes` in scripts.
- When a Guest runs `reflop unpair`, reflopd revokes that identity at once,
  logs it, writes a `guest_unpaired` audit record, and lists it in `reflopd
  users` as "unpaired by guest". `reflopd status` shows the command that
  finishes it.
- A pairing attempt with a key that is still registered now tells the Guest,
  the daemon log and the audit record to run `reflopd unpair <name>`.
  Inviting a revoked name says the same.
- Confirmation prompts no longer treat `/dev/null` on stdin as a terminal.

Client:

- New `reflop unpair [server]`: tells the server to revoke this machine's
  key, then forgets the server and its pinned SSH host keys. The server is
  forgotten even if it cannot be reached; the message then says what the Owner
  has to run. `--local` skips the connection.
- `reflop servers remove <name>` now unpairs. Before, it removed only the
  local entry, which left the key registered on the server, so pairing with
  that server again always failed.
- When a server rejects this machine's key, the error says to run `reflop
  unpair <server>`. `reflop pair` with a server this machine is already
  paired with says to unpair first, before it uses up the invite. libreflop
  gives the same hint.
- Protocol: new messages `Unpair` and `Unpaired`.

## 0.1.11 (2026-11-12)

reflopd:

- New `reflopd users delete <name>` removes a revoked identity: it leaves
  `reflopd users`, its datasets and snapshots are deleted from disk, its
  quotas are cleared, and the name can be invited again. The audit log keeps
  its history. It refuses an active identity and says to revoke it first
  (ADR-024).
- When pairing fails on the server, the Guest still sees only "invalid,
  expired or already used invite", but the daemon log and the `pair_failed`
  audit record now give the reason: expired (with the time), already used,
  unknown to this server, a wrong secret or signature, or a malformed
  request (#5).

Client:

- `reflop pair` with an expired invite now says when the invite expired and
  what this machine's clock says, both in UTC. An invite made minutes ago that
  shows as expired usually means the Guest's clock or date is wrong; before,
  the message gave no way to tell (#5).

## 0.1.10 (2026-11-12)

reflopd:

- reflopd starts when a GPU's memory is full. Before, if other programs held
  all of a GPU's memory (for example a leaking `gnome-shell`), the self-test
  and the startup probe failed with "CUDA error: out of memory" and reflopd
  did not start at all, not even for the CPU. Now the self-test skips that
  GPU with one line that says how much memory is in use, and reflopd serves
  the other devices. It checks the GPU every 30 seconds and serves it once
  its memory is free. `reflopd status` shows it as not served until then,
  and `reflopd selftest` exits 1 when it skipped a device (ADR-023).
- `reflopd up --foreground` and `--no-service` ran detection, the runtime
  check and the self-test three times, because the daemon restarted the
  whole `up` command when moving into its systemd scope and its sandbox.
  It now restarts as `reflopd serve` with the same flags. Plain `reflopd up`
  (the user service) was not affected.
- The self-test no longer prints a failing worker's output three times, and
  workers no longer warn that NumPy is missing (the runtime leaves it out on
  purpose).

## 0.1.9 (2026-11-12)

- `reflop update` for a client installed with `uv tool` could fail right
  after a release with `there is no version of reflop==X`. It checks PyPI
  through an API that lists a release as soon as it is uploaded, but uv
  installs from PyPI's package index page, which it caches for up to 10
  minutes. `reflop update` now tells uv to fetch that page again
  (`--refresh-package reflop`). Clients in a uv project were not affected.
  If 0.1.8 or older hits this, run
  `uv tool install --force --refresh-package reflop reflop==0.1.9`, or wait
  10 minutes.

## 0.1.8 (2026-11-12)

Security fix for reflopd.

- A Guest could end other Guests' disconnected sessions. A session whose
  client drops is kept for `[session] ttl` so it can be resumed, but the
  oldest such session on a GPU is ended when an allocation there fails for
  lack of memory. Since 0.1.5 a graph that needs more memory than the whole
  device also fails with `OUT_OF_MEMORY`, although it is rejected before
  anything is allocated, so registering such graphs in a loop ended every
  disconnected session on the GPU and lost their state. Now only an
  allocation that fails while running ends a disconnected session
  (ADR-022). Upgrade with `reflopd update`. The client is unchanged apart
  from its version.

## 0.1.7 (2026-11-12)

- The client is on PyPI as `reflop`: `uv add reflop` or `pip install reflop`
  puts the library and the `reflop` command in your project's environment.
  Each version is uploaded from the signed GitHub release after the signature
  and checksums are checked (ADR-021).
- Releases include the client's sdist (`reflop-X.Y.Z.tar.gz`) next to the wheel.
- The sdist ships real `LICENSE` and `NOTICE` files. They were symlinks, so a
  wheel could not be built from it.
- `install.sh` prints `uv add reflop==X.Y.Z` instead of a release URL.
- `reflop update` follows how the client was installed. In a uv project it
  upgrades `reflop` in `uv.lock`, checks the locked hashes against the signed
  release, and syncs, so `uv run` no longer reinstalls the old version. A uv
  tool installed from PyPI stays a PyPI install. Elsewhere it installs the
  release's verified wheel, as before. It never downgrades a newer local
  version, and checks the installed version afterwards.

## 0.1.6 (2026-11-11)

Security fixes from the 2026-11-11 sweep. Every fix has a reproducer test.

Releases and updates:

- Releases are signed. `checksums.txt` carries `checksums.txt.sig`, an
  OpenSSH signature made with an offline key that never touches GitHub (CI
  publishes a draft, and `scripts/sign-release.sh` signs and publishes it).
  `install.sh` (via `ssh-keygen -Y verify`, OpenSSH 8.1+), `reflopd update` and
  `reflop update` refuse a release without a valid signature. As a result they
  cannot install 0.1.5 or older.
- `REFLOP_UPDATE_URL` must be `https://` (plain `http://` only for localhost).
  `reflop update` caps downloads at 256 MiB, like reflopd.

reflopd:

- Before authentication, frames are capped at 64 KiB (was the full
  `max_frame_bytes`), and buffers grow only as bytes arrive. Connections count
  against `max_connections` from accept, not from authentication. One source
  address may hold at most 16 unauthenticated connections. reflopd caps its own
  cgroup at total RAM minus the RAM floor.
- Seccomp fails closed. If the filter cannot be built or is missing, or the
  worker reports it inactive while seccomp is required, the worker is not
  started. Before, a filter that failed to build meant workers ran without
  one. A test pins the filter well below the kernel's 4096-instruction limit.
- No setting turns a protection off. The rails have minimums (1% and 1 GiB of
  disk, 512 MiB of RAM, 64 pids), and going below the defaults needs
  `reflopd rails set --force`. Every `[limits]` value has a range that
  excludes 0, and `audit.retention_days` must be 1..3650. **reflopd refuses
  to start** with a configuration below these. Fix it with `reflopd rails set`.
- Quotas reject 0, which used to mean "no limit": use `unlimited` to remove
  one (`reflopd quota set alice --storage unlimited`). `device_memory = 0` in
  `reflopd.toml` is an error.
- The storage quota counts uploads in progress, so parallel uploads can no
  longer exceed it together. Uploads with no progress for 7 days are deleted.
- If `/proc/meminfo` cannot be read, worker memory is frozen and new workers
  are refused (was: the RAM rail silently did nothing).
- Audit records for failed pairing and authentication are rate-limited per
  source and in total. The next record that is written counts the suppressed ones.
- The SSH forced command shell-quotes the reflopd path and `REFLOP_HOME`.
- Fixed: sizes such as `4GiB` and `512MiB` were rejected everywhere
  (`reflopd rails set --ram 8GiB`, `quota set --device-memory 6GiB`, TOML).
  Decimal units (`20GB`) worked.

SSH pipe mode:

- `reflopd invite --via ssh` puts the machine's sshd host keys in the invite
  (`--ssh-host-keys <glob>` for an sshd elsewhere). The client keeps them in
  its own known_hosts file under a `HostKeyAlias` tied to the server's reFLOP
  key and runs ssh with `StrictHostKeyChecking=yes`. Servers paired before
  0.1.6 use your known_hosts, also strictly. SSH invites from 0.1.6 need a
  0.1.6 client (older clients reject the new field).
- libreflop passes the same ssh options as the Python client (no X11 or port
  forwarding, no LocalCommand), and both put `--` before the target.

Clients:

- A server can no longer exhaust a Guest's memory. Every fetch chunk is
  checked against its tensor's declared size, offset and index, and a
  response is capped at 16 GiB (and at the server's `max_fetch_bytes`). The
  frame cap the server advertises is limited to 1 GiB plus 1 MiB.
- macOS: the Keychain entry is written through `security -i` on stdin, so the
  key seed no longer appears in the process list.

libreflop (C API):

- `reflop_last_error()` is per thread, as documented. The pointer stays valid
  until the next failing call on the same thread. Before, it was one global
  that the next call from any thread freed.
- `reflop_upload` checks that `nbytes` equals shape × dtype size, so `size_t`
  is never truncated to `int`.
- `reflop_fetch` returns `REFLOP_ERANGE` when the buffer is too small (was
  success with a partial copy). `nbytes` must not be NULL, and
  `buf = NULL, cap = 0` asks for the size only.
- `make -C clib test` runs API tests that need no server.

## 0.1.5 (2026-11-11)

Fixes from issue #1.

- libreflop: nodes nest. `reflop_op_begin` while a node is open starts an
  inner node, so the C++ README pattern
  `g.op("aten.addmm.default")...tensor(g.op("aten.t.default")...end())...`
  works (before, it failed with "still open"). `reflop_register` rejects a
  graph with a node still open. `make -C clib check` now builds a node inline.
- A graph that needs more memory than the device has is now `OUT_OF_MEMORY`
  (was `RESOURCE_LIMIT`), and `reflop.OutOfMemoryError` is also a
  `torch.OutOfMemoryError`, so code that catches it to shrink the batch works.
- When the graph being run fails its checks, that error is raised directly. An
  error from a request sent without waiting keeps its class and names the
  request ("checking a graph failed: ...") instead of "an earlier asynchronous
  operation failed".
- `reflop.capture`: a step that modifies a CPU argument in place before
  uploading it (or uploads a slice of one) stays eager. Before, if two calls
  happened to get equal data, later replays reused that data even after the
  argument changed. A step that still runs eagerly after warm-up now gets a
  one-time warning with the reason.
- Docs: GUEST_GUIDE covers late async errors, the OOM case, what capture does
  not replay, and why an upload-bound step gains nothing from capture.
- README: the "How it works" picture.

## 0.1.4 (2026-11-11)

- Guests can see their own compute: `reflop usage [--json]`, `reflop.usage()`
  and a usage line in `reflop status` (device time per device, estimated
  FLOPs, executes, sessions, traffic, including the current session). They see
  only their own identity's totals. New protocol messages `GetUsage` and
  `UsageReport` behind the `usage` capability; against an older server the
  client says it needs reflopd 0.1.4.
- `reflopd stop` and `reflopd up` with `REFLOP_HOME` set no longer act on the
  `reflopd` user service, which serves the default home.
- `reflopd usage` shows sub-second device time in milliseconds.

## 0.1.3 (2026-11-11)

- `reflopd usage [NAME] [--since DUR] [--json]`: compute used per Guest.
  The main measure is device time (how long the device ran the Guest's
  executes, measured by the worker), with estimated FLOPs, executes, sessions,
  session time and traffic. Lifetime totals persist in `usage.json` in the
  state directory, starting from what the audit log holds; `--since` reads the
  audit log.

## 0.1.2 (2026-11-10)

- Client: operators that PyTorch builds out of others in C++ (such as the
  causal mask of `scaled_dot_product_attention(is_causal=True)`) create their
  temporary tensors in their inputs' session, so transformers train on the
  server-CPU session while a GPU session is open.
- Client: `reflop.capture` binds tensors inside list, tuple and dict arguments,
  so a step that takes a dataset batch (`step(batch)`) replays instead of
  running eagerly every call.

## 0.1.1 (2026-11-10)

- Client: `t.device` reports the tensor's session, so `device=t.device`,
  `t.to(other)`, `module.to(...)` and differentiable moves work across the GPU
  and server-CPU sessions; `tensor.data = other` works; `torch.tensor(...,
  device=dev)` works.
- Client: `reflop.capture` accepts steps that move CPU arguments with
  `x.to(dev)`; sessions close when the Python process exits; dataset batches
  send their indices once.
- `reflopd`: a session that cannot start, or an allocation that fails, for lack
  of GPU memory evicts the oldest disconnected session on that GPU; start-up
  OOM is reported as `OUT_OF_MEMORY`.
- macOS: separate Keychain keys per `REFLOP_CLIENT_HOME`; `libreflop` links
  with an `@rpath` install name.

## 0.1.0 (2026-11-10)

First implementation of PLAN.md milestones M0–M7.

- `reflopd`: rootless setup (`reflopd up`) with a pinned, checksum-verified
  PyTorch runtime (CUDA 13.2, CUDA 12.6 for older drivers and GPUs, or CPU);
  TLS 1.3 daemon mode and SSH pipe mode; pairing with one-time invites; sandboxed
  workers (Landlock, seccomp, namespaces when available, cgroups); safety rails;
  optional quotas; pause, resume, kill, auto-yield and messages; status, top and
  an audit log; `doctor` and `selftest`; Level 1 system install; self-update.
- Worker: validation stages V1–V5 and E1–E3 over opset v1 (582 operators),
  runtime bounds checks, zero-filled allocations, datasets, snapshots.
- Python client: the `reflop` device for PyTorch, lazy capture with views and
  in-place operations, `reflop.capture`, datasets, placement, shim mode for CUDA
  scripts, autocast and GradScaler, the `reflop` CLI.
- `libreflop`: C ABI and a C++ wrapper.
- `install.sh` for both sides, GoReleaser configuration, CI.
