# reFLOP review checklist

What CI cannot check. Skip formatting, lint, typing and import order. Each
item names where to look; read the code there before deciding it applies.
Structure adapted from PyTorch's pr-review checklist (see `SKILL.md`); the
items are reFLOP's.

## 1. Security invariants (I1–I13)

`docs/PLAN.md` §3 states them, `docs/THREAT_MODEL.md` "Invariants" says how
each holds. They are never weakened, not temporarily, not behind a flag. A
change that needs one weakened is a blocking finding even if it is "safe in
practice": the main agent must stop and ask the user.

- [ ] **I1, no client code on the server.** No `eval`, `exec`, `compile`,
      pickle family, `torch.load`, `importlib`/`__import__` with a runtime
      name, subprocess, JIT or `torch.compile` reachable from Guest input in
      `server/worker/`. `tests/security/static/check_worker.py` lets
      worker code name only the members in its `ALLOWED` list. Review a new
      entry like new code: it must not load code, start a process, open a file
      or socket by name, or unpickle. Look for what the check cannot see: what
      a listed function does with its arguments, a table of callables indexed
      by a Guest string. An exception beside the list is always blocking.
- [ ] **I2, static dispatch.** Op id → generated table (`ops_generated.py`).
      Worker code never uses `getattr`/`setattr` with a runtime name, protobuf
      fields included (frame checks are generated: `wire_generated.py`). This
      rule is for `server/worker/`; the client shim uses `getattr` freely.
- [ ] **I3, validate before allocating.** Every new execute-path input is
      decoded strictly and checked (structure, schema, meta, V5 peak memory)
      before any device allocation. A check moved after an allocation, or one
      cached across executes ("never cache a per-execute check"), blocks.
- [ ] **I4, bounds before kernels.** A new op that reads indices from data
      needs a validator in `validators.py` that runs before every launch, on
      every device: PyTorch's CPU kernel checking an index does not mean the
      CUDA kernel does (ADR-178). Integer tensors are never written in place:
      value ranges stored on them are reused by bounds checks, which holds
      only while no kernel writes outside its outputs. An op that takes an
      integer tensor without a runtime validator needs an entry in
      `REVIEWED` (`tests/security/corpus/test_integer_ranges.py`) saying why
      its integers are not positions; a weak reason blocks.
- [ ] **Buffer donation (ADR-120).** An op marked `inplace: true` in
      `opset/v1/opset.yaml` must pass `tests/security/corpus/test_donation.py`.
      Anything new that holds server tensors (a cache, a background copy, a
      snapshot) must block donation as checkpoint cuts do
      (`Executor.cut_active`).
- [ ] **I5, I8, the sandbox and isolation.** Changes to
      `server/reflopd/internal/sandbox`, seccomp, Landlock, cgroups,
      `supervisor.Env` (the worker's environment), or anything that lets one
      session see another's handles, datasets, files or GPU memory. New
      syscalls in the worker need the seccomp allowlist reviewed, not widened
      blindly. A syscall or command that names another process (a pid, a
      SIGIO owner), changes file metadata, or takes a lease is allowed only
      by argument, as `fcntl`, `ioctl` and `fallocate` are (ADR-185); a new
      `fcntl` command joins `fcntlAllowed` only if it does none of that. A
      worker writing more than a few files to scratch must stay under the
      disk rail's allowance (1 GiB, 100,000 files). A new isolation probe
      must succeed with no sandbox (`TestIsolationProbesNeedTheSandbox`), and
      `--accept-weak-isolation` may waive only layers the kernel lacks
      (`workerLayers`, ADR-186). The worker's environment
      must not inherit the Owner's variables. The sandbox helper keeps only
      stdio, fds 3 and 4 and fd 6 (the TunableOp load file in the worker's
      own scratch directory, ADR-168); any other descriptor reaching the
      worker blocks.
- [ ] **I6, I9, data-only formats.** New wire fields: strict decode, unknown
      fields and enums rejected, sizes checked with overflow-safe arithmetic.
      The client never deserializes an executable format from the server and
      passes every server string through `errors.sanitize()` before printing.
- [ ] **I7, paths.** No Guest-chosen path is opened by reflopd or the worker;
      storage is by content hash under reflopd's directories.
- [ ] **I10, the opset.** Op ids are permanent: never reused, renumbered or
      removed. `opset.yaml` is the only source; generated files are
      regenerated, not hand-edited.
- [ ] **I11, fail closed.** Unknown fields, ops, dtypes, versions, devices,
      capabilities and enum values are refused. A new `else:` that accepts
      by default, or a `try/except` that swallows a validation error, blocks.
- [ ] **I12, privacy.** The client sends only IR, tensors and protocol
      fields: no environment, paths, hostnames, secrets or source text.
- [ ] **I13, no uninitialized memory.** New `empty*`-like outputs are filled
      before a Guest can read them. A kernel that writes only part of its
      output for some inputs (a broadcast it does not check, a layout it
      assumes) gets only inputs it writes in full; compare values in a test,
      not just shapes (ADR-179). A precheck that checks some arguments'
      shapes must check every one the kernel indexes by.
- [ ] **Guest-chosen native configuration.** A value the worker hands a
      native library as configuration (a TunableOp solution name, an
      algorithm id, a workspace size) is accepted only if the worker made it
      itself (TunableOp results carry the worker's per-identity HMAC,
      ADR-168) or it is a fixed safe default. Memory such a setting makes the
      worker use (workspaces, TunableOp's rotating buffer) is charged by V5,
      and programs counted before the change are counted again before they
      run.
- [ ] **Host-wide or other tenants' information.** Device-wide memory and
      GPU telemetry reach a Guest only behind an Owner opt-in (BUGS.md W7
      policy; ADRs cite it), with an error that names the Owner's setting.
      Worker addresses, stacks, paths and stream pointers never reach a
      Guest: an allocator snapshot shifts addresses, numbers streams and
      carries only Guest site numbers (ADR-169), and its whole-GPU free
      memory needs `gpu-info`, checked by the worker and by reflopd.
- [ ] **No cost when unused.** A change to a hot path (each op the client
      records, each flush, each execute, upload or free in the worker) must
      not cost anything when its feature is off: optional per-request data
      travels in its own request or behind an instance hook installed only
      while needed (ADR-169), not as a field every request is checked for.
      Claims are backed by a shuffled A/B against `main`.
- [ ] **GPU memory outside the allocator.** CUDA objects a Guest makes the
      worker create (green contexts, streams) take device memory that
      neither the caching allocator nor V5 sees, and the driver may keep it
      after they are destroyed. Measure it on the GPU, bound how many a
      session makes over its life (not only how many are alive), and reuse
      them rather than destroy and make them again (ADR-170).
- [ ] **Session objects named in graphs.** A graph argument that names a
      session object (an explicit generator, ADR-171) is checked against
      the session's table before every execute, never once at registration
      or compile: the object can be released between executes. Programs
      that name one are never recorded as worker CUDA graphs.
- [ ] **One order.** Work a Guest puts on another worker stream (green
      contexts, ADR-170) still runs in the session's order: the stream
      waits for the session's stream before it and the session's stream
      waits for it after, so no allocator block is reused across streams
      early. A capture or worker CUDA graph never records such work.

## 2. Correctness against native PyTorch

- [ ] **Same numbers, same errors.** A supported call returns what native
      PyTorch returns on one CUDA device, or raises a `ReflopError` that names
      the API and a workaround. A silent difference (different values, a
      different dtype, an ignored argument) blocks. For a numerical claim,
      check it: run the call natively on CPU and through
      `reflop.device(local="cpu")` and compare.
- [ ] **The shim (`client/python/reflop/shim.py`, `_shim*.py`).** A patched
      `torch.*` function keeps native behavior for CPU and non-reflop inputs.
      Names PyTorch imports by value (`from torch.cuda import X` inside
      `torch/cuda/__init__.py`, `torch.cuda.graphs`, `torch.cuda.memory`)
      are patched in every module that holds a copy. CPU-only Guest PyTorch
      (macOS) has dummy classes and missing `torch._C` bindings: the change
      must not reach them. Supported PyTorch is 2.10 and newer (`device.MIN_TORCH`,
      GH#337): a newer-only API is guarded with `hasattr`.
- [ ] **torch.compile under the shim (ADR-164).** Dynamo inlines every
      function named `__torch_function__`, even in the `reflop` package it
      skips: a shim mode or subclass method with that name must not call
      another `reflop` function while `torch.compiler.is_compiling()`.
      Dynamo keeps one handler per function, so two patched `torch` names
      must not share a function object. Hooks into PyTorch internals
      (`_shim_compile.py`) are installed at the first enabled compile only
      and raise `ReflopError` when a hook point is missing.
- [ ] **Lazy recording.** Ops are recorded and sent at a flush. Check that a
      change keeps: values read are never stale (a failed earlier request
      raises instead of returning data); a storage's `value`, `handle`,
      `version` and `view_cache` stay consistent; a lazily zero storage
      (`value is None`, from `torch.empty`) reads as zeros; dead trace nodes
      are dropped by `GraphBuilder`, so "the graph contains X" must be
      checked on the built graph, not the trace.
- [ ] **Layouts (ADR-087, ADR-088, ADR-126, ADR-165).** V4 gives every graph
      input the strides of a new contiguous tensor, and E1 must hand kernels
      exactly those: a non-contiguous handle as a contiguous copy, a
      contiguous one whose size-1 dims have other strides as a view.
      `is_contiguous` ignores size-1 strides, but kernels choose their
      output's memory format from them (convolutions, pooling, norms), so a
      layout check or rule that ignores them must say why it may.
      `outmeta.py` rules for kernels that allocate in a memory format give
      that format's exact strides. Every slot bound to one tensor must see
      a write to it: a tensor copied for a direct input is not also bound
      to an `as_strided`-only input (ADR-176).
- [ ] **Handles.** A handle is stored (`KIND_STORE`, must not exist) or
      rebound (`KIND_REBIND`, must exist, same dtype and shape). A client
      path that records a handle before the worker confirmed it must cope
      with a failed execute (the handle never exists). Frees go through
      `pending_free` and are sent after the executes that read them.
- [ ] **Async errors.** Executes are not waited for; their errors surface at
      the next wait (`raise_async`). A change must not lose an error, report
      it against the wrong session, or turn it into a later `UNKNOWN_HANDLE`.
- [ ] **reflop.capture / reflop.gcapture.** A recorded step is one graph; a
      host read, a flush or an upload inside it changes what replays. New
      flush points must skip while `upload_log` or `gcap_rec` is set, and
      while a CUDA graph capture is underway (`graph_capture`).
- [ ] **Fork, close, recover.** Sessions after `fork` (ADR-159), after
      `reflop.recover()` (handles lost, graphs unregistered on the new
      worker) and at interpreter exit.

## 3. Concurrency

- [ ] **The session lock.** `sess.lock` is an `RLock` held for every op,
      flush, upload and fetch. `confirm_guards()` must run **before** taking
      it: a failed gcapture guard's rerun runs backward on PyTorch's autograd
      thread, which takes the lock (`_session_state._confirm_guards`). A new
      request path that sends under the lock without confirming first can
      deadlock.
- [ ] **Check-then-act.** A flag checked outside the lock and acted on inside
      it (or a method swapped on an instance while another thread already
      runs the old one) needs a recheck under the lock.
- [ ] **Callbacks on reader threads.** Future done-callbacks run on the
      connection's reader thread, or at once if the future already finished.
      They must not take `sess.lock`, and their effect must not be undone by
      the code that registered them.
- [ ] **Garbage collection.** `Storage.__del__` runs on any thread, possibly
      while another holds the lock: it may only append to `pending_free`.
- [ ] **Daemon (Go).** Races on shared maps and connections, goroutines
      leaked on error paths, unbounded channels, a slow Guest blocking
      others (broadcasts, Owner commands). CI runs `go test -race`; read for
      the interleavings tests do not exercise.

## 4. Performance

- [ ] **Hot paths.** Per-op dispatch (`tensor.py` `_torch_dispatch`,
      `Trace.record`, `ArgEncoder`), `maybe_flush`, `value_of` and the
      worker's executor loop run for every op of every step. Any added work
      there (an attribute lookup, a dict, a lock, a `getattr` probe) needs a
      measurement; AGENTS.md scraps an enhancement that slows anything at
      all, and no supported workload may get over 1.5x slower.
- [ ] **Round trips.** A new wait for the Owner (`conn.call`, `_syncs.wait`, a
      fetch) is a round trip: 20 ms each on a remote Owner. A call that used
      to be free and now waits is blocking unless the ADR says the user chose
      it.
- [ ] **Graph cache.** A change that makes repeated steps send different
      graphs (a value baked into the graph, a different flush point, a
      changing output order) costs a full validation per step on the worker.
- [ ] **Measurements in the PR.** Claims of speed need the method (device,
      RTT, rounds, shuffled order), before and after. Unshuffled A/B rounds
      have produced fake regressions here before.

## 5. Compatibility

See [compatibility.md](compatibility.md): client and reflopd versions,
capabilities, the wire, op ids, CLI and settings files, install and update
paths.

- [ ] **Old clients and new server fields.** A new field (or message, or
      enum value) the server sends that existing clients do not know raises
      `MinClientVersion` (`server/reflopd/internal/server/clientversion.go`)
      to the first client release that decodes it, in the same PR, with a
      CHANGELOG line (ADR-174, GH#356). Clients decode strictly, so without
      the bump older clients fail with "server message has unknown fields"
      instead of being told to update.

## 6. Tests

- [ ] **Every bug fix adds a regression test**, and it fails on the old
      code. If the PR does not say it was checked, check it yourself when
      cheap (copy the base's file into a scratch directory and run the test
      against it). A test that passes on the old code does not test the fix.
- [ ] **Every security fix adds a case under `tests/security/`.**
- [ ] **Tests that cannot fail:** an `except Exception: pass` around the
      thing under test, an assertion on a mock, a condition that is true on
      both paths, a check of shape where values matter, a test of a lazily
      zero tensor made with `torch.zeros` (it is materialized; use
      `torch.empty`).
- [ ] **CUDA-only paths.** CI has no GPU. A change to CUDA code needs a test
      marked for CUDA and the PR must say `make test-cuda` ran.
- [ ] **The live suite.** A behavior change that a case in
      `benchmark/live/suites/` checks must update that case in the same PR.
- [ ] **`reflop run` tests** run the program in a subprocess through
      `python -m reflop run` (`tests/client/test_shim.py` `_run_script`), so
      the shim is installed as users get it.

## 7. Documentation

- [ ] **The full docs sweep.** A behavior change updates every doc that
      describes it: `README.md`, `client/python/README.md` (PyPI page,
      absolute links only), `docs/GUEST_GUIDE.md`, `docs/OWNER_GUIDE.md`,
      `docs/TORCH_COMPATIBILITY.md` (entry counts and the header list) and
      its rows in `benchmark/live/torch_calls.py` (a limited call that now
      works moves to `pass` with a program; CI checks the two agree),
      `docs/THREAT_MODEL.md` (attack surface, residual risks), `CHANGELOG.md`
      ("Unreleased"), `benchmark/README.md`, CLI help and error text.
- [ ] **An ADR** in `docs/DECISIONS.md` for a design decision (Context /
      Decision / Alternatives / Consequences), with the user's choice and the
      rejected options when the user decided.
- [ ] **Docs say what the code does.** A doc sentence contradicted by the
      diff (a limit, a default, an error message, a version) is a `docs`
      finding; stale docs that describe the old behavior block.
- [ ] **GitHub text.** No `BUGS.md` entry written as a bare `#N` on GitHub
      (it links an unrelated issue). Partial work says `Refs #N`, not
      `Closes #N`.

## 8. Release, CI and supply chain

- [ ] **Workflow actions** are pinned to a full commit SHA with a `# vX.Y.Z`
      comment (ADR-083); a tag or branch ref blocks.
- [ ] **Release scripts and `install.sh`**: signatures checked before use,
      no secret in CI, the offline key never leaves the maintainer's machine,
      no network fetch without a checked hash.
- [ ] **PyTorch versions.** A bump of the worker's pinned runtime
      (`PINNED_TORCH`) moves every `NEWER` entry in `test_meta_parity.py`
      into the prechecks or removes it (ADR-166). A client hook into a
      PyTorch name that a newer release may drop (`torch.jit.load`) checks
      that the name exists.
- [ ] **Licenses.** reFLOP is Apache-2.0. Vendored or adapted code keeps its
      notice and is never GPL or AGPL.

## 9. Code quality (non-blocking unless it hides a defect)

- [ ] Match the file's existing patterns. No speculative generality, no
      one-use helpers of one or two lines, no flags that switch between two
      different behaviors where two functions would do.
- [ ] Comments explain what the code cannot (why, invariants, the ADR), in
      plain English. No commented-out code, no leftover debug output.
- [ ] Warnings are actionable and do not repeat every step (`warnings.warn`
      once per cause on a hot path).
