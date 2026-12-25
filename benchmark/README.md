# reFLOP live suite

End-to-end tests and benchmarks that run against a real `reflopd`. A Guest machine trains on the Owner's GPU
through the daemon, and, when you allow it, the suite also drives the Owner's controls (pause, kill,
checkpoints, invites, quotas). The README's charts come from the [per-latency](per-latency/README.md) and
[LLM fine-tuning](llm-lora/README.md) studies, not from this suite; the [reports](report/README.md) keep each
published run of the suite with its data.

It is not part of `make test` or CI: it needs a paired client and a running daemon, takes about 70 minutes, and
changes the Owner's state while it runs. CI only lints it and runs its offline tests
(`tests/benchmark/test_live_suite.py`).

## Quick start

```sh
./benchmark/setup.sh                       # benchmark/.venv with this checkout's client (editable)
./benchmark/run_full.sh                    # every suite -> benchmark/results/<YYYY-MM-DD_HH-MM-SS>/
./benchmark/run_full.sh b01 b02 b03        # only suites whose names start with these
E2E_QUICK=1 ./benchmark/run_full.sh        # tiny matrices: a smoke test of the suite itself
```

The client must already be paired with the server you want to test (`reflop pair`); `REFLOP_SERVER=<name>`
picks one when you have several. Without an Owner configured (below), the Owner suites skip and everything
else runs.

## What it tests

| Setup | Client under test | C API suite (a10) builds libreflop from |
|---|---|---|
| `./benchmark/setup.sh` | this checkout, editable: test changes before a release | this checkout |
| `./benchmark/setup.sh --release 0.9.8` | `reflop==0.9.8` from PyPI: test what users install | tag `v0.9.8`, extracted to `benchmark/cache/src-v0.9.8` |

`run_full.sh` works out which one is installed. The daemon under test is whatever the client is paired with.

## The Owner

Owner suites (a11, a12, a13, b02 and parts of others) run `reflopd` commands on the Owner. Nothing reaches an
Owner unless you say which:

| Setting | Owner |
|---|---|
| none | no Owner: those cases skip |
| `E2E_OWNER_SSH=<host>` | `ssh <host>` (a `~/.ssh/config` alias works), with `BatchMode=yes` |
| `E2E_LOCAL=1 E2E_OWNER_HOME=<dir>` | a throwaway `reflopd` on this machine whose home is `<dir>`; refused for `~/.local/share/reflop` |
| `E2E_NO_OWNER=1` | no Owner, even if one of the above is set |

Guards in `live/owner.py`:

- Anything that pauses or restarts Guest work first waits until no other Guest has a session, and skips if
  that takes too long. "Other" means anyone but the default Guest (`E2E_GUEST_IDENTITY`, default `guest`) and
  the suite's own `e2e-*` identities, on any GPU.
- Kills, quotas and unpairs only target those identities. A worker is found through its session's full id,
  never a prefix.
- Scripts that run on the Owner outside the sandbox (b02's native baseline, a11's GPU job) are copied to a new
  private directory made with `mktemp -d`, which is removed when the suite ends.
- The Owner's pause state, auto-yield mode and checkpoint setting are saved before the first change and put
  back exactly in a `finally`, only where they differ. `python -m live.owner cleanup` (from `benchmark/`, with
  `PYTHONPATH=.`) does it again and unpairs the `e2e-*` identities; `run_full.sh` runs it at the end, also after
  Ctrl-C, and prints any setting it did not put back.
- The suite never turns checkpoints on to restore their interval, and never changes an auto-yield mode it
  cannot read: against reflopd 0.6.2 or older (no `reflopd yield` readout) a11's auto-yield cases skip.

Run it against a test server, or when the Owner's other Guests are idle.

### Everything on one machine

To check the suite or a change without a second machine, run the Guest on the Owner against a throwaway
daemon. This is also the only setup where a15 compares against native hardware like for like.

```sh
E=$(mktemp -d); mkdir -p $E/home/runtime $E/client
cp -al ~/.local/share/reflop/runtime/<id> $E/home/runtime/   # reuse the installed runtime (hard links)
make build
REFLOP_HOME=$E/home bin/reflopd up --foreground --no-service --listen 127.0.0.1:7471   # prints an invite, serves
REFLOP_CLIENT_HOME=$E/client REFLOP_NO_KEYCHAIN=1 benchmark/.venv/bin/reflop pair <invite> --name e2e

E2E_LOCAL=1 E2E_OWNER_HOME=$E/home REFLOP_CLIENT_HOME=$E/client REFLOP_NO_KEYCHAIN=1 REFLOP_SERVER=e2e \
  ./benchmark/run_full.sh
```

Local mode runs this checkout's `bin/reflopd` for Owner commands (`E2E_OWNER_BIN` overrides). A daemon started
this way is not in a systemd scope, so the a12 cases that crash a worker through its cgroup skip. Local mode
never looks in the live `reflopd.service` cgroup. To run those cases, start the daemon as the
installed service does, `reflopd serve` in a delegated unit with `REFLOP_SCOPED=1`, and set `E2E_OWNER_CGROUP` to the
unit's cgroup:

```sh
touch $E/home/runtime/.<id>.inuse         # serve cannot create it once it has sandboxed itself
systemd-run --user --unit=reflopd-e2e --collect -p Delegate=yes --setenv=REFLOP_SCOPED=1 \
  --setenv=REFLOP_HOME=$E/home $PWD/bin/reflopd serve --listen 127.0.0.1:7471
REFLOP_HOME=$E/home bin/reflopd invite --name guest        # then pair as above
export E2E_OWNER_CGROUP=/sys/fs/cgroup$(systemctl --user show -p ControlGroup --value reflopd-e2e)
systemctl --user stop reflopd-e2e         # when the suite is done
```

Before the first `reflop` command, local mode checks that the Guest side can only reach the throwaway daemon:
`REFLOP_CLIENT_HOME` must be set and must not be the default client home, and every pairing in it must pin the
throwaway daemon's key (from `reflopd status --json`, so the daemon must be running). Otherwise the run stops:
a forgotten variable would send the Guest suites, a14's GPU hog included, to the default pairing, which on this
machine can be the live reflopd. A suite run on its own does the same check.

## Suites

| Suite | Covers |
|---|---|
| a01_cli | version, status, usage, verify, doctor, key, servers, init, update --check, debug log, error messages |
| a02_ops | ~150 forward ops, autograd, RNG, unsupported-op fallback; GPU and server CPU |
| a03_models | 11 workloads against a CPU reference; checkpointing, clipping, hooks, accumulation, BatchNorm stats, compile boundaries |
| a04_capture | 12 optimizers eager and under `reflop.capture`; capture rules |
| a05_precision | autocast bf16/fp16, AMP and GradScaler, AMP under capture, storage dtypes |
| a06_sessions | GPU and CPU sessions, moves, placement modes, threads, flush, stats, async errors, OOM, long graphs; session open split into handshake, worker start and first op |
| a07_datasets | dataset build, push, ls, rm, loader semantics, training from datasets, resume, corruption, push throughput |
| a08_snapshots | `reflop.save/load/snapshots/delete_snapshot`, the default session, bit-exact resume, fetch to safetensors |
| a09_run_shim | `reflop run` on CUDA scripts, supported CUDA setup and runtime calls (checkpoints, pinned loaders, device properties, build queries, legacy types, NVTX, sync-debug mode, parallel helpers, RNG state, `empty_cache`, allocator backend, streams and timing events, CUDA graph capture and replay, an Adam step), CUDA API errors for compilation, allocator statistics and pinned memory, exit codes, signals, environment defaults |
| a10_capi | libreflop: `make test` and `make check` (the examples, and a failed guard lifted with `reflop_clear_guard`), C and C++ programs, API edge cases, latency. libreflop reads the private key from a file, so a10 writes one (`reflop key --write-file`) and deletes it at the end if it was not there before |
| a11_owner_controls | say, top, usage, audit, pause and resume, `pause --now` (GPU suspend, CPU freeze), pause queue, kill, auto-yield |
| a12_checkpoints | automatic checkpoints, interval rules, GPU and CPU worker crash → recover, `reflopd kill` → recover refused |
| a13_identities_quotas | `e2e-*` identities: invites, isolation, quotas, unpair and pair again |
| a14_concurrency | 1/2/4/8 processes: aggregate throughput, fairness, OOM isolation |
| a15_reference | training against native PyTorch on the same device kind with the session's numerics (GH#19); only with `E2E_LOCAL=1`, or `E2E_REFERENCE=1` when this machine has the Owner's GPU and CPU |
| a16_torch_calls | every call of the `reflop run` compatibility review (GH#316, GH#330), from `live/torch_calls.py`: the 370 supported calls run a program that checks the result against native PyTorch, and the 129 limited ones must fail the documented way (a working one fails the run); calls that need an Owner allowance (`gpu-info`, `sleep`, `tuning`) are skipped without it; per-category counts. Needs a CUDA Owner |
| b01_throughput | 11 workloads (a bidirectional LSTM among them) × batch 8/32/128 × eager/capture × resident/upload on the GPU, plus a server-CPU subset |
| b02_native | the same matrix with native CUDA on the Owner, and a matmul sweep |
| b03_micro | round trip, transfer sweep, link baseline (the same bytes through plain `ssh` to the Owner next to reFLOP's upload and fetch; needs `E2E_OWNER_SSH`), matmul TFLOP/s, recording cost per op, graph cache, `step_boundary` |
| b04_soak | 20-minute captured GPT trained from a dataset: step time, RSS, loss (`E2E_SOAK_MINUTES` changes it) |

A new `live/suites/<letter><nn>_<name>.py` with a `main()` is picked up by `run_full.sh`. Run one suite alone
from `benchmark/` with `PYTHONPATH=. .venv/bin/python -m live.suites.b01_throughput` (results go to
`results/adhoc/`).

When a change alters behaviour a case checks, update the case in the same pull request.

A case that runs past its timeout keeps running in its thread, which cannot be stopped. Its suite then skips
the cases left, except cleanup, stops the helper programs it started and exits, which ends that thread; the
timed-out case is a failure and `meta.ended_after_timeout` names it.

## Results

```
benchmark/results/<run>/
  run.json        versions, settings, `reflop status`, network path and Owner GPU at start and end,
                  per-suite exit code, seconds and counts
  <suite>.json    {suite, description, meta, cases: [{id, status, detail, seconds, data?, traceback?}],
                   metrics: [{group, ...numbers}]}
  logs/           console output per suite, every Owner command, the Owner state saved for cleanup
```

Status is `pass`, `fail`, `xfail` (a documented limitation or an explicit refusal, not a failure) or `skip`.
`ms/step` is wall time per training step on the Guest: 5 warm-up steps, then 3 repeats of 20 steps, each
ending with a sync; the median of the repeat means.

Results are gitignored and stay on your machine: they hold the Owner's address and host names, user paths, GPU
UUIDs and the command lines of processes on the Owner's GPU.

## Reports

From `benchmark/`, with `PYTHONPATH=.`:

```sh
python -m live.report results/<NEW> results/<OLD> -o report.md --findings findings.md
```

writes the comparison of two runs: suite totals, failures, status changes, expected failures, GPU throughput
against the native baseline (retained %, overhead, overhead less one round trip per 20 steps), server CPU,
native drift between runs, matmul, every other metric, and every case. Section 2, the analysis, is yours to
write; `--findings` inserts it.

Compare releases by overhead (reflop − native in the same run), not by raw ms/step. The GPU's own speed and
the network round trip change between runs, and both move small steps more than anything reFLOP changes.

To publish a run, as for each report in `report/`:

```sh
python -m live.sanitize run results/<NEW> report/<date>/data/<NEW>       # and the same for OLD
python -m live.sanitize text findings.md findings.public.md --run results/<NEW>
python -m live.report report/<date>/data/<NEW> report/<date>/data/<OLD> \
  -o report/<date>/README.md --findings findings.public.md
python -m live.sanitize check report/<date>
```

`sanitize run` drops the logs, the status texts, process command lines and network peer details, and replaces
IP, MAC and email addresses, home directories (`/root` and Windows ones included), the names in temporary
directories (`/tmp/<tmp>/file`), GPU and other UUIDs (also cut short), SSH public keys, key fingerprints (also cut
short), invite codes, Tailscale MagicDNS names, the run's own server and host names, the Owner's user name and this
machine's host name everywhere else. Run it on the machine that ran the suite. `check` fails on any of these
patterns in any text file. It cannot know names a run never recorded, so read the report before you commit it.
GitHub takes a placeholder such as `<server>` for an HTML tag and shows nothing, so `sanitize text` and
`live.report` write `\<server>` outside code. The JSON files keep the plain form.
`tests/benchmark/test_live_suite.py` checks every committed report in CI.

Published runs are low-latency runs by default (Guest and Owner on one LAN, about 4 ms round trip); the
README's charts show round trips from 5 to 100 ms on purpose, from the per-latency and LLM studies. A run over a
slower network can still be published as a higher-latency report: name its directory
`<date>-<version>-high-latency`, say so in its title, in a note at the top and in section 2, and mark it in
[report/README.md](report/README.md). A run in local mode ("Everything on one machine") is published the same way
as `<date>-<version>-local`, with no earlier run to compare: `python -m live.report <NEW> -o ...`. Every run records
its round trip (b03 `rtt`) and network path, and the report's `overhead − RTT/20` column takes one round trip
per 20 timed steps out of the comparison.

## Latency and overhead studies

Studies outside the live suite run on the Owner alone, against a throwaway reflopd they start themselves:

| Directory | What it measures |
|---|---|
| [per-latency/](per-latency/README.md) | training throughput kept against native PyTorch at 0-100 ms round trip (a delay proxy, optionally capping the link with `--mbit`), per workload, mode and read pattern |
| [overhead-breakdown/](overhead-breakdown/README.md) | where a step's extra time goes at a fixed round trip: network, reflopd, the Guest's client, the worker's validation and executor, and the model run itself |
| [client-ab/](client-ab/README.md) | eager training steps with two releases of the Guest client side by side (shuffled rounds, with a same-release control), each against its own release's reflopd |
| [upload-overlap/](upload-overlap/README.md) | whether a batch uploaded every step overlaps the server's work, over a bandwidth-capped link, with and without a read every step |
| [llm-lora/](llm-lora/README.md) | LoRA and full fine-tuning of Hugging Face LLMs (Qwen2.5 0.5B-3B, SmolLM3-3B, Qwen3-4B) against native PyTorch, eager, captured and `gcapture`, over round trips of 0-100 ms at 1 and 10 Gbit/s; also the weights' upload time |

## Not covered

The harness this suite replaced (in git history before the live suite was added) had checks this one does not
run: every operator in the registry one by one (a02 covers about 150), protocol probes against a live server
(malformed graphs, foreign handles, oversized frames, a wrong TLS pin; `tests/security/` covers these against
a test daemon), transport reconnects, allocation and handle-churn limits, restoring state on a second server,
WAN distances, native-CPU baselines and some compatibility boundaries (TorchScript export, spawn-worker
DataLoaders). Port one when it is needed.
