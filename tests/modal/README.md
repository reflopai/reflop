# GPU compatibility tests on Modal

This directory holds a pipeline that tests a published reFLOP release on rented
Modal GPUs. Each GPU type gets its own Modal Sandbox, and the Sandboxes run one
at a time. Inside a Sandbox, the release's own `install.sh --server` installs
`reflopd`, which serves the GPU. This workstation acts as the Guest: it runs
`reflop` from PyPI in a throwaway venv and connects through a Modal TCP tunnel.
With `--source REF` it tests an unreleased commit instead ("Running it").
Nothing here runs in CI, and nothing uses the local GPU.

It is an Owner-run tool, like the live suite (`benchmark/`). It costs money, so
read "Budget" first.

## What it checks

Each GPU runs the stages in order. Pass `--stages` to run a subset.

| Stage | What it does |
|---|---|
| `info` | kernel and isolation features (Landlock, seccomp, user namespaces, cgroups), `nvidia-smi`, and the runtime's PyTorch view of the GPU (`remote/owner_info.py`) |
| `selftest` | `reflopd doctor`, `reflopd gpu list`, `reflopd selftest --security` |
| `reference` | runs `remote/workloads.py reference` natively in the container (TF32 off) and downloads the results |
| `daemon` | `reflopd up` in the foreground; checks that the GPU is served and records its operator count and capabilities |
| `pytest` | the tag's own tests in the container against that `reflopd` (`REFLOP_E2E=1`, `REFLOP_TEST_DEVICE=cuda`), paired through `127.0.0.1` |
| `guest` | pairs this machine over the tunnel; checks errors (out of bounds, OOM, unsupported ops and dtypes), local fallback, reopening a session, and the workloads (ops, training, AMP, capture, a tiny Hugging Face model) against the native reference; then `reflop status`, `usage` and `doctor` |
| `lifecycle` | two Guests at once, `reflopd kill` of one, pause and resume, bad, reused and expired invites, an unknown key, `revoke`, and a daemon restart under a held session |
| `diag` | `remote/diag_scatter.py`: `scatter_add` and related ops on the GPU, three times each, natively in reflopd's own runtime and through reFLOP, with and without deterministic mode |
| `bench` | `benchmark/per-latency` inside the Sandbox, the method of the README's RTX 5070 chart: Guest, a throwaway reflopd and the delay proxy on one machine, the chart's eight workloads captured with the loss read every 20 steps, at 0, 5, 20, 50 and 100 ms. Writes `bench_summary.{md,csv,json}` and the raw rows |
| `loop` | needs `reference`. Pairs a client inside the container with reflopd over loopback (no tunnel) and runs `remote/workloads.py loop`: for `--loop-minutes FULL,TIGHT` (default 3,1.5), every op workload in order, a new session per pass, then `index_gather_scatter`, the op before it and `scatter_add_float` in one session. Compares each result with the native reference and saves every mismatch with its values in `loop.json` (GH#238) |
| `fuzzcase` | replays fuzz cases given as `--fuzz-cases SEED:CASE,...` (`remote/fuzz_case.py`): the seed's cases up to that one in one worker, once with `CUDA_LAUNCH_BLOCKING=1` and once without, then the case alone three times. With `--fuzz-bisect` it finds the latest earlier case the failure needs and reruns that pair with every response recorded. Saves the failing graph's frames (`fuzzcase_*.bin`) and `fuzzcase.json` |
| `multigpu` | needs a multi-GPU Sandbox (`--gpus H100:2`): `reflopd up --gpu 0 --gpu 1`, per-GPU invites and pairings, one Guest process on both cards, per-GPU quota and revoke. If the two-card start fails, it checks that the second card starts alone instead |

Every case ends as `pass`, `fail`, `xfail` (reFLOP refuses it on purpose,
e.g. an operator outside opset v1), `skip` (the hardware or the native kernel
cannot do it either) or `blocked` (a prerequisite, Modal or the budget). Each
case also gets a category so the report can tell reFLOP bugs from harness,
hardware, Modal and budget problems.

Four pytest selections exist: `--pytest-set full` (client, conformance, e2e,
security corpus, in CI's order), `--pytest-set cuda` (conformance, e2e and the
corpus files that cover the CUDA-only paths), `--pytest-set fuzz` (the graph
and sequence fuzzers on CUDA, the second half of `make test-cuda`) and
`--pytest-set sdpa` (the `reflop.sdpa` corpus files only, a few minutes).
`--pytest-args 'tests/security/corpus/test_x.py -k y'` runs those paths and
options instead of a set.

`--pytest-parts 4 --cpu 8` runs the selection as parallel processes
(`remote/pytest_split.py`), then the files that measure GPU memory or time one
at a time. The tests are the same (the counts are compared), for fewer GPU
minutes. It has no effect with `--pytest-args`.

`--fuzz-seeds 101,102` runs the fuzzers with other seeds than CI's
(`REFLOP_FUZZ_SEED`); each seed is a fresh set of random graphs.

`--guest-repeat N` runs the guest workloads N times on one pairing, to catch
results that are wrong only some of the time. Repeats show up as `<case>#<n>`.

## Running it

You need a Modal account with `modal` configured (`modal profile current`), `uv`,
and a git checkout that has the release tag.

```sh
.venv/bin/python tests/modal/modal_compat.py preflight                 # tools, tag, PyPI, release, budget
.venv/bin/python tests/modal/modal_compat.py estimate --gpus T4,L4,H100
.venv/bin/python tests/modal/modal_compat.py run --gpus T4 --run-id first
.venv/bin/python tests/modal/modal_compat.py run --gpus A100-40GB,H100 --run-id first \
    --pytest-set cuda --timeout-min 30 --fit-budget
.venv/bin/python tests/modal/modal_compat.py report --run-id first     # rewrite REPORT.md
.venv/bin/python tests/modal/modal_compat.py cleanup                   # terminate leftover Sandboxes
```

`--version` picks the release; it defaults to the current one.
`--source REF` tests a git ref of this checkout instead of the release, on
the release's image: it builds `reflopd` (worker embedded) and the client
wheel from that commit, copies that `reflopd` over the release's in the
Sandbox, runs that commit's tests in the `pytest` and `fuzzcase` stages, and
installs that wheel as the Guest. Use it to check a fix on a GPU before it is
released. The ref must be committed (it can be a local branch) and must keep
`--version`'s version and runtime lock (`lock.json`), since the Sandbox has
only that release's runtime; the harness refuses it otherwise. Builds are
cached per commit in `~/.cache/reflop-modal`, and the Modal image reuses its
cached layers up to the source tree, so a new commit costs no runtime download.
`--reflopd-binary bin/reflopd` replaces only the release `reflopd` with a
local `make build`; the tests and the Guest stay the release's.

`--cpu N` sets the Sandbox's vCPUs (default 4,
with 32 GiB memory); the `bench` stage uses `--cpu 8`, because Guest, reflopd
and proxy share those vCPUs. Results go to
`tests/modal/results/<run-id>/`: `run.json`, `REPORT.md`, and one directory per
GPU with `result.json` and the raw artifacts (pytest output and JUnit XML,
reflopd logs, status, usage, audit). `results/` is gitignored. The artifacts
include Owner logs, so read them before you share any.

## Budget

`budget.py` keeps a local ledger (`.ledger.json`, gitignored) with a hard
ceiling (`DEFAULT_CEILING`). Before a Sandbox starts, the ledger reserves its
worst-case cost: the GPU, CPU and memory rates times the Sandbox timeout,
plus 25%. If that reservation does not fit, the GPU is recorded as `blocked`
and nothing starts. After the run, the reservation settles to the same bound
for the actual wall time. `--fit-budget` shortens the timeout to fit what is
left; if that leaves less than 20 minutes, the GPU is refused.

The ledger is an upper bound, not a bill. Check the real cost with
`modal billing report --for today --tag-names run,gpu`. Sandboxes carry
`run` and `gpu` tags. Billing data lags by up to an hour.

When no Sandbox is running, `ledger --rebase-billed <total> --margin 1.5`
replaces the upper bounds so far with the billed total plus a margin for that
lag. Later runs are still reserved at their worst case.

## Caveats

- Modal runs containers under gVisor. Landlock is missing, and the seccomp
  probe fails because `/proc/sys/kernel/seccomp/actions_avail` is absent.
  `reflopd up` and `selftest` therefore need `--accept-weak-isolation`. That
  flag is a test-only override here; never use it on a machine that serves
  real Guests. `selftest_security` fails on Modal for this reason. Before
  ADR-204 it also failed on the socket check: each GPU worker holds the CUDA
  driver's listener (`unix seqpacket, listening, path @cuda-uvmfd-5-119` on a
  T4, 2026-12-14), which the check now accepts. The `lifecycle` stage saves `worker_fds.txt` with the workers'
  open files and namespaces.
- gVisor has no `/proc/self/clear_refs`, so the tests that measure a CPU
  kernel's memory (`test_host_temporaries.py`) are skipped on Modal.
- gVisor shows cgroup v1 with no controllers, so reflopd falls back to
  `RLIMIT_NPROC` and memory polling, and `/proc/meminfo` reports host memory,
  not the Sandbox limit.
- The tunnel is plain TCP and goes over the internet (TLS 1.3 is reFLOP's own).
  Expect 200 ms or more per round trip, so the `guest` stage measures
  nothing. Only the `bench` stage measures, and it runs entirely inside the
  Sandbox.
- The Guest venv and client homes hold private keys. They live in a temp
  directory that is deleted after the run unless you pass `--keep-guest`.

## Checking a Modal Function

`function_check.py` starts reflopd 0.9.7 in a Modal Function on a T4 and passes
when the self-test succeeds and the server listens. It is separate from the
Sandbox tests above and does not use their budget ledger.

```sh
modal run tests/modal/function_check.py
```

On 2026-12-31 the Function reported Landlock ABI 11 and seccomp, so this check
does not use `--accept-weak-isolation`. It copies the NVIDIA driver libraries
into a directory the worker may read, because of #432.
