# Contributing to reFLOP

Read [docs/PLAN.md](docs/PLAN.md) first: it is the design, and its
[invariants (§3)](docs/PLAN.md#3-security-invariants-never-violate) are never
weakened, not even temporarily or behind a flag. Where the code differs from
the plan, [docs/DECISIONS.md](docs/DECISIONS.md) says why; new decisions go
there as ADRs.

Everyone taking part in the project follows the
[Code of Conduct](CODE_OF_CONDUCT.md).

## Setup

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch torchvision protobuf pytest hypothesis pyyaml \
    cryptography safetensors numpy ruff
make build test lint
```

On a Linux machine with an NVIDIA GPU, the tests also run on CUDA. To run the
sandbox probes you need an installed runtime:

```sh
REFLOP_HOME=/tmp/rf ./bin/reflopd runtime install --variant cpu
REFLOP_TEST_HOME=/tmp/rf make test-isolation
```

CI runs them in strict mode (`REFLOP_TEST_STRICT=1`), where anything that
would make a probe skip or pass without testing the sandbox is a failure. See
[tests/security/isolation/README.md](tests/security/isolation/README.md).

## Rules

- Server-side Python passes `tests/security/static/check_worker.py`, an
  allowlist: worker code may use only the modules and members it lists. A new
  entry in `ALLOWED` is a reviewed decision (the name must not load code, start
  a process, open a file or socket by name, or unpickle). There are no other
  exceptions.
- Adding an operator
  ([PLAN.md §8.8](docs/PLAN.md#88-adding-an-operator-procedure-r5)) takes, in
  one change: the `opset.yaml` entry with a new id, a validator for any `IDX`,
  `ALLOC`, `RESTRICTED` or `DDS` flag, a cost function, a conformance test, a
  security test for each flag, and `python codegen/gen.py`. CI checks that
  generated files are current. An op that takes an integer tensor needs a
  runtime validator, or an entry in `REVIEWED` in
  `tests/security/corpus/test_integer_ranges.py` that says why its integers
  are not indices (ADR-178). A change to `proto/reflop/v1` also needs
  `python codegen/gen.py` after `codegen/gen_proto.sh`: it regenerates the
  worker's frame checks (`wire_generated.py`, ADR-117).
- Op ids are permanent; never reuse one.
- Never cache a per-execute check
  ([rule R7](docs/PLAN.md#0-agent-working-rules)). Caching structural
  validation by graph hash is fine.
- Every bug fix adds a regression test; every security fix adds a case to
  `tests/security/`.
- The worker graph fuzzer (`tests/security/fuzz`) runs a short fixed budget
  in every test run. For a longer run, set `REFLOP_FUZZ_SEED`,
  `REFLOP_FUZZ_CASES` and `REFLOP_FUZZ_OUT` (failing cases are written
  there) and run it in a memory-capped scope (`systemd-run --user --scope -p
  MemoryMax=8G -p MemorySwapMax=0 -- ...`). Add each failing case to
  `tests/security/fuzz/corpus/`. `REFLOP_FUZZ_GEN=sdpa` or `rnn` builds only
  attention or recurrent graphs, and `REFLOP_FUZZ_DEVICE=cuda` uses the GPU,
  with the optional tuning features on for odd seeds.
- The Go fuzzers run for 20 s each in CI and 5 minutes nightly. To run one:
  `go test -run='^$' -fuzz='^FuzzHandshake$' -fuzztime=1m
  ./server/reflopd/internal/server`.
- CI runs `tests/e2e` twice: against the in-process worker, and through a
  throwaway `reflopd` serving the runner's CPU (`REFLOP_E2E=1`). CI has no
  GPU, so after a change to the worker run `make test-cuda` on a free GPU,
  in a memory-capped scope like the fuzzer: the Python tests and the graph
  fuzzer on CUDA.
- Commit messages, comments and docs are in English. Code is Apache-2.0; do not
  vendor GPL or AGPL code.

### AI-Generated Contributions

We welcome contributions assisted by AI tools, provided that:

1. You clearly disclose the use of AI in your PR description or commit message.
2. You have personally reviewed, understood and tested all submitted code.

> [!IMPORTANT]
> We do not accept automated bot-generated code without human review.
> Those PRs will be closed immediately if identified.

## Benchmarks

`benchmark/` is the live suite: end-to-end tests and benchmarks against a real
reflopd (correctness, throughput against native CUDA, data movement, Owner
controls, recovery). It needs a paired client and a running daemon, so it is
not part of `make test`; CI runs only its offline tests
(`tests/benchmark/`). To run it:

```sh
./benchmark/setup.sh                 # benchmark/.venv with this checkout's client
E2E_QUICK=1 ./benchmark/run_full.sh  # a quick pass over every suite
```

Read the [guide](benchmark/README.md) before pointing it at an Owner: Owner
suites pause, kill and change settings there. When your change alters
behaviour a live case checks, update the case in the same pull request.

For performance changes, run `b01` and `b02` before and after the change and
compare them with `python -m live.report` (overhead, not raw milliseconds:
the GPU's speed and the network change between runs). Put the numbers that
matter in the PR. Raw runs stay out of Git; publish one only through
`python -m live.sanitize`, and read it before you commit it.

## Branches

Branch from `main` and name the branch after the kind of change:

| Change | Branch |
|---|---|
| a security issue or hardening | `security/<branch-name>` |
| a bug fix | `hotfix/<branch-name>` |
| an enhancement or new feature | `enhance/<branch-name>` |

Use a short kebab-case name, e.g. `hotfix/uv-lock-update`, and open a pull
request into `main`. Do not report an exploitable vulnerability in a public
issue or pull request; follow [SECURITY.md](SECURITY.md) first.

## Pull requests

If you contribute without write access, link an open issue in this
repository when you open the PR. Use the Development sidebar or put a
closing reference such as `Closes #123` in the description. A closing
reference in a PR comment does not link the issue.

If your PR has no valid issue link, the repository bot converts it to a
draft and leaves a comment asking about one. Link the issue if it exists;
otherwise open an issue first so the change can be discussed. Then click
**Ready for review**. The bot does not close the PR. See the
[repository bot guide](docs/REPOSITORY_BOT.md) for maintainer exemptions.

The [pull request template](.github/PULL_REQUEST_TEMPLATE.md) fills in a new
PR's description. Its AI Usage section has one box: tick it if AI tools
helped with code, tests or documentation, with a short note on how, and leave
it unticked if they did not. AI-assisted PRs are welcome when you have
reviewed, understood and tested everything in them; they get the
`ai-assisted` label. If the description has no AI Usage section, the
repository bot leaves a comment asking for it. A PR opened from the command
line with its own description (`gh pr create --body`) does not get the
template: copy the section in.

A maintainer approves CI for fork PRs. CodeRabbit starts when GitHub starts
CI. Changes to security-sensitive paths need a code owner's approval. See
[CODEOWNERS](.github/CODEOWNERS).

## Layout

| Path | What |
|---|---|
| `proto/reflop/v1/` | wire protocol; `codegen/gen_proto.sh` regenerates Go and Python code, then `codegen/gen.py` the worker's frame checks |
| `opset/v1/opset.yaml` | the operator whitelist; `codegen/gen.py` generates the tables |
| `server/reflopd/internal/runtime/lock.json` | the pinned compute runtime; `codegen/lock_runtime.py` regenerates it (needs `uv` and the `gh` CLI, which verifies the CPython build's attestation) and prints the changed pins to review; with `--only <package>` it moves that package alone. `codegen/audit_lock.py` lists the pins with known advisories, and runs weekly in CI |
| `server/reflopd/` | the Go daemon |
| `server/worker/reflop_worker/` | the Python worker: validation and execution |
| `client/python/reflop/` | the Python client |
| `clib/` | the C/C++ API |
| `pkg/` | Go packages shared by reflopd and libreflop |
| `docs/` | the design (`PLAN.md`), ADRs, threat model, Owner and Guest guides |
| `benchmark/` | the live suite (end-to-end tests and benchmarks against a real reflopd) and its reports |
| `tests/` | conformance, security corpus, isolation, e2e, perf |
| `spikes/` | M0 spikes |
| `.skills/` | skills for LLM coding agents; `reflop-review/` reviews a branch for reFLOP's invariants, correctness, performance, tests and docs when CodeRabbit is unavailable (CodeRabbit itself skips this directory) |
