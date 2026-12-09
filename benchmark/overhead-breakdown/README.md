# Where a training step loses time

`../per-latency` measures how much of native speed a Guest keeps. This probe answers where the rest goes: for each
workload it splits the time a reFLOP training step takes beyond native PyTorch into the network, reflopd, the
Guest's client library and the worker, and splits the client and the worker further. It runs at a fixed round
trip, 5 ms by default (the shortest point of the per-latency sweep, about a LAN's).

[Results](#results) are at the bottom.

## Running it

```sh
make build && ./benchmark/setup.sh                                   # as for ../per-latency
benchmark/.venv/bin/python benchmark/overhead-breakdown/probe.py                       # all 11 workloads (~1 h)
benchmark/.venv/bin/python benchmark/overhead-breakdown/probe.py --workloads gpt,lstm --modes capture --rounds 1
benchmark/.venv/bin/python benchmark/overhead-breakdown/probe.py --rtt 20
benchmark/.venv/bin/python benchmark/overhead-breakdown/probe.py --analyze benchmark/overhead-breakdown/results/<run>
```

Same requirements and safety rules as `../per-latency` (an installed reflopd runtime, an idle GPU, a throwaway
daemon and client home; `lab.py` is shared). Output goes to `results/<time>/` (gitignored): `breakdown.md`,
`breakdown.csv` and `breakdown.json` (every number below, plus the per-category detail), `raw.jsonl`, `run.json`,
`logs.txt`, and `rec/`, the recorded sessions.

## Method: a ladder of five rungs

Each rung is a complete, working configuration, timed with the same loop as `../per-latency` (`loop.py`: 20 warm-up
steps, then 5 windows of 20 steps; ms/step is the median window). Each adds one layer to the rung below it:

| Rung | What runs | How |
|---|---|---|
| **native** | plain PyTorch on the GPU | `../per-latency/native.py` with the reflopd runtime's Python and PyTorch and reflopd's default numerics |
| **replay** | the worker alone | `replay.py`: the session's recorded requests fed to an in-process worker as fast as it takes them (below) |
| **direct** | + the Guest's client library in its own process | `client.py` with `DirectConnection` (`direct.py`): client ↔ worker process over a Unix socket, no reflopd |
| **loopback** | + reflopd | `../per-latency/guest.py` through a throwaway reflopd on 127.0.0.1: TLS, authentication, reflopd's relay, the sandbox |
| **network** | + the link | the same through `../per-latency/delay_proxy.py` at the chosen round trip |

The loss is network − native. The differences between neighbouring rungs add up to exactly that loss, and each
difference is the cost of one layer **as it shows in the step time**. That matters because the Guest, reflopd and
the worker are separate processes that run at the same time: a layer whose work overlaps another layer's costs the
step nothing, so CPU time alone would overstate it. The rungs only add what lands on the critical path.

Each rung is timed `--rounds` times (2 by default), in the order native, replay, direct, loopback, network; a rung's
time is the mean over rounds.

**The replay rung.** The instrumented direct run (below) records every frame the worker receives, with the
WorkerInit and the window boundaries. `replay.py` sets up a worker as `reflop_worker.main` does (warm-up, Session
from that WorkerInit, the start-up heap frozen), then for each frame does what the worker's main loop does:
parse the WorkerEnvelope, run the unknown-field and enum checks (invariant I11), `Session.handle`, and serialize
each answer as the main loop would send it. Only the socket I/O is left out. A window's time is then the worker's
own cost per step with an infinitely fast Guest and link. CUDA graphs are on, as reflopd's default is, and the
worker makes its own decisions about recording them in each run.

**The direct rung.** `DirectConnection` starts the worker the way reflopd does (the runtime's Python, a control
socket on fd 3 and an fd-passing socket on fd 4, a WorkerInit with reflopd's default limits and numerics and CUDA
graphs on) and relays the client's requests to it as WorkerEnvelope frames. Compared with a session through
reflopd it leaves out TLS on both ends, reflopd's own work and the sandbox (Landlock, seccomp, namespaces, cgroup
limits); the loopback rung puts those back.

## Buckets

| Bucket | Measured as |
|---|---|
| Network latency | network − loopback |
| reflopd (Go): TLS, relay, sandbox | loopback − direct |
| Guest: PyTorch and training loop | (direct − replay) × the Guest's share below |
| Guest: reFLOP recording | (direct − replay) × the Guest's share below |
| Guest: encode and send | (direct − replay) × the Guest's share below |
| Worker: validation and checks | replay × the worker's share below |
| Worker: executor (Python) | replay × the worker's share below |
| Worker: decode and encode | replay × the worker's share below |
| Worker: PyTorch execution vs native | the rest of replay − native |

**Splitting the Guest and the worker.** One more run of the direct rung has hooks (`instrument.py`) on the client
and the worker. Each hook adds a function's wall time, less the time of hooked functions it calls, to a category.
The hooked runs are slower; they give only the shares, which are applied to the clean rung times.

Worker categories (the replay rung):

| Category | Code | Bucket |
|---|---|---|
| decode, protocol checks | WorkerEnvelope parse; `wire.check_frame` (`check_no_unknown` and `check_enums` before ADR-117) | decode and encode; validation |
| register, graph hash | `Session.register` (builder, shape inference and cost analysis for a new graph; the hash for every one) | validation |
| bind, recheck, runtime checks, graph check pass | `Executor.bind`, `meta.recheck_scalars`, `validators.check_runtime`, `GraphCache.check_pass` | validation |
| executor, graph cache, finish, handle, free, upload | the executor loop and plan bookkeeping, the CUDA graph cache, the output checks and commit, request dispatch | executor (Python) |
| encode and send | answers serialized | decode and encode |
| aten | each node's PyTorch call (`OpOverload._op`) | PyTorch execution |
| natives | reFLOP's native ops (`natives.call`: fused RNN layers, attention) | PyTorch execution |
| graph replay | a CUDA graph replay, its input copies and output clones | PyTorch execution |
| fetch | a read: waiting for the GPU, the copy back | PyTorch execution |

"Worker: PyTorch execution vs native" is what the worker spends running the model (aten + natives + graph replay
+ fetch) less what native PyTorch spends on the whole step. It is positive when calling each operation from the
worker's loop costs more than native PyTorch's own dispatch and autograd engine, and negative when the worker is
faster: a CUDA graph replay launches a step's kernels for less than native eager PyTorch does.

Guest categories (the direct rung): `record` (`__torch_dispatch__`: reFLOP's recording of each operation), `flush`
and `graph_build` (turning the trace into a graph and its hash), `capture_replay` (a captured step's bindings),
`send` (serializing and writing requests), `wait` (blocked on an answer). What is left of the Guest's wall time,
less waiting, is PyTorch's own work on the Guest: the module code, autograd, and the dispatch that reaches
reFLOP's `__torch_dispatch__`. The Guest bucket (direct − replay) is split in proportion to these three.

## Limits

- The split inside the Guest and the worker is proportional: it assumes each category's share of the clean run
  is its share in the hooked run. Hooks cost about 0.3 µs a call, more on small functions called often.
- direct − replay is the Guest's cost *on the critical path*. When the worker is the slower process (captured
  steps), the Guest mostly overlaps it and this bucket is small even though the Guest spends CPU on every step.
- Small buckets are within noise: a rung's spread over rounds is in `breakdown.json` (`spread`). Treat a bucket
  under ~3 % of the step as zero.
- One machine: the Guest, reflopd and the worker share the CPU; on a real Guest the client runs elsewhere.
- The network rung uses the delay proxy: latency only, no bandwidth limit or loss (see `../per-latency`).

## Results

Run 2026-12-07 on the Owner workstation (RTX 5070, Ryzen 9 9950X; reflopd and client 0.7.1 at `a7d3942`,
runtime `cu132`, PyTorch 2.15.0), RTT 5 ms (measured 5.2 ms), batch 32, 11 workloads × 2 modes × 2 read
patterns, 5 timing rounds, no errors. The full tables (all nine buckets in ms and %, the five rungs, the detail
per category and the spread of every rung over rounds) are in [`data/2026-12-07/`](data/2026-12-07/); graphs
in [`graphs/`](graphs/).

How to read the tables: each cell is the bucket's share of the loss (reFLOP ms − native ms), with its ms per
step in brackets. Shares can be negative (that layer is faster than native) or above 100 % (others are
negative). `~` marks a bucket smaller than two standard errors of the rung times that define it: treat it as
zero. "Worker: model run vs native" is the worker's PyTorch work (each op call, reFLOP's fused RNN and attention
ops, CUDA graph replays, waiting for the GPU) less native PyTorch's whole step.

### reflop.capture, loss read every 20 steps

| Workload | native ms | reFLOP ms | kept | loss ms | Worker: model run vs native | Worker: validation | Worker: executor, codec | Guest: PyTorch | Guest: reFLOP recording, send | reflopd + TLS + sandbox | Network (5 ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.21 | 0.49 | 44% | 0.27 ± 0.03 | -42% (-0.11) | 27% (+0.08) | 7% (+0.02) | ~2% (+0.01) | 4% (+0.01) | ~3% (+0.01) | 97% (+0.27) |
| CNN | 0.47 | 0.82 | 57% | 0.35 ± 0.03 | -10% (-0.04) | 22% (+0.08) | 4% (+0.01) | ~2% (+0.01) | 5% (+0.02) | 10% (+0.04) | 66% (+0.24) |
| ResNet-18 | 3.57 | 4.35 | 82% | 0.77 ± 0.15 | -42% (-0.33) | 61% (+0.47) | 33% (+0.26) | ~1% (+0.01) | ~7% (+0.05) | 13% (+0.10) | 28% (+0.21) |
| U-Net | 4.29 | 4.76 | 90% | 0.47 ± 0.22 | 66% (+0.31) | 0% (+0.00) | 0% (+0.00) | ~-2% (-0.01) | ~-8% (-0.04) | ~41% (+0.19) | ~4% (+0.02) |
| LSTM | 0.64 | 1.69 | 38% | 1.05 ± 0.05 | 70% (+0.73) | 0% (+0.00) | 0% (+0.00) | ~-0% (-0.00) | ~-1% (-0.01) | ~8% (+0.08) | 24% (+0.25) |
| GRU | 0.45 | 1.74 | 26% | 1.30 ± 0.08 | 76% (+0.98) | 0% (+0.00) | 0% (+0.00) | ~-1% (-0.01) | ~-2% (-0.02) | 6% (+0.08) | 21% (+0.27) |
| BiLSTM | 1.27 | 2.80 | 45% | 1.53 ± 0.09 | 84% (+1.30) | 0% (+0.00) | 0% (+0.00) | ~-2% (-0.04) | ~-6% (-0.09) | ~6% (+0.09) | 18% (+0.28) |
| Attention | 0.90 | 2.05 | 44% | 1.15 ± 0.27 | 53% (+0.61) | 12% (+0.13) | 5% (+0.06) | ~1% (+0.01) | ~4% (+0.04) | ~2% (+0.02) | ~23% (+0.27) |
| GPT | 5.44 | 5.97 | 91% | 0.53 ± 0.39 | 61% (+0.33) | 0% (+0.00) | 0% (+0.00) | ~5% (+0.03) | ~26% (+0.14) | ~-46% (-0.24) | ~53% (+0.28) |
| LoRA MLP | 0.42 | 0.61 | 69% | 0.19 ± 0.10 | -83% (-0.16) | 22% (+0.04) | 5% (+0.01) | ~4% (+0.01) | 9% (+0.02) | ~19% (+0.04) | 124% (+0.23) |
| Autoencoder | 0.26 | 0.55 | 48% | 0.29 ± 0.04 | ~1% (+0.00) | 0% (+0.00) | 0% (+0.00) | ~3% (+0.01) | 6% (+0.02) | ~6% (+0.02) | 84% (+0.24) |

### eager, loss read every 20 steps

| Workload | native ms | reFLOP ms | kept | loss ms | Worker: model run vs native | Worker: validation | Worker: executor, codec | Guest: PyTorch | Guest: reFLOP recording, send | reflopd + TLS + sandbox | Network (5 ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.21 | 2.16 | 10% | 1.94 ± 0.10 | -6% (-0.11) | 4% (+0.08) | 1% (+0.02) | 24% (+0.47) | 57% (+1.11) | ~4% (+0.08) | 15% (+0.29) |
| CNN | 0.47 | 3.60 | 13% | 3.13 ± 0.07 | -1% (-0.04) | 3% (+0.09) | 1% (+0.02) | 25% (+0.78) | 63% (+1.98) | ~3% (+0.09) | ~7% (+0.21) |
| ResNet-18 | 3.57 | 15.23 | 23% | 11.65 ± 0.48 | -3% (-0.40) | 5% (+0.53) | 3% (+0.30) | 22% (+2.61) | 72% (+8.34) | ~3% (+0.33) | ~-1% (-0.06) |
| U-Net | 4.29 | 11.02 | 39% | 6.73 ± 0.82 | 6% (+0.39) | 0% (+0.00) | 0% (+0.00) | 20% (+1.34) | 71% (+4.77) | ~2% (+0.10) | ~2% (+0.13) |
| LSTM | 0.64 | 2.79 | 23% | 2.15 ± 0.11 | 36% (+0.78) | 0% (+0.00) | 0% (+0.00) | 17% (+0.36) | 33% (+0.71) | ~0% (+0.01) | 14% (+0.29) |
| GRU | 0.45 | 2.71 | 17% | 2.26 ± 0.10 | 45% (+1.01) | 0% (+0.00) | 0% (+0.00) | 14% (+0.33) | 29% (+0.66) | ~1% (+0.02) | 11% (+0.24) |
| BiLSTM | 1.27 | 4.30 | 30% | 3.03 ± 0.07 | 42% (+1.27) | 0% (+0.00) | 0% (+0.00) | 11% (+0.33) | 34% (+1.02) | ~3% (+0.08) | 11% (+0.33) |
| Attention | 0.90 | 9.29 | 10% | 8.39 ± 0.18 | 10% (+0.82) | 0% (+0.00) | 0% (+0.00) | 24% (+1.98) | 63% (+5.26) | ~2% (+0.16) | ~2% (+0.16) |
| GPT | 5.44 | 15.80 | 34% | 10.37 ± 0.51 | 8% (+0.84) | 0% (+0.00) | 0% (+0.00) | 21% (+2.20) | 66% (+6.82) | ~2% (+0.25) | ~2% (+0.25) |
| LoRA MLP | 0.42 | 3.60 | 12% | 3.18 ± 0.39 | -5% (-0.16) | 2% (+0.05) | 0% (+0.01) | 26% (+0.83) | 65% (+2.06) | ~3% (+0.08) | ~9% (+0.29) |
| Autoencoder | 0.26 | 2.25 | 12% | 1.99 ± 0.13 | ~0% (+0.00) | 0% (+0.00) | 0% (+0.00) | 24% (+0.48) | 59% (+1.17) | 3% (+0.07) | 13% (+0.26) |

### Loss read after every step

reflop.capture:

| Workload | native ms | reFLOP ms | kept | loss ms | Worker: model run vs native | Worker: validation | Worker: executor, codec | Guest: PyTorch | Guest: reFLOP recording, send | reflopd + TLS + sandbox | Network (5 ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.20 | 5.78 | 4% | 5.57 ± 0.04 | -1% (-0.06) | 1% (+0.08) | 0% (+0.02) | 0% (+0.02) | 1% (+0.05) | 2% (+0.10) | 96% (+5.36) |
| CNN | 0.52 | 6.43 | 8% | 5.91 ± 0.06 | 3% (+0.17) | 1% (+0.09) | 0% (+0.02) | 1% (+0.03) | 2% (+0.10) | 2% (+0.14) | 91% (+5.37) |
| ResNet-18 | 3.71 | 11.13 | 33% | 7.42 ± 0.17 | 6% (+0.46) | 7% (+0.50) | 4% (+0.28) | ~1% (+0.06) | 4% (+0.31) | 5% (+0.37) | 73% (+5.44) |
| U-Net | 4.30 | 11.19 | 38% | 6.89 ± 0.18 | 15% (+1.01) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.04) | ~2% (+0.16) | 6% (+0.40) | 77% (+5.29) |
| LSTM | 0.70 | 7.15 | 10% | 6.45 ± 0.05 | 13% (+0.83) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.05) | 2% (+0.13) | 2% (+0.11) | 83% (+5.33) |
| GRU | 0.49 | 7.20 | 7% | 6.70 ± 0.08 | 16% (+1.10) | 0% (+0.00) | 0% (+0.00) | 1% (+0.05) | 2% (+0.14) | 1% (+0.06) | 80% (+5.35) |
| BiLSTM | 1.32 | 8.40 | 16% | 7.08 ± 0.04 | 21% (+1.47) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.04) | ~2% (+0.12) | ~2% (+0.15) | 75% (+5.29) |
| Attention | 0.99 | 7.60 | 13% | 6.62 ± 0.09 | 12% (+0.80) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.06) | 3% (+0.20) | 3% (+0.18) | 81% (+5.37) |
| GPT | 5.41 | 12.63 | 43% | 7.23 ± 0.31 | 15% (+1.07) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.06) | ~4% (+0.28) | ~4% (+0.25) | 77% (+5.55) |
| LoRA MLP | 0.45 | 6.04 | 8% | 5.59 ± 0.04 | -1% (-0.04) | 1% (+0.05) | 0% (+0.01) | ~1% (+0.03) | 1% (+0.08) | 3% (+0.17) | 95% (+5.30) |
| Autoencoder | 0.31 | 5.91 | 5% | 5.60 ± 0.06 | 2% (+0.10) | 0% (+0.00) | 0% (+0.00) | 0% (+0.02) | 1% (+0.06) | ~1% (+0.07) | 95% (+5.34) |

eager:

| Workload | native ms | reFLOP ms | kept | loss ms | Worker: model run vs native | Worker: validation | Worker: executor, codec | Guest: PyTorch | Guest: reFLOP recording, send | reflopd + TLS + sandbox | Network (5 ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.20 | 7.72 | 3% | 7.51 ± 0.10 | -1% (-0.08) | 1% (+0.09) | 0% (+0.03) | 7% (+0.53) | 17% (+1.31) | 2% (+0.16) | 73% (+5.48) |
| CNN | 0.52 | 9.92 | 5% | 9.40 ± 0.12 | 2% (+0.15) | 1% (+0.10) | 0% (+0.02) | 10% (+0.95) | 26% (+2.44) | 1% (+0.12) | 60% (+5.61) |
| ResNet-18 | 3.71 | 25.56 | 15% | 21.85 ± 0.80 | 2% (+0.39) | 2% (+0.52) | 1% (+0.30) | 16% (+3.56) | 51% (+11.23) | ~4% (+0.82) | 23% (+5.03) |
| U-Net | 4.30 | 21.52 | 20% | 17.22 ± 0.40 | 6% (+1.00) | 0% (+0.00) | 0% (+0.00) | 14% (+2.41) | 48% (+8.26) | 3% (+0.58) | 29% (+4.97) |
| LSTM | 0.70 | 9.51 | 7% | 8.81 ± 0.17 | 10% (+0.85) | 0% (+0.00) | 0% (+0.00) | 10% (+0.86) | 19% (+1.71) | ~1% (+0.05) | 61% (+5.35) |
| GRU | 0.49 | 9.53 | 5% | 9.04 ± 0.20 | 12% (+1.10) | 0% (+0.00) | 0% (+0.00) | 9% (+0.79) | 18% (+1.64) | ~2% (+0.14) | 59% (+5.37) |
| BiLSTM | 1.32 | 12.18 | 11% | 10.86 ± 0.16 | 14% (+1.49) | 0% (+0.00) | 0% (+0.00) | 12% (+1.35) | 26% (+2.84) | ~-2% (-0.18) | 49% (+5.35) |
| Attention | 0.99 | 16.41 | 6% | 15.42 ± 0.22 | 5% (+0.81) | 0% (+0.00) | 0% (+0.00) | 15% (+2.27) | 45% (+6.95) | 1% (+0.20) | 34% (+5.19) |
| GPT | 5.41 | 27.48 | 20% | 22.08 ± 0.57 | 7% (+1.46) | 0% (+0.00) | 0% (+0.00) | 17% (+3.85) | 53% (+11.69) | ~0% (+0.04) | 23% (+5.03) |
| LoRA MLP | 0.45 | 9.41 | 5% | 8.96 ± 0.39 | -1% (-0.09) | 1% (+0.08) | 0% (+0.03) | 10% (+0.91) | 26% (+2.34) | 2% (+0.14) | 62% (+5.55) |
| Autoencoder | 0.31 | 7.96 | 4% | 7.64 ± 0.09 | 1% (+0.08) | 0% (+0.01) | 0% (+0.00) | 7% (+0.56) | 18% (+1.40) | 2% (+0.18) | 71% (+5.40) |

### Detail: worker and Guest time per step (loss read every 20 steps)

reflop.capture:

| Workload | GPU busy native / worker ms | worker CPU ms | of it PyTorch calls | of it reFLOP's own | hidden behind the GPU | Guest's own CPU ms | CPU ms per step, loopback: reflopd / worker / Guest |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.08 / 0.11 | 0.20 | 0.09 | 0.11 | 0.02 | 0.09 | 0.05 / 0.22 / 0.09 |
| CNN | 0.36 / 0.44 | 0.53 | 0.21 | 0.32 | 0.23 | 0.10 | 0.11 / 0.58 / 0.12 |
| ResNet-18 | 3.60 / 3.30 | 4.03 | 2.03 | 2.00 | 1.26 | 0.30 | 0.47 / 4.10 / 0.35 |
| U-Net | 4.30 / 4.70 | 4.00 | 2.86 | 1.15 | 1.15 | 0.24 | 0.29 / 4.63 / 0.26 |
| LSTM | 0.60 / 1.52 | 0.33 | 0.15 | 0.19 | 0.19 | 0.11 | 0.09 / 1.45 / 0.11 |
| GRU | 0.33 / 1.56 | 0.32 | 0.15 | 0.18 | 0.18 | 0.09 | 0.10 / 1.46 / 0.12 |
| BiLSTM | 1.28 / 2.83 | 1.33 | 1.03 | 0.30 | 0.30 | 0.11 | 0.15 / 2.48 / 0.13 |
| Attention | 0.83 / 1.04 | 1.23 | 0.54 | 0.69 | 0.50 | 0.16 | 0.21 / 1.80 / 0.17 |
| GPT | 5.49 / 5.75 | 5.29 | 3.65 | 1.64 | 1.64 | 0.25 | 0.33 / 5.76 / 0.26 |
| LoRA MLP | 0.21 / 0.27 | 0.32 | 0.14 | 0.18 | 0.13 | 0.09 | 0.08 / 0.43 / 0.12 |
| Autoencoder | 0.22 / 0.26 | 0.25 | 0.12 | 0.13 | 0.13 | 0.08 | 0.07 / 0.31 / 0.10 |

eager:

| Workload | GPU busy native / worker ms | worker CPU ms | of it PyTorch calls | of it reFLOP's own | hidden behind the GPU | Guest's own CPU ms | CPU ms per step, loopback: reflopd / worker / Guest |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.08 / 0.11 | 0.21 | 0.09 | 0.12 | 0.02 | 1.88 | 0.10 / 0.33 / 1.89 |
| CNN | 0.36 / 0.44 | 0.55 | 0.21 | 0.34 | 0.23 | 3.69 | 0.18 / 0.79 / 3.53 |
| ResNet-18 | 3.60 / 3.32 | 4.15 | 2.07 | 2.08 | 1.25 | 16.50 | 0.68 / 4.97 / 16.40 |
| U-Net | 4.30 / 4.76 | 4.00 | 2.83 | 1.17 | 1.17 | 11.59 | 0.42 / 2.98 / 10.90 |
| LSTM | 0.60 / 1.56 | 0.33 | 0.14 | 0.19 | 0.19 | 2.64 | 0.13 / 0.52 / 2.47 |
| GRU | 0.33 / 1.58 | 0.34 | 0.15 | 0.19 | 0.19 | 2.57 | 0.13 / 0.52 / 2.45 |
| BiLSTM | 1.28 / 2.83 | 1.33 | 1.02 | 0.32 | 0.32 | 5.30 | 0.19 / 0.86 / 3.90 |
| Attention | 0.83 / 1.13 | 0.99 | 0.46 | 0.53 | 0.53 | 9.57 | 0.31 / 1.99 / 10.02 |
| GPT | 5.49 / 6.29 | 5.81 | 4.37 | 1.44 | 1.44 | 19.23 | 0.46 / 3.79 / 16.02 |
| LoRA MLP | 0.21 / 0.26 | 0.33 | 0.14 | 0.19 | 0.13 | 3.56 | 0.12 / 0.50 / 3.41 |
| Autoencoder | 0.22 / 0.26 | 0.26 | 0.12 | 0.14 | 0.14 | 2.00 | 0.11 / 0.38 / 2.01 |

GPU busy is the union of kernel and copy time in a torch.profiler trace (native.py `--profile`, replay.py
`--profile`). Worker CPU is the instrumented replay's time per step less the hooks' cost, without the wait for
the GPU at the read. "Hidden behind the GPU" is the part of reFLOP's own worker CPU time that costs nothing,
because it ran while the GPU was still busy with earlier kernels.

### What the numbers say

- **Eager: the Guest is the bottleneck, by far.** For every eager workload, Guest-side time is 44-94 % of the loss
  when reading every 20 steps: reFLOP's recording of each operation (29-72 %) plus PyTorch's own work on the
  Guest (11-26 %). The RNNs are at the low end only because their worker kernels add a large share of their own. GPT eager spends 10.9 ms per step in `__torch_dispatch__` recording,
  3.0 ms building and hashing the graph, 0.6 ms in the
  flush, and 4.7 ms in PyTorch itself, against a native step of 5.4 ms. This is
  the cost GH#109 works on. The network and reflopd add little: the link stays full while the Guest records.
- **Captured: the GPU kernels and the network.** With capture the Guest's share falls to a few percent. What is
  left is (1) the worker's GPU work when its kernels are slower than native PyTorch's, (2) one round trip per
  read, and (3) for small models, the worker's per-step validation.
- **LSTM, GRU and BiLSTM lose on the GPU, not in Python.** Their worker GPU busy time is 1.52-1.56 ms (LSTM, GRU)
  and 2.83 ms (BiLSTM) per step against 0.33-1.28 ms native: cuDNN's fused RNN kernel is banned (ADR-051), and
  reFLOP's sequence op runs the fused cell kernel per timestep instead. That is 70-84 % of their captured loss.
  The worker's Python overhead is entirely hidden behind those kernels.
- **Validation costs real time only where the worker is CPU-bound.** Captured MLP, CNN, LoRA and ResNet-18 pay
  0.04-0.48 ms per step for validation and checks (22-61 % of their small captured loss). For ResNet-18 the
  largest single check is the unknown-field and enum walk over each request (invariant I11):
  0.69 ms per step, more than input binding (0.32) or the scalar re-checks
  (0.27). It walks a few hundred small messages (one binding and one output spec per
  parameter and buffer) in Python every step. For GPU-bound models (U-Net, GPT, the RNNs) the same work is hidden.
  After this run, ADR-117 replaced that walk with checks generated per message type (0.69 → 0.15 ms per ResNet-18
  step, instrumented replay) and batched the copies around a CUDA graph replay.
- **Some steps run faster in the worker than natively** (the hatched bars). MLP, CNN and LoRA: the worker
  replays the step as a CUDA graph, which launches its kernels for less CPU time than eager PyTorch and pays for
  the validation on top. ResNet-18 is not recorded (the worker judges it device-bound); its kernels simply took
  less GPU time in the worker (3.30 vs 3.60 ms busy per step). The worker's log shows each graph decision: the
  autoencoder's graph was kept in one session and judged "not faster" in another, the same per-session trial
  that makes captured attention bimodal in `../per-latency`.
- **reflopd, TLS and the sandbox are small.** 0.01-0.19 ms per step for captured steps and up to 0.33 ms for
  eager ones, within noise for most workloads. reflopd's own CPU is 0.05-0.7 ms per step.
- **Reading every step:** the network is 73-96 % of the loss for captured steps and 23-72 % for eager steps at
  5 ms. See `../per-latency` for the same at every RTT.
