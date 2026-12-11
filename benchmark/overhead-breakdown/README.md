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
benchmark/.venv/bin/python benchmark/overhead-breakdown/report.py benchmark/overhead-breakdown/data/<date>   # README tables, graphs/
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
time is the median over rounds.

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
| graph replay | a CUDA graph replay, its input copies and output copies | PyTorch execution |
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

Run 2026-12-11 on the Owner workstation (RTX 5070, Ryzen 9 9950X; reflopd and client 0.8.0, runtime `cu132`,
PyTorch 2.15.0), RTT 5 ms (measured 5.3 ms), batch 32, 11 workloads × 2 modes × 2 read patterns, 5 timing
rounds, no errors. The full tables (all nine buckets in ms and %, the five rungs, the detail per category and the
spread of every rung over rounds) are in [`data/2026-12-11/`](data/2026-12-11/); `report.py` turns them into the
tables below and the graphs in [`graphs/`](graphs/). The 0.7.1 run of 2026-12-07, with the same settings, is in
[`data/2026-12-07/`](data/2026-12-07/).

How to read the tables: each cell is the bucket's share of the loss (reFLOP ms − native ms), with its ms per
step in brackets. Shares can be negative (that layer is faster than native) or above 100 % (others are
negative). `~` marks a bucket smaller than two standard errors of the rung times that define it: treat it as
zero. "Worker: model run vs native" is the worker's PyTorch work (each op call, reFLOP's fused RNN and attention
ops, CUDA graph replays, waiting for the GPU) less native PyTorch's whole step.

### reflop.capture, loss read every 20 steps

| Workload | native ms | reFLOP ms | kept | loss ms | Worker: model run vs native | Worker: validation | Worker: executor, codec | Guest: PyTorch | Guest: reFLOP recording, send | reflopd + TLS + sandbox | Network (5 ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.22 | 0.40 | 55% | 0.18 ± 0.02 | -64% (-0.11) | 0% (+0.00) | 0% (+0.00) | ~2% (+0.00) | ~4% (+0.01) | ~4% (+0.01) | 154% (+0.27) |
| CNN | 0.49 | 0.77 | 63% | 0.28 ± 0.14 | ~6% (+0.02) | 0% (+0.00) | 0% (+0.00) | ~-0% (-0.00) | ~-1% (-0.00) | ~5% (+0.01) | 90% (+0.26) |
| ResNet-18 | 3.64 | 4.14 | 88% | 0.49 ± 0.05 | 25% (+0.13) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.00) | ~5% (+0.03) | ~7% (+0.03) | 61% (+0.30) |
| U-Net | 4.38 | 5.04 | 87% | 0.66 ± 0.05 | 47% (+0.31) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.00) | ~2% (+0.02) | ~6% (+0.04) | 44% (+0.29) |
| LSTM | 0.67 | 1.74 | 39% | 1.07 ± 0.03 | 70% (+0.75) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.01) | ~2% (+0.02) | ~3% (+0.03) | 23% (+0.25) |
| GRU | 0.55 | 1.76 | 32% | 1.20 ± 0.06 | 73% (+0.88) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.01) | ~2% (+0.02) | 3% (+0.03) | 21% (+0.26) |
| BiLSTM | 1.34 | 2.84 | 47% | 1.50 ± 0.04 | 79% (+1.19) | 0% (+0.00) | 0% (+0.00) | ~0% (+0.00) | ~1% (+0.01) | ~1% (+0.01) | 19% (+0.29) |
| Attention | 0.98 | 1.48 | 66% | 0.50 ± 0.13 | ~2% (+0.01) | 0% (+0.00) | 0% (+0.00) | ~0% (+0.00) | ~1% (+0.01) | ~1% (+0.00) | 95% (+0.48) |
| GPT | 5.57 | 5.96 | 93% | 0.39 ± 0.03 | 19% (+0.08) | 0% (+0.00) | 0% (+0.00) | ~2% (+0.01) | ~7% (+0.03) | ~9% (+0.04) | 63% (+0.25) |
| LoRA MLP | 0.49 | 0.52 | 95% | 0.03 ± 0.04 | -888% (-0.25) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.00) | ~2% (+0.00) | ~31% (+0.01) | 955% (+0.26) |
| Autoencoder | 0.34 | 0.63 | 54% | 0.29 ± 0.03 | -41% (-0.12) | 8% (+0.02) | 19% (+0.06) | ~3% (+0.01) | ~4% (+0.01) | 6% (+0.02) | 101% (+0.30) |

### eager, loss read every 20 steps

| Workload | native ms | reFLOP ms | kept | loss ms | Worker: model run vs native | Worker: validation | Worker: executor, codec | Guest: PyTorch | Guest: reFLOP recording, send | reflopd + TLS + sandbox | Network (5 ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.22 | 1.97 | 11% | 1.75 ± 0.09 | -6% (-0.11) | 0% (+0.00) | 0% (+0.00) | 29% (+0.50) | 62% (+1.08) | ~3% (+0.05) | 14% (+0.24) |
| CNN | 0.49 | 3.42 | 14% | 2.93 ± 0.11 | ~0% (+0.00) | 0% (+0.00) | 0% (+0.00) | 28% (+0.81) | 62% (+1.81) | ~7% (+0.19) | ~4% (+0.12) |
| ResNet-18 | 3.64 | 13.18 | 28% | 9.53 ± 0.41 | 1% (+0.14) | 0% (+0.00) | 0% (+0.00) | 24% (+2.29) | 69% (+6.61) | ~-0% (-0.01) | ~5% (+0.51) |
| U-Net | 4.38 | 9.91 | 44% | 5.53 ± 0.51 | 6% (+0.33) | 0% (+0.00) | 0% (+0.00) | 19% (+1.07) | 73% (+4.04) | ~2% (+0.11) | ~-0% (-0.02) |
| LSTM | 0.67 | 2.51 | 27% | 1.84 ± 0.08 | 40% (+0.74) | 0% (+0.00) | 0% (+0.00) | 14% (+0.26) | 22% (+0.41) | 8% (+0.15) | 15% (+0.28) |
| GRU | 0.55 | 2.50 | 22% | 1.95 ± 0.13 | 45% (+0.88) | 0% (+0.00) | 0% (+0.00) | 12% (+0.23) | 20% (+0.38) | ~2% (+0.05) | 21% (+0.41) |
| BiLSTM | 1.34 | 3.60 | 37% | 2.26 ± 0.08 | 53% (+1.21) | 0% (+0.00) | 0% (+0.00) | 8% (+0.18) | 20% (+0.45) | ~10% (+0.23) | 9% (+0.20) |
| Attention | 0.98 | 8.29 | 12% | 7.32 ± 5.05 | ~-0% (-0.02) | 0% (+0.00) | 0% (+0.00) | 28% (+2.08) | 69% (+5.04) | ~-1% (-0.06) | ~4% (+0.28) |
| GPT | 5.57 | 14.11 | 39% | 8.54 ± 5.48 | 1% (+0.10) | 0% (+0.00) | 0% (+0.00) | 24% (+2.05) | 65% (+5.53) | ~10% (+0.83) | ~0% (+0.02) |
| LoRA MLP | 0.49 | 3.33 | 15% | 2.84 ± 0.28 | -9% (-0.26) | 0% (+0.00) | 0% (+0.00) | 22% (+0.62) | 73% (+2.08) | ~6% (+0.17) | ~8% (+0.23) |
| Autoencoder | 0.34 | 2.02 | 17% | 1.68 ± 0.13 | -7% (-0.13) | 2% (+0.03) | 4% (+0.07) | 26% (+0.44) | 55% (+0.93) | ~2% (+0.03) | 18% (+0.31) |

### Loss read after every step

reflop.capture:

| Workload | native ms | reFLOP ms | kept | loss ms | Worker: model run vs native | Worker: validation | Worker: executor, codec | Guest: PyTorch | Guest: reFLOP recording, send | reflopd + TLS + sandbox | Network (5 ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.24 | 5.82 | 4% | 5.58 ± 0.08 | -1% (-0.05) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.03) | 1% (+0.07) | ~0% (+0.01) | 99% (+5.51) |
| CNN | 0.56 | 6.40 | 9% | 5.83 ± 0.18 | 3% (+0.15) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.04) | ~2% (+0.10) | 3% (+0.16) | 92% (+5.39) |
| ResNet-18 | 3.82 | 10.93 | 35% | 7.12 ± 0.30 | 15% (+1.08) | 0% (+0.00) | 0% (+0.00) | ~0% (+0.03) | ~2% (+0.13) | 7% (+0.50) | 76% (+5.38) |
| U-Net | 4.42 | 11.12 | 40% | 6.70 ± 0.17 | 12% (+0.79) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.05) | 2% (+0.16) | 3% (+0.23) | 82% (+5.47) |
| LSTM | 0.74 | 7.19 | 10% | 6.46 ± 0.07 | 12% (+0.78) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.05) | 2% (+0.12) | 1% (+0.08) | 84% (+5.42) |
| GRU | 0.55 | 7.19 | 8% | 6.64 ± 0.08 | 15% (+1.01) | 0% (+0.00) | 0% (+0.00) | ~0% (+0.03) | 1% (+0.08) | 2% (+0.11) | 82% (+5.41) |
| BiLSTM | 1.37 | 8.38 | 16% | 7.02 ± 0.18 | 19% (+1.35) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.04) | 1% (+0.10) | 2% (+0.15) | 77% (+5.38) |
| Attention | 1.05 | 7.20 | 15% | 6.15 ± 1.23 | 2% (+0.14) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.05) | 3% (+0.18) | ~1% (+0.07) | 93% (+5.72) |
| GPT | 5.64 | 12.10 | 47% | 6.47 ± 0.32 | 9% (+0.57) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.05) | ~3% (+0.17) | ~4% (+0.27) | 84% (+5.42) |
| LoRA MLP | 0.53 | 5.99 | 9% | 5.46 ± 0.09 | -4% (-0.21) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.04) | ~2% (+0.09) | ~1% (+0.04) | 101% (+5.51) |
| Autoencoder | 0.37 | 6.17 | 6% | 5.80 ± 0.13 | -2% (-0.10) | 1% (+0.03) | 1% (+0.07) | ~1% (+0.04) | 1% (+0.08) | 2% (+0.09) | 96% (+5.59) |

eager:

| Workload | native ms | reFLOP ms | kept | loss ms | Worker: model run vs native | Worker: validation | Worker: executor, codec | Guest: PyTorch | Guest: reFLOP recording, send | reflopd + TLS + sandbox | Network (5 ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.24 | 7.75 | 3% | 7.52 ± 0.20 | -1% (-0.06) | 0% (+0.00) | 0% (+0.00) | 8% (+0.57) | 16% (+1.23) | ~0% (+0.01) | 77% (+5.76) |
| CNN | 0.56 | 9.70 | 6% | 9.13 ± 0.24 | 2% (+0.15) | 0% (+0.00) | 0% (+0.00) | 11% (+0.97) | 24% (+2.23) | ~3% (+0.27) | 60% (+5.52) |
| ResNet-18 | 3.82 | 23.92 | 16% | 20.10 ± 1.49 | 5% (+1.04) | 0% (+0.00) | 0% (+0.00) | 18% (+3.53) | 50% (+10.05) | ~-2% (-0.44) | 29% (+5.92) |
| U-Net | 4.42 | 21.01 | 21% | 16.59 ± 0.88 | 4% (+0.73) | 0% (+0.00) | 0% (+0.00) | 14% (+2.28) | 45% (+7.49) | ~3% (+0.46) | 34% (+5.63) |
| LSTM | 0.74 | 9.73 | 8% | 8.99 ± 0.27 | 9% (+0.79) | 0% (+0.00) | 0% (+0.00) | 9% (+0.85) | 15% (+1.36) | ~2% (+0.18) | 65% (+5.80) |
| GRU | 0.55 | 9.54 | 6% | 8.99 ± 0.25 | 11% (+1.01) | 0% (+0.00) | 0% (+0.00) | 9% (+0.80) | 15% (+1.35) | ~1% (+0.12) | 63% (+5.71) |
| BiLSTM | 1.37 | 12.05 | 11% | 10.68 ± 0.34 | 13% (+1.37) | 0% (+0.00) | 0% (+0.00) | 11% (+1.21) | 19% (+2.01) | ~3% (+0.32) | 54% (+5.78) |
| Attention | 1.05 | 15.49 | 7% | 14.44 ± 5.62 | 1% (+0.14) | 0% (+0.00) | 0% (+0.00) | 16% (+2.25) | 38% (+5.49) | 5% (+0.71) | 40% (+5.85) |
| GPT | 5.64 | 26.09 | 22% | 20.46 ± 4.46 | 3% (+0.56) | 0% (+0.00) | 0% (+0.00) | 20% (+4.13) | 48% (+9.90) | ~0% (+0.09) | 28% (+5.77) |
| LoRA MLP | 0.53 | 9.32 | 6% | 8.79 ± 0.34 | -2% (-0.20) | 0% (+0.00) | 0% (+0.00) | 11% (+0.93) | 25% (+2.22) | ~0% (+0.00) | 66% (+5.83) |
| Autoencoder | 0.37 | 8.00 | 5% | 7.63 ± 0.19 | -1% (-0.10) | 0% (+0.03) | 1% (+0.09) | 8% (+0.59) | 17% (+1.26) | ~2% (+0.16) | 73% (+5.61) |

### Detail: worker and Guest time per step (loss read every 20 steps)

reflop.capture:

| Workload | GPU busy native / worker ms | worker CPU ms | of it PyTorch calls | of it reFLOP's own | hidden behind the GPU | Guest's own CPU ms | CPU ms per step, loopback: reflopd / worker / Guest |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.08 / 0.09 | 0.09 | 0.03 | 0.06 | 0.06 | 0.08 | 0.05 / 0.12 / 0.09 |
| CNN | 0.36 / 0.43 | 0.39 | 0.19 | 0.20 | 0.20 | 0.07 | 0.08 / 0.56 / 0.12 |
| ResNet-18 | 3.57 / 3.56 | 3.22 | 1.88 | 1.34 | 1.34 | 0.24 | 0.28 / 3.34 / 0.28 |
| U-Net | 4.36 / 4.57 | 3.62 | 2.84 | 0.78 | 0.78 | 0.16 | 0.18 / 3.74 / 0.22 |
| LSTM | 0.61 / 1.49 | 0.14 | 0.05 | 0.09 | 0.09 | 0.07 | 0.06 / 0.18 / 0.11 |
| GRU | 0.34 / 1.53 | 0.14 | 0.05 | 0.09 | 0.09 | 0.08 | 0.07 / 0.19 / 0.12 |
| BiLSTM | 1.31 / 2.72 | 0.22 | 0.09 | 0.13 | 0.13 | 0.10 | 0.08 / 0.26 / 0.13 |
| Attention | 0.84 / 0.86 | 0.52 | 0.18 | 0.34 | 0.34 | 0.11 | 0.12 / 0.77 / 0.15 |
| GPT | 5.37 / 5.40 | 4.29 | 2.73 | 1.57 | 1.57 | 0.15 | 0.21 / 4.82 / 0.22 |
| LoRA MLP | 0.21 / 0.21 | 0.13 | 0.04 | 0.08 | 0.08 | 0.07 | 0.06 / 0.15 / 0.10 |
| Autoencoder | 0.22 / 0.22 | 0.30 | 0.19 | 0.11 | 0.03 | 0.06 | 0.06 / 0.34 / 0.10 |

eager:

| Workload | GPU busy native / worker ms | worker CPU ms | of it PyTorch calls | of it reFLOP's own | hidden behind the GPU | Guest's own CPU ms | CPU ms per step, loopback: reflopd / worker / Guest |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.08 / 0.10 | 0.09 | 0.03 | 0.06 | 0.06 | 1.70 | 0.09 / 0.20 / 1.77 |
| CNN | 0.36 / 0.43 | 0.41 | 0.19 | 0.21 | 0.21 | 3.02 | 0.14 / 0.80 / 3.21 |
| ResNet-18 | 3.57 / 3.61 | 3.20 | 1.86 | 1.34 | 1.34 | 12.94 | 0.43 / 3.78 / 13.37 |
| U-Net | 4.36 / 4.61 | 3.63 | 2.84 | 0.79 | 0.79 | 10.23 | 0.33 / 2.38 / 9.64 |
| LSTM | 0.61 / 1.47 | 0.15 | 0.05 | 0.09 | 0.09 | 2.06 | 0.12 / 0.27 / 2.19 |
| GRU | 0.34 / 1.52 | 0.15 | 0.06 | 0.09 | 0.09 | 1.98 | 0.11 / 0.27 / 2.13 |
| BiLSTM | 1.31 / 2.72 | 0.21 | 0.08 | 0.13 | 0.13 | 3.89 | 0.15 / 0.43 / 4.26 |
| Attention | 0.84 / 0.88 | 0.37 | 0.14 | 0.24 | 0.24 | 7.44 | 0.26 / 0.78 / 8.04 |
| GPT | 5.37 / 5.45 | 4.31 | 2.73 | 1.58 | 1.58 | 13.23 | 0.38 / 2.95 / 14.63 |
| LoRA MLP | 0.21 / 0.22 | 0.14 | 0.05 | 0.09 | 0.09 | 3.85 | 0.13 / 0.30 / 3.13 |
| Autoencoder | 0.22 / 0.22 | 0.31 | 0.20 | 0.12 | 0.02 | 1.81 | 0.10 / 0.47 / 1.72 |

GPU busy is the union of kernel and copy time in a torch.profiler trace (native.py `--profile`, replay.py
`--profile`). Worker CPU is the instrumented replay's time per step less the hooks' cost, without the wait for
the GPU at the read. "Hidden behind the GPU" is the part of reFLOP's own worker CPU time that costs nothing,
because it ran while the GPU was still busy with earlier kernels.

### What the numbers say

Comparisons are with the 0.7.1 run of 2026-12-07 (same machine and settings).

- **Eager: the Guest is the bottleneck, by far.** For every eager workload but the RNNs, Guest-side time is
  82-97 % of the loss when reading every 20 steps: reFLOP's recording of each operation (20-73 % over all
  workloads) plus PyTorch's own work on the Guest (8-29 %). The RNNs are lower (28-36 %) because their worker
  kernels add a large share of their own. GPT eager spends 6.9 ms per step in `__torch_dispatch__` recording,
  2.3 ms building and hashing the graph, 0.4 ms in the flush, and 3.6 ms in PyTorch itself, against a native
  step of 5.6 ms. Under 0.7.1 that was 10.9, 3.0, 0.6 and 4.7 ms: the optimizer now takes PyTorch's foreach path
  (ADR-118), so there are fewer operations to record. The Guest's cost is still what GH#109 works on. The
  network and reflopd add little: the link stays full while the Guest records. (The eager Attention and GPT rows
  had one slow round on the network rung, so their network and reflopd buckets are within noise.)
- **Captured: the network, and the GPU kernels where they are slower.** With capture the Guest's share falls to
  a few percent. What is left is one round trip per read (0.25-0.48 ms per step, the largest part of the loss for every
  workload but the RNNs and U-Net) and the worker's GPU work when its kernels are slower than native PyTorch's.
- **The worker's own CPU time is now hidden behind the GPU.** Under 0.7.1, captured MLP, CNN, LoRA and ResNet-18
  paid 0.04-0.48 ms per step for validation and checks (22-61 % of their captured loss). Now every captured
  workload but the autoencoder pays nothing for validation, the executor or decoding: ADR-117's generated I11
  checks and batched graph copies cut reFLOP's own worker CPU per step by up to half (MLP 0.11 to 0.06 ms,
  ResNet-18 2.00 to 1.34, attention 0.69 to 0.34), and all of it now runs while the GPU is still busy. The I11
  walk over a ResNet-18 request went from 0.69 to 0.10 ms. The autoencoder still pays 0.08 ms (27 % of its
  loss): in this run its instrumented session did not keep the CUDA graph, so the worker ran each operation
  itself, and its CPU time was not all hidden.
- **Captured attention kept 66 % instead of 44 %.** The worker's attention kernels now take as long as native
  PyTorch's (GPU busy 0.86 against 0.84 ms per step; 1.04 under 0.7.1) after ADR-122 removed copies and a
  forward kernel, and the worker replay is 0.99 ms instead of 1.71. Captured LoRA kept 95 % instead of 69 %: its
  loss is 0.03 ms, so its shares in the table are extreme.
- **LSTM, GRU and BiLSTM lose on the GPU, not in Python.** Their worker GPU busy time is 1.49-1.53 ms (LSTM,
  GRU) and 2.72 ms (BiLSTM) per step against 0.34-1.31 ms native: cuDNN's fused RNN kernel is banned (ADR-051),
  and reFLOP's sequence op runs the fused cell kernel per timestep instead. That is 70-79 % of their captured
  loss. The worker's Python overhead is entirely hidden behind those kernels.
- **Some steps run faster in the worker than natively** (the hatched bars). MLP and LoRA: the worker replays
  the step as a CUDA graph, which launches its kernels for less CPU time than eager PyTorch. The autoencoder is
  faster in the clean runs too; the worker's log shows each graph decision, and the same per-session trial
  that keeps or drops its graph makes captured attention bimodal in `../per-latency`. ResNet-18, faster than
  native under 0.7.1, is now 0.13 ms slower (GPU busy 3.56 against 3.64 ms native, but more CPU time calling
  each operation).
- **reflopd, TLS and the sandbox are small.** 0.00-0.04 ms per step for captured steps and up to 0.23 ms for
  eager ones (0.01-0.19 and up to 0.33 under 0.7.1), within noise for most workloads. reflopd's own CPU is
  0.05-0.5 ms per step (0.05-0.7 under 0.7.1).
- **Reading every step:** the network is 76-101 % of the loss for captured steps and 28-77 % for eager steps at
  5 ms. See `../per-latency` for the same at every RTT.
