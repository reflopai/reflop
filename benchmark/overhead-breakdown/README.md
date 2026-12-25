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

Run 2026-12-25 on the Owner workstation (RTX 5070, Ryzen 9 9950X; reFLOP 0.9.8, client and reflopd built from
`f680f68`, `main` just before the release; runtime `cu132`, PyTorch 2.15.0), RTT 5 ms (measured 5.3-5.7 ms), batch
32, 11 workloads × 2 modes × 2 read patterns, 5 timing rounds, no errors. The full tables (all nine buckets in ms
and %, the five rungs, the detail per category and the spread of every rung over rounds) are in
[`data/2026-12-25/`](data/2026-12-25/); `report.py` turns them into the tables below and the graphs in
[`graphs/`](graphs/). Each run replaces the last one here; earlier runs are in git history.

How to read the tables: each cell is the bucket's share of the loss (reFLOP ms − native ms), with its ms per
step in brackets. Shares can be negative (that layer is faster than native) or above 100 % (others are
negative). `~` marks a bucket smaller than two standard errors of the rung times that define it: treat it as
zero. "Worker: model run vs native" is the worker's PyTorch work (each op call, reFLOP's fused RNN and attention
ops, CUDA graph replays, waiting for the GPU) less native PyTorch's whole step.

### reflop.capture, loss read every 20 steps

| Workload | native ms | reFLOP ms | kept | loss ms | Worker: model run vs native | Worker: validation | Worker: executor, codec | Guest: PyTorch | Guest: reFLOP recording, send | reflopd + TLS + sandbox | Network (5 ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.18 | 0.39 | 46% | 0.21 ± 0.02 | -37% (-0.08) | 1% (+0.00) | 1% (+0.00) | ~1% (+0.00) | ~1% (+0.00) | ~1% (+0.00) | 132% (+0.28) |
| CNN | 0.45 | 0.73 | 61% | 0.28 ± 0.01 | 76% (+0.22) | 0% (+0.00) | 0% (+0.00) | ~-28% (-0.08) | -45% (-0.13) | ~0% (+0.00) | 97% (+0.27) |
| ResNet-18 | 3.36 | 3.74 | 90% | 0.38 ± 0.03 | 42% (+0.16) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.00) | ~3% (+0.01) | ~-2% (-0.01) | 57% (+0.22) |
| U-Net | 4.03 | 4.61 | 87% | 0.59 ± 0.03 | 52% (+0.31) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.01) | ~2% (+0.01) | ~1% (+0.01) | 44% (+0.26) |
| LSTM | 0.61 | 1.66 | 37% | 1.05 ± 0.02 | 70% (+0.74) | 0% (+0.00) | 0% (+0.00) | 3% (+0.03) | 4% (+0.04) | -3% (-0.03) | 26% (+0.27) |
| GRU | 0.44 | 1.66 | 27% | 1.22 ± 0.01 | 75% (+0.92) | 0% (+0.00) | 0% (+0.00) | 2% (+0.02) | 2% (+0.03) | ~-0% (-0.01) | 22% (+0.27) |
| BiLSTM | 1.21 | 2.63 | 46% | 1.41 ± 0.01 | 81% (+1.15) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.01) | 1% (+0.01) | -1% (-0.01) | 18% (+0.26) |
| Attention | 0.87 | 1.16 | 75% | 0.29 ± 0.00 | 17% (+0.05) | 0% (+0.00) | 0% (+0.00) | ~-2% (-0.01) | ~-4% (-0.01) | ~-1% (-0.00) | 90% (+0.26) |
| GPT | 5.10 | 5.52 | 92% | 0.42 ± 0.03 | 26% (+0.11) | 0% (+0.00) | 0% (+0.00) | ~3% (+0.01) | 7% (+0.03) | ~5% (+0.02) | 59% (+0.25) |
| LoRA MLP | 0.42 | 0.49 | 84% | 0.08 ± 0.04 | -253% (-0.20) | 0% (+0.00) | 0% (+0.00) | ~6% (+0.00) | ~10% (+0.01) | ~-1% (-0.00) | 338% (+0.26) |
| Autoencoder | 0.26 | 0.51 | 51% | 0.25 ± 0.04 | ~-9% (-0.02) | 0% (+0.00) | 0% (+0.00) | 2% (+0.01) | 2% (+0.01) | ~0% (+0.00) | 104% (+0.26) |

### eager, loss read every 20 steps

| Workload | native ms | reFLOP ms | kept | loss ms | Worker: model run vs native | Worker: validation | Worker: executor, codec | Guest: PyTorch | Guest: reFLOP recording, send | reflopd + TLS + sandbox | Network (5 ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.18 | 1.94 | 9% | 1.76 ± 0.09 | -4% (-0.08) | 0% (+0.00) | 0% (+0.00) | 28% (+0.50) | 60% (+1.06) | ~-1% (-0.02) | 17% (+0.29) |
| CNN | 0.45 | 3.15 | 14% | 2.70 ± 0.03 | ~-0% (-0.00) | 0% (+0.00) | 0% (+0.00) | 26% (+0.72) | 62% (+1.67) | 2% (+0.06) | 10% (+0.26) |
| ResNet-18 | 3.36 | 12.17 | 28% | 8.81 ± 0.83 | 2% (+0.16) | 0% (+0.00) | 0% (+0.00) | 23% (+1.99) | 70% (+6.16) | ~1% (+0.09) | ~5% (+0.40) |
| U-Net | 4.03 | 9.43 | 43% | 5.40 ± 0.19 | 6% (+0.30) | 0% (+0.00) | 0% (+0.00) | 20% (+1.06) | 71% (+3.81) | ~1% (+0.05) | ~3% (+0.19) |
| LSTM | 0.61 | 2.32 | 26% | 1.71 ± 0.05 | 42% (+0.72) | 0% (+0.00) | 0% (+0.00) | 15% (+0.25) | 24% (+0.41) | ~3% (+0.04) | 17% (+0.29) |
| GRU | 0.44 | 2.27 | 19% | 1.82 ± 0.05 | 51% (+0.93) | 0% (+0.00) | 0% (+0.00) | 11% (+0.21) | 19% (+0.35) | ~2% (+0.04) | 16% (+0.30) |
| BiLSTM | 1.21 | 3.32 | 37% | 2.11 ± 0.07 | 55% (+1.17) | 0% (+0.00) | 0% (+0.00) | 10% (+0.21) | 18% (+0.39) | ~2% (+0.04) | 15% (+0.31) |
| Attention | 0.87 | 7.49 | 12% | 6.61 ± 0.12 | 1% (+0.04) | 0% (+0.00) | 0% (+0.00) | 26% (+1.70) | 73% (+4.83) | ~-0% (-0.01) | ~1% (+0.05) |
| GPT | 5.10 | 12.75 | 40% | 7.65 ± 0.28 | 2% (+0.14) | 0% (+0.00) | 0% (+0.00) | 26% (+1.96) | 73% (+5.55) | ~1% (+0.08) | ~-1% (-0.08) |
| LoRA MLP | 0.42 | 3.06 | 14% | 2.65 ± 0.09 | -7% (-0.19) | 0% (+0.00) | 0% (+0.00) | 28% (+0.75) | 67% (+1.76) | ~4% (+0.10) | 8% (+0.22) |
| Autoencoder | 0.26 | 1.85 | 14% | 1.59 ± 0.06 | ~-1% (-0.02) | 0% (+0.00) | 0% (+0.00) | 27% (+0.42) | 55% (+0.87) | 4% (+0.07) | 16% (+0.25) |

### Loss read after every step

reflop.capture:

| Workload | native ms | reFLOP ms | kept | loss ms | Worker: model run vs native | Worker: validation | Worker: executor, codec | Guest: PyTorch | Guest: reFLOP recording, send | reflopd + TLS + sandbox | Network (5 ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.20 | 5.70 | 4% | 5.50 ± 0.04 | -1% (-0.04) | 0% (+0.01) | 0% (+0.01) | ~1% (+0.03) | 1% (+0.05) | ~1% (+0.04) | 98% (+5.40) |
| CNN | 0.50 | 6.30 | 8% | 5.80 ± 0.06 | 4% (+0.22) | 0% (+0.00) | 0% (+0.00) | ~0% (+0.01) | ~0% (+0.03) | 1% (+0.05) | 95% (+5.48) |
| ResNet-18 | 3.56 | 10.32 | 34% | 6.76 ± 0.15 | 17% (+1.12) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.05) | 3% (+0.20) | 1% (+0.08) | 79% (+5.31) |
| U-Net | 4.08 | 10.75 | 38% | 6.67 ± 0.20 | 17% (+1.16) | 0% (+0.00) | 0% (+0.00) | ~-0% (-0.02) | ~-1% (-0.07) | ~1% (+0.04) | 83% (+5.56) |
| LSTM | 0.67 | 6.95 | 10% | 6.28 ± 0.04 | 13% (+0.79) | 0% (+0.00) | 0% (+0.00) | 1% (+0.08) | 2% (+0.14) | -1% (-0.08) | 85% (+5.35) |
| GRU | 0.46 | 6.98 | 7% | 6.53 ± 0.03 | 16% (+1.05) | 0% (+0.00) | 0% (+0.00) | 1% (+0.06) | 2% (+0.10) | ~-1% (-0.05) | 82% (+5.37) |
| BiLSTM | 1.29 | 8.05 | 16% | 6.76 ± 0.04 | 20% (+1.38) | 0% (+0.00) | 0% (+0.00) | ~0% (+0.01) | ~0% (+0.02) | ~0% (+0.03) | 79% (+5.32) |
| Attention | 0.95 | 6.69 | 14% | 5.74 ± 0.03 | 3% (+0.18) | 0% (+0.00) | 0% (+0.00) | 1% (+0.03) | 1% (+0.08) | 1% (+0.08) | 93% (+5.37) |
| GPT | 5.19 | 11.73 | 44% | 6.54 ± 0.38 | 16% (+1.06) | 0% (+0.00) | 0% (+0.00) | ~0% (+0.01) | ~1% (+0.04) | ~-3% (-0.22) | 86% (+5.65) |
| LoRA MLP | 0.43 | 5.82 | 7% | 5.39 ± 0.07 | -2% (-0.13) | 0% (+0.00) | 0% (+0.00) | 1% (+0.03) | 1% (+0.06) | 1% (+0.07) | 99% (+5.35) |
| Autoencoder | 0.28 | 5.81 | 5% | 5.53 ± 0.06 | ~0% (+0.01) | 0% (+0.00) | 0% (+0.00) | 1% (+0.03) | 1% (+0.05) | ~1% (+0.04) | 98% (+5.40) |

eager:

| Workload | native ms | reFLOP ms | kept | loss ms | Worker: model run vs native | Worker: validation | Worker: executor, codec | Guest: PyTorch | Guest: reFLOP recording, send | reflopd + TLS + sandbox | Network (5 ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.20 | 7.45 | 3% | 7.25 ± 0.13 | -1% (-0.04) | 0% (+0.01) | 0% (+0.01) | 7% (+0.51) | 15% (+1.11) | 1% (+0.07) | 77% (+5.59) |
| CNN | 0.50 | 9.37 | 5% | 8.87 ± 0.14 | 2% (+0.17) | 0% (+0.00) | 0% (+0.00) | 10% (+0.88) | 24% (+2.09) | ~-1% (-0.05) | 65% (+5.78) |
| ResNet-18 | 3.56 | 21.18 | 17% | 17.62 ± 0.53 | 6% (+1.13) | 0% (+0.00) | 0% (+0.00) | 16% (+2.81) | 49% (+8.61) | ~0% (+0.06) | 28% (+5.02) |
| U-Net | 4.08 | 19.41 | 21% | 15.34 ± 0.42 | 8% (+1.19) | 0% (+0.00) | 0% (+0.00) | 12% (+1.85) | 46% (+6.99) | ~-1% (-0.08) | 35% (+5.39) |
| LSTM | 0.67 | 9.01 | 7% | 8.34 ± 0.12 | 10% (+0.82) | 0% (+0.00) | 0% (+0.00) | 9% (+0.76) | 15% (+1.28) | ~0% (+0.04) | 65% (+5.43) |
| GRU | 0.46 | 8.97 | 5% | 8.51 ± 0.11 | 12% (+1.03) | 0% (+0.00) | 0% (+0.00) | 8% (+0.72) | 15% (+1.30) | 1% (+0.08) | 63% (+5.38) |
| BiLSTM | 1.29 | 11.09 | 12% | 9.80 ± 0.11 | 14% (+1.37) | 0% (+0.00) | 0% (+0.00) | 12% (+1.18) | 21% (+2.03) | ~-2% (-0.16) | 55% (+5.38) |
| Attention | 0.95 | 14.33 | 7% | 13.38 ± 0.13 | 1% (+0.20) | 0% (+0.00) | 0% (+0.00) | 16% (+2.17) | 41% (+5.47) | ~-1% (-0.14) | 42% (+5.68) |
| GPT | 5.19 | 23.66 | 22% | 18.48 ± 0.37 | 6% (+1.16) | 0% (+0.00) | 0% (+0.00) | 19% (+3.57) | 51% (+9.47) | -6% (-1.08) | 29% (+5.35) |
| LoRA MLP | 0.43 | 8.84 | 5% | 8.41 ± 0.13 | -1% (-0.12) | 0% (+0.00) | 0% (+0.00) | 10% (+0.82) | 23% (+1.96) | 1% (+0.07) | 68% (+5.69) |
| Autoencoder | 0.28 | 7.46 | 4% | 7.18 ± 0.07 | ~0% (+0.02) | 0% (+0.00) | 0% (+0.00) | 7% (+0.51) | 15% (+1.08) | 2% (+0.11) | 76% (+5.46) |

### Detail: worker and Guest time per step (loss read every 20 steps)

reflop.capture:

| Workload | GPU busy native / worker ms | worker CPU ms | of it PyTorch calls | of it reFLOP's own | hidden behind the GPU | Guest's own CPU ms | CPU ms per step, loopback: reflopd / worker / Guest |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.08 / 0.09 | 0.10 | 0.03 | 0.07 | 0.06 | 0.07 | 0.02 / 0.12 / 0.08 |
| CNN | 0.35 / 0.43 | 0.40 | 0.19 | 0.21 | 0.21 | 0.09 | 0.03 / 0.42 / 0.11 |
| ResNet-18 | 3.33 / 3.37 | 3.02 | 1.64 | 1.38 | 1.38 | 0.23 | 0.06 / 3.06 / 0.27 |
| U-Net | 4.02 / 4.25 | 3.39 | 2.60 | 0.79 | 0.79 | 0.16 | 0.06 / 3.42 / 0.21 |
| LSTM | 0.59 / 1.35 | 0.16 | 0.05 | 0.10 | 0.10 | 0.10 | 0.04 / 0.19 / 0.12 |
| GRU | 0.33 / 1.43 | 0.16 | 0.06 | 0.10 | 0.10 | 0.09 | 0.04 / 0.19 / 0.13 |
| BiLSTM | 1.19 / 2.56 | 0.23 | 0.09 | 0.14 | 0.14 | 0.11 | 0.05 / 0.26 / 0.14 |
| Attention | 0.83 / 0.85 | 0.53 | 0.18 | 0.35 | 0.35 | 0.11 | 0.03 / 0.62 / 0.13 |
| GPT | 5.03 / 5.06 | 4.01 | 2.50 | 1.51 | 1.51 | 0.15 | 0.06 / 4.32 / 0.20 |
| LoRA MLP | 0.21 / 0.21 | 0.14 | 0.04 | 0.09 | 0.09 | 0.09 | 0.02 / 0.16 / 0.11 |
| Autoencoder | 0.22 / 0.22 | 0.11 | 0.04 | 0.07 | 0.07 | 0.07 | 0.02 / 0.14 / 0.10 |

eager:

| Workload | GPU busy native / worker ms | worker CPU ms | of it PyTorch calls | of it reFLOP's own | hidden behind the GPU | Guest's own CPU ms | CPU ms per step, loopback: reflopd / worker / Guest |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.08 / 0.10 | 0.10 | 0.03 | 0.07 | 0.06 | 1.70 | 0.06 / 0.18 / 1.70 |
| CNN | 0.35 / 0.43 | 0.41 | 0.19 | 0.22 | 0.22 | 2.88 | 0.08 / 0.58 / 2.94 |
| ResNet-18 | 3.33 / 3.37 | 3.01 | 1.65 | 1.37 | 1.37 | 12.28 | 0.12 / 3.14 / 12.24 |
| U-Net | 4.02 / 4.25 | 3.38 | 2.58 | 0.81 | 0.81 | 9.01 | 0.12 / 2.10 / 9.05 |
| LSTM | 0.59 / 1.36 | 0.16 | 0.05 | 0.11 | 0.11 | 2.07 | 0.09 / 0.25 / 2.03 |
| GRU | 0.33 / 1.46 | 0.16 | 0.06 | 0.11 | 0.11 | 1.95 | 0.05 / 0.25 / 1.94 |
| BiLSTM | 1.19 / 2.56 | 0.25 | 0.09 | 0.16 | 0.16 | 2.93 | 0.07 / 0.36 / 2.98 |
| Attention | 0.83 / 0.85 | 0.40 | 0.13 | 0.26 | 0.26 | 8.33 | 0.11 / 0.64 / 8.15 |
| GPT | 5.03 / 5.06 | 4.02 | 2.50 | 1.52 | 1.52 | 13.14 | 0.13 / 2.31 / 13.33 |
| LoRA MLP | 0.21 / 0.21 | 0.15 | 0.04 | 0.10 | 0.10 | 2.82 | 0.06 / 0.26 / 2.88 |
| Autoencoder | 0.22 / 0.22 | 0.11 | 0.04 | 0.07 | 0.07 | 1.66 | 0.06 / 0.16 / 1.63 |

GPU busy is the union of kernel and copy time in a torch.profiler trace (native.py `--profile`, replay.py
`--profile`). Worker CPU is the instrumented replay's time per step less the hooks' cost, without the wait for
the GPU at the read. "Hidden behind the GPU" is the part of reFLOP's own worker CPU time that costs nothing,
because it ran while the GPU was still busy with earlier kernels.

### What the numbers say

Comparisons are with the 0.9.0 run of 2026-12-18 (same machine and settings). Native PyTorch was about 2 % faster in
this run on the long steps and 2-24 % faster on the short ones (MLP 0.23 → 0.18 ms, autoencoder 0.34 → 0.26, attention
0.97 → 0.87), so compare the loss in ms, not the share kept.

- **Eager: the Guest is the bottleneck, by far.** For every eager workload but the RNNs, Guest-side time is
  81-99 % of the loss when reading every 20 steps: reFLOP's recording of each operation (18-73 % over all
  workloads) plus PyTorch's own work on the Guest (10-28 %). The RNNs are lower (28-38 %) because their worker
  kernels add a large share of their own. GPT eager spends 7.1 ms per step in `__torch_dispatch__` recording,
  2.2 ms building and hashing the graph, 0.4 ms in the flush, and 3.4 ms in PyTorch itself, against a native
  step of 5.1 ms (0.9.0: 7.7, 2.3, 0.5 and 3.9 ms). The network and reflopd add little: the link stays full while
  the Guest records.
- **Eager steps got a little faster than in 0.9.0.** The direct rung (Guest and worker, no reflopd, no hooks) is
  2-9 % faster on every eager workload (median 5 %; GPT 12.95 → 12.75 ms, attention 7.73 → 7.45, BiLSTM
  3.27 → 2.98). Two runs a week apart cannot separate the release from the machine. `../client-ab` ran the two
  clients side by side: 0.9.8's is about 2 % faster, and level with 0.8.2's.
- **Captured: the network, and the GPU kernels where they are slower.** With capture the Guest's share falls to
  a few percent. What is left is one round trip per read (0.22-0.28 ms per step, the largest part of the loss for
  every workload but the RNNs and U-Net) and the worker's GPU work when its kernels are slower than native
  PyTorch's. The captured loss in ms is the same as under 0.9.0 to within 0.07 ms for every workload (GPT
  0.37 → 0.42, ResNet-18 0.41 → 0.38, U-Net 0.60 → 0.59).
- **Ignore how the captured CNN's loss is split.** The worker-only rung took 0.66 ms in 4 of 5 rounds and 0.45 ms in
  the fifth, while the full path took 0.46 ms in every round. Most likely those rounds did not
  replay the CUDA graph, as the full path did; this was not measured. Its "model run" and Guest buckets (+0.22 and
  −0.21 ms) cancel out. Its loss, 0.28 ms, is the round trip.
- **The worker's own CPU time stays hidden behind the GPU.** Every captured workload pays nothing for validation,
  the executor or decoding.
- **Captured attention kept 75 % (0.9.0: 81 %)** because native was faster; its captured step is 1.16 ms (1.20).
  The worker's attention kernels take as long as native PyTorch's (GPU busy 0.85 against 0.83 ms per step).
  Captured LoRA kept 84 %: its loss is 0.08 ± 0.04 ms, the round trip less a worker step 0.20 ms faster than
  native, so its shares in the table are extreme.
- **LSTM, GRU and BiLSTM lose on the GPU, not in Python.** Their worker GPU busy time is 1.35-1.43 ms (LSTM,
  GRU) and 2.56 ms (BiLSTM) per step against 0.33-1.19 ms native: cuDNN's fused RNN kernel is banned (ADR-051),
  and reFLOP's sequence op runs the fused cell kernel per timestep instead. That is 70-81 % of their captured
  loss. The worker's Python overhead is entirely hidden behind those kernels.
- **Some steps run faster in the worker than natively** (the hatched bars). MLP and LoRA: the
  worker replays the step as a CUDA graph, which launches its kernels for less CPU time than eager PyTorch.
  The autoencoder is level, within noise. ResNet-18 is 0.16 ms slower than native (0.9.0: 0.11), with about the same GPU busy time (3.37 against 3.33 ms)
  but more CPU time calling each operation.
- **reflopd, TLS and the sandbox are small.** −0.03 to +0.02 ms per step for captured steps and −0.02 to +0.10 ms
  for eager ones, within noise for most workloads. reflopd's own CPU is 0.02-0.13 ms per step, against 0.04-0.36
  under 0.9.0. The likely reason is that it no longer decodes the worker's requests before forwarding them (ADR-181).
- **Reading every step:** the network is 79-99 % of the loss for captured steps and 28-77 % for eager steps at
  5 ms. See `../per-latency` for the same at every RTT.
