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

Run 2026-12-18 on the Owner workstation (RTX 5070, Ryzen 9 9950X; client 0.9.0 from PyPI and reflopd 0.9.0 built
from `a9d7690`, runtime `cu132`, PyTorch 2.15.0), RTT 5 ms (measured 5.2 ms), batch 32, 11 workloads × 2 modes ×
2 read patterns, 5 timing rounds, no errors. The full tables (all nine buckets in ms and %, the five rungs, the
detail per category and the spread of every rung over rounds) are in [`data/2026-12-18/`](data/2026-12-18/);
`report.py` turns them into the tables below and the graphs in [`graphs/`](graphs/). Each run replaces the last
one here; earlier runs are in git history.

How to read the tables: each cell is the bucket's share of the loss (reFLOP ms − native ms), with its ms per
step in brackets. Shares can be negative (that layer is faster than native) or above 100 % (others are
negative). `~` marks a bucket smaller than two standard errors of the rung times that define it: treat it as
zero. "Worker: model run vs native" is the worker's PyTorch work (each op call, reFLOP's fused RNN and attention
ops, CUDA graph replays, waiting for the GPU) less native PyTorch's whole step.

### reflop.capture, loss read every 20 steps

| Workload | native ms | reFLOP ms | kept | loss ms | Worker: model run vs native | Worker: validation | Worker: executor, codec | Guest: PyTorch | Guest: reFLOP recording, send | reflopd + TLS + sandbox | Network (5 ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.23 | 0.39 | 58% | 0.16 ± 0.02 | -74% (-0.12) | 0% (+0.00) | 0% (+0.00) | 3% (+0.01) | 3% (+0.01) | ~1% (+0.00) | 167% (+0.27) |
| CNN | 0.47 | 0.75 | 62% | 0.28 ± 0.06 | ~-0% (-0.00) | 0% (+0.00) | 0% (+0.00) | ~2% (+0.01) | ~3% (+0.01) | ~-0% (-0.00) | 96% (+0.27) |
| ResNet-18 | 3.42 | 3.83 | 89% | 0.41 ± 0.02 | 26% (+0.11) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.01) | ~5% (+0.02) | ~5% (+0.02) | 63% (+0.26) |
| U-Net | 4.09 | 4.69 | 87% | 0.60 ± 0.01 | 50% (+0.30) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.01) | ~3% (+0.02) | ~1% (+0.01) | 45% (+0.27) |
| LSTM | 0.62 | 1.65 | 38% | 1.02 ± 0.01 | 69% (+0.71) | 0% (+0.00) | 0% (+0.00) | 3% (+0.03) | 4% (+0.04) | ~-1% (-0.01) | 25% (+0.26) |
| GRU | 0.46 | 1.67 | 28% | 1.21 ± 0.08 | 74% (+0.89) | 0% (+0.00) | 0% (+0.00) | 2% (+0.02) | 2% (+0.02) | ~-0% (-0.00) | 23% (+0.27) |
| BiLSTM | 1.24 | 2.66 | 47% | 1.42 ± 0.02 | 81% (+1.15) | 0% (+0.00) | 0% (+0.00) | ~-0% (-0.00) | ~-0% (-0.00) | ~-0% (-0.00) | 20% (+0.28) |
| Attention | 0.97 | 1.20 | 81% | 0.23 ± 0.05 | -25% (-0.06) | 0% (+0.00) | 0% (+0.00) | ~2% (+0.01) | ~5% (+0.01) | ~4% (+0.01) | 114% (+0.26) |
| GPT | 5.22 | 5.59 | 93% | 0.37 ± 0.02 | 22% (+0.08) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.00) | ~2% (+0.01) | 8% (+0.03) | 67% (+0.25) |
| LoRA MLP | 0.43 | 0.50 | 85% | 0.07 ± 0.04 | -280% (-0.21) | 0% (+0.00) | 0% (+0.00) | ~6% (+0.00) | 9% (+0.01) | ~12% (+0.01) | 354% (+0.26) |
| Autoencoder | 0.34 | 0.51 | 66% | 0.18 ± 0.05 | -58% (-0.10) | 0% (+0.00) | 0% (+0.00) | 4% (+0.01) | 4% (+0.01) | ~1% (+0.00) | 149% (+0.26) |

### eager, loss read every 20 steps

| Workload | native ms | reFLOP ms | kept | loss ms | Worker: model run vs native | Worker: validation | Worker: executor, codec | Guest: PyTorch | Guest: reFLOP recording, send | reflopd + TLS + sandbox | Network (5 ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.23 | 1.99 | 11% | 1.76 ± 0.07 | -7% (-0.12) | 0% (+0.00) | 0% (+0.00) | 30% (+0.53) | 61% (+1.08) | ~-2% (-0.03) | 17% (+0.31) |
| CNN | 0.47 | 3.30 | 14% | 2.84 ± 0.07 | ~-0% (-0.01) | 0% (+0.00) | 0% (+0.00) | 28% (+0.79) | 61% (+1.74) | ~2% (+0.07) | 9% (+0.24) |
| ResNet-18 | 3.42 | 12.55 | 27% | 9.13 ± 0.23 | 1% (+0.11) | 0% (+0.00) | 0% (+0.00) | 24% (+2.17) | 70% (+6.43) | ~1% (+0.05) | 4% (+0.36) |
| U-Net | 4.09 | 9.66 | 42% | 5.57 ± 0.14 | ~5% (+0.31) | 0% (+0.00) | 0% (+0.00) | 21% (+1.15) | 68% (+3.81) | ~5% (+0.26) | ~1% (+0.05) |
| LSTM | 0.62 | 2.41 | 26% | 1.79 ± 0.05 | 40% (+0.71) | 0% (+0.00) | 0% (+0.00) | ~18% (+0.32) | ~28% (+0.49) | ~4% (+0.08) | 10% (+0.19) |
| GRU | 0.46 | 2.35 | 20% | 1.89 ± 0.10 | 47% (+0.89) | 0% (+0.00) | 0% (+0.00) | 15% (+0.29) | 24% (+0.45) | ~3% (+0.06) | 10% (+0.19) |
| BiLSTM | 1.24 | 3.56 | 35% | 2.31 ± 0.06 | 49% (+1.14) | 0% (+0.00) | 0% (+0.00) | 14% (+0.33) | 24% (+0.56) | ~0% (+0.00) | 12% (+0.28) |
| Attention | 0.97 | 7.89 | 12% | 6.93 ± 0.11 | -1% (-0.05) | 0% (+0.00) | 0% (+0.00) | 26% (+1.80) | 72% (+5.02) | -3% (-0.23) | 6% (+0.39) |
| GPT | 5.22 | 13.46 | 39% | 8.23 ± 0.19 | 1% (+0.09) | 0% (+0.00) | 0% (+0.00) | 25% (+2.06) | 68% (+5.58) | 4% (+0.32) | ~2% (+0.18) |
| LoRA MLP | 0.43 | 3.26 | 13% | 2.83 ± 0.11 | -7% (-0.21) | 0% (+0.00) | 0% (+0.00) | 29% (+0.83) | 67% (+1.90) | ~-1% (-0.02) | 12% (+0.34) |
| Autoencoder | 0.34 | 1.98 | 17% | 1.65 ± 0.09 | -6% (-0.10) | 0% (+0.00) | 0% (+0.00) | 30% (+0.49) | 59% (+0.97) | 5% (+0.08) | 13% (+0.22) |

### Loss read after every step

reflop.capture:

| Workload | native ms | reFLOP ms | kept | loss ms | Worker: model run vs native | Worker: validation | Worker: executor, codec | Guest: PyTorch | Guest: reFLOP recording, send | reflopd + TLS + sandbox | Network (5 ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.22 | 5.68 | 4% | 5.46 ± 0.05 | -1% (-0.06) | 0% (+0.01) | 0% (+0.01) | ~1% (+0.04) | 1% (+0.06) | ~1% (+0.07) | 98% (+5.34) |
| CNN | 0.53 | 6.30 | 8% | 5.78 ± 0.05 | 3% (+0.15) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.04) | ~1% (+0.08) | ~2% (+0.09) | 94% (+5.41) |
| ResNet-18 | 3.64 | 10.50 | 35% | 6.86 ± 0.04 | 14% (+0.97) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.07) | ~4% (+0.24) | ~3% (+0.18) | 79% (+5.40) |
| U-Net | 4.14 | 10.62 | 39% | 6.48 ± 0.07 | 13% (+0.85) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.04) | ~2% (+0.12) | ~4% (+0.23) | 81% (+5.24) |
| LSTM | 0.69 | 7.08 | 10% | 6.39 ± 0.04 | 12% (+0.77) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.06) | 2% (+0.10) | 1% (+0.07) | 84% (+5.40) |
| GRU | 0.50 | 7.07 | 7% | 6.57 ± 0.10 | 15% (+0.98) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.05) | 1% (+0.09) | ~1% (+0.07) | 82% (+5.37) |
| BiLSTM | 1.32 | 8.14 | 16% | 6.82 ± 0.04 | 19% (+1.29) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.05) | 1% (+0.09) | 2% (+0.11) | 78% (+5.28) |
| Attention | 1.01 | 6.74 | 15% | 5.73 ± 0.05 | 2% (+0.11) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.05) | 2% (+0.11) | 2% (+0.11) | 94% (+5.36) |
| GPT | 5.32 | 11.48 | 46% | 6.16 ± 0.06 | 10% (+0.60) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.05) | 2% (+0.14) | 2% (+0.13) | 85% (+5.24) |
| LoRA MLP | 0.45 | 5.83 | 8% | 5.38 ± 0.06 | -3% (-0.14) | 0% (+0.00) | 0% (+0.00) | 1% (+0.03) | 1% (+0.06) | 1% (+0.06) | 100% (+5.36) |
| Autoencoder | 0.36 | 5.80 | 6% | 5.44 ± 0.06 | -1% (-0.07) | 0% (+0.00) | 0% (+0.00) | 1% (+0.04) | 1% (+0.06) | 2% (+0.09) | 98% (+5.32) |

eager:

| Workload | native ms | reFLOP ms | kept | loss ms | Worker: model run vs native | Worker: validation | Worker: executor, codec | Guest: PyTorch | Guest: reFLOP recording, send | reflopd + TLS + sandbox | Network (5 ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.22 | 7.33 | 3% | 7.11 ± 0.11 | -1% (-0.06) | 0% (+0.01) | 0% (+0.01) | 8% (+0.56) | 17% (+1.18) | ~1% (+0.05) | 76% (+5.37) |
| CNN | 0.53 | 9.27 | 6% | 8.75 ± 0.09 | 2% (+0.16) | 0% (+0.00) | 0% (+0.00) | 10% (+0.90) | 24% (+2.07) | ~2% (+0.14) | 63% (+5.48) |
| ResNet-18 | 3.64 | 21.97 | 17% | 18.34 ± 1.01 | 6% (+1.03) | 0% (+0.00) | 0% (+0.00) | 17% (+3.05) | 48% (+8.88) | ~1% (+0.23) | 28% (+5.16) |
| U-Net | 4.14 | 19.63 | 21% | 15.49 ± 0.18 | 5% (+0.83) | 0% (+0.00) | 0% (+0.00) | 13% (+2.07) | 48% (+7.38) | ~-0% (-0.02) | 34% (+5.23) |
| LSTM | 0.69 | 9.22 | 7% | 8.53 ± 0.06 | 9% (+0.77) | 0% (+0.00) | 0% (+0.00) | ~11% (+0.91) | ~16% (+1.35) | ~0% (+0.01) | 64% (+5.49) |
| GRU | 0.50 | 9.17 | 5% | 8.67 ± 0.20 | 11% (+1.00) | 0% (+0.00) | 0% (+0.00) | 9% (+0.82) | 15% (+1.33) | 1% (+0.08) | 63% (+5.45) |
| BiLSTM | 1.32 | 11.32 | 12% | 10.01 ± 0.15 | 13% (+1.29) | 0% (+0.00) | 0% (+0.00) | 13% (+1.26) | 21% (+2.06) | ~-0% (-0.02) | 54% (+5.42) |
| Attention | 1.01 | 14.30 | 7% | 13.29 ± 0.09 | 1% (+0.13) | 0% (+0.00) | 0% (+0.00) | 17% (+2.30) | 42% (+5.57) | ~-1% (-0.10) | 41% (+5.38) |
| GPT | 5.32 | 24.05 | 22% | 18.73 ± 0.10 | 3% (+0.59) | 0% (+0.00) | 0% (+0.00) | 18% (+3.42) | 50% (+9.43) | ~1% (+0.19) | 27% (+5.10) |
| LoRA MLP | 0.45 | 8.91 | 5% | 8.46 ± 0.15 | -2% (-0.13) | 0% (+0.00) | 0% (+0.00) | 10% (+0.88) | 24% (+2.03) | 2% (+0.14) | 65% (+5.54) |
| Autoencoder | 0.36 | 7.51 | 5% | 7.15 ± 0.10 | -1% (-0.07) | 0% (+0.00) | 0% (+0.00) | 8% (+0.56) | 16% (+1.13) | 2% (+0.14) | 75% (+5.38) |

### Detail: worker and Guest time per step (loss read every 20 steps)

reflop.capture:

| Workload | GPU busy native / worker ms | worker CPU ms | of it PyTorch calls | of it reFLOP's own | hidden behind the GPU | Guest's own CPU ms | CPU ms per step, loopback: reflopd / worker / Guest |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.08 / 0.09 | 0.09 | 0.03 | 0.06 | 0.06 | 0.07 | 0.04 / 0.11 / 0.10 |
| CNN | 0.35 / 0.43 | 0.39 | 0.19 | 0.20 | 0.20 | 0.10 | 0.07 / 0.43 / 0.12 |
| ResNet-18 | 3.39 / 3.40 | 3.04 | 1.71 | 1.34 | 1.34 | 0.22 | 0.26 / 3.12 / 0.30 |
| U-Net | 4.08 / 4.35 | 3.44 | 2.67 | 0.77 | 0.77 | 0.17 | 0.16 / 3.48 / 0.20 |
| LSTM | 0.59 / 1.38 | 0.15 | 0.05 | 0.09 | 0.09 | 0.10 | 0.07 / 0.17 / 0.12 |
| GRU | 0.33 / 1.48 | 0.15 | 0.06 | 0.09 | 0.09 | 0.10 | 0.05 / 0.17 / 0.12 |
| BiLSTM | 1.22 / 2.60 | 0.22 | 0.09 | 0.14 | 0.14 | 0.11 | 0.07 / 0.24 / 0.14 |
| Attention | 0.84 / 0.86 | 0.52 | 0.18 | 0.34 | 0.34 | 0.11 | 0.12 / 0.63 / 0.15 |
| GPT | 5.11 / 5.16 | 4.08 | 2.56 | 1.53 | 1.53 | 0.15 | 0.20 / 4.40 / 0.21 |
| LoRA MLP | 0.21 / 0.21 | 0.13 | 0.04 | 0.08 | 0.08 | 0.09 | 0.06 / 0.17 / 0.12 |
| Autoencoder | 0.22 / 0.22 | 0.09 | 0.04 | 0.06 | 0.06 | 0.08 | 0.05 / 0.12 / 0.10 |

eager:

| Workload | GPU busy native / worker ms | worker CPU ms | of it PyTorch calls | of it reFLOP's own | hidden behind the GPU | Guest's own CPU ms | CPU ms per step, loopback: reflopd / worker / Guest |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.08 / 0.09 | 0.09 | 0.03 | 0.06 | 0.06 | 1.65 | 0.10 / 0.17 / 1.74 |
| CNN | 0.35 / 0.43 | 0.40 | 0.19 | 0.21 | 0.21 | 3.19 | 0.12 / 0.59 / 3.09 |
| ResNet-18 | 3.39 / 3.42 | 3.06 | 1.72 | 1.34 | 1.34 | 12.97 | 0.36 / 3.24 / 12.89 |
| U-Net | 4.08 / 4.35 | 3.44 | 2.63 | 0.81 | 0.81 | 9.59 | 0.26 / 2.12 / 10.23 |
| LSTM | 0.59 / 1.39 | 0.15 | 0.05 | 0.09 | 0.09 | 2.12 | 0.10 / 0.26 / 2.18 |
| GRU | 0.33 / 1.44 | 0.16 | 0.06 | 0.10 | 0.10 | 2.08 | 0.10 / 0.24 / 2.10 |
| BiLSTM | 1.22 / 2.59 | 0.22 | 0.09 | 0.14 | 0.14 | 3.15 | 0.13 / 0.34 / 3.18 |
| Attention | 0.84 / 0.86 | 0.37 | 0.13 | 0.24 | 0.24 | 8.76 | 0.19 / 0.60 / 7.54 |
| GPT | 5.11 / 5.16 | 4.09 | 2.55 | 1.54 | 1.54 | 14.32 | 0.28 / 2.39 / 13.83 |
| LoRA MLP | 0.21 / 0.21 | 0.14 | 0.05 | 0.09 | 0.09 | 2.94 | 0.10 / 0.26 / 2.97 |
| Autoencoder | 0.22 / 0.23 | 0.11 | 0.04 | 0.07 | 0.07 | 1.71 | 0.09 / 0.19 / 1.76 |

GPU busy is the union of kernel and copy time in a torch.profiler trace (native.py `--profile`, replay.py
`--profile`). Worker CPU is the instrumented replay's time per step less the hooks' cost, without the wait for
the GPU at the read. "Hidden behind the GPU" is the part of reFLOP's own worker CPU time that costs nothing,
because it ran while the GPU was still busy with earlier kernels.

### What the numbers say

Comparisons are with the 0.8.2 run of 2026-12-13 (same machine and settings). Native PyTorch was mostly faster in
this run (GPT 5.54 → 5.22 ms, GRU 0.57 → 0.46; the autoencoder 6 % slower), for reasons not known (see
`../per-latency`, "Against 0.8.2"), so compare the loss in ms.

- **Eager: the Guest is the bottleneck, by far.** For every eager workload but the RNNs, Guest-side time is
  89-98 % of the loss when reading every 20 steps: reFLOP's recording of each operation (24-72 % over all
  workloads) plus PyTorch's own work on the Guest (14-30 %). The RNNs are lower (38-46 %) because their worker
  kernels add a large share of their own. GPT eager spends 7.7 ms per step in `__torch_dispatch__` recording,
  2.3 ms building and hashing the graph, 0.5 ms in the flush, and 3.9 ms in PyTorch itself, against a native
  step of 5.2 ms (0.8.2: 7.2, 2.3, 0.4 and 3.6 ms). The network and reflopd add little: the link stays full while
  the Guest records.
- **The eager Guest may cost a few percent more than in 0.8.2.** The direct rung (Guest and worker, no reflopd,
  no hooks) is 0-6 % slower on every eager workload but U-Net (median +3 %; GPT 12.82 → 12.95 ms, MLP 1.62 → 1.72,
  GRU 1.98 → 2.10), though native ran faster. The hooked Guest's own CPU moved by −24 to +10 % depending on the
  workload (attention recording 3.95 → 4.83 ms, U-Net 6.12 → 5.56). These moves are close to the noise between
  runs. A shuffled A/B of the two clients (`../client-ab`) settles it: 0.9.0's eager client is about 1-6 %
  slower on short steps (+1.9 % over all workloads), with the cost in the Guest.
- **Captured: the network, and the GPU kernels where they are slower.** With capture the Guest's share falls to
  a few percent. What is left is one round trip per read (0.25-0.28 ms per step, the largest part of the loss for
  every workload but the RNNs and U-Net) and the worker's GPU work when its kernels are slower than native
  PyTorch's. The captured loss in ms is the same as under 0.8.2 for GPT (0.36 → 0.37), ResNet-18 (0.41 → 0.41),
  U-Net (0.60 → 0.60), LSTM, GRU and BiLSTM.
- **The worker's own CPU time stays hidden behind the GPU.** Every captured workload pays nothing for validation,
  the executor or decoding, the CNN included this time (0.25 ms under 0.8.2, when its instrumented session did not
  keep the CUDA graph).
- **Captured attention kept 81 % (0.8.2: 77 %).** The worker's attention kernels take as long as native PyTorch's
  (GPU busy 0.86 against 0.84 ms per step), and its loss is 0.23 ± 0.05 ms, the round trip less a worker step
  0.06 ms faster than native. Captured LoRA kept 85 % (0.8.2: 97 %): its loss is 0.07 ± 0.04 ms, the round trip
  less a worker step 0.21 ms faster than native, so its shares in the table are extreme.
- **LSTM, GRU and BiLSTM lose on the GPU, not in Python.** Their worker GPU busy time is 1.38-1.48 ms (LSTM,
  GRU) and 2.60 ms (BiLSTM) per step against 0.33-1.22 ms native: cuDNN's fused RNN kernel is banned (ADR-051),
  and reFLOP's sequence op runs the fused cell kernel per timestep instead. That is 69-81 % of their captured
  loss. The worker's Python overhead is entirely hidden behind those kernels.
- **Some steps run faster in the worker than natively** (the hatched bars). MLP, LoRA, the autoencoder and
  attention: the worker replays the step as a CUDA graph, which launches its kernels for less CPU time than eager
  PyTorch. ResNet-18 is 0.11 ms slower than native (0.8.2: 0.11), with the same GPU busy time (3.40 ms) but more
  CPU time calling each operation.
- **reflopd, TLS and the sandbox are small.** −0.01 to +0.03 ms per step for captured steps and up to 0.32 ms for
  eager ones (GPT; 0.8.2: −0.02 to +0.03 and up to 0.13), within noise for most workloads. reflopd's own CPU is
  0.04-0.36 ms per step (0.8.2: 0.04-0.39).
- **Reading every step:** the network is 78-100 % of the loss for captured steps and 27-76 % for eager steps at
  5 ms. See `../per-latency` for the same at every RTT.
