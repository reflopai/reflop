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

Run 2026-12-13 on the Owner workstation (RTX 5070, Ryzen 9 9950X; client 0.8.2 from PyPI and reflopd 0.8.2 built
from `a7e4379`, runtime `cu132`, PyTorch 2.15.0), RTT 5 ms (measured 5.2 ms), batch 32, 11 workloads × 2 modes ×
2 read patterns, 5 timing rounds, no errors. The full tables (all nine buckets in ms and %, the five rungs, the
detail per category and the spread of every rung over rounds) are in [`data/2026-12-13/`](data/2026-12-13/);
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
| MLP | 0.23 | 0.39 | 58% | 0.17 ± 0.07 | -72% (-0.12) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.00) | ~1% (+0.00) | ~2% (+0.00) | 167% (+0.28) |
| CNN | 0.52 | 0.77 | 68% | 0.25 ± 0.05 | ~-45% (-0.11) | 40% (+0.10) | 61% (+0.15) | ~-21% (-0.05) | ~-45% (-0.11) | ~-0% (-0.00) | 110% (+0.27) |
| ResNet-18 | 3.64 | 4.05 | 90% | 0.41 ± 0.03 | 28% (+0.11) | 0% (+0.00) | 0% (+0.00) | ~0% (+0.00) | ~3% (+0.01) | ~7% (+0.03) | 63% (+0.26) |
| U-Net | 4.36 | 4.96 | 88% | 0.60 ± 0.03 | 50% (+0.30) | 0% (+0.00) | 0% (+0.00) | ~2% (+0.01) | ~7% (+0.04) | ~-4% (-0.02) | 45% (+0.27) |
| LSTM | 0.66 | 1.70 | 39% | 1.04 ± 0.03 | 71% (+0.73) | 0% (+0.00) | 0% (+0.00) | 2% (+0.02) | 4% (+0.04) | ~-2% (-0.02) | 25% (+0.26) |
| GRU | 0.57 | 1.74 | 33% | 1.17 ± 0.06 | 75% (+0.88) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.01) | ~2% (+0.02) | ~-0% (-0.01) | 23% (+0.27) |
| BiLSTM | 1.33 | 2.78 | 48% | 1.45 ± 0.02 | 83% (+1.20) | 0% (+0.00) | 0% (+0.00) | ~-0% (-0.00) | ~-0% (-0.00) | ~1% (+0.02) | 16% (+0.24) |
| Attention | 0.96 | 1.26 | 77% | 0.29 ± 0.10 | ~10% (+0.03) | 0% (+0.00) | 0% (+0.00) | ~-1% (-0.00) | ~-2% (-0.01) | ~1% (+0.00) | 92% (+0.27) |
| GPT | 5.54 | 5.90 | 94% | 0.36 ± 0.07 | 25% (+0.09) | 0% (+0.00) | 0% (+0.00) | ~2% (+0.01) | ~6% (+0.02) | ~6% (+0.02) | 62% (+0.22) |
| LoRA MLP | 0.49 | 0.51 | 97% | 0.02 ± 0.16 | -1570% (-0.27) | 0% (+0.00) | 0% (+0.00) | ~29% (+0.00) | ~53% (+0.01) | 93% (+0.02) | 1496% (+0.25) |
| Autoencoder | 0.32 | 0.52 | 61% | 0.20 ± 0.07 | -35% (-0.07) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.00) | ~2% (+0.00) | ~-1% (-0.00) | 133% (+0.27) |

### eager, loss read every 20 steps

| Workload | native ms | reFLOP ms | kept | loss ms | Worker: model run vs native | Worker: validation | Worker: executor, codec | Guest: PyTorch | Guest: reFLOP recording, send | reflopd + TLS + sandbox | Network (5 ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.23 | 1.93 | 12% | 1.70 ± 0.05 | -7% (-0.12) | 0% (+0.00) | 0% (+0.00) | 28% (+0.48) | 61% (+1.03) | ~-2% (-0.03) | 20% (+0.34) |
| CNN | 0.52 | 3.25 | 16% | 2.73 ± 0.09 | ~-1% (-0.03) | 0% (+0.00) | 0% (+0.00) | 27% (+0.73) | 62% (+1.69) | ~2% (+0.06) | 10% (+0.27) |
| ResNet-18 | 3.64 | 12.33 | 29% | 8.70 ± 0.30 | 1% (+0.13) | 0% (+0.00) | 0% (+0.00) | 24% (+2.11) | 70% (+6.12) | ~1% (+0.10) | ~3% (+0.23) |
| U-Net | 4.36 | 9.71 | 45% | 5.35 ± 0.22 | 6% (+0.33) | 0% (+0.00) | 0% (+0.00) | 18% (+0.97) | 69% (+3.71) | ~1% (+0.05) | 5% (+0.28) |
| LSTM | 0.66 | 2.39 | 28% | 1.73 ± 0.07 | 44% (+0.76) | 0% (+0.00) | 0% (+0.00) | 15% (+0.26) | 25% (+0.42) | ~1% (+0.02) | 15% (+0.27) |
| GRU | 0.57 | 2.31 | 25% | 1.74 ± 0.07 | 51% (+0.88) | 0% (+0.00) | 0% (+0.00) | 11% (+0.20) | 19% (+0.33) | 5% (+0.08) | 14% (+0.24) |
| BiLSTM | 1.33 | 3.43 | 39% | 2.10 ± 0.04 | 58% (+1.21) | 0% (+0.00) | 0% (+0.00) | 8% (+0.18) | 20% (+0.42) | ~3% (+0.07) | 10% (+0.22) |
| Attention | 0.96 | 7.73 | 12% | 6.77 ± 0.06 | ~0% (+0.01) | 0% (+0.00) | 0% (+0.00) | 28% (+1.91) | 68% (+4.61) | ~1% (+0.06) | 3% (+0.18) |
| GPT | 5.54 | 13.63 | 41% | 8.09 ± 0.48 | 1% (+0.10) | 0% (+0.00) | 0% (+0.00) | 24% (+1.93) | 65% (+5.25) | ~2% (+0.13) | 8% (+0.68) |
| LoRA MLP | 0.49 | 3.17 | 16% | 2.67 ± 0.10 | -10% (-0.25) | 0% (+0.00) | 0% (+0.00) | 29% (+0.78) | 68% (+1.82) | ~5% (+0.12) | 8% (+0.20) |
| Autoencoder | 0.32 | 1.93 | 16% | 1.61 ± 0.07 | -4% (-0.07) | 0% (+0.00) | 0% (+0.00) | 28% (+0.45) | 58% (+0.94) | ~-2% (-0.02) | 19% (+0.31) |

### Loss read after every step

reflop.capture:

| Workload | native ms | reFLOP ms | kept | loss ms | Worker: model run vs native | Worker: validation | Worker: executor, codec | Guest: PyTorch | Guest: reFLOP recording, send | reflopd + TLS + sandbox | Network (5 ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.26 | 5.73 | 4% | 5.48 ± 0.10 | -2% (-0.09) | 0% (+0.01) | 0% (+0.00) | 0% (+0.03) | 1% (+0.06) | 1% (+0.06) | 99% (+5.41) |
| CNN | 0.54 | 6.24 | 9% | 5.70 ± 0.08 | -2% (-0.09) | 2% (+0.11) | 3% (+0.17) | ~0% (+0.02) | ~1% (+0.05) | ~1% (+0.06) | 94% (+5.37) |
| ResNet-18 | 3.77 | 10.78 | 35% | 7.01 ± 0.14 | 14% (+0.95) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.05) | 3% (+0.23) | 3% (+0.19) | 80% (+5.59) |
| U-Net | 4.36 | 10.76 | 40% | 6.40 ± 0.12 | 11% (+0.71) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.05) | 3% (+0.16) | 3% (+0.17) | 83% (+5.32) |
| LSTM | 0.72 | 7.07 | 10% | 6.35 ± 0.04 | 12% (+0.77) | 0% (+0.00) | 0% (+0.00) | 1% (+0.06) | 2% (+0.14) | ~0% (+0.03) | 84% (+5.35) |
| GRU | 0.60 | 7.08 | 8% | 6.48 ± 0.07 | 15% (+0.95) | 0% (+0.00) | 0% (+0.00) | 1% (+0.04) | 1% (+0.10) | ~1% (+0.05) | 82% (+5.33) |
| BiLSTM | 1.36 | 8.16 | 17% | 6.81 ± 0.07 | 20% (+1.34) | 0% (+0.00) | 0% (+0.00) | 0% (+0.03) | 1% (+0.07) | 1% (+0.10) | 77% (+5.27) |
| Attention | 1.04 | 6.78 | 15% | 5.73 ± 0.11 | 2% (+0.10) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.03) | 2% (+0.11) | 3% (+0.15) | 93% (+5.34) |
| GPT | 5.59 | 11.81 | 47% | 6.22 ± 0.17 | 8% (+0.52) | 0% (+0.00) | 0% (+0.00) | ~1% (+0.04) | 2% (+0.15) | 4% (+0.23) | 85% (+5.28) |
| LoRA MLP | 0.52 | 5.89 | 9% | 5.36 ± 0.18 | -4% (-0.20) | 0% (+0.00) | 0% (+0.00) | ~0% (+0.02) | ~1% (+0.06) | 2% (+0.10) | 100% (+5.38) |
| Autoencoder | 0.37 | 5.89 | 6% | 5.51 ± 0.11 | -1% (-0.06) | 0% (+0.00) | 0% (+0.00) | ~0% (+0.02) | 1% (+0.04) | 1% (+0.06) | 99% (+5.44) |

eager:

| Workload | native ms | reFLOP ms | kept | loss ms | Worker: model run vs native | Worker: validation | Worker: executor, codec | Guest: PyTorch | Guest: reFLOP recording, send | reflopd + TLS + sandbox | Network (5 ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.26 | 7.42 | 3% | 7.17 ± 0.05 | -1% (-0.08) | 0% (+0.01) | 0% (+0.00) | 7% (+0.52) | 16% (+1.14) | ~1% (+0.05) | 77% (+5.53) |
| CNN | 0.54 | 9.34 | 6% | 8.80 ± 0.22 | 2% (+0.15) | 0% (+0.00) | 0% (+0.00) | 10% (+0.92) | 25% (+2.18) | ~0% (+0.04) | 63% (+5.50) |
| ResNet-18 | 3.77 | 22.31 | 17% | 18.54 ± 0.26 | 5% (+0.90) | 0% (+0.00) | 0% (+0.00) | 17% (+3.18) | 49% (+9.00) | ~0% (+0.08) | 29% (+5.38) |
| U-Net | 4.36 | 19.87 | 22% | 15.51 ± 0.19 | 5% (+0.73) | 0% (+0.00) | 0% (+0.00) | 14% (+2.19) | 46% (+7.12) | ~0% (+0.04) | 35% (+5.44) |
| LSTM | 0.72 | 9.19 | 8% | 8.48 ± 0.15 | 9% (+0.79) | 0% (+0.00) | 0% (+0.00) | 10% (+0.84) | 16% (+1.36) | ~0% (+0.01) | 65% (+5.48) |
| GRU | 0.60 | 9.24 | 7% | 8.64 ± 0.15 | 11% (+0.96) | 0% (+0.00) | 0% (+0.00) | 9% (+0.78) | 15% (+1.29) | 1% (+0.07) | 64% (+5.55) |
| BiLSTM | 1.36 | 11.24 | 12% | 9.88 ± 0.09 | 14% (+1.36) | 0% (+0.00) | 0% (+0.00) | 12% (+1.21) | 20% (+2.02) | ~-1% (-0.05) | 54% (+5.34) |
| Attention | 1.04 | 14.37 | 7% | 13.33 ± 0.25 | 1% (+0.12) | 0% (+0.00) | 0% (+0.00) | 16% (+2.19) | 40% (+5.33) | ~2% (+0.25) | 41% (+5.43) |
| GPT | 5.59 | 24.26 | 23% | 18.68 ± 0.22 | 3% (+0.53) | 0% (+0.00) | 0% (+0.00) | 19% (+3.49) | 49% (+9.11) | 1% (+0.26) | 28% (+5.28) |
| LoRA MLP | 0.52 | 8.89 | 6% | 8.36 ± 0.14 | -2% (-0.19) | 0% (+0.00) | 0% (+0.00) | 10% (+0.86) | 24% (+2.04) | ~1% (+0.06) | 67% (+5.59) |
| Autoencoder | 0.37 | 7.68 | 5% | 7.31 ± 0.12 | -1% (-0.06) | 0% (+0.00) | 0% (+0.00) | 7% (+0.52) | 16% (+1.15) | ~0% (+0.00) | 78% (+5.68) |

### Detail: worker and Guest time per step (loss read every 20 steps)

reflop.capture:

| Workload | GPU busy native / worker ms | worker CPU ms | of it PyTorch calls | of it reFLOP's own | hidden behind the GPU | Guest's own CPU ms | CPU ms per step, loopback: reflopd / worker / Guest |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.08 / 0.10 | 0.09 | 0.03 | 0.06 | 0.06 | 0.05 | 0.04 / 0.11 / 0.08 |
| CNN | 0.36 / 0.44 | 0.69 | 0.39 | 0.31 | 0.06 | 0.08 | 0.07 / 0.43 / 0.12 |
| ResNet-18 | 3.62 / 3.62 | 3.23 | 1.91 | 1.32 | 1.32 | 0.21 | 0.26 / 3.31 / 0.26 |
| U-Net | 4.32 / 4.59 | 3.63 | 2.85 | 0.78 | 0.78 | 0.16 | 0.17 / 3.70 / 0.19 |
| LSTM | 0.59 / 1.54 | 0.15 | 0.06 | 0.09 | 0.09 | 0.08 | 0.05 / 0.16 / 0.10 |
| GRU | 0.34 / 1.52 | 0.15 | 0.06 | 0.09 | 0.09 | 0.08 | 0.06 / 0.17 / 0.10 |
| BiLSTM | 1.29 / 2.74 | 0.22 | 0.09 | 0.13 | 0.13 | 0.10 | 0.08 / 0.25 / 0.12 |
| Attention | 0.84 / 0.84 | 0.52 | 0.18 | 0.34 | 0.34 | 0.10 | 0.12 / 0.74 / 0.13 |
| GPT | 5.46 / 5.49 | 4.34 | 2.76 | 1.58 | 1.58 | 0.15 | 0.19 / 4.76 / 0.20 |
| LoRA MLP | 0.21 / 0.22 | 0.13 | 0.04 | 0.08 | 0.08 | 0.07 | 0.05 / 0.16 / 0.10 |
| Autoencoder | 0.22 / 0.24 | 0.10 | 0.04 | 0.06 | 0.06 | 0.07 | 0.04 / 0.12 / 0.09 |

eager:

| Workload | GPU busy native / worker ms | worker CPU ms | of it PyTorch calls | of it reFLOP's own | hidden behind the GPU | Guest's own CPU ms | CPU ms per step, loopback: reflopd / worker / Guest |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.08 / 0.10 | 0.09 | 0.03 | 0.06 | 0.06 | 1.62 | 0.08 / 0.20 / 1.65 |
| CNN | 0.36 / 0.44 | 0.41 | 0.19 | 0.21 | 0.21 | 2.92 | 0.12 / 0.59 / 2.99 |
| ResNet-18 | 3.62 / 3.59 | 3.23 | 1.92 | 1.31 | 1.31 | 12.67 | 0.39 / 3.27 / 12.72 |
| U-Net | 4.32 / 4.56 | 3.64 | 2.86 | 0.79 | 0.79 | 9.93 | 0.27 / 2.15 / 9.24 |
| LSTM | 0.59 / 1.50 | 0.15 | 0.05 | 0.10 | 0.10 | 1.99 | 0.11 / 0.26 / 2.09 |
| GRU | 0.34 / 1.47 | 0.16 | 0.06 | 0.10 | 0.10 | 1.99 | 0.10 / 0.24 / 1.99 |
| BiLSTM | 1.29 / 2.74 | 0.23 | 0.09 | 0.14 | 0.14 | 4.16 | 0.13 / 0.37 / 3.92 |
| Attention | 0.84 / 0.90 | 0.37 | 0.13 | 0.24 | 0.24 | 7.93 | 0.20 / 0.83 / 7.59 |
| GPT | 5.46 / 5.42 | 4.35 | 2.76 | 1.60 | 1.60 | 13.52 | 0.30 / 2.49 / 13.60 |
| LoRA MLP | 0.21 / 0.21 | 0.14 | 0.05 | 0.09 | 0.09 | 2.89 | 0.11 / 0.26 / 2.96 |
| Autoencoder | 0.22 / 0.24 | 0.10 | 0.04 | 0.07 | 0.07 | 1.72 | 0.08 / 0.19 / 1.67 |

GPU busy is the union of kernel and copy time in a torch.profiler trace (native.py `--profile`, replay.py
`--profile`). Worker CPU is the instrumented replay's time per step less the hooks' cost, without the wait for
the GPU at the read. "Hidden behind the GPU" is the part of reFLOP's own worker CPU time that costs nothing,
because it ran while the GPU was still busy with earlier kernels.

### What the numbers say

Comparisons are with the 0.8.0 run of 2026-12-11 (same machine and settings).

- **Eager: the Guest is the bottleneck, by far.** For every eager workload but the RNNs, Guest-side time is
  86-97 % of the loss when reading every 20 steps: reFLOP's recording of each operation (19-70 % over all
  workloads) plus PyTorch's own work on the Guest (8-29 %). The RNNs are lower (28-40 %) because their worker
  kernels add a large share of their own. GPT eager spends 7.2 ms per step in `__torch_dispatch__` recording,
  2.3 ms building and hashing the graph, 0.4 ms in the flush, and 3.6 ms in PyTorch itself, against a native
  step of 5.5 ms, the same as under 0.8.0 (6.9, 2.3, 0.4 and 3.6 ms). The Guest's cost is still what GH#109 works
  on. The network and reflopd add little: the link stays full while the Guest records.
- **Captured: the network, and the GPU kernels where they are slower.** With capture the Guest's share falls to
  a few percent. What is left is one round trip per read (0.22-0.28 ms per step, the largest part of the loss for
  every workload but the RNNs and U-Net) and the worker's GPU work when its kernels are slower than native
  PyTorch's.
- **The worker's own CPU time stays hidden behind the GPU.** Every captured workload but the CNN pays nothing for
  validation, the executor or decoding, the autoencoder included this time (0.08 ms under 0.8.0). The CNN pays
  0.25 ms (validation 0.10, executor and codec 0.15): in this run its instrumented session did not keep the CUDA
  graph, so the worker ran each operation itself (0.39 ms of PyTorch calls against none), and its CPU time was
  not all hidden. The per-session trial that keeps or drops a graph is the same one that dropped the
  autoencoder's graph under 0.8.0; the CNN's clean replay rounds show both outcomes (0.49 and 0.66 ms per step).
- **Captured attention kept 77 % (0.8.0: 66 %).** The worker's attention kernels take as long as native
  PyTorch's (GPU busy 0.84 against 0.84 ms per step), and its loss is 0.29 ± 0.10 ms, mostly the round trip.
  Captured LoRA kept 97 %: its loss is 0.02 ms, so its shares in the table are extreme.
- **LSTM, GRU and BiLSTM lose on the GPU, not in Python.** Their worker GPU busy time is 1.52-1.54 ms (LSTM,
  GRU) and 2.74 ms (BiLSTM) per step against 0.34-1.29 ms native: cuDNN's fused RNN kernel is banned (ADR-051),
  and reFLOP's sequence op runs the fused cell kernel per timestep instead. That is 71-83 % of their captured
  loss. The worker's Python overhead is entirely hidden behind those kernels.
- **Some steps run faster in the worker than natively** (the hatched bars). MLP, LoRA and the autoencoder: the
  worker replays the step as a CUDA graph, which launches its kernels for less CPU time than eager PyTorch.
  ResNet-18 is 0.11 ms slower than native (0.8.0: 0.13), with the same GPU busy time (3.62 ms) but more CPU time
  calling each operation.
- **reflopd, TLS and the sandbox are small.** −0.02 to +0.03 ms per step for captured steps and up to 0.13 ms for
  eager ones (0.8.0: 0.00-0.04 and up to 0.23), within noise for most workloads. reflopd's own CPU is
  0.04-0.39 ms per step (0.8.0: 0.05-0.43).
- **Reading every step:** the network is 77-100 % of the loss for captured steps and 28-78 % for eager steps at
  5 ms. See `../per-latency` for the same at every RTT.
