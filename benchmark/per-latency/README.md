# Throughput against round-trip time

How much of native PyTorch's training speed a Guest keeps when the GPU is 0, 5, 10, 20, … 100 ms away.

All of it runs on one machine: the Guest, a throwaway `reflopd` built from this checkout, and the native baseline
share the Owner's GPU, and a small proxy adds the round trip. Nothing else changes between the RTT points, so
the curves show what the network alone costs. [Results](#results) are at the bottom.

## Running it

```sh
make build                                                  # bin/reflopd from this checkout
./benchmark/setup.sh                                        # benchmark/.venv with this checkout's client
benchmark/.venv/bin/python benchmark/per-latency/run.py     # the full sweep, about 45 minutes
benchmark/.venv/bin/python benchmark/per-latency/run.py --quick                          # smoke test, ~3 min
benchmark/.venv/bin/python benchmark/per-latency/run.py --rtts 0,50 --workloads gpt --modes capture
```

`run.py` needs an installed reflopd runtime (`~/.local/share/reflop/runtime/`, from `reflopd up`). It starts its
own daemon on a free loopback port, with a throwaway home whose runtime is hard-linked from the installed one and
a throwaway client home paired with it. The Owner's live daemon and the default client home are never touched. It
refuses to start while another process uses the GPU (`--force` overrides). Set `LAB_SCRATCH` to choose where the
throwaway homes go (default: the system temp directory).

Output goes to `results/<time>/` (gitignored):

| File | What |
|---|---|
| `summary.md`, `summary.csv`, `summary.json` | retained % per workload, mode, read pattern and RTT, with the native and reFLOP ms/step, the measured RTT and CPU per step of the Guest, reflopd and the worker |
| `raw.jsonl` | every row of every child |
| `run.json` | settings, versions, GPU, load average at start and end |
| `logs.txt` | every child's command line and full output |

## Method

| File | Role |
|---|---|
| `run.py` | the sweep: native baseline, then every RTT, then the native baseline again |
| `guest.py` | the Guest: trains each workload on `reflop.device(0)` in a fresh session and prints JSON lines |
| `native.py` | the baseline: the same workloads and loop on the GPU with plain PyTorch |
| `loop.py` | the timed loop both of them use |
| `delay_proxy.py` | the TCP proxy that adds the round trip |
| `lab.py` | the throwaway daemon, the proxy, process CPU readings (shared with `../overhead-breakdown`) |

**Workloads.** The live suite's 11 models (`benchmark/live/workloads.py`): MLP, CNN, ResNet-18, U-Net, LSTM, GRU,
bidirectional LSTM, an attention classifier, GPT (4 layers, d=192, T=128), a LoRA MLP and a convolutional
autoencoder. Batch 32, SGD with momentum 0.9, inputs uploaded once (resident), as in the live suite's b01.

**Modes.** `eager` is the training step as written, followed by `reflop.step_boundary()`. `capture` wraps the
step in `reflop.capture`, so after the first steps the Guest sends one small execute per step and the worker can
replay it as a CUDA graph.

**Read patterns.** How often the training loop reads a value back (`loss.item()`) decides how many round trips
a step pays, so each case runs three ways:

| `--sync-every` | Loop | Round trips |
|---|---|---|
| 1 | logs the loss after every step | one per step |
| 20 | the live suite's b01 method | one per 20 steps |
| 100 | reads the loss rarely | one per 100 steps: the steady, pipelined rate |

Steps are otherwise sent without waiting, so between reads the Guest keeps the link full.

**Timing.** 5 warm-up steps ending with a read, then 5 windows of max(20, N) steps each ending with a read;
ms/step is the median window. The native baseline uses the same loop (`.item()` on the GPU loss), with reflopd's
default numerics (TF32 off for matmul, on for cuDNN) and the reflopd runtime's own Python and PyTorch, so both
sides run the same PyTorch build. It runs before and after the sweep; the baseline is the mean of the two.
Retained % = native ms/step ÷ reFLOP ms/step.

**Latency.** `delay_proxy.py` sits between the Guest and reflopd. Every chunk read from one side is written to the
other side RTT/2 later, in each direction, so requests in flight still overlap and only waits for an answer pay
the round trip. RTT 0 is the plain loopback with no proxy. Each case reports the round trip it measured (the median
of 20 Ping requests through client, proxy, reflopd and back); the proxy's own cost puts it 0.2-0.5 ms over the
target.

What the proxy does not model: bandwidth limits, packet loss, jitter, and TCP's behaviour on a long link (slow start
and the congestion window limit bulk transfers there; through the proxy each TCP leg is a loopback). With
resident inputs a step moves a few hundred bytes, so the round trip is the cost that matters; per-step uploads
would also feel bandwidth. `tc netem` would model more, but it needs root, and Ubuntu 24.04 does not allow the
unprivileged user namespace that would get around that.

**Isolation.** Every case opens a fresh session (a new worker), so one workload's programs and memory never carry
into the next. The GPU check runs once at the start; `run.py` prints a note when another process appears on the GPU
at an RTT point.

## Results

Run 2026-12-07 on the Owner workstation: RTX 5070 (driver 595.71.05), Ryzen 9 9950X, reflopd and client
0.7.1 at `a7d3942`, runtime `cu132` (PyTorch 2.15.0). 11 workloads × 2 modes × 3 read patterns × 12 round trips
= 792 cases, no errors. The measured round trips were 0.02, 5.23, 10.29, 20.31, … 100.61 ms. Load average below 1
throughout. The tables are in [`data/2026-12-07/summary.md`](data/2026-12-07/summary.md) (every pattern) and
`summary.csv` (with ms/step, the measured RTT and the CPU per step of each process); graphs in
[`graphs/`](graphs/).

### reflop.capture, loss read every 20 steps (the live suite's method)

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.23 | 99% | 46% | 30% | 18% | 13% | 10% | 8% | 7% | 6% | 5% | 5% | 4% |
| CNN | 0.49 | 87% | 61% | 46% | 31% | 23% | 19% | 16% | 14% | 12% | 11% | 10% | 9% |
| ResNet-18 | 3.62 | 88% | 82% | 78% | 71% | 63% | 60% | 53% | 50% | 48% | 45% | 42% | 40% |
| U-Net | 4.34 | 90% | 87% | 81% | 74% | 69% | 65% | 59% | 56% | 54% | 51% | 48% | 45% |
| LSTM | 0.64 | 42% | 37% | 32% | 26% | 22% | 19% | 16% | 14% | 13% | 12% | 11% | 10% |
| GRU | 0.57 | 38% | 33% | 28% | 23% | 19% | 17% | 14% | 13% | 12% | 10% | 10% | 9% |
| BiLSTM | 1.32 | 51% | 47% | 42% | 36% | 33% | 29% | 26% | 24% | 22% | 20% | 19% | 17% |
| Attention | 0.97 | 81% | 48% | 42% | 44% | 29% | 30% | 26% | 23% | 21% | 19% | 17% | 16% |
| GPT | 5.50 | 91% | 89% | 84% | 78% | 74% | 70% | 64% | 61% | 60% | 55% | 54% | 52% |
| LoRA MLP | 0.50 | 146% | 83% | 58% | 36% | 27% | 21% | 17% | 15% | 13% | 11% | 10% | 9% |
| Autoencoder | 0.28 | 97% | 49% | 34% | 21% | 15% | 12% | 9% | 8% | 7% | 6% | 6% | 5% |

### eager, loss read every 20 steps

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.23 | 13% | 11% | 9% | 8% | 6% | 6% | 5% | 5% | 4% | 4% | 4% | 3% |
| CNN | 0.49 | 15% | 14% | 13% | 11% | 10% | 9% | 8% | 8% | 7% | 7% | 6% | 6% |
| ResNet-18 | 3.62 | 24% | 24% | 23% | 22% | 22% | 22% | 21% | 20% | 19% | 19% | 19% | 18% |
| U-Net | 4.34 | 38% | 38% | 39% | 36% | 36% | 33% | 32% | 31% | 30% | 29% | 29% | 27% |
| LSTM | 0.64 | 25% | 22% | 21% | 17% | 16% | 14% | 13% | 12% | 11% | 10% | 9% | 8% |
| GRU | 0.57 | 24% | 21% | 19% | 16% | 14% | 13% | 11% | 10% | 9% | 9% | 8% | 8% |
| BiLSTM | 1.32 | 33% | 30% | 29% | 26% | 24% | 22% | 20% | 19% | 17% | 17% | 15% | 15% |
| Attention | 0.97 | 11% | 11% | 10% | 10% | 9% | 9% | 8% | 8% | 8% | 7% | 7% | 7% |
| GPT | 5.50 | 35% | 35% | 35% | 32% | 32% | 32% | 30% | 29% | 29% | 28% | 28% | 27% |
| LoRA MLP | 0.50 | 15% | 14% | 13% | 11% | 10% | 9% | 8% | 8% | 7% | 7% | 6% | 6% |
| Autoencoder | 0.28 | 14% | 12% | 11% | 9% | 8% | 7% | 6% | 6% | 5% | 5% | 4% | 4% |

### Loss read after every step

reflop.capture:

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.24 | 59% | 4% | 2% | 1% | 1% | 1% | 0% | 0% | 0% | 0% | 0% | 0% |
| CNN | 0.59 | 54% | 9% | 5% | 3% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| ResNet-18 | 3.76 | 66% | 34% | 23% | 14% | 10% | 8% | 7% | 6% | 5% | 4% | 4% | 4% |
| U-Net | 4.38 | 75% | 39% | 27% | 16% | 12% | 9% | 8% | 7% | 6% | 5% | 5% | 4% |
| LSTM | 0.71 | 39% | 10% | 6% | 3% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% |
| GRU | 0.61 | 33% | 9% | 5% | 3% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| BiLSTM | 1.35 | 42% | 16% | 10% | 6% | 4% | 3% | 2% | 2% | 2% | 2% | 1% | 1% |
| Attention | 1.03 | 51% | 13% | 8% | 5% | 3% | 2% | 2% | 2% | 1% | 1% | 1% | 1% |
| GPT | 5.66 | 79% | 45% | 32% | 20% | 15% | 12% | 10% | 8% | 7% | 6% | 6% | 5% |
| LoRA MLP | 0.52 | 80% | 9% | 5% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| Autoencoder | 0.32 | 54% | 5% | 3% | 2% | 1% | 1% | 1% | 1% | 0% | 0% | 0% | 0% |

eager:

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.24 | 11% | 3% | 2% | 1% | 1% | 1% | 0% | 0% | 0% | 0% | 0% | 0% |
| CNN | 0.59 | 14% | 6% | 4% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| ResNet-18 | 3.76 | 19% | 15% | 12% | 9% | 7% | 6% | 5% | 5% | 4% | 4% | 3% | 3% |
| U-Net | 4.38 | 27% | 20% | 16% | 12% | 9% | 8% | 6% | 6% | 5% | 4% | 4% | 4% |
| LSTM | 0.71 | 17% | 7% | 5% | 3% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% |
| GRU | 0.61 | 15% | 6% | 4% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| BiLSTM | 1.35 | 20% | 11% | 8% | 5% | 4% | 3% | 2% | 2% | 2% | 2% | 1% | 1% |
| Attention | 1.03 | 9% | 6% | 5% | 3% | 2% | 2% | 2% | 1% | 1% | 1% | 1% | 1% |
| GPT | 5.66 | 25% | 21% | 17% | 13% | 10% | 9% | 8% | 7% | 6% | 5% | 5% | 5% |
| LoRA MLP | 0.52 | 13% | 6% | 4% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% | 0% |
| Autoencoder | 0.32 | 13% | 4% | 2% | 1% | 1% | 1% | 1% | 0% | 0% | 0% | 0% | 0% |

The loss-read-every-100-steps tables are in `data/2026-12-07/summary.md`.

### What the numbers say

- **Each read of a value costs exactly one round trip, and nothing else does.** For every workload, mode and
  read pattern, the step time fits loopback step time + RTT/N, where N is the steps per read (the fitted slope
  times N is 1.00-1.02 for N = 1 and 0.91-1.03 for N = 20; with N = 100 part of the round trip hides behind the
  GPU work still queued, and the slope ranges 0.5-1.2, lowest for the GPU-heavy captured models). Steps between reads are fully pipelined: the Guest never waits for the
  server on its own.
- So a Guest keeps half of its loopback speed at RTT = N × (loopback ms/step). With a read every 20 steps
  (captured): MLP 5, CNN 11, ResNet-18 82, U-Net 97, LSTM 31, GRU 30, BiLSTM 52, Attention 24, GPT 120, LoRA MLP 7, Autoencoder 6 ms.
- **Reading the loss every step makes any real network the bottleneck.** At 5 ms, captured steps keep 4-45 %;
  the step becomes roughly one RTT. Reading every 20 or 100 steps, or reading a few steps late with
  `reflop.fetch_async`, avoids most of that cost.
- **Large-compute models hold up best.** Captured GPT, U-Net and ResNet-18 keep 70-78 % at 20 ms and 40-52 % at
  100 ms when the loss is read every 20 steps (73-84 % at 100 ms when read every 100 steps). Small models (MLP,
  autoencoder, CNN, LoRA) take well under 1 ms per step natively, so even 5 ms per 20 steps halves them.
- **Eager mode is bounded by the Guest, not the link.** Eager steps keep 11-38 % even on loopback, and the curve
  is flat: the client's per-operation recording dominates (see `../overhead-breakdown`). Extra latency
  barely shows until the RTT/N term grows to the size of that cost.
- **Captured LoRA and the autoencoder beat native on loopback** (146 % and 97-110 %): the worker replays the
  captured step as a CUDA graph, which launches a step of small kernels faster than native eager PyTorch.
- **Captured attention is bimodal across sessions.** Inside a session its windows are tight, but sessions settle
  at either ~1.2 or ~1.8 ms/step before latency (the 5, 10 and 30 ms points are the slower sessions). This matches
  the worker's per-session trial that keeps or drops its CUDA graph by timing; it is not the network.
- With a read every step the fitted line starts 0.4-1.2 ms (captured) and 1.5-2.5 ms (eager) above the loopback
  point. Part of that is the proxy's own 0.2-0.6 ms per round trip; the rest was not broken down.
