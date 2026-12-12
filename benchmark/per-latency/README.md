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
benchmark/.venv/bin/python benchmark/per-latency/plot.py benchmark/per-latency/results/<time>   # graphs + README chart
```

`plot.py` draws `graphs/` from a run's `summary.csv`, and the README's chart (`docs/images/benchmark-{light,dark}.png`)
with headless Chrome or Chromium, which loads Space Grotesk from Google Fonts; `--no-readme` skips the chart. The
image holds only the chart (no title, setup or legend: those are in the README's text). It prints the chart's
numbers for the image's alt text.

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
| `plot.py` | the graphs in `graphs/` and the README's chart, from a run's `summary.csv` |
| `gpus.py` | the README's per-GPU chart, from several runs (one per GPU) |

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

Run 2026-12-11 on the Owner workstation: RTX 5070 (driver 595.71.05), Ryzen 9 9950X, the released reflopd 0.8.0
and client 0.8.0 from PyPI, runtime `cu132` (PyTorch 2.15.0). 11 workloads × 2 modes × 3 read patterns × 12 round
trips = 792 cases, no errors. The measured round trips were 0.02, 5.23, 10.36, 20.52, … 100.64 ms. Load average
below 1.4 throughout. The tables are in [`data/2026-12-11/summary.md`](data/2026-12-11/summary.md) (every pattern)
and `summary.csv` (with ms/step, the measured RTT and the CPU per step of each process); graphs in
[`graphs/`](graphs/), drawn by `plot.py`. The 0.7.3 run of 2026-12-09 stays in [`data/2026-12-09/`](data/2026-12-09/)
and the 0.7.1 run of 2026-12-07 in [`data/2026-12-07/`](data/2026-12-07/); [Against 0.7.3](#against-073) compares
the newest two.

### reflop.capture, loss read every 20 steps (the live suite's method)

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.22 | 172% | 59% | 35% | 20% | 14% | 10% | 8% | 7% | 6% | 5% | 5% | 4% |
| CNN | 0.53 | 109% | 71% | 54% | 35% | 26% | 21% | 18% | 15% | 13% | 11% | 11% | 10% |
| ResNet-18 | 3.59 | 96% | 90% | 85% | 76% | 68% | 62% | 57% | 53% | 49% | 46% | 43% | 41% |
| U-Net | 4.32 | 93% | 88% | 84% | 77% | 70% | 64% | 60% | 56% | 53% | 50% | 47% | 45% |
| LSTM | 0.64 | 45% | 37% | 33% | 27% | 22% | 18% | 16% | 14% | 13% | 12% | 11% | 10% |
| GRU | 0.57 | 38% | 33% | 29% | 23% | 19% | 16% | 14% | 13% | 11% | 10% | 9% | 9% |
| BiLSTM | 1.30 | 52% | 47% | 43% | 37% | 32% | 29% | 26% | 23% | 22% | 20% | 18% | 17% |
| Attention | 0.95 | 99% | 79% | 64% | 49% | 38% | 31% | 27% | 24% | 21% | 19% | 17% | 16% |
| GPT | 5.45 | 97% | 94% | 90% | 83% | 77% | 71% | 67% | 63% | 60% | 57% | 54% | 51% |
| LoRA MLP | 0.47 | 192% | 92% | 62% | 37% | 23% | 21% | 17% | 14% | 12% | 11% | 10% | 9% |
| Autoencoder | 0.31 | 96% | 52% | 36% | 23% | 17% | 13% | 11% | 9% | 8% | 7% | 6% | 6% |

### eager, loss read every 20 steps

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.22 | 14% | 11% | 11% | 8% | 7% | 6% | 5% | 5% | 4% | 4% | 4% | 3% |
| CNN | 0.53 | 18% | 17% | 15% | 13% | 12% | 11% | 9% | 9% | 8% | 8% | 7% | 7% |
| ResNet-18 | 3.59 | 30% | 30% | 29% | 27% | 27% | 25% | 24% | 24% | 22% | 22% | 21% | 21% |
| U-Net | 4.32 | 46% | 45% | 45% | 41% | 41% | 37% | 35% | 34% | 34% | 33% | 31% | 30% |
| LSTM | 0.64 | 31% | 28% | 25% | 20% | 17% | 16% | 14% | 12% | 11% | 10% | 10% | 9% |
| GRU | 0.57 | 26% | 24% | 22% | 18% | 16% | 14% | 12% | 11% | 10% | 9% | 9% | 8% |
| BiLSTM | 1.30 | 42% | 38% | 34% | 31% | 26% | 26% | 22% | 21% | 19% | 18% | 17% | 16% |
| Attention | 0.95 | 13% | 12% | 12% | 12% | 11% | 10% | 9% | 9% | 9% | 8% | 8% | 8% |
| GPT | 5.45 | 43% | 42% | 41% | 39% | 37% | 36% | 35% | 34% | 33% | 32% | 31% | 30% |
| LoRA MLP | 0.47 | 16% | 15% | 14% | 12% | 10% | 10% | 8% | 8% | 7% | 7% | 6% | 6% |
| Autoencoder | 0.31 | 19% | 17% | 14% | 12% | 10% | 8% | 8% | 7% | 6% | 5% | 5% | 5% |

### Loss read after every step

reflop.capture:

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.23 | 75% | 4% | 2% | 1% | 1% | 1% | 0% | 0% | 0% | 0% | 0% | 0% |
| CNN | 0.54 | 60% | 9% | 5% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| ResNet-18 | 3.72 | 73% | 36% | 24% | 14% | 10% | 8% | 7% | 6% | 5% | 4% | 4% | 3% |
| U-Net | 4.32 | 80% | 41% | 28% | 17% | 12% | 9% | 8% | 6% | 6% | 5% | 4% | 4% |
| LSTM | 0.71 | 42% | 10% | 6% | 3% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% |
| GRU | 0.59 | 35% | 8% | 5% | 3% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| BiLSTM | 1.34 | 47% | 17% | 10% | 6% | 4% | 3% | 2% | 2% | 2% | 2% | 1% | 1% |
| Attention | 1.04 | 78% | 15% | 9% | 5% | 3% | 2% | 2% | 2% | 1% | 1% | 1% | 1% |
| GPT | 5.49 | 87% | 48% | 33% | 20% | 15% | 12% | 10% | 8% | 7% | 6% | 6% | 5% |
| LoRA MLP | 0.48 | 110% | 8% | 4% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% | 0% |
| Autoencoder | 0.37 | 67% | 6% | 3% | 2% | 1% | 1% | 1% | 1% | 1% | 0% | 0% | 0% |

eager:

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.23 | 13% | 3% | 2% | 1% | 1% | 1% | 0% | 0% | 0% | 0% | 0% | 0% |
| CNN | 0.54 | 14% | 6% | 4% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| ResNet-18 | 3.72 | 22% | 17% | 14% | 10% | 8% | 6% | 5% | 5% | 4% | 4% | 3% | 3% |
| U-Net | 4.32 | 30% | 22% | 18% | 12% | 9% | 8% | 6% | 6% | 5% | 4% | 4% | 4% |
| LSTM | 0.71 | 18% | 8% | 5% | 3% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% |
| GRU | 0.59 | 16% | 6% | 4% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| BiLSTM | 1.34 | 23% | 12% | 8% | 5% | 4% | 3% | 2% | 2% | 2% | 2% | 1% | 1% |
| Attention | 1.04 | 12% | 7% | 5% | 4% | 3% | 2% | 2% | 1% | 1% | 1% | 1% | 1% |
| GPT | 5.49 | 30% | 23% | 19% | 14% | 11% | 9% | 8% | 7% | 6% | 5% | 5% | 5% |
| LoRA MLP | 0.48 | 15% | 5% | 3% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 0% | 0% |
| Autoencoder | 0.37 | 17% | 5% | 3% | 2% | 1% | 1% | 1% | 1% | 0% | 0% | 0% | 0% |

The loss-read-every-100-steps tables are in `data/2026-12-11/summary.md`.

### What the numbers say

- **Each read of a value costs exactly one round trip, and nothing else does.** For every workload, mode and
  read pattern, the step time fits loopback step time + RTT/N, where N is the steps per read: a straight line
  through the measured round trips has a slope times N of 1.01-1.02 for N = 1 and 0.99-1.05 for N = 20. With
  N = 100 a round trip adds at most 1 ms per step, about the size of the noise, and the slope ranges 0.98-1.18.
  Steps between reads are fully pipelined: the Guest never waits for the server on its own.
- So a Guest keeps half of its loopback speed at RTT = N × (loopback ms/step). With a read every 20 steps
  (captured): MLP 3, CNN 10, ResNet-18 75, U-Net 93, LSTM 28, GRU 30, BiLSTM 50, Attention 19, GPT 112,
  LoRA MLP 5, Autoencoder 7 ms.
- **Reading the loss every step makes any real network the bottleneck.** At 5 ms, captured steps keep 4-48 %;
  the step becomes roughly one RTT. Reading every 20 or 100 steps, or reading a few steps late with
  `reflop.fetch_async`, avoids most of that cost.
- **Large-compute models hold up best.** Captured GPT, ResNet-18 and U-Net keep 76-83 % at 20 ms and 41-51 % at
  100 ms when the loss is read every 20 steps (77-84 % at 100 ms when read every 100 steps). Small models (MLP,
  autoencoder, CNN, LoRA) take well under 1 ms per step natively, so even 5 ms per 20 steps halves them.
- **Eager mode is bounded by the Guest, not the link.** Eager steps keep 13-46 % even on loopback, and the curve
  is flat: the client's per-operation recording dominates (see `../overhead-breakdown`). Extra latency
  barely shows until the RTT/N term grows to the size of that cost.
- **On loopback, captured steps of three models beat native and attention matches it** (read every 20 steps:
  MLP 172 %, CNN 109 %, LoRA MLP 192 %, attention 99 %): the worker replays the captured step as a CUDA graph,
  which launches a step of small kernels faster than native eager PyTorch.
- **Captured attention stays steady across sessions**: every session ran at 0.95-1.02 ms per step before latency
  (0.7.3: 0.96-1.09).
- With a read every step, a line fitted against the measured round trip starts -0.05-0.25 ms (captured) and
  0.06-0.45 ms (eager) away from the loopback point: the proxy's own cost per round trip is inside the measured
  RTT, and little else is left.

### Against 0.7.3

Same machine, runtime, method and settings as the 2026-12-09 run of 0.7.3 (`451e3db`); compare milliseconds, not
retained %, since the native baseline moved too.

- **Eager steps are 9-24 % faster** on loopback (read every 20 steps): GPT 15.8 → 12.7 ms, ResNet-18 14.8 →
  12.1, attention 9.28 → 7.42, U-Net 10.7 → 9.32, BiLSTM 3.90 → 3.11, autoencoder 2.15 → 1.63, LSTM 2.46 → 2.09,
  LoRA MLP 3.33 → 2.83, CNN 3.36 → 2.92, GRU 2.40 → 2.18, MLP 1.78 → 1.61.
- **Captured steps moved both ways.** Faster: MLP 0.169 → 0.130 ms (−23 %), LoRA MLP 0.280 → 0.244 (−13 %),
  attention 1.06 → 0.96 (−10 %), BiLSTM 2.59 → 2.48 (−4 %), GPT 5.67 → 5.60 (−1 %). Slower: U-Net 4.51 → 4.65
  (+3 %), GRU 1.42 → 1.48 (+5 %), CNN 0.465 → 0.490 (+5 %), LSTM 1.33 → 1.41 (+6 %), ResNet-18 3.49 → 3.73
  (+7 %), autoencoder 0.260 → 0.325 (+25 %). The autoencoder and ResNet-18 were slower in every session, with
  their native baselines unchanged (+0 % and +2 %). A crossed A/B of the clients and reflopds traced the
  autoencoder's slowdown to the client: the foreach optimizer path (0.7.4, ADR-118) leaves its captured programs
  under the CUDA graph cache's 32-node minimum, so they are no longer replayed as graphs
  ([#219](https://github.com/reflopai/reflop/issues/219)). ResNet-18's gap is not traced yet. At 20 ms the time
  each captured step adds over native moved by −0.19 to +0.18 ms (GPT 1.30 → 1.11, ResNet-18 0.97 → 1.15 ms).
- **The native baselines drifted again**, by 0-4 % for most workloads and by 14-23 % for the MLP, CNN and GRU
  (GRU 0.46 → 0.57 ms). The native side did not change between the runs, so this is drift, not reFLOP; it is why
  CNN's and GRU's retained % rose more than their reFLOP steps changed.

## Other GPUs

Run 2026-12-12 on rented [Modal](https://modal.com) GPUs by the `bench` stage of
[`tests/modal/`](../../tests/modal/README.md): the released reflopd 0.8.1 and client 0.8.1, runtime `cu132`
(PyTorch 2.15.0), Guest, throwaway reflopd and delay proxy in one Modal Sandbox with 8 vCPUs and 32 GiB, under
gVisor. Only the README chart's cases: the eight models, captured, loss read every 20 steps, at 0, 5, 20, 50 and
100 ms. The tables are in [`data/2026-12-12-modal/`](data/2026-12-12-modal/), one directory per GPU; `gpus.py` draws
the README's per-GPU chart (the median of the eight models) from them and the RTX 5070 run.

**Native ms/step** (plain PyTorch, eager, on the same machine):

| Workload | T4 | L4 | A100 40GB | H100 | B200 | RTX 5070 |
|---|---:|---:|---:|---:|---:|---:|
| GPT | 19.31 | 9.81 | 5.65 | 3.85 | 3.97 | 5.45 |
| UNet | 17.50 | 6.92 | 4.40 | 3.29 | 2.83 | 4.32 |
| ResNet-18 | 11.99 | 9.19 | 6.57 | 4.31 | 4.38 | 3.59 |
| Attention | 3.20 | 4.43 | 3.19 | 2.43 | 2.37 | 0.95 |
| CNN | 1.69 | 2.32 | 1.70 | 1.56 | 1.34 | 0.53 |
| LSTM | 1.84 | 2.27 | 1.66 | 1.46 | 1.45 | 0.64 |
| GRU | 1.54 | 2.10 | 1.53 | 1.39 | 1.35 | 0.57 |
| MLP | 0.89 | 1.24 | 0.90 | 0.69 | 0.64 | 0.22 |

The small models are slower natively on every Modal GPU than on the RTX 5070, B200 included. Their steps are most likely
bound by launching kernels from the CPU, which costs more in a Modal container (not profiled). A captured step is one CUDA graph replay, so
it keeps a larger share there, and at 0-5 ms often beats native (above 100%). Compare GPUs by milliseconds, not by
retained %, since the native baseline differs this much.

**Retained % at 20 ms:**

| Workload | T4 | L4 | A100 40GB | H100 | B200 |
|---|---:|---:|---:|---:|---:|
| GPT | 82% | 88% | 71% | 93% | 103% |
| UNet | 92% | 77% | 63% | 59% | 55% |
| ResNet-18 | 91% | 65% | 98% | 81% | 79% |
| Attention | 58% | 168% | 108% | 121% | 125% |
| CNN | 48% | 85% | 71% | 77% | 66% |
| LSTM | 39% | 79% | 39% | 50% | 53% |
| GRU | 27% | 58% | 34% | 45% | 44% |
| MLP | 53% | 72% | 60% | 49% | 47% |

**Retained % at 50 ms:**

| Workload | T4 | L4 | A100 40GB | H100 | B200 |
|---|---:|---:|---:|---:|---:|
| GPT | 77% | 74% | 60% | 68% | 74% |
| UNet | 86% | 67% | 51% | 47% | 43% |
| ResNet-18 | 82% | 58% | 67% | 61% | 62% |
| Attention | 49% | 106% | 77% | 67% | 69% |
| CNN | 34% | 55% | 44% | 44% | 38% |
| LSTM | 26% | 52% | 29% | 33% | 34% |
| GRU | 23% | 41% | 27% | 30% | 30% |
| MLP | 28% | 39% | 30% | 24% | 22% |

Noise: T4 ran twice (2026-12-12, runs `bench` and `t4-full2`); the cases agreed within a few points, except the
short-step GPT and GRU at 5 ms (84% and 99%, 30% and 40%). L4's ResNet-18 reads 71% at 0 ms and 97% at 5 ms, so
treat one value as ±10 points.
