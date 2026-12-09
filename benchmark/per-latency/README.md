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

Run 2026-12-09 on the Owner workstation: RTX 5070 (driver 595.71.05), Ryzen 9 9950X, reflopd and client
0.7.3 at `451e3db`, runtime `cu132` (PyTorch 2.15.0). 11 workloads × 2 modes × 3 read patterns × 12 round trips
= 792 cases, no errors. The measured round trips were 0.02, 5.25, 10.33, 20.53, … 100.59 ms. Load average below 1
throughout. The tables are in [`data/2026-12-09/summary.md`](data/2026-12-09/summary.md) (every pattern) and
`summary.csv` (with ms/step, the measured RTT and the CPU per step of each process); graphs in
[`graphs/`](graphs/), drawn by `plot.py`. The 0.7.1 run of 2026-12-07 stays in
[`data/2026-12-07/`](data/2026-12-07/); [Against 0.7.1](#against-071) compares the two.

### reflop.capture, loss read every 20 steps (the live suite's method)

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.19 | 113% | 50% | 29% | 17% | 12% | 9% | 7% | 6% | 5% | 5% | 4% | 4% |
| CNN | 0.47 | 100% | 60% | 47% | 31% | 23% | 19% | 15% | 13% | 12% | 10% | 9% | 8% |
| ResNet-18 | 3.51 | 101% | 89% | 90% | 78% | 71% | 63% | 59% | 54% | 50% | 46% | 43% | 41% |
| U-Net | 4.19 | 93% | 82% | 84% | 76% | 70% | 64% | 59% | 56% | 52% | 49% | 45% | 43% |
| LSTM | 0.64 | 48% | 40% | 35% | 27% | 22% | 19% | 16% | 15% | 13% | 12% | 11% | 10% |
| GRU | 0.46 | 33% | 28% | 25% | 19% | 16% | 14% | 12% | 10% | 9% | 9% | 8% | 7% |
| BiLSTM | 1.24 | 48% | 47% | 43% | 37% | 32% | 28% | 25% | 23% | 21% | 19% | 18% | 17% |
| Attention | 0.93 | 88% | 75% | 58% | 47% | 37% | 30% | 27% | 23% | 21% | 19% | 17% | 15% |
| GPT | 5.26 | 93% | 90% | 87% | 80% | 73% | 69% | 65% | 61% | 57% | 55% | 51% | 50% |
| LoRA MLP | 0.46 | 165% | 87% | 60% | 36% | 26% | 20% | 16% | 14% | 12% | 11% | 10% | 9% |
| Autoencoder | 0.31 | 120% | 61% | 41% | 25% | 18% | 14% | 11% | 9% | 8% | 7% | 6% | 6% |

### eager, loss read every 20 steps

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.19 | 11% | 9% | 8% | 7% | 6% | 5% | 4% | 4% | 4% | 3% | 3% | 3% |
| CNN | 0.47 | 14% | 13% | 11% | 11% | 9% | 8% | 8% | 7% | 7% | 6% | 6% | 5% |
| ResNet-18 | 3.51 | 24% | 23% | 23% | 22% | 21% | 20% | 20% | 19% | 19% | 17% | 18% | 18% |
| U-Net | 4.19 | 39% | 37% | 37% | 35% | 34% | 32% | 31% | 30% | 29% | 28% | 27% | 26% |
| LSTM | 0.64 | 26% | 19% | 21% | 18% | 16% | 14% | 12% | 12% | 10% | 10% | 9% | 8% |
| GRU | 0.46 | 19% | 16% | 15% | 13% | 11% | 10% | 9% | 8% | 8% | 7% | 7% | 6% |
| BiLSTM | 1.24 | 32% | 28% | 28% | 25% | 23% | 21% | 19% | 18% | 16% | 15% | 14% | 14% |
| Attention | 0.93 | 10% | 10% | 10% | 9% | 9% | 8% | 8% | 8% | 8% | 7% | 7% | 7% |
| GPT | 5.26 | 33% | 33% | 33% | 32% | 31% | 31% | 29% | 28% | 28% | 27% | 26% | 26% |
| LoRA MLP | 0.46 | 14% | 12% | 12% | 11% | 9% | 9% | 8% | 7% | 7% | 6% | 6% | 5% |
| Autoencoder | 0.31 | 15% | 13% | 12% | 10% | 9% | 8% | 7% | 6% | 6% | 5% | 5% | 4% |

### Loss read after every step

reflop.capture:

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.22 | 55% | 4% | 2% | 1% | 1% | 1% | 0% | 0% | 0% | 0% | 0% | 0% |
| CNN | 0.53 | 58% | 8% | 5% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| ResNet-18 | 3.71 | 74% | 35% | 24% | 14% | 10% | 8% | 7% | 6% | 5% | 4% | 4% | 3% |
| U-Net | 4.13 | 76% | 38% | 26% | 16% | 11% | 9% | 7% | 6% | 5% | 5% | 4% | 4% |
| LSTM | 0.69 | 43% | 10% | 6% | 3% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% |
| GRU | 0.48 | 29% | 7% | 4% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% | 0% |
| BiLSTM | 1.32 | 45% | 16% | 10% | 6% | 4% | 3% | 2% | 2% | 2% | 2% | 1% | 1% |
| Attention | 1.00 | 62% | 14% | 8% | 4% | 3% | 2% | 2% | 2% | 1% | 1% | 1% | 1% |
| GPT | 5.34 | 79% | 44% | 31% | 19% | 14% | 11% | 9% | 8% | 7% | 6% | 5% | 5% |
| LoRA MLP | 0.47 | 89% | 8% | 4% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 0% |
| Autoencoder | 0.34 | 68% | 6% | 3% | 2% | 1% | 1% | 1% | 1% | 0% | 0% | 0% | 0% |

eager:

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.22 | 11% | 3% | 2% | 1% | 1% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| CNN | 0.53 | 13% | 5% | 4% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% | 0% |
| ResNet-18 | 3.71 | 20% | 14% | 13% | 9% | 7% | 6% | 5% | 5% | 4% | 4% | 3% | 3% |
| U-Net | 4.13 | 26% | 19% | 16% | 11% | 9% | 7% | 6% | 5% | 5% | 4% | 4% | 3% |
| LSTM | 0.69 | 17% | 7% | 5% | 3% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% |
| GRU | 0.48 | 12% | 5% | 3% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 0% | 0% |
| BiLSTM | 1.32 | 20% | 11% | 8% | 5% | 3% | 3% | 2% | 2% | 2% | 1% | 1% | 1% |
| Attention | 1.00 | 10% | 6% | 5% | 3% | 2% | 2% | 2% | 1% | 1% | 1% | 1% | 1% |
| GPT | 5.34 | 24% | 19% | 17% | 12% | 10% | 8% | 7% | 6% | 6% | 5% | 5% | 4% |
| LoRA MLP | 0.47 | 12% | 5% | 3% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 0% | 0% |
| Autoencoder | 0.34 | 12% | 4% | 3% | 1% | 1% | 1% | 1% | 1% | 0% | 0% | 0% | 0% |

The loss-read-every-100-steps tables are in `data/2026-12-09/summary.md`.

### What the numbers say

- **Each read of a value costs exactly one round trip, and nothing else does.** For every workload, mode and
  read pattern, the step time fits loopback step time + RTT/N, where N is the steps per read: a straight line
  through the measured round trips has a slope times N of 1.00-1.03 for N = 1 and 0.91-1.07 for N = 20. With
  N = 100 a round trip adds at most 1 ms per step, about the size of the noise, and the slope ranges 0.8-1.4.
  Steps between reads are fully pipelined: the Guest never waits for the server on its own.
- So a Guest keeps half of its loopback speed at RTT = N × (loopback ms/step). With a read every 20 steps
  (captured): MLP 3, CNN 9, ResNet-18 70, U-Net 90, LSTM 27, GRU 28, BiLSTM 52, Attention 21, GPT 113,
  LoRA MLP 6, Autoencoder 5 ms. These are lower than 0.7.1's because the loopback steps got faster: the same
  round trip is a larger share of a shorter step.
- **Reading the loss every step makes any real network the bottleneck.** At 5 ms, captured steps keep 4-44 %;
  the step becomes roughly one RTT. Reading every 20 or 100 steps, or reading a few steps late with
  `reflop.fetch_async`, avoids most of that cost.
- **Large-compute models hold up best.** Captured GPT, ResNet-18 and U-Net keep 76-80 % at 20 ms and 41-50 % at
  100 ms when the loss is read every 20 steps (74-81 % at 100 ms when read every 100 steps). Small models (MLP,
  autoencoder, CNN, LoRA) take well under 1 ms per step natively, so even 5 ms per 20 steps halves them.
- **Eager mode is bounded by the Guest, not the link.** Eager steps keep 10-39 % even on loopback, and the curve
  is flat: the client's per-operation recording dominates (see `../overhead-breakdown`). Extra latency
  barely shows until the RTT/N term grows to the size of that cost.
- **On loopback, captured steps of five models match or beat native** (read every 20 steps: MLP 113 %, CNN
  100 %, ResNet-18 101 %, LoRA MLP 165 %, autoencoder 120 %): the worker replays the captured step as a CUDA
  graph, which launches a step of small kernels faster than native eager PyTorch.
- **Captured attention is steady across sessions now.** Every session ran at 0.95-1.09 ms per step before
  latency; in 0.7.1 sessions settled at either 1.1-1.2 or 1.7-1.8 ms, by whether the worker's timed trial kept the
  CUDA graph. Since 0.7.3 the graph's copies are cheaper and the trial keeps it (ADR-117).
- With a read every step, a line fitted against the measured round trip starts -0.1-0.3 ms (captured) and
  0.0-0.9 ms (eager) away from the loopback point: the proxy's own cost per round trip is inside the measured
  RTT, and little else is left.

### Against 0.7.1

Same machine, runtime, method and settings as the 2026-12-07 run of 0.7.1 (`a7d3942`); compare milliseconds, not
retained %, since the native baseline moved too.

- **Captured steps are faster on loopback**, from the worker's lower CPU time per step in 0.7.3 (generated I11
  checks and batched CUDA graph copies, ADR-117). ms per step, read every 20 steps: MLP 0.234 → 0.169 (−28 %),
  CNN 0.565 → 0.465 (−18 %), LoRA MLP 0.342 → 0.280 (−18 %), ResNet-18 4.11 → 3.49 (−15 %), LSTM 1.54 → 1.33
  (−14 %), Attention 1.19 → 1.06 (−11 %), autoencoder 0.287 → 0.260 (−9 %), U-Net 4.85 → 4.51 (−7 %), GRU
  1.51 → 1.42 (−6 %), GPT 6.02 → 5.67 (−6 %), BiLSTM 2.60 → 2.59 (0 %). At 20 ms the time each captured step
  adds over native fell by 0.03-0.54 ms (ResNet-18 1.51 → 0.97 ms).
- **Eager steps are unchanged** within the noise (−7 to +11 %): they are bound by the client's recording, which
  0.7.3 did not change.
- **The native baselines ran faster in this run**, by 1-8 % for most workloads and by 17 % for the MLP and 20 %
  for GRU (0.57 → 0.46 ms); the autoencoder's ran 12 % slower. Native PyTorch drifts on this machine even
  inside one run: its baselines before and after the sweep differ by a median of 4 % (at most 18 % in the 0.7.1
  run and 37 % in this one, the autoencoder read every step). The native side did not change between the runs,
  so this is drift, not reFLOP. It is why GRU's retained % fell (read every 20 steps, 20 ms: 23 % → 19 %)
  although its reFLOP step got faster.
