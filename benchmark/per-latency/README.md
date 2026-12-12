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
benchmark/.venv/bin/python benchmark/per-latency/run.py --mbit 1000                      # the README's chart: 1 Gbit/s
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
the round trip. Without `--mbit`, RTT 0 is the plain loopback with no proxy. `--mbit N` also caps each direction at
N Mbit/s, with a window of the link's size (rate × one-way delay, `--bdp-window`), as `../llm-lora` does; every RTT,
0 included, then goes through the proxy. Each case reports the round trip it measured (the median of 20 Ping
requests through client, proxy, reflopd and back); the proxy's own cost puts it 0.05-0.7 ms over the target.

What the proxy does not model: packet loss, jitter, and TCP's behaviour on a long link (slow start and the
congestion window limit bulk transfers there; through the proxy each TCP leg is a loopback). With resident inputs
a step moves a few hundred bytes, so the round trip is the cost that matters, not the link's rate; per-step
uploads would also feel bandwidth. `tc netem` would model more, but it needs root, and Ubuntu 24.04 does not
allow the unprivileged user namespace that would get around that.

**Isolation.** Every case opens a fresh session (a new worker), so one workload's programs and memory never carry
into the next. The GPU check runs once at the start; `run.py` prints a note when another process appears on the GPU
at an RTT point.

## Results

Run 2026-12-13 on the Owner workstation: RTX 5070 (driver 595.71.05), Ryzen 9 9950X, client 0.8.2 from PyPI and
reflopd 0.8.2 built from `a7e4379` (0.8.2 plus this study's `--mbit`), runtime `cu132` (PyTorch 2.15.0). Every
point, loopback included, went through the delay proxy with the link capped at 1 Gbit/s (`--mbit 1000
--bdp-window`), then again at 10 Gbit/s (`--mbit 10000`, [below](#at-10-gbits)). 11 workloads × 2 modes × 3 read
patterns × 12 round trips = 792 cases per run, no errors and no other process on the GPU. The measured round trips
were 0.05, 5.25, 10.27, 20.31, … 100.36 ms. Load average below 1.7 throughout. The tables are in
[`data/2026-12-13/1gbit/summary.md`](data/2026-12-13/1gbit/summary.md) (every pattern) and `summary.csv` (with
ms/step, the measured RTT and the CPU per step of each process), the 10 Gbit/s run in
[`data/2026-12-13/10gbit/`](data/2026-12-13/10gbit/); graphs in [`graphs/`](graphs/), drawn by `plot.py` from the
1 Gbit/s run. The earlier runs stay in their directories: 0.8.0 of 2026-12-11 in
[`data/2026-12-11/`](data/2026-12-11/) (uncapped loopback, no proxy at 0 ms), 0.7.3 in
[`data/2026-12-09/`](data/2026-12-09/) and 0.7.1 in [`data/2026-12-07/`](data/2026-12-07/);
[Against 0.8.0](#against-080) compares the newest two.
The tables below are the 1 Gbit/s run.

### reflop.capture, loss read every 20 steps (the live suite's method)

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.22 | 182% | 58% | 34% | 19% | 13% | 10% | 8% | 7% | 6% | 5% | 5% | 4% |
| CNN | 0.49 | 96% | 64% | 48% | 32% | 24% | 20% | 16% | 14% | 12% | 11% | 10% | 9% |
| ResNet-18 | 3.94 | 104% | 98% | 91% | 82% | 74% | 68% | 61% | 58% | 54% | 50% | 48% | 42% |
| U-Net | 4.70 | 99% | 95% | 91% | 82% | 76% | 70% | 65% | 61% | 57% | 54% | 51% | 45% |
| LSTM | 0.71 | 47% | 41% | 35% | 29% | 23% | 20% | 18% | 16% | 14% | 13% | 12% | 11% |
| GRU | 0.58 | 40% | 34% | 29% | 23% | 19% | 16% | 14% | 13% | 12% | 11% | 10% | 9% |
| BiLSTM | 1.43 | 57% | 51% | 48% | 41% | 36% | 32% | 28% | 26% | 24% | 22% | 20% | 18% |
| Attention | 1.01 | 102% | 81% | 67% | 50% | 40% | 34% | 28% | 25% | 22% | 20% | 18% | 17% |
| GPT | 5.99 | 106% | 99% | 96% | 88% | 83% | 78% | 73% | 70% | 66% | 62% | 55% | 52% |
| LoRA MLP | 0.49 | 192% | 95% | 64% | 39% | 28% | 22% | 18% | 14% | 13% | 12% | 10% | 9% |
| Autoencoder | 0.35 | 133% | 56% | 45% | 27% | 19% | 15% | 13% | 11% | 9% | 8% | 7% | 7% |

### eager, loss read every 20 steps

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.22 | 12% | 12% | 10% | 8% | 7% | 6% | 5% | 5% | 4% | 4% | 4% | 3% |
| CNN | 0.49 | 17% | 15% | 14% | 12% | 11% | 10% | 9% | 8% | 8% | 7% | 7% | 6% |
| ResNet-18 | 3.94 | 32% | 31% | 30% | 28% | 28% | 26% | 26% | 26% | 26% | 24% | 24% | 23% |
| U-Net | 4.70 | 48% | 47% | 46% | 45% | 42% | 40% | 39% | 39% | 36% | 35% | 34% | 32% |
| LSTM | 0.71 | 33% | 27% | 26% | 21% | 19% | 16% | 15% | 14% | 13% | 12% | 10% | 10% |
| GRU | 0.58 | 28% | 23% | 22% | 19% | 16% | 14% | 13% | 11% | 10% | 10% | 9% | 8% |
| BiLSTM | 1.43 | 42% | 41% | 37% | 34% | 28% | 27% | 25% | 23% | 21% | 20% | 19% | 17% |
| Attention | 1.01 | 13% | 13% | 12% | 11% | 11% | 11% | 10% | 10% | 9% | 9% | 8% | 8% |
| GPT | 5.99 | 46% | 45% | 43% | 41% | 41% | 38% | 39% | 38% | 37% | 35% | 34% | 33% |
| LoRA MLP | 0.49 | 17% | 15% | 14% | 12% | 11% | 10% | 9% | 8% | 8% | 7% | 6% | 6% |
| Autoencoder | 0.35 | 20% | 17% | 16% | 12% | 11% | 9% | 8% | 8% | 7% | 6% | 6% | 5% |

### Loss read after every step

reflop.capture:

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.25 | 51% | 4% | 2% | 1% | 1% | 1% | 0% | 0% | 0% | 0% | 0% | 0% |
| CNN | 0.62 | 59% | 10% | 5% | 3% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| ResNet-18 | 4.04 | 72% | 37% | 25% | 15% | 11% | 9% | 7% | 6% | 5% | 5% | 4% | 4% |
| U-Net | 4.69 | 83% | 44% | 30% | 18% | 13% | 10% | 8% | 7% | 6% | 5% | 5% | 4% |
| LSTM | 0.78 | 44% | 11% | 6% | 3% | 2% | 2% | 2% | 1% | 1% | 1% | 1% | 1% |
| GRU | 0.64 | 35% | 9% | 5% | 3% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% |
| BiLSTM | 1.45 | 49% | 18% | 11% | 6% | 4% | 3% | 3% | 2% | 2% | 2% | 2% | 1% |
| Attention | 1.08 | 68% | 16% | 9% | 5% | 3% | 3% | 2% | 2% | 1% | 1% | 1% | 1% |
| GPT | 5.99 | 92% | 51% | 35% | 22% | 16% | 13% | 10% | 9% | 8% | 7% | 6% | 6% |
| LoRA MLP | 0.56 | 100% | 9% | 5% | 3% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| Autoencoder | 0.40 | 77% | 7% | 4% | 2% | 1% | 1% | 1% | 1% | 1% | 0% | 0% | 0% |

eager:

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.25 | 12% | 3% | 2% | 1% | 1% | 1% | 0% | 0% | 0% | 0% | 0% | 0% |
| CNN | 0.62 | 16% | 6% | 4% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| ResNet-18 | 4.04 | 24% | 18% | 14% | 11% | 8% | 7% | 6% | 5% | 5% | 4% | 4% | 3% |
| U-Net | 4.69 | 29% | 24% | 18% | 13% | 10% | 8% | 7% | 6% | 5% | 5% | 4% | 4% |
| LSTM | 0.78 | 21% | 8% | 5% | 3% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% |
| GRU | 0.64 | 17% | 7% | 4% | 3% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| BiLSTM | 1.45 | 23% | 12% | 9% | 5% | 4% | 3% | 3% | 2% | 2% | 2% | 1% | 1% |
| Attention | 1.08 | 12% | 8% | 6% | 4% | 3% | 2% | 2% | 2% | 1% | 1% | 1% | 1% |
| GPT | 5.99 | 31% | 24% | 20% | 15% | 12% | 10% | 8% | 7% | 7% | 6% | 5% | 5% |
| LoRA MLP | 0.56 | 16% | 6% | 4% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| Autoencoder | 0.40 | 19% | 5% | 3% | 2% | 1% | 1% | 1% | 1% | 1% | 0% | 0% | 0% |

The loss-read-every-100-steps tables are in `data/2026-12-13/1gbit/summary.md`.

### What the numbers say

- **Each read of a value costs exactly one round trip, and nothing else does.** For every workload, mode and
  read pattern, the step time fits loopback step time + RTT/N, where N is the steps per read: a straight line
  through the measured round trips has a slope times N of 1.00-1.02 for N = 1 and 0.99-1.09 for N = 20
  (captured; eager 0.86-1.00). With N = 100 a round trip adds at most 1 ms per step, about the size of the
  noise, and the slope ranges 0.58-1.27. Steps between reads are fully pipelined: the Guest never waits for the
  server on its own.
- So a Guest keeps half of its loopback speed at RTT = N × (loopback ms/step). With a read every 20 steps
  (captured): MLP 2, CNN 10, ResNet-18 76, U-Net 95, LSTM 30, GRU 29, BiLSTM 50, Attention 20, GPT 113,
  LoRA MLP 5, Autoencoder 5 ms.
- **Reading the loss every step makes any real network the bottleneck.** At 5 ms, captured steps keep 4-51 %;
  the step becomes roughly one RTT. Reading every 20 or 100 steps, or reading a few steps late with
  `reflop.fetch_async`, avoids most of that cost.
- **Large-compute models hold up best.** Captured GPT, ResNet-18 and U-Net keep 82-88 % at 20 ms and 42-52 % at
  100 ms when the loss is read every 20 steps (75-80 % at 100 ms when read every 100 steps). Small models (MLP,
  autoencoder, CNN, LoRA) take well under 1 ms per step natively, so even 5 ms per 20 steps halves them.
- **Eager mode is bounded by the Guest, not the link.** Eager steps keep 12-48 % even on loopback, and the curve
  is flat: the client's per-operation recording dominates (see `../overhead-breakdown`). Extra latency
  barely shows until the RTT/N term grows to the size of that cost.
- **On loopback, captured steps of several models beat native** (read every 20 steps: MLP 182 %, LoRA MLP 192 %,
  autoencoder 133 %, GPT 106 %, ResNet-18 104 %, attention 102 %): the worker replays the captured step as a CUDA
  graph, which launches a step of small kernels faster than native eager PyTorch. GPT and ResNet-18 crossed 100 %
  because their native baselines were 10 % slower than in the 0.8.0 run, not because their reFLOP steps got faster
  ([Against 0.8.0](#against-080)); in the 10 Gbit/s run, with faster native baselines, they kept 98 % and 94 %.
- With a read every step, a line fitted against the measured round trip starts -0.14-0.20 ms (captured) and
  -0.73-1.23 ms (eager) away from the loopback point: the proxy's own cost per round trip is inside the measured
  RTT, and little else is left.

### At 10 Gbit/s

The same sweep with the link capped at 10 Gbit/s (`--mbit 10000`), in
[`data/2026-12-13/10gbit/`](data/2026-12-13/10gbit/): 792 cases, no errors, measured round trips 0.05, 5.25,
10.30, 20.54, … 100.67 ms. reFLOP's step times are the same as at 1 Gbit/s. Across the 792 cases the median
difference is +0.2 %; 606 cases are within 2 % and 741 within 5 %. The data stays on the GPU, so little crosses the
link per step, and a faster link changes nothing.

Retained % still differs for the GPU-heavy models, because the native baselines differed between the two runs.
Native ResNet-18, U-Net, LSTM, GRU, BiLSTM and GPT ran 7-9 % faster in the 10 Gbit/s run, about as fast as in the
0.8.0 run; at the same reFLOP step time their retained % is up to 10 points lower (captured GPT at 20 ms: 83 %
against 88 %). One case stands out: on loopback the captured MLP took 0.23-0.24 ms per step when read every 20 or
100 steps, against 0.11-0.12 ms at 1 Gbit/s (89 % against 182 % read every 20 steps). From 5 ms up every MLP case
is within 9 % of 1 Gbit/s. The MLP's loopback step also varied between runs at the same rate (0.12-0.17 ms in the
check below), so this is the MLP's own variance, not the link.

A first 10 Gbit/s sweep, run right after the 1 Gbit/s one, was 15-20 % slower than 1 Gbit/s at 0-20 ms for the
first models it ran. Every workload was then run captured four more times at 0, 5 and 20 ms, alternating 10 and
1 Gbit/s. The two rates gave the same times (at 0 ms, read every 20 steps: ResNet-18 3.78-3.81 ms, GPT
5.66-5.73 ms), so the first sweep was discarded as disturbed and replaced by this one.

#### reflop.capture, loss read every 20 steps

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.21 | 89% | 55% | 32% | 18% | 13% | 10% | 8% | 7% | 6% | 5% | 5% | 4% |
| CNN | 0.52 | 103% | 67% | 52% | 33% | 26% | 20% | 17% | 14% | 13% | 11% | 10% | 9% |
| ResNet-18 | 3.62 | 94% | 90% | 84% | 75% | 68% | 62% | 57% | 53% | 49% | 46% | 43% | 41% |
| U-Net | 4.36 | 92% | 88% | 84% | 76% | 70% | 65% | 60% | 57% | 53% | 50% | 47% | 45% |
| LSTM | 0.65 | 44% | 37% | 33% | 26% | 22% | 19% | 16% | 14% | 13% | 12% | 11% | 10% |
| GRU | 0.53 | 35% | 31% | 26% | 21% | 18% | 15% | 13% | 12% | 11% | 10% | 9% | 8% |
| BiLSTM | 1.32 | 51% | 47% | 43% | 38% | 33% | 29% | 26% | 24% | 22% | 20% | 19% | 18% |
| Attention | 0.98 | 99% | 77% | 65% | 49% | 36% | 33% | 28% | 24% | 22% | 19% | 18% | 16% |
| GPT | 5.55 | 98% | 93% | 90% | 83% | 78% | 72% | 68% | 64% | 60% | 57% | 55% | 52% |
| LoRA MLP | 0.50 | 207% | 99% | 66% | 40% | 29% | 22% | 18% | 15% | 13% | 12% | 10% | 9% |
| Autoencoder | 0.35 | 138% | 67% | 46% | 28% | 20% | 16% | 13% | 11% | 9% | 8% | 7% | 7% |

#### eager, loss read every 20 steps

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.21 | 13% | 11% | 10% | 8% | 7% | 6% | 5% | 4% | 4% | 4% | 3% | 3% |
| CNN | 0.52 | 17% | 15% | 15% | 13% | 11% | 10% | 9% | 8% | 8% | 7% | 7% | 6% |
| ResNet-18 | 3.62 | 30% | 30% | 29% | 27% | 27% | 26% | 25% | 24% | 23% | 23% | 22% | 21% |
| U-Net | 4.36 | 46% | 44% | 45% | 43% | 41% | 38% | 36% | 36% | 33% | 33% | 31% | 29% |
| LSTM | 0.65 | 30% | 27% | 25% | 21% | 18% | 15% | 14% | 13% | 11% | 11% | 10% | 9% |
| GRU | 0.53 | 24% | 23% | 21% | 17% | 15% | 13% | 11% | 11% | 9% | 9% | 8% | 7% |
| BiLSTM | 1.32 | 41% | 40% | 35% | 31% | 28% | 25% | 23% | 21% | 20% | 18% | 17% | 16% |
| Attention | 0.98 | 13% | 13% | 12% | 11% | 11% | 10% | 10% | 9% | 9% | 8% | 8% | 8% |
| GPT | 5.55 | 43% | 41% | 40% | 41% | 39% | 37% | 35% | 35% | 33% | 33% | 31% | 31% |
| LoRA MLP | 0.50 | 17% | 16% | 14% | 13% | 11% | 10% | 9% | 8% | 8% | 7% | 7% | 6% |
| Autoencoder | 0.35 | 21% | 19% | 16% | 13% | 11% | 10% | 8% | 8% | 7% | 6% | 6% | 5% |

#### Loss read after every step

reflop.capture:

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.25 | 49% | 4% | 2% | 1% | 1% | 1% | 0% | 0% | 0% | 0% | 0% | 0% |
| CNN | 0.57 | 60% | 9% | 5% | 3% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| ResNet-18 | 3.77 | 73% | 36% | 24% | 14% | 10% | 8% | 7% | 6% | 5% | 4% | 4% | 4% |
| U-Net | 4.38 | 79% | 40% | 28% | 17% | 12% | 9% | 8% | 7% | 6% | 5% | 5% | 4% |
| LSTM | 0.72 | 43% | 10% | 6% | 3% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% |
| GRU | 0.57 | 31% | 8% | 5% | 3% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| BiLSTM | 1.35 | 46% | 17% | 10% | 6% | 4% | 3% | 3% | 2% | 2% | 2% | 1% | 1% |
| Attention | 1.06 | 72% | 16% | 9% | 5% | 3% | 2% | 2% | 2% | 1% | 1% | 1% | 1% |
| GPT | 5.57 | 85% | 48% | 33% | 21% | 15% | 12% | 10% | 8% | 7% | 6% | 6% | 5% |
| LoRA MLP | 0.53 | 104% | 9% | 5% | 3% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| Autoencoder | 0.39 | 79% | 7% | 4% | 2% | 1% | 1% | 1% | 1% | 1% | 0% | 0% | 0% |

eager:

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.25 | 13% | 3% | 2% | 1% | 1% | 1% | 0% | 0% | 0% | 0% | 0% | 0% |
| CNN | 0.57 | 15% | 6% | 4% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| ResNet-18 | 3.77 | 23% | 17% | 14% | 10% | 8% | 6% | 5% | 5% | 4% | 4% | 3% | 3% |
| U-Net | 4.38 | 30% | 22% | 17% | 12% | 9% | 8% | 7% | 6% | 5% | 5% | 4% | 4% |
| LSTM | 0.72 | 18% | 8% | 5% | 3% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% |
| GRU | 0.57 | 14% | 6% | 4% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| BiLSTM | 1.35 | 23% | 12% | 8% | 5% | 4% | 3% | 2% | 2% | 2% | 2% | 1% | 1% |
| Attention | 1.06 | 12% | 7% | 5% | 4% | 3% | 2% | 2% | 1% | 1% | 1% | 1% | 1% |
| GPT | 5.57 | 29% | 23% | 19% | 14% | 11% | 9% | 8% | 7% | 6% | 6% | 5% | 5% |
| LoRA MLP | 0.53 | 16% | 6% | 4% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 0% |
| Autoencoder | 0.39 | 18% | 5% | 3% | 2% | 1% | 1% | 1% | 1% | 1% | 0% | 0% | 0% |

The loss-read-every-100-steps tables are in `data/2026-12-13/10gbit/summary.md`.

### Against 0.8.0

Same machine, runtime, method and settings as the 2026-12-11 run of 0.8.0, except that every point of this run,
loopback included, went through the proxy at 1 Gbit/s (0.05 ms measured at 0 ms, against 0.02 ms without the
proxy). Compare milliseconds, not retained %, since the native baseline moved too.

- **Captured steps are within a few percent of 0.8.0** on loopback (read every 20 steps): MLP 0.130 → 0.121 ms,
  autoencoder 0.325 → 0.262 (−20 %), GRU 1.48 → 1.46, BiLSTM 2.48 → 2.50, GPT 5.60 → 5.63, ResNet-18 3.73 → 3.80,
  U-Net 4.65 → 4.73, attention 0.96 → 0.99, CNN 0.490 → 0.514, LoRA MLP 0.244 → 0.257, LSTM 1.41 → 1.49. At 20 ms
  the time each captured step adds over native moved by −0.30 to +0.04 ms (GPT 1.11 → 0.81, ResNet-18 1.15 →
  0.89, U-Net 1.30 → 1.03 ms).
- **Eager steps are 1-10 % slower, GRU 5 % faster** (read every 20 steps, loopback): GPT 12.7 → 13.2 ms,
  ResNet-18 12.1 → 12.3, U-Net 9.32 → 9.89, attention 7.42 → 7.92, BiLSTM 3.11 → 3.39, MLP 1.61 → 1.77, GRU
  2.18 → 2.07. Part of this is the proxy, which every eager read now crosses even at 0 ms. The 10 Gbit/s
  run's eager steps differ from these by up to 12 % in either direction (median 0 %), so these moves are at the
  size of the noise between runs.
- **The native baselines drifted again**: 6-11 % slower for ResNet-18, U-Net, LSTM, BiLSTM, attention, GPT,
  LoRA MLP and the autoencoder (GPT 5.45 → 5.99 ms), 7 % faster for the CNN. The native side did not change
  between the runs, and in the 10 Gbit/s run three hours later most of them were back near 0.8.0's (GPT 5.55 ms),
  so this is drift, not reFLOP. It is why the GPU-heavy models' retained % rose by 5-9 points while their reFLOP
  steps stayed the same.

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
