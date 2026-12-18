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

Run 2026-12-18 on the Owner workstation: RTX 5070 (driver 595.71.05), Ryzen 9 9950X, client 0.9.0 from PyPI and
reflopd 0.9.0 built from `a9d7690` (the release commit), runtime `cu132` (PyTorch 2.15.0). Every point, loopback
included, went through the delay proxy with the link capped at 1 Gbit/s (`--mbit 1000 --bdp-window`), then again
at 10 Gbit/s (`--mbit 10000`, [below](#at-10-gbits)). 11 workloads × 2 modes × 3 read patterns × 12 round trips =
792 cases per run, no errors and no other process on the GPU. The measured round trips were 0.05, 5.24, 10.39,
20.57, … 100.91 ms. Load average below 0.7 throughout. The tables are in
[`data/2026-12-18/1gbit/summary.md`](data/2026-12-18/1gbit/summary.md) (every pattern) and `summary.csv` (with
ms/step, the measured RTT and the CPU per step of each process), the 10 Gbit/s run in
[`data/2026-12-18/10gbit/`](data/2026-12-18/10gbit/); graphs in [`graphs/`](graphs/), drawn by `plot.py` from the
1 Gbit/s run. The earlier runs stay in their directories: 0.8.2 of 2026-12-13 in
[`data/2026-12-13/`](data/2026-12-13/), 0.8.0 in [`data/2026-12-11/`](data/2026-12-11/) (uncapped loopback, no
proxy at 0 ms), 0.7.3 in [`data/2026-12-09/`](data/2026-12-09/) and 0.7.1 in [`data/2026-12-07/`](data/2026-12-07/);
[Against 0.8.2](#against-082) compares the newest two. The tables below are the 1 Gbit/s run.

### reflop.capture, loss read every 20 steps (the live suite's method)

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.20 | 156% | 51% | 31% | 17% | 12% | 9% | 7% | 6% | 5% | 5% | 4% | 4% |
| CNN | 0.46 | 96% | 60% | 46% | 30% | 23% | 18% | 15% | 13% | 11% | 10% | 9% | 8% |
| ResNet-18 | 3.42 | 96% | 89% | 84% | 74% | 66% | 61% | 56% | 52% | 48% | 45% | 42% | 39% |
| U-Net | 4.10 | 92% | 87% | 83% | 75% | 69% | 64% | 59% | 55% | 51% | 48% | 46% | 43% |
| LSTM | 0.62 | 44% | 38% | 33% | 26% | 21% | 18% | 16% | 14% | 13% | 11% | 10% | 10% |
| GRU | 0.51 | 37% | 31% | 26% | 21% | 18% | 15% | 13% | 11% | 10% | 9% | 9% | 8% |
| BiLSTM | 1.24 | 52% | 47% | 42% | 36% | 32% | 28% | 25% | 23% | 21% | 19% | 18% | 17% |
| Attention | 0.93 | 99% | 78% | 64% | 47% | 38% | 31% | 27% | 23% | 21% | 19% | 17% | 15% |
| GPT | 5.22 | 97% | 93% | 89% | 83% | 77% | 71% | 67% | 63% | 59% | 56% | 53% | 50% |
| LoRA MLP | 0.46 | 192% | 92% | 61% | 36% | 26% | 20% | 17% | 14% | 12% | 11% | 10% | 9% |
| Autoencoder | 0.30 | 122% | 58% | 36% | 24% | 17% | 13% | 11% | 9% | 8% | 7% | 6% | 6% |

### eager, loss read every 20 steps

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.20 | 12% | 10% | 9% | 7% | 6% | 5% | 5% | 4% | 4% | 3% | 3% | 3% |
| CNN | 0.46 | 15% | 14% | 13% | 11% | 9% | 9% | 8% | 8% | 7% | 6% | 6% | 6% |
| ResNet-18 | 3.42 | 28% | 27% | 27% | 26% | 26% | 24% | 23% | 22% | 22% | 21% | 21% | 20% |
| U-Net | 4.10 | 43% | 39% | 41% | 39% | 38% | 36% | 34% | 32% | 32% | 30% | 29% | 28% |
| LSTM | 0.62 | 29% | 26% | 22% | 19% | 16% | 14% | 13% | 12% | 11% | 10% | 9% | 9% |
| GRU | 0.51 | 24% | 21% | 19% | 16% | 14% | 12% | 11% | 10% | 9% | 8% | 8% | 7% |
| BiLSTM | 1.24 | 39% | 35% | 33% | 29% | 26% | 23% | 21% | 20% | 18% | 17% | 16% | 15% |
| Attention | 0.93 | 12% | 12% | 11% | 11% | 10% | 10% | 9% | 9% | 8% | 8% | 8% | 7% |
| GPT | 5.22 | 39% | 39% | 39% | 37% | 35% | 35% | 32% | 32% | 32% | 30% | 30% | 28% |
| LoRA MLP | 0.46 | 15% | 14% | 13% | 11% | 10% | 9% | 8% | 8% | 7% | 6% | 6% | 6% |
| Autoencoder | 0.30 | 17% | 16% | 13% | 11% | 9% | 8% | 7% | 6% | 6% | 5% | 5% | 4% |

### Loss read after every step

reflop.capture:

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.21 | 56% | 4% | 2% | 1% | 1% | 1% | 0% | 0% | 0% | 0% | 0% | 0% |
| CNN | 0.55 | 57% | 9% | 5% | 3% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| ResNet-18 | 3.61 | 68% | 34% | 23% | 14% | 10% | 8% | 6% | 5% | 5% | 4% | 4% | 3% |
| U-Net | 4.14 | 77% | 39% | 26% | 16% | 11% | 9% | 7% | 6% | 5% | 5% | 4% | 4% |
| LSTM | 0.69 | 38% | 10% | 6% | 3% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% |
| GRU | 0.53 | 30% | 8% | 4% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| BiLSTM | 1.31 | 45% | 16% | 10% | 6% | 4% | 3% | 2% | 2% | 2% | 2% | 1% | 1% |
| Attention | 0.99 | 64% | 14% | 8% | 4% | 3% | 2% | 2% | 2% | 1% | 1% | 1% | 1% |
| GPT | 5.32 | 83% | 46% | 32% | 19% | 14% | 11% | 9% | 8% | 7% | 6% | 5% | 5% |
| LoRA MLP | 0.49 | 92% | 8% | 4% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 0% |
| Autoencoder | 0.32 | 68% | 6% | 3% | 2% | 1% | 1% | 1% | 1% | 0% | 0% | 0% | 0% |

eager:

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.21 | 11% | 3% | 2% | 1% | 1% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| CNN | 0.55 | 14% | 6% | 4% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| ResNet-18 | 3.61 | 21% | 17% | 13% | 9% | 7% | 6% | 5% | 5% | 4% | 4% | 3% | 3% |
| U-Net | 4.14 | 29% | 21% | 16% | 11% | 9% | 7% | 6% | 5% | 5% | 4% | 4% | 4% |
| LSTM | 0.69 | 18% | 8% | 5% | 3% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% |
| GRU | 0.53 | 14% | 6% | 4% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% | 0% |
| BiLSTM | 1.31 | 22% | 12% | 8% | 5% | 4% | 3% | 2% | 2% | 2% | 1% | 1% | 1% |
| Attention | 0.99 | 11% | 7% | 5% | 3% | 2% | 2% | 2% | 1% | 1% | 1% | 1% | 1% |
| GPT | 5.32 | 28% | 21% | 19% | 13% | 10% | 9% | 8% | 7% | 6% | 5% | 5% | 4% |
| LoRA MLP | 0.49 | 14% | 5% | 3% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% | 0% |
| Autoencoder | 0.32 | 15% | 4% | 3% | 1% | 1% | 1% | 1% | 0% | 0% | 0% | 0% | 0% |

The loss-read-every-100-steps tables are in `data/2026-12-18/1gbit/summary.md`.

### What the numbers say

- **Each read of a value costs exactly one round trip, and nothing else does.** For every workload, mode and
  read pattern, the step time fits loopback step time + RTT/N, where N is the steps per read: a straight line
  through the measured round trips has a slope times N of 1.00-1.01 for N = 1 and 1.00-1.03 for N = 20
  (captured; eager 1.01-1.02 and 0.96-1.01). With N = 100 a round trip adds at most 1 ms per step, about the
  size of the noise, and the slope ranges 0.36-1.10. Steps between reads are fully pipelined: the Guest never
  waits for the server on its own.
- So a Guest keeps half of its loopback speed at RTT = N × (loopback ms/step). With a read every 20 steps
  (captured): MLP 3, CNN 10, ResNet-18 71, U-Net 89, LSTM 28, GRU 28, BiLSTM 48, Attention 19, GPT 107,
  LoRA MLP 5, Autoencoder 5 ms.
- **Reading the loss every step makes any real network the bottleneck.** At 5 ms, captured steps keep 4-46 %;
  the step becomes roughly one RTT. Reading every 20 or 100 steps, or reading a few steps late with
  `reflop.fetch_async`, avoids most of that cost.
- **Large-compute models hold up best.** Captured GPT, ResNet-18 and U-Net keep 74-83 % at 20 ms and 39-50 % at
  100 ms when the loss is read every 20 steps (76-83 % at 100 ms when read every 100 steps). Small models (MLP,
  autoencoder, CNN, LoRA) take well under 1 ms per step natively, so even 5 ms per 20 steps halves them.
- **Eager mode is bounded by the Guest, not the link.** Eager steps keep 12-43 % even on loopback, and the curve
  is flat: the client's per-operation recording dominates (see `../overhead-breakdown`). Extra latency
  barely shows until the RTT/N term grows to the size of that cost.
- **On loopback, captured steps of the small models beat native** (read every 20 steps: MLP 156 %, LoRA MLP
  192 %, autoencoder 122 %): the worker replays the captured step as a CUDA graph, which launches a step of small
  kernels faster than native eager PyTorch. GPT, ResNet-18, attention and the CNN keep 96-99 %. In the 0.8.2 run
  GPT and ResNet-18 were above 100 %, against a slower native baseline ([Against 0.8.2](#against-082)).
- With a read every step, a line fitted against the measured round trip starts -0.17-0.31 ms (captured) and
  -0.13-0.58 ms (eager) away from the loopback point: the proxy's own cost per round trip is inside the measured
  RTT, and little else is left.

### At 10 Gbit/s

The same sweep with the link capped at 10 Gbit/s (`--mbit 10000`), in
[`data/2026-12-18/10gbit/`](data/2026-12-18/10gbit/): 792 cases, no errors, measured round trips 0.05, 5.24,
10.65, 20.78, … 100.67 ms. reFLOP's step times are the same as at 1 Gbit/s. Across the 792 cases the median
difference is 0.0 %; 653 cases are within 2 % and 766 within 5 %. The data stays on the GPU, so little crosses the
link per step, and a faster link changes nothing. The largest differences are short captured steps at 10 ms read
every 20 or 100 steps (MLP 0.21 → 0.32 ms, autoencoder 0.43 → 0.34 ms), where a few hundredths of a millisecond
are a large share.

Unlike in the 0.8.2 runs, the native baselines barely moved between the two sweeps: 8 of 11 within 1 %, the CNN,
LoRA MLP and autoencoder 12 %, 7 % and 3 % slower at 10 Gbit/s. Retained % therefore agrees between the two runs too (captured GPT at
20 ms: 83 % and 82 %).

#### reflop.capture, loss read every 20 steps

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.20 | 168% | 49% | 26% | 17% | 12% | 9% | 7% | 6% | 5% | 5% | 4% | 4% |
| CNN | 0.51 | 100% | 70% | 52% | 34% | 26% | 20% | 17% | 14% | 13% | 11% | 10% | 9% |
| ResNet-18 | 3.40 | 96% | 88% | 83% | 74% | 66% | 60% | 55% | 51% | 48% | 45% | 42% | 39% |
| U-Net | 4.09 | 92% | 87% | 82% | 74% | 68% | 63% | 59% | 55% | 51% | 48% | 46% | 43% |
| LSTM | 0.62 | 44% | 37% | 33% | 26% | 21% | 18% | 16% | 14% | 13% | 11% | 10% | 10% |
| GRU | 0.51 | 35% | 31% | 27% | 21% | 17% | 15% | 13% | 11% | 10% | 9% | 8% | 8% |
| BiLSTM | 1.24 | 51% | 46% | 42% | 36% | 32% | 28% | 25% | 23% | 21% | 19% | 18% | 17% |
| Attention | 0.92 | 98% | 77% | 64% | 47% | 38% | 31% | 26% | 23% | 21% | 18% | 17% | 15% |
| GPT | 5.21 | 97% | 93% | 89% | 82% | 76% | 71% | 66% | 62% | 59% | 56% | 53% | 50% |
| LoRA MLP | 0.49 | 208% | 99% | 66% | 39% | 28% | 22% | 18% | 15% | 13% | 11% | 10% | 9% |
| Autoencoder | 0.31 | 126% | 60% | 40% | 24% | 17% | 14% | 11% | 9% | 8% | 7% | 6% | 6% |

#### eager, loss read every 20 steps

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.20 | 12% | 10% | 8% | 7% | 6% | 5% | 5% | 4% | 4% | 3% | 3% | 3% |
| CNN | 0.51 | 16% | 16% | 14% | 13% | 11% | 10% | 9% | 8% | 8% | 7% | 7% | 6% |
| ResNet-18 | 3.40 | 28% | 28% | 27% | 26% | 25% | 24% | 22% | 23% | 21% | 21% | 20% | 20% |
| U-Net | 4.09 | 42% | 43% | 40% | 40% | 37% | 36% | 35% | 33% | 32% | 31% | 29% | 29% |
| LSTM | 0.62 | 29% | 25% | 23% | 19% | 17% | 15% | 13% | 12% | 11% | 10% | 9% | 9% |
| GRU | 0.51 | 22% | 21% | 19% | 16% | 14% | 12% | 11% | 10% | 9% | 8% | 8% | 7% |
| BiLSTM | 1.24 | 38% | 35% | 33% | 29% | 26% | 24% | 21% | 20% | 19% | 17% | 16% | 15% |
| Attention | 0.92 | 12% | 12% | 12% | 11% | 10% | 9% | 9% | 9% | 8% | 8% | 7% | 7% |
| GPT | 5.21 | 39% | 38% | 39% | 36% | 36% | 34% | 33% | 33% | 31% | 30% | 30% | 29% |
| LoRA MLP | 0.49 | 17% | 15% | 14% | 12% | 11% | 10% | 9% | 8% | 8% | 7% | 7% | 6% |
| Autoencoder | 0.31 | 18% | 16% | 14% | 11% | 10% | 8% | 7% | 7% | 6% | 5% | 5% | 5% |

#### Loss read after every step

reflop.capture:

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.22 | 66% | 4% | 2% | 1% | 1% | 1% | 0% | 0% | 0% | 0% | 0% | 0% |
| CNN | 0.56 | 59% | 9% | 5% | 3% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| ResNet-18 | 3.61 | 70% | 34% | 23% | 14% | 10% | 8% | 6% | 5% | 5% | 4% | 4% | 3% |
| U-Net | 4.13 | 76% | 39% | 26% | 16% | 11% | 9% | 7% | 6% | 5% | 5% | 4% | 4% |
| LSTM | 0.69 | 39% | 10% | 6% | 3% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% |
| GRU | 0.53 | 31% | 7% | 4% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| BiLSTM | 1.31 | 44% | 16% | 10% | 5% | 4% | 3% | 2% | 2% | 2% | 2% | 1% | 1% |
| Attention | 1.00 | 68% | 15% | 8% | 4% | 3% | 2% | 2% | 2% | 1% | 1% | 1% | 1% |
| GPT | 5.31 | 83% | 46% | 31% | 19% | 14% | 11% | 9% | 8% | 7% | 6% | 5% | 5% |
| LoRA MLP | 0.51 | 101% | 9% | 5% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 0% |
| Autoencoder | 0.37 | 82% | 6% | 3% | 2% | 1% | 1% | 1% | 1% | 1% | 0% | 0% | 0% |

eager:

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.22 | 11% | 3% | 2% | 1% | 1% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| CNN | 0.56 | 14% | 6% | 4% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| ResNet-18 | 3.61 | 21% | 16% | 13% | 9% | 7% | 6% | 5% | 5% | 4% | 4% | 3% | 3% |
| U-Net | 4.13 | 28% | 21% | 17% | 11% | 9% | 7% | 6% | 5% | 5% | 4% | 4% | 4% |
| LSTM | 0.69 | 18% | 8% | 5% | 3% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% |
| GRU | 0.53 | 14% | 6% | 4% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% | 0% |
| BiLSTM | 1.31 | 22% | 12% | 8% | 5% | 3% | 3% | 2% | 2% | 2% | 1% | 1% | 1% |
| Attention | 1.00 | 11% | 7% | 5% | 3% | 2% | 2% | 2% | 1% | 1% | 1% | 1% | 1% |
| GPT | 5.31 | 28% | 22% | 18% | 13% | 11% | 9% | 7% | 7% | 6% | 5% | 5% | 4% |
| LoRA MLP | 0.51 | 15% | 6% | 3% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% | 0% |
| Autoencoder | 0.37 | 18% | 5% | 3% | 2% | 1% | 1% | 1% | 1% | 0% | 0% | 0% | 0% |

The loss-read-every-100-steps tables are in `data/2026-12-18/10gbit/summary.md`.

### Against 0.8.2

Same machine, runtime, method and settings as the 2026-12-13 run of 0.8.2, both at 1 Gbit/s through the proxy.
Compare milliseconds, not retained %, since the native baseline moved too.

- **reFLOP's own steps are the same or a little faster.** Captured, on loopback, read every 20 steps: GPT
  5.63 → 5.36 ms, ResNet-18 3.80 → 3.57, U-Net 4.73 → 4.46, BiLSTM 2.50 → 2.41, LSTM 1.49 → 1.40, GRU 1.46 → 1.40,
  attention 0.99 → 0.94, CNN 0.514 → 0.478, LoRA MLP 0.257 → 0.239, autoencoder 0.262 → 0.247, MLP 0.121 → 0.127.
  Eager, same pattern: within 7 % either way (GPT 13.2 → 13.3 ms, ResNet-18 12.3 → 12.2, U-Net 9.89 → 9.48,
  BiLSTM 3.39 → 3.17; LoRA MLP 2.87 → 3.06 and the autoencoder 1.71 → 1.80 are the two that got more than 2 % slower). Across
  all 792 cases the median change is −0.2 %; 453 are within 2 % and 685 within 5 %.
- **Native PyTorch ran 7-14 % faster** on every workload (GPT 5.99 → 5.22 ms, ResNet-18 3.94 → 3.42, U-Net
  4.70 → 4.10). The native side did not change: same runtime, driver and scripts. The cause is not known. The
  0.8.2 sweep's baselines were already 6-11 % slower than 0.8.0's (its README called it drift), but native was
  also slower in runs at about this run's load: the 0.8.2 10 Gbit/s sweep (load 0.6-1.3, GPT 5.55 ms) and the
  0.8.0 run (GPT 5.45 ms), so load alone does not explain it. Whatever sped up native eager PyTorch, a captured
  reFLOP step, which replays a CUDA graph, gained less from it.
- **So the time reFLOP adds over native grew on paper for the GPU-heavy models**, though their reFLOP steps got
  faster: captured at 20 ms, ResNet-18 0.89 → 1.19 ms, U-Net 1.02 → 1.34, GPT 0.81 → 1.11; the other workloads
  moved by 0.10 ms or less. That follows the 0.8.2 sweep's slow native baseline, not reFLOP: the overhead
  breakdown, which measures native in the same run at 5 ms, has the same loss for all three under 0.8.2 and 0.9.0
  (GPT 0.36 → 0.37 ms, ResNet-18 0.41 → 0.41, U-Net 0.60 → 0.60). It is also why the README's chart shows GPT,
  U-Net and ResNet-18 a few points lower than the 0.8.2 chart (GPT 88 → 83 % at 20 ms).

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
