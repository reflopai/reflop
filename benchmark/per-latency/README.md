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

Run 2026-12-25 on the Owner workstation: RTX 5070 (driver 595.71.05), Ryzen 9 9950X, reFLOP 0.9.8, client and
reflopd both built from `f680f68` (`main` just before the 0.9.8 release, with the version already raised), runtime
`cu132` (PyTorch 2.15.0). Every point, loopback included, went through the delay proxy with the link capped at
1 Gbit/s (`--mbit 1000 --bdp-window`), then again at 10 Gbit/s (`--mbit 10000`, [below](#at-10-gbits)).
11 workloads × 2 modes × 3 read patterns × 12 round trips = 792 cases per run, no errors and no other process on
the GPU. The measured round trips were 0.05, 5.36, 11.17, 21.15, … 101.21 ms (medians). The tables are in
[`data/2026-12-25/1gbit/summary.md`](data/2026-12-25/1gbit/summary.md) (every pattern) and `summary.csv` (with
ms/step, the measured RTT and the CPU per step of each process), the 10 Gbit/s run in
[`data/2026-12-25/10gbit/`](data/2026-12-25/10gbit/); graphs in [`graphs/`](graphs/), drawn by `plot.py` from the
1 Gbit/s run. The earlier runs stay in their directories: 0.9.0 of 2026-12-18 in
[`data/2026-12-18/`](data/2026-12-18/), 0.8.2 in [`data/2026-12-13/`](data/2026-12-13/), 0.8.0 in
[`data/2026-12-11/`](data/2026-12-11/) (uncapped loopback, no proxy at 0 ms), 0.7.3 in
[`data/2026-12-09/`](data/2026-12-09/) and 0.7.1 in [`data/2026-12-07/`](data/2026-12-07/);
[Against 0.9.0](#against-090) compares the newest two. The tables below are the 1 Gbit/s run.

### reflop.capture, loss read every 20 steps (the live suite's method)

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.21 | 158% | 56% | 33% | 19% | 13% | 10% | 8% | 7% | 6% | 5% | 5% | 4% |
| CNN | 0.51 | 103% | 69% | 51% | 34% | 26% | 20% | 17% | 14% | 12% | 11% | 10% | 9% |
| ResNet-18 | 3.36 | 95% | 89% | 83% | 74% | 66% | 60% | 55% | 51% | 47% | 44% | 41% | 39% |
| U-Net | 4.03 | 92% | 87% | 82% | 75% | 68% | 63% | 58% | 54% | 51% | 48% | 45% | 43% |
| LSTM | 0.61 | 45% | 37% | 33% | 26% | 21% | 18% | 15% | 14% | 12% | 11% | 10% | 10% |
| GRU | 0.50 | 36% | 30% | 26% | 21% | 17% | 15% | 13% | 11% | 10% | 9% | 8% | 8% |
| BiLSTM | 1.22 | 51% | 47% | 42% | 36% | 31% | 28% | 25% | 23% | 21% | 19% | 18% | 16% |
| Attention | 0.88 | 97% | 75% | 62% | 46% | 36% | 30% | 25% | 22% | 20% | 18% | 16% | 15% |
| GPT | 5.11 | 96% | 93% | 88% | 81% | 75% | 70% | 65% | 62% | 58% | 55% | 52% | 50% |
| LoRA MLP | 0.42 | 170% | 84% | 56% | 33% | 24% | 18% | 15% | 13% | 11% | 10% | 9% | 8% |
| Autoencoder | 0.26 | 103% | 51% | 34% | 20% | 15% | 11% | 9% | 8% | 7% | 6% | 5% | 5% |

### eager, loss read every 20 steps

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.21 | 13% | 11% | 9% | 8% | 7% | 6% | 5% | 5% | 4% | 4% | 3% | 3% |
| CNN | 0.51 | 18% | 16% | 15% | 13% | 11% | 10% | 9% | 8% | 8% | 7% | 7% | 6% |
| ResNet-18 | 3.36 | 29% | 28% | 27% | 27% | 25% | 24% | 23% | 23% | 22% | 22% | 21% | 20% |
| U-Net | 4.03 | 45% | 43% | 43% | 40% | 37% | 37% | 34% | 33% | 32% | 30% | 30% | 29% |
| LSTM | 0.61 | 29% | 27% | 23% | 20% | 17% | 15% | 14% | 12% | 11% | 10% | 9% | 9% |
| GRU | 0.50 | 25% | 22% | 19% | 17% | 14% | 13% | 11% | 10% | 9% | 8% | 8% | 7% |
| BiLSTM | 1.22 | 39% | 37% | 33% | 29% | 26% | 24% | 22% | 20% | 19% | 17% | 16% | 15% |
| Attention | 0.88 | 12% | 12% | 11% | 11% | 10% | 9% | 9% | 8% | 8% | 8% | 7% | 7% |
| GPT | 5.11 | 40% | 38% | 39% | 37% | 34% | 35% | 33% | 33% | 31% | 30% | 30% | 29% |
| LoRA MLP | 0.42 | 14% | 13% | 12% | 11% | 10% | 9% | 8% | 7% | 6% | 6% | 6% | 5% |
| Autoencoder | 0.26 | 16% | 14% | 12% | 10% | 8% | 7% | 6% | 6% | 5% | 5% | 4% | 4% |

### Loss read after every step

reflop.capture:

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.24 | 67% | 4% | 2% | 1% | 1% | 1% | 0% | 0% | 0% | 0% | 0% | 0% |
| CNN | 0.54 | 59% | 9% | 5% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| ResNet-18 | 3.56 | 68% | 35% | 23% | 13% | 10% | 8% | 6% | 5% | 5% | 4% | 4% | 3% |
| U-Net | 4.08 | 77% | 37% | 25% | 15% | 11% | 9% | 7% | 6% | 5% | 5% | 4% | 4% |
| LSTM | 0.68 | 40% | 10% | 6% | 3% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% |
| GRU | 0.52 | 32% | 8% | 4% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 0% |
| BiLSTM | 1.30 | 46% | 16% | 10% | 5% | 4% | 3% | 2% | 2% | 2% | 2% | 1% | 1% |
| Attention | 0.95 | 64% | 14% | 8% | 4% | 3% | 2% | 2% | 2% | 1% | 1% | 1% | 1% |
| GPT | 5.19 | 84% | 46% | 30% | 19% | 14% | 11% | 9% | 8% | 7% | 6% | 5% | 5% |
| LoRA MLP | 0.43 | 85% | 7% | 4% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 0% | 0% |
| Autoencoder | 0.32 | 63% | 6% | 3% | 1% | 1% | 1% | 1% | 1% | 0% | 0% | 0% | 0% |

eager:

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.24 | 12% | 3% | 2% | 1% | 1% | 1% | 0% | 0% | 0% | 0% | 0% | 0% |
| CNN | 0.54 | 15% | 6% | 4% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| ResNet-18 | 3.56 | 21% | 16% | 13% | 9% | 7% | 6% | 5% | 4% | 4% | 4% | 3% | 3% |
| U-Net | 4.08 | 29% | 21% | 16% | 11% | 9% | 7% | 6% | 5% | 5% | 4% | 4% | 3% |
| LSTM | 0.68 | 18% | 7% | 5% | 3% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| GRU | 0.52 | 14% | 6% | 4% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% | 0% |
| BiLSTM | 1.30 | 22% | 12% | 8% | 5% | 3% | 3% | 2% | 2% | 2% | 1% | 1% | 1% |
| Attention | 0.95 | 11% | 7% | 5% | 3% | 2% | 2% | 2% | 1% | 1% | 1% | 1% | 1% |
| GPT | 5.19 | 28% | 22% | 18% | 13% | 10% | 8% | 7% | 6% | 6% | 5% | 5% | 4% |
| LoRA MLP | 0.43 | 13% | 5% | 3% | 2% | 1% | 1% | 1% | 1% | 1% | 0% | 0% | 0% |
| Autoencoder | 0.32 | 15% | 4% | 3% | 1% | 1% | 1% | 1% | 0% | 0% | 0% | 0% | 0% |

The loss-read-every-100-steps tables are in `data/2026-12-25/1gbit/summary.md`.

### What the numbers say

- **Each read of a value costs exactly one round trip, and nothing else does.** For every workload, mode and
  read pattern, the step time fits loopback step time + RTT/N, where N is the steps per read: a straight line
  through the measured round trips has a slope times N of 1.00-1.01 for N = 1 and 1.00-1.02 for N = 20
  (captured; eager 1.01-1.02 and 0.97-1.02). With N = 100 a round trip adds at most 1 ms per step, about the
  size of the noise, and the slope ranges 0.69-1.12. Steps between reads are fully pipelined: the Guest never
  waits for the server on its own.
- So a Guest keeps half of its loopback speed at RTT = N × (loopback ms/step). With a read every 20 steps
  (captured): MLP 3, CNN 10, ResNet-18 71, U-Net 88, LSTM 27, GRU 28, BiLSTM 48, Attention 18, GPT 106,
  LoRA MLP 5, Autoencoder 5 ms.
- **Reading the loss every step makes any real network the bottleneck.** At 5 ms, captured steps keep 4-46 %;
  the step becomes roughly one RTT. Reading every 20 or 100 steps, or reading a few steps late with
  `reflop.fetch_async`, avoids most of that cost.
- **Large-compute models hold up best.** Captured GPT, ResNet-18 and U-Net keep 74-81 % at 20 ms and 39-50 % at
  100 ms when the loss is read every 20 steps (76-83 % at 100 ms when read every 100 steps). Small models (MLP,
  autoencoder, CNN, LoRA) take about half a millisecond or less per step natively, so they keep only 19-34 % at
  20 ms.
- **Eager mode is bounded by the Guest, not the link.** Eager steps keep 12-45 % even on loopback, and the curve
  is flat: the client's per-operation recording dominates (see `../overhead-breakdown`). Extra latency
  barely shows until the RTT/N term grows to the size of that cost.
- **On loopback, captured steps of the small models beat native** (read every 20 steps: MLP 158 %, LoRA MLP
  170 %, autoencoder and CNN 103 %): the worker replays the captured step as a CUDA graph, which launches a step of
  small kernels faster than native eager PyTorch. GPT, ResNet-18 and attention keep 95-97 %.
- With a read every step, a line fitted against the measured round trip starts -0.46-0.18 ms (captured) and
  -0.18-0.70 ms (eager) away from the loopback point: the proxy's own cost per round trip is inside the measured
  RTT, and little else is left.

### At 10 Gbit/s

The same sweep with the link capped at 10 Gbit/s (`--mbit 10000`), in
[`data/2026-12-25/10gbit/`](data/2026-12-25/10gbit/): 792 cases, no errors, measured round trips 0.05, 5.26,
11.09, 21.20, … 101.22 ms. reFLOP's step times are the same as at 1 Gbit/s. Across the 792 cases the median
difference is 0.0 %; 675 cases are within 2 % and 774 within 5 %. The data stays on the GPU, so little crosses the
link per step, and a faster link changes nothing. The largest differences are short steps on loopback (captured
MLP with a read every step 0.35 → 0.32 ms), where a few hundredths of a millisecond are a large share.

The native baselines agree too: 9 of 11 within 2 %, the CNN and MLP 12 % and 8 % faster at 10 Gbit/s. Those two
therefore keep less there on paper (captured CNN on loopback: 103 % and 91 %), with the same reFLOP step.

#### reflop.capture, loss read every 20 steps

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.20 | 153% | 52% | 31% | 17% | 12% | 9% | 7% | 6% | 5% | 5% | 4% | 4% |
| CNN | 0.44 | 91% | 61% | 45% | 30% | 22% | 18% | 14% | 12% | 11% | 10% | 9% | 8% |
| ResNet-18 | 3.36 | 94% | 89% | 83% | 73% | 66% | 60% | 55% | 51% | 47% | 44% | 42% | 39% |
| U-Net | 4.03 | 92% | 87% | 82% | 74% | 68% | 63% | 58% | 54% | 51% | 48% | 45% | 43% |
| LSTM | 0.61 | 45% | 38% | 32% | 26% | 21% | 18% | 16% | 14% | 12% | 11% | 10% | 10% |
| GRU | 0.50 | 35% | 29% | 26% | 20% | 17% | 15% | 13% | 11% | 10% | 9% | 8% | 8% |
| BiLSTM | 1.22 | 51% | 46% | 42% | 36% | 31% | 28% | 25% | 23% | 21% | 19% | 18% | 16% |
| Attention | 0.88 | 95% | 75% | 62% | 46% | 36% | 30% | 25% | 22% | 20% | 18% | 16% | 15% |
| GPT | 5.11 | 97% | 92% | 88% | 81% | 75% | 70% | 66% | 62% | 59% | 55% | 52% | 50% |
| LoRA MLP | 0.42 | 181% | 85% | 56% | 34% | 24% | 18% | 15% | 13% | 11% | 10% | 9% | 8% |
| Autoencoder | 0.26 | 104% | 51% | 34% | 20% | 15% | 11% | 9% | 8% | 7% | 6% | 5% | 5% |

#### eager, loss read every 20 steps

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.20 | 12% | 10% | 9% | 7% | 6% | 5% | 5% | 4% | 4% | 4% | 3% | 3% |
| CNN | 0.44 | 15% | 14% | 13% | 11% | 10% | 9% | 8% | 7% | 7% | 6% | 6% | 5% |
| ResNet-18 | 3.36 | 29% | 28% | 28% | 26% | 26% | 24% | 24% | 23% | 23% | 21% | 21% | 21% |
| U-Net | 4.03 | 43% | 43% | 41% | 39% | 38% | 36% | 34% | 33% | 31% | 30% | 29% | 29% |
| LSTM | 0.61 | 30% | 26% | 22% | 20% | 17% | 15% | 13% | 12% | 11% | 10% | 9% | 9% |
| GRU | 0.50 | 25% | 22% | 19% | 17% | 14% | 12% | 11% | 10% | 9% | 8% | 8% | 7% |
| BiLSTM | 1.22 | 38% | 37% | 33% | 29% | 26% | 24% | 21% | 20% | 18% | 17% | 16% | 15% |
| Attention | 0.88 | 12% | 12% | 11% | 10% | 10% | 9% | 9% | 8% | 8% | 8% | 7% | 7% |
| GPT | 5.11 | 40% | 39% | 39% | 37% | 35% | 35% | 34% | 33% | 32% | 30% | 30% | 29% |
| LoRA MLP | 0.42 | 14% | 14% | 13% | 10% | 9% | 9% | 8% | 7% | 7% | 6% | 6% | 5% |
| Autoencoder | 0.26 | 16% | 14% | 12% | 10% | 8% | 7% | 6% | 5% | 5% | 5% | 4% | 4% |

#### Loss read after every step

reflop.capture:

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.23 | 70% | 4% | 2% | 1% | 1% | 1% | 0% | 0% | 0% | 0% | 0% | 0% |
| CNN | 0.51 | 59% | 8% | 4% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 0% |
| ResNet-18 | 3.56 | 70% | 34% | 22% | 13% | 10% | 8% | 6% | 5% | 5% | 4% | 4% | 3% |
| U-Net | 4.09 | 78% | 39% | 25% | 15% | 11% | 9% | 7% | 6% | 5% | 5% | 4% | 4% |
| LSTM | 0.68 | 42% | 10% | 6% | 3% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% |
| GRU | 0.51 | 31% | 7% | 4% | 2% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 0% |
| BiLSTM | 1.30 | 48% | 16% | 10% | 5% | 4% | 3% | 2% | 2% | 2% | 2% | 1% | 1% |
| Attention | 0.95 | 70% | 14% | 8% | 4% | 3% | 2% | 2% | 2% | 1% | 1% | 1% | 1% |
| GPT | 5.21 | 84% | 43% | 32% | 19% | 14% | 11% | 9% | 8% | 7% | 6% | 5% | 5% |
| LoRA MLP | 0.43 | 93% | 7% | 4% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 0% | 0% |
| Autoencoder | 0.28 | 52% | 5% | 3% | 1% | 1% | 1% | 1% | 0% | 0% | 0% | 0% | 0% |

eager:

| Workload | native ms/step | 0 ms | 5 ms | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 70 ms | 80 ms | 90 ms | 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.23 | 12% | 3% | 2% | 1% | 1% | 1% | 0% | 0% | 0% | 0% | 0% | 0% |
| CNN | 0.51 | 14% | 5% | 3% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% | 0% |
| ResNet-18 | 3.56 | 22% | 16% | 13% | 9% | 7% | 6% | 5% | 4% | 4% | 4% | 3% | 3% |
| U-Net | 4.09 | 29% | 21% | 16% | 11% | 9% | 7% | 6% | 5% | 5% | 4% | 4% | 4% |
| LSTM | 0.68 | 19% | 8% | 5% | 3% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| GRU | 0.51 | 14% | 6% | 4% | 2% | 1% | 1% | 1% | 1% | 1% | 1% | 1% | 0% |
| BiLSTM | 1.30 | 22% | 12% | 8% | 5% | 3% | 3% | 2% | 2% | 2% | 1% | 1% | 1% |
| Attention | 0.95 | 11% | 7% | 5% | 3% | 2% | 2% | 2% | 1% | 1% | 1% | 1% | 1% |
| GPT | 5.21 | 28% | 23% | 18% | 13% | 10% | 8% | 7% | 6% | 6% | 5% | 5% | 4% |
| LoRA MLP | 0.43 | 12% | 5% | 3% | 2% | 1% | 1% | 1% | 1% | 1% | 0% | 0% | 0% |
| Autoencoder | 0.28 | 14% | 4% | 2% | 1% | 1% | 1% | 1% | 0% | 0% | 0% | 0% | 0% |

The loss-read-every-100-steps tables are in `data/2026-12-25/10gbit/summary.md`.

### Against 0.9.0

Same machine, PyTorch build, method and settings as the 2026-12-18 run of 0.9.0, both at 1 Gbit/s through the
proxy. Compare milliseconds, not retained %, since the native baseline moved too.

- **reFLOP's own captured steps are the same, and its eager steps slightly faster.** Captured steps moved by about
  3 % either way, except the MLP (+8 %, 0.009 ms). Captured, on loopback, read every 20 steps: GPT
  5.36 → 5.31 ms, ResNet-18 3.57 → 3.53, U-Net 4.46 → 4.40, BiLSTM 2.41 → 2.38, LSTM 1.40 → 1.36, GRU 1.40 → 1.41,
  attention 0.94 → 0.91, CNN 0.478 → 0.490, LoRA MLP 0.239 → 0.246, autoencoder 0.247 → 0.250, MLP 0.127 → 0.136.
  Eager, same pattern: 0-11 % faster on every workload (GPT 13.3 → 12.6 ms, ResNet-18 12.2 → 11.6, U-Net
  9.48 → 9.03, autoencoder 1.80 → 1.60). Across all 792 cases the median change is −0.9 % (captured −0.4 %, eager
  −1.9 %); 505 are within 2 % and 727 within 5 %. Run side by side (`../client-ab`),
  the eager client is about 2 % faster.
- **Native PyTorch moved by about as much, both ways.** The long steps got 1-2 % faster (GPT 5.22 → 5.11 ms), the
  short ones moved more: attention −5 %, LoRA MLP −9 % and the autoencoder −14 %, MLP +9 % and the CNN +10 %. Nothing
  on the native side changed (the two runtimes differ only in the `filelock` package), so take this as the noise of
  short steps.
- **The README's chart moves with it.** GPT, ResNet-18 and U-Net stay within 2 points of the 0.9.0 chart. The CNN
  (60 → 69 % at 5 ms) and MLP (51 → 56 %) rose because native was slower in this run, and attention fell
  (78 → 75 %) because it was faster. The time reFLOP adds over native per captured step at 20 ms is the same to
  0.08 ms for every workload (GPT moved most, 1.11 → 1.18 ms).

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
