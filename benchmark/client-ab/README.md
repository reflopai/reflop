# Eager client A/B between two releases

Does a newer Guest client make eager training steps slower? The [overhead breakdown](../overhead-breakdown/README.md)
shows that an eager step is almost all Guest time (recording each operation, and PyTorch's own work around it), so a
cost added to the client's per-operation path shows up directly in the step time. This study times the same eager
steps with two releases of the client, side by side.

[Results](#results) are at the bottom.

## Running it

```sh
make build && ./benchmark/setup.sh            # bin/reflopd must be built from the newer release
benchmark/.venv/bin/python benchmark/client-ab/ab.py --old 0.8.2 --new 0.9.0                 # 12 rounds, ~15 min
benchmark/.venv/bin/python benchmark/client-ab/ab.py --old 0.8.2 --new 0.9.0 --rounds 2 --workloads gpt,lstm
benchmark/.venv/bin/python benchmark/client-ab/report.py benchmark/client-ab/data/<date>    # README tables, graphs/
                                                     # --note "..." adds a line about the run to the Guest CPU graph
```

Same requirements and safety rules as `../per-latency` (an installed reflopd runtime, an idle GPU, throwaway daemons
and client homes; `lab.py` is shared). `ab.py` installs each client from PyPI with `--no-deps` into
`cache/client-ab/reflop-<version>/` and builds the older reflopd from its release tag (needs Go). Output goes to
`results/<time>/` (gitignored): `results.jsonl` (one row per workload, variant and round), `run.json` and `log.txt`.
Publish a run by copying `results.jsonl` and `run.json` to `data/<date>/`.

## Method

| Variant | Client | reflopd and worker |
|---|---|---|
| old | the older release from PyPI | built from the older release's tag |
| new | the newer release from PyPI | this checkout's `bin/reflopd` |
| new-control | the newer release again | the same daemon as "new" |

- **Same everything else.** Every variant runs `../per-latency/guest.py` with the same Python, PyTorch and benchmark
  code; only the `reflop` package differs (its directory is put first on `PYTHONPATH`). The two releases declare
  the same dependencies apart from the PyTorch floor.
- **A daemon per release.** Each client talks to a throwaway reflopd of its own release on loopback, without a
  proxy. A 0.8.2 client cannot use a newer reflopd: it refuses the fields that 0.8.6 added to `DeviceInfo`
  ("server message has unknown fields"). The step time therefore includes each release's own worker; the worker's
  and reflopd's CPU per step are reported to show how much that matters.
- **Shuffled rounds and a control.** Every round runs the three variants once, in a new random order, so drift of
  the machine over time lands on all of them. The control repeats the newer client: its spread is the noise of the
  method. A difference counts only when it is larger than the control's and shows in most rounds.
- **Workloads and timing.** The live suite's 11 models, eager, batch 32, SGD with momentum, inputs on the GPU, the
  loss read every 20 steps; 5 warm-up steps, then 5 windows of 20 steps, the median window per case (as in
  `../per-latency`). The Guest's CPU per step is its CPU time over all the timed windows, divided by the steps.
- **Paired changes.** Per workload and round, the change is new / old − 1 (both "new" and "new-control" against
  "old", so 2 × rounds pairs that share each round's "old" run) and the control new-control / new − 1 (rounds
  pairs). Tables and graphs give the median over pairs and the interquartile range; "slower" counts the pairs in
  which the second variant took longer.

## Results

Run 2026-12-18 on the Owner workstation (RTX 5070, Ryzen 9 9950X): client 0.8.2 against 0.9.0 from PyPI, reflopd
0.8.2 built from its tag and 0.9.0 built from the release commit `a9d7690`, runtime `cu132` (PyTorch 2.15.0),
12 rounds, 11 workloads, no errors. Data in [`data/2026-12-18/`](data/2026-12-18/); `report.py` turns it into the
tables below and the graphs in [`graphs/`](graphs/).

![Change of the eager step time from 0.8.2 to 0.9.0, per model, with the 0.9.0-against-0.9.0 control](graphs/step_time_change.png)

### Step time (median window, ms)

| Workload | 0.8.2 | 0.9.0 | 0.9.0 control | 0.8.2 → 0.9.0 | slower | control | slower |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP | 1.628 | 1.746 | 1.680 | +4.9 % [-3.1, +9.0] | 17/24 | -3.3 % [-6.3, +1.6] | 4/12 |
| CNN | 2.960 | 3.033 | 3.050 | +2.9 % [+1.8, +4.0] | 21/24 | +0.1 % [-1.4, +2.3] | 7/12 |
| ResNet-18 | 12.046 | 12.210 | 12.250 | +1.3 % [-0.2, +2.5] | 17/24 | +0.8 % [-0.3, +2.4] | 9/12 |
| U-Net | 9.499 | 9.515 | 9.529 | +0.2 % [-0.8, +1.8] | 12/24 | +0.1 % [-1.6, +1.3] | 6/12 |
| LSTM | 2.099 | 2.217 | 2.242 | +6.2 % [+2.6, +7.6] | 21/24 | +0.9 % [-0.7, +3.4] | 8/12 |
| GRU | 2.058 | 2.114 | 2.161 | +3.4 % [+1.0, +5.3] | 18/24 | +1.2 % [-0.0, +3.0] | 9/12 |
| BiLSTM | 3.166 | 3.257 | 3.245 | +1.9 % [+0.8, +3.5] | 23/24 | +0.0 % [-1.6, +1.7] | 6/12 |
| Attention | 7.488 | 7.586 | 7.634 | +1.4 % [+0.3, +2.3] | 19/24 | +0.7 % [-1.3, +2.1] | 7/12 |
| GPT | 13.029 | 12.974 | 13.139 | +0.6 % [-0.3, +0.8] | 16/24 | +1.5 % [-0.1, +2.4] | 8/12 |
| LoRA MLP | 2.902 | 2.974 | 2.993 | +2.5 % [+0.2, +4.7] | 19/24 | +1.2 % [-0.6, +1.9] | 8/12 |
| Autoencoder | 1.687 | 1.725 | 1.712 | +1.3 % [-1.3, +6.0] | 14/24 | -1.0 % [-3.6, +1.9] | 4/12 |

Median over workloads: 0.8.2 → 0.9.0 +1.9 %, control +0.7 %. "slower" counts the pairs in which the second
variant took longer (24 pairs for the change, 12 for the control); a bracket is the interquartile range.

### Guest CPU per step (ms)

![Change of the Guest's CPU per eager step from 0.8.2 to 0.9.0, per model, with the control](graphs/guest_cpu_change.png)

| Workload | 0.8.2 | 0.9.0 | 0.9.0 control | 0.8.2 → 0.9.0 | slower | control | slower |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP | 1.703 | 1.794 | 1.754 | +4.7 % [-1.1, +9.6] | 17/24 | -1.9 % [-5.0, -0.4] | 2/12 |
| CNN | 2.966 | 3.049 | 3.064 | +2.3 % [+1.1, +4.7] | 21/24 | +0.6 % [-2.2, +1.7] | 8/12 |
| ResNet-18 | 12.727 | 12.856 | 12.882 | +1.1 % [+0.5, +2.4] | 20/24 | +1.0 % [-0.8, +2.3] | 7/12 |
| U-Net | 10.079 | 9.395 | 9.359 | -7.3 % [-8.4, -6.2] | 0/24 | -0.8 % [-1.3, +0.5] | 4/12 |
| LSTM | 2.076 | 2.997 | 2.998 | +44.7 % [+41.6, +48.2] | 24/24 | +0.6 % [-0.9, +3.1] | 7/12 |
| GRU | 2.022 | 2.117 | 2.119 | +4.9 % [+1.7, +7.8] | 22/24 | +0.2 % [-2.7, +2.5] | 6/12 |
| BiLSTM | 3.108 | 3.212 | 3.174 | +2.8 % [+1.2, +4.4] | 21/24 | +0.1 % [-1.7, +0.8] | 7/12 |
| Attention | 7.478 | 7.602 | 7.639 | +1.5 % [+0.2, +2.6] | 20/24 | +0.6 % [-0.9, +1.7] | 7/12 |
| GPT | 13.603 | 13.610 | 13.740 | +0.4 % [-0.5, +1.6] | 14/24 | +1.1 % [-0.4, +2.8] | 8/12 |
| LoRA MLP | 2.944 | 3.012 | 3.017 | +2.2 % [+0.8, +3.8] | 20/24 | +1.0 % [-0.3, +1.4] | 9/12 |
| Autoencoder | 1.709 | 1.739 | 1.751 | +1.1 % [-1.3, +5.3] | 14/24 | -0.1 % [-1.1, +2.1] | 6/12 |

Median over workloads: 0.8.2 → 0.9.0 +2.2 %, control +0.6 %.

### What the numbers say

- **0.9.0's eager client is about 1-6 % slower than 0.8.2's on short steps** (median over workloads +1.9 %,
  control +0.7 %). The step time rose for LSTM (+6.2 %), GRU (+3.4 %), CNN (+2.9 %), LoRA MLP (+2.5 %), BiLSTM
  (+1.9 %) and attention (+1.4 %), in 18-23 of 24 pairs (12 rounds; each round's 0.8.2 run is used twice), while
  the control stayed within about ±1 % and was slower in about half of its 12. GPT, U-Net and ResNet-18, whose steps
  are 9-13 ms, moved by about as much as the control (the interquartile ranges overlap). MLP and the autoencoder
  (under 2 ms) are too noisy to call.
- **The cost is in the Guest, not the server.** The worker's CPU per step is within ±1.4 % between the releases
  for every workload but MLP (−5 %), and reflopd's moves by 0.02 ms or less. The Guest's own CPU rose by the same
  1-5 % on the workloads whose step time rose.
- **The LSTM (+45 %) and U-Net (−7 %) Guest CPU rows are one garbage collection.** All workloads run in one Guest
  process, one after another. With 0.9.0, a full (generation-2) collection of the roughly 340,000 objects left by
  the earlier sessions lands inside the LSTM case's timed windows: measured separately, it took 79 ms, which spread
  over the 100 timed steps is +0.8-0.9 ms per step. With 0.8.2 it fell in the U-Net case instead, one case
  earlier. The median window, and so the step time, does not include it, which is why the step time moves by only
  6 % and 0 %. Why the collection lands one case later under 0.9.0 was not measured; it is not a per-step cost.
- Next: profile the eager recording path of the two clients on CNN and LSTM to find where the extra 1-3 % goes.
  `CHANGELOG.md` lists what changed on that path between 0.8.2 and 0.9.0.
