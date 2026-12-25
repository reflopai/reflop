# Eager client A/B between two releases

Does a newer Guest client make eager training steps slower? The [overhead breakdown](../overhead-breakdown/README.md)
shows that an eager step is almost all Guest time (recording each operation, and PyTorch's own work around it), so a
cost added to the client's per-operation path shows up directly in the step time. This study times the same eager
steps with two releases of the client, side by side.

[Results](#results) are at the bottom.

## Running it

```sh
make build && ./benchmark/setup.sh            # bin/reflopd must be built from the newer release
benchmark/.venv/bin/python benchmark/client-ab/ab.py --old 0.9.0 --new 0.9.8                 # 12 rounds, ~15 min
benchmark/.venv/bin/python benchmark/client-ab/ab.py --old 0.9.0 --new 0.9.8 --rounds 2 --workloads gpt,lstm
benchmark/.venv/bin/python benchmark/client-ab/report.py benchmark/client-ab/data/<date>/<old>-<new>    # README tables, graphs/
                                                     # --note "..." adds a line about the run to the Guest CPU graph
```

Same requirements and safety rules as `../per-latency` (an installed reflopd runtime, an idle GPU, throwaway daemons
and client homes; `lab.py` is shared). `ab.py` installs each client from PyPI with `--no-deps` into
`cache/client-ab/reflop-<version>/` and builds the older reflopd from its release tag (needs Go). Output goes to
`results/<time>/` (gitignored): `results.jsonl` (one row per workload, variant and round), `run.json` and `log.txt`.
Publish a run by copying `results.jsonl` and `run.json` to
`data/<date>/<old>-<new>/`. To test a
release that is not on PyPI yet, install the client from the checkout first:
`uv pip install --python benchmark/.venv/bin/python --target benchmark/cache/client-ab/reflop-<version> --no-deps ./client/python`.

## Method

| Variant | Client | reflopd and worker |
|---|---|---|
| old | the older release from PyPI | built from the older release's tag |
| new | the newer release, from PyPI or this checkout | this checkout's `bin/reflopd` |
| new-control | the newer release again | the same daemon as "new" |

- **Same everything else.** Every variant runs `../per-latency/guest.py` with the same Python, PyTorch and benchmark
  code; only the `reflop` package differs (its directory is put first on `PYTHONPATH`), so both run with the same
  dependencies.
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

Run 2026-12-25 on the Owner workstation (RTX 5070, Ryzen 9 9950X), twice: 0.9.0 against 0.9.8, then 0.8.2 against
0.9.8. The older clients come from PyPI and their reflopd is built from their tags; the 0.9.8 client and reflopd are
built from `f680f68`, `main` just before the release. PyTorch 2.15.0 on every side; each reflopd uses the runtime it
pins, and the two runtimes differ only in the `filelock` package. 12 rounds and 11 workloads per run, no errors. Data
in [`data/2026-12-25/`](data/2026-12-25/); `report.py` turns it into the tables below and, from the 0.9.0 run, the
graphs in [`graphs/`](graphs/).

![Change of the eager step time from 0.9.0 to 0.9.8, per model, with the 0.9.8-against-0.9.8 control](graphs/step_time_change.png)

### 0.9.0 to 0.9.8: step time (median window, ms)

| Workload | 0.9.0 | 0.9.8 | 0.9.8 control | 0.9.0 → 0.9.8 | slower | control | slower |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP | 1.680 | 1.592 | 1.645 | -1.0 % [-5.4, +1.7] | 11/24 | +0.7 % [-4.0, +4.7] | 6/12 |
| CNN | 2.975 | 2.890 | 2.898 | -2.2 % [-3.7, -0.8] | 2/24 | +0.1 % [-1.2, +1.1] | 7/12 |
| ResNet-18 | 11.965 | 11.681 | 11.679 | -2.5 % [-3.5, -0.9] | 5/24 | -0.2 % [-1.9, +2.2] | 5/12 |
| U-Net | 9.273 | 9.200 | 9.173 | -1.0 % [-1.9, -0.4] | 3/24 | -0.4 % [-1.1, +0.1] | 4/12 |
| LSTM | 2.159 | 2.064 | 2.089 | -4.5 % [-7.1, -2.7] | 3/24 | +1.5 % [-0.0, +2.7] | 9/12 |
| GRU | 2.047 | 2.021 | 1.977 | -3.2 % [-3.9, +0.4] | 8/24 | -2.8 % [-4.0, +3.7] | 5/12 |
| BiLSTM | 3.150 | 3.070 | 3.032 | -2.6 % [-4.7, -1.7] | 3/24 | -2.2 % [-3.1, -0.8] | 2/12 |
| Attention | 7.395 | 7.361 | 7.377 | -1.1 % [-1.9, -0.4] | 6/24 | -0.1 % [-1.6, +1.5] | 5/12 |
| GPT | 12.648 | 12.709 | 12.653 | -0.3 % [-1.8, +1.6] | 11/24 | -0.5 % [-2.3, -0.0] | 3/12 |
| LoRA MLP | 2.902 | 2.850 | 2.850 | -1.9 % [-4.0, +0.6] | 9/24 | -0.4 % [-3.1, +2.8] | 6/12 |
| Autoencoder | 1.688 | 1.658 | 1.634 | -2.9 % [-7.5, +0.3] | 7/24 | +0.5 % [-2.5, +2.0] | 7/12 |

Median over workloads: 0.9.0 → 0.9.8 −2.2 %, control −0.2 %. "slower" counts the pairs in which the second
variant took longer (24 pairs for the change, 12 for the control); a bracket is the interquartile range.

### 0.9.0 to 0.9.8: Guest CPU per step (ms)

![Change of the Guest's CPU per eager step from 0.9.0 to 0.9.8, per model, with the control](graphs/guest_cpu_change.png)

| Workload | 0.9.0 | 0.9.8 | 0.9.8 control | 0.9.0 → 0.9.8 | slower | control | slower |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP | 1.729 | 1.684 | 1.729 | -1.1 % [-4.6, +3.6] | 10/24 | +1.6 % [+0.3, +5.7] | 9/12 |
| CNN | 2.994 | 2.915 | 2.924 | -2.6 % [-3.4, -0.8] | 3/24 | +0.3 % [-1.3, +1.3] | 7/12 |
| ResNet-18 | 12.572 | 12.230 | 12.212 | -2.5 % [-4.0, -1.7] | 2/24 | +0.1 % [-1.3, +1.4] | 6/12 |
| U-Net | 9.123 | 8.992 | 8.973 | -1.4 % [-2.2, -0.8] | 2/24 | -0.6 % [-1.5, +0.2] | 4/12 |
| LSTM | 2.913 | 2.032 | 2.040 | -30.2 % [-31.0, -28.6] | 0/24 | +1.6 % [-0.8, +2.4] | 8/12 |
| GRU | 2.037 | 1.998 | 1.962 | -3.0 % [-4.7, -0.4] | 6/24 | -2.3 % [-4.1, -0.3] | 3/12 |
| BiLSTM | 3.100 | 3.011 | 2.980 | -3.4 % [-5.1, -2.5] | 2/24 | -1.1 % [-3.0, +0.7] | 4/12 |
| Attention | 7.396 | 7.352 | 7.382 | -0.8 % [-1.8, -0.0] | 5/24 | +0.5 % [-0.5, +1.8] | 6/12 |
| GPT | 13.257 | 12.467 | 12.423 | -6.4 % [-7.7, -4.5] | 0/24 | -0.5 % [-1.8, +0.3] | 4/12 |
| LoRA MLP | 2.947 | 2.886 | 2.889 | -1.7 % [-2.7, +1.0] | 9/24 | -0.7 % [-1.9, +4.5] | 5/12 |
| Autoencoder | 1.712 | 1.680 | 1.678 | -1.4 % [-5.5, -0.1] | 6/24 | +0.9 % [-0.2, +2.5] | 7/12 |

Median over workloads: 0.9.0 → 0.9.8 −2.5 %, control +0.1 %.

### 0.8.2 to 0.9.8: step time (median window, ms)

| Workload | 0.8.2 | 0.9.8 | 0.9.8 control | 0.8.2 → 0.9.8 | slower | control | slower |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP | 1.558 | 1.624 | 1.648 | +3.0 % [+0.1, +7.2] | 18/24 | -0.8 % [-3.9, +9.7] | 5/12 |
| CNN | 2.844 | 2.882 | 2.929 | +1.4 % [-1.1, +3.1] | 16/24 | +1.8 % [+0.8, +2.4] | 10/12 |
| ResNet-18 | 11.704 | 11.667 | 11.679 | -0.6 % [-1.9, +0.2] | 10/24 | +0.3 % [-1.9, +0.8] | 7/12 |
| U-Net | 9.258 | 9.156 | 9.254 | -0.7 % [-2.1, +0.1] | 8/24 | +1.2 % [-0.1, +3.2] | 7/12 |
| LSTM | 2.023 | 2.077 | 2.047 | +1.3 % [-1.5, +3.8] | 15/24 | -0.5 % [-3.5, +0.9] | 6/12 |
| GRU | 1.988 | 1.981 | 1.984 | +0.2 % [-1.3, +2.0] | 13/24 | -0.7 % [-2.5, +2.5] | 5/12 |
| BiLSTM | 3.042 | 3.043 | 3.107 | -0.4 % [-1.8, +1.6] | 10/24 | +2.2 % [+0.5, +3.3] | 9/12 |
| Attention | 7.333 | 7.310 | 7.319 | -0.0 % [-0.8, +1.3] | 11/24 | -0.2 % [-2.1, +0.8] | 6/12 |
| GPT | 12.694 | 12.668 | 12.682 | +0.0 % [-0.8, +1.1] | 12/24 | -0.2 % [-1.6, +1.3] | 6/12 |
| LoRA MLP | 2.804 | 2.823 | 2.877 | +2.0 % [+0.5, +3.8] | 19/24 | +0.8 % [-1.2, +3.5] | 7/12 |
| Autoencoder | 1.628 | 1.622 | 1.643 | +0.9 % [-2.0, +4.6] | 13/24 | -0.5 % [-1.9, +2.8] | 6/12 |

Median over workloads: 0.8.2 → 0.9.8 +0.2 %, control −0.2 %. Guest CPU: +0.5 %, control +0.3 %.

### What the numbers say

- **0.9.8's eager client is about 2 % faster than 0.9.0's** (median over workloads −2.2 %, control −0.2 %). The step
  time fell for LSTM (−4.5 %), ResNet-18 (−2.5 %), CNN (−2.2 %), attention (−1.1 %) and U-Net (−1.0 %), each slower in
  only 2-6 of 24 pairs. BiLSTM and GRU fell too (−2.6 % and −3.2 %), but their controls moved by almost as much. GPT did
  not change. MLP, LoRA MLP and the autoencoder are too noisy to call.
- **The slowdown of 0.9.0 is gone.** In the run of 2026-12-18, 0.9.0 was 1.9 % slower than 0.8.2 (control +0.7 %):
  LSTM +6.2 %, GRU +3.4 %, CNN +2.9 %. 0.9.8 is level with 0.8.2 (+0.2 %, control −0.2 %). Only LoRA MLP (+2.0 %) and
  MLP (+3.0 %) are slower in 18-19 of 24 pairs, by 0.02-0.07 ms per step.
- **The change is in the Guest.** Its CPU per step fell by 2.5 %. 0.9.1 removed the two
  costs that the earlier run of this study led to, and stopped doing session work on attribute reads (ADR-175; see
  `CHANGELOG.md`). reflopd's CPU fell by a quarter to two thirds on every workload (ResNet-18 0.38 → 0.13 ms, GPT
  0.26 → 0.12), but an eager step does not wait for reflopd. The worker's CPU rose by 0.05 ms per step or less.
- **Do not read the LSTM row of the Guest CPU table (−30 %) as a speedup.** It is most likely one garbage collection:
  all workloads run in one Guest process, and under 0.9.0 a full collection of the earlier sessions' objects falls
  inside the LSTM case (measured separately in the earlier run: 79 ms, or 0.8-0.9 ms per step). GPT's row
  (−6 %, with the same step time) and the large rows of the 0.8.2 run (Guest CPU of U-Net −9 %, GPT −6 %) may have the
  same cause; that was not measured. The step time is a
  median window, which leaves such a collection out.

The run of 2026-12-18 (0.8.2 against 0.9.0) is in [`data/2026-12-18/`](data/2026-12-18/).
