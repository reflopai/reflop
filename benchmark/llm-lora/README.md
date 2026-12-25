# LLM fine-tuning over a network

How much of native CUDA speed does reFLOP keep when a Guest fine-tunes a real language model, and how does that
change with the link's round trip and bandwidth?

Everything runs on one machine: native PyTorch on the GPU first, then the same loop through a throwaway `reflopd`
built from this checkout, behind `../per-latency/delay_proxy.py`. The proxy adds a round trip and caps each
direction at 1 or 10 Gbit/s; its queue is sized to the link (`--bdp-window`), so a long round trip does not
also cap the rate. One Guest process per mode loads the model, uploads it once and is then measured over every
link, switched through the proxy's control port.

## Models

| Key | Model | Method | Weights |
|---|---|---|---:|
| `qwen2.5-0.5b` | Qwen/Qwen2.5-0.5B | full fine-tuning (batch 2) and LoRA | 0.99 GB |
| `qwen2.5-1.5b` | Qwen/Qwen2.5-1.5B | LoRA | 3.09 GB |
| `qwen2.5-3b` | Qwen/Qwen2.5-3B | LoRA | 6.17 GB |
| `smollm3-3b` | HuggingFaceTB/SmolLM3-3B | LoRA | 6.15 GB |
| `qwen3-4b` | Qwen/Qwen3-4B | LoRA | 8.04 GB |

The default list is the two that fit a 12 GB GPU at batch 4 × 512: Qwen2.5-3B LoRA runs out of memory there even
natively, so the 3B models and Qwen3-4B need `--models` with a smaller `--batch`, or a larger GPU. Qwen2.5-3B LoRA
fits at batch 2.

The step: bf16 weights, synthetic token ids (batch 4 × 512 by default, made on the client and uploaded every
step), forward with `labels`, backward, AdamW, gradient checkpointing, PEFT LoRA r=16 (alpha 32, dropout 0.05)
on every linear layer of the blocks. The loss is read every step, as a progress bar does (`--read-every`).
`capture` wraps the step in `reflop.capture` and `gcapture` in `reflop.gcapture`, both with
`AdamW(capturable=True)` and a tensor learning rate, as the Guest guide requires; native and `eager` use the
default AdamW.

Full fine-tuning of Qwen2.5-0.5B runs at batch 2 on both sides (`models.py`). On a 12 GB GPU it fits natively at
batch 4 and 2. In the 2026-12-10 run it ran out of memory on reFLOP at both, at about 11 GB; since buffer
donation (ADR-120) it fits at both (see Results).

### transformers' packed-sequence check

Every forward of these models calls `transformers.masking_utils.find_packed_sequence_indices`, which reads a
value from the device to decide whether the batch packs several sequences per row. On reFLOP that read is a
round trip per step, and `reflop.capture` refuses the step, because its Python depends on the value. The batches
here never pack sequences, so by default `train.py` replaces the check with its answer, "not packed", on both
sides. The numbers are therefore what a Guest gets with that one-line change, not with transformers as it is.
`--packed-check` keeps the check: eager then waits two round trips per step instead of one, and capture fails.

`reflop.gcapture` (ADR-124) replays the step with the check kept: the read becomes a guard that the server checks
on every replay. In the ADR-124 run (in-process CUDA worker, RTX 5070, Qwen2.5-0.5B LoRA), gcapture with the check
took 359.4 ms per step, capture with it replaced 358.6, and eager 1033.9 (3 shuffled rounds of 5 repeats, median).
`--modes eager,gcapture --packed-check` runs it; the README's chart comes from that (see Results).

## Running it

```sh
make build && ./benchmark/setup.sh
uv pip install --python benchmark/.venv/bin/python -r benchmark/llm-lora/requirements.txt
benchmark/.venv/bin/python benchmark/llm-lora/download.py        # ~24 GB into the Hugging Face cache
systemd-run --user --scope -p MemoryMax=32G \
  benchmark/.venv/bin/python benchmark/llm-lora/run.py           # the default models, 12 links, both modes
benchmark/.venv/bin/python benchmark/llm-lora/run.py --models qwen2.5-0.5b,qwen2.5-1.5b,qwen2.5-3b --batch 2 \
  --modes eager,gcapture --packed-check                                                    # the README's chart
benchmark/.venv/bin/python benchmark/llm-lora/run.py --models qwen2.5-3b,smollm3-3b --batch 1
benchmark/.venv/bin/python benchmark/llm-lora/run.py --models qwen2.5-0.5b --rtts 0,20 --mbits 1000 --steps 3
```

`--rtts` (default `0,5,10,20,50,100` ms) × `--mbits` (default `1000,10000`) is the grid of links. It refuses to
start while another process uses the GPU (`--force` overrides). The models load from the local cache only
(`HF_HUB_OFFLINE=1`). Output goes to `results/<time>/` (gitignored): `summary.md`, `raw.jsonl`, `run.json` and
`logs.txt`.

`summary.md` has native ms per step and peak memory; reFLOP's share of native speed (native ms / reFLOP ms) and
its ms per step for every model, mode and link; the weights' upload time per link (the eager run of each model
uploads them once per link before it trains: `--no-upload-probe` skips it); round trips per step
(`reflop.trace_syncs` over 5 steps) and where they come from; and the GPU memory peak of each run
(`nvidia-smi`, the CUDA context included).

`plot.py` draws the README's chart (`docs/images/benchmark-llm-{light,dark}.png`) from one or more runs copied to
`data/<date>/` (raw rows without tracebacks or local paths, `run.json`, `summary.md`), with the renderer of
`../per-latency/plot.py`. A row from a run at another batch than `--batch` (default 4) says its batch:

```sh
benchmark/.venv/bin/python benchmark/llm-lora/plot.py benchmark/llm-lora/data/2026-12-25/batch2 --batch 2
```

## Results

2026-12-25, RTX 5070 (12 GB), reFLOP 0.9.8 (client and `reflopd` built from `f680f68`, `main` just before the
release), transformers 5.27.0, peft 0.22.0, torch 2.15.0+cu132. `--modes eager,gcapture --packed-check`:
transformers' packed-sequence check is kept, so this is transformers as it is. Every model at batch 2 × 512 tokens
(runs before 0.9.0 used batch 4, and batch 2 only for Qwen2.5-3B), loss read every step, median of 3 × 10 steps
(`data/2026-12-25/batch2/`). Load average about 1 at the start.

Share of native speed kept (native ms / reFLOP ms) at 1 Gbit/s, the README's chart:

| model | native ms/step | mode | 0 ms | 5 ms | 10 ms | 20 ms | 50 ms | 100 ms |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-3B LoRA | 534 | gcapture | 101% | 100% | 99% | 98% | 92% | 85% |
| | | eager | 41% | 41% | 40% | 40% | 38% | 35% |
| Qwen2.5-1.5B LoRA | 292 | gcapture | 100% | 99% | 97% | 93% | 85% | 74% |
| | | eager | 33% | 32% | 32% | 31% | 29% | 27% |
| Qwen2.5-0.5B LoRA | 118 | gcapture | 93% | 90% | 86% | 80% | 66% | 52% |
| | | eager | 18% | 18% | 18% | 17% | 16% | 14% |
| Qwen2.5-0.5B full | 121 | gcapture | 86% | 83% | 80% | 75% | 63% | 50% |
| | | eager | 34% | 33% | 32% | 30% | 26% | 22% |

The same at 10 Gbit/s, within 1 point of 1 Gbit/s everywhere:

| model | native ms/step | mode | 0 ms | 5 ms | 10 ms | 20 ms | 50 ms | 100 ms |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-3B LoRA | 534 | gcapture | 102% | 101% | 100% | 98% | 93% | 85% |
| | | eager | 41% | 40% | 40% | 40% | 38% | 35% |
| Qwen2.5-1.5B LoRA | 292 | gcapture | 100% | 98% | 97% | 93% | 85% | 74% |
| | | eager | 33% | 32% | 32% | 31% | 29% | 27% |
| Qwen2.5-0.5B LoRA | 118 | gcapture | 93% | 90% | 86% | 80% | 66% | 52% |
| | | eager | 19% | 18% | 18% | 17% | 16% | 14% |
| Qwen2.5-0.5B full | 121 | gcapture | 86% | 83% | 80% | 75% | 63% | 50% |
| | | eager | 34% | 33% | 32% | 30% | 26% | 22% |

- With the check kept, `reflop.trace_syncs` counts 2.0 round trips per step (the check and the loss read). Eager
  waits for both: 100 ms adds about 200 ms to a step (0.5B LoRA: 636 → 836 ms). gcapture adds about 100 ms, one
  round trip (3B: 527 → 628 ms): the check is a guard the server verifies during the replay, and the loss read
  waits for the replay's result, which it had to anyway (ADR-124).
- **reFLOP's own cost per step is nearly gone with gcapture.** reFLOP − native at 0 ms is 9 ms for 0.5B LoRA,
  none for 1.5B and −7 ms for 3B, which runs as fast as native (101 %). What is left at a longer round trip is
  the round trip itself.
- **Against 0.9.0** (2026-12-18, same settings, 0 ms, 1 Gbit/s): every step is 2-6 % faster. gcapture 3B LoRA
  542 → 527 ms, 1.5B 300 → 292, 0.5B 131 → 126 and 0.5B full 144 → 141; eager 1362 → 1306, 924 → 887, 673 → 636 and
  375 → 360 ms. Native moved by about the same (3B 545 → 534 ms, 1.5B 298 → 292, 0.5B 120 → 118), so the gcapture
  shares moved by 1 point at most.
- A larger model keeps more of native speed: its step is longer next to the round trip. Qwen2.5-3B keeps 85 % at
  100 ms.
- Eager mode is bound by the client recording each operation (0.64 s per 0.5B LoRA step against 0.12 s native).
- The link rate changes nothing per step (8 KiB of token ids). It sets how long the weights take to upload: at
  1 Gbit/s they go at the line rate (0.99 GB in 7.9 s, 3.09 GB in 25.3 s, 6.17 GB in 50.4 s), and at 10 Gbit/s too
  (0.8 s, 2.5 s and 5.0 s; ADR-121).
- GPU memory, peak per process (nvidia-smi): reFLOP is within −0.1 to +0.4 GB of native (0.5B LoRA: native
  3.7 GB, eager 3.6, gcapture 4.1; 1.5B: 6.1, 6.0, 6.1; 3B: 9.3, 9.2, 9.3; 0.5B full: 7.0, 6.9, 7.2).

The 0.9.0 run of 2026-12-18 (`data/2026-12-18/batch2/`, the same settings) had, at 1 Gbit/s:

| model | native ms/step | mode | 0 ms | 5 ms | 10 ms | 20 ms | 50 ms | 100 ms |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-3B LoRA | 545 | gcapture | 101% | 100% | 99% | 97% | 92% | 85% |
| | | eager | 40% | 40% | 39% | 38% | 37% | 35% |
| Qwen2.5-1.5B LoRA | 298 | gcapture | 99% | 98% | 96% | 93% | 85% | 74% |
| | | eager | 32% | 32% | 31% | 31% | 29% | 26% |
| Qwen2.5-0.5B LoRA | 120 | gcapture | 92% | 89% | 85% | 79% | 66% | 52% |
| | | eager | 18% | 18% | 17% | 17% | 16% | 14% |
| Qwen2.5-0.5B full | 124 | gcapture | 86% | 83% | 80% | 76% | 64% | 51% |
| | | eager | 33% | 32% | 31% | 29% | 26% | 21% |

From 0.8.2 to 0.9.0, at the same batch, Qwen2.5-3B LoRA with gcapture went from 658 to 542 ms per step and took about
1 GB less GPU memory: attention with grouped-query heads (`enable_gqa=True`, which Qwen2.5 uses) runs on the
server's fused attention op since 0.8.3 (GH#254, ADR-136), and the worker frees outputs nobody reads.

The 0.8.2 run of 2026-12-13 (`data/2026-12-13/`, batch 4, Qwen2.5-3B at batch 2) had, at 1 Gbit/s:

| model | native ms/step | mode | 0 ms | 5 ms | 10 ms | 20 ms | 50 ms | 100 ms |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-3B LoRA, batch 2 | 576 | gcapture | 87% | 87% | 86% | 85% | 81% | 76% |
| | | eager | 43% | 42% | 42% | 41% | 40% | 37% |
| Qwen2.5-1.5B LoRA | 675 | gcapture | 84% | 84% | 83% | 82% | 79% | 75% |
| | | eager | 47% | 46% | 46% | 45% | 43% | 41% |
| Qwen2.5-0.5B LoRA | 274 | gcapture | 76% | 75% | 74% | 72% | 66% | 59% |
| | | eager | 30% | 30% | 29% | 29% | 27% | 25% |
| Qwen2.5-0.5B full, batch 2 | 130 | gcapture | 70% | 68% | 66% | 63% | 55% | 45% |
| | | eager | 29% | 28% | 27% | 26% | 23% | 20% |

The 0.8.0 run of 2026-12-11 (`data/2026-12-11/`, the released `reflopd` 0.8.0) had, at 1 Gbit/s:

| model | native ms/step | mode | 0 ms | 5 ms | 10 ms | 20 ms | 50 ms | 100 ms |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-3B LoRA, batch 2 | 597 | gcapture | 92% | 91% | 90% | 89% | 85% | 79% |
| | | eager | 43% | 43% | 43% | 42% | 40% | 38% |
| Qwen2.5-1.5B LoRA | 673 | gcapture | 84% | 82% | 83% | 82% | 78% | 74% |
| | | eager | 47% | 47% | 46% | 46% | 44% | 41% |
| Qwen2.5-0.5B LoRA | 270 | gcapture | 75% | 74% | 73% | 71% | 66% | 59% |
| | | eager | 30% | 29% | 29% | 28% | 27% | 24% |
| Qwen2.5-0.5B full, batch 2 | 131 | gcapture | 71% | 69% | 67% | 64% | 56% | 46% |
| | | eager | 29% | 29% | 28% | 27% | 24% | 20% |

The 2026-12-10 run (`data/2026-12-10/`, `100618e`: 0.7.3 and ADR-119) used `capture` with the packed-sequence
check skipped on both sides, batch 4, 1 Gbit/s:

| model | native ms/step | mode | 0 ms | 5 ms | 10 ms | 20 ms | 50 ms | 100 ms |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B LoRA | 629 | capture | 83% | 82% | 82% | 79% | 78% | 73% |
| | | eager | 45% | 44% | 43% | 42% | 42% | 40% |
| Qwen2.5-0.5B LoRA | 253 | capture | 68% | 67% | 70% | 68% | 63% | 56% |
| | | eager | 28% | 28% | 28% | 28% | 27% | 25% |

## Projection to larger models

`projection.py` draws the README's third chart (`docs/images/benchmark-projection-{light,dark}.png`). It is not a
measurement: it extrapolates the runs above with kept = N / (N + O + RTT), where N, the native step, grows with
the parameters (195 ms per billion on the RTX 5070 at batch 2, from Qwen2.5-1.5B) and O, reFLOP's own cost, with
the layers (0.35 ms per layer, from the 0.5B gcapture run; 1.5B and 3B cost less). With each model's measured
native time it gives 52% (0.5B, measured 52%), 73% (1.5B, measured 74%) and 83% (3B, measured 85%) at 100 ms, so
it errs low. The chart then takes N half as long (larger models run on faster GPUs, and reFLOP's cost does not
shrink with the GPU) and O 25% higher, rounds down, and runs from 5B, the first size not measured, to 50B. It
ignores memory: one session has one GPU, so LoRA in bf16 does not fit above about 30-35B today.

```sh
benchmark/.venv/bin/python benchmark/llm-lora/projection.py
```
