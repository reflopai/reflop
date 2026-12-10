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

The default list is the two that fit a 12 GB GPU at batch 4 × 512: Qwen2.5-3B LoRA ran out of memory there even
natively, so the 3B models and Qwen3-4B need `--models` with a smaller `--batch`, or a larger GPU.

The step: bf16 weights, synthetic token ids (batch 4 × 512 by default, made on the client and uploaded every
step), forward with `labels`, backward, AdamW, gradient checkpointing, PEFT LoRA r=16 (alpha 32, dropout 0.05)
on every linear layer of the blocks. The loss is read every step, as a progress bar does (`--read-every`).
`capture` wraps the step in `reflop.capture` with `AdamW(capturable=True)` and a tensor learning rate, as the
Guest guide requires; native and `eager` use the default AdamW.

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
`--mode gcapture --packed-check` runs it.

## Running it

```sh
make build && ./benchmark/setup.sh
uv pip install --python benchmark/.venv/bin/python -r benchmark/llm-lora/requirements.txt
benchmark/.venv/bin/python benchmark/llm-lora/download.py        # ~24 GB into the Hugging Face cache
systemd-run --user --scope -p MemoryMax=32G \
  benchmark/.venv/bin/python benchmark/llm-lora/run.py           # the default models, 12 links, both modes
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

`plot.py` draws the README's chart (`docs/images/benchmark-llm-{light,dark}.png`) from a run copied to
`data/<date>/` (raw rows without tracebacks or local paths, `run.json`, `summary.md`), with the renderer of
`../per-latency/plot.py`:

```sh
benchmark/.venv/bin/python benchmark/llm-lora/plot.py benchmark/llm-lora/data/2026-12-10
```

## Results

2026-12-10, RTX 5070 (12 GB), reFLOP at `100618e` (0.7.3 and the worker-wait change of ADR-119), transformers
5.27.0, peft 0.22.0, torch 2.15.0+cu132. Batch 4 × 512 tokens, loss read every step, median of 3 × 10 steps
(`data/2026-12-10/`).

Share of native speed kept (native ms / reFLOP ms), 1 Gbit/s; 10 Gbit/s is within 3 points everywhere:

| model | native ms/step | mode | 0 ms | 5 ms | 10 ms | 20 ms | 50 ms | 100 ms |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B LoRA | 629 | capture | 83% | 82% | 82% | 79% | 78% | 73% |
| | | eager | 45% | 44% | 43% | 42% | 42% | 40% |
| Qwen2.5-0.5B LoRA | 253 | capture | 68% | 67% | 70% | 68% | 63% | 56% |
| | | eager | 28% | 28% | 28% | 28% | 27% | 25% |

- Each step waits one round trip (the loss read; `reflop.trace_syncs` counts 1.0 per step), so 100 ms adds
  about 80–100 ms to a step. A larger model keeps more of native speed: its step is longer next to the round trip
  and next to reFLOP's own cost per step.
- Eager mode is bound by the client recording each operation (0.9 s per 0.5B step against 0.25 s native);
  capture removes that, which is why the transformers check matters.
- The link rate changes nothing per step (16 KiB of token ids). It sets how long the weights take to upload:
  at 1 Gbit/s they go at the line rate (0.99 GB in 8.0 s, 3.09 GB in 25.4 s), at 10 Gbit/s at 4.4–5.6 Gbit/s
  (1.8 s and 4.4 s), the rate of reFLOP's upload path on this machine; the proxy itself carries 9–10 Gbit/s.
  Since ADR-121 (GH#182) they go at the line rate at 10 Gbit/s too: 0.99 GB in 0.82 s and 3.16 GB in 2.54 s at
  0 ms (0.95 s and 2.64 s at 100 ms; `--upload-probe`, eager, 2026-12-10).
- GPU memory, peak per process (nvidia-smi): reFLOP takes about 0.65 GB more than native for 0.5B LoRA and
  about 1.3 GB more for 1.5B. Full fine-tuning of Qwen2.5-0.5B did not fit on reFLOP at batch 4 or 2 (native
  batch 2: 7.0 GB; reFLOP ran out of memory at ~11 GB), because the worker keeps the old and new copies of every
  updated tensor (weights and AdamW state) until the step ends. Qwen2.5-3B LoRA at batch 4 did not fit natively
  either; the 3B models and Qwen3-4B were not run.
- Since then (ADR-120, buffer donation) an update writes its tensor's own memory. Through a throwaway reflopd on
  the same machine, 0 ms, 5 steps: full fine-tuning of Qwen2.5-0.5B peaks at 7.8 GB at batch 2 and 9.3 GB at
  batch 4, eager and captured alike (native: 7.0 and 7.8 GB). The tables above are from before the change.
- Since ADR-123 memory a step no longer needs (the previous step's gradients, the first update's copy of the
  uploaded weights) is let go of before the step runs. The same run peaks at 6.9 GB at batch 2 and 8.1 GB at
  batch 4, eager and captured (main before the change, in the same session: 8.2 and 9.5–10.1 GB).

## Projection to larger models

`projection.py` draws the README's third chart (`docs/images/benchmark-projection-{light,dark}.png`). It is not a
measurement: it extrapolates the two models above with kept = N / (N + O + RTT), where N, the native step, grows
with the parameters (420 ms per billion on the RTX 5070, from Qwen2.5-1.5B) and O, reFLOP's own cost, with the
layers (4.7 ms per layer). Without adjustment the model reproduces the measured 55 % (0.5B) and 73 % (1.5B) at
100 ms. The chart then takes N half as long (larger models run on faster GPUs, and reFLOP's cost does not shrink
with the GPU) and O 25 % higher, and rounds down, and stops at 50B. It ignores memory:
one session has one GPU, so LoRA in bf16 does not fit above about 30-35B today.

```sh
benchmark/.venv/bin/python benchmark/llm-lora/projection.py
```
