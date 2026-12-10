# Baseline: what capture covers today, and what guards and a shape cache would add

Research code ([../../../README.md](../../../README.md)): nothing here is imported by `client/` or `server/`, and nothing
here changes what the client sends. What was learned is in [../FINDINGS.md](../FINDINGS.md).

| File | What |
|---|---|
| `probe.py` | hooks the client from outside and records each step's *key*: argument signature, the executes it sent (graph hash and constants), and every host read inside it with its source line and value; with `mode=capture`, what `reflop.capture` did on each call |
| `workloads.py` | the training steps: a small Qwen2 (transformers' real model code) with no mask, a full mask, padding to the maximum, dynamic padding, buckets of 32, packed sequences, LoRA, `use_cache` on; GradScaler with foreach and fused Adam; boolean-mask indexing; multi-scale images; an MLP as control |
| `run.py` | runs each workload in its own process on an in-process CPU worker, eagerly and under `reflop.capture`, and writes one JSON line per step |
| `simulate.py` | replays the eager keys through capture policies (today's capture, guards, a plan per shape, both) and checks today's against what `reflop.capture` actually did |
| `positions.py` | where in each step its reads fall (nodes before the last read) and whether a stored tensor is rewritten before it |
| `guardcost.py` | X2 part B: a guard's cost next to the GPU, natively (`benchmark/llm-lora/train.py` with and without transformers' packed check), shuffled A/B rounds; needs an idle GPU |

```sh
PY=benchmark/.venv/bin/python      # has transformers and peft (benchmark/llm-lora/requirements.txt)
PYTHONPATH=server/worker systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 --quiet --collect -- \
  $PY research/completed/guarded-capture/baseline/run.py --steps 1000 --capture-steps 300 --out research/completed/guarded-capture/baseline/results/<run>
python3 research/completed/guarded-capture/baseline/simulate.py research/completed/guarded-capture/baseline/results/<run>
PYTHONPATH=server/worker $PY research/completed/guarded-capture/baseline/positions.py
systemd-run --user --scope -p MemoryMax=24G --quiet --collect -- \
  $PY research/completed/guarded-capture/baseline/guardcost.py --out research/completed/guarded-capture/baseline/results/x2b
```

`results/` is raw output and stays out of git; FINDINGS.md quotes the numbers.

Limits: the models are small and randomly initialised (the library code that reads values is the same at any
size, and the keys do not depend on it); the padded workloads' lengths come from a fixed log-normal distribution,
not a dataset; the CPU worker records the same graphs and reads as a GPU worker for these steps, except that CUDA
programs may differ in kernels chosen, not in what the client sends.
