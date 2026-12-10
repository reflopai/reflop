# Spike X7: guarded capture with a plan per signature

Research code ([../../../README.md](../../../README.md)): nothing here is imported by `client/` or `server/`, and
nothing here changes the protocol, the opset or the worker. What was learned is in
[../FINDINGS.md](../FINDINGS.md) (section X7); the gates are in [../PLAN.md](../PLAN.md) section 5.

| File | What |
|---|---|
| `gcapture.py` | the prototype: `gcapture(fn)`, a subclass of `reflop.capture.Captured` with a plan per argument signature (LRU of 8) and host reads in the step's prefix turned into guards. Its docstring describes the design and how the product would differ |
| `correctness.py` | gates X7-1 to X7-3: each workload from `../baseline/workloads.py` (plus `llm_pad_flip` and `llm_lora_dropout`) eagerly, under `reflop.capture` and under `gcapture`, each in its own process; every loss and the final parameters compared bit for bit with eager, and what each call did (replay, guard failure, recording) |
| `train_g.py` | runs `benchmark/llm-lora/train.py` with `reflop.capture` replaced by `gcapture` |
| `bench.py` | gate X7-4: `benchmark/llm-lora` eager, under `reflop.capture` with transformers' check patched out, and under `gcapture` unpatched; fresh process per run, shuffled rounds, needs an idle GPU |

```sh
PY=benchmark/.venv/bin/python      # has transformers and peft (benchmark/llm-lora/requirements.txt)
PYTHONPATH=server/worker systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 --quiet --collect -- \
  $PY research/completed/guarded-capture/x7/correctness.py --steps 200 --out research/completed/guarded-capture/x7/results/correct-cpu
PYTHONPATH=server/worker systemd-run --user --scope -p MemoryMax=24G --quiet --collect -- \
  $PY research/completed/guarded-capture/x7/bench.py --out research/completed/guarded-capture/x7/results/bench
```

`results/` is raw output and stays out of git; FINDINGS.md quotes the numbers.

## How it works

While a step records, `gcapture` patches `Session.flush` and `Session.upload_value`. When the step reads a small
value on the host (`.item()`, `bool(t)`, a `.cpu()` of at most 4096 bytes) and nothing so far has written a stored
tensor, run a random op or run an op on the client, the read does not flush the trace. A throwaway graph of the
value's ancestors computes it and returns it to Python, and the read is logged as a guard. The trace stays one
graph M. Any other read flushes as before and the step stays eager.

Each recording keeps M and the guard graph P (the guards' ancestors, with the guards as outputs). A replay runs P
first and compares every guard value bit for bit with the recorded one. If all match, it sends M as
`reflop.capture` does. If one differs, it sends nothing and runs the call eagerly. A plan is replaced only when two
recordings on consecutive calls agree on a new M, P and guard values.

## Limits

- **Emulation, not the product.** P is a second execute that the client waits for. In-process (`REFLOP_LOCAL`)
  that costs no network; over a network it would cost a round trip per step. P also computes the guards'
  ancestors a second time. The product would put `reflop.guard` nodes inside M, checked by the worker in the same
  execute (PLAN.md C2), so the timings here are an upper bound on the guard's cost.
- **`p.grad` with several plans.** Tensors a step creates and keeps outside it belong to the plan that recorded
  them. With more than one plan, `p.grad` between steps can show another plan's copy. The parameters are right.
- **Workloads.** The models in `correctness.py` are small and randomly initialised, as in `../baseline/`.
  `bench.py` runs the real Qwen2.5 checkpoints from `benchmark/llm-lora`.
