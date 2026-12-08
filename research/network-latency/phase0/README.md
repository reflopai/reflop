# Phase 0: sync census

Where do blocking round trips come from in programs people actually run? This directory holds the tracer, the
census programs and their results. What was learned is in [FINDINGS.md](../FINDINGS.md); the plan it answers to is
[../PLAN.md](../PLAN.md) section 2, "Phase 0".

Research code (see [../../README.md](../../README.md)): nothing here is imported by `client/` or `server/`.

| File | What |
|---|---|
| `synctrace.py` | the sync tracer: records every place the client waits for the server, with the Python stack, and counts *bubbles* (B) |
| `census.py` | runs every program in `programs/` on an in-process reFLOP session (CPU, no network, no GPU) and writes `results/census.{json,md}` |
| `validate.py` | runs a subset against a throwaway reflopd directly and behind the delay proxy, and checks that the time per step grows by B x RTT; writes `results/validate.{json,md}` |
| `programs/` | the census programs: one module per program, one entry in `VARIANTS` per configuration |
| `results/` | the outputs of the runs that FINDINGS.md reports |

## Running it

The census needs a Python with this checkout's PyTorch and the libraries it exercises (transformers, accelerate,
lightning, timm). The run reported in FINDINGS.md used a scratch venv whose `.pth` file pointed at the repository's
`.venv` site-packages (for torch and torchvision), with the libraries installed into it and torch overridden away
(`uv pip install --override` with `torch; sys_platform == 'never'`), so nothing was installed into the repository's
environments.

```sh
PY=/path/to/that/venv/bin/python
$PY research/network-latency/phase0/census.py --python $PY                       # all programs, about 3 minutes
$PY research/network-latency/phase0/census.py --python $PY --only hf_trainer     # one program
make build && $PY research/network-latency/phase0/validate.py --python $PY       # GPU; needs an idle GPU
```

Run the census inside a memory cap on the Owner workstation
(`systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0 --quiet --collect -- ...`). `validate.py` starts
its own reflopd from `bin/reflopd` with a throwaway home (`benchmark/per-latency/lab.py`) and refuses to run while
another process uses the GPU.

## How the tracer counts

Every request the client sends gets a `concurrent.futures.Future` from `reflop.connection`; the client blocks only
in `.result()` on one of them. `synctrace.install()` swaps in a Future subclass that records each `.result()` call
from a thread other than the connection's reader (done-callbacks excluded), the aten op being dispatched at the time,
and the Python stack outside reflop.

A wait is a new **bubble** when the client has sent at least one request since its previous wait; waits with no
request in between collapse into one, because the server answers in order. Under the cost model in PLAN.md
(`T(step) = T_loop + RTT x B`), each bubble is one round trip on the critical path, so B is bubbles per unit (an
optimizer step, a generated token, an environment step), counted after a warm-up.

With reflop's in-process `LocalConnection` every future is already done when `.result()` is called, but the
client calls `.result()` at the same places, so the count is the same as over the network; `validate.py` checks
that. Waits on `reflop.fetch_async` handles are counted separately: they block only if the value has not arrived.

Limits: the tracer cannot see a send that blocks on flow control (nothing in the census uploads enough for that),
and the programs that stand in for scripts (torchvision's and timm's `train.py`, nanoGPT's `train.py`) are
rewrites that keep the scripts' calls and their order, not the scripts themselves. Hugging Face `Trainer` and
`generate`, Lightning's `Trainer.fit`, `torch.amp.GradScaler`, `torch.distributions` and the timm library pieces
run unmodified.
