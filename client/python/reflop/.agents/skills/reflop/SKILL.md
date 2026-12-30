---
name: reflop
description: Run PyTorch code on a remote GPU with reFLOP, from a machine without CUDA. Use when code imports `reflop`, when a command starts with `reflop` (`reflop run`, `reflop status`), when the user wants to train or run a PyTorch model on a GPU they paired with through reFLOP, or when a reFLOP program is slow, fails or raises a `reflop` error. Not for Owners who run the `reflopd` server.
license: Apache-2.0
---

# reFLOP for Guests

The Python program runs on this machine. Operations on reFLOP tensors are
recorded and sent to the Owner's GPU as a graph when a value is needed. Only
the values the program reads come back. File paths, packages, environment
variables and `print` are all local: never copy code to the server or look for
a shell there.

## Rules for the agent

- **A pairing code is a secret.** Never ask for it, and never put it in a
  command, file or log. Ask the user to run `reflop pair <code>` in their own
  terminal, then check with `reflop status`. Do not read the keys in
  `~/.config/reflop`.
- **The Owner can see the data and the model.** Before sending data that may be
  private, check that the user is allowed to give it to the Owner.
- Ask before `reflop unpair`, `reflop data rm` and `reflop.delete_snapshot()`:
  they remove access or data. `reflop.save()` replaces a snapshot of the same
  name, so check `reflop.snapshots()` first and ask before overwriting one.
- `reflopd` is the Owner's program. If a fix needs it, tell the user what to ask
  the Owner.

## Start

```sh
reflop status        # is a paired GPU online? * marks the default
reflop doctor        # checks torch, the key, the config and the connection
```

Install with `uv add reflop` or `pip install reflop` in the environment the
training code uses. It needs Python 3.10+ and PyTorch 2.10+; a CPU-only PyTorch
is enough. `reflop --server <name> ...` or `REFLOP_SERVER` picks another pairing.

## Choose how to run

| Situation | Use |
|---|---|
| An existing script for one GPU that says `"cuda"` | `reflop run python train.py`, no edits |
| New code, or code you may edit | `reflop.device()` |

With `reflop run`, `cuda` and `cuda:0` mean the remote GPU. `cuda:1` raises an
error.

```python
import torch, reflop            # import reflop before the first backward()

dev = reflop.device()
model = Net().to(dev)
opt = torch.optim.AdamW(model.parameters(), fused=True)   # after the move
```

For autocast, use `torch.autocast("reflop", dtype=torch.bfloat16)`; under
`reflop run`, `"cuda"` works.

## Make it fast

**Read values rarely.** `.item()`, `float(t)`, `print(t)`, `.cpu()`, `.tolist()`
and `if t > 0:` each wait a full network round trip. This is the usual reason a
run is slow.

- Read the loss every N steps, not every step.
- Keep counters on the device (`correct += (pred == y).sum()`) and read them once
  per logging interval.
- To log every step, start the read with `h = reflop.fetch_async(loss)` and call
  `h.result().item()` some steps later.
- Boolean-mask indexing and `torch.nonzero` also wait. Prefer `torch.where`, or
  `ignore_index` in the loss.

To find the waits, including those inside libraries, run with
`REFLOP_TRACE_SYNCS=1`, or wrap a few steps in `with reflop.trace_syncs():`. The
report names each line and, when it knows one, the fix.

**Capture a step that repeats.** Eager mode records every operation on every
step. `reflop.capture` replays the step with one request:

```python
def train_step(x, y):
    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    opt.step()
    return loss

step = reflop.capture(train_step)       # the first calls run eagerly, later ones replay
for i, (x, y) in enumerate(loader):
    loss = step(x.to(dev), y.to(dev))
    if i % 50 == 0:
        print(i, loss.item())           # read outside the step
```

- No reads inside the step. Return the tensor and read it after the call.
- A Python number that changes every step raises `reflop.CaptureError`. Use
  `fused=True` or `capturable=True` for Adam and AdamW, and a tensor learning
  rate, `lr = torch.tensor(1e-3).to(dev)`, changed with `lr.fill_(new)`.
- Shapes and dtypes must stay the same; a new shape runs eagerly twice first.
- Capture separate steps for `model.train()` and `model.eval()`.
- Returned tensors are overwritten by the next call. `clone()` one to keep it.
- `step.replays` counts replays. If it stays 0, read the warning for the reason.

Use `reflop.gcapture` instead, in the same way, for Hugging Face decoder models
(their mask code reads values) and for batches of a few different lengths. Pad
to a few fixed lengths.

**Upload less.** Capture does not speed up uploads. If the dataset fits, push it
once; each step then sends only indices:

```sh
reflop data build --from my_data:load --out ./pack   # load() returns {"images": ..., "labels": ...}
reflop data push ./pack --name mydata
```

```python
for batch in reflop.dataset("mydata").loader(batch_size=128, shuffle=True, seed=0):
    loss = step(batch["images"], batch["labels"])
```

`loader()` drops the last partial batch, so a dataset smaller than one batch
yields nothing. Pass `drop_last=False` to see every sample, as in evaluation.

Otherwise upload the smallest dtype and convert on the device:
`images_uint8.to(dev).float() / 255`.

`reflop test --transformer` (or `--resnet`, `--gpt`, ...) measures the share of
native speed this connection can reach, in about 10 seconds.

## Save and load

`torch.save` raises on reFLOP tensors. Fetch them first:

```python
reflop.fetch(model.state_dict(), "model.safetensors")
torch.save(reflop.fetch(opt.state_dict()), "opt.pt")   # nested dicts: fetch, then save
```

To load, load on the CPU, then `.to(dev)`.

`reflop.save("run1", model.state_dict())` and `reflop.load("run1")` keep a copy
on the server without a download. They take only tensors on the reFLOP device,
and `load` returns one flat dict with nested keys joined by `.`. An optimizer's
`state_dict()` does not fit: fetch it as above.

To survive a lost worker, use checkpoints. The Owner must have turned them on.

```python
dev = reflop.device(checkpoint=True)
# after building the objects; each needs state_dict() and load_state_dict()
reflop.checkpoint_state({"model": model, "optimizer": opt, "scheduler": sched})
step = 0
while step < total_steps:
    try:
        train_step(*get_batch(step))
        step += 1
        reflop.checkpoint_tag({"step": step})
        reflop.step_boundary()              # checkpoints are taken here, once per interval
    except reflop.SessionLostError:
        tag = reflop.recover()              # raises if there is no checkpoint yet
        step = tag["step"] if tag else 0
```

`recover()` rewinds the server's tensors and only the local objects given to
`checkpoint_state`. Anything left out, such as a scheduler or a data loader's
position, stays ahead of the model without an error.

## What does not work

Do not try to work around these; tell the user or choose the alternative.

| Not supported | Instead |
|---|---|
| `torch.distributed`, NCCL, multi-GPU training | one GPU per session |
| custom CUDA, Triton or C++ kernels, `torch.library` custom ops | plain PyTorch operations |
| `torch.compile` outside `reflop run` | `reflop.capture`. Under `reflop run` it works but gives no speedup |
| sparse, nested and quantized tensors | dense tensors |
| CUDA memory statistics (`torch.cuda.memory_allocated()`) | `reflop.usage()` for peak memory |
| using a session in a forked process | load data in workers, call `.to(dev)` in the main process, or use `spawn` |

An operation the server cannot run falls back to this machine's CPU with a
one-time warning. It is correct but slow. `with reflop.placement("remote"):`
makes it raise instead.

## When something fails

An error can appear a few lines after its cause, at the next read, because work
is sent without waiting. Call `reflop.synchronize()` after a suspect line to
narrow it down.

| Symptom | Do |
|---|---|
| `reflop.OutOfMemoryError` | make the batch smaller; the session still works. If an error says tensors are "lost", the failed step was updating them: `reflop.recover()` with checkpoints, else reload them |
| `reflop.SessionLostError` | server state is gone: `reflop.recover()` if checkpoints were on (see [Save and load](#save-and-load)), else restart from a saved state |
| `reflop.UnsupportedOperatorError` | the message names the operation; rewrite it with supported ones |
| client and server "do not work together", or client "too old" | `reflop update`; if already current, the Owner runs `reflopd update` |
| cannot connect, or `offline` in `reflop status` | `reflop doctor`, then ask the Owner whether `reflopd` is running and its port is open |
| crash or `OMP: Error #15` on macOS | `OMP_NUM_THREADS=1` (`reflop run` sets it) |
| a hang, or an unclear connection error | run again with `REFLOP_DEBUG=1` |

## More

`reflop version` prints the installed version. If these pages describe something
it lacks, replace `main` in the link with its tag, such as `v0.9.8`.

- [Guest guide](https://github.com/reflopai/reflop/blob/main/docs/GUEST_GUIDE.md): everything above in full, plus checkpoints, numerics and placement. It is long: search it, do not read it whole.
- [PyTorch compatibility limits](https://github.com/reflopai/reflop/blob/main/docs/TORCH_COMPATIBILITY.md): individual `torch.cuda` calls under `reflop run`.
