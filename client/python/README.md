# reFLOP

The client for [reFLOP](https://github.com/reflopai/reflop): train with
PyTorch on someone else's GPU from your own machine. Your Python program runs
locally. Only tensor math (as operator graphs) and tensor data go to the
server, and only the values you ask for come back. Your machine needs no CUDA,
so a MacBook works.

## Install

Add it to the environment your training code runs in:

```sh
uv add reflop          # or: pip install reflop
```

That installs both the library (`import reflop`) and the `reflop` command in
that environment. Update with `reflop update`, or `pip install -U reflop`. An Owner's reflopd that needs a newer
client says so when you connect.

Requires Python 3.10+ and PyTorch 2.10+, on macOS or Linux.

## Use

Pair once with the invite code the GPU Owner gives you:

```sh
reflop pair reflop1-…
reflop status
reflop test --transformer   # optional: your speed over this connection, as a share of native
```

`reflop status` shows which pairings are online. Use
`reflop rename <old> <new>` to change a local pairing name such as
`nvidia-h100`. If TLS pairing reports “connection refused,” check the
daemon and firewall on the Owner's machine. [Owner network setup](https://github.com/reflopai/reflop/blob/main/docs/OWNER_GUIDE.md#network-exposure)

Then move your model to the reFLOP device:

```python
import torch, reflop

dev = reflop.device()          # the GPU on the Owner's workstation
model = MyModel().to(dev)      # weights live on the server
for x, y in loader:
    loss = loss_fn(model(x.to(dev)), y.to(dev))
    loss.backward()
    opt.step(); opt.zero_grad()
    print(loss.item())         # only this number comes back
```

For single-device scripts that use the supported CUDA tensor APIs, use the shim:

```sh
reflop run python train.py
```

Under the shim, `torch.load(map_location="cuda")` places checkpoints on the
reFLOP device and pinned DataLoaders work. CUDA build queries such as
`torch.backends.cudnn.version()` describe the Owner's worker, `torch.cuda.get_rng_state()`
uses the session's generator on the Owner, and CUDA streams and CUDA graphs work. `torch.compile` works without a speedup: the compiled function runs on the Owner as the uncompiled code does. Use `reflop.capture` for repeated steps. Calls that show the whole GPU, such as `torch.cuda.mem_get_info()` and `torch.cuda.utilization()`, and TunableOp (`torch.cuda.tunable`) work when the Owner allows them for you (`reflopd allow`). PyTorch's memory snapshots (`torch.cuda.memory._snapshot()`, for pytorch.org/memory_viz) and `torch.cuda.MemPool` work on your own worker, with your own stack frames, and so do green contexts (`torch.cuda.green_contexts`), which limit your work to some of the GPU's SMs (graph and `reflop.capture` replays run on all of them). `torch.Generator(device="cuda")` makes a generator on the Owner's GPU that draws the numbers a native CUDA generator draws.

## Links

- [Guest guide](https://github.com/reflopai/reflop/blob/main/docs/GUEST_GUIDE.md)
- [PyTorch compatibility limits](https://github.com/reflopai/reflop/blob/main/docs/TORCH_COMPATIBILITY.md)
- [Owner guide](https://github.com/reflopai/reflop/blob/main/docs/OWNER_GUIDE.md) (the server, `reflopd`, is not on PyPI)
- [Changelog](https://github.com/reflopai/reflop/blob/main/CHANGELOG.md)
- [Security](https://github.com/reflopai/reflop/blob/main/SECURITY.md)

Every file on PyPI is the exact file from the matching GitHub release, whose
`checksums.txt` is signed with the project's offline release key.
