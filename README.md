<div align="center">

# reFLOP

[![CI](https://github.com/reflopai/reflop/actions/workflows/ci.yml/badge.svg)](https://github.com/reflopai/reflop/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/reflopai/reflop?include_prereleases)](https://github.com/reflopai/reflop/releases)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-red.svg)](LICENSE)

[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](docs/GUEST_GUIDE.md)
[![C](https://img.shields.io/badge/C-A8B9CC?logo=c&logoColor=black)](clib/README.md)
[![C++](https://img.shields.io/badge/C%2B%2B-00599C?logo=cplusplus&logoColor=white)](clib/README.md)
[![Go](https://img.shields.io/badge/Go-00ADD8?logo=go&logoColor=white)](server/reflopd)

[![Linux](https://img.shields.io/badge/Server-Linux-FCC624?logo=linux&logoColor=black)](docs/OWNER_GUIDE.md)
[![macOS](https://img.shields.io/badge/Client-macOS%20%7C%20Linux-000000?logoColor=white)](docs/GUEST_GUIDE.md)

### Lend your GPU as a calculator.

Guests send tensor math. Never code execution, never shell access.

[Install](#install) · [Quick Start](#quick-start) · [How it works](#how-it-works) · [Security](#what-the-owner-is-protected-from) · [Benchmark](#benchmark) · [Docs Website](https://runtime.reflop.ai)

</div>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/overview-dark.png">
    <img alt="The Owner has the GPU, on Linux, and runs reflopd: the GPU stays busy and the machine stays theirs. The Guest has a laptop, macOS or Linux, and runs their unchanged PyTorch code: tensor operations go to the Owner's GPU and only results such as the loss come back." src="docs/images/overview-light.png" width="840">
  </picture>
</p>

---

**Run existing PyTorch code** with a prefix:

```sh
reflop run python train.py    # code that uses device="cuda"
```

**Or use the `reflop` library** and run the script as usual:

```python
import torch, reflop

dev = reflop.device()         # the connected GPU
model = MyModel().to(dev)     # weights live on the server

for x, y in loader:
    loss = loss_fn(model(x.to(dev)), y.to(dev))
    loss.backward()
    opt.step(); opt.zero_grad()
    print(loss.item())        # only this number comes back
```

```sh
python3 train.py
```

> [!IMPORTANT]
> **The server never runs Guest code.** Requests can only use a closed set of
> 598 operators (566 PyTorch overloads, 32 reFLOP-native). Each request is
> validated, then run in a sandboxed worker. There is no request for
> "delete a file", "open a socket" or "start a process".

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/opset-dark.png">
    <img alt="Guest requests reach a wall of 598 operators. Operator calls such as aten.mm, aten.convolution and aten.relu pass through, are validated, and run in a sandboxed worker on the Owner's machine. Things like rm -rf /, exec or socket() are not operators, so no request can express them." src="docs/images/opset-light.png" width="840">
  </picture>
</p>

## Install

| | Guest: `reflop` | Owner: `reflopd` |
|---|---|---|
| **Platform** | macOS or Linux | Linux x86_64 or aarch64, glibc ≥ 2.28 |
| **Requires** | Python ≥ 3.10, PyTorch ≥ 2.10 | NVIDIA driver ≥ 525 |

**Guest**

```sh
# Recommended
uv add reflop

# Or
pip install reflop
```

```sh
# Or Install script
curl -fsSL https://reflop.ai/install.sh | sh
```

- You get the Python library (`import reflop`) and the `reflop` command.
- The install script uses the active virtual environment, or creates its own.
  You can [check it before you run it](#check-the-install-script-first).

**Owner**

```sh
# Installs reflopd to ~/.local/bin
curl -fsSL https://reflop.ai/install.sh | sh -s -- --server
```

### Update

```sh
reflop update      # Guest
reflopd update     # Owner
```

Each command updates only its own program to the newest release, after
checking the release signature.

- **uv project:** upgrades `reflop` in `uv.lock` and syncs, so `uv run` keeps the new version.
- **Other environments:** installs the release's wheel, with uv when it is
  on PATH (so a venv made by `uv venv`, which has no pip, works without
  activation), else with pip.
- `pip install -U reflop` and `uv lock --upgrade-package reflop && uv sync` also work.
  The files on PyPI are the files of the signed GitHub release.
- An Owner's reflopd refuses a client too old for it (since 0.9.1: older than 0.8.6), with a message that says
  to run `reflop update`.

> [!WARNING]
> On 0.2.0 or earlier, plain `update` can fail because the repository moved.
> Run `reflop update --version v0.2.1` or `reflopd update --version v0.2.1`
> once, then use plain `update`.

<details>
<summary><b>From the Releases tab</b></summary>

<br>

Download `reflopd_0.9.5_linux_<arch>.tar.gz` or
`reflop-0.9.5-py3-none-any.whl` from
[Releases](https://github.com/reflopai/reflop/releases) with `checksums.txt`
and `checksums.txt.sig`. Check the signature, then the file:

```sh
echo 'reflop-release ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIKqs9C0dx4nGfqCL1Vw0hgwleOGNaDOPYyMBCwYU3lsW' > allowed_signers
ssh-keygen -Y verify -f allowed_signers -I reflop-release -n reflop-release -s checksums.txt.sig < checksums.txt
sha256sum --check --ignore-missing checksums.txt
```

Then put `reflopd` on your `PATH` or `pip install` the wheel.

#### Check the install script first

`curl … | sh` trusts the web host that serves the script. Since 0.9.6 each release
also holds `install.sh`, covered by the same signature. Download it with
`checksums.txt` and `checksums.txt.sig`, run the three commands above, and if
both checks pass:

```sh
sh install.sh              # Guest
sh install.sh --server     # Owner
```

Take the key from this page on GitHub, not from the host that serves the script.

</details>

<details>
<summary><b>Build from source</b></summary>

<br>

Requires Go (see `go.mod`) and, for the client, Python 3.10+:

```sh
git clone https://github.com/reflopai/reflop.git && cd reflop
make build                                  # bin/reflopd, with the worker embedded
pip install ./client/python                 # the reFLOP client
```

</details>

## Quick Start

**Owner**

```sh
sudo ufw allow 7460/tcp                  # only if ufw is enabled
reflopd up --listen <IP-addr>:7460       # Tailscale address recommended
reflopd invite --name alice              # prints a pairing code
```

**Guest**

```sh
reflop pair reflop1-baaraai2b4…          # paste the pairing code
reflop status

reflop test --unet                       # measure throughput (Owner needs reflopd ≥ 0.4.2)
reflop test --resnet
reflop test --all

python reflop_train.py                   # code that imports reflop
reflop run python train.py               # a single-device CUDA script
```

Under `reflop run`, `torch.load(map_location="cuda")` places checkpoints on the
reFLOP device and pinned DataLoaders work. CUDA build queries such as
`torch.backends.cudnn.version()` describe the Owner's worker, `torch.cuda.get_rng_state()`
uses the session's generator on the Owner, and CUDA streams, timing events and CUDA graphs
(`torch.cuda.graph`, `make_graphed_callables`) work. `torch.compile` works too, without
a speedup: the compiled function runs on the Owner as the uncompiled code does. Use `reflop.capture` for repeated steps.
Calls that show the whole GPU, such as `torch.cuda.mem_get_info()` and `torch.cuda.utilization()`,
and TunableOp (`torch.cuda.tunable`) work when the Owner allows them for you (`reflopd allow`).
PyTorch's memory snapshots (`torch.cuda.memory._snapshot()`, for pytorch.org/memory_viz) and
`torch.cuda.MemPool` work on your own worker, with your own stack frames, and so do
green contexts (`torch.cuda.green_contexts`), which limit your work to some of the GPU's SMs
(graph and `reflop.capture` replays run on all of them). `torch.Generator(device="cuda")` makes a
generator on the Owner's GPU that draws the numbers a native CUDA generator draws.
See the [PyTorch compatibility limits](docs/TORCH_COMPATIBILITY.md) for
device queries and other CUDA APIs.

## Multiple GPUs

Each GPU gets its own pairing code. To the Guest, every GPU is a separate
server, whether or not they share a machine.

**Owner**

```sh
reflopd gpu list                                          # list GPUs

reflopd up --gpu 0 --listen <LAN-or-Tailscale-addr>:7460  # expose GPUs one by one
reflopd up --gpu 2 --listen <LAN-or-Tailscale-addr>:7460
reflopd up --gpu 0 --gpu 2 --listen <LAN-or-Tailscale-addr>:7460   # or together

reflopd invite --name alice --gpu 0                       # one code per GPU
reflopd invite --name alice --gpu 2
reflopd unpair alice --gpu 0
```

**Guest**

```sh
reflop pair <gpu-0-code>                       # default name: the GPU model
reflop pair <gpu-2-code> --name lab-5090       # or choose a name

reflop rename <current-name> <new-name>
reflop use lab-5090                            # switch the default GPU
reflop unpair nvidia-h100
```

- Default names use the GPU model: `nvidia-h100`, then `nvidia-h100-2`.
- `reflop status` shows whether each pairing is online.

## How it works

> Your Python stays on your machine. Only tensor operations go to the GPU.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/how-it-works-dark.png">
    <img alt="Usually your whole program is copied to the remote machine and Python runs there. With reFLOP, Python runs on your machine and only the tensor operations cross over, to a GPU in a sandbox; a result such as the loss comes back." src="docs/images/how-it-works-light.png" width="840">
  </picture>
</p>

Each time you ask for a value, such as `loss.item()`:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/steps-dark.png">
    <img alt="Five steps. 1, Record, on the Guest: operations are recorded, not run; shapes and dtypes are computed locally. 2, Send: item(), print() or .cpu() sends one graph, once; later steps send its hash and new inputs. 3, Validate, on the Owner: whitelist, schema, shapes and memory are checked before any GPU memory is allocated, and index bounds before each kernel. 4, Run: one worker per session, with no network, exec, fork or Owner files. 5, Return: only what you asked for, usually a few bytes, the loss." src="docs/images/steps-light.png" width="840">
  </picture>
</p>

- Shapes are computed locally, so shape checks never wait on the network.
- Weights and optimizer state stay on the server.
- A repeated graph is sent once; later steps send only new inputs.

## What the Owner is protected from

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/protections-dark.png">
    <img alt="Eight things a Guest might try, and what stops each. Run a shell, a script, a pip package or a CUDA kernel: whitelist, there is no request type for it. Read ~/.ssh, the browser profile or other Guests' data: Landlock, only the worker's own scratch directory. Open a socket, connect to localhost, exec, fork, ptrace: seccomp denies it after warm-up. Index out of bounds to read GPU memory: bounds are checked before the kernel launches. Read stale GPU memory with torch.empty: allocation-only operators return zeros. Fill the disk or exhaust host RAM: safety rails keep max(10%, 20 GiB) of disk and 4 GiB of host RAM free. Hog the GPU: reflopd pause, kill, yield --auto and optional quotas. Impersonate the server: the key is pinned at pairing and a different key is refused." src="docs/images/protections-light.png" width="840">
  </picture>
</p>

> [!TIP]
> `reflopd doctor` shows which protections are active on your machine, and
> `reflopd selftest --security` checks them on a live worker (Landlock,
> seccomp, capabilities, environment, open sockets, namespaces, cgroup). Details:
> [threat model](docs/THREAT_MODEL.md).

## Datasets

Decode and preprocess on your laptop and upload once. After that, each step
sends only batch indices.

```sh
reflop data build --from my_data:load --out ./cifar_pack   # runs your code locally
reflop data push ./cifar_pack --name cifar10               # resumable, verified per 4 MiB chunk
```

```python
ds = reflop.dataset("cifar10")
for batch in ds.loader(batch_size=128, shuffle=True, seed=0):
    x = batch["images"].float() / 255     # gathered on the server
    y = batch["labels"]
```

## Fast steady-state training

Eager mode records every operation on every step, at tens of microseconds per
operation on the client. If a step's graph does not change, `reflop.capture`
replays it on the server without running your Python:

```python
step = reflop.capture(train_step)     # train_step(x, y) -> loss
for x, y in data:
    loss = step(x, y)                 # one request per step after two warm-up calls
```

> [!NOTE]
> Steps whose Python numbers change every step, such as a non-capturable
> Adam's bias correction or a Python learning-rate schedule, are detected and
> refused. Use `capturable=True` or tensor learning rates.

A step whose Python reads a value to pick a branch (Hugging Face models'
mask checks) or whose shapes change between batches takes `reflop.gcapture`
instead: the reads become guards that the server checks on every replay, and
each shape gets its own plan ([Guest guide](docs/GUEST_GUIDE.md#reflopgcapture-reads-and-changing-shapes)).

## Benchmark

Each bar is the share of native CUDA speed kept at that round-trip time;
orange means 70% or more. Owner: RTX 5070. Guest and Owner ran on one
machine, with the round trip added by a delay proxy.

### Training by model

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/benchmark-dark.png">
    <img alt="Share of native speed kept, at 5, 20, 50 and 100 ms: GPT 93, 83, 67, 50%; UNet 87, 75, 59, 43%; ResNet-18 89, 74, 56, 39%; Attention 78, 47, 27, 15%; CNN 60, 30, 15, 8%; LSTM 38, 26, 16, 10%; GRU 31, 21, 13, 8%; MLP 51, 17, 7, 4%." src="docs/images/benchmark-light.png" width="840">
  </picture>
</p>

reFLOP 0.9.0, captured, batch 32, data on the GPU, loss read every 20 steps,
1 Gbit/s link ([10 Gbit/s](benchmark/per-latency/README.md#at-10-gbits) gave the same step times).
Each value read back costs one round trip, so short steps feel the distance
most. [`reflop.fetch_async`](docs/GUEST_GUIDE.md#reading-a-value-without-waiting)
skips the wait; [`reflop.trace_syncs()`](docs/GUEST_GUIDE.md#round-trips)
finds the reads libraries make.

### Other GPUs

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/benchmark-gpus-dark.png">
    <img alt="Median share of native speed kept over the eight models above, at 5, 20, 50 and 100 ms: RTX 5070 75, 42, 22, 13%; T4 85, 55, 41, 28%; L4 101, 78, 56, 42%; A100 40GB 92, 67, 47, 33%; H100 103, 68, 45, 30%; B200 99, 60, 40, 27%." src="docs/images/benchmark-gpus-light.png" width="840">
  </picture>
</p>

The median of the eight models above, reFLOP 0.8.1 on rented
[Modal](https://modal.com) GPUs. Modal runs each GPU in a container, where a
kernel launch costs more, so small models run slower natively and reFLOP keeps
a larger share; above 100%, a captured step beat native PyTorch.
[Per-model tables](benchmark/per-latency/README.md#other-gpus).

### Fine-tuning Qwen2.5 with LoRA

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/benchmark-llm-dark.png">
    <img alt="Share of native speed kept, at 5, 20, 50 and 100 ms: Qwen2.5-3B gcapture 100, 97, 92, 85%; Qwen2.5-1.5B gcapture 98, 93, 85, 74%; Qwen2.5-0.5B gcapture 89, 79, 66, 52%; Qwen2.5-3B eager 40, 38, 37, 35%; Qwen2.5-1.5B eager 32, 31, 29, 26%; Qwen2.5-0.5B eager 18, 17, 16, 14%." src="docs/images/benchmark-llm-light.png" width="840">
  </picture>
</p>

reFLOP 0.9.0, LoRA r=16 on every linear layer, bf16, batch 2 × 512 tokens
(for 3B, the most that fits 12 GB natively), loss read every step,
1 Gbit/s. Transformers runs unchanged:
[`reflop.gcapture`](docs/GUEST_GUIDE.md#reflopgcapture-reads-and-changing-shapes)
replays the step with transformers' per-forward packed-sequence check kept
([details](benchmark/llm-lora/README.md)).

### Projected: larger models

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/benchmark-projection-dark.png">
    <img alt="Projected, not measured. Share of native speed kept, at 5, 20, 50 and 100 ms: 5B 94, 92, 87, 80%; 10B 96, 95, 92, 88%; 15B 97, 97, 95, 92%; 20B 98, 97, 96, 93%; 30B 98, 98, 97, 95%; 50B 99, 98, 98, 97%." src="docs/images/benchmark-projection-light.png" width="840">
  </picture>
</p>

Not measured. Extrapolated from the runs above: native time grows with
parameters, reFLOP's cost only with layers. Assumes a GPU twice as fast as an
RTX 5070 and 25% more reFLOP overhead. One session uses one GPU, so bf16 LoRA
fits up to about 30–35B.

### Other results

Other benchmarks and their full results are in
[`benchmark/`](benchmark/README.md#latency-and-overhead-studies) and the
[live-suite reports](benchmark/report/README.md). Measure your own setup in 10
seconds with `reflop test --<architecture>` (e.g. `--transformer`).

## Limitations

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/limitations-dark.png">
    <img alt="Protection is one way: the Owner's machine is protected from Guests, but Guests' data and models are visible to the Owner. Not supported: arbitrary CPU programs, custom CUDA or Triton kernels, and image and text decoding on the server. Results can differ bitwise from local runs (TF32, non-deterministic kernels). If a worker is killed, its session state is lost, unless the Guest uses checkpoints, which the Owner must allow." src="docs/images/limitations-light.png" width="840">
  </picture>
</p>

See [all limitations](docs/THREAT_MODEL.md#known-limitations) and
[automatic checkpoints](docs/GUEST_GUIDE.md#automatic-checkpoints).

## Documentation

[runtime.reflop.ai](https://runtime.reflop.ai) has these guides as a
searchable site, with the Python API, the operator set and the changelog.

| Guide | Covers |
|---|---|
| [Owner guide](docs/OWNER_GUIDE.md) | setup, exposure, Level 1, SSH mode, rails, quotas, allowances, troubleshooting |
| [Guest guide](docs/GUEST_GUIDE.md) | API, capture, datasets, placement, what works and what doesn't |
| [C and C++ API](clib/README.md) | `libreflop` for non-Python programs |

**Design:** [Threat model](docs/THREAT_MODEL.md) · [Design decisions](docs/DECISIONS.md) · [Spike report](docs/SPIKE_REPORT.md) · [Operator set](docs/OPSET.md)

## Development

```sh
make build              # bin/reflopd
make test               # Go tests (race) and Python tests
make lint               # gofmt, go vet, ruff, and the I1/I2 static check
make build-probes       # test build with isolation probes (never ship it)
make test-isolation     # run the probes inside real sandboxed workers
make clib               # libreflop and the C/C++ examples
```

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and the
[Code of Conduct](CODE_OF_CONDUCT.md).

## AI Assistance Disclosure

Portions of this codebase and documentation were generated or refactored with the assistance of `Claude Code`, `Codex` and `Github Copilot`. All AI-generated code has been reviewed, tested, and verified by the maintainers.

## License

[Apache-2.0](LICENSE)
