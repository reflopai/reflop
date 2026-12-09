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

[Install](#install) · [Quick Start](#quick-start) · [How it works](#how-it-works) · [Security](#what-the-owner-is-protected-from) · [Docs Website](https://runtime.reflop.ai)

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
> 596 operators (571 PyTorch overloads, 25 reFLOP-native). Each request is
> validated, then run in a sandboxed worker. There is no request for
> "delete a file", "open a socket" or "start a process".

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/opset-dark.png">
    <img alt="Guest requests reach a wall of 596 operators. Operator calls such as aten.mm, aten.convolution and aten.relu pass through, are validated, and run in a sandboxed worker on the Owner's machine. Things like rm -rf /, exec or socket() are not operators, so no request can express them." src="docs/images/opset-light.png" width="840">
  </picture>
</p>

## Install

| | Guest: `reflop` | Owner: `reflopd` |
|---|---|---|
| **Platform** | macOS or Linux | Linux x86_64 or aarch64, glibc ≥ 2.28 |
| **Requires** | Python ≥ 3.10, PyTorch ≥ 2.6 | NVIDIA driver ≥ 525 |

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
- **pip environment:** installs the release's wheel.
- `pip install -U reflop` and `uv lock --upgrade-package reflop && uv sync` also work.
  The files on PyPI are the files of the signed GitHub release.

> [!WARNING]
> On 0.2.0 or earlier, plain `update` can fail because the repository moved.
> Run `reflop update --version v0.2.1` or `reflopd update --version v0.2.1`
> once, then use plain `update`.

<details>
<summary><b>From the Releases tab</b></summary>

<br>

Download `reflopd_0.7.3_linux_<arch>.tar.gz` or
`reflop-0.7.3-py3-none-any.whl` from
[Releases](https://github.com/reflopai/reflop/releases) with `checksums.txt`
and `checksums.txt.sig`. Check the signature, then the file:

```sh
echo 'reflop-release ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIKqs9C0dx4nGfqCL1Vw0hgwleOGNaDOPYyMBCwYU3lsW' > allowed_signers
ssh-keygen -Y verify -f allowed_signers -I reflop-release -n reflop-release -s checksums.txt.sig < checksums.txt
sha256sum --check --ignore-missing checksums.txt
```

Then put `reflopd` on your `PATH` or `pip install` the wheel.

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
reflop run python train.py               # or any script, with the prefix
```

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
> `reflopd selftest --security` checks them on a live worker. Details:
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

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/benchmark-dark.png">
    <img alt="Share of native CUDA speed kept by round-trip time, from the 0.7.1 latency study of 7 December 2026 (Owner RTX 5070, batch 32, data already on the GPU, reflop.capture on, loss read every 20 steps; Guest and Owner on one machine, round trip added by a delay proxy). At 5 ms (about a LAN), 20, 50 and 100 ms: GPT 89, 78, 64, 52%; UNet 87, 74, 59, 45%; ResNet-18 82, 71, 53, 40%; Attention 48, 44, 26, 16%; CNN 61, 31, 16, 9%; LSTM 37, 26, 16, 10%; GRU 33, 23, 14, 9%; MLP 46, 18, 8, 4%." src="docs/images/benchmark-light.png" width="840">
  </picture>
</p>

- **Every value you read back costs one round trip, and nothing else waits on
  the network.** A step takes its time on a loopback connection plus the
  round trip divided by the steps between reads, so models with long steps
  hold up and short steps feel every millisecond: reading the loss every 20
  steps, captured GPT keeps 78% of native speed at a 20 ms round trip and an
  MLP 18%. Reading it every step costs a full round trip per step; use
  [`reflop.fetch_async`](docs/GUEST_GUIDE.md#reading-a-value-without-waiting)
  to log it, and [`reflop.trace_syncs()`](docs/GUEST_GUIDE.md#round-trips)
  to find the reads that libraries make for you. [Per-latency results](benchmark/per-latency/README.md) cover
  11 models from 0 to 100 ms, and the
  [overhead breakdown](benchmark/overhead-breakdown/README.md) shows where the
  rest of the time goes: in eager mode it is mostly the client recording each
  operation, with capture mostly the network and, for LSTM and GRU, slower GPU
  kernels than cuDNN's.
- **CUDA graphs (0.6.0).** The worker records a captured step's kernels once
  and launches them together when timing shows that is faster. Steps with
  many small operations no longer wait on each launch (ADR-076).
- **LSTM and GRU (0.6.1).** The 0.6.0 run used one fused cell per timestep;
  native PyTorch runs cuDNN over the whole sequence. Since 0.6.1 each layer is
  one operation, and a stack of layers is one operation whose layers overlap
  on the GPU (ADR-077, ADR-078). A captured two-layer LSTM step at batch 128
  went from 5.1 ms to **2.5 ms** (native cuDNN: 1.7 ms).
  See [recurrent layers](docs/GUEST_GUIDE.md#recurrent-layers).
- **Very short steps are bound by the request.** An MLP step runs on the
  server in **0.15–0.19 ms** but takes **0.5–0.6 ms** on the Guest.
- **Uploading inputs every step is bound by the network.** At about 10 MiB/s
  and a 4.0 ms round trip, these cases keep **0.2–76%** of native speed,
  depending on how much a step uploads. A [dataset](docs/GUEST_GUIDE.md#datasets)
  keeps the data on the server at 8 bytes per sample, and took the CNN from
  **142 ms** to **2.3 ms** per step. When a batch must be uploaded each step,
  [send `uint8` and upload the next batch before reading a value](docs/GUEST_GUIDE.md#uploading-a-batch-every-step).
- **Long runs are stable.** A 20-minute soak ran 83,400 steps at a constant
  14.1 ms/step, with flat memory use.

`reflop test --<architecture>` (for example `reflop test --transformer`)
measures your own setup in about 10 seconds. To reproduce the chart, see
[`benchmark/per-latency`](benchmark/per-latency/README.md); the full live
suite is in [`benchmark/`](benchmark/README.md), and the bullets' 0.6.0 numbers
(batch 128, Guest on another machine over a LAN) are in its
[report](benchmark/report/2026-12-02-0.6.0/README.md).

> [!NOTE]
> Steps whose Python numbers change every step, such as a non-capturable
> Adam's bias correction or a Python learning-rate schedule, are detected and
> refused. Use `capturable=True` or tensor learning rates.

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
| [Owner guide](docs/OWNER_GUIDE.md) | setup, exposure, Level 1, SSH mode, rails, quotas, troubleshooting |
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

## License

[Apache-2.0](LICENSE)
