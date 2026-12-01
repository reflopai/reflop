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

- Run your existing **PyTorch code** with a **simple prefix.**

```sh
reflop run python train.py    # device="cuda"
```

- Or use the **`reflop` library**, and simply **run the script.**

```python
import torch, reflop

dev = reflop.device()         # The connected GPU
model = MyModel().to(dev)     # Weights live on the server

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
> **The server never runs Guest code.** It accepts graphs over a closed set of
> 582 operators (571 PyTorch overloads, 11 reFLOP-native), validates them, and
> runs them in a sandboxed worker.
>
> No request can say "delete a file", "open a
> socket" or "start a process", so a Guest can't do any of those.

## Install

| Side | Install | Platform | Requires |
|---|--- | ---|---|
| **Guest** | `reflop` | macOS or Linux | Python ≥ 3.10, PyTorch ≥ 2.6 |
| **Owner** | `reflopd` | Linux x86_64 or aarch64, glibc ≥ 2.28 | NVIDIA driver ≥ 525 |

---

### Guest : `reflop`

- **PyPI package**

```sh
# Recommended
uv add reflop

# Or
pip install reflop
```

This installs both the **Python library** (`import reflop`) and the **`reflop` command** in that environment.

- **Install script**

```sh
curl -fsSL https://reflop.ai/install.sh | sh
```

The script installs into the active virtual environment if there is one, otherwise
into an environment of its own.

---

### Owner : `reflopd`

- **Install script**

```sh
curl -fsSL https://reflop.ai/install.sh | sh -s -- --server
```

`reflopd` goes to `~/.local/bin`.

---

### Update

```sh
reflop update      # Guest
reflopd update     # Owner
```

Each one updates only its own program to the newest release, after checking
the release signature.

> [!WARNING]
> On 0.2.0 or earlier, plain `update` can fail because the repository moved.
>
> Run `reflop update --version v0.2.1` (Guest) or
> `reflopd update --version v0.2.1` (Owner) once, then use plain `update`.

In a uv project, `reflop update` upgrades `reflop` in
`uv.lock` and syncs, so `uv run` keeps the new version.

In a pip environment
it installs the release's wheel. `pip install -U reflop` and
`uv lock --upgrade-package reflop && uv sync` also work. The files on PyPI are
the files of the signed GitHub release.

<details>
<summary><b>From the Releases tab</b></summary>

<br>

Download `reflopd_0.5.1_linux_<arch>.tar.gz` or
`reflop-0.5.1-py3-none-any.whl` from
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

> Owner side `reflopd`
```sh
# 0) If ufw is enabled, allow port 7460/tcp
sudo ufw allow 7460/tcp

# 1) Set up and start on IP address (Tailscale recommended)
reflopd up --listen <IP-addr>:7460

# 2) To Invite a user, print the pairing code
reflopd invite --name alice
```

> Guest side `reflop`
```sh
# 3) Pair and check
reflop pair reflop1-baaraai2b4…
reflop status

# 4) Test throughput (Owner must be running reflopd>=0.4.2)
reflop test --unet
reflop test --resnet

# 5) Run your training code
python reflop_train.py          # Embed `reflop` in code
reflop run python train.py      # Or just add a prefix command
```

## Multiple GPUs

**Owner**

> If you have multiple GPUs, you can expose them individually or together. Each GPU gets its own pairing code.

```sh
# List available GPUs
reflopd gpu list

# Choose which GPUs to expose
reflopd up --gpu 0 --listen <LAN-or-Tailscale-addr>:7460
reflopd up --gpu 2 --listen <LAN-or-Tailscale-addr>:7460

# Or expose both at once
reflopd up --gpu 0 --gpu 2 --listen <LAN-or-Tailscale-addr>:7460

# Invite a Guest to a specific GPU
reflopd invite --name alice --gpu 0
reflopd invite --name alice --gpu 2

# Unpairing works the same way
reflopd unpair alice --gpu 0
```

**Guest**

> The Guest essentially treats each GPU as a separate server, regardless of whether they reside in the same machine or not. Each pairing code is for one GPU.

```sh
# Can pair multiple GPUs, each with its own pairing code
reflop pair <gpu-0-code>
reflop pair <gpu-2-code> --name lab-5090

# Rename a paired GPU
reflop rename <current-name> <new-name>

# Switch to a different GPU
reflop use lab-5090

# Unpair a specific GPU
reflop unpair lab-h100
```

Default names use the GPU model, for example `nvidia-h100` and `nvidia-h100-2`.
`reflop status` shows whether each pairing is online.

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/how-it-works-dark.png">
    <img alt="Usually your whole program is copied to the remote machine and Python runs there. With reFLOP, Python runs on your machine and only the tensor operations cross over, to a GPU in a sandbox." src="docs/images/how-it-works-light.png" width="840">
  </picture>
</p>

| Step | Where | What happens |
|---|---|---|
| **1. Record** | Guest | Every PyTorch operation on a `reflop` tensor is recorded instead of run. Shapes and dtypes are computed locally, so shape-dependent code needs no round trip. |
| **2. Send** | Guest → Owner | `loss.item()`, `print(t)` or `.cpu()` turns the recording into one graph. The graph is sent once; later steps send only its hash and the new inputs. |
| **3. Validate** | Owner | Strict decoding, the operator whitelist, schema and argument checks, shape inference on meta tensors, and a peak-memory estimate against the GPU's size, all before any GPU memory is allocated. Index arguments are bounds-checked before each kernel launches. |
| **4. Run** | Owner | One worker process per session, with no network, no `exec`, no `fork`, and no access to the Owner's files. Weights and optimizer state stay on the server between steps. |
| **5. Return** | Owner → Guest | Only what you asked for. Usually a few bytes: the loss. |

## What the Owner is protected from

| A Guest tries to | What happens |
|---|---|
| run a shell, a script, a pip package, a CUDA kernel | there is no request type for it; only whitelisted operators exist |
| read `~/.ssh`, the browser profile, other Guests' data | the worker's Landlock domain covers only its own scratch directory |
| open a socket, connect to localhost, `exec`, `fork`, `ptrace` | seccomp denies it after warm-up |
| index out of bounds to read GPU memory | bounds are checked before the kernel launches |
| read stale GPU memory with `torch.empty` | allocation-only operators return zeros |
| fill the disk or exhaust host RAM | safety rails: disk keeps max(10%, 20 GiB) free, host RAM keeps 4 GiB |
| hog the GPU | `reflopd pause`, `kill`, `yield --auto`; optional quotas |
| impersonate the server | the client pins the server key at pairing and refuses a different one |

> [!TIP]
> `reflopd doctor` shows which protections are active on your machine, and
> `reflopd selftest --security` checks them on a live worker. Details:
> [threat model](docs/THREAT_MODEL.md).

## Datasets

Decode and preprocess on your laptop, upload once, then send only batch indices:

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

Eager mode records every operation each step, which costs tens of microseconds
per operation on the client. For steps whose graph does not change,
`reflop.capture` replays the step on the server without running your Python:

```python
step = reflop.capture(train_step)     # train_step(x, y) -> loss
for x, y in data:
    loss = step(x, y)                 # one request per step after two warm-up calls
```

Share of native CUDA speed kept, from the 0.6.0 benchmark run of 2 December
2026: Owner RTX 5070, batch 128, data already on the GPU, `reflop.capture` on,
Guest on another machine over the network.

| Workload | Native CUDA speed kept |
|---|---|
| UNet | **93%** |
| ResNet-18 | **89%** |
| Attention | **88%** |
| GPT | 84% |
| CNN | 77% |
| MLP | 44% |
| LSTM | 34% |
| GRU | 21% |

- **The server replays captured steps as CUDA graphs when that is faster.**
  Since 0.6.0 a GPU worker records the kernels of a captured step once and
  launches them together, after timing both ways, so a step of many small
  operations no longer waits on the server launching each one (ADR-076).
  Every check on the Guest's inputs still runs before each replay, and the
  results are the same bit for bit. Smaller batches gain the most: at
  batch 8 and 32, captured attention steps keep 65–66% of native speed and
  the CNN 61–65% (39–44% in 0.4.5).
- **LSTM and GRU are still the slowest.** They run one timestep at a time.
  The CUDA graph halves their step on the server (an LSTM step at batch 128
  takes 5.0 ms instead of 10.5 ms there), and with the fused cells (0.4.5)
  and a shorter executor loop (0.5.1), a captured step takes 2.7–6.1× less
  time than in 0.4.5. The rest of the gap is mostly GPU time: one fused cell
  per timestep, where native PyTorch runs cuDNN's kernel over the whole
  sequence.
- **Very short steps are bound by the request, not the GPU.** An MLP step
  runs on the server in 0.15–0.19 ms but takes 0.5–0.6 ms on the Guest.
- **Uploading inputs every step is bound by the network** (about 10 MiB/s
  and a 4.0 ms round trip in this run; reFLOP moves data as fast as plain
  ssh over the same link). Those cases keep 0.2–76% of native speed,
  depending on how much a step uploads. Keep the data on the server: a
  [dataset](docs/GUEST_GUIDE.md#datasets) needs 8 bytes per sample, and took
  the CNN from 142 ms to 2.3 ms per step.
- **The GPU itself runs at native speed.** Matmul measured on the GPU reaches
  the same TFLOP/s as native CUDA.
- **Several Guests share the GPU.** Eight processes at once reached 1.81× the
  throughput of one, with the GPU split evenly between them.
- **Long runs are stable.** A 20-minute soak ran 83,400 steps at a constant
  14.1 ms/step, with flat memory use.
- **Opening a session takes about 1.4 s.** Almost all of it is the Owner
  starting the sandboxed worker (3.5 s before 0.4.5, which ships the
  runtime with compiled bytecode).

These numbers come from a LAN connection with a 4.0 ms round trip. Yours
depend on your connection: `reflop test --<architecture>` (for example
`reflop test --transformer`) measures them in about 10 seconds. See
[`benchmark/`](benchmark/README.md) to reproduce the full run, and the
[report](benchmark/report/2026-12-02-0.6.0/README.md) for this run with its data.

Steps whose Python numbers change every step (a non-capturable Adam's bias
correction, a Python learning-rate schedule) are detected and refused; use
`capturable=True` or tensor learning rates.

## More Information

| | |
|---|---|
| `reflopd status` · `top` · `audit` | who is connected, live memory and FLOPs, the audit log |
| `reflopd pause` · `resume` · `kill alice` · `say "…"` | Owner controls |
| `reflopd revoke alice` · `users delete alice` | cut a Guest off; then remove them and their data |
| `reflopd unpair alice` · `reflop unpair` | both of those in one step; the Guest's side, so they can pair again |
| `reflopd yield --auto` | pause Guests while you use the GPU yourself |
| `reflopd quota set alice --device-memory 6GiB` | optional quotas (none by default) |
| `reflopd rails show` · `rails set --ram 8GiB` | safety rails (always on) |
| `reflopd invite --name bob --via ssh --key "ssh-ed25519 …"` | use a key from `reflop key --ssh --new` over an SSH forced command |
| `sudo reflopd install --system` | move reflopd into a dedicated system account |
| `reflop data build` · `push` · `ls` · `rm` | datasets |
| `reflop verify` | cross-check small graphs against your CPU |
| `reflop test --transformer` · `--unet` · `--all` | your training speed over this connection, as a share of the same model's native speed on the server's GPU (about 10 s per architecture) |
| `with reflop.placement("local"):` | run part of the program on the client |

**Documentation:** [runtime.reflop.ai](https://runtime.reflop.ai) has these guides as a searchable site, with the Python API,
the operator set and the changelog.

**Guides:** [Owner guide](docs/OWNER_GUIDE.md) (setup, exposure, Level 1, SSH mode, rails, quotas, troubleshooting)
· [Guest guide](docs/GUEST_GUIDE.md) (API, capture, datasets, placement, what works and what doesn't)
· [C and C++ API](clib/README.md) (`libreflop` for non-Python programs)

**Design:** [Threat model](docs/THREAT_MODEL.md) · [Design decisions](docs/DECISIONS.md) · [Spike report](docs/SPIKE_REPORT.md) · [Operator set](docs/OPSET.md)

> [!WARNING]
> **Limitations**
> - The Owner can see Guests' data and models. reFLOP protects the Owner's machine from Guests, not the other way around.
> - No arbitrary CPU programs, custom CUDA or Triton kernels, or server-side image and text decoding.
> - GPU results can differ bitwise from local runs (TF32, non-deterministic kernels).
> - Killing a worker loses its session state, unless the Guest uses [checkpoints](docs/GUEST_GUIDE.md#automatic-checkpoints), which the Owner must allow.
>
> [All limitations](docs/THREAT_MODEL.md#known-limitations)

## reFLOP vs recom

| | Use it for | Access |
|---|---|---|
| [recom](https://github.com/chaseungjoon/recom) | your own remote machine | full shell over SSH |
| **reFLOP** | a GPU shared with people you don't fully trust | whitelisted tensor operators only |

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
