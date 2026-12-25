# reFLOP Guest guide

You train on someone else's GPU from your own machine. Your Python program runs
here; reFLOP sends the tensor math to the server and brings back only the
values you ask for. Your machine needs no CUDA: a MacBook works.

- [Install and pair](#install-and-pair)
- [The device](#the-device)
- [When work is sent](#when-work-is-sent)
- [Sessions](#sessions)
- [Your usage](#your-usage)
- [Errors](#errors)
- [Datasets](#datasets)
- [reflop.capture](#reflopcapture)
- [Testing your connection](#testing-your-connection)
- [Measuring throughput](#measuring-throughput)
- [Unmodified CUDA scripts](#unmodified-cuda-scripts)
- [Placement](#placement)
- [The server CPU](#the-server-cpu)
- [Saving state](#saving-state)
- [Mixed precision](#mixed-precision)
- [Attention](#attention)
- [Recurrent layers](#recurrent-layers)
- [What works and what does not](#what-works-and-what-does-not)
- [Numerics](#numerics)
- [Troubleshooting](#troubleshooting)
- [CLI reference](#cli-reference)
- [Privacy](#privacy)

## Install and pair

```sh
uv add reflop                   # or: pip install reflop, in your project's environment
reflop pair reflop1-…          # the code the Owner gave you
reflop status
reflop verify                   # optional: compares a few results with your CPU
reflop test --transformer       # optional: your speed over this connection
```

`reflop` on PyPI is the library you import and the `reflop` command. Install it
where your training code runs, so `import reflop` works there. It needs Python
3.10 or newer and PyTorch 2.10 or newer; a CPU-only PyTorch is enough. With an
older PyTorch, `reflop.device()` raises an error that names the version it
needs, and `reflop doctor` reports it. The client also accepts older releases
of `protobuf` (5.29.6 or newer, below 8, except 6.30 and 6.31.0) and
`cryptography` (42 or newer), so that
it fits into existing environments; some of those have published security
advisories. If your project pins one, raise the pin and install the project
again, so that the new version is checked against your other packages. With uv:
`uv lock --upgrade-package protobuf --upgrade-package cryptography`, then
`uv sync`. With pip: `pip install -U -r requirements.txt`.

Every version on PyPI is uploaded from the signed GitHub release, after its
signature is checked.

The install script does the same from the GitHub release and checks the
signature on your machine:

```sh
curl -fsSL https://reflop.ai/install.sh | sh
```

The script brings the release key it checks with, so this trusts the web host
that serves it. You can also
[check the script before you run it](../README.md#check-the-install-script-first).

It installs into the active virtual environment if one is active. Otherwise it
installs the `reflop` command into its own environment (a `uv tool` when uv is
installed, else `~/.local/share/reflop/client-venv`) and prints the line to add
the library to your project. To choose the Python, set `REFLOP_PYTHON`: a
virtual environment's Python gets the client in that environment, and any other
Python is used to make the private one. `sh -s -- --help` lists the options.

An invite works once, until it expires: after 24 hours unless the Owner chose
otherwise, or 365 days for an SSH invite. Keep a TLS invite private, like a
password: until you use it, whoever has the code can pair in your place. If it
was already used when you try it, tell the Owner. If `reflop pair` says it
expired, the message shows the expiry time and this machine's clock, both in
UTC. If the Owner made the invite recently, this machine's date or time is
probably wrong: compare `date -u` here and on the Owner's machine.

If TLS pairing says “connection refused,” ask the Owner to check that
`reflopd` is listening on the address and port in the invite and that the
firewall allows inbound TCP on that port. The error shows the UFW command
for the refused port, for example `sudo ufw allow 7460/tcp`. Run it on the
Owner's machine if it uses UFW. [Owner network setup](OWNER_GUIDE.md#network-exposure)

Each GPU pairing uses its own Ed25519 key in `~/.config/reflop/gpu-keys/`
(mode 0600) and pins the daemon key. Existing host-wide pairings use the
original machine key (`id_ed25519` or the macOS login Keychain). Run
`reflop key --write-file` to export that original key for libreflop on
macOS. SSH pipe mode writes it on the first connection.
`REFLOP_CLIENT_HOME` selects a separate client configuration and keys.

With an SSH invite, the client also pins the server's SSH host keys. It keeps
them in its own `known_hosts` file and runs ssh with
`StrictHostKeyChecking=yes`, so a host that presents any other key is refused,
whatever your `~/.ssh/config` says. From that file (and `/etc/ssh/ssh_config`)
it takes only what reaches the host: `HostName`, `Port`, `User`, `ProxyJump` or
`ProxyCommand`, `ConnectTimeout`, the addresses to bind and the ciphers. The
server is offered your reFLOP key and no other, and gets none of your
environment. A jump host is contacted with your own settings for it. If ssh
cannot read the configuration, reFLOP says so and does not connect.
Servers paired with an older client have no
pinned host keys; ssh then checks your `~/.ssh/known_hosts`, and never accepts
an unknown key. Pair again with a new invite to pin them.

### Pairing with more GPUs

```sh
reflop pair <code>
reflop status
reflop rename nvidia-h100 lab-2
reflop use lab-2
reflop --server lab-2 status
```

Each card needs its own invite, even when two cards share an endpoint.
New GPU pairings get a name like `nvidia-mx450` or `nvidia-h100`. Names
are unique on your machine, so another H100 gets `nvidia-h100-2` even
if it's at a different address. Use `--name` when pairing to pick your own
name, or `reflop rename <old> <new>` afterward. Renaming works offline
and carries over the default selection. Update any scripts, environment
variables, or project settings that refer to the old name.

`reflop status` marks the default with `*` and checks each pairing.
A GPU shows `online` when authentication succeeds and the daemon
advertises that GPU. A host-wide pairing shows `online` when it can use
at least one device. `offline` also covers connection or authentication
failures. Use `reflop --server <name> status` for details. On narrow
terminals, long values may be shortened. Redirect the output to see them
in full.

The first pairing becomes the default. `use` changes the default for new
sessions. Running sessions stay where they are. To use two at once in Python,
call `reflop.device(0, server="lab-0")` and `reflop.device(1, server="lab-2")`.
Then name the device each time (`reflop:0`, `reflop:1`, or what
`reflop.device()` returned). A plain `"reflop"` means device 0 if it is open. If
several sessions are open and none is device 0, `torch.zeros(..., device="reflop")`
uses the session opened last, while `.to("reflop")` and
`torch.tensor(..., device="reflop")`, which PyTorch passes on as `reflop:0`, raise
an error. A loss computed on the client may use tensors from both: each gradient
goes back to the session its tensor came from.
If a paired GPU is unavailable, the session fails. An explicit `kind="cpu"`
can still use the Owner's CPU when enabled.

### Unpairing

```sh
reflop unpair lab          # or just `reflop unpair` for the default server
```

This revokes the pairing's keys and forgets the pairing here. If it was your
default GPU, use `reflop use <name>` to choose another. The Owner can run
`reflopd unpair <your-name> --gpu <index-or-uuid>` to delete that identity,
its datasets, and its snapshots. Either side may go first. Once both have,
you can pair with a new invite.

If the server cannot be reached, `reflop unpair` still forgets it and tells
you to ask the Owner to run `reflopd unpair <your-name>`. `--local` skips the
connection. If the Owner unpaired you first, commands fail with "no longer
accepts this machine's key: run `reflop unpair lab`". `reflop pair` with a
GPU you are still paired with points to its existing alias.

## The device

```python
import torch, reflop

dev = reflop.device()                 # default paired server, its GPU
model = Net().to(dev)
x = torch.randn(64, 784).to(dev)
y = torch.zeros(64, dtype=torch.long, device=dev)
```

`reflop.device(server="lab", kind="cuda")` picks a paired server by name and a
device kind. Tensors on this device print as `device='reflop:0'`.
Explicit session indexes are integers from 0 through 127.
`torch.manual_seed(n)` also seeds open reFLOP sessions. Use `reflop.seed(n)`
to seed all open sessions and set the initial seed for sessions opened later.
You can call it before `reflop.device()`.

`torch.Generator(device=dev)` (and `torch.Generator(device="cuda")` under
`reflop run`) makes a generator of your session's worker, on its device.
Random ops given it with `generator=` draw on the Owner, exactly the numbers
the same generator draws on that device natively: on a CUDA Owner, a CUDA
generator's. `manual_seed()`, `seed()`, `initial_seed()`, `get_state()`,
`set_state()`, `get_offset()`, `set_offset()`, `clone_state()`,
`graphsafe_get_state()`, `graphsafe_set_state()` and `philox_state()` act on
it in order with the ops you queued before them; the ones that return a
value (`get_state()`, `get_offset()`, `philox_state()`) and the ones whose
argument the Owner checks (`set_state()`, `set_offset()`, `clone_state()`,
`graphsafe_get_state()`) wait for the Owner, a round trip like `.item()`.
A generator you drop is released on the Owner after the work that used it.
It cannot be pickled: its state is on the Owner (use `get_state()`). A
session holds at most 1,024. A checkpoint keeps their states, so after
`reflop.recover()` they draw what they drew after the checkpoint; one made
after the checkpoint starts again from its seed, and after
`reflop.resume()` in a new process, generators are new. Ops that reFLOP
runs on your CPU (`torch.randperm` with a generator, `cauchy_`,
`log_normal_`, `geometric_`, `poisson`, `randint_like`), `random_()`
without bounds and `random_(low, None)` on an int64 tensor (give the upper
bound), cannot take such a generator and raise
`UnsupportedOperatorError`; `torch.randint` and `random_(low, high)` work.
An ordinary CPU generator works on CPU ops, and on a reFLOP op raises
PyTorch's `RuntimeError` ("Expected a 'cuda' device type for generator"),
as natively. Under `reflop run`, a session generator on an op that runs on
your CPU raises PyTorch's `RuntimeError` too ("Expected a 'cpu' device
type"). A session holds at most 1,024 generators. Two differences from
native: with `reflop.device()` in your own program (no `reflop run`), the
session generator is also a CPU generator on your machine, so a CPU op
given it draws from that local stand-in instead of raising (keep it to ops
on the reflop device); and the generator's
identity is part of each graph that uses it, so code that makes a new
generator for every call (as diffusers pipelines do) registers new graphs
on the Owner for each call, which costs a few milliseconds more on that
call's first step. These need an Owner running reFLOP 0.9.0 or newer.

## When work is sent

Operations on reFLOP tensors are recorded, not executed. The recording is sent
as one graph when a value has to leave the server:

| You call | What happens |
|---|---|
| `.item()`, `float(t)`, `if t > 0:`, `.tolist()` | runs everything recorded so far, fetches the value |
| `print(t)`, `.cpu()`, `.numpy()` | same, fetches the tensor |
| `reflop.step_boundary()` | runs the pending work, fetches nothing |
| `reflop.fetch_async(t)` | runs the pending work, starts fetching `t`, returns at once |
| `torch.nonzero`, boolean-mask indexing | counts on the server first, then continues (two round trips) |
| `torch.bincount` on a non-empty tensor | finds the output length on the server first, then continues (two round trips) |
| `optimizer.step()` (any `torch.optim` optimizer), when nothing was read during the step, and at least 300 operations are pending or the step was cut at 20,000 operations | runs the pending work |
| every 20,000 recorded operations | runs the pending work |

Execution is asynchronous: your loop keeps recording step N+1 while the server
runs step N. A server-side error from an earlier step is raised at the next point
where you wait for a value, the same way CUDA errors surface. A value you read
is never stale: if any earlier request failed, the read raises that error
instead of returning data (see [Errors](#errors)).

Identical steps produce identical graphs, so after the first step or two only
the graph's hash and the step's inputs are sent. Learning rates, step counts and
other Python floats are sent as inputs, not baked into the graph, so they do not
force a new graph each step. A training loop that never reads a value (no
`.item()`) is sent at the end of an optimizer step once 300 operations are
pending, so every flush holds the same whole steps and replays a graph the
server already has (`REFLOP_STEP_FLUSH_NODES` sets the 300). Before 0.8.9 such
a loop was cut every 20,000 operations, at a different point of the step each
time, and ran about three times slower than one that read every step. A step
that reads nothing and is longer than 20,000 operations is cut inside, and its
rest is sent at its end, so the next step is cut at the same points. A loop that reads every few steps is
also sent at the step ends in between, so the server runs those steps while
your loop records the next ones. A loop that reads during the step is sent by
the read and is not flushed again. For a
loop without a `torch.optim` optimizer, call `reflop.step_boundary()` at the
end of each step to keep its graphs repeating.
`reflop.stats()` shows flushes, graph registrations, executes and tensor bytes
sent and received (tensor payloads only, not protocol framing).

### Reading a value without waiting

Each `.item()` waits a full round trip to the server, so a loop that logs its
loss every step runs at one step per round trip. `reflop.fetch_async(t)` starts
the read and returns a handle at once; `.result()` waits for the value and
returns it as a CPU tensor, the same value `t.cpu()` would have returned when
you called `fetch_async`. `.done()` says whether it has arrived. Steps keep
flowing to the server while reads are on their way:

```python
import collections

pending = collections.deque()
for x, y in batches:
    pending.append(reflop.fetch_async(step(x, y)))
    while pending and pending[0].done():
        log(pending.popleft().result().item())
for h in pending:
    log(h.result().item())
```

With a 50 ms round trip, a captured MLP step that logged its loss with
`.item()` every step took 52.9 ms; with `fetch_async` it took 0.58 ms, against
0.39 ms without reading at all. The value is exact, never a guess. If a request
sent before the read failed, `.result()` raises that error rather than return a
value that may be stale, as every read does; a failure of a later request
surfaces at your next read or `reflop.synchronize()`.

How much reading costs follows one rule. In the 0.9.8
[latency study](../benchmark/per-latency/README.md) (11 models, round trips of
0 to 100 ms over a 1 Gbit/s link), every read cost exactly one round trip and
nothing else waited on the network: a step took its time on a loopback
connection plus the round trip divided by the steps between reads. At a 5 ms
round trip, captured steps that read the loss every step kept 4–46% of native
speed; read every 20 steps, the same steps kept 30–93%. A model keeps half its loopback speed when the round
trip reaches (steps between reads) × (its step time), so read rarely, or late
with `fetch_async`.

### Round trips

Your program waits for the server only when it needs an answer. Each such wait
is a round trip: a step that waits B times takes its time on a loopback
connection plus B × the round trip. Libraries make reads you never wrote, so
B is often higher than the `.item()` calls in your own code suggest.

To see where your program waits, trace it:

```python
with reflop.trace_syncs():
    for _ in range(20):
        train_step()
```

When the block ends, a report goes to stderr. For each place that waits, it
gives the round trips, the time spent waiting, the line and library call that
made the wait, and the change that avoids it when one is known.
`REFLOP_TRACE_SYNCS=1 python train.py` traces the whole program and reports at
exit. Divide by your number of steps for B. The count is the same with an
in-process session (`reflop.device(local="cpu")`), so you can find the waits
without a server. Only the time waited depends on the network.

The common round trips, as measured on reFLOP 0.7.1 with real training code,
and how to avoid each. Every change here gives the same results:

| Where | Round trips | Avoid it with |
|---|---|---|
| `loss.item()`, accuracy counters, `float(t)` in your loop | 1 per read | `reflop.fetch_async` read a few steps later. Or keep counters on the device (`correct += (pred == y).sum()`) and read them once per logging interval |
| `reflop.fetch_async(t).result()` one step later | about half a round trip per step at 50 ms | read it at least (round trip / step time) steps after starting it |
| `GradScaler` with float16 and a non-fused optimizer | 1 per step | a fused optimizer (`AdamW(fused=True)`, `SGD(fused=True)`): reFLOP's fused kernels take `found_inf` on the server. With bfloat16, no `GradScaler` is needed |
| Hugging Face decoder models (Qwen, Llama, SmolLM and others) | 1 per forward, and `reflop.capture` refuses the step | transformers' mask code reads a value on every forward: the packed-sequence check reads the position ids, and with an `attention_mask` the padding check reads the mask. [`reflop.gcapture`](#reflopgcapture-reads-and-changing-shapes) turns these reads into checks on the server, so a replayed step waits for none of them. Without gcapture, and without an `attention_mask`: if your batches never pack several sequences into one row, replace the packed-sequence check with its answer, `import transformers.masking_utils as mu; mu.find_packed_sequence_indices = lambda position_ids: None` |
| Hugging Face `Trainer` defaults | 3.2 per step | `TrainingArguments(logging_nan_inf_filter=False)`: 1.2 per step (its NaN filter reads the loss twice per micro-batch) |
| `torch.distributions` | 1 per distribution and per `log_prob`, `sample` check | `validate_args=False`, `torch.distributions.Distribution.set_default_validate_args(False)`, or `python -O` |
| Lightning `self.log(..., prog_bar=True)` every step | 2 per step | log per-step values without `prog_bar` |
| boolean-mask indexing (`logits[mask]`), `torch.nonzero` | 2 or 3 per use | `ignore_index` in the loss, or `torch.where` weights instead of selecting |
| `clip_grad_norm_(error_if_nonfinite=True)`, `ReduceLROnPlateau.step(loss)` | 1 per call | the `clip_grad_norm_` default; call the scheduler once per epoch |

`clip_grad_norm_` with its defaults, LR schedulers other than
`ReduceLROnPlateau`, and moving batches to the device never wait.

### Large eager models and Python's garbage collector

An eager step makes Python objects for every operation it records, and they
live until the recording is sent. With a large model, that makes Python's
garbage collector run full collections every few steps, and each one walks
every object in your program (PyTorch alone has a few hundred thousand). For
an eager GPT step at batch 8 that was about a third of the client's time. If
your eager steps are slow, freeze what exists once the model and optimizer
are built:

```python
import gc

model = Model().to(dev)
opt = torch.optim.AdamW(model.parameters())
gc.collect()
gc.freeze()  # later collections skip everything that exists now
```

reFLOP does not do this for you: it changes how your whole program collects
garbage, and an object that exists at the freeze is never freed by the
collector, even if it later becomes unreachable through a reference cycle.
Captured steps (`reflop.capture`) record nothing after the first calls and do
not need it.

## Sessions

The first `reflop.device()` call opens a session: a worker process on the
server that holds your tensors. `reflop.close()` ends it and frees its GPU
memory; the client also closes its sessions when your Python process exits.
If the connection drops instead (network loss, a killed process), the server
keeps the session for a while (`[session] ttl`, 30 minutes by default). When
the drop came while the client was waiting for nothing, for example a Wi-Fi
change during a long CPU phase, your next operation reconnects to the same
session and carries on; your tensors are still there. When requests were in
flight, they raise `reflop.SessionLostError`, and so does every later request
of that session: your program has not seen what those requests did. If the
network is still down when the client tries to reconnect, that operation raises
`reflop.SessionLostError` too, and the next one tries again. With checkpoints,
`reflop.recover()` after such a drop ends the session that waits on the server,
keeping its checkpoint, and continues from that checkpoint in a new one. The client
pings the server every 30 seconds, also after a reconnect, so idle NAT and SSH
timeouts do not close the connection. The server also drops a connection that takes no data
for 30 seconds while it is sending: a process stopped (Ctrl-Z, a debugger)
in the middle of a large download loses that request, as on a network loss. A kept session whose client is gone gives up its GPU
memory as soon as a new session needs it.

A process forked while a session is open (`os.fork()`, or `multiprocessing`
and `DataLoader` workers with the `fork` start method, the Linux default)
does not share the parent's session. In the child, the parent's session and
its tensors raise `ReflopError`, and `reflop.device()` opens a new session
of the child's own, with its own worker on the server. The parent's session
is not affected by anything the child does. `DataLoader` workers that only
load and prepare CPU data need nothing; send the batches to the device in
the main process. To use reFLOP in worker processes, start them with the
`spawn` method, as you would with CUDA.

## Your usage

`reflop usage` shows the compute you have used on a server: device time (how
long the server's devices ran your executes, per device), estimated FLOPs,
executes, sessions and session time, peak memory of your largest execute and
traffic. `reflop --server <name> status` prints a one-line summary.

```
$ reflop usage
compute used by 'alice' on lab since 2026-11-10 21:54
device time:  31m01s (cuda:0 30m58s, cpu 3.1s)
session time: 12h24m (devices busy 4% of it)
executes:     265447, 7.0 ms average
est. FLOPs:   5050.9 TFLOP (2.7 TFLOP/s while running)
...
```

`reflop usage --json` and `reflop.usage()` return the same numbers as data.
You see only your own totals (counted per identity name, so all keys paired
under one name add up). This needs reflopd 0.1.4 or newer.

## Errors

| Exception | Meaning |
|---|---|
| `reflop.UnsupportedOperatorError` | an operation has no form the server accepts; the message names it |
| `reflop.OutOfMemoryError` | the GPU is full (other people use it too), or one graph needs more memory than the GPU has. It is also a `torch.OutOfMemoryError`, so code that catches that to shrink the batch works as is. Your session still works |
| `reflop.SessionLostError` | the worker ended (the Owner killed it, a rail was hit, or it crashed), or the connection dropped while requests were in flight (see [Sessions](#sessions)). State on the server is gone, unless you use checkpoints: then `reflop.recover()` continues from the last one (see [Saving state](#saving-state)) |
| `reflop.ReflopRemoteError` | the server rejected a request; the message names the validation stage and the operator |

Requests are sent without waiting for the answer, so an error can surface a few
lines after the operation that caused it, at the next value you read
(`.item()`, `.cpu()`, `.tolist()`, `.numpy()`, `if t:`, `reflop.fetch`) or at
`reflop.synchronize()`, `reflop.save` or `reflop.load`. The message then says
which request failed ("running a graph failed: ..."). Like
`torch.cuda.synchronize()`, `reflop.synchronize()` first waits for every
request still running, so nothing is in flight once it returns or raises.

- The read that raises returns nothing, even when the value it asked for does
  not depend on the failed request. The server answers in order, so by the
  time a value arrives every earlier failure is known; a value is never
  handed back while one is pending.
- The failed request committed nothing: tensors it would have stored or
  replaced keep their values from before it. The exception is a tensor it
  was updating in place, such as a weight or an optimizer state in
  `opt.step()`: to save GPU memory the server writes the new value into the
  old one's memory when nothing else reads it (buffer donation), so a
  request that fails after that write leaves the tensor neither old nor
  new. The server then drops it and the error says how many tensors were
  lost; using one raises an error that says it is lost. Native PyTorch
  leaves such a tensor half-updated without telling you. The same goes for
  a large tensor the request replaces without reading it, such as the
  gradients a `reflop.capture` replay writes: the server lets go of the old
  value before the request runs, so a failure loses it (an eager step with
  `zero_grad(set_to_none=True)` would have dropped those gradients too). With
  checkpoints on, `reflop.recover()` takes the whole session back to the
  last checkpoint, lost tensors included (see
  [Going back while the session runs](#going-back-while-the-session-runs)).
  Otherwise load the tensors from a saved state (`reflop.load`, see
  [Saving state](#saving-state)) or create them again. After any other failed request (for
  example an out-of-memory error in the forward pass, which you recover from
  by shrinking the batch), the session works as usual.
- Each error is raised once. `print(t)` and `repr(t)` never raise (debuggers
  and tracebacks call them); they show `<unavailable: ...>` with the error,
  and the next read still raises it.
- `reflop.save` raises an earlier failure after writing the snapshot, which
  holds the values from before the failed request.
- `reflop.capture` replays follow the same rules: a replay that fails makes
  the next read of its outputs raise, never return the previous call's values.

In reFLOP 0.2.4 and earlier, a read right after a failed request could
return the tensor's old contents without an error, and the error surfaced one
read later.

An error in backward (an operation the server cannot run, a lost session, a
gradient hook that raises) is raised by `.backward()` or `torch.autograd.grad()`
when it returns. The gradients that the failed operation would have produced
raise the same error when you read them. Backward started from a tensor on your
machine, for example `loss = model(x).cpu().sum()`, returns, and the next read
in that session raises the error.

If the program ends before an error like that surfaces, reFLOP prints it to
stderr at exit ("an error was not reported before the program ended: ...").
It first waits up to 5 seconds for requests still running on the server.

Messages from the server are stripped of terminal control sequences before you
see them.

Values the server sends back are checked before you get them. Each one must
carry exactly the bytes its dtype and shape need, and have the dtype and
shape your program computed for it; a snapshot's or a recovered session's
list of tensors must match its names. Otherwise the read raises
`reflop.ReflopError` ("the server returned a float32[4] tensor where this
client expects bool[4]..."). A server in good order never fails these checks.
The message asks for a newer reflopd, because an Owner's daemon older than
your client can compute an operation's result type the way it did before a
fix.

## Datasets

Decode images, tokenize text, and resize on your machine. Upload the resulting
tensors once:

```python
# my_data.py
import torch, torchvision

def load():
    ds = torchvision.datasets.CIFAR10("data", train=True, download=True)
    images = torch.tensor(ds.data).permute(0, 3, 1, 2).contiguous()   # uint8, N×3×32×32
    labels = torch.tensor(ds.targets)
    return {"images": images, "labels": labels}
```

```sh
reflop data build --from my_data:load --out ./cifar_pack
reflop data push ./cifar_pack --name cifar10
reflop data ls
```

`build` accepts a function that returns a dict of full tensors (sample axis
first) or an iterable of samples (dicts, `(x, y)` pairs, or tensors), such as a
torchvision dataset. A push is resumable: run it again after an interruption
and only the missing 4 MiB chunks are sent. The server verifies every chunk and
the whole pack before the dataset becomes usable.

A push reads only `manifest.json` and the `shard-NNNNN.safetensors` files in the
pack's directory. It refuses a pack in which one of them is a symbolic link, or
whose manifest names another file. If you keep shards behind symbolic links,
copy or hard-link them into the pack.

```python
ds = reflop.dataset("cifar10")
mean = torch.tensor([125.3, 123.0, 113.9], device=dev).view(1, 3, 1, 1)
for batch in ds.loader(batch_size=128, shuffle=True, seed=0, epochs=10):
    x = (batch["images"].float() - mean) / 64.0
    loss = F.cross_entropy(model(x), batch["labels"])
```

Each step sends only the batch indices (8 bytes per sample, once per batch
whatever the number of tensors in the dataset). `ds.batch(indices)`
gathers specific rows. A shuffled epoch holds 8 bytes per sample of the whole
dataset on your machine; `loader` refuses to shuffle when that is more than a
quarter of its memory. Augmentation written as tensor operations (slicing for
crops, `flip`, arithmetic) runs on the server too.

### Uploading a batch every step

A step that uploads its batch runs at the speed of your link. reFLOP already
sends tensors as fast as plain ssh does, and keeps up with a 10 Gbit/s link
(on one machine it uploads at 12–15 Gbit/s in tensors of 4 MiB or more), so the only ways to win are to send
fewer bytes or to keep the server busy meanwhile. In the 0.6.0 live run (4 ms
round trip), captured steps with data on the server kept a median 57% of
native speed; uploading the batch every step, 2.8%. Push the dataset when you
can. When the data must be uploaded (generated each step, streamed, or too
large to push):

- **Send the smallest dtype and convert on the server.** Images as `uint8`,
  normalized after the upload, are 4× fewer bytes than `float32`. Token ids fit
  in `int32` (half of `int64`), and masks as `bool` are 1 byte per element:

  ```python
  x = images_uint8.to(dev).float().div_(255).sub_(mean).div_(std)
  y = labels.to(dev).long()
  ```

- **Upload the next batch before you read a value.** Uploads and the server's
  work run at the same time, so a loop that never reads takes about the longer
  of the two per step. A read in the middle (`loss.item()`) waits for the step
  to finish before the next upload starts, so the two add up, plus a round
  trip. Start the next batch's `.to(dev)` before the read:

  ```python
  x = next_batch().to(dev)
  for step in range(steps):
      loss = train_step(x)
      x = next_batch().to(dev)   # uploads while the server runs this step
      log(loss.item())
  ```

  Measured over a 100 Mbit/s link with a 5 ms round trip, with a 1 MiB batch
  and a step that takes 78 ms on the GPU (`benchmark/upload-overlap`, 0.9.8):

  | Loop | ms per step |
  |---|---:|
  | upload only | 85 |
  | upload and step, read every 20 steps | 89 |
  | read every step, then upload the next batch | 166 |
  | upload the next batch, then read | 91 |

  `reflop.fetch_async` (see [Reading a value without waiting](#reading-a-value-without-waiting))
  removes the wait altogether.

## reflop.capture

In eager mode your Python runs every step and every operation is recorded:
roughly 20–30 µs per operation on the client. For a training step whose graph
is the same every time, `reflop.capture` skips that:

```python
model = resnet18(num_classes=10).to(dev)
opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)

def train_step(x, y):
    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    opt.step()
    return loss

step = reflop.capture(train_step)
for x, y in data:
    loss = step(x, y)           # calls 1–2: eager and checked; then one request per call
    if i % 100 == 0:
        print(loss.item())
```

The first two calls run eagerly. If both produced the same graph with the same
constants, later calls send a single request that binds the new arguments, and
your Python function is not run. Rules (checked, not assumed):

- Tensor arguments, also inside lists, tuples and dicts (such as a dataset
  batch), must keep their shapes and dtypes; a change re-captures. The next two
  calls with the new shapes (a smaller last batch, say) run eagerly, and later
  ones replay again.
- So does a change in an argument's `requires_grad` or reFLOP device, in
  grad mode (`torch.no_grad()`, `torch.inference_mode()`) or in
  `torch.autocast("reflop")` and its dtype. `model.train()` and
  `model.eval()` are not checked: capture a separate step for each mode.
- Anything that changes every step must be a tensor. With a plain Adam or AdamW,
  the bias correction is a Python number that changes each step: pass
  `capturable=True` (or `fused=True`). A Python learning-rate schedule has the
  same problem: use a tensor learning rate, a one-element float32 reFLOP
  tensor (`torch.tensor(1e-3).to(dev)`), and set it in place
  (`lr.fill_(new)`). When this rule is broken,
  `reflop.CaptureError` explains it instead of silently freezing the value.
- The step must not read a tensor's value on your machine: no `.item()`,
  `.cpu()`, `print(t)` or `if t:` inside it. Your Python would depend on the
  value, and a replay does not run your Python. Return the tensor and read it
  after the call (as `loss.item()` above). A step that reads on two calls in a
  row raises `reflop.CaptureError`. Optimizers that read values every step,
  such as `LBFGS` and `ASGD` without `capturable=True`, cannot be captured.
  A read that decides a branch, as in Hugging Face models' mask code, is what
  [`reflop.gcapture`](#reflopgcapture-reads-and-changing-shapes) is for.
- A step can have up to the server's `max_nodes` operations (1,000,000 by
  default). A longer one runs eagerly and warns.
- The returned tensors are the same objects every call, with new contents (like
  CUDA graphs). Clone them if you need to keep a value. A returned argument, or
  a view of one, is the argument of that call.
- A step may write to its tensor arguments in place (`w.add_(1)`, or a
  `backward()` that fills `w.grad`). A replay writes the arguments you pass,
  so `step(a)` then `step(b)` changes `b`. A replay also needs the same
  arguments repeated as when it was recorded: a step recorded as `step(p, p)`
  runs `step(p, q)` eagerly.
- A view of a device tensor may be an argument (`step(X[i])`, a slice of a
  dataset on the server). Each call copies it into a tensor of its own, so
  the replay reads the view you pass. If the step writes to the view
  (`x.add_(1)`) or the view requires grad, the view's position is part of the
  graph: the step replays only for the same view, and runs other views
  eagerly and warns. To write a different row each call, pass the whole
  tensor and the index as a device tensor (`X[idx] += 1`).
- CPU tensor arguments may be moved inside the step (`x.to(dev)`, as above) or
  before the call (`step(x.to(dev), y.to(dev))`). Inside the step, each replay
  uploads the new argument.
- CPU work inside the step is not replayed. A step that changes a CPU argument
  in place before uploading it (`x.sub_(mean)` then `x.to(dev)`), or uploads a
  slice of one, stays eager: results are correct, but there is no speed-up.
  Normalize on the device after `.to(dev)`, or before calling the step.

When a step still runs eagerly after warm-up, `reflop.capture` warns once with
the reason. `step.replays` counts the calls that were replayed.

### CUDA graphs on the server

Since reflopd 0.6.0, a GPU worker may replay a captured step as a CUDA graph:
it records the kernels the step launches once, then launches them all at
once on each replay. That removes most of the server's cost per operation,
which sets the pace of steps made of many small operations (LSTM and GRU, and
small batches of most models). You do not change anything and cannot ask for
it; the worker decides for each step by measuring:

- After a few replays with the same Python numbers, it times five replays the
  usual way. If the GPU, not the server, set their pace (large convolutions,
  large batches), the step is left as it is.
- Otherwise it records the graph and times five graph replays, and keeps the
  graph only if it is at least 3 % faster. These first 15 or so calls are
  your own steps; no extra steps run. If the graph is dropped, those steps paid one
  recording (in the benchmark run, one 20-step repeat of GPT at batch 8 took
  11 ms per step instead of 3.5).
- The results are the same bit for bit, dropout's random numbers included.
  Every check on your inputs still runs before every replay: an index out of
  range is refused with the same error as without a graph. An operation whose
  check must read values on the GPU (such as `binary_cross_entropy`, which
  checks that its inputs are between 0 and 1, or a `reflop.gcapture` guard)
  splits the step: since 0.8.0 the parts between such operations are recorded
  as graphs, and the operations themselves run between them with their checks,
  on every replay.
- A graph keeps its own memory on the GPU (4–114 MiB per graph in the
  benchmark run), plus about 70 MiB for the worker's first graph. A session
  keeps at most four graphs, so a step that cycles through up to four shapes
  (a few image sizes, length buckets) keeps a graph for each. The worker
  records one only when that fits in half the GPU's free memory and in your
  device memory quota; past two graphs, the memory the others hold counts
  toward that quota too.
- If a Python number you pass changes, or a tensor the graph reads directly
  (such as a dataset) is freed, that call runs the usual way and the graph is
  dropped; it may be recorded again later.
- If recording fails, the step keeps the usual way for good; the step itself
  does not fail.
- The decision is made in each session from its own timings, so two sessions of
  the same model can differ when the graph is barely faster. In the 0.7.1
  latency study, captured attention at batch 32 settled at about 1.2 ms per step
  in some sessions and 1.8 ms in others, and the autoencoder's graph was kept in
  one session and judged not faster in another. Since 0.7.3 a replay copies its
  inputs and outputs in one launch each, and in the 0.7.3 study every session of
  both ran at the same speed (attention 0.95–1.09 ms per step).

In the 0.6.0 benchmark run (RTX 5070, data on the server), the server ran a
captured LSTM step in 3.9–5.0 ms instead of 9.7–10.5 ms, and GRU in 3.3–5.2 ms
instead of 10.5–11.1 ms; the Guest's step times followed. A step that takes
under about 0.5 ms gets faster on the server but gains little on your side:
below that, the request itself sets the step time. The Owner can turn graphs off
(`cuda_graphs`).

### When capture does not help

Capture removes the client's per-operation cost. It does not make uploads
faster. A step that uploads its batch every call is bound by the upload: in the
0.6.0 benchmark run, ResNet-18 at batch 128 took 143 ms per step both eagerly
and with capture, because the batch dominated. With the data already on the
server, the same step took 18 ms eagerly and 4.5 ms with capture. Keep the data on the
server: use a [dataset](#datasets), or upload the tensors once before the loop
and index them inside the step. A dataset batch costs 8 bytes per sample on
the wire; in the 0.6.0 benchmark run it took a CNN step from 142 ms to
2.3 ms.

`torch.compile` does not make a step faster. Under `reflop run` it works, but
the compiled function runs as the same code runs without it (see
[Unmodified CUDA scripts](#unmodified-cuda-scripts)). In a script that
imports reflop itself, outside `reflop run`, Dynamo cannot trace reFLOP
tensors. Use `reflop.capture` to record and replay a step.

### reflop.gcapture: reads and changing shapes

`reflop.capture` refuses a step whose Python reads a device value and branches
on it. Hugging Face decoders do this in their mask code, so they run eagerly.
It also records again each time the shapes switch, so batches of a few
lengths never replay. `reflop.gcapture` handles both. It needs a server that
lists the `guarded_capture` capability; an older one splits such a step as
`reflop.capture` does:

```python
step = reflop.gcapture(train_step)          # same use as reflop.capture
```

- It keeps a plan per signature (the shapes, dtypes and Python values of the
  arguments), up to `max_plans` (8 by default, least recently used dropped
  first). Each new signature runs eagerly twice before it replays.
- A small read (up to 4096 bytes, such as `if mask.all():` or `.item()` of a
  flag) becomes a guard when two recordings read the same value. On every
  replay the server checks that the value is still the same, next to the GPU,
  without a round trip. If it differs, the replay changes nothing and the call
  runs eagerly with the real value. You get the eager result either way.
- Only reads before the step's first write of a stored tensor (an optimizer
  step, a `.grad`), first random op and first op run on your machine are
  guarded. A value that changes every call (a loss, a count) cannot be
  guarded: such a step stays eager, and gcapture warns with the reason.
- Replays are sent without waiting for their guards, as with
  `reflop.capture`. Reading a result waits for its guards. When a guard
  fails, the calls sent after it run again, and the tensors they returned
  get the new values. Do not refill a CPU argument in place after the call
  returns: such a call cannot run again, and that raises `reflop.CaptureError`.
- A signature whose guards fail on more than half of its replays runs
  eagerly for a while, then tries again.
- Pad to a few fixed lengths: `pad_to_multiple_of` in the tokenizer or
  collator, with the padding masked out of the loss (`labels=-100`). Padding
  each batch to its own longest sequence gives too many shapes to replay;
  gcapture warns when its plans keep being replaced.
- Since 0.8.0 a guarded step can run as [CUDA graphs](#cuda-graphs-on-the-server)
  on the server, split at its guards. On a small test decoder (in-process
  worker, RTX 5070) a step took 1.9 ms with graphs instead of 4.7. Its other
  rules are those of `reflop.capture` above.

`step.replays`, `step.guard_failures` and `step.counts` say what it did. In
the measurements for ADR-124 (RTX 5070, in-process worker), Qwen2.5-0.5B LoRA
training with transformers unmodified took 359 ms per step under
`reflop.gcapture` and 1034 eagerly. On a small test decoder whose padding
came and went at random, 96 % of the steps replayed and the losses were the
same bits as eager.

## Testing your connection

How fast reFLOP is for you depends on your connection as much as on the GPU.
`reflop test` measures it for one kind of model in about 10 seconds:

```sh
reflop test --transformer      # or --mlp, --cnn, --resnet, --unet, --lstm, --gru, --gpt, --lora, --autoencoder, --padded
reflop test --unet --batch 128 # batch 8, 16, 32 (default), 64 or 128
reflop test --all              # every architecture, about 2 minutes (up to 5 on a slow connection)
```

It trains a small model of that kind on the server for a few seconds and
prints a score: the share of the speed the same model has when it trains
natively on the server's own GPU. 100% would be as fast as sitting at that
machine. It shows three ways of training:

- `reflop.capture` with the data on the server (a dataset): the score;
- the same, uploading each batch from your machine;
- eager, without `reflop.capture`.

`--padded` is the one model trained with
[`reflop.gcapture`](#reflopgcapture-reads-and-changing-shapes) instead: a GPT on
right-padded batches whose step reads on the host whether the batch has any
padding, as transformers models do. Its score includes checking that read
on every replay. An Owner's reflopd older than 0.8.1 has no native time for
it, so the test prints its times without a score.

Each score is rated great (70% or more), okay (30 to 70%) or slow (under 30%),
in green, yellow or red on a terminal. It also shows the round trip and upload
speed it measured, and a short tip where one way of training costs much more
than another. With the Guest on the Owner's own machine (a
0.3 ms round trip), a transformer at batch 32 kept 53% with capture and data on
the server. With reflopd 0.4.4, an LSTM kept 1.6%, slowed down by reFLOP's cost
per operation, not by the network; 0.4.5's fused LSTM and GRU cells, 0.6.0's
CUDA graphs and 0.6.1's one operation per layer cut that cost (see
[Measuring throughput](#measuring-throughput) and
[Recurrent layers](#recurrent-layers)).

The native time comes from the Owner's reflopd, which trains its own copy of
the same model on the GPU, so nothing runs on your machine's GPU (you need
none) and no code from your machine runs on the server. reflopd keeps each
native time and reuses it for every Guest, so usually only the first test of
an architecture on a GPU measures it. It measures only while no one else is
using the GPU; if someone is, the test still prints your numbers and says
that the native time is missing. A reflopd older than 0.4.2 gives no score.

## Measuring throughput

The [live suite](../benchmark/README.md) in `benchmark/` compares reFLOP with
native PyTorch on the same Owner GPU. From the Guest, `./benchmark/setup.sh`
and `./benchmark/run_full.sh b01 b02` time ten workloads on reFLOP (b01) and,
with the Owner's permission (`E2E_OWNER_SSH`), the same workloads natively on
the Owner (b02). `python -m live.report` then shows milliseconds per step, the
percentage of native speed kept, and the overhead reFLOP adds.

Compare resident and uploaded inputs separately. Resident cases reuse a batch
already on the device; uploaded cases include the Guest-to-Owner transfer each
step. Capture/eager speedup alone does not tell you how much native performance
you retain. Check correctness failures and missing cases before choosing a
workload. The suite records the round trip and network path with each run.

In the 0.6.0 run of 2 December 2026 (Owner RTX 5070, batch 128, data
resident, capture on, Guest on another machine), reFLOP kept this share of
native CUDA speed: UNet 93%, ResNet-18 89%, attention 88%, GPT 84%, CNN 77%,
autoencoder 64%, MLP 44%, LoRA 43%, LSTM 34% and GRU 21%. At batch 8 and 32,
where the server's cost per operation weighs more, the
[CUDA graphs](#cuda-graphs-on-the-server) of 0.6.0 count most: captured
attention kept 65–66% (0.4.5: 39%) and the CNN 61–65% (0.4.5: 41–44%).
LSTM and GRU still ran one timestep at a time in 0.6.0; a captured step took
2.7–6.1× less time than in 0.4.5 (LSTM at batch 128: 19.2 → 5.0 ms), from the
CUDA graphs together with 0.4.6's and 0.5.1's changes. 0.6.1 runs each layer
as one operation and cuts them further (see
[Recurrent layers](#recurrent-layers)). Steps under about 0.5 ms
(MLP, LoRA) are bound by the request rather than the GPU. Uploading inputs
every step was bound by the network (about 10 MiB/s, 4.0 ms round trip;
reFLOP moved data as fast as plain ssh over the same link) and kept 0.2–76%.
Matmul on the GPU reached the same TFLOP/s as native CUDA, and eight
processes at once reached 1.81× the throughput of one, sharing the GPU
evenly. Opening a session took 1.4 s. These are synthetic steady-state
measurements. The [report](../benchmark/report/2026-12-02-0.6.0/README.md)
has this run with its data.

A 0.7.0 run with the Guest on another network shows what a longer round trip
costs: 15.5 ms instead of 4.0 (the
[higher-latency report](../benchmark/report/2026-12-06-0.7.0-high-latency/README.md),
published on purpose next to the LAN runs). The suite waits for the server
once every 20 steps, so each step paid about 0.6 ms more than over the LAN.
That doubled the shortest steps (a captured MLP step took 1.1–1.2 ms instead of
0.5–0.6) and barely moved GPU-bound ones (GPT at batch 128: 23.4 ms instead of
23.0). A captured LSTM step at batch 128 took 3.1 ms and kept 56% of native
speed, from 0.6.1's one operation per layer. Anything that waits for the server
every step pays the whole round trip each time; to log a value every step, use
[`reflop.fetch_async`](#reading-a-value-without-waiting).

The [LLM fine-tuning study](../benchmark/llm-lora/README.md) does the same for
LoRA on Qwen2.5 (0.9.8, 25 December 2026; batch 2 × 512 tokens, loss read
every step, transformers unchanged, 1 Gbit/s link). With `reflop.gcapture`,
which keeps transformers' packed-sequence check as a guard on the server,
Qwen2.5-1.5B kept 99% of native speed at a 5 ms round trip and 74% at 100 ms,
and Qwen2.5-3B 100% and 85%; eager, 14–41%. Full fine-tuning of Qwen2.5-0.5B
at batch 2 needs 6.9 GB on reFLOP eager, 7.2 GB under gcapture and 7.0 GB
natively (GPU memory as `nvidia-smi` shows it): an update writes its tensor's
own memory when nothing else reads it (buffer donation, ADR-120), and memory a
step no longer needs, such as the previous step's gradients, is let go of
before the step runs (ADR-123).

### Round trip and where the time goes

Two studies in `benchmark/` run on one machine against a throwaway reflopd and
add the round trip with a delay proxy, so nothing but the round trip changes
between their points. The [per-latency study](../benchmark/per-latency/README.md)
times 11 models at 0 to 100 ms (0.9.8, 25 December 2026, 1 Gbit/s link); with
`reflop.capture`, batch 32 and the loss read every 20 steps:

| Model | 0 ms | 5 ms | 20 ms | 50 ms | 100 ms |
|---|---:|---:|---:|---:|---:|
| GPT | 96% | 93% | 81% | 65% | 50% |
| U-Net | 92% | 87% | 75% | 58% | 43% |
| ResNet-18 | 95% | 89% | 74% | 55% | 39% |
| Attention | 97% | 75% | 46% | 25% | 15% |
| CNN | 103% | 69% | 34% | 17% | 9% |
| LSTM | 45% | 37% | 26% | 15% | 10% |
| MLP | 158% | 56% | 19% | 8% | 4% |

Above 100%, the captured step ran faster than native PyTorch: the worker replays
it as a CUDA graph, which launches many small kernels faster than eager PyTorch
does.

![Share of native speed kept by round trip, per model, captured and eager, loss read every 20 steps](../benchmark/per-latency/graphs/retained_vs_rtt_read20.png)

Eager steps keep 12–45% even at 0 ms, and their curves are nearly flat: the
cost there is your own machine recording each operation, which the network
does not change. The [heatmaps](../benchmark/per-latency/graphs/retained_heatmaps.png)
show every model with the loss read every step, every 20 and every 100 steps.

The [overhead breakdown](../benchmark/overhead-breakdown/README.md) splits the
time a step takes beyond native PyTorch, at a 5 ms round trip, into the
network, reflopd (TLS, relay, sandbox), your client and the server's worker.
It times five setups that each add one layer (native PyTorch, the worker alone,
your client talking straight to the worker, through reflopd, through the
network), so the parts add up to the whole loss:

![Share of the time reFLOP adds to a step, by layer, at a 5 ms round trip](../benchmark/overhead-breakdown/graphs/loss_shares_read20.png)

Measured on reFLOP 0.9.8 (RTX 5070, batch 32, loss read every 20 steps):

- **Eager steps lose most of their time on your machine.** Recording each
  operation and PyTorch's own work around it are 81–99% of the loss for
  every model but the RNNs; a GPT step spent 7.1 ms in recording and 2.2 ms
  building its graph, against a native step of 5.1 ms. Use `reflop.capture`
  for steps that repeat.
- **Captured steps lose it to the network and the GPU.** Your machine's share
  falls to a few percent. For most models the round trip of each read is
  most of what is left; LSTM and GRU lose on slower kernels (see
  [Recurrent layers](#recurrent-layers)). The CNN's server share in the
  graph is a measuring artifact: its whole loss is the round trip.
- **The server's checks cost nothing on most captured steps.** The worker's
  validation, executor and decoding run while the GPU is still busy with
  the step's kernels, for every model in the study. Under 0.7.1 they cost 0.04–0.48 ms per captured step
  for MLP, CNN, LoRA and ResNet-18; the worker now checks requests about
  four times faster and copies a CUDA graph's inputs and outputs in one
  launch each (ADR-117).
- **Some captured steps beat native PyTorch on the server.** A step replayed as
  a [CUDA graph](#cuda-graphs-on-the-server) launches its kernels for less
  than eager PyTorch does (MLP, LoRA, the autoencoder).
- **reflopd, TLS and the sandbox add at most 0.02 ms per captured step and
  up to 0.10 ms per eager one**, mostly within the noise of the measurement.

## Unmodified CUDA scripts

```sh
reflop run python train.py --epochs 10
```

`reflop run` starts the command on the Guest. The shim exposes one logical
CUDA device, `cuda:0`, and the tensors it creates report `reflop:0`. CUDA
factories and transfers work on the main thread and on Python threads.
Use `torch.set_default_device("cuda")` to place factories without an explicit
device. Device selection and guards validate the ordinal. A call addressing
`cuda:1` raises a reFLOP error.

The shim handles device name, compute capability on a CUDA Owner,
`torch.cuda.init()`, synchronization, the CUDA seed aliases and autocast.
`torch.nn.DataParallel` can place a module and scatter inputs on the one
logical device. An explicit CPU call uses the Guest's PyTorch
implementation.

`torch.cuda.comm` and `torch.nn.parallel`'s `broadcast`, `scatter`,
`gather` and `replicate` work on the logical device as they do on one GPU:
a broadcast to the device returns the tensor itself, scatter returns
views, and gather makes a new tensor. As on a GPU, a CPU source is copied
to the device, and a gather to `"cpu"` returns a CPU tensor.

CUDA build queries describe the Owner's worker, which runs the CUDA work:
`torch.backends.cudnn.is_available()` and `version()`,
`torch.backends.cuda.is_flash_attention_available()`,
`torch.cuda.get_arch_list()`, `get_gencode_flags()`,
`torch.cuda.nccl.version()` and `torch.backends.cudnn.is_acceptable()`. On
a CPU Owner they report no cuDNN, no CUDA targets and no NCCL. An Owner
older than reFLOP 0.8.6 does not report its build, and the calls keep
PyTorch's answer for the Guest's own binary. `torch.version.cuda` always
describes the Guest's PyTorch build.

The legacy types `torch.cuda.FloatTensor`, `torch.cuda.LongTensor` and the
others construct tensors on the logical device, match reFLOP tensors of
their dtype in `isinstance()`, and work with `tensor.type()` and
`torch.set_default_tensor_type()`. `tensor.type()` without an argument
names the reflop device (`torch.reflop.FloatTensor`), as `tensor.device`
does. The legacy storage classes (`torch.cuda.FloatStorage`) raise
`ReflopError`.

`torch.profiler.profile` with CUDA activity (and
`torch.autograd.profiler.profile(use_device="cuda")`) works: your machine
records your CPU activity as usual, and the Owner's worker records its own
kernels while the profile records, with PyTorch's profiler. When a cycle
ends, their names, times and streams join the profile as CUDA events:
`key_averages().table()` shows their CUDA time, and `export_chrome_trace()`
writes them on a "reFLOP GPU 0" track. Each start and stop waits for the
work you sent before it: a start takes two round trips, a stop one. The
kernels' times are placed on your clock at the middle of the start
request, so they are off by up to half a round trip; their durations are
exact. A cycle returns at most 200,000 kernels and one message's worth (a
warning says how many are missing). A profile with default activities
records the Owner's kernels when the session is already open on an Owner
that supports it (reFLOP 0.9.0 or newer). `toggle_collection_dynamic()`
for CUDA activity raises `ReflopError`: the worker records each whole
cycle (use a schedule instead). Only the
session's own kernels are recorded, and nothing of the Owner's process but
their names. In the dict form of an activity, `{ProfilerActivity.CUDA:
[]}` (or an empty `ProfilerActivityConfig`) records no CUDA activity; on
its own it still records your CPU, since PyTorch needs one activity. Any
other type list records all of the worker's CUDA activity. `torch.cuda.profiler.start()`,
`stop()` and `profile()` do nothing: they control an external profiler
attached to the process, and none can attach to the Owner's GPU from your
machine. Naming CUDA activity (or `use_device="cuda"`) needs an Owner
running reFLOP 0.9.0 or newer.

`torch.cuda.nvtx` markers return what NVTX returns with no profiler
attached. A Guest cannot attach one to the Owner's GPU. The private
bindings `torch._C._cuda_getDevice`, `_cuda_getDeviceCount`,
`_cuda_setDevice`, `_cuda_exchangeDevice`, `_cuda_hasPrimaryContext`,
`_cuda_synchronize` and `torch.cuda._lazy_init()` act on the logical
device. `torch._C._cuda_clearCublasWorkspaces()` returns without doing
anything: the Owner's worker keeps no cached cuBLAS workspaces, so a clear
there would free nothing either. `torch.cuda.check_error()` and `torch.cuda.CudaError` work without
a local CUDA runtime; there the message names the code but not CUDA's
description of it. A process forked while a reFLOP session is open must not
use the parent's connection: as for a CUDA context inherited through fork,
CUDA calls in the child raise "Cannot re-initialize CUDA in forked
subprocess", and the parent's tensors raise `ReflopError` (see
[Sessions](#sessions)). Use the `spawn` start method, as with CUDA.

`torch.cuda.set_sync_debug_mode("warn")` or `("error")` reports each
operation that waits for the server where native PyTorch reports a GPU
synchronization: `.item()`, `bool()`, `.cpu()`, `.tolist()`, printing a
tensor, a copy to a CPU tensor, `torch.allclose()`, and operations whose
output size depends on the data (`nonzero`, boolean-mask indexing,
`masked_select`, `unique`). Uploads do not wait for the server in reFLOP,
so `.cuda()` from pageable memory is not reported. For a count of round
trips and where they come from, use `reflop.trace_syncs()` (see
[Round trips](#round-trips)).

`torch.load(path, map_location="cuda")` reads the checkpoint on the Guest
and uploads its dense tensors to `reflop:0`. This also applies to
`cuda:0`, a `torch.device`, a dictionary that maps a saved location to
CUDA, and a checkpoint saved on CUDA loaded without `map_location`.
Tensors that shared storage in the file still share it, a tensor saved
twice loads as one object, and parameters stay parameters. reFLOP
places tensors held in dictionaries, lists and tuples. If a CUDA tensor
is sparse, quantized or held inside another object, or a conjugate view
shares storage with other tensors, `torch.load` raises `ReflopError`
before it uploads anything. Load such a checkpoint with
`map_location="cpu"` and move the model with `model.cuda()`. A destination
of `cuda:1` raises `ReflopError`.

`DataLoader(..., pin_memory=True)` yields the same batches from pageable
Guest memory, and custom `pin_memory()` methods on batches still run. The
batches report `is_pinned()` as false, because page-locked memory needs a
local CUDA driver. An explicit `tensor.pin_memory()` outside a loader
raises `ReflopError`.

`torch.cuda.get_device_properties()` returns a read-only object with the Owner
GPU's name, compute capability, total memory, SM count, warp size, cache and
shared-memory sizes, clock rates and bus width. The object does not have the
GPU's UUID or PCI ids: reading them raises `ReflopError`, which is also an
`AttributeError`, so `hasattr()` and `getattr()` defaults work. An older Owner
reports only the name, capability and memory. (Your pairing does store the
card's UUID: the invite carries it, to bind the pairing to that card.) On a CPU
Owner the call raises `ReflopError`.

`torch.cuda.get_rng_state()` and `set_rng_state()` (and the `_all` forms
and `torch.accelerator.random.get_rng_state()`) read and set the state of
the Owner worker's generator, which draws your session's random numbers.
The state comes after every random op your program ran before the call, so
restoring it replays the same draws, as on a GPU: a CUDA Owner's state is
PyTorch's 16-byte CUDA state, a CPU Owner's is its CPU generator's. Each call
waits for the Owner, a round trip like `.item()`: read the state when you
save a checkpoint, not every step. `torch.cuda.initial_seed()` follows a
state you set. An Owner older than reFLOP 0.8.6 cannot read or set the state,
and these calls raise `ReflopError`.

`torch.cuda.reset_peak_memory_stats()` and the other allocator resets,
`torch.cuda.empty_cache()` and `torch.cuda.get_allocator_backend()` act on
your session's own worker. They do not wait for the Owner. The allocator
statistics (`memory_allocated()`, `max_memory_allocated()`,
`memory_stats()`, `memory_summary()` and the rest) raise `ReflopError`: an
exact value would make each call a round trip, which slows a loop that
logs memory every step about tenfold at 20 ms. `reflop.usage()` gives the
peak memory recorded for your identity. On an Owner older than reFLOP
0.8.6, the resets and `empty_cache()` do nothing and
`get_allocator_backend()` raises `ReflopError`.

`torch.cuda.set_per_process_memory_fraction()` and
`get_per_process_memory_fraction()` limit and report your worker's
allocator, and `torch.cuda.caching_allocator_enable()` and
`caching_allocator_disabled()` turn its caching off and on, as in a CUDA
process of your own. Both apply to the work sent after the call and do not
wait for the Owner. The fraction only limits your own worker; the Owner's
quotas still apply. A worker with caching off records no
[CUDA graphs on the server](#cuda-graphs-on-the-server) meanwhile, and a
`torch.cuda.graph()` capture there still works, where native CUDA fails.
After `reflop.recover()` or `reflop.resume()`, the new worker gets the
settings this process made again, without waiting; like the calls
themselves, a refusal shows up at your next synchronizing call. A new
process that resumes an earlier run starts from the defaults, so set them
again, before or after `reflop.resume()`, as your program's setup code
does anyway.
A fraction outside [0, 1] raises `RuntimeError` at once, as natively. They
need a CUDA device and an Owner running reFLOP 0.9.0
or newer.

Some calls show the whole GPU or keep it busy beyond your own work, so
they work only when the Owner allows them for you with `reflopd allow`.
Until then they raise `ReflopError` naming what to ask the Owner for, such
as `reflopd allow alice gpu-info`:

- `gpu-info`: `torch.cuda.mem_get_info()` and
  `torch.accelerator.get_memory_info()` (free and total memory of the whole
  GPU, after the work you sent; each call waits for the Owner, a round trip
  like `.item()`), and the NVML calls `torch.cuda.utilization()`,
  `memory_usage()`, `temperature()`, `power_draw()`, `clock_rate()` and
  `device_memory_used()`. You need no `nvidia-ml-py`. The first NVML call
  asks the Owner; after it the Owner sends a new reading about every
  second, and the calls return the latest one without waiting, so a value
  can be up to a second old. Memory comes in whole MiB and power in 10 mW
  steps (`nvidia-smi`'s resolution). A value the GPU does not report raises
  `RuntimeError`.
- `sleep`: `torch.cuda._sleep()` queues a kernel that spins for the given
  number of GPU cycles, without waiting.

- `tuning`: turning TunableOp on (`torch.cuda.tunable.enable()`, or
  `PYTORCH_TUNABLEOP_ENABLED=1`).

The Owner can take an allowance away at any time. The Owner then stops
sending samples, and the next call that asks the Owner raises
`ReflopError`; an NVML call can still return the last sample it has for up
to 3 seconds. An allowance given later reaches the sessions you open after
it.

TunableOp (`torch.cuda.tunable`) tunes the GEMMs your session runs on the
Owner's GPU, as on a GPU of your own, once the Owner allows `tuning`. Its
other settings (tuning limits, `record_untuned_enable()`, the numerical
check, `dynamic_dims_mask()`, the file name) work without the allowance;
they are kept in your process, apply to the work sent after the call, and
do not wait for the Owner. `PYTORCH_TUNABLEOP_*` variables in your
environment fix settings as in PyTorch. `get_results()`, `get_validators()`
and the defaults ask the Owner, a round trip like `.item()`. The validators
name the Owner's PyTorch, cuBLASLt and GPU. Results files are written on
your machine: when your program ends, as PyTorch does, if TunableOp found
results it had not read. Next to the results file reFLOP writes
`<file>.reflop-sig`, the Owner's signatures for each result, and
`read_file()` (and the read when TunableOp is first turned on) loads only
results the Owner's workers found for you, plus `Default` records. A
result from elsewhere, or one you edited, makes `read_file()` raise
`ReflopError` naming it; the first read skips such records with a warning
and TunableOp tunes those shapes again. A solution name is an algorithm
setting for the Owner's cuBLASLt, so the Owner does not take one from you.
The names in the file are the Owner's choice in turn: load it into PyTorch
on a GPU of your own only if you trust the Owner.
Keep the two files together. `tune_gemm_in_file()` works;
`mgpu_tune_gemm_in_file()` raises `ReflopError` (reFLOP has one logical
device). The dynamic dims mask applies to your whole process, not to the
thread that set it. After `reflop.recover()` or `reflop.resume()`, the new
worker gets your settings and the files read before, but not results
tuned since the last write. If the Owner takes `tuning` away, your worker
turns TunableOp off at once, and your GEMMs use PyTorch's default kernels
again; `is_enabled()` still reports your setting, and TunableOp is on
again if the Owner allows `tuning` again. A worker that takes over after
that (`reflop.recover()`, `reflop.resume()`) starts with TunableOp off,
with a warning, and `is_enabled()` then reports False: call `enable(True)`
once the Owner allows `tuning` again. With `PYTORCH_TUNABLEOP_ENABLED=1`,
`is_enabled()` keeps reporting True and TunableOp is on again at the next
recover or resume after the Owner allows `tuning`. Any other error while a
new worker turns TunableOp on is raised as usual. Writing the results file waits at most 5 seconds
for the Owner when your program ends. While TunableOp tunes, the Owner's memory
check counts the copies it makes for each matrix multiply (its rotating
buffer, or a copy of the result, and more with the numerical check), so a program
close to your quota may need less.

`torch._C._cuda_setCublasWorkspaceSize()`, its cuBLASLt counterpart, the
`reset` and `get` calls, and `torch.backends.cudnn.benchmark_limit` act on
your worker as in a CUDA process of your own, for the work sent after the
call. The workspace size counts toward the Owner's memory quota. These and
TunableOp need a CUDA device and an Owner running reFLOP 0.9.0 or newer.

PyTorch's memory history and snapshots show your own worker's CUDA
allocator, with no allowance: `torch.cuda.memory._record_memory_history()`,
`_snapshot()`, `_dump_snapshot()`, `memory_snapshot()`,
`torch.cuda.memory._set_memory_metadata()` and the `torch._C` calls behind
them. The pickle `_dump_snapshot()` writes opens in
[pytorch.org/memory_viz](https://pytorch.org/memory_viz) and
`torch.cuda._memory_viz`. Each snapshot asks the Owner, a round trip like
`.item()`. The frames are the Python frames of your program where it called
each op, as PyTorch records them with `stacks="python"`; your stacks and
metadata stay on your machine, and the Owner gets only a number for each.
There are no C++ frames, also with `stacks="all"`. Addresses are shifted by
an offset chosen per session, so they do not match any pointer, and streams
are numbered 0, 1, 2. Memory the Owner's worker uses for itself (the cuBLAS
workspace, server-side CUDA graphs) shows in the default pool. A tensor your
program dropped before its work was sent is freed after the last op that
reads it, so its free shows that op's line. While history is on, every op
records its stack (a few microseconds each on your side), and the Owner
keeps at most 1,000,000 entries. A snapshot must fit in one frame, the
Owner's `[limits] max_frame_bytes` (64 MiB by default) less 64 KiB, or it
raises `ReflopError`: record fewer entries (`max_entries`), keep fewer
tensors alive (each live block is part of the snapshot, also with history
off), or ask the Owner to raise the limit. Whatever the Owner's limit is,
the client reads at most 1,000,000 segments and blocks together.
`torch._C._cuda_attach_out_of_memory_observer()` callbacks run on your
machine when an out-of-memory error from the Owner's allocator reaches your
program, just before it is raised, which can be on a later line than the op
that failed. A callback that raises gets a warning, and your program still
gets the out-of-memory error. The free memory of the whole GPU, in those callbacks and in a
snapshot's `oom` entries, is 0 unless the Owner allows you `gpu-info`.

`torch.cuda.MemPool()` makes a pool in your worker's allocator, and the ops
a thread runs inside `torch.cuda.use_mem_pool(pool)` allocate from it, as
on a GPU of your own (the innermost block wins). `use_count()`,
`snapshot()`, `use_on_oom` and `no_split` work, and `torch._C._cuda_getAllocator()`
gives a token for the default allocator that `MemPool(allocator=...)`
accepts. Other allocators (`CUDAPluggableAllocator`,
`MemPool.from_py_allocator()`) raise `ReflopError`. A pool's cached memory
stays reserved for it until you drop the pool, as natively, and counts as
used memory on the Owner. Inside a `torch.cuda.graph()` capture, pools are
names only, as the capture's own pool is. After `reflop.recover()` or
`reflop.resume()`, the new worker gets your live pools (empty) and your
history settings again.

CUDA green contexts work on your worker's GPU, with no allowance:
`torch.cuda.green_contexts.GreenContext` (and `torch.cuda.GreenContext`),
with `num_sms`, `sm_partition` or a workqueue scope, `GreenContext.split()`,
`create()`, `Stream()`, `sm_count`, `sm_partition`,
`max_workqueue_concurrency()`, the deprecated `set_context()` and
`pop_context()`, `SMPartition.from_device()` and `split()`,
`is_localization_supported()` and `get_num_locality_domains()`. The ops you
run while a context's stream is current run on that context's SMs only: a
matmul on 8 of 48 SMs takes about six times as long. They still run in the
order your program submits them, as every stream's work does (see below), so
two contexts limit where kernels run but never make them overlap. Each
context, partition and split asks the Owner once, a round trip like
`.item()`. Ops on a context's stream cost a little more on your side (a
small MLP training step took 1.18 times as long on a loopback connection),
and the Owner's worker does not record them as a CUDA graph. The Owner's
CUDA driver and `cuda.bindings` decide what works, with PyTorch's own
errors: green contexts need CUDA 12.8, splits and workqueue settings 13.1,
locality domains 13.4. A context's memory stays on the GPU until your
session ends, even after you drop the context, so a session makes contexts
with at most 64 different settings (`ReflopError` beyond); contexts with the
same settings share one. Replays of a `torch.cuda.graph()` capture and of
`reflop.capture` or `reflop.gcapture` steps run on all SMs, even for ops
recorded on a context's stream. After `reflop.recover()` or
`reflop.resume()`, the new worker gets your live contexts again; one it
cannot make (a GPU with fewer SMs, an older driver) gives a
`RuntimeWarning`, and its streams' ops run on all SMs. These calls
need a CUDA device and an Owner running reFLOP 0.9.0 or newer.

The calls that take a native CUDA pointer or the allocator's internal pool
state (`torch._C._cuda_annotateMemory`, `_cuda_allocationTraceback`,
`_cuda_getCheckpointState`, `_cuda_setCheckpointPoolState`,
`_cuda_checkPoolLiveAllocations`) raise `ReflopError`: reFLOP tensors have
no native pointers. Use `torch.cuda.memory._annotate_tensor()` instead of
the first. These calls need a CUDA device and an Owner running reFLOP
0.9.0 or newer.

CUDA streams and events work: `torch.cuda.Stream()`, `torch.cuda.stream()`,
`current_stream()`, `set_stream()`, `wait_stream()`, `wait_event()`,
`record_stream()`, `torch.cuda.Event()` with `record()`, `query()`,
`synchronize()` and `elapsed_time()`, and the generic `torch.Stream` and
`torch.Event` with `device="cuda"`. Your session's worker runs all of its
work on one CUDA stream, in the order your program sent it. A program that
orders its streams with events or `wait_stream()` gets the same results as on
a GPU, but work on different streams does not overlap. `query()` and
`synchronize()` follow `torch.cuda.synchronize()`: they report the work as
done once the Owner has answered for it, which can be before the GPU has
finished it. Values you read are always complete, but a clock read on the
Guest after `synchronize()` does not measure GPU time; use timing events
for that. An event made with
`enable_timing=True` is recorded on the Owner's GPU: `record()` sends the work
queued before it (without waiting), and `elapsed_time()` asks the Owner for
the GPU time between two such events, a round trip like `.item()`. That time
includes any time the GPU waited for your requests to arrive. Inside a
`reflop.capture()` step, a timing event splits the step, so that step runs
eagerly. A session holds at most 65,536 timing events at once. Native stream
and event handles (`cuda_stream`, `ipc_handle()`, `ExternalStream`) raise
`ReflopError`. An Owner older than reFLOP 0.8.8 cannot record timing events:
`record()` on one raises `ReflopError`, and other streams and events work.

CUDA graphs work: `torch.cuda.CUDAGraph`, `torch.cuda.graph()`,
`torch.cuda.make_graphed_callables()`, `torch.accelerator.Graph`,
`graph_pool_handle()`, `is_current_stream_capturing()` and the graph
lifecycle hooks. A capture records the work and runs none of it; its end
sends the recorded work to the Owner as one graph. Each `replay()` runs it
once, a single request. As on a GPU, a replay reads the tensors the graph
reads as they are at that moment (copy new data into the static input
first), and writes the tensors the capture made and every tensor it changed
in place, such as parameters, gradients and optimizer state. Until the
first replay those tensors keep the values they had before the capture, and
tensors the capture made are zeros. Random ops draw new numbers at every
replay. A whole training step can be captured with a `capturable=True`
optimizer, as on a GPU.

Some things differ from a GPU. Reading a value on the host inside a capture
(`.item()`, `.cpu()`, printing), `torch.cuda.synchronize()`, a seed or RNG
state call, a timing event and a `reflop.capture()` step raise
`ReflopError`, where native CUDA raises "operation not permitted when stream
is capturing"; the capture then fails and changes nothing. One capture runs
at a time, and a graph cannot be replayed inside another capture. A CPU tensor
uploaded inside the capture becomes a constant of the graph. Work on every
stream goes into the graph, since all streams run in order on the worker.
A graph keeps the tensors it reads alive, and a shared pool never makes two
graphs share memory, so a replay never reads freed or reused memory, which
native CUDA leaves undefined. A graph holds at most the Owner's `max_nodes`
operations (1,000,000 by default). `debug_dump()` and `get_graph_data()`
describe the reFLOP graph that your Guest built, one node per operation, not
the CUDA kernels the Owner runs. Graph annotations behave as on a machine
without `cuda-bindings`: `torch.cuda.graph_annotations.is_available()` is
false and `mark_kernels()` records nothing. Raw CUDA graph handles raise
`ReflopError`. `register_generator_state()` takes a generator of the session
(`torch.Generator(device="cuda")`): every replay draws from it and advances
it, registered or not, as random ops on the default generator do.

`torch.compile` works with any backend, as a decorator, through
`torch.compiler.compile()` and through `nn.Module.compile()`. Dynamo traces
your function as it does on a GPU: guards, recompiles for new shapes,
`dynamic=True`, graph breaks and the error from `fullgraph=True` behave as
natively. A graph that holds tensors of the CUDA device then runs through
reFLOP one operation at a time, as the same code runs without
`torch.compile`, so its results are those of eager PyTorch. reFLOP sends no
compiled code to the Owner: Inductor, the default backend, cannot generate
code for the reflop device, and the Owner never runs code a Guest generated.
So such a graph takes as long per call as the uncompiled code, Inductor's
`mode` and `options` change nothing for it, and the first call spends extra
time tracing on the Guest. A function that uses only CPU tensors compiles with
the backend you chose, as on a machine without CUDA. Triton kernels are not
available. Dynamo reads the CUDA RNG state each time it compiles a function,
so `torch.compile` needs an Owner running reFLOP 0.8.6 or newer. A tensor
from another reFLOP session (`reflop.device(1)`) passed to a compiled
function raises `ReflopError`.

Unsupported calls such as CUDA allocator statistics and NCCL setup raise
`ReflopError`. Use `torch.cuda.synchronize()` to wait for queued
reFLOP work. For repeated steps, use
`reflop.capture()` or `reflop.gcapture()`.
See the [PyTorch compatibility limits](TORCH_COMPATIBILITY.md) for details.

The exit status is the command's own. If a signal kills the command, reFLOP
says so (`reflop: python was killed by SIGSEGV (signal 11)`) and exits with
128 + the signal number, as a shell would. A command that does not exist exits
with 127, and one that is not executable with 126, also as a shell would. See [Troubleshooting](#troubleshooting)
when a run crashes or hangs.

On macOS, `reflop run` sets `OMP_NUM_THREADS=1` for the command unless you set
the variable yourself, and says so when it starts. PyTorch on macOS ships its
own OpenMP runtime (`libomp`). A second one in the same process, from
scikit-learn, xgboost, LightGBM, faiss, conda or Homebrew, crashes or hangs the
program once both start their thread pools
([#7](https://github.com/reflopai/reflop/issues/7)). With one thread
neither does. Your math runs on the server, so only operators that fall back
to your CPU are slower. To keep more threads, set the variable yourself
(`OMP_NUM_THREADS=8 reflop run ...`). A program you start without `reflop run`
(`python train.py` with `import reflop`) gets no default; on macOS run it as
`OMP_NUM_THREADS=1 python train.py`.

The shim is a `sitecustomize` module that `reflop run` puts first on
`PYTHONPATH`. It runs the `sitecustomize` it hides first (your distribution's,
conda's or coverage's), so those keep working. Every Python the command starts
inherits it; one that does not have reflop installed (a tool with its own
interpreter) starts as usual and prints nothing, unless `REFLOP_DEBUG=1` asks
why the shim is missing there.

## Placement

```python
with reflop.placement("remote"):     # never fall back to the client: unsupported ops raise
    ...
with reflop.placement("local"):      # operations on reflop tensors run here and return CPU tensors
    ...
with reflop.placement("remote-cpu"): # new tensors go to the server's CPU (see below)
    ...
```

The default, `"auto"`, runs operations on reFLOP tensors remotely. An operation
the server cannot run falls back to your CPU, with a one-time warning naming the
operation. An operation that mixes large local tensors with small reFLOP tensors
may run locally when a cost model (your CPU speed, the server's speed, bandwidth,
round-trip time) says that is faster. `reflop init` measures your CPU speed and
the round-trip time and writes them to `.reflop.toml` in the current directory;
programs started from that directory use them for the pairing it measured, and
assume a LAN and a mid-range CPU otherwise (and always on Python 3.10, which
cannot read the file). Run it again when your network changes. Values that
are not positive numbers are ignored, and so is a `.reflop.toml` that is a
symbolic link or larger than 64 KiB. `reflop init` does not write through a
link: it asks you to remove it.

Wherever an operation runs, writes behave as in PyTorch:

- An in-place operation or an `out=` argument on a reFLOP tensor
  (`x.add_(1)`, `torch.add(a, b, out=x)`) updates that tensor and returns it.
  Run locally, the operation computes on your CPU and the result is sent back
  into `x`.
  A result that cannot be cast to `x`'s type raises, as in PyTorch
  (`x += 1.5` on an integer tensor).
- A view of a reFLOP tensor (`x[2:4]`, `x.view(...)`, `x.t()`) stays a view of
  it, also under `"local"`, so writing through the view updates `x`, and
  reading the view fetches only the viewed part. Operations on the view return
  CPU tensors under `"local"` as usual.
- Training under `"local"` (forward, backward, optimizer step) gives the same
  parameters as plain PyTorch.

Backward follows the placement of the code that calls `.backward()` or
`torch.autograd.grad()`, although PyTorch runs it on a thread of its own: under
`"local"` it stays on your machine, and under `"remote"` it never falls back.
If two threads run backward at the same moment with different placements, the
one that started last applies to both.

In reFLOP 0.2.5 and earlier, an operation that ran locally and wrote to a reFLOP
tensor changed a fetched copy, and the tensor silently kept its old value.
That happened under `"local"` for every in-place operation (including the
optimizer step, so training there never updated its parameters), and under `"auto"` when the cost
model ran it locally, for example `x.scatter_add_(0, index, src)` with a small
`x` and a large client `index`.

## The server CPU

The server's CPU is a device too, useful for tensor work that does not suit a
GPU or when the GPU is busy:

```python
gpu = reflop.device(0)
cpu = reflop.device(1, kind="cpu")    # a second session on the server's CPU
a = torch.randn(4096, 4096).to(cpu)
b = (a @ a).to(gpu)                    # moving between sessions goes through your machine
```

`t.device` is the session's device (`reflop:0`, `reflop:1`), so
`torch.zeros(..., device=t.device)`, `torch.arange(n, device=idx.device)`,
`t.to(other.device)`, `t.to(other)` and `model.to(cpu)` follow the session.
(PyTorch's autograd internally sees a single device.) Moves between sessions are differentiable. An
operation mixing tensors from two sessions raises an error asking you to move
one. The exception is a 0-dim tensor, which joins the session of the other
tensors as a 0-dim CPU tensor joins a CUDA operation (this costs a round trip),
so `torch.nn.utils.clip_grad_norm_` works on a model in any session. A 0-dim
tensor that needs a gradient, or that the operation writes to, is not moved,
and the operation raises.

Threads can share a session: it runs their operations one at a time, in the
order they reach it.

Opening a new session explicitly makes it the default for calls such as
`reflop.load(name)`. A CPU session opened automatically by
`placement("remote-cpu")` leaves that default in place.
With multiple paired Owners, placement uses the CPU of the reFLOP device you
target. If that Owner offers no CPU device, the operation raises an error.

## Saving state

### On your machine

```python
reflop.fetch(model.state_dict(), "ckpt.safetensors")    # download and save locally
state = reflop.fetch(model.state_dict())                 # or just download
```

Files are always safetensors. reFLOP tensors refuse to be pickled, so
`torch.save` on them raises; fetch them first. Loading works as usual: load on
the CPU, then `.to(dev)`.

A safetensors file holds one flat dict of tensors, so a file takes a
`state_dict()` like a model's. For a nested one, such as an optimizer's,
fetch without a path: the tensors inside its dicts and lists come back as
CPU tensors, and `torch.save` can write the result.

```python
torch.save(reflop.fetch(opt.state_dict()), "opt.pt")    # nested: fetch, then torch.save
```

### On the server

Snapshots keep tensors on the Owner's machine, so nothing is downloaded:

```python
reflop.save("run1", model.state_dict())        # a dict of reflop tensors; nested dicts are fine
model.load_state_dict(reflop.load("run1"))     # later, also from a new process
reflop.snapshots()                             # [{"name", "bytes", "created"}]
reflop.delete_snapshot("run1")
```

Only tensors are stored. Keep step counts and other Python values on your
machine. A save replaces an older snapshot of the same name only once the new
one is fully written. Snapshots count against your storage quota, if the Owner
set one. Saves to disk are limited to about one full state of your device
(its memory size) every 5 minutes, two at once, together with checkpoints;
a save past that fails with `ERROR_QUOTA` and says how long to wait. A
state of more than twice your device's memory never fits: that save fails
without a wait, and must be made smaller or split into several snapshots. This
needs reflopd 0.2.0 or newer.

### Automatic checkpoints

If the Owner has turned checkpoints on (`reflopd checkpoints on`), the server
can save your whole session at a step boundary: every server tensor and the
server's random number generator state. This needs reflopd 0.2.0 or newer.

```python
dev = reflop.device(checkpoint=True)                    # the Owner's interval
dev = reflop.device(checkpoint=True, checkpoint_interval=1800)   # or longer, in seconds
```

The interval defaults to the Owner's. reflopd 0.4.0 or newer keeps
checkpoints in its RAM between disk writes: the interval is then 1 minute
unless the Owner set another, never under 30 seconds, and the newest one
reaches the Owner's disk every 10 minutes by default, when your worker ends,
and when reflopd stops. Older servers write each one to disk, at most every
5 minutes.
Turning checkpoints on prints which applies. You can make the interval
longer, never shorter: a shorter one raises `ReflopError` and names the
Owner's interval. Checkpoints are taken at `reflop.step_boundary()` and
after each call of a `reflop.capture` step. They run in the background on the
server and did not slow training measurably in our tests.

> [!WARNING]
> **During a checkpoint, the GPU memory for your session's state doubles.**
> Turning checkpoints on prints this in yellow. A tensor that your next steps
> change keeps its old version until the checkpoint has copied it, so for a
> moment parameters, optimizer state and buffers can need twice their
> memory. Leave that much GPU memory free when you pick a batch size. If it
> is not free, the checkpoint that goes to the Owner's disk is copied while
> your work waits (about 1.2 s for 8 GiB; reflop tells you once), and the
> ones in between are skipped. Older servers skip them all.

When the worker is lost, the next request raises `reflop.SessionLostError`.
`reflop.recover()` then opens a new session from the last checkpoint, in the
same process:

```python
dev = reflop.device(checkpoint=True)
model, opt = build_model(dev), build_optimizer()
reflop.checkpoint_state({"model": model, "optimizer": opt, "loader": loader})
step = 0
while step < total_steps:
    try:
        train_step(next(loader))
        step += 1
        reflop.checkpoint_tag({"step": step})   # saved with the next checkpoint
        reflop.step_boundary()
    except reflop.SessionLostError:
        step = reflop.recover()["step"]          # everything as at that checkpoint
```

After `recover()`:

- every tensor that existed at the checkpoint has its value from then, and
  your model and optimizer objects keep working;
- tensors created after the checkpoint raise `SessionLostError` when used;
  create them again;
- the server's RNG is back where it was, so dropout repeats exactly;
- the objects given to `reflop.checkpoint_state()` are back as they were at
  that checkpoint (see below), and so are the CPU random number generators
  of your process: `torch`'s, Python's `random` and numpy's global one;
- `reflop.recover()` returns the `checkpoint_tag` value of that checkpoint,
  and raises `ReflopError` if there is none.

#### State on your machine

Some training state never reaches the server: a plain Adam or AdamW counts
its steps on your machine, a data loader knows which batch comes next, a
learning-rate scheduler counts epochs. If `recover()` rewinds the server but
not these, training goes on with state from two different moments, and
nothing reports it (for Adam, the bias correction no longer matches the
restored moments). Give such objects to `reflop.checkpoint_state()`:

```python
reflop.checkpoint_state({"model": model, "optimizer": opt, "scheduler": sched, "loader": loader})
reflop.checkpoint_state(rng=False)     # leave the CPU RNGs alone on recover()
```

Each object needs `state_dict()` and `load_state_dict()`. At every
checkpoint, reFLOP copies their `state_dict()`s on your machine. reFLOP
tensors in them are not copied: the server's checkpoint already holds
them. `recover()` loads the copy that belongs to the checkpoint the server
came back to. PyTorch's `DataLoader` cannot report its position; torchdata's
`StatefulDataLoader` can, or wrap your loader in a small object with both
methods. A new call replaces the objects given before.

The copies stay in your process; nothing goes to the Owner. reFLOP keeps one
for each checkpoint the server might come back to (about the Owner's disk
interval, 10 minutes by default), because the server can return to an older
checkpoint than its newest one if it had to drop one from its RAM. If
`recover()` lands on a checkpoint whose copy this process no longer has, it
raises `ReflopError` rather than mixing state; the server's side is then
already recovered. reFLOP tensors in these objects stay alive until their
copies are dropped. Keep large state on the server: local tensors in these
objects are copied at every checkpoint, and reFLOP warns once if a copy passes 256 MiB.

A session the Owner ended on purpose (`reflopd kill`, revoke, unpair) cannot
be recovered: that deletes its checkpoint. Closing the session yourself does
too.

#### Input you can read only once

The steps after the checkpoint have to run again, so `loader` must be able to
go back to an earlier batch. A stream (a socket, a queue, a sensor) cannot.
Keep its recent batches on your machine:

```python
import collections
import time

class ReplayStream:
    """A stream that can go back to a recent batch."""

    def __init__(self, stream, keep_s=15 * 60):
        self.stream, self.keep_s = iter(stream), keep_s
        self.log = collections.deque()    # the kept batches
        self.first = self.pos = 0         # numbers of the batch in log[0] and of the next one
        self.cuts = collections.deque()   # (time, pos) at each checkpoint

    def __iter__(self):
        return self

    def __next__(self):
        if self.pos == self.first + len(self.log):
            self.log.append(next(self.stream))
        batch = self.log[self.pos - self.first]
        self.pos += 1
        return batch

    def state_dict(self):                 # reFLOP calls this at each checkpoint
        now = time.monotonic()
        self.cuts.append((now, self.pos))
        while len(self.cuts) > 1 and now - self.cuts[1][0] > self.keep_s:
            self.cuts.popleft()
        while self.first < self.cuts[0][1]:   # no recovery goes back this far
            self.log.popleft()
            self.first += 1
        return {"pos": self.pos}          # the batches stay out of the checkpoint's copy

    def load_state_dict(self, state):
        if not self.first <= state["pos"] <= self.first + len(self.log):
            raise RuntimeError(f"batch {state['pos']} is no longer kept")
        self.pos = state["pos"]
        while self.cuts and self.cuts[-1][1] > self.pos:   # those steps run again
            self.cuts.pop()

loader = ReplayStream(stream)
reflop.checkpoint_state({"model": model, "optimizer": opt, "loader": loader})
```

The loop above works unchanged: after `recover()`, `next(loader)` returns the
kept batches first and then reads the stream again.
The call replaces the objects named before, so name all of them again, such as a
scheduler.

- `keep_s` must cover the Owner's disk interval plus two checkpoint intervals:
  12 minutes with the defaults. If the server comes back to an older checkpoint,
  because newer ones were skipped, `recover()` raises the `RuntimeError` above
  instead of leaving batches out.
- The batches stay in your machine's RAM and are dropped only at a checkpoint. If
  the Owner turns checkpoints off during the run, they pile up. 128 images of 3x224x224 are 19 MB as
  `uint8` and 77 MB as `float32`, so at 10 steps per second 15 minutes take
  173 GB or 694 GB. This is for small batches or slow streams.
- Do not change a batch in place; the kept one would change too.
- It works in the same process only. A new process (`reflop.resume()`, below)
  starts with an empty log and raises the same error.
- The stream must not depend on what your program computes. An environment that
  answers your model's actions is not taken back to the checkpoint.
- If the stream draws random numbers in your process, give it its own generator.
  `recover()` takes `torch`'s, Python's and numpy's global ones back, but the kept
  batches do not draw again, so your steps would get other numbers than before.

#### Going back while the session runs

`reflop.recover()` also works on a session that is still running. It ends
that session the way a crash would, keeping its checkpoint, and recovers
the checkpoint into a new one, with everything listed above. Use it when a
failed request lost tensors it was updating in place (see
[Errors](#errors)), or to go back to the last checkpoint for any other
reason, such as a loss that became NaN:

```python
while step < total_steps:
    try:
        train_step(next(loader))
        reflop.synchronize()              # a failed request's error is raised here, not later
    except reflop.ReflopRemoteError as e:
        if "are lost" not in str(e):
            raise
        tag = reflop.recover()            # the whole session, as at the last checkpoint
        step = tag["step"] if tag else 0  # None: that checkpoint came before the first tag
        continue
    step += 1
    reflop.checkpoint_tag({"step": step}) # saved with the next checkpoint
    reflop.step_boundary()
```

- Work done since the last saved checkpoint is undone on the server, so redo
  it. That is usually under one checkpoint interval, more if checkpoints
  were skipped.
  With `reflop.checkpoint_state()`, your loader and optimizer go back to the
  same point.
- If the Owner holds no checkpoint of the session (none was saved yet, or
  reflopd dropped the one in its RAM to free memory), or cannot write it to
  its disk, `recover()` raises `ReflopError` and the session keeps running
  as it was.
- While tensors lost by a failed request still exist in your program,
  checkpoints are skipped (reFLOP says so once). A checkpoint taken then would
  not have them, and `recover()` would go back to it. They resume once you
  recover, load the tensors or drop them. (reflopd remembers up to the
  session's handle limit of lost tensors, about 4 million by default; past
  that, a checkpoint can again leave some out.)
- It needs reflopd 0.8.4 or newer. An older one refuses, and the error
  says the Owner needs to update.

#### Continuing in a new process

`reflop.recover()` works inside the process that lost its worker. If the
process itself ends (it crashed, you pressed Ctrl-C, the machine went down),
`reflop.resume()` lets the next run of the program continue from the last
checkpoint. It needs reflopd 0.5.0 or newer.

```python
dev = reflop.device(checkpoint=True)
model, opt = build_model(dev), build_optimizer()          # as in every run
tag = reflop.resume("runs/exp1", {"model": model, "optimizer": opt, "loader": loader})
step = tag["step"] if tag else 0                           # None on the first run
while step < total_steps:
    train_step(next(loader))
    step += 1
    reflop.checkpoint_tag({"step": step})
    reflop.step_boundary()
```

On the first run the directory does not exist yet: `resume()` creates it,
turns on `reflop.checkpoint_state()` for the objects, and returns `None`.
From then on, each checkpoint's Guest-side copy is also written there (a
small JSON file names the server and the session; the copies are
safetensors files; nothing is pickled).

How the process ends decides what is kept:

- an uncaught exception, Ctrl-C, a kill or a crash keeps the last
  checkpoint on the Owner's machine for 24 hours, and the directory;
- a normal end deletes both, as closing a session always did.

Run the program again and `resume()` finds the directory. If the earlier
run's session is still waiting for its process on the server (after a
crash), it is ended without losing its checkpoint. The checkpoint is then
recovered into this run's session, the restored tensors are put back into
your model and optimizer by their `state_dict()` names, and their
Guest-side state, the CPU RNGs and the `checkpoint_tag` come back as in
`reflop.recover()`.

- Build the objects first, with the same names and shapes as before, and
  call `resume()` before creating other reFLOP tensors: those would be lost.
- Every value in their `state_dict()`s must be a dict, list, tuple, str,
  int, float, bool, None, bytes, tensor or numpy array; anything else is
  refused when you call `resume()`.
- `resume()` raises `ReflopError` instead of continuing inexactly: the
  directory belongs to another server, identity or device kind; the names
  differ; the run is still connected (stop it first); or there is no copy
  for the checkpoint the server came back to. If it fails after the server
  handed the checkpoint over, the checkpoint stays, so fix the cause and run
  again. Delete the directory to start a run over.

#### Moving a run to another Owner

A checkpoint stays on the Owner's machine it was taken on, and `resume()`
continues it only there: the directory names that server. To continue on
another Owner (the first one will pause for a while, or another GPU is
free), resume once on the first Owner, download the state, and load it on
the second like any saved model:

```python
# On Owner A, in a new process: get the checkpoint back, then download it.
dev = reflop.device(server="lab-0", checkpoint=True)
model, opt = build_model(dev), build_optimizer()
tag = reflop.resume("runs/exp1", {"model": model, "optimizer": opt, "loader": loader})
os.makedirs("move", exist_ok=True)
reflop.fetch(model.state_dict(), "move/model.safetensors")
torch.save({"optimizer": reflop.fetch(opt.state_dict()), "loader": loader.state_dict(),
            "tag": tag}, "move/rest.pt")

# On Owner B: build the objects, load the files, train on.
dev = reflop.device(server="lab-1", checkpoint=True)
model, opt = build_model(dev), build_optimizer()
model.load_state_dict({k: v.to(dev) for k, v in load_file("move/model.safetensors").items()})
rest = torch.load("move/rest.pt")
opt.load_state_dict(rest["optimizer"])
loader.load_state_dict(rest["loader"])
reflop.resume("runs/exp1-lab-1", {"model": model, "optimizer": opt, "loader": loader})
step = rest["tag"]["step"]
```

`load_file` is `safetensors.torch.load_file`. Give `resume()` on Owner B a
new directory: the old one names Owner A and is refused there. On Owner B
it is a first run, so it returns `None`; the step count comes from the tag
you saved. When the process on Owner A ends normally, it deletes the
checkpoint there and `runs/exp1`, as a normal end always does; the files
you wrote stay. To keep Owner A's checkpoint as a fallback until the run on
Owner B has started, stop the process on Owner A with Ctrl-C instead: that
keeps it for 24 hours.

- The model, the optimizer and your own objects arrive exactly as they were
  at the checkpoint. The server's RNG does not: Owner B's continues from
  its own seed (`reflop.seed()`), so dropout and random ops draw other
  numbers. Another GPU also rounds differently. The run on Owner B is a
  valid continuation, not a bit-for-bit copy of what Owner A would have
  computed.
- Owner A must be online to resume there. If it may go away without
  notice, write these files every few hundred steps as well, between two
  steps, with the step you are at in place of `tag` (`{"step": step}`);
  each write downloads the whole state.
- The download and upload go through your machine's link: 1 GB at 10 MB/s
  takes about 100 s each way.

If the Owner runs `reflopd pause --now`, your session is usually suspended
(a GPU session) or frozen (a CPU session) rather than ended: your program
waits until the Owner resumes, and nothing is lost.

reFLOP prints a line when the Owner pauses (`reflop: server paused: ...`),
suspends or resumes. If you connect while sharing is already paused, you get
the same notice as soon as you connect (reflopd 0.4.6 and later), and your
work starts when the Owner resumes.

While execution is paused, the server holds your requests until it resumes.
It holds up to 4096 of them per session (and a limit in bytes); a request
past that fails with "the Owner has paused execution and ... send this
request again after execution resumes". A normal training loop never gets
near it, because it soon waits on a result.

## Mixed precision

`torch.autocast("reflop", dtype=torch.bfloat16)` follows the same policy as CUDA
autocast: matmuls and convolutions in the lower precision, reductions, norms and
losses in float32. `GradScaler` works through its regular API.

## Attention

With reflop and reflopd 0.4.7 or later, `F.scaled_dot_product_attention` on
reFLOP tensors is sent to the server as one operation (one more for its
backward), and the server picks the kernel. Older daemons keep PyTorch's math
decomposition.
It applies when the call has no `attn_mask`, `dropout_p` is 0, and query,
key and value are 4-D (batch, heads, sequence, head dim) with the same batch
and heads and one floating dtype. With `enable_gqa=True` (grouped-query
attention, as transformers passes for Qwen2.5 and Llama 3), key and value may
have fewer heads; they are repeated to the query's heads first, as PyTorch
does. That needs torch 2.13 or later on the Guest; before it, GQA calls keep
the decomposition. Other calls, and calls under
`torch.nn.attention.sdpa_kernel(SDPBackend.MATH)`, run PyTorch's math
decomposition as before.

On a GPU the server runs PyTorch's fused kernels, flash attention for float16
and bfloat16 and memory-efficient attention for float32, as native PyTorch
does, when the head dims (of query and value) are multiples of 8 and at most
256; otherwise PyTorch's math. A GPU older than sm_80 (a T4, for example) has
no fused kernel for bfloat16, so bfloat16 runs on math there. On a server CPU
session it uses PyTorch's CPU flash attention kernel. Under `reflop run`,
`torch.backends.cuda.can_use_flash_attention(params)`,
`can_use_efficient_attention(params)` and `can_use_cudnn_attention(params)`
on reFLOP tensors say whether the Owner's worker runs that kernel for those
params: flash for float16 and bfloat16 where the GPU has it, efficient
otherwise, never cuDNN, and none for a call with a mask or dropout, which
reFLOP computes with separate ops (a causal `torch.nn.attention.bias` mask
counts as `is_causal` where `sdpa()` runs it so), none on a server CPU
session, and none when your identity may use several GPUs that run
different kernels. They answer on your machine, without a
round trip; `debug=True` gives the reason as a warning. Where both kernels
would be allowed natively, only the one reFLOP runs answers `True`. The Owner can turn the GPU kernels off
(`fused_attention`).

Eager calls always use the one operation. Inside `reflop.capture`, reFLOP
measures which graph replays faster on your session's device: after a step is
captured, it times a few replays with the one operation, records the step once
more with the decomposition, times a few of those, and keeps the faster one.
This happens during your own steps (no extra steps run), once per attention
shape in a session: the first captured steps of a new shape take about 10
more calls to settle, and the result is reused by every later capture with
the same shapes. The decomposition is kept only if it is at least 3 % faster.
To pin one graph, for runs that must repeat exactly, pass
`reflop.capture(step, attention="op")` (the one operation) or
`attention="decomp"`, or set `REFLOP_CAPTURE_ATTENTION` for every capture. In the 30 November measurements (RTX 5070) the 4-layer GPT
ran captured steps at batch 128 in 9.1 ms instead of 19.0 under bfloat16
autocast (native: 7.8 ms) and 24.2 ms instead of 26.9 in float32, and at
batch 32 in float32 it kept the decomposition, which was faster there
before the change above. Eager
steps took 11–26 % less time.

The server hands your query, key and value to the fused kernels without
copying them when their layout allows it, which is the usual
`x.view(B, L, H, E).transpose(1, 2)` of a projection; other layouts are
copied first. It also leaves out the copy behind the usual
`.transpose(1, 2).contiguous()` after attention, and when a step's forward
and backward attention are in the same request (a captured step, or an eager
step you do not read between forward and backward), the backward reuses the
forward's saved state as native PyTorch's autograd does, instead of running
the forward kernel again. On the server (RTX 5070, batch 32) that took
18–21 % off a captured attention step and 11–13 % off a 4-layer GPT step,
and the GPT step captured in float32 at batch 32 now keeps the one
operation.

Fused kernels round differently from the math path. A session opened with
`numerics={"deterministic": True}` uses the math path, which gives PyTorch's
math results exactly. Gradients of gradients (`create_graph=True`) work as
before.

## Recurrent layers

With reflopd 0.6.1 or newer, `nn.LSTM` and `nn.GRU` on reFLOP tensors send each
layer (each direction of a bidirectional layer) to the server as one operation, and one for its
backward, instead of a few operations per timestep. The server runs the
timesteps itself. This covers any number of layers, `bidirectional`,
`batch_first`, `bias=False`, unbatched input, a given initial state, dropout
between layers and autocast. Packed sequences (`pack_padded_sequence`),
`proj_size` and inputs whose dtype differs from the weights' run one
timestep at a time, as before. A unidirectional stack of 2 to 16 layers is
one operation for all its layers; inside `reflop.capture` the server then
runs the layers side by side, each a few timesteps behind the one below,
which took captured steps of a two-layer LSTM at batch 8 from 1.4 to 1.0 ms
and of a three-layer one with dropout from 2.1 to 1.2 ms (less at batch 128,
where the GPU is already busy). Its dropout masks are drawn on your client
exactly as PyTorch draws them. With a client and reflopd newer than 0.6.4, a
bidirectional layer is one operation for both directions, and inside
`reflop.capture` the server runs the two directions at the same time: a
captured step of a two-layer bidirectional LSTM at batch 8 took 1.5 ms
instead of 2.5 ms (4.6 ms instead of 5.0 at batch 128). The Owner can turn
all of this off (`rnn_sequence`).

In the 0.6.1 measurements (RTX 5070, the Guest on the same machine, the live
suite's two-layer LSTM and GRU over 64 steps), a captured training step took
1.0–2.5 ms instead of 3.3–5.3 ms in 0.6.0 at batch 8 to 128 (native cuDNN:
0.3–1.7 ms), and an eager LSTM step at batch 128 4.9 ms instead of 122. On a
server CPU session an eager LSTM step at batch 32 took 22 ms instead of 362.
A kept CUDA graph of a stack holds more GPU memory than one of single layers
(106–428 MiB against 38–172 MiB in these runs).

What is left of the gap to native is on the GPU, not in reFLOP's Python. In
the 0.9.8 [overhead breakdown](../benchmark/overhead-breakdown/README.md)
(batch 32, captured), the worker's kernels kept the GPU busy 1.35 ms per LSTM
step and 1.43 ms per GRU step against 0.59 and 0.33 ms for cuDNN, and 2.56 ms
against 1.19 ms for a bidirectional LSTM: cuDNN's fused RNN kernel cannot be
offered to Guests (ADR-051), so the server runs the fused cell kernel once per
timestep. That accounts for 70–81% of their captured loss; the worker's own
Python work runs while those kernels do and costs nothing.

The results round slightly differently from one timestep at a time (about
1e-7 relative in float32, from the order of the sums); they are the same
from run to run. Gradients of gradients (`create_graph=True`) work as
before.

## What works and what does not

Works, tested against local training: MLPs, CNNs (ResNet-18), transformers
with `scaled_dot_product_attention`, U-Nets (upsampling, concatenation, batch
norm), LSTMs and GRUs (including `batch_first`, multiple layers), in-place
operations and views, `out=` arguments, integer and boolean tensors, float16 and
bfloat16, AdamW, Adam, SGD with momentum, autograd, `torch.no_grad()` and
`torch.inference_mode()`, and Hugging Face `generate()` with its KV cache.

A `conj()` view of a complex reFLOP tensor holds conjugated values, and
`is_conj()`, `torch.is_conj()`, `resolve_conj()` and `view_as_real()`
behave as PyTorch's conjugate bit makes them: views of it report the bit,
copies and arithmetic do not, and `as_strided` on the `conj()` of a whole
tensor (or of a reshape of it) gives PyTorch's values. `as_strided` on the
`conj()` of a slice, stepped or transposed view (also under a second
`conj()`), on a view that changes the dtype (`.real`, `.imag`,
`view_as_real`), and `as_strided_` on any `conj()` view, raise
`UnsupportedOperatorError`: call `clone()` first (`resolve_conj()` keeps
the view when the `conj()` steps are even in number).

Does not work:

- `torch.compile` on reFLOP tensors outside `reflop run` (use `reflop.capture`)
- custom CUDA, Triton or C++ extension kernels, and `torch.library` custom ops
- operations whose output shape depends on data, beyond `nonzero`, boolean
  masks and `torch.unique` (`torch.unique` on fewer than 16384 elements or
  with `dim=` runs on your CPU in `"auto"` placement)
- sparse, nested or quantized tensors (not supported by policy:
  [issue #327](https://github.com/reflopai/reflop/issues/327))
- multi-GPU training, `torch.distributed`
- a generator of the device (`torch.Generator(device=dev)`) with the ops
  reFLOP runs on your CPU: `torch.randperm`, `cauchy_`, `log_normal_`,
  `geometric_`, `poisson`, `randint_like`, `random_()` without bounds and
  `random_(low, None)` on an int64 tensor raise `UnsupportedOperatorError`
  with one
- memory statistics from `torch.accelerator` (`memory_allocated`,
  `memory_stats`, `get_memory_info` and the `max_` variants) raise a
  `ReflopError`: the memory is on the Owner's server. `reflop.usage()` reports
  your peak. `torch.accelerator.empty_cache()` and the `reset_` functions do
  nothing, and `torch.accelerator.synchronize()` waits like
  `reflop.synchronize()`, so accelerate and `Trainer` start as usual.
  `torch.accelerator.random.get_rng_state(dev)` returns the state of the
  session's generator on the Owner
- a local CUDA backward in a process that uses reFLOP. Once reFLOP's device is
  registered, PyTorch treats it as the accelerator, and backward on a local CUDA
  tensor fails with `opt_ready_stream && opt_parent_stream INTERNAL ASSERT
  FAILED`. Train the local model in another process.
- on a machine without a GPU, a backward that runs before `import reflop`.
  PyTorch sets up its autograd threads at the first backward of the process,
  and a device registered later gets none, so backward on reFLOP tensors
  raises a `ReflopError` that says so. Import reflop before the first backward
  (any backward after the import works, before or after `reflop.device()`).
- an exception raised by a hook on a `grad_fn` (`y.grad_fn.register_hook`) or
  by a module backward hook (`register_full_backward_hook`,
  `register_full_backward_pre_hook`) during a reFLOP backward. It still ends the
  process inside PyTorch. Tensor hooks (`register_hook`,
  `register_post_accumulate_grad_hook`) raise as usual.

GPU results can differ from your CPU's in the last bits (TF32 is on for
convolutions by default, and some GPU kernels are not deterministic).

Where a CUDA kernel returns a different shape or dtype than the CPU's, a
GPU session gives the CPU's. `torch.aminmax` over the whole tensor with
`keepdim=True` keeps every dim as 1, and `torch._foreach_pow` with a float
base and integer exponents returns floats. Native CUDA PyTorch returns 0-d
results and integers in those two cases.

`model.to(dev)` keeps a parameter shared by two modules (tied embedding and
output weights) as one parameter, as on CUDA, and so does moving it back.
The parameters are new objects, so make the optimizer after the move.

`x.to(dev)` of a CPU tensor that is not contiguous (a transpose, a slice, a
channels_last tensor) gives a contiguous reFLOP tensor, as if you had called
`.contiguous()` first, and its `stride()` says so. Pass `memory_format=` to
`.to()` to keep a layout.

## Numerics

A session runs with the Owner's numerics unless you ask for others when
you open it:

```python
dev = reflop.device(numerics={"deterministic": True, "tf32_cudnn": False})
reflop.numerics(dev)
# {'tf32_matmul': False, 'tf32_cudnn': False, 'deterministic': True, 'cudnn_benchmark': False}
```

The four settings are `tf32_matmul` and `tf32_cudnn` (TF32 for matmuls and
for cuDNN convolutions and RNNs), `deterministic`
(`torch.use_deterministic_algorithms`) and `cudnn_benchmark`. Settings you
leave out keep the Owner's defaults. They are fixed for the session's
lifetime: opening an open device again with other numerics raises. To
compare a reFLOP run with a native one, run the native code with the same
settings; `reflop.numerics()` reports them. A server-CPU run also rounds
like a native one only with the same number of threads (PyTorch's default
on the Owner) and on the same CPU architecture. On the GPU, BatchNorm runs
on PyTorch's own CUDA kernel, where native PyTorch picks cuDNN's, and
LSTM and GRU run their steps on the server with matmuls that follow
`tf32_matmul` (see [Recurrent layers](#recurrent-layers)), where cuDNN's
RNNs follow `tf32_cudnn`. Compare with `torch.backends.cudnn.flags(enabled=False)`
around the native BatchNorm and recurrent layers.

Optimizers and `clip_grad_norm_`/`clip_grad_value_` pick PyTorch's foreach
implementation for reflop tensors, as native PyTorch does for CUDA
tensors: one operation for all parameters instead of one per parameter.
So the default `Adam` or `AdamW` on a GPU session gives the same parameters
bit for bit as on native CUDA. Native PyTorch on the CPU picks the
per-parameter loop instead, which rounds differently for NAdam, RAdam,
ASGD and `Adam(capturable=True)`. To compare a
server-CPU run with a native CPU one, pass `foreach=True` to the native
optimizer. Passing `foreach=False` on reFLOP still works, with one
operation per parameter.

With `deterministic` on a GPU session, `F.interpolate` (bilinear,
trilinear, bicubic), `F.pad(mode="replicate")` and
`F.max_pool3d(return_indices=True)` run the slower deterministic
decompositions that native PyTorch uses on CUDA, so their backward repeats.
PyTorch added the `F.max_pool3d` decomposition in 2.13; with an older
PyTorch on your machine it runs the fused kernel, as native PyTorch of that
version does.

An in-process session (`local=`) sets these switches for each of its
requests and puts yours back afterwards, so it does not change the
numerics of the rest of your program.

Under `reflop run`, an in-process CUDA session puts PyTorch's own `torch.cuda`
functions back while it answers a request. Another thread that calls
`torch.cuda` at that moment reaches your own GPU, not the session.
`torch.profiler` with CUDA activity needs a real `reflopd`.

An in-process session runs the server's checks on your own PyTorch. Those
checks follow the PyTorch that Owners run (2.15), so with a newer one on
your machine it refuses a few calls that native PyTorch accepts, as an
Owner would: on PyTorch 2.16, `torch.arange` with a complex dtype and
`huber_loss`'s backward with mixed float32 and float64 arguments (ADR-166).

## Troubleshooting

**The program crashed.** `reflop run` names the signal that killed it. Python
programs it starts get `PYTHONFAULTHANDLER=1` (unless you set the variable
yourself), so a crash in native code (torch, OpenMP, another C extension) also
prints the Python stack of every thread.

**macOS: the program crashes or hangs, or prints `OMP: Error #15`.** This is
usually two OpenMP runtimes in one process
([#7](https://github.com/reflopai/reflop/issues/7)). `reflop doctor` lists
the OpenMP runtimes your packages install and the ones torch loads, and names
the package each one came from. `reflop run` already sets `OMP_NUM_THREADS=1`;
if you set it to more, or run without `reflop run`, try
`OMP_NUM_THREADS=1`. If it still fails, add the output of
`DYLD_PRINT_LIBRARIES=1 python train.py 2>&1 | grep -i omp` to the issue.

**The program hangs.** Run it with `REFLOP_DEBUG=1`. reFLOP prints the
program's pid. `kill -USR1 <pid>` from another terminal, or `Ctrl-\` in this one,
prints the Python stack of every thread and lets the program go on. Without
`REFLOP_DEBUG`, SIGUSR1 is left to your program. Ctrl-C reaches the program,
which prints its traceback before reFLOP exits.

**Steps are much slower than the GPU should take.** Run the program with
`REFLOP_TRACE_SYNCS=1`. At exit it lists each place that waited for the
server and how to avoid the wait (see [Round trips](#round-trips)).

**`this reflop client (…) and the server do not work together`, `this reflop client (…) is too old for this
server`, or `server message has unknown fields`.** Usually the Owner's reflopd needs a newer client. Run
`reflop update` (or `pip install -U reflop`) and try again. If your client is already the latest release, the
reflopd is the older one: ask the Owner to run `reflopd update`.

Which of the three you see depends on the versions. reflopd 0.9.1 and newer refuse clients older than 0.8.6, and
such a client prints "is too old for this server". A client older than 0.8.6 against reflopd 0.8.6 to 0.9.0 prints
"server message has unknown fields" ([#356](https://github.com/reflopai/reflop/issues/356)). Clients since 0.9.5
print "do not work together", say how to update in their own words, and quote what the server said after that. Only
follow update steps that come before the quote.

**`the server did not finish the handshake within 60 s`.** Something accepted the connection and then did not
answer as reflopd does. Ask the Owner whether reflopd is running on that address. Over SSH the limit is 180 s, which
leaves time for a login your ssh `ProxyCommand` may ask for. If `reflop pair` ended this way, reflopd may have
registered your key already: a new invite then says that the key is still registered and what the Owner runs to
clear it.

**The connection fails.** Errors in SSH pipe mode end with what ssh said, for
example `(ssh: me@gpu: Permission denied (publickey).)`. That text comes
from ssh and from the server, so reFLOP strips control sequences from it and
keeps only the last few lines. `reflop doctor` checks the setup.

**`REFLOP_DEBUG=1`** works for every `reflop` command and for programs started
with `reflop run`:

- `reflop` commands print the full traceback instead of one line;
- each connection step goes to stderr: the ssh command or TLS address,
  handshake, authentication, session open, reconnects, and the reason a
  connection ended. These lines carry no keys, secrets or tensor data;
- `reflop run` prints the pid and enables the stack dump above.

`REFLOP_DEBUG=0` or an empty value turns it off.

## CLI reference

| Command | Purpose |
|---|---|
| `reflop pair <code> [--name lab]` | pair with a GPU |
| `reflop unpair [<name>] [--local]` | forget a pairing and give up its access |
| `reflop servers [default\|remove <name>]` | list and manage paired servers (`remove` is `unpair`) |
| `reflop status` | show which pairings are online and mark the default |
| `reflop rename <old> <new>` | change a pairing's local name |
| `reflop use <name>` | select the default pairing |
| `reflop --server <name> status` | show live device, limits, and usage details |
| `reflop usage [--json]` | compute you have used on the server |
| `reflop init` | measure round-trip time and local speed, write `.reflop.toml` for `"auto"` placement ([Placement](#placement)) |
| `reflop data build\|push\|ls\|rm` | datasets |
| `reflop run <command>` | run a command here with `cuda` mapped to reFLOP |
| `reflop verify` | compare small results with your CPU |
| `reflop test --<architecture>\|--all [--batch N] [--cpu]` | your training speed over this connection, as a share of native speed on the server ([Testing your connection](#testing-your-connection)) |
| `reflop doctor` | check torch, its OpenMP runtimes, the key, the config and the connection |
| `reflop key [--ssh] [--write-file]` | print or export the legacy machine key |
| `reflop key --ssh --new` | create and print a new public key for a GPU's SSH invite |
| `reflop update` | update the client to the newest signed release. In a uv project it upgrades `uv.lock` and syncs; elsewhere it installs the release's verified wheel, with uv when it is on PATH (activated venv or not), else with pip, and leaves your other packages (torch, numpy) as they are unless the new release needs newer ones. `--version` also takes a pre-release such as `v0.9.0-rc1`. A `uv tool` install keeps that wheel in `~/.local/share/reflop/wheels` |

`--server <name>` (or `REFLOP_SERVER`) selects a paired server for any command.
`REFLOP_DEBUG=1` adds tracebacks and a log of each connection step
([Troubleshooting](#troubleshooting)).

## Privacy

The client sends operator graphs, tensors, datasets you push, and protocol
metadata. It never sends environment variables, file paths, host names, or
source code. The server sees your data and models in plaintext: reFLOP protects
the Owner's machine from Guests, not Guests' data from the Owner. Do not train
on data you are not allowed to give to the Owner.
