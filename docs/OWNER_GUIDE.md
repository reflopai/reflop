# reFLOP Owner guide

You own the machine with the GPU. This guide covers installing `reflopd`,
inviting Guests, choosing how they connect, the controls you have while they
train, and what to check when something looks wrong.

- [Requirements](#requirements)
- [Install and first start](#install-and-first-start)
- [What `reflopd up` does](#what-reflopd-up-does)
- [Inviting Guests](#inviting-guests)
- [Network exposure](#network-exposure)
- [SSH pipe mode](#ssh-pipe-mode)
- [Level 1: the system install](#level-1-the-system-install)
- [Safety rails and quotas](#safety-rails-and-quotas)
- [Controls while Guests train](#controls-while-guests-train)
- [Guest checkpoints](#guest-checkpoints)
- [Monitoring and the audit log](#monitoring-and-the-audit-log)
- [Files and directories](#files-and-directories)
- [Configuration file](#configuration-file)
- [Updating](#updating)
- [Benchmarking the GPU](#benchmarking-the-gpu)
- [Troubleshooting](#troubleshooting)

## Requirements

| | |
|---|---|
| OS | Linux, x86_64 or aarch64, glibc ≥ 2.28 (Ubuntu 20.04+, Debian 11+, RHEL 8+, Fedora, Arch) |
| GPU | Optional. NVIDIA with driver ≥ 580 and a Turing or newer GPU uses PyTorch 2.15 + CUDA 13.2; driver ≥ 525 with a Maxwell to Hopper GPU uses PyTorch 2.14.1 + CUDA 12.6; anything else serves the CPU only |
| Kernel | Landlock (5.13+, enabled in the kernel's LSM list) and seccomp. Both are present on every mainstream distribution kernel and WSL2. From 6.12 (Landlock ABI 6) Landlock also scopes signals; on older kernels seccomp alone does, and `reflopd doctor` warns |
| CPU | Up to one core per Guest who trains at the same time: each session's worker does its work on one thread. A worker that keeps waiting for a busy GPU sleeps while it waits instead of keeping its core busy (ADR-119) |
| Disk | About 5 GB for the CUDA runtime, plus Guest datasets |
| Root | Not needed. `sudo` is used only for the optional Level 1 install |

WSL2 with an NVIDIA GPU works: reflopd detects `/dev/dxg` and the WSL driver
libraries. Containers work if the container gives the process its GPU device
nodes and allows both Landlock and seccomp (reflopd refuses Guests without
them); `reflopd doctor` reports which sandbox layers the container allows.

Hosts that run containers under gVisor, such as Modal and GKE Sandbox, give
weaker isolation. gVisor has no Landlock, and reflopd's seccomp check fails
there because `/proc/sys/kernel/seccomp/actions_avail` is missing, so
`reflopd up` refuses to serve. `--accept-weak-isolation` starts it anyway
(it waives only the layers the kernel lacks; `reflopd doctor` and
`reflopd status` then show the mode), but then workers can read and write
every file your account can, open
sockets and start processes (see the threat model). Use that only to test
reflopd, never to serve Guests. gVisor also shows no cgroup controllers,
so the memory and process rails fall back to polling and `RLIMIT_NPROC`,
and `/proc/meminfo` shows the host's memory, not the container's limit.
The host RAM floor therefore watches the host, and it cannot keep the
container from reaching its own memory limit, where the container can be
killed before the rail acts.

## Install and first start

```sh
curl -fsSL https://reflop.ai/install.sh | sh -s -- --server
reflopd up --listen 100.64.0.7:7460
```

Without `--listen`, reflopd binds to `127.0.0.1:7460` and only programs on this
machine can reach it.

## What `reflopd up` does

1. Detects the GPU, the driver, Landlock, seccomp, user namespaces and cgroup
   delegation, and picks a runtime: `cu132`, `cu126` or `cpu`.
2. Downloads that runtime (a standalone CPython and the PyTorch wheels) and
   checks every file against SHA-256 sums compiled into this reflopd build.
   Guests cannot trigger, choose or change this. The download resumes if
   interrupted.
3. Runs the self-test: one sandboxed worker per device, a matmul, a check of
   the result. A GPU whose memory is all in use by other programs is skipped
   with a note, and reflopd starts anyway as long as another device (usually
   the CPU) passed. reflopd checks that GPU every 30 seconds and serves it
   once its memory is free.
4. Installs and starts the `reflopd` systemd user service (`Delegate=yes`, so
   each worker gets its own cgroup for the memory and process rails). Without a
   systemd user manager, or with `--foreground`, it serves in the terminal.
5. On the first run, prints a one-time invite for `guest` or the invite command
   if you enabled multiple GPUs.

If reflopd should keep running after you log out:

```sh
loginctl enable-linger $USER
```

## Inviting Guests

```sh
reflopd invite --name alice              # valid 24 hours by default
reflopd invite --name alice --expires 2h
reflopd invite --name alice --address gpu.tailnet.example:7460
```

The code carries the address, the daemon's key fingerprint, the GPU UUID, and
a one-time secret. The address is `--address` (host:port, repeatable), else
`advertise` in `reflopd.toml`, else where reflopd listens. `invite` refuses an
address without a port or with an empty one, and makes no invite when there is no address. The Guest runs `reflop pair <code>` and registers the key for
that pairing. Existing host-wide and CPU-only pairings continue to work.

Treat the code like a password. Until it is used or expires, whoever runs
`reflop pair` with it first becomes that Guest. Send it over a private channel,
and make it short-lived (`--expires 1h`) if you can. If a Guest is told that
their code was already used, look at `reflopd users` and `reflopd audit --name
alice` to see whether somebody else paired with it. If so, `reflopd revoke
alice` and invite the Guest under another name. To use the name again, first run
`reflopd users delete alice`, which also deletes what is stored under it
(datasets, snapshots, quotas).

The code and every login tell the Guest the UUID of the GPU they are paired
with. It identifies the card, so a Guest can recognize it under another name or
address.

### Sharing multiple GPUs

```sh
reflopd gpu list
reflopd up --gpu 0 --gpu 2
reflopd invite --name alice --gpu 0
reflopd invite --name alice --gpu 2
reflopd quota set alice --gpu 2 --max-sessions 1
```

The repeatable `up --gpu` flag overrides `[devices].cuda` at startup. It
accepts physical indexes or full UUIDs. An index in either that matches no GPU
stops reflopd from starting. Restart the daemon to change the
selection. `invite` requires `--gpu` when several cards are enabled.
Use the same selector with `revoke`, `users delete`, and `unpair`. `quota set`
and `quota clear` need it only for a Guest paired with several GPUs. A full
UUID can target a pairing after its card is removed.

An invite works once. A failed attempt (wrong secret, tampered code) also
consumes it, so nobody can guess the secret of a code by trying. To see or
remove access:

```sh
reflopd users
reflopd revoke alice      # keys stop working, running sessions end now
reflopd users delete alice
```

A revoked identity stays in `reflopd users`, and its name cannot be invited
again. `reflopd users delete` removes a revoked identity for good: it deletes
the identity, its datasets and snapshots on disk, its quotas, its allowances and its usage
(it leaves `reflopd usage`), and frees the name. A new Guest invited with
that name starts from zero. The audit log keeps the deleted Guest's history
until it ages out (`reflopd audit --name alice`). It refuses an identity
that is still active; revoke it first.

A Guest you invited to several GPUs has one identity per GPU, all listed
under one name. `reflopd revoke`, `users delete` and `unpair` act on all of
them; add `--gpu <index>` for one GPU only. `reflopd kill` and `reflopd usage`
also cover every GPU.

reflopd shows the identity of a Guest paired with GPU 0 as `alice@gpu0`, and
takes that name wherever it takes one: `reflopd revoke alice@gpu0` is
`reflopd revoke alice --gpu 0`. The number is the GPU's physical index today,
as in `reflopd gpu list`. The pairing itself is bound to the card's UUID, so
it follows the card if indexes change (a card added or removed); a pairing
whose card is gone shows its UUID instead. `--gpu` takes `0` and `gpu0`
alike.

### Unpairing a Guest

`reflopd unpair alice` does both steps: it revokes `alice` and deletes her.
It asks first, because the datasets and snapshots go too (`--yes` skips the
question). The Guest's half is `reflop unpair` on their machine. Either of you
may go first. Once both have run, a new invite pairs that machine as if for
the first time.

If the Guest goes first, reflopd revokes her keys at once, and `reflopd users`
lists her as `unpaired by guest`. `reflopd status` and the daemon log print
the command that finishes it. If a Guest forgot this server without
telling it (offline, or an old client), their next `reflop pair` fails, and
the daemon log says `tried to pair with the key of "alice" again` and which
command to run.

## Network exposure

| Bind | Who can connect | When |
|---|---|---|
| `127.0.0.1:7460` (default) | programs on this machine | testing, SSH pipe mode |
| a Tailscale or WireGuard address | members of your tailnet | recommended |
| a LAN address | the local network | a lab |
| `0.0.0.0:7460` | everyone who can route to you | only behind a firewall you control |

Authentication is required on every bind. TLS 1.3 protects the traffic.

If pairing reports “connection refused,” check `reflopd status` and make sure
the daemon is listening on the address and port in the invite. If you use
UFW and it blocks the connection, allow inbound TCP on the daemon's port
(7460, unless you changed it with `--listen`). Run one of these on the Owner's
machine:

```sh
sudo ufw allow proto tcp from <guest-ip> to any port 7460   # one Guest
sudo ufw allow in on tailscale0 to any port 7460 proto tcp  # your tailnet
sudo ufw allow 7460/tcp                                     # every address
```

UFW keeps every rule you add. If you allowed every address before, remove that
rule too: `sudo ufw delete allow 7460/tcp`.
If you're using SSH pipe mode, Guests only need to reach the SSH port.
[Ubuntu's firewall guide](https://ubuntu.com/server/docs/how-to/security/firewalls/)

## SSH pipe mode

If `sshd` already runs and you would rather not open a port, Guests can reach
reflopd through SSH. SSH then works as a pipe that can only start
`reflopd serve --stdio`: no shell, no PTY, no port or agent forwarding.

1. The Guest creates a key for the GPU with `reflop key --ssh --new`. On a
   CPU-only Owner, they use `reflop key --ssh`.
2. You register it and add the restricted line to `~/.ssh/authorized_keys`:

   ```sh
   reflopd invite --name bob --gpu 0 --via ssh --key "ssh-ed25519 AAAA… bob@laptop" --ssh-target you@gpu-box
   ```

   The line it adds:

   ```
   restrict,command="/home/you/.local/bin/reflopd serve --stdio --identity 09ef… --run-dir /run/user/1000/reflop" ssh-ed25519 AAAA… reflop-identity=09ef…
   ```

   sshd runs the command without reflopd's environment, so the line names
   the directory where the daemon's sockets are (`--run-dir`). If the daemon
   later runs elsewhere, the command uses the directory sshd's session would
   pick. A reflopd path, `REFLOP_HOME` or run directory with spaces or shell
   characters is quoted in the forced command.

3. The Guest pairs with the code it prints.

The invite also carries this machine's sshd host keys
(`/etc/ssh/ssh_host_*_key.pub`). The Guest's ssh trusts those keys and no
others, whatever the Guest's own `known_hosts` or `ssh_config` say. If the
Guest reaches an sshd somewhere else (a container, a port forward to another
host), pass that sshd's public keys with `--ssh-host-keys '<glob>'`. If you
replace the host keys, Guests need a new invite.

An SSH invite holds no secret: only the key you registered can use it. It is
valid for 365 days, and `--expires` does not apply to it. It does tell the
Guest your account name and host (`--ssh-target`).

Inside the pipe, the client still authenticates with its key, and the key must
belong to the identity named in the forced command. `reflopd doctor` scans
`authorized_keys` and reports any reFLOP key missing `restrict` or the forced
command as critical. `reflopd revoke bob --gpu 0` removes the line.

The key works only over ssh: reflopd refuses it on its TLS address, so limits
you set in `sshd_config` or on the line (`from="…"`) hold. To let a Guest use
TLS instead, unpair them and send a TLS invite.

sshd gives the forced command the environment variables that its `AcceptEnv`
lets an ssh client set. The usual `AcceptEnv LANG LC_*` is harmless. With
`AcceptEnv *`, `LD_*`, `BASH_ENV` and the like, or `PermitUserEnvironment yes`,
a Guest could run programs as you before reflopd starts, outside the sandbox.
`reflopd invite --via ssh` and `reflopd doctor` ask the sshd of this machine and
warn about it. If Guests connect to another one, such as a container's, check
its `sshd_config` yourself.

reflopd limits a Guest's connections through the pipe like any other
(`max_connections_per_identity`). It cannot see `ssh -N` connections: they
authenticate the key but never start the forced command. Those cost sshd
processes, which only sshd can bound: `UnusedConnectionTimeout 5m` in
`sshd_config` (OpenSSH 9.2 and later) closes an authenticated connection that
opens no channel, and `MaxStartups` and `PerSourcePenalties` bound
handshakes. sshd cannot tell Guest keys apart from yours, so these settings
apply to every login to your account.

## Level 1: the system install

At Level 0, reflopd and its workers run as you. The sandbox makes an escape
unlikely, but if one happened, it would land in your account, next to your SSH
keys and browser profile. Level 1 moves everything into a dedicated account:

```sh
sudo reflopd install --system --listen 100.64.0.7:7460
sudo reflopd --system invite --name alice
sudo reflopd --system status
```

It creates the system user `reflop` (no login shell, home `/var/lib/reflop`),
installs the binary to `/usr/local/lib/reflop/reflopd`, writes a hardened unit
(`ProtectSystem=strict`, `ProtectHome=yes`, `PrivateTmp`, an empty capability
set, `RestrictAddressFamilies`, `SystemCallFilter`, `DevicePolicy=closed` with
only the NVIDIA nodes allowed, `Delegate=yes`), installs the runtime as `reflop`,
and starts the service. Recommended whenever reflopd is reachable from outside
your own machines.

SSH pipe mode at Level 1 needs a shell for the `reflop` user, because sshd runs
forced commands through the user's shell: `sudo usermod -s /bin/sh reflop`. The
`restrict` line still prevents interactive use.

With a shell, any key in the account's `~/.ssh/authorized_keys` can log in, and
the service can write that file. Keep the keys where only root can write:

```
# /etc/ssh/sshd_config
Match User reflop
    AuthorizedKeysFile /etc/ssh/reflop_authorized_keys
```

Check the file and make sshd read it, before you invite anyone:

```sh
sudo sshd -t && sudo systemctl reload ssh     # the unit is called sshd on Fedora and Arch
```

`sudo reflopd --system invite --via ssh` prints the line; answer no to its
question and add the line to that file as root. `reflopd revoke` still ends the
Guest's access, but the line stays until you remove it. If you leave the keys in
the account's own file, `sudo reflopd --system doctor` warns about every key
there that reflopd did not add.

Up to 0.6.3, the line `sudo reflopd --system invite --via ssh` wrote could not
reach the daemon: it lacked `REFLOP_SYSTEM=1`, so the Guest got "reflopd is
not running". Invite those Guests again (ADR-092).

`sudo reflopd --system` refuses every command but `install` and `uninstall`
when the `reflop` user does not exist, rather than running them as root.

`install` uses an account named `reflop` that is already there only if it is a
system account with the home `/var/lib/reflop`.

Remove it with `sudo reflopd uninstall --system` (add `--purge` to delete data
and the user). An account that `install` did not create, or that a version
before 0.9.5 did, is kept; the command prints how to delete it.

## Safety rails and quotas

Rails keep the machine alive. They are always on, and normal training should
never hit them:

| Rail | Default | Effect |
|---|---|---|
| Disk free floor | max(10%, 20 GiB) of the filesystem holding reFLOP's state, and of the one holding workers' scratch | dataset uploads and snapshots that would cross it are refused, partial uploads removed. While the scratch filesystem is under it (space, or free inodes under the same percentage), a session whose worker holds more than 1 GiB or 100,000 files in its scratch directory is ended (audit `rail_hit`, rail `disk`) and its scratch removed; checked twice a second. Its newest RAM checkpoint reaches the disk only if the disk is above the floor once that scratch is gone |
| Host RAM floor | 4 GiB stays available to you | workers share a cgroup memory limit that tracks it, and each worker also gets its own limit: what it uses plus 7/8 of what is still free, updated twice a second. A worker that keeps growing reaches its own limit first, so the kernel kills that worker, not another Guest's larger one. Without a delegated cgroup, the largest worker is killed when available memory drops below the floor |
| Worker processes/threads | 4096 | `pids.max` per worker (or `RLIMIT_NPROC`) |
| Protocol limits | 64 MiB frames, 1M nodes per graph, 16 dims, 2^40 elements per tensor | malformed or absurd requests are rejected before any work, including an execute whose returned values would not fit in one frame |
| Physical feasibility | estimated peak memory ≤ the GPU's total memory | graphs that cannot fit are rejected without allocating; the estimate includes the workspaces CUDA's math libraries take (ADR-113) |

```sh
reflopd rails show
reflopd rails set --ram 8GiB --disk 50GiB --disk-percent 15
reflopd rails set --ram 2GiB --force     # below a default: needs --force
```

`rails set` changes only the rails you pass and keeps the rest, including
values set in `reflopd.toml`. Only a value that is below the default and lower
than the current value needs `--force`. No value turns a rail off. The minimums are 1% and 1 GiB of disk, 512 MiB of
RAM and 64 processes, and reflopd refuses to start with anything lower in
`reflopd.toml` or `settings.json`. Every protocol limit in `[limits]` has a
range, and 0 is outside all of them.

Connections: reflopd serves at most `max_connections` (256) at once, and one
Guest at most `max_connections_per_identity` (32) of them. A Python client
uses one per process that opens a session, so raise the second limit only
for a Guest that runs more processes than that:

```toml
[limits]
max_connections_per_identity = 64
```

Connections still in their handshake hold at most half of `max_connections`
(when they do, the oldest is closed for a new one), and 16 from one source,
where a source is an IPv4 address or an IPv6 /64. A
connection with no session and no event subscription is closed after 5
minutes without a request. The Python client pings every 30 seconds, so this
only closes connections that send nothing.

Quotas are about fairness, and there are none by default: Guests and you agree
on usage among yourselves. When the GPU is full, the Guest whose allocation fails
gets an `OUT_OF_MEMORY` error and their session keeps working. Sessions whose
client disconnected without closing are kept for `[session] ttl`, so a Guest
whose connection dropped while idle reconnects to the same session, but the
oldest of them on that GPU is ended (audit event `session_evicted`) when a new
session cannot start or an allocation fails for lack of memory while running.
reflopd first checks with nvidia-smi that the GPU really is nearly full. An
allocation refused by a session's own memory fraction or quota, on a GPU with
memory to spare, never ends another session. One Guest's failures end at most
one detached session every 30 seconds. A graph rejected because it needs more
memory than the whole GPU never ends another session either. If you need limits:

```sh
reflopd quota set alice --device-memory 6GiB --max-sessions 1   # memory: for one graph, see below
reflopd quota set alice --execute-wall-ms 60000      # longer executes kill the worker
reflopd quota set alice --storage 50GiB --upload-bandwidth 20MiB
reflopd quota set alice --storage unlimited          # remove one quota
reflopd quota show
reflopd quota clear alice                            # remove all of them
```

`--device-memory` limits one graph, not what a Guest holds. reflopd refuses a
graph whose estimated peak is over it. Tensors the Guest keeps on the GPU
between graphs (a model's weights, uploads, results) are not added up against
it, so it does not reserve the rest of the card for others. To bound what a
Guest can hold, limit their sessions and use `reflopd status` and `reflopd
kill`.

Quotas reach running sessions too: a new device-memory or FLOP quota binds a
session's next graph as soon as reflopd has reloaded. `--max-sessions` counts
the sessions still starting, so several opens at once cannot pass it.

`--execute-wall-ms` counts an execute's GPU work too. The worker answers an
execute once its kernels are queued, so a CUDA session's worker times each
execute's GPU work itself (from its first kernel to its last) and ends the
session past the limit, as reflopd does for the time it sees.

`quota set` changes only the quotas you pass. What it stores in
`settings.json` replaces the whole `reflopd.toml` entry for that Guest, so it
starts from that entry. `quota clear` removes what `quota set` stored; a quota
in `reflopd.toml` stays, and the command says so.

A quota of 0 is rejected: an unset quota means no limit, so 0 would read as
"nothing" and act as "everything". `reflopd.toml` is held to the same upper
bounds as `quota set` (for example `execute_wall_ms` at most 2^40), and
`[session] ttl` and `[yield] interval` must be positive. To block a Guest, revoke them. The storage
quota counts uploads still in progress as well as stored datasets, and an
upload with no progress for 7 days is deleted.

`--upload-bandwidth` limits every byte the Guest sends, on all of their
connections together: tensors moved to the device, datasets, graphs and
requests. Training that uploads a batch every step runs no faster than the
batch size divided by this rate. In reFLOP 0.3.0 and earlier it limited
dataset uploads only.

Quotas belong to one pairing. Since 0.2.10 a Guest has a pairing per GPU,
shown in `reflopd users`, and `quota set alice` picks it:

- Paired with one GPU: that pairing, and the command says which GPU.
- Paired with several: the command lists them; choose one with `--gpu`.
- Paired before 0.2.10, or with an Owner without GPUs: the pairing named
  `alice`.

`quota set` refuses a name no pairing has. In reFLOP 0.2.10 to 0.3.0 it stored
the quota under that name anyway, so `reflopd quota set alice` without
`--gpu` limited nobody for a Guest paired since 0.2.10. `reflopd quota show` marks
such a quota with "limits nobody"; remove it with `reflopd quota clear alice`
and set it again.

### Allowing more to a Guest

A Guest's PyTorch program under `reflop run` sees only its own session.
A few PyTorch calls show the whole GPU or keep it busy beyond the Guest's
own work, so a Guest gets them only when you allow them for that Guest.
Nothing is allowed by default; the Guest's error says which allowance to
ask you for.

| Allowance | The Guest can | What it shows or uses |
|---|---|---|
| `gpu-info` | read whole-GPU free memory (`torch.cuda.mem_get_info()`) and the NVML telemetry: utilization, memory activity, temperature, power, SM clock, device memory used | your own and other Guests' use of the GPU: when it is busy, how much memory every process holds |
| `sleep` | run `torch.cuda._sleep()`, a kernel that spins for as many GPU cycles as it asks | GPU time, as any kernel does, but one call can keep the GPU busy for minutes; `reflopd kill` still ends it |
| `tuning` | turn on TunableOp (`torch.cuda.tunable.enable()`), which times several kernels for each new matrix-multiply shape and keeps the fastest | GPU time while it tunes, for as long as the Guest's tuning limits say (seconds per shape by default, much longer if the Guest raises them); the memory it uses counts toward your quotas |

```sh
reflopd allow alice gpu-info        # turn one on
reflopd allow alice                 # show what alice is allowed
reflopd disallow alice gpu-info     # take one back
reflopd disallow alice --all
```

Turn `gpu-info` on for a Guest you trust with what it shows, or on a GPU
nobody else uses (then it shows only your own use). For telemetry, reflopd
runs `nvidia-smi` for that GPU about once a second while an allowed Guest
follows it, whatever the number of Guests, and never more often. Allowances
belong to one pairing and `--gpu` picks it, as for quotas. They are kept in
`settings.json`. An `[allow]` entry in `reflopd.toml` works too, and
`settings.json` replaces it for that name. There the key is the pairing's
stored name, which carries the card's UUID as `reflopd gpu list` shows it:
`"alice@GPU-<uuid>" = ["gpu-info"]`. The `alice@gpu0` form, and plain `alice`
for a Guest paired since 0.2.10, match nothing there; `reflopd allow` finds the
stored name for you. A Guest gets an allowance in the sessions it opens after
you turn it on. `disallow` takes it away at once, also in running sessions,
once the running reflopd has reloaded: if the reload fails, the command says
so and the Guest keeps the allowances it had until you fix the error and run
the command again. `reflopd users delete` removes the Guest's allowances with
its quotas. `reflopd audit` shows each change (`allowances_changed`) and the
first use of an allowance in each session (`allowance_used`).

Going back to a reflopd older than 0.9.0: it does not know allowances and
refuses to start with them saved. Run `reflopd disallow <name> --all` for
each Guest, then delete the `"allow"` entry from `settings.json` and any
`[allow]` table from `reflopd.toml`.

Some related calls need no allowance, because they act only on the Guest's
own worker: `torch.cuda.set_per_process_memory_fraction()` (it can only
lower what that worker's allocator may reserve; quotas still apply),
`torch.cuda.caching_allocator_enable()` (a worker with caching off is
slower and records no [CUDA graphs](#cuda-graphs)), the cuBLAS and
cuBLASLt workspace sizes (the worker's memory check counts the size the
Guest sets toward your quotas), the cuDNN benchmark limit, TunableOp's
settings while it is off, and PyTorch's memory history, snapshots and
memory pools. A snapshot shows only that worker's allocator: addresses
shifted by an offset chosen per session, none of the worker's stacks or
your paths, and the whole GPU's free memory (in out-of-memory entries) only
for a Guest you allow `gpu-info`. The worker keeps at most 1,000,000
history entries and 1,024 pools per session, and a pool's cached memory
counts as used memory. CUDA green contexts need no allowance either: they
limit the Guest's own work to some of the GPU's SMs and never let it overlap
the Guest's other work. A Guest context with the `balanced` workqueue
scope shares hardware work queues with other balanced contexts on the GPU,
as it would natively. Each context takes about 5 MiB of GPU memory outside
PyTorch's allocator, which the CUDA driver keeps until the worker exits, so
a session makes contexts with at most 64 different settings.

With `tuning`, a Guest's TunableOp results file stays on the Guest's
machine. The worker signs each result it reports with a key reflopd derives
from its server key for that Guest, and loads only results it signed for
that Guest, plus records that name PyTorch's default kernel: a result names
a cuBLASLt algorithm setting, which a Guest must not choose. While
TunableOp tunes, the worker's memory check also counts the copies tuning
makes for each matrix multiply (its rotating buffer, up to about 2 GiB as
the Guest sets it, and copies of the result for the numerical check).
`reflopd disallow <guest> tuning` turns TunableOp off in that Guest's
running workers as soon as the running reflopd has reloaded.

## Controls while Guests train

```sh
reflopd pause            # new work waits; running work finishes
reflopd pause --now      # also frees the GPU now: GPU workers are suspended, CPU workers frozen
reflopd resume
reflopd kill alice       # end alice's sessions (or pass a session id, 8+ characters)
reflopd say "pausing in 10 minutes for a deadline run"
reflopd yield --auto     # pause Guests whenever a non-reFLOP process uses the GPU
reflopd yield --auto --suspend   # ... and suspend them too (off by default)
reflopd yield --off
reflopd yield            # show the setting
```

`reflopd kill` takes a Guest's name first: `reflopd kill cafe` ends the
sessions of the Guest named cafe, never sessions whose id starts with
"cafe". A session id needs at least the 8 characters `reflopd status`
prints.

Guests see pause, resume and your messages printed in their terminal. A Guest
that connects while you are paused or yielding is told so when it connects.
These events are informational only: nothing in them makes a Guest's client do
anything.

Pause and resume take effect in the order you give them, and auto-yield's
pauses and resumes join the same order: the last one wins. A `resume` given
while `pause --now` is still suspending workers waits for the suspend and
then resumes them; a `pause` given right after a `resume` leaves reFLOP
paused (ADR-091).

`reflopd pause --now` gives you the GPU back without ending sessions (ADR-030).
The NVIDIA driver moves each GPU worker's memory into host RAM, inside that
worker's own process, and `reflopd resume` moves it back. On an RTX 5070 this
took 1.4 s for 8 GiB and 0.7 s to resume. The Guest's program waits meanwhile
and continues as if nothing happened. reflopd kills a worker instead, as it
did before, when:

- suspending it would take host RAM below the RAM floor: it needs about as
  much free RAM as the GPU memory it uses (nvidia-smi shows that);
- a kernel is still running after 10 seconds;
- the driver is older than 550.

CPU sessions hold no GPU memory: `pause --now` freezes them (the kernel stops
every thread of the worker; it uses no CPU and keeps its memory) and `resume`
thaws them (ADR-061). `pause --now` prints how many sessions it suspended,
froze and killed, and why.
`reflopd status` marks suspended sessions. A killed session's last checkpoint
(see below) stays, so the Guest can recover from it.

Until `reflopd resume`, after `pause --now` (or auto-yield's suspend), the GPU
stays yours: a Guest that opens a new GPU session is told to wait for resume,
and uploads to GPU sessions wait in reflopd's queue like the rest. A plain
`reflopd pause` holds every session request but uploads.

Auto-yield pauses Guests but leaves their GPU memory allocated. With
`yield --auto --suspend` it also suspends them, so your own programs get that
memory. A Guest's worker that is still starting is reFLOP's, not yours: it
never triggers auto-yield. A worker that cannot be suspended then stays paused; it is not killed.

reFLOP has no minimum host RAM requirement. Only suspending needs free RAM,
and only as much as the GPU memory it moves.

## Guest checkpoints

Checkpoints are off by default. When you turn them on, a Guest can have its
session saved at a step boundary. The newest checkpoint of each session is
kept in this machine's RAM, taken at most once a minute by default, and
written to disk every 10 minutes by default, when the session's worker ends,
and when reflopd stops (ADR-061). A worker crash, the watchdog, a rail,
eviction, a `reflopd` restart or a `pause --now` that had to kill the worker
then costs the Guest at most one RAM interval of work.

> [!WARNING]
> **Checkpoints wear out SSDs and use extra GPU memory.**
>
> - Every checkpoint writes the Guest's whole state (parameters, optimizer
>   state, buffers) to the disk that holds `~/.local/share/reflop/snapshots/`.
>   A Guest whose state fills a 12 GiB GPU writes up to 72 GiB per hour at
>   the default 10-minute interval (1.7 TiB per day), and up to 144 GiB per
>   hour at the 5-minute minimum (3.4 TiB per day). Consumer SSDs are rated
>   for a few hundred TB written over their life. A 217M-parameter model
>   trained with AdamW has 3.3 GiB of state: 950 GiB per day at 5 minutes.
> - While a checkpoint is copied, the GPU memory for the Guest's state
>   doubles: a tensor that changes during the copy keeps its old version
>   until that version is copied. A checkpoint that does not fit in free GPU
>   memory never takes memory from another Guest: the one that goes to disk
>   is copied while that Guest's work waits (8 GiB took about 1.2 s), and the
>   others are skipped.
> - RAM checkpoints use host RAM: up to each Guest's state size, twice that
>   while the next one is written. All of them together use at most half of
>   the RAM workers may use (the RAM rail's budget), and they are dropped
>   first, before any worker is limited or killed, when you need the memory.
>   A Guest whose state does not fit gets disk checkpoints only.

```sh
reflopd checkpoints on                      # in RAM every minute, on disk every 10 minutes
reflopd checkpoints on --interval 30m       # to disk less often
reflopd checkpoints on --ram-interval 5m    # in RAM less often (at least 30s)
reflopd checkpoints on --ram=false          # disk only, once per --interval
reflopd checkpoints off
reflopd checkpoints                         # show the setting
```

Every time you turn them on, reflopd prints a red warning with the worst case
for your GPUs and interval:

```text
WARNING: checkpoints wear out SSDs and use extra GPU memory.
  Every 10m0s, each Guest session that uses checkpoints writes its whole state
  (parameters, optimizer state, buffers) to this machine's disk.
  If Guest state fills the GPU memory (12 GiB on NVIDIA GeForce RTX 5070), that is
  up to 72 GiB written per hour of use (1.7 TiB per day).
  Each GiB of Guest state writes 6 GiB per hour.
  While a checkpoint is copied, the GPU memory for the Guest's state doubles.
  Between disk writes, a checkpoint is taken every 1m0s and kept in RAM: up to the
  Guest's state size per session (twice that while a new one is written), at most half of the
  RAM workers may use, dropped first when the RAM rail needs the memory.
```

The disk interval cannot be shorter than 5 minutes and the RAM interval not
shorter than 30 seconds. No flag, setting or Guest request goes below that.
Guests use your interval (the RAM one, when RAM checkpoints are on) or a
longer one, and reflopd refuses a checkpoint that comes sooner.
`reflopd status` shows how many RAM checkpoints there are and their size.

Each session keeps one checkpoint, replaced atomically, in
`snapshots/<identity>/.checkpoints/`. Checkpoints count against the disk rail
and the identity's storage quota, as do snapshots and datasets, against one
quota. Snapshots and checkpoints written to disk also share a budget per
Guest of about one full state of the session's device every 5 minutes (two at
once), so `reflop.save` in a loop cannot wear your disk faster than
checkpoints can. A RAM checkpoint reflopd writes to disk so a session can be
recovered (when its worker ends) is charged to that budget but never
refused, so it can reach the disk before the interval: the rate is not a
hard limit on those. A Guest who closes the session, `reflopd
kill`, `revoke` and `unpair` delete the session's checkpoint: a session ended
on purpose can never be brought back. After any other end (a crash, a rail,
the session TTL, eviction, a restart) the checkpoint stays for 24 hours so the
Guest can recover from it.

Measured on an RTX 5070 with 3.3 GiB of Guest state, a checkpoint took about
3.4 seconds to reach the disk and did not slow training measurably; the extra
GPU memory was held for about 0.6 seconds ([fault_tolerance.md](fault_tolerance.md)).
RAM checkpoints every 30 seconds did not slow training either (1.9 GiB of
state), and reflopd wrote an 8 GiB RAM checkpoint to disk in 1.8 seconds.

## Monitoring and the audit log

```sh
reflopd status           # listen address, key, runtime, devices, sandbox, sessions
reflopd top -w           # live: executes, TFLOP, host and GPU memory per session
reflopd usage            # compute used per Guest (device time, FLOPs, traffic)
reflopd audit --name alice --since 2h
```

The audit log records connections, pairing, graph registrations (node count and
an operator histogram), executes (duration, FLOP estimate), transfers,
rejections with their validation stage, rail hits and kills. It never records
tensor contents. Logs are kept 30 days in `~/.local/share/reflop/audit/`.

The log is bounded. A record holds at most 16 KiB; longer texts in it are
cut. Each Guest's records come from a bucket that holds 2000 and refills at
200 a second, except session opens and ends, executes, disconnects,
checkpoints, and your own and the rails' records. While the disk is under
its free floor, only your own and the rails' records, kills, the watchdog's,
session ends and evictions, pairing and allowance changes, pause and resume,
and records with no Guest identity (before authentication) are written.
What is left out is
counted: an `audit_dropped` record (how many, of which events) once a
minute while it lasts. reflopd keeps the last 64 KiB of each worker's error
output and logs at most 200 of its lines every 10 seconds.

### Compute used per Guest

```sh
reflopd usage                # lifetime totals for every Guest
reflopd usage alice          # one Guest, with a per-device breakdown
reflopd usage --since 24h    # only the last day (from the audit log)
reflopd usage --json
```

```
compute used since 2026-11-10 21:54, live from reflopd
IDENTITY  DEVICE TIME  SHARE  BUSY  EST. TFLOP  EXECUTES  SESSIONS  SESSION TIME  UP       DOWN       LAST ACTIVE
alice     22m08s       85%    67%   3467.6      196579    12        33m02s        5.6 GiB  408.4 MiB  just now
bob       1m50s        7%     59%   307.9       13481     7         3m06s         339 MiB  998.0 KiB  20m00s ago
```

- **DEVICE TIME** is the main measure: how long the device ran the Guest's
  executes, measured by the worker (the reFLOP equivalent of GPU-hours). It is
  measured rather than estimated and charges memory-bound work fairly.
- **EST. TFLOP** is the server's static FLOP estimate; it undercounts work that
  is limited by memory bandwidth rather than arithmetic.
- **SESSION TIME** is how long the Guest's sessions held a worker and its device
  memory; **BUSY** is device time divided by session time.
- **UP/DOWN** is traffic between the Guest and the server.

Totals are kept per identity in `usage.json` in the state directory and
survive restarts. They follow the identity, not the name: `reflopd unpair` and
`reflopd users delete` take a Guest out of the list for good, and a new Guest
invited with the same name starts from zero. The first `reflopd` that has the
ledger starts it from what the audit log still holds. `--since` recomputes
from the audit log, so it only reaches back as far as the log's retention; it
too lists only Guests that still exist, while `reflopd audit` keeps showing a
deleted Guest's records. If `usage.json` cannot be read (a crash cut it
short), reflopd moves it to `usage.json.unreadable-<time>`, rebuilds the
totals from the audit log and logs where the copy went. If the audit log
cannot be read in full either, reflopd does not start and leaves `usage.json`
in place. The copies hold per-Guest totals, so reflopd deletes them after
`[audit] retention_days`, as it does the audit log. `reflopd usage alice` shows every GPU alice is
paired with, `reflopd usage alice@gpu0` one of them. In `--json`, identities
are keyed by their id and carry their stored `name`.

Guests see their own lifetime totals with `reflop usage` (and a summary in
`reflop --server <name> status`); they never see other Guests or their share.

## Files and directories

| Path (Level 0) | Contents |
|---|---|
| `~/.config/reflop/` | `server.key` (mode 0600) and `server.crt`, optional `reflopd.toml` |
| `~/.local/share/reflop/identities/` | paired identities and pending invites |
| `~/.local/share/reflop/store/<identity>/` | Guest datasets, content-addressed |
| `~/.local/share/reflop/snapshots/<identity>/` | Guest snapshots; checkpoints in `.checkpoints/` |
| `~/.local/share/reflop/runtime/` | pinned runtimes and the worker package, read-only |
| `~/.local/share/reflop/audit/` | audit log, one JSON-lines file per day |
| `~/.cache/reflop/scratch/` | per-session scratch, deleted when a session ends |
| `$XDG_RUNTIME_DIR/reflop/` | control socket and SSH bridge socket (owner-only; reflopd refuses one another user owns) |

Level 1 uses `/etc/reflop`, `/var/lib/reflop` and `/run/reflop`. Guests never
name a path; every location is chosen by reflopd.

## Configuration file

No configuration file is needed. To change defaults, create
`~/.config/reflop/reflopd.toml`; unknown keys are rejected.

```toml
listen = ["100.64.0.7:7460"]
advertise = ["gpu.tailnet.example:7460"]   # addresses written into invites

[rails]
disk_free_floor_percent = 10
disk_free_floor_bytes = "20GiB"
host_ram_floor_bytes = "4GiB"

[devices]
cuda = [0]        # physical GPU indices to expose (default: all)
cpu = true        # also expose the server CPU as a device

[ops]
disabled = ["aten._scaled_mm.default"]
capabilities = { fp8 = false }   # Tier 2 groups (linalg, complex, fp8, rnn_fused, ctc,
                                 # cdist_backward, fused_attention, cuda_graphs,
                                 # rnn_sequence) are on by default;
                                 # false turns one off. fused_attention: Guests' attention
                                 # on a GPU may run PyTorch's flash and efficient kernels,
                                 # on inputs the worker builds or checks (ADR-071,
                                 # ADR-122). cuda_graphs
                                 # (on by default): a GPU worker may replay a Guest's
                                 # captured step as a CUDA graph when that is faster,
                                 # for more GPU memory (see CUDA graphs below, ADR-076).
                                 # rnn_sequence (on by default, 0.6.1): a Guest's LSTM/GRU
                                 # layer is one operation the worker runs in a fixed loop
                                 # (ADR-077), and a stack of 2-16 layers is one operation
                                 # whose layers overlap inside CUDA graphs (ADR-078); off,
                                 # it is sent one timestep at a time, as in 0.6.0

[numerics]
tf32_matmul = false
tf32_cudnn = true

[session]
ttl = "30m"       # how long a disconnected session's state is kept; a kept
                  # session is evicted early when a new session needs its GPU memory

[checkpoints]          # also set by `reflopd checkpoints on|off`
enabled = false
interval = "10m"       # to disk; never below 5m
ram = true             # keep the newest checkpoint in RAM in between
ram_interval = "1m"    # never below 30s

[yield]
suspend = false   # `yield --auto --suspend`

[sandbox]
accept_weak_isolation = false

[allow]           # also set by `reflopd allow`; see "Allowing more to a Guest"
"alice@GPU-<uuid>" = ["gpu-info"]   # the pairing's stored name, with the UUID from `reflopd gpu list`
```

### Turning operators off

`[ops] disabled` takes full operator names, with their overload
(`aten.mm.default`, not `aten.mm`), and `[ops] capabilities` takes the
groups listed above. Since 0.9.4 a name reflopd does not know is an error,
as in `[allow]`: reflopd does not start, or a reload fails and keeps the
previous configuration, and the message names the entry and the closest
known name. Before 0.9.4 such an entry loaded and turned nothing off.
`complex = false` and `fp8 = false` refuse tensors of those dtypes too
(uploads, restores, graphs), not only the operators in the group, and Guests
no longer see those dtypes as supported. A key the
worker reports for a protocol feature (`session_generators`, `sdpa_flash`,
…) is also taken: `false` hides it from Guests but does not refuse it
(ADR-171).

`reflopd doctor` lists what `[ops]` switches off: the operators, each group with
the number of operators it removes, and the capabilities hidden from Guests.
The number is out of all of reFLOP's operators: it includes the ones your GPU
would not run anyway and the ones another setting also switches off.

A worker gets its operator set when its session starts. After you change
`[ops]` and restart reflopd (or send it `SIGHUP`, which reloads its
configuration), new sessions get the new set. Sessions already running keep
theirs until they end; the log says how many. `reflopd kill <identity>` ends
them now. A session that was starting during the reload is refused, and its
Guest is asked to open it again.

### CUDA graphs

Since 0.6.0 a GPU worker may record a Guest's captured step as a CUDA graph
and replay it with one launch instead of launching each kernel from Python.
Guests cannot ask for it. The worker records only programs it has already
validated, and only when every check on the Guest's inputs can still run
before each replay. It keeps a graph only if it measured it at least 3 %
faster than the usual path, and it never records steps the GPU itself paces.
Since 0.8.0 an operation whose check needs values on the GPU (a Guest's
`reflop.gcapture` guard, for example) no longer keeps the step out: the
worker records the parts around it as graphs and runs it between them, with
its check, on every replay (ADR-125). Each decision is a `cuda graph:` line in the daemon log (`journalctl --user
-u reflopd`), for example `kept, 3.855 ms vs 9.652 ms per execute, holds
38.0 MiB`.

The cost is GPU memory. In the 0.6.0 benchmark run (RTX 5070) a kept graph
held 4–114 MiB, and a worker's first graph adds 68 MiB for PyTorch's stream
pool, kept until the worker exits. A session keeps at most four graphs. A
graph is recorded only if it fits in half the GPU's free memory and in the
Guest's `--device-memory` quota; the third and fourth count the memory
every held graph keeps toward that quota, and the least recently used graph
is dropped to make room (ADR-130). In that run, captured LSTM and GRU steps took about
half the time on the server (LSTM at batch 128: 10.5 → 5.0 ms), and CNN and
attention steps at batch 8 and 32 took 23–41 % less time on the Guest; GPT,
ResNet-18 and the U-Net were not recorded. Since 0.6.1 a graph of a Guest's
LSTM or GRU stack holds more (106–428 MiB in the 0.6.1 measurements, against
38–172 MiB one layer at a time): each layer's stream gets its own cuBLAS
workspace and memory pool. `rnn_sequence = false` gives that back. To give the
memory of all graphs back, turn them off in `[ops]` and restart reflopd
(`reflopd stop && reflopd up`):

```toml
[ops]
capabilities = { cuda_graphs = false }
```

## Updating

```sh
reflopd update                    # new binary, verified against the release signature and checksums
reflopd runtime install           # if the release pins a new runtime
reflopd stop && reflopd up
reflopd runtime prune             # remove old runtimes and the download cache
```

A Guest whose client is older than the oldest one your reflopd can serve (0.8.6 since reflopd 0.9.1) is refused
when it connects and told to run `reflop update`; nothing else on your side changes. `reflopd`'s log names the
client version it refused.

`runtime prune` keeps every runtime a running reflopd uses, and the ones it
would pick at the next start (`REFLOP_RUNTIME_VARIANT`, `[devices] cuda`, and
the installed service's `--variant` and `--gpu`). It removes every runtime only
with `--force`.

At Level 1, one command does all of it: `sudo reflopd --system update`
replaces `/usr/local/lib/reflop/reflopd`, installs the runtime it pins as the
`reflop` user, and restarts the service. It picks the runtime for the GPUs the
service serves, as `serve` does. If the runtime install fails, or the new
version is not serving within two minutes, it puts the old binary back and
restarts it. `reflopd runtime install --gpu N` picks the runtime for the
GPUs given, like `up --gpu`.

Every release since 0.1.6 signs its `checksums.txt` with an offline key.
`install.sh`, `reflopd update` and `reflop update` check that signature
before anything from the release runs, and refuse releases without one, so
they cannot install 0.1.5 or older. `REFLOP_UPDATE_URL` must be an `https://`
URL (plain `http://` works only for `localhost`).

`reflopd update` installs a release only if it is newer than the running one.
`--force` reinstalls the latest release, but refuses one older than the
running binary: a latest release older than the running one means the
release host named the wrong release. To go back to an older release on purpose, name it:
`reflopd update --version v0.9.0`.

`install.sh` itself carries the release key. With `curl … | sh` you trust the
web host that serves the script (reflop.ai, or GitHub for the raw file). To
avoid that, [check the script before you run
it](../README.md#check-the-install-script-first).

## Benchmarking the GPU

The [live suite](../benchmark/README.md) runs from a Guest. With your
permission it also drives this machine over ssh (`E2E_OWNER_SSH=<host>`): it
times the same workloads natively with reflopd's own runtime Python (b02), and
tests pause, kill, checkpoints, invites and quotas. It only touches the Guest
that runs it and its own `e2e-*` identities, waits for other Guests' sessions
to end before it pauses anything, and undoes every change when it finishes
(`python -m live.owner cleanup` does it again). Stop other GPU work first, or
the numbers include it; the suite records what else held GPU memory.

To test this machine without a second one, run the Guest here against a
throwaway reflopd (`E2E_LOCAL=1`, see the guide). It never runs against the
reflopd in `~/.local/share/reflop`.

The [reports](../benchmark/report/README.md) keep each published run, with its
data and without addresses or host names.

Two studies need no Guest at all and leave your reflopd alone: they start a
throwaway reflopd from a checkout on a free loopback port and train against
it on this machine (ADR-106). The
[per-latency study](../benchmark/per-latency/README.md) adds a round trip of 0
to 100 ms with a delay proxy and shows how much of native speed Guests keep at
each; the [overhead breakdown](../benchmark/overhead-breakdown/README.md) shows
where a step's extra time goes. On this workstation (RTX 5070, 0.9.8), reflopd,
TLS and the worker's sandbox together added at most 0.02 ms per captured training
step and up to 0.10 ms per eager one, and reflopd itself used 0.02–0.13 ms of CPU
per step. Both refuse to start while
another process uses the GPU.

### Native baselines for `reflop test`

`reflop test --<architecture>` on a Guest scores the Guest's connection
against the same model trained natively on your GPU. reflopd measures that
native time itself: the session's worker trains reflopd's own copy of one of
eleven small built-in models for about a second. No Guest code runs; a request
can only name a built-in model and a batch size from a fixed list.

reflopd keeps every measurement in `<state>/native_baselines.json` (with the
default home, `~/.local/share/reflop/native_baselines.json`), keyed by the
GPU, the torch and CUDA versions, the driver, the session's numerics, the
model and the batch, and answers later requests from any Guest from there.
It measures only while no other session uses that device, so a Guest's test
never slows another Guest down; otherwise the Guest's test reports no score.
A number measured after the session changed its allocator or tuning settings,
or while another session opened, goes to that Guest only and is not kept.
If you change something these keys do not cover (clocks, power limits), delete
the file and reflopd measures again. Each request shows in the audit log as
`native_baseline`, with whether it came from the cache.

## Troubleshooting

Start with `reflopd doctor`. It explains each sandbox layer, the rails, the
runtime, the network binding and SSH mode in plain language, and exits non-zero
if something is unsafe.

| Symptom | Cause and fix |
|---|---|
| `the cu132 compute runtime is not installed` | run `reflopd up` or `reflopd runtime install` |
| `reflopd doctor`: `signals not scoped (kernel < 6.12)` | Landlock on this kernel cannot scope signals. seccomp still keeps each worker's signals to itself, so Guests are served; a kernel of 6.12 or newer adds Landlock as a second layer |
| `Landlock unavailable` or `seccomp unavailable` | the kernel or container lacks that sandbox layer, and reflopd refuses Guest sessions without it. Enable it (for Landlock, add `landlock` to the `lsm=` boot parameter). `--accept-weak-isolation` serves Guests anyway, but then a worker can read and write every file your account can (without Landlock) or exec, fork and open sockets (without seccomp): use it only to test reflopd. Once written into the user service it stays there; `reflopd doctor` shows it |
| `reflopd does not serve as root` | `reflopd up` or `serve` ran as root outside Level 1, so workers would run as root. Run it as a normal user (Level 0), or install the system service with `sudo reflopd install --system` (Level 1) |
| `reflopd selftest --security`: `[FAIL] only the expected sockets are open` | the worker holds a socket that reflopd did not give it. The lines under the check name each extra socket: its fd, family, type, state, and its bound path or addresses. Don't serve Guests from a host where this check fails. One socket is expected and does not fail it: newer NVIDIA drivers (seen with 595.71.05) open a listener, `unix seqpacket, listening, path @cuda-uvmfd-…-<worker pid>`, in every GPU worker before seccomp is installed, and in the full sandbox no other worker can connect to it (ADR-204). Before 0.9.7 the check was called `only the two inherited sockets are open` and failed on that listener: update reflopd |
| `cgroup rails: not running in a reflopd scope or unit` | you ran `serve` without systemd; rails fall back to `RLIMIT_NPROC` and memory polling. `reflopd up` sets up the service |
| reflopd stops when you log out | `loginctl enable-linger $USER` |
| self-test: `skipped: the GPU has no free memory for a worker`; `reflopd status` shows the GPU as `not served` | other programs hold the GPU's memory; `nvidia-smi` lists them. A `gnome-shell` holding gigabytes is usually a compositor leak: log out and back in, or if it belongs to the login screen (user `gdm`), `sudo systemctl restart gdm` while nobody is logged in to the desktop. Until then Guests see only the other devices. reflopd checks every 30 seconds and serves the GPU once memory is free |
| a Guest gets `SESSION_LOST` | `reflopd audit --name <guest>` shows why: killed, rail, watchdog, or a worker crash |
| a Guest's `reflop pair` fails with `invalid, expired or already used invite` | the Guest is not told which, on purpose. The daemon log (`journalctl --user -u reflopd`) and `reflopd audit` (event `pair_failed`, field `reason`) say it: expired (and when), already used (any earlier attempt uses an invite up, even a failed one), unknown to this server, or a wrong secret. If it was already used and the Guest did not do it, somebody else may have paired with the code: check `reflopd users` and `reflopd audit`, and `reflopd revoke` that identity; its name stays taken until `reflopd users delete`, so use another one. Then make a new invite with `reflopd invite` |
| `reflop pair` on the Guest says the invite expired although you made it recently | the message shows the invite's expiry and the Guest's clock, both in UTC. If the Guest's clock is wrong, the Guest has to fix it; compare `date -u` on both machines |
| `another reflopd is already running` | `reflopd status`, then `reflopd stop` |
| `... belongs to uid N, not to you (uid M); reflopd will not use it` | one of reflopd's directories belongs to another account. If it is your own leftover (for example from running reflopd as root), `chown` it back. If it is a `/tmp/reflop-...` run directory you did not make, another user created it first: set `XDG_RUNTIME_DIR` (or use a shorter `REFLOP_HOME`) and remove it. Clients refuse a daemon socket served by another user for the same reason |
| `the daemon is only partly sandboxed` | reflopd confined itself only in part and stopped instead of serving that way. Run `reflopd doctor`; `--no-self-sandbox` starts it without its own sandbox: workers stay sandboxed, but a flaw in reflopd itself then has your account's access to files and the network. Use it only until the cause is fixed |
| CUDA errors after a driver update | `reflopd selftest`; if the variant changed, `reflopd runtime install` |
