# SPDX-License-Identifier: Apache-2.0
"""reflop-worker entry point (PLAN.md §4.3 start-up order).

1. Started by `reflopd __sandbox-exec` with a minimal environment, after
   no_new_privs and Landlock were applied (so the filesystem is already
   confined for every thread).
2. Import the runtime, initialize the device, warm up kernels.
3. Install the seccomp filter (all threads, TSYNC).
4. Freeze the start-up heap out of the cyclic GC (ADR-068).
5. Report ready, then serve requests on the inherited control socket.
"""

from __future__ import annotations

import collections
import gc
import os
import socket
import sys
import threading
import warnings

FD_CONTROL, FD_PASS = 3, 4
# A file in the worker's scratch directory (its working directory), for
# the TunableOp results it loads (ADR-168). Same name as reflopd's
# supervisor.TuningLoadFile.
FD_TUNING, TUNING_LOAD_FILE = 6, "tunableop-load.csv"



# The exit status of a worker its GPU watchdog ended (ADR-184): reflopd
# names the reason from it whichever of the exit and the fatal frame it sees
# first (supervisor.ExitGPUTimeout).
EXIT_GPU_TIMEOUT = 7

def _try_send(ch, msg) -> None:
    try:
        ch.send(msg)
    except OSError:
        pass

def _log(msg: str) -> None:
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


def warm_up(device) -> None:
    import torch

    if device.type == "cuda":
        torch.cuda.init()
        torch.cuda.set_device(device)
    a = torch.ones(64, 64, device=device)
    b = (a @ a).relu_().sum()  # cuBLAS
    if device.type == "cuda":
        x = torch.ones(1, 3, 8, 8, device=device)
        w = torch.ones(4, 3, 3, 3, device=device)
        torch.nn.functional.conv2d(x, w)  # cuDNN
        torch.nn.functional.scaled_dot_product_attention(
            torch.ones(1, 1, 8, 16, device=device), torch.ones(1, 1, 8, 16, device=device),
            torch.ones(1, 1, 8, 16, device=device))
        torch.randn(4, device=device)
        torch.cuda.synchronize(device)
    float(b)


def freeze_startup_heap() -> None:
    """Move every object alive now into the GC's permanent generation (ADR-068).

    PyTorch, the session's imports and the session itself leave ~340k
    objects that live as long as the worker. A full collection walked all of
    them: ~100 ms on the Owner's workstation, about every 26 captured LSTM
    steps, which put each 20-step repeat into a fast or a slow group (GH#83).
    Objects created later (registered programs, tensors) are collected as
    before.

    No gc.collect() first: there is no cyclic garbage at this point
    (measured 0), and a collection would add ~80 ms to every worker start.
    Frozen objects are not freed at interpreter exit, and some extension
    modules then print leak warnings; the worker always leaves through
    os._exit, so that never happens.
    """
    gc.freeze()


def wait_for_go(recv, on_go, pending, gate) -> None:
    """Read the control channel until a stalled checkpoint has its
    SnapshotGo (gate set by on_go). Every other message goes to pending, in
    order, for the main loop; their fds stay queued on the fd channel in the
    same order, so it stays in sync (ADR-061)."""
    while not gate.is_set():
        env = recv()
        if env.WhichOneof("body") == "snapshot_go":
            on_go(env.snapshot_go)
        else:
            pending.append(env)


def main() -> None:
    warnings.filterwarnings("ignore", message="The given buffer is not writable")
    # The runtime ships without numpy on purpose (ADR-008); torch warns
    # about it on import, on every worker start.
    warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
    probe = os.environ.get("REFLOP_TEST_PROBE") or None

    ctrl = socket.socket(fileno=FD_CONTROL)
    fdpass = socket.socket(fileno=FD_PASS)
    from ._pb import compute_pb2 as cpb
    from ._pb import worker_pb2 as wpb
    from .wire import Channel

    ch = Channel(ctrl, 64 << 20)
    first = ch.recv()
    if first.WhichOneof("body") != "init":
        _log("expected WorkerInit")
        sys.exit(2)
    init = first.init
    if init.limits.max_frame_bytes:
        ch.max_frame = int(init.limits.max_frame_bytes)

    from . import sandbox
    from .core import Session, sandboxed_device
    from .errors import FatalError, ReflopError
    from .tuning import LoadFile

    def fatal(msg: str, code: int = cpb.ERROR_INTERNAL) -> None:
        try:
            ch.send(wpb.WorkerEnvelope(fatal=cpb.Error(code=code, message=msg[:2000])))
        except OSError:
            pass
        _log(msg)
        os._exit(3)

    try:
        device = sandboxed_device(init.device)
        warm_up(device)
        try:
            os.fstat(FD_TUNING)
            load = LoadFile(FD_TUNING, os.path.join(os.getcwd(), TUNING_LOAD_FILE))
        except OSError:
            load = None
        session = Session(init, device, tuning_load=load)
    except Exception as e:  # noqa: BLE001
        fatal(f"worker initialization failed: {e}")
        return

    rep = wpb.SandboxReport(no_new_privs=sandbox.no_new_privs())
    ll, _ = sandbox.landlock_status()
    rep.landlock = ll
    if init.require_seccomp and not init.seccomp_filter:
        # Fail closed (SEC_SWEEP M2): required but missing is never "skip".
        fatal("seccomp is required but reflopd sent no filter")
    if init.seccomp_filter:
        try:
            sandbox.install_seccomp(init.seccomp_filter)
            rep.seccomp = sandbox.seccomp_mode() == 2
            if init.require_seccomp and not rep.seccomp:
                fatal("seccomp is required but the filter is not active")
        except (OSError, ValueError) as e:
            if init.require_seccomp:
                fatal(f"seccomp could not be applied: {e}")
            rep.note = f"seccomp unavailable: {e}"
    if probe is not None:
        # Test builds only: run one probe under the full sandbox, then exit.
        try:
            from . import _probes  # absent from release builds (§17.5)
        except ImportError:
            _log("isolation probes are not part of this build")
            os._exit(2)
        os._exit(_probes.run(probe))
    def gpu_over(what: str, spent: float) -> None:
        # From GpuWatch's thread: CUDA kernels cannot be preempted, so
        # ending the process is what stops this execute (ADR-184). The
        # report goes from a thread of its own, waited on for 2 s at most:
        # a full control socket or a held write lock must not keep the
        # process, and its GPU work, alive.
        msg = (f"{what} ran on the GPU for {spent:.1f} s, past the Owner's wall-clock quota "
               f"({session.limits.quota_execute_wall_ms} ms)")
        bounded_fatal(msg, cpb.ERROR_TIMEOUT, EXIT_GPU_TIMEOUT)

    def bounded_fatal(msg: str, code: int, status: int) -> None:
        t = threading.Thread(target=lambda: _try_send(ch, wpb.WorkerEnvelope(
            fatal=cpb.Error(code=code, message=msg[:2000]))), daemon=True)
        try:
            t.start()
            t.join(2.0)
            _log(msg)
        finally:
            os._exit(status)  # whatever happened above

    session.on_gpu_error = lambda e: bounded_fatal(f"the GPU watchdog failed: {e}", cpb.ERROR_INTERNAL, 3)

    session.on_gpu_over = gpu_over
    ready = session.ready(rep)
    freeze_startup_heap()
    ch.send(wpb.WorkerEnvelope(ready=ready))

    def send_client(env: cpb.Envelope) -> None:
        ch.send(wpb.WorkerEnvelope(client=env))

    def snapshot_cut(rid: int, nbytes: int, stall: bool = False) -> None:
        ch.send(wpb.WorkerEnvelope(snapshot_cut=wpb.SnapshotCut(request_id=rid, bytes=nbytes, stall=stall)))

    # Messages that arrived while a stalled checkpoint waited for SnapshotGo
    # (ADR-061): served next, in order.
    pending: collections.deque = collections.deque()

    def wait_go(gate) -> None:
        wait_for_go(ch.recv, session.writer.on_go, pending, gate)

    def recv_fds(n: int) -> tuple[bytes, list[int]]:
        msg, fds, _flags, _addr = socket.recv_fds(fdpass, 256, max(n, 1))
        return msg, list(fds)

    while True:
        try:
            env = pending.popleft() if pending else ch.recv()
        except EOFError:
            os._exit(0)
        except Exception as e:  # noqa: BLE001 - malformed internal message
            fatal(f"control channel: {e}", cpb.ERROR_PROTOCOL)
        which = env.WhichOneof("body")
        try:
            if which == "client":
                session.handle(env.client, send_client)
            elif which == "dataset_open":
                tag, fds = recv_fds(len(env.dataset_open.shards))
                if tag != env.dataset_open.dataset_id:
                    for fd in fds:
                        os.close(fd)
                    fatal("fd channel out of sync")
                try:
                    session.open_dataset(env.dataset_open, fds)
                except ReflopError as e:
                    _log(f"dataset open failed: {e}")
            elif which == "dataset_close":
                session.close_dataset(env.dataset_close.dataset_id)
            elif which in ("snapshot_write", "snapshot_read"):
                m = env.snapshot_write if which == "snapshot_write" else env.snapshot_read
                want = max(1, m.targets) if which == "snapshot_write" else 1
                tag, fds = recv_fds(want)
                rid = m.request_id
                try:
                    if len(fds) != want or want > 2:
                        for fd in fds:
                            os.close(fd)
                        raise ReflopError(cpb.ERROR_INTERNAL, "missing snapshot descriptor")
                    if which == "snapshot_write":
                        # Asynchronous: the writer thread answers (ADR-029),
                        # unless the state fills the GPU (ADR-061).
                        session.snapshot_write(m, fds, snapshot_cut, send_client, wait_go)
                    else:
                        session.snapshot_read(m, fds[0])
                        send_client(cpb.Envelope(request_id=rid, end=True, restored=cpb.Restored()))
                except ReflopError as e:
                    send_client(cpb.Envelope(request_id=rid, end=True, error=session._error(e)))
                except FatalError:
                    raise
                except Exception as e:  # noqa: BLE001
                    send_client(cpb.Envelope(request_id=rid, end=True, error=ReflopError(
                        cpb.ERROR_INTERNAL, f"snapshot failed: {type(e).__name__}").to_pb()))
            elif which == "snapshot_go":
                session.writer.on_go(env.snapshot_go)
            elif which == "stats_request":
                ch.send(wpb.WorkerEnvelope(stats=session.stats()))
            elif which == "upload_abort":
                session.abort_uploads(env.upload_abort.request_ids)
            elif which == "owner_allowed":
                session.set_owner_allowed(env.owner_allowed.allowed)
                session.set_quotas(env.owner_allowed)
            else:
                fatal(f"unexpected control message {which}", cpb.ERROR_PROTOCOL)
        except FatalError as e:
            fatal(str(e), cpb.ERROR_SESSION_LOST)
        except Exception as e:  # noqa: BLE001 - a bug; keep the worker alive if possible
            _log(f"internal error: {type(e).__name__}: {e}")
            if which == "client":
                send_client(cpb.Envelope(request_id=env.client.request_id, end=True, error=ReflopError(
                    cpb.ERROR_INTERNAL, f"internal error: {type(e).__name__}").to_pb()))
