# SPDX-License-Identifier: Apache-2.0
"""Public Python API (PLAN.md §16.2)."""

from __future__ import annotations

import contextlib
import operator
import os
from numbers import Integral

import torch

from . import session as _session
from .device import torch_device


def _open_session(conn, index: int | None, *, allow_local_fallback: bool = True, make_default: bool = True):
    from ._pb import graph_pb2 as gpb

    try:
        caps = conn.capabilities()
        gdev = conn.gdevice if hasattr(conn, "gdevice") else gpb.Device(kind=gpb.DEVICE_CUDA)
        return _session.Session(conn, index, gdev, caps, allow_local_fallback=allow_local_fallback,
                                make_default=make_default)
    except BaseException:
        conn.close()
        raise


def device(index: int = 0, *, server: str | None = None, kind: str = "auto", local: str | None = None,
           allow_local_fallback: bool = True, checkpoint: bool = False, checkpoint_interval=None,
           numerics: dict | None = None) -> torch.device:
    """Connect (once) and return the remote device.

    index:  session index, an integer from 0 through 127.
    server: a name from `reflop pair` (default: the default server).
    kind:   "auto" (GPU if the server has one), "cuda" or "cpu" (server CPU).
    local:  run the reflop worker in-process instead ("cpu" or "cuda"); for
            tests and diagnostics only, gives no isolation.
    checkpoint: save the session on the server at step boundaries, at most
            once per interval, so reflop.recover() can continue after the
            worker is lost. The Owner must allow it.
    checkpoint_interval: seconds (or a timedelta) between checkpoints; the
            default and the minimum are the Owner's interval.
    numerics: the session's numerics, as a dict of tf32_matmul, tf32_cudnn,
            deterministic and cudnn_benchmark (True or False); settings
            left out keep the Owner's defaults. reflop.numerics() reports
            what the session runs with.
    """
    from . import _numerics

    numerics = _numerics.check(numerics)
    if not isinstance(index, Integral) or isinstance(index, bool):
        raise TypeError("reFLOP device index must be an integer")
    index = operator.index(index)
    if not 0 <= index <= _session.MAX_DEVICE_INDEX:
        raise ValueError(f"reFLOP device index must be between 0 and {_session.MAX_DEVICE_INDEX}")
    dev = torch_device(index)
    from . import natives

    natives.register()
    try:
        sess = _session.by_index(index)
        if numerics:
            have = _numerics.as_dict(sess.conn.numerics) if sess.conn.numerics is not None else {}
            off = {k: v for k, v in numerics.items() if have.get(k) != v}
            if off:
                raise ValueError(f"reFLOP device {index} is already open with numerics {have}; close it to "
                                 f"open it with {off}")
        if checkpoint:
            from . import checkpoints

            checkpoints.enable(sess, checkpoint_interval)
        return dev
    except KeyError:
        pass
    local = local or os.environ.get("REFLOP_LOCAL")
    if local:
        from .connection import LocalConnection

        conn = LocalConnection(local, numerics=numerics)
    else:
        from .client import connect

        conn = connect(server=server, kind=kind, numerics=numerics)
    sess = _open_session(conn, index, allow_local_fallback=allow_local_fallback)
    if checkpoint:
        from . import checkpoints

        try:
            checkpoints.enable(sess, checkpoint_interval)
        except BaseException:
            sess.close()
            raise
    return dev


def numerics(device: torch.device | str | int | None = None) -> dict:
    """The numerics a reFLOP device's session runs with: tf32_matmul,
    tf32_cudnn, deterministic and cudnn_benchmark, as the server reports
    them. device: a reflop device or its index (default: the current one)."""
    from . import _numerics
    from .errors import ReflopError

    sess = _session.current() if device is None else _session.of_device(device)
    if sess.conn.numerics is None:
        raise ReflopError("the server did not report this session's numerics")
    return _numerics.as_dict(sess.conn.numerics)


def step_boundary() -> None:
    """Flush the trace (keeps traces step-aligned → high graph cache hits).

    With checkpoints on, this is also where they are taken."""
    for s in list(_session._sessions.values()):
        s.flush()
        s.maybe_checkpoint()


def synchronize() -> None:
    _session.synchronize()


def fetch_async(t: torch.Tensor):
    """Start reading `t` to the client and return at once (GH#110).

    Returns a handle: `.result()` waits for the value and returns it as a
    CPU tensor, exactly what `t.cpu()` would have returned at this point;
    `.done()` says whether it has arrived. Reading a value with `.item()` or
    `.cpu()` waits a full round trip to the server; a loop that logs its
    loss every step can start the read with `fetch_async` and look at the
    value a few steps later, so steps keep flowing to the server meanwhile.

    If a request sent before this read failed, `.result()` raises that
    error instead of returning a value that may be stale, as every read
    does. A tensor that is not on reFLOP comes back as it is (detached)."""
    from .session import AsyncRead
    from .tensor import RemoteTensor, value_of

    if not isinstance(t, torch.Tensor):
        raise TypeError(f"fetch_async takes a tensor, got {type(t).__name__}")
    if not isinstance(t, RemoteTensor):
        return AsyncRead(None, value=t.detach().cpu())
    return t._rf_storage.session.fetch_async(value_of(t))


def trace_syncs(*, print_report: bool = True, depth: int = 3, file=None):
    """Record where the program waits for the server, while the `with` block
    runs (ADR-115).

        with reflop.trace_syncs():
            for step in range(20):
                train_step()

    Each wait for an answer (`.item()`, `bool()`, `.cpu()`, a library's
    check) is a round trip that the network delay adds to the step. At the
    end of the block a report goes to stderr (`file=` to change it,
    `print_report=False` for none): the round trips per place, the line and
    library call that made them (`depth` callers deep), the time spent
    waiting, and a rewrite that avoids the wait where one is known. The
    returned object has the totals (`round_trips`, `waits`, `seconds`,
    `requests`), `sources` and `report()`. Divide by your number of steps
    for the round trips per step. `REFLOP_TRACE_SYNCS=1` traces the whole
    program and reports at exit."""
    from ._syncs import SyncTrace

    return SyncTrace(print_report=print_report, depth=depth, file=file)


def seed(n: int) -> None:
    """Seed every open session's RNG and remember the seed for future sessions."""
    _session.seed(n)


def close() -> None:
    for s in list(_session._sessions.values()):
        s.close()


@contextlib.contextmanager
def placement(mode: str):
    """Override placement (PLAN.md §13.3):

    "auto"        default: ops on reflop tensors run remotely; an op that
                  mixes big client tensors with small reflop tensors may run
                  locally (cost model); unsupported ops fall back locally
    "remote"      never run locally: unsupported ops raise
    "local"       ops on reflop tensors run on the client and return client
                  tensors (fetches inputs)
    "remote-cpu"  new tensors and .to(reflop.device()) go to the selected
                  Owner's CPU (opens a second session on demand)

    In every mode, an op that writes to a reflop tensor (x.add_(1), out=x,
    a write through a view) updates that tensor, wherever it runs, and
    returns it; views of a reflop tensor stay reflop views.
    """
    from . import _placement as pl

    with pl.override(mode):
        yield


def fetch(obj, path: str | None = None):
    """Download tensors to the client. With `path`, save them as safetensors
    (never pickle). Accepts a tensor, a state_dict, or any dict of tensors.

    Without `path`, tensors inside nested dicts, lists and tuples come back
    too, so reflop.fetch(optimizer.state_dict()) gives a copy that torch.save
    can write. A safetensors file holds one flat dict of tensors: with
    `path`, a nested dict raises TypeError instead of losing its inner
    tensors."""

    def get(t):
        if isinstance(t, torch.Tensor):
            return t.detach().cpu()
        if isinstance(t, dict):
            return {k: get(v) for k, v in t.items()}
        if type(t) in (list, tuple):
            return type(t)(get(v) for v in t)
        return t

    if isinstance(obj, torch.Tensor):
        out = get(obj)
        if path:
            from safetensors.torch import save_file

            save_file({"tensor": _plain(out)}, path)
        return out
    if isinstance(obj, dict):
        if path:
            nested = [k for k, v in obj.items() if isinstance(v, (dict, list, tuple))]
            if nested:
                raise TypeError(f"reflop.fetch(obj, path) saves a flat dict of tensors; {nested[0]!r} holds a "
                                f"{type(obj[nested[0]]).__name__}. Fetch without a path and torch.save the "
                                "result, as for an optimizer's state_dict()")
        out = get(obj)
        if path:
            from safetensors.torch import save_file

            tensors = {k: _plain(v) for k, v in out.items() if isinstance(v, torch.Tensor)}
            save_file(_dedupe(tensors), path)
        return out
    raise TypeError("reflop.fetch takes a tensor or a dict of tensors")


def _plain(t: torch.Tensor) -> torch.Tensor:
    """t as safetensors writes it: contiguous, with a lazy conjugate or negative applied (a file has no bit for them)."""
    return t.resolve_conj().resolve_neg().contiguous()


def _dedupe(tensors: dict) -> dict:
    seen = {}
    out = {}
    for k, v in tensors.items():
        key = (v.data_ptr(), v.numel(), v.dtype) if v.numel() else None
        if key is not None and key in seen:
            v = v.clone()
        seen[key] = k
        out[k] = v
    return out


def _sess(index: int | None):
    return _session.current() if index is None else _session.by_index(index)


def save(name: str, tensors) -> int:
    """Save reflop tensors on the server as the snapshot `name`.

    `tensors` is a dict (nested dicts allowed), for example
    model.state_dict() or optimizer.state_dict()["state"]. Only tensors are
    stored. Returns the snapshot's size in bytes; an existing snapshot with
    the same name is replaced once the new one is safely written."""
    from . import checkpoints

    return checkpoints.save(name, tensors)


def load(name: str, index: int | None = None) -> dict:
    """Load the snapshot `name` into new reflop tensors: {name: tensor}.

    Works in any later session of the same identity, for example
    model.load_state_dict(reflop.load("run1"))."""
    from . import checkpoints

    return checkpoints.load(name, _sess(index))


def snapshots(index: int | None = None) -> list[dict]:
    """Your snapshots on the server: name, bytes, created."""
    from . import checkpoints

    return checkpoints.snapshots(_sess(index))


def delete_snapshot(name: str, index: int | None = None) -> None:
    from . import checkpoints

    checkpoints.delete(name, _sess(index))


def checkpoint_tag(obj, index: int | None = None) -> None:
    """Store a small JSON value (for example {"step": 1200}) with the next
    checkpoints; reflop.recover() returns it."""
    from . import checkpoints

    checkpoints.set_tag(_sess(index), obj)


def checkpoint_state(objects: dict | None = None, *, rng: bool | None = None, index: int | None = None) -> None:
    """Rewind state kept on this machine when reflop.recover() continues.

    objects: name -> object with state_dict() and load_state_dict(), for
        example {"model": model, "optimizer": opt, "loader": loader}. At each
        checkpoint the client copies their state_dict()s (reflop tensors stay
        on the server and are not copied), and recover() loads the copy of
        the checkpoint it recovered. Replaces the objects given before.
    rng: rewind the CPU RNGs (torch, Python's random, numpy's global one) as
        well; on by default with checkpoints.
    Arguments left out (None) keep their current setting."""
    from . import checkpoints

    checkpoints.set_state(_sess(index), objects, rng)


def resume(path, objects: dict, *, rng: bool | None = None, index: int | None = None):
    """Continue an earlier run of this program from its last checkpoint, in
    this new process; or, on the first run, get ready for that.

    path: a directory for this run's resume files (created if missing).
    objects: as for reflop.checkpoint_state(): name -> object with
        state_dict() and load_state_dict(), for example {"model": model,
        "optimizer": opt, "loader": loader}. Build them first, with the same
        names and shapes as in the earlier run, and call this before making
        other reflop tensors: they would be lost.

    The first time (no resume files in path): turns on reflop.checkpoint_state
    for objects, writes the Guest-side copy of each checkpoint to path, and
    returns None. A process that ends with an uncaught exception or Ctrl-C (or
    is killed) leaves the last checkpoint on the Owner's machine for 24 hours;
    a normal end deletes it and the resume files.

    In a new process (resume files in path): ends the earlier run's session if
    it still waits for its process, recovers its last checkpoint into this
    session, puts the restored tensors into objects and loads their
    Guest-side state (and the CPU RNGs, unless rng=False). Returns the
    reflop.checkpoint_tag() value of that checkpoint ({} if none was set).
    Raises ReflopError if that cannot be done exactly; delete path to start
    again. Needs checkpoints on (reflop.device(checkpoint=True))."""
    from . import resuming

    return resuming.resume(_sess(index), path, objects, rng)


def recover(index: int | None = None):
    """After SessionLostError: start a new session from the last checkpoint.

    Tensors that existed at the checkpoint have their values from then;
    tensors created later raise SessionLostError when used. The objects
    given to reflop.checkpoint_state() and the CPU RNGs are rewound to the
    same checkpoint. Returns the reflop.checkpoint_tag() value of that
    checkpoint (None if none was set).
    Raises ReflopError when there is no checkpoint (none was saved yet, or
    the Owner ended the session on purpose)."""
    from . import checkpoints

    return checkpoints.recover(_sess(index))


def stats() -> dict:
    """Per-session counters (flushes, registrations, executes, bytes)."""
    return {i: dict(s.stats) for i, s in _session._sessions.items()}


def _usage_dict(rep) -> dict:
    from .errors import sanitize, server_time

    def when(t):
        return server_time(t) if t else None

    return {
        "identity": sanitize(rep.identity_name, 64),
        "since": when(rep.since_unix),
        "device_seconds": rep.device_us / 1e6,
        "by_device": {sanitize(d.device, 80): d.device_us / 1e6 for d in rep.by_device},
        "executes": rep.executes,
        "flops": rep.flops,
        "peak_memory_bytes": rep.peak_memory_bytes,
        "sessions": rep.sessions,
        "session_seconds": rep.session_us / 1e6,
        "bytes_up": rep.bytes_up,
        "bytes_down": rep.bytes_down,
        "first": when(rep.first_unix),
        "last": when(rep.last_unix),
    }


def _usage_on(conn) -> dict:
    from ._pb import compute_pb2 as cpb
    from .errors import ReflopError, sanitize

    if "usage" not in conn.caps.capabilities:
        ver = sanitize(conn.caps.runtime_info.reflopd_version, 40) or "unknown"
        raise ReflopError(f"this server (reflopd {ver}) does not report usage; it needs reflopd 0.1.4 or newer")
    return _usage_dict(conn.call(cpb.Envelope(get_usage=cpb.GetUsage()), timeout=30).usage_report)


def usage(server: str | None = None) -> dict:
    """Compute you (your identity) have used on a server, cumulative.

    ``device_seconds`` is the main measure: time the server's devices spent
    running your executes. ``flops`` is the server's estimate."""
    from .client import admin

    c = admin(server)
    try:
        return _usage_on(c)
    finally:
        c.close()
