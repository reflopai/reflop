# SPDX-License-Identifier: Apache-2.0
"""Named snapshots, automatic checkpoints and recovery (ADR-028, ADR-029).

Snapshots and checkpoints live on the Owner's machine, in this identity's
directory. Only tensors are stored; the files are plain safetensors.

- reflop.save / reflop.load: named snapshots you keep and load again, also
  from a new process.
- Checkpoints: with reflop.device(checkpoint=True), the server saves the
  whole session (every server tensor and the RNG state) at a step boundary,
  at most once per interval. After the worker is lost (a crash, a restart,
  an Owner pause that could not suspend it), reflop.recover() starts a new
  session from the last checkpoint, in the same process.
- Guest-side state (ADR-074): at each checkpoint's cut the client copies
  what lives on this machine (the objects given to reflop.checkpoint_state
  and the CPU RNGs) and keeps the copy with that checkpoint's generation;
  reflop.recover() rewinds them to the copy of the checkpoint it recovered.
"""

from __future__ import annotations

import copy
import json
import os
import random
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import timedelta

import torch

from . import _session_state
from ._pb import compute_pb2 as cpb
from .errors import ReflopError, ReflopRemoteError, SessionLostError, sanitize, server_time

MAX_TAG = 4096
# After a skipped or failed checkpoint, try again this soon (never sooner
# than the server allows: it counts from the last saved checkpoint).
RETRY_S = 120.0
MAX_DISK_INTERVAL_S = 24 * 3600  # the longest reflopd.toml allows: a longer one would keep every copy
_RESERVED = "__reflop__/"


def _yellow(s: str) -> str:
    if os.environ.get("NO_COLOR") or not sys.stderr.isatty():
        return s
    return f"\x1b[33m{s}\x1b[0m"


def _seconds(v) -> float:
    if isinstance(v, timedelta):
        return v.total_seconds()
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    raise TypeError("checkpoint_interval is a number of seconds or a datetime.timedelta")


def _minutes(s: float) -> str:
    return f"{s:g} s" if s < 60 else f"{s / 60:g} min"


# ---------------------------------------------------------------- Guest-side state (ADR-074)

# Warn once when one copy of the Guest-side state is larger than this.
BIG_STATE = 256 << 20


def _is_remote(x) -> bool:
    from .tensor import is_remote

    return is_remote(x)


def _copy_local(x, size: list | None = None):
    """Copy a state_dict() for later: reflop tensors are kept as they are
    (the server's checkpoint restores their values), everything else is
    copied. Walks dicts, lists and tuples; other values are deep-copied."""
    if isinstance(x, torch.Tensor):
        if _is_remote(x):
            return x
        if size is not None:
            size[0] += x.numel() * x.element_size()
        return x.detach().clone()
    if isinstance(x, dict):
        y = copy.copy(x)  # keeps the type (OrderedDict, defaultdict and its factory)
        for k, v in x.items():
            y[k] = _copy_local(v, size)
        return y
    if isinstance(x, list):
        y = copy.copy(x)
        y[:] = [_copy_local(v, size) for v in x]
        return y
    if isinstance(x, tuple):
        vals = [_copy_local(v, size) for v in x]
        return type(x)(*vals) if hasattr(x, "_fields") else type(x)(vals)
    return copy.deepcopy(x)


def _same_remote(a, b) -> bool:
    """a and b are the same reflop tensor (a state_dict() alias of it)."""
    return (_is_remote(a) and _is_remote(b) and a._rf_storage is b._rf_storage and a.dtype == b.dtype
            and a.shape == b.shape and a.stride() == b.stride() and a.storage_offset() == b.storage_offset())


def _restore(obj, saved) -> None:
    sd = _copy_local(saved)  # a fresh copy: the saved one may be needed by a later recover()
    if isinstance(obj, torch.nn.Module):
        # Its reflop tensors are already back; copying them onto themselves
        # would only cost server work. A buffer the module replaced since
        # the cut is still copied from the saved one.
        cur = obj.state_dict()
        for k in [k for k, v in sd.items() if _same_remote(v, cur.get(k))]:
            del sd[k]  # in place: sd keeps its _metadata (module versions)
        obj.load_state_dict(sd, strict=False)
    else:
        obj.load_state_dict(sd)


def _rng_state() -> dict:
    st = {"torch": torch.get_rng_state(), "random": random.getstate()}
    if torch.cuda.is_initialized():
        st["cuda"] = torch.cuda.get_rng_state_all()
    np = sys.modules.get("numpy")
    if np is not None:
        st["numpy"] = np.random.get_state()
    return st


def _set_rng_state(st: dict) -> None:
    torch.set_rng_state(st["torch"])
    random.setstate(st["random"])
    if "cuda" in st:
        torch.cuda.set_rng_state_all(st["cuda"])
    if "numpy" in st:
        sys.modules["numpy"].random.set_state(st["numpy"])


@dataclass
class Cut:
    """The Guest-side state at one checkpoint's cut."""

    objects: dict = field(default_factory=dict)  # name -> (object, copy of its state_dict())
    rng: dict | None = None
    at: float = 0.0  # monotonic time the checkpoint was saved
    # With reflop.resume (ADR-075): id(reflop tensor) -> its storage's
    # handle right after the cut's flush (None: never on the server).
    handles: dict | None = None


def _handles_of(cut: Cut) -> dict:
    out: dict = {}

    def walk(x):
        if isinstance(x, torch.Tensor):
            if _is_remote(x):
                out[id(x)] = x._rf_storage.handle
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)

    for _obj, saved in cut.objects.values():
        walk(saved)
    return out


def _check_objects(objects) -> dict:
    if not isinstance(objects, dict):
        raise TypeError("reflop.checkpoint_state takes a dict of name -> object, for example "
                        "{\"model\": model, \"optimizer\": opt, \"loader\": loader}")
    out = {}
    for name, obj in objects.items():
        if not isinstance(name, str):
            raise TypeError(f"reflop.checkpoint_state: the name {name!r} is not a string")
        if not (callable(getattr(obj, "state_dict", None)) and callable(getattr(obj, "load_state_dict", None))):
            hint = ""
            if isinstance(obj, torch.utils.data.DataLoader):
                hint = (" PyTorch's DataLoader cannot report its position; torchdata's StatefulDataLoader "
                        "can, or wrap your loader in an object that has both.")
            raise TypeError(f"reflop.checkpoint_state: {name} ({type(obj).__name__}) needs state_dict() and "
                            f"load_state_dict().{hint}")
        out[name] = obj
    return out


class AutoCheckpoint:
    """Automatic checkpoints of one session (reflop.device(checkpoint=True))."""

    def __init__(self, sess, interval_s: float) -> None:
        self.sess = sess
        self.interval = interval_s
        self.start = time.monotonic()
        self.last_ok: float | None = None  # monotonic time of the last saved checkpoint
        self.last_try = 0.0
        self.inflight = None
        self.saved = 0  # checkpoints saved by this session (and the one it recovered from)
        self.generation = 0
        self.tag = b""
        self.disabled = False  # the Owner turned checkpoints off meanwhile
        self.warned: set[str] = set()
        self.lock = threading.Lock()
        # Guest-side state (ADR-074).
        self.objects: dict = {}  # reflop.checkpoint_state(): name -> object
        self.rng = True  # rewind the CPU RNGs (torch, random, numpy) on recover()
        self.cuts: dict[int, Cut] = {}  # generation -> Guest-side state at its cut
        self.pending: tuple[int, Cut] | None = None  # the cut of the checkpoint in flight
        self.store = None  # resume.Store: the copies also go to files (reflop.resume, ADR-075)

    def take_cut(self) -> Cut | None:
        """Copy the Guest-side state, at the moment of a checkpoint's cut."""
        if not self.objects and not self.rng:
            return None
        size = [0]
        cut = Cut({name: (obj, _copy_local(obj.state_dict(), size)) for name, obj in self.objects.items()},
                  _rng_state() if self.rng else None)
        if size[0] > BIG_STATE:
            self._warn("big", f"the state given to reflop.checkpoint_state() holds {size[0] >> 20} MiB on this "
                       f"machine; a copy of it is kept for each checkpoint of the last "
                       f"{_minutes(self._window())}")
        return cut

    def _window(self) -> float:
        """How far back a recovery can land: the server's disk copy may be
        older than its newest (RAM) checkpoint by about one disk interval
        (ADR-061), and the checkpoints in between can be lost."""
        disk = float(min(self.sess.caps.checkpoint_disk_interval_s or 0, MAX_DISK_INTERVAL_S))
        return disk + 2 * self.interval if disk else 0.0

    def _keep(self, gen: int, cut: Cut, now: float) -> None:
        """Under self.lock: keep the cut of a saved checkpoint, and drop the
        ones no recovery can land on any more."""
        cut.at = now
        self.cuts[gen] = cut
        oldest = now - self._window()
        older = [g for g, c in self.cuts.items() if c.at < oldest]
        # The newest one before the window stays: the disk copy may be it.
        self._drop(sorted(older)[:-1])

    def _drop(self, gens) -> None:
        for g in gens:
            del self.cuts[g]
        if self.store is not None and gens:
            self.store.drop_cuts(gens)

    def rewind(self, gen: int) -> None:
        """After recover() brought the server back to checkpoint gen: put
        the Guest-side state back as it was at that checkpoint's cut."""
        with self.lock:
            cut = self.cuts.get(gen)
            if cut is None and self.pending is not None and self.pending[0] == gen:
                # The worker was lost with this checkpoint in flight, after
                # the server had saved it.
                cut = self.pending[1]
                self._keep(gen, cut, time.monotonic())
            self.pending = None
            # The server numbers the next checkpoint gen + 1 again.
            self._drop([g for g in self.cuts if g > gen])
        if cut is None:
            if self.objects:
                raise ReflopError(
                    f"reflop.recover() brought the server back to checkpoint {gen}, but this process has no copy of "
                    f"its Guest-side state ({', '.join(self.objects)}), so it cannot rewind them to match. The "
                    "server-side state is recovered; restore those objects yourself before going on.")
            if self.rng:
                self._warn("norng", f"the CPU RNGs were not rewound: this process has no copy of them from "
                           f"checkpoint {gen}")
            return
        for obj, saved in cut.objects.values():
            _restore(obj, saved)
        if cut.rng is not None:
            _set_rng_state(cut.rng)

    def due(self, now: float) -> bool:
        if self.disabled or (self.inflight is not None and not self.inflight.done()):
            return False
        base = self.last_ok if self.last_ok is not None else self.start
        if now - base < self.interval:
            return False
        # A try since then was skipped or failed: wait a little before the next.
        return not (self.last_try > base and now - self.last_try < min(RETRY_S, self.interval))

    def maybe(self) -> None:
        now = time.monotonic()
        if not self.due(now):
            return
        sess = self.sess
        # Before the flush: state_dict() can record views of reflop tensors,
        # which change nothing on the server. Nothing else runs in between,
        # so this is the same cut.
        cut = self.take_cut()
        with sess.lock:
            sess.flush()  # the cut must see every operation recorded so far
            sess._send_frees()
            self.last_try = now
            with self.lock:
                # The server numbers saved checkpoints 1, 2, ... (a skipped
                # one keeps the number free).
                self.pending = (self.generation + 1, cut) if cut is not None else None
            if cut is not None and self.store is not None:
                cut.handles = _handles_of(cut)  # after the flush: every tensor has its handle
            try:
                fut = sess.conn.request(cpb.Envelope(checkpoint=cpb.Checkpoint(tag=self.tag)))
            except SessionLostError:
                with self.lock:
                    self.pending = None  # never sent
                return  # the program finds out on its next request
            if cut is not None and self.store is not None:
                # Written now: if this process dies before the reply, the
                # server may still have saved it.
                self.store.write_cut(self.generation + 1, cut)
        self.inflight = fut
        fut.add_done_callback(self._done)

    def _warn(self, key: str, msg: str) -> None:
        if key not in self.warned:
            self.warned.add(key)
            sys.stderr.write(f"reflop: {msg}\n")

    def _forget_pending(self) -> None:
        """The checkpoint in flight was not saved: its cut goes."""
        with self.lock:
            if self.pending is not None and self.store is not None:
                self.store.drop_cuts([self.pending[0]])
            self.pending = None

    def _done(self, fut) -> None:
        e = fut.exception()
        if e is None:
            r = fut.result().checkpoint_saved
            if r.skipped:
                self._forget_pending()
                # Once per kind of reason: the free memory in it changes every time.
                self._warn("skip:" + re.sub(r"[0-9]+", "#", r.reason[:60]), f"checkpoint skipped: {sanitize(r.reason, 300)} "
                           f"(trying again in {_minutes(min(RETRY_S, self.interval))})")
                return
            with self.lock:
                self.last_ok = time.monotonic()
                self.saved += 1
                self.generation = r.generation
                if self.pending is not None:
                    if self.store is not None and self.pending[0] != r.generation:
                        self.store.rename_cut(self.pending[0], r.generation)
                    self._keep(r.generation, self.pending[1], self.last_ok)
                    self.pending = None
            if r.paused_ms:
                disk = int(self.sess.caps.checkpoint_disk_interval_s or self.sess.caps.checkpoint_interval_s)
                self._warn("paused", f"your state fills the GPU, so it was checkpointed while your work waited "
                           f"({r.paused_ms / 1000:.1f} s; once every {_minutes(disk)})")
            return
        if isinstance(e, SessionLostError):
            return  # the server may have saved it before the worker was lost: keep the pending cut
        self._forget_pending()
        if isinstance(e, ReflopRemoteError) and e.code == cpb.ERROR_PERMISSION_DENIED:
            self.disabled = True
            self._warn("denied", f"checkpoints turned off: {e.message}")
            return
        if isinstance(e, ReflopRemoteError) and e.code == cpb.ERROR_RESOURCE_LIMIT and "allows one checkpoint" in e.message:
            with self.lock:
                self.last_ok = time.monotonic()  # the server's clock says wait
            return
        self._warn("err:" + type(e).__name__, f"checkpoint failed: {sanitize(str(e), 300)}")


def enable(sess, interval=None) -> None:
    """Turn automatic checkpoints on for sess (reflop.device(checkpoint=True))."""
    caps = sess.caps
    if "checkpoints" not in caps.capabilities:
        ver = sanitize(caps.runtime_info.reflopd_version, 40) or "unknown"
        raise ReflopError(f"this server (reflopd {ver}) does not support checkpoints; it needs reflopd 0.2.0 or newer")
    owner = int(caps.checkpoint_interval_s)
    if owner <= 0:
        raise ReflopError("the Owner has not enabled checkpoints on this server (`reflopd checkpoints on`)")
    iv = float(owner) if interval is None else _seconds(interval)
    if iv < owner:
        raise ReflopError(f"checkpoint_interval is {_minutes(iv)}, but the Owner allows one checkpoint every "
                          f"{_minutes(owner)} at most: use {_minutes(owner)} or more (or leave it unset)")
    if sess.checkpoints is not None:
        sess.checkpoints.interval = iv
        sess.checkpoints.disabled = False
        return
    sess.checkpoints = AutoCheckpoint(sess, iv)
    disk = int(caps.checkpoint_disk_interval_s)  # 0: a server without RAM checkpoints or pauses (ADR-061)
    where = (f"kept in the Owner's RAM, on the Owner's disk every {_minutes(disk)}" if disk > iv
             else "on the Owner's disk")
    short = ("your work waits while the state is copied, once per disk checkpoint" if disk
             else "the checkpoint is skipped")
    sys.stderr.write(_yellow(
        f"reflop: checkpoints on (one every {_minutes(iv)}, {where}). While a checkpoint is copied, the GPU memory\n"
        "  used by your session's state (parameters, optimizer state, buffers) doubles. Leave that much GPU\n"
        f"  memory free; if you don't, {short}.") + "\n")


def set_tag(sess, obj) -> None:
    """Store a small JSON value (for example the step number) with the next checkpoints."""
    tag = json.dumps(obj, separators=(",", ":")).encode()
    if len(tag) > MAX_TAG:
        raise ValueError(f"the checkpoint tag is {len(tag)} bytes as JSON; the limit is {MAX_TAG}")
    if sess.checkpoints is None:
        raise ReflopError("checkpoints are off: pass checkpoint=True to reflop.device()")
    sess.checkpoints.tag = tag


def set_state(sess, objects=None, rng: bool | None = None) -> None:
    """Rewind these Guest-side objects (and the CPU RNGs) on reflop.recover()."""
    objs = _check_objects(objects) if objects is not None else None
    if rng is not None and not isinstance(rng, bool):
        raise TypeError("rng is True or False")
    ck = sess.checkpoints
    if ck is None:
        raise ReflopError("checkpoints are off: pass checkpoint=True to reflop.device()")
    if objs is not None:
        ck.objects = objs
    if rng is not None:
        ck.rng = rng


def recover(sess):
    """Start a new server session from the last checkpoint of this one.

    Every tensor that existed at the checkpoint gets its value from then
    back; tensors created after it raise SessionLostError when used. The
    objects given to reflop.checkpoint_state() and the CPU RNGs are rewound
    to the same checkpoint (ADR-074). A session that is still running is
    rolled back the same way (ADR-152), for example after a failed request
    lost tensors it was updating in place; without a checkpoint on the
    Owner it keeps running and this raises. Returns the tag set with
    reflop.checkpoint_tag() when the checkpoint was taken (None without one)."""
    conn = sess.conn
    if not hasattr(conn, "new_session"):
        raise ReflopError("this connection cannot open a new session")
    with sess.lock:
        old = conn.session_id
        try:
            if hasattr(conn, "end_for_recovery"):
                conn.end_for_recovery()
            conn.new_session()
        except ReflopRemoteError as e:
            msg = e.message
            if "already has a session" in msg and "require_checkpoint" not in sess.caps.capabilities:
                ver = sanitize(sess.caps.runtime_info.reflopd_version, 40) or "unknown"
                msg = (f"the session is still running, and this server (reflopd {ver}) cannot roll a running "
                       "session back: the Owner needs to update reflopd")
            raise ReflopError(f"cannot recover: {msg}") from None
        try:
            r = conn.call(cpb.Envelope(recover_session=cpb.RecoverSession(from_session_id=old)), timeout=None)
            conn.effective_seed = None  # The restored RNG seed is not in the reply.
        except BaseException as e:
            # Name the old session again, so that recover() can be retried
            # (GH#268): the new session holds nothing.
            if hasattr(conn, "abandon_session"):
                conn.abandon_session(old)
            if isinstance(e, ReflopRemoteError):
                raise ReflopError(f"cannot recover: {e.message}") from None
            raise
        rec = r.session_recovered
        if hasattr(conn, "gdevice"):
            sess.gdevice = conn.gdevice
        _adopt(sess, rec)
        # A new worker: the allocator settings this process set (ADR-167).
        # The server has moved the checkpoint already, so a failure here
        # (a lost session while green contexts are made again) still
        # records the new owner and rewinds before it is raised.
        failed = None
        try:
            _session_state.reapply(sess)
        except BaseException as e:  # noqa: BLE001 - raised below
            failed = e
    if sess.checkpoints is not None:
        if sess.checkpoints.store is not None:
            # The server moved the checkpoint to this session (ADR-075).
            sess.checkpoints.store.set_session(conn.session_id)
        sess.checkpoints.rewind(rec.generation)
    if failed is not None:
        raise failed
    tag = bytes(rec.tag)
    if not tag:
        return None
    try:
        return json.loads(tag)
    except (ValueError, RecursionError):
        return tag


def _adopt(sess, rec) -> None:
    """Bring the client's view of the session in line with the restored one."""
    from .tensor import adopt_handle
    from .trace import Trace

    restored = set(rec.handles)
    sess.trace = Trace()  # recorded after the checkpoint: the caller redoes that work
    sess.dirty.clear()
    sess.registered.clear()  # the new worker has no graphs; they are registered again on use
    sess.inflight.clear()
    sess.async_error = None
    sess.epoch += 1
    sess.pending_free[:] = [h for h in sess.pending_free if h in restored]  # the same list: see Session
    alive = set()
    for h, st in list(sess.storages.items()):
        if h in restored and st.handle == h:
            adopt_handle(st, h)  # restored contiguous
            alive.add(h)
        else:
            st.lost = ("this tensor was created after the last checkpoint, so reflop.recover() could not bring it "
                       "back: create it again")
            st._handle = None
    gone = [h for h in restored if h not in alive and h not in sess.pending_free]
    if gone:
        sess.pending_free.extend(gone)  # in the checkpoint, no longer used here
    ck = sess.checkpoints
    if ck is not None:
        with ck.lock:
            ck.last_ok = time.monotonic()
            ck.generation = rec.generation
            ck.inflight = None


# ---------------------------------------------------------------- named snapshots

def _need_snapshots(sess) -> None:
    if "snapshots" not in sess.caps.capabilities:
        ver = sanitize(sess.caps.runtime_info.reflopd_version, 40) or "unknown"
        raise ReflopError(f"this server (reflopd {ver}) does not support reflop.save/load; it needs reflopd 0.2.0 or newer")


def _flatten(obj, prefix: str, out: dict) -> None:
    if isinstance(obj, torch.Tensor):
        if not prefix:
            raise TypeError("reflop.save takes a dict of tensors (for example model.state_dict())")
        out[prefix] = obj
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, (str, int)):
                raise TypeError(f"reflop.save: key {k!r} is not a string")
            _flatten(v, f"{prefix}.{k}" if prefix else str(k), out)
        return
    raise TypeError(f"reflop.save stores tensors only; {prefix or 'the value'} is a {type(obj).__name__}. "
                    "Save other values (step counts, hyperparameters) on your own machine.")


def save(name: str, obj) -> int:
    """Save a dict of reflop tensors (nested dicts allowed, keys joined with
    '.') as the named snapshot `name` on the server. Returns its size."""
    from .tensor import RemoteTensor

    flat: dict = {}
    _flatten(obj, "", flat)
    if not flat:
        raise ValueError("nothing to save")
    for k in flat:
        if k == "__metadata__" or k.startswith(_RESERVED) or len(k.encode()) > 256:
            raise ValueError(f"reflop.save: {k!r} cannot be used as a name")
    sess = None
    bases: dict = {}
    for k, t in flat.items():
        if not isinstance(t, RemoteTensor):
            raise TypeError(f"reflop.save: {k} is not on the reflop device")
        s = t._rf_storage.session
        if sess is None:
            sess = s
        elif s is not sess:
            raise ValueError("reflop.save: all tensors must be on one reflop device")
        st = t._rf_storage
        whole = (not t._rf_chain and tuple(st.meta.shape) == tuple(t.shape) and st.meta.dtype == t.dtype)
        bases[k] = t if whole else t.detach().clone()  # a view is saved as its own tensor
    _need_snapshots(sess)
    from .tensor import value_of

    with sess.lock:
        for t in bases.values():
            value_of(t)  # a fresh (never written) tensor becomes a value to store
            sess.mark_dirty(t._rf_storage)
        sess.flush()
        keys, handles = [], []
        for k, t in bases.items():
            h = t._rf_storage.handle
            if h is None:
                raise ReflopError(f"reflop.save: {k} has no server value")
            keys.append(k)
            handles.append(h)
        r = sess.conn.call(cpb.Envelope(snapshot=cpb.Snapshot(name=name, handles=handles, keys=keys)), timeout=None)
        # An earlier step failed: the snapshot holds the values from before it.
        sess.raise_async()
    return int(r.snapshot_saved.bytes)


def load(name: str, sess) -> dict:
    """Load the named snapshot into new reflop tensors: {key: tensor}."""
    from .connection import server_meta
    from .tensor import RemoteTensor, Storage
    from .trace import HANDLE, Value

    _need_snapshots(sess)
    desc = sess.conn.call(cpb.Envelope(describe_snapshot=cpb.DescribeSnapshot(name=name)), timeout=60).snapshot_description
    keys = list(desc.keys)
    if len(desc.metas) != len(keys) or len(set(keys)) != len(keys):
        raise ReflopError(f"the server's description of snapshot {sanitize(name, 64)!r} does not match its keys")
    metas = [server_meta(m) for m in desc.metas]
    handles = [sess.new_handle() for _ in keys]
    with sess.lock:
        sess.flush()
        sess.conn.call(cpb.Envelope(restore=cpb.Restore(name=name, keys=keys, handles=handles)), timeout=None)
        sess.raise_async()
    out = {}
    for k, h, (dt, shape, _) in zip(keys, handles, metas, strict=True):
        meta = torch.empty(shape, dtype=dt, device="meta")
        st = Storage(sess, meta, Value(HANDLE, meta, handle=h))
        out[k] = RemoteTensor(meta, st)
    return out


def snapshots(sess) -> list[dict]:
    r = sess.conn.call(cpb.Envelope(list_snapshots=cpb.ListSnapshots()), timeout=60).snapshot_list
    return [{"name": sanitize(s.name, 64), "bytes": s.bytes,
             "created": server_time(s.created_unix)} for s in r.snapshots]


def delete(name: str, sess) -> None:
    sess.conn.call(cpb.Envelope(delete_snapshot=cpb.DeleteSnapshot(name=name)), timeout=60)

