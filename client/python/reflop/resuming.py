# SPDX-License-Identifier: Apache-2.0
"""Resuming training in a new Guest process (ADR-075, GH#2 idea 5).

reflop.resume(path, objects) keeps, in the directory `path`, what a new
process needs to continue from the session's last checkpoint:

- reflop-resume.json: the server (its key fingerprint and this identity),
  the device kind and the id of the session that owns the checkpoint;
- cut-<generation>.safetensors: the Guest-side state at that checkpoint's
  cut (ADR-074), one file per checkpoint a recovery may land on. reflop
  tensors are named by their server handle; local tensors and numpy arrays
  are stored as tensors; everything else is JSON in the file's metadata.

Nothing here is pickled, and nothing read back is executed: the metadata is
parsed as JSON and only plain types are rebuilt (dict, list, tuple, str,
int, float, bool, None, bytes, numpy scalars).

In a new process, reflop.resume() ends the old session if it is still
waiting for its client (keeping its checkpoint), recovers the checkpoint into
this process's session, puts the restored tensors back into the given
objects by their state_dict() names, and loads their Guest-side state.
"""

from __future__ import annotations

import base64
import functools
import json
import math
import os
import queue
import sys
import tempfile
import threading
import time

import torch

from . import _session_state
from .errors import ReflopError, ReflopRemoteError, sanitize

MANIFEST = "reflop-resume.json"
VERSION = 1
# The manifest of a directory whose cuts may hold "bytes" entries. A reflop that cannot read those reads the manifest
# before it takes the checkpoint over, and stops there.
BYTES_VERSION = 2
_META_KEY = "reflop"
_DTYPES = {str(d): d for d in (torch.float64, torch.float32, torch.float16, torch.bfloat16, torch.complex64,
                               torch.complex128, torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8,
                               torch.bool)}
# Dtypes safetensors before 0.6.2 cannot write; NumPy's own random state holds a uint32 array.
_NEWER_DTYPES = {str(d): d for d in (torch.uint16, torch.uint32, torch.uint64, torch.complex64, torch.complex128)}
_crashed = False  # an uncaught exception (Ctrl-C included) reached the top: keep the checkpoint at exit
_hooked = False


def _cut_name(gen: int) -> str:
    return f"cut-{int(gen)}.safetensors"


# ---------------------------------------------------------------- encoding


class Unstorable(TypeError):
    pass


def _is_remote(x) -> bool:
    from .tensor import is_remote

    return is_remote(x)


def _shape(x) -> list[int]:
    return [int(n) for n in x]


@functools.cache
def _writable(dtype: torch.dtype) -> bool:
    """Whether the installed safetensors can store a dtype."""
    if str(dtype) not in _NEWER_DTYPES:
        return True
    from safetensors.torch import load, save

    try:
        return load(save({"x": torch.ones(1, dtype=dtype)}))["x"].dtype == dtype
    except Exception:  # noqa: BLE001 - a KeyError, or safetensors' own error type
        return False


class _Encoder:
    """A state tree to JSON plus a dict of tensors for safetensors."""

    def __init__(self, handles: dict | None) -> None:
        self.handles = handles  # id(reflop tensor) -> its storage's handle at the cut (None: never on the server)
        self.tensors: dict[str, torch.Tensor] = {}

    def _put(self, kind: str, t: torch.Tensor, **more) -> dict:
        """Store t and return its entry. A dtype safetensors cannot write goes as bytes, under a key of its own that
        an older reflop refuses to read rather than take for the values."""
        k = f"t{len(self.tensors)}"
        t = t.detach().to("cpu").resolve_conj().resolve_neg().contiguous()  # a file has no conjugate or negative bit
        entry = {kind: k, **more}
        if not _writable(t.dtype):
            entry = {"bytes": entry, "dt": str(t.dtype), "s": _shape(t.shape)}
            t = t.reshape(-1).view(torch.uint8)
        self.tensors[k] = t
        return entry

    def enc(self, x, where: str):
        import numpy as np

        if isinstance(x, torch.Tensor):
            if str(x.dtype) not in _DTYPES or x.layout != torch.strided or x.is_quantized:
                raise Unstorable(f"{where}: a {x.dtype} {x.layout} tensor")
            if _is_remote(x):
                st = x._rf_storage
                base = st.meta
                h = self.handles.get(id(x)) if self.handles is not None else st.handle
                return {"R": h.hex() if h else None, "dt": str(x.dtype), "bs": _shape(base.shape),
                        "bst": _shape(base.stride()), "s": _shape(x.shape), "st": _shape(x.stride()),
                        "o": int(x.storage_offset())}
            return self._put("T", x, dev=str(x.device), g=bool(x.requires_grad))
        if isinstance(x, np.ndarray):
            if x.dtype == object:
                raise Unstorable(f"{where}: a numpy array of Python objects")
            return self._put("N", torch.from_numpy(np.ascontiguousarray(x).reshape(x.shape)))  # it makes 0-d 1-d
        if isinstance(x, np.generic):
            if not isinstance(x, (np.bool_, np.integer, np.floating)):
                raise Unstorable(f"{where}: a {type(x).__name__}")
            return {"ns": x.dtype.str, "v": x.item()}
        if x is None or isinstance(x, (bool, int, float, str)):
            return {"v": x}
        if isinstance(x, bytes):
            return {"b": base64.b64encode(x).decode()}
        if type(x) in (dict, _odict()):
            items = []
            for k, v in x.items():
                if not (k is None or isinstance(k, (str, int, float, bool))):
                    raise Unstorable(f"{where}: a {type(k).__name__} key")
                items.append([k, self.enc(v, f"{where}[{k!r}]")])
            return {"d": items, "o": type(x) is not dict}
        if type(x) is list:
            return {"l": [self.enc(v, f"{where}[{i}]") for i, v in enumerate(x)]}
        if type(x) is tuple:
            return {"t": [self.enc(v, f"{where}[{i}]") for i, v in enumerate(x)]}
        raise Unstorable(f"{where}: a {type(x).__module__}.{type(x).__qualname__}")


def _odict():
    from collections import OrderedDict

    return OrderedDict


def check_storable(name: str, obj) -> None:
    """Raise TypeError now if obj's state_dict() cannot be written to a file."""
    try:
        _Encoder({}).enc(obj.state_dict(), name)
    except Unstorable as e:
        raise TypeError(f"reflop.resume cannot store {e}. It stores dicts, lists, tuples, str, int, float, bool, "
                        "None, bytes, tensors and numpy arrays; give it an object whose state_dict() holds only "
                        "those") from None


def encode_cut(cut) -> tuple[dict, dict]:
    """A checkpoints.Cut to (JSON-able metadata, tensors)."""
    e = _Encoder(cut.handles)
    meta = {"objects": {name: e.enc(saved, name) for name, (_obj, saved) in cut.objects.items()},
            "rng": e.enc(cut.rng, "rng") if cut.rng is not None else None}
    return meta, e.tensors


# ---------------------------------------------------------------- decoding


class _Decoder:
    """Rebuild a state tree. Remote leaves are bound to restored handles."""

    def __init__(self, tensors: dict, binder) -> None:
        self.tensors = tensors
        self.binder = binder

    def _tensor(self, k) -> torch.Tensor:
        if not isinstance(k, str) or k not in self.tensors:
            raise ReflopError("resume file: a tensor is missing")
        return self.tensors[k]

    def _from_bytes(self, x: dict, where: str) -> dict:
        """The entry inside a "bytes" entry, with its tensor put back to its dtype and shape."""
        entry, dt, shape = x["bytes"], _NEWER_DTYPES.get(str(x.get("dt"))), x.get("s")
        k = entry.get("T", entry.get("N")) if isinstance(entry, dict) else None
        t = self._tensor(k)
        if dt is None or not isinstance(shape, list) or not all(type(n) is int and n >= 0 for n in shape) \
                or t.dtype != torch.uint8 or t.dim() != 1 or t.numel() != math.prod(shape) * dt.itemsize:
            raise ReflopError(f"resume file: bad entry at {where}")
        self.tensors[k + "'"] = t.clone().view(dt).reshape(shape)
        return {**entry, ("T" if "T" in entry else "N"): k + "'"}

    def dec(self, x, cur, where: str):
        import numpy as np

        if not isinstance(x, dict) or len(x) == 0:
            raise ReflopError(f"resume file: bad entry at {where}")
        if "v" in x and "ns" not in x:
            v = x["v"]
            if not (v is None or isinstance(v, (bool, int, float, str))):
                raise ReflopError(f"resume file: bad value at {where}")
            return v
        if "ns" in x:
            try:
                dt = np.dtype(str(x["ns"]))
            except TypeError:
                dt = None
            if dt is None or dt.kind not in "biuf" or not isinstance(x["v"], (bool, int, float)):
                raise ReflopError(f"resume file: bad numpy scalar at {where}")
            return dt.type(x["v"])
        if "b" in x:
            return base64.b64decode(x["b"], validate=True)
        if "bytes" in x:
            x = self._from_bytes(x, where)
        if "T" in x:
            t = self._tensor(x["T"]).clone()
            dev = str(x.get("dev", "cpu"))
            if dev != "cpu":
                t = t.to(dev)
            return t.requires_grad_(bool(x.get("g")))
        if "N" in x:
            return self._tensor(x["N"]).numpy().copy()
        if "R" in x:
            return self.binder(x, cur, where)
        if "d" in x:
            out = _odict()() if x.get("o") else {}
            for pair in x["d"]:
                if not isinstance(pair, list) or len(pair) != 2:
                    raise ReflopError(f"resume file: bad entry at {where}")
                k, v = pair
                if not (k is None or isinstance(k, (str, int, float, bool))):
                    raise ReflopError(f"resume file: bad key at {where}")
                sub = cur.get(k) if isinstance(cur, dict) else None
                out[k] = self.dec(v, sub, f"{where}[{k!r}]")
            return out
        if "l" in x or "t" in x:
            items = x.get("l", x.get("t"))
            if not isinstance(items, list):
                raise ReflopError(f"resume file: bad entry at {where}")
            curl = cur if isinstance(cur, (list, tuple)) and len(cur) == len(items) else [None] * len(items)
            vals = [self.dec(v, c, f"{where}[{i}]") for i, (v, c) in enumerate(zip(items, curl))]
            return vals if "l" in x else tuple(vals)
        raise ReflopError(f"resume file: bad entry at {where}")


def read_cut(path: str) -> tuple[dict, dict]:
    from safetensors import safe_open

    try:
        with safe_open(path, framework="pt") as f:
            md = f.metadata() or {}
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        raw = md.get(_META_KEY)
        meta = json.loads(raw) if raw is not None else None
    except Exception as e:  # noqa: BLE001 - safetensors raises its own error type for a damaged file
        raise ReflopError(f"{path}: cannot read it ({e}); delete the directory to start again") from None
    if raw is None:
        raise ReflopError(f"{path}: not a reflop resume file")
    if not isinstance(meta, dict) or meta.get("version") != VERSION:
        raise ReflopError(f"{path}: written by another reflop version")
    return meta, tensors


# ---------------------------------------------------------------- the directory


def _temp_beside(path: str) -> str:
    """A new, empty 0600 file next to path (O_EXCL: never one that exists,
    nor a link someone placed under a predictable name)."""
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", prefix="." + os.path.basename(path) + ".tmp-")
    os.close(fd)
    return tmp


def _replace_from_temp(tmp: str, path: str) -> None:
    try:
        fd = os.open(tmp, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def _atomic_write(path: str, data: bytes) -> None:
    tmp = _temp_beside(path)
    try:
        with open(tmp, "wb") as f:
            f.write(data)
    except BaseException:
        os.unlink(tmp)
        raise
    _replace_from_temp(tmp, path)


def _is_number(s: str) -> bool:
    """s is a generation number: ASCII digits only. str.isdigit() also takes
    digits such as "²" that int() refuses."""
    return s.isascii() and s.isdigit()


def _is_our_temp(n: str) -> bool:
    """A temporary file _temp_beside made here, left by a crash mid-write."""
    return (n.startswith("." + MANIFEST + ".tmp-") or n.startswith(".cut-")) and ".tmp-" in n


def _fsync_dir(d: str) -> None:
    try:
        fd = os.open(d, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _manifest_version(path: str) -> int:
    """The version for the manifest in path. Once it is BYTES_VERSION it stays that: an earlier cut may need it."""
    try:
        with open(os.path.join(path, MANIFEST), "rb") as f:
            if json.loads(f.read(1 << 20))["version"] == BYTES_VERSION:
                return BYTES_VERSION
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        pass
    return VERSION if all(map(_writable, _NEWER_DTYPES.values())) else BYTES_VERSION


def write_manifest(path: str, server: dict, session_id: bytes, names) -> None:
    m = {"version": _manifest_version(path), "server": server, "session": bytes(session_id).hex(), "objects": sorted(names),
         "written_unix": int(time.time())}
    _atomic_write(os.path.join(path, MANIFEST), json.dumps(m, indent=1).encode())
    _fsync_dir(path)


class Store:
    """The resume directory of one session. Files are written by one
    background thread, in the order the requests were made."""

    def __init__(self, path: str, server: dict, names) -> None:
        self.path = path
        self.server = server  # {"fingerprint", "identity", "kind"}
        self.names = sorted(names)
        self.q: queue.Queue = queue.Queue()
        self.warned = False
        self.thread = threading.Thread(target=self._run, name="reflop-resume-writer", daemon=True)
        self.thread.start()

    # -- requests (any thread)

    def set_session(self, session_id: bytes) -> None:
        self.q.put(("manifest", bytes(session_id)))

    def write_cut(self, gen: int, cut) -> None:
        self.q.put(("cut", int(gen), cut))

    def rename_cut(self, old: int, new: int) -> None:
        self.q.put(("rename", int(old), int(new)))

    def drop_cuts(self, gens) -> None:
        for g in gens:
            self.q.put(("drop", int(g)))

    def flush(self, timeout: float = 30.0) -> bool:
        done = threading.Event()
        self.q.put(("mark", done))
        return done.wait(timeout)

    def finish(self) -> None:
        """The session ended on purpose: its checkpoint is gone, so are these files."""
        self.flush()
        self.q.put(("finish",))
        self.flush()

    # -- the writer

    def _run(self) -> None:
        while True:
            job = self.q.get()
            try:
                self._do(job)
            except Exception as e:  # noqa: BLE001 - a failed write must not stop training
                if not self.warned:
                    self.warned = True
                    sys.stderr.write(f"reflop: could not write the resume files in {self.path}: "
                                     f"{sanitize(str(e), 300)}\n")

    def _do(self, job) -> None:
        kind = job[0]
        if kind == "mark":
            job[1].set()
        elif kind == "manifest":
            write_manifest(self.path, self.server, job[1], self.names)
        elif kind == "cut":
            from safetensors.torch import save_file

            meta, tensors = encode_cut(job[2])
            meta["version"], meta["generation"] = VERSION, job[1]
            final = os.path.join(self.path, _cut_name(job[1]))
            tmp = _temp_beside(final)
            try:
                save_file(tensors, tmp, metadata={_META_KEY: json.dumps(meta)})
            except BaseException:
                os.unlink(tmp)
                raise
            _replace_from_temp(tmp, final)
            _fsync_dir(self.path)
        elif kind == "rename":
            src = os.path.join(self.path, _cut_name(job[1]))
            if os.path.exists(src):
                os.replace(src, os.path.join(self.path, _cut_name(job[2])))
        elif kind == "drop":
            try:
                os.remove(os.path.join(self.path, _cut_name(job[1])))
            except FileNotFoundError:
                pass
        elif kind == "finish":
            for n in os.listdir(self.path):
                if n == MANIFEST or (n.startswith("cut-") and n.endswith(".safetensors")) or _is_our_temp(n):
                    os.remove(os.path.join(self.path, n))
            try:
                os.rmdir(self.path)
            except OSError:
                pass  # the Guest's own files are there too


def _server_of(sess) -> dict:
    conn = sess.conn
    kind = "cpu" if sess.gdevice.kind == _cpu_kind() else "cuda"
    fp = getattr(conn, "fp", None)
    ident = getattr(getattr(conn, "auth", None), "identity_id", b"")
    return {"fingerprint": bytes(fp).hex() if fp else "local", "identity": bytes(ident).hex(), "kind": kind}


def _cpu_kind():
    from ._pb import graph_pb2 as gpb

    return gpb.DEVICE_CPU


def _install_excepthook() -> None:
    global _hooked
    if _hooked:
        return
    _hooked = True
    prev = sys.excepthook

    def hook(tp, value, tb):
        global _crashed
        _crashed = True
        prev(tp, value, tb)

    sys.excepthook = hook


def keep_at_exit() -> bool:
    return _crashed


# ---------------------------------------------------------------- reflop.resume


def resume(sess, path, objects, rng: bool | None = None):
    """See api.resume."""
    from . import checkpoints

    ck = sess.checkpoints
    if ck is None:
        raise ReflopError("checkpoints are off: pass checkpoint=True to reflop.device()")
    if "keep_checkpoint" not in sess.caps.capabilities:
        ver = sanitize(sess.caps.runtime_info.reflopd_version, 40) or "unknown"
        raise ReflopError(f"this server (reflopd {ver}) cannot hand a checkpoint to a new process; reflop.resume "
                          "needs reflopd 0.5.0 or newer (reflop.recover() works in the same process)")
    if ck.store is not None:
        raise ReflopError(f"reflop.resume was already called for this session (with {ck.store.path})")
    objs = checkpoints._check_objects(objects)
    for name, obj in objs.items():
        check_storable(name, obj)
    if rng is not None and not isinstance(rng, bool):
        raise TypeError("rng is True or False")
    path = os.path.abspath(os.fspath(path))
    server = _server_of(sess)
    man = os.path.join(path, MANIFEST)
    tag = None
    if os.path.exists(man):
        tag = _take_over(sess, path, man, server, objs, rng)
    else:
        if os.path.isdir(path) and any(n.startswith("cut-") for n in os.listdir(path)):
            # Copies without the file that says whose they are: never start
            # over on top of an earlier run.
            raise ReflopError(f"{path} holds resume files but no {MANIFEST}; delete the directory to start again")
        os.makedirs(path, mode=0o700, exist_ok=True)
        ck.objects = objs
        if rng is not None:
            ck.rng = rng
    # Now, not in the background: a directory that cannot be written fails here.
    write_manifest(path, server, sess.conn.session_id, objs)
    ck.store = Store(path, server, objs)
    _install_excepthook()
    return tag


def _take_over(sess, path, man, server, objs, rng):
    from . import checkpoints
    from ._pb import compute_pb2 as cpb

    try:
        with open(man, "rb") as f:
            m = json.loads(f.read(1 << 20))
        old = bytes.fromhex(m["session"])
        if m.get("version") not in (VERSION, BYTES_VERSION) or len(old) != 16:
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        raise ReflopError(f"{man} is not a reflop resume file (written by another version?)") from None
    if m.get("server") != server:
        raise ReflopError(f"{path} belongs to a run on another server, identity or device kind ({m.get('server')}); "
                          f"this process uses {server}. Use another directory")
    if m.get("objects") != sorted(objs):
        raise ReflopError(f"{path} holds the state of {m.get('objects')}; this process gave {sorted(objs)}. Give "
                          "reflop.resume the same names")
    ck = sess.checkpoints
    with sess.lock:
        try:
            sess.conn.take_over(old)
            rec = sess.conn.call(cpb.Envelope(recover_session=cpb.RecoverSession(from_session_id=old)),
                                 timeout=None).session_recovered
            sess.conn.effective_seed = None  # The restored RNG seed is not in the reply.
        except ReflopRemoteError as e:
            raise ReflopError(f"cannot resume from {path}: {e.message}. If that run is over, delete {path} to "
                              "start again") from None
        # The checkpoint belongs to this session now. Until resume() has
        # finished, keep it however this session ends, and point the files
        # at it: a failure below (fixed by the Guest) can then be retried.
        sess.keep_checkpoint_on_close = True
        try:
            write_manifest(path, server, sess.conn.session_id, objs)
            if hasattr(sess.conn, "gdevice"):
                sess.gdevice = sess.conn.gdevice
            cut_path = os.path.join(path, _cut_name(rec.generation))
            if not os.path.exists(cut_path):
                raise ReflopError(
                    f"the server is back at checkpoint {rec.generation} of the earlier run, but {path} has no copy of "
                    f"the Guest-side state saved with it ({_cut_name(rec.generation)}), so the objects cannot be put "
                    "back to match. Delete the directory to start again")
            meta, tensors = read_cut(cut_path)
            if meta.get("generation") != rec.generation:
                raise ReflopError(f"{cut_path}: written for another checkpoint")
            saved = meta.get("objects")
            if not isinstance(saved, dict) or set(saved) != set(objs):
                raise ReflopError(f"{path} holds the state of {sorted(saved or [])}; this process gave "
                                  f"{sorted(objs)}. Give reflop.resume the same names")
            # Copies of checkpoints after this one: the server renumbers from
            # it. Only now that the number it gave has a copy here (ADR-193).
            for n in os.listdir(path):
                if n.startswith("cut-") and n.endswith(".safetensors") and _is_number(n[4:-12]) \
                        and int(n[4:-12]) > rec.generation:
                    os.remove(os.path.join(path, n))
            binder = _Binder(sess, rec)
            dec = _Decoder(tensors, binder)
            trees = {}
            try:
                for name, obj in objs.items():
                    trees[name] = dec.dec(saved[name], obj.state_dict(), name)
                rng_state = dec.dec(meta["rng"], None, "rng") if meta.get("rng") is not None else None
            except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as e:
                raise ReflopError(f"{cut_path}: not a valid resume file ({e}); delete {path} to start again") from None
        except BaseException:
            # This process's session is the recovered one now: whatever
            # failed, its objects must not keep handles of the session
            # the takeover closed (GH#270).
            _adopt_new(sess, rec, set())
            try:
                _session_state.reapply(sess)
            except Exception:  # the first error is the one to report
                pass
            raise
        _adopt_new(sess, rec, binder.bound)
        # After adoption, which forgets the old session's requests: the
        # allocator settings this process set (ADR-167), tracked as the new
        # session's.
        _session_state.reapply(sess)
    cut = checkpoints.Cut({name: (obj, trees[name]) for name, obj in objs.items()}, rng_state)
    ck.objects = objs
    if rng is not None:
        ck.rng = rng
    with ck.lock:
        ck.cuts = {}
        ck.pending = None
        ck._keep(rec.generation, cut, time.monotonic())
    for obj, tree in cut.objects.values():
        checkpoints._restore(obj, tree)
    if rng_state is not None and ck.rng:
        checkpoints._set_rng_state(rng_state)
    sess.keep_checkpoint_on_close = False
    sys.stderr.write(f"reflop: resumed from checkpoint {rec.generation} of the earlier run ({path})\n")
    tag = bytes(rec.tag)
    if not tag:
        return {}
    try:
        return json.loads(tag)
    except (ValueError, RecursionError):
        return tag


class _Binder:
    """Put restored server tensors into the new process's reflop tensors."""

    def __init__(self, sess, rec) -> None:
        from .connection import server_meta

        self.sess = sess
        if len(rec.handles) != len(rec.metas):
            raise ReflopError("the server's recovered session lists handles and tensors that do not match")
        self.restored = {bytes(h): server_meta(m)[:2] for h, m in zip(rec.handles, rec.metas, strict=True)}
        self.bound: dict[bytes, object] = {}  # handle -> Storage
        self.storage_of: dict[int, bytes] = {}  # id(Storage) -> handle

    def __call__(self, x, cur, where):
        try:
            return self._bind(x, cur, where)
        except ReflopError:
            raise
        except (RuntimeError, TypeError, ValueError, OverflowError):  # sizes or strides PyTorch refuses
            raise ReflopError(f"resume file: bad tensor entry at {where}") from None

    def _bind(self, x, cur, where):
        from .tensor import RemoteTensor, Storage, adopt_handle

        try:
            dt = _DTYPES[x["dt"]]
            bs, bst, s, st_ = (tuple(int(n) for n in x[k]) for k in ("bs", "bst", "s", "st"))
            o = int(x["o"])
            if min((o, *bs, *bst, *s, *st_)) < 0:
                raise ValueError
        except (KeyError, TypeError, ValueError, OverflowError):
            raise ReflopError(f"resume file: bad tensor entry at {where}") from None
        dev = self.sess.device_index
        if x["R"] is None:  # never reached the server: logically zero
            from .device import torch_device

            return torch.zeros(s, dtype=dt, device=torch_device(dev))
        h = bytes.fromhex(x["R"])
        if self.restored.get(h, (None, None))[0] != dt or self.restored[h][1] != bs:
            raise ReflopError(f"{where}: the server's checkpoint has no tensor like the one this name had")
        storage = self.bound.get(h)
        if storage is None:
            if _is_remote(cur) and cur._rf_storage.session is self.sess and cur.dtype == dt \
                    and tuple(cur._rf_storage.meta.shape) == bs and tuple(cur._rf_storage.meta.stride()) == bst \
                    and id(cur._rf_storage) not in self.storage_of:
                storage = cur._rf_storage  # this object's tensor: give it the restored value, keep the object
                old = storage.handle
                if old is not None and self.sess.storages.get(old) is storage:
                    del self.sess.storages[old]
                storage._handle = None  # the old handle was in the session this process just closed
                storage.handle = h
                storage.lost = ""
                adopt_handle(storage, h)  # restored contiguous
            else:
                meta = torch.empty_strided(bs, bst, dtype=dt, device="meta")
                storage = Storage(self.sess, meta, None)
                storage.handle = h
                adopt_handle(storage, h)  # restored contiguous
            self.bound[h] = storage
            self.storage_of[id(storage)] = h
        if _is_remote(cur) and cur._rf_storage is storage and tuple(cur.shape) == s and tuple(cur.stride()) == st_ \
                and cur.storage_offset() == o:
            return cur
        base = RemoteTensor(storage.meta, storage)
        if s == bs and st_ == bst and o == 0:
            return base
        return base.as_strided(s, st_, o)


def _adopt_new(sess, rec, bound) -> None:
    """After the takeover: this process's session is the recovered one."""
    from .trace import Trace

    sess.trace = Trace()
    sess.dirty.clear()
    sess.registered.clear()
    sess.inflight.clear()
    sess.async_error = None
    sess.epoch += 1
    sess.pending_free[:] = []  # handles of the session this process closed
    for h, st in list(sess.storages.items()):
        if h not in bound or bound[h] is not st:
            st.lost = ("this tensor was created before reflop.resume() continued an earlier run, which replaced "
                       "this session: create it again after reflop.resume()")
            st._handle = None
            try:
                del sess.storages[h]
            except KeyError:
                pass
    sess.pending_free.extend(h for h in (bytes(x) for x in rec.handles) if h not in bound)
    ck = sess.checkpoints
    if ck is not None:
        with ck.lock:
            ck.last_ok = time.monotonic()
            ck.generation = rec.generation
            ck.inflight = None
