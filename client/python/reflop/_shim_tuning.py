# SPDX-License-Identifier: Apache-2.0
"""torch.cuda.tunable, the cuBLAS workspace sizes and the cuDNN benchmark
limit under reflop run (ADR-168).

PyTorch keeps these settings for the whole process and answers them from
torch._C bindings, which a Guest without CUDA does not have. Here the
bindings act on the logical device's session worker, which runs the GEMMs:

- The settings live in this process, as in PyTorch, and go to the session's
  worker in its order (a SessionRuntime request each, without a round
  trip), again to a worker that replaces it (reflop.recover, reflop.resume).
  PYTORCH_TUNABLEOP_* variables of this process pin a setting as they do in
  PyTorch. Getters answer from this process; a value PyTorch computes on the
  device (the rotating buffer size, the workspace defaults) is asked once.
- Turning TunableOp on needs the Owner's "tuning" allowance for this
  identity (`reflopd allow <guest> tuning`): tuning holds the shared GPU.
- Results files are this process's: read here and written here when the
  process ends, as PyTorch writes them. The worker signs each result it
  reports; the signatures go to a file beside the results
  (<name>.reflop-sig) and the worker loads only results it signed for this
  identity, and Default records. A solution name is an algorithm
  configuration handed to cuBLASLt, which a Guest must not choose.
- The dynamic dims mask stack is the process's, not each thread's.
"""

from __future__ import annotations

import os
import re
import sys
import threading
import warnings
import weakref
from operator import index

import torch

from . import _session_state as state
from ._pb import compute_pb2 as cpb
from ._pb import graph_pb2 as gpb
from .errors import ReflopError, sanitize

S = cpb.SessionRuntime
CAPABILITY = "session_tuning"
ALLOWANCE = "tuning"
SIG_SUFFIX = ".reflop-sig"
SIG_HEADER = "reflop-tunableop-sig v1"
FILE_MAX = 64 << 20  # bytes of a results file read here
SIG_MAX = 8 << 20
RECORDS_MAX = 1 << 16
VALIDATORS_MAX = 64
UNTUNED_MAX = 16 << 20  # bytes of untuned GEMMs a worker returns
# What a record and a line of the untuned file hold, as TunableOp writes them
# and the worker checks them (tuning.py): printable ASCII, no commas in a field.
_FIELD = re.compile(r"[\x21-\x2b\x2d-\x7e]{1,512}")
_LINE = re.compile(r"[\x20-\x7e]{1,4096}")
DIMS_MASK_MAX = 15
EXIT_TIMEOUT_S = 5.0  # how long the process's end waits for the worker's results
_INT32 = 1 << 31
_WHAT = "tunes GEMMs on the Owner's GPU"
_ENABLE_API = "torch.cuda.tunable.enable"

# PyTorch's defaults for the switches, known without asking the worker.
_BOOL_DEFAULTS = {"tunableop_enabled": False, "tunableop_tuning": True, "tunableop_record_untuned": False,
                  "tunableop_wildcard_fallback": False}


def _check_env(name: str) -> bool | None:
    """c10::utils::check_env: "1" is true, "0" false, anything else unset."""
    v = os.environ.get(name)
    return True if v == "1" else False if v == "0" else None


def _env_int(name: str, minimum: int) -> int | None:
    try:
        n = int(os.environ.get(name, ""))
    except ValueError:
        return None
    return n if n >= minimum else None


def _pins() -> dict:
    """The settings PYTORCH_TUNABLEOP_* fix for this process: PyTorch reads
    them before its API's values, as here."""
    p = "PYTORCH_TUNABLEOP_"
    pins = {}
    if _check_env(p + "ENABLED") is True:
        pins["tunableop_enabled"] = True
    if _check_env(p + "TUNING") is False:
        pins["tunableop_tuning"] = False
    if _check_env(p + "RECORD_UNTUNED") is True:
        pins["tunableop_record_untuned"] = True
    if _check_env(p + "WILDCARD_FALLBACK") is True:
        pins["tunableop_wildcard_fallback"] = True
    for field, var, low in (("tunableop_max_tuning_duration_ms", "MAX_TUNING_DURATION_MS", 1),
                            ("tunableop_max_tuning_iterations", "MAX_TUNING_ITERATIONS", 1),
                            ("tunableop_cublaslt_algo_count", "CUBLASLT_REQUESTED_ALGO_COUNT", 1),
                            ("tunableop_rotating_buffer_mb", "ROTATING_BUFFER_SIZE", 0)):
        v = _env_int(p + var, low)
        if v is not None:
            pins[field] = v
    if _check_env(p + "NUMERICAL_CHECK") is True:
        pins["tunableop_numerical_check"] = True
    return pins


def _with_ordinal(name: str) -> str:
    base, ext = os.path.splitext(name)
    return f"{base}0{ext}"  # the logical device is cuda:0


class _Process:
    """This process's tuning settings, as PyTorch keeps them per process."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.pins: dict | None = None
        self.values: dict = {}  # TuningSettings field -> value set through the API
        self.masks: list[int] = []
        self.filename = ""  # set_filename's, ordinal inserted
        self.resolved: str | None = None  # the results file, fixed when TunableOp is first used
        self.read_from: list[str] = []  # files whose results a worker loaded, to load again after a recover
        self.loaded: set = set()  # (operator, parameters) of the results read from files
        self.used = False  # TunableOp was on: write its new results when the process ends
        self.recorded = False  # untuned GEMMs were recorded: append them when the process ends
        self.session = None  # weakref to the session the settings went to

    def pinned(self) -> dict:
        if self.pins is None:
            self.pins = _pins()
        return self.pins

    def value(self, field: str):
        pins = self.pinned()
        if field in pins:
            return pins[field]
        return self.values.get(field)

    def settings(self) -> cpb.TuningSettings:
        """Every setting this process made or its environment pins."""
        t = cpb.TuningSettings()
        fields = dict(self.values)
        fields.update(self.pinned())
        fields.pop("tunableop_rotating_buffer_bytes", None)
        for k, v in fields.items():
            if k in ("tunableop_atol", "tunableop_rtol"):
                continue
            if k == "tunableop_numerical_check":
                t.tunableop_numerical_check = v
                t.tunableop_atol = self.values.get("tunableop_atol", 1e-5)
                t.tunableop_rtol = self.values.get("tunableop_rtol", 1e-5)
                continue
            setattr_field(t, k, v)
        if self.masks:
            t.tunableop_dynamic_dims_mask = self.masks[-1]
        return t


def setattr_field(t: cpb.TuningSettings, field: str, value) -> None:
    # A protobuf message's fields are assigned by name; the names come from
    # this module's own tables, never from a Guest or a server.
    t.MergeFrom(cpb.TuningSettings(**{field: value}))


_P = _Process()


def _need(sess, api: str) -> None:
    if CAPABILITY not in sess.caps.capabilities:
        raise ReflopError(f"{api} needs reflopd {state.OWNER_ALLOW_VERSION} or newer on the Owner")
    state._need_cuda(sess, api)


def _usable(sess) -> bool:
    return CAPABILITY in sess.caps.capabilities and sess.gdevice.kind == gpb.DEVICE_CUDA


def _cuda(sess, api: str) -> bool:
    """Whether sess's worker has these settings: False off CUDA, where
    nothing runs GEMMs they would change; an Owner too old for them is an
    error naming the version."""
    if sess is None or sess.gdevice.kind != gpb.DEVICE_CUDA:
        return False
    _need(sess, api)
    return True


def _send(sess, t: cpb.TuningSettings, *, wait: bool = False) -> None:
    state._request(sess, S.OP_SET_TUNING, tuning=t, wait=wait)
    sess.tuning_values = None  # read again: the worker may answer otherwise now


def _turn_on(sess, api: str, t: cpb.TuningSettings, wait: bool = False) -> None:
    """Send settings that turn TunableOp on: the Owner's tuning allowance
    is checked first, so its absence is the error, before anything is sent.
    Once the worker took them, nothing here raises: the first read of the
    results file only warns."""
    listed = state.check_allowed(sess, api, ALLOWANCE)
    state._need_cuda_allowed(sess, api, ALLOWANCE, _WHAT, listed)
    if CAPABILITY not in sess.caps.capabilities:
        raise ReflopError(f"{api} needs reflopd {state.OWNER_ALLOW_VERSION} or newer on the Owner")
    try:
        # Not listed at the handshake: wait, so a refusal is raised here
        # and a grant made since then works.
        _send(sess, t, wait=wait or not listed)
    except ReflopError as e:
        refusal = state._refusal(sess, api, ALLOWANCE, _WHAT, e)
        if refusal is not e:  # the Owner has not allowed tuning
            refusal.tuning_refused = True
        raise refusal from None
    _P.used = True
    _first_use(sess)


# Locking: _P.lock guards only this module's state and is never held while
# a session is opened or a request is sent (those take the shim's and the
# session's locks, which recovery holds when it calls reapply).


def ready(sess, again: bool = False) -> None:
    """The logical device's session is ready (or a new worker replaced its
    worker, again=True): give it the settings this process has, and the
    results files read before to a new worker."""
    if sess.tuning_ready and not again:
        return
    sess.tuning_ready = True
    with _P.lock:
        _P.session = weakref.ref(sess)
        t = _P.settings()
        files = list(_P.read_from) if again else []
        if t.tunableop_record_untuned:
            _P.recorded = True
        pinned_on = bool(_P.pinned().get("tunableop_enabled"))
    on = t.tunableop_enabled
    t.ClearField("tunableop_enabled")
    try:
        # The other settings go first, on their own: a refusal to turn
        # TunableOp on must not keep them from the worker.
        if t.ListFields() and _usable(sess):  # elsewhere nothing runs GEMMs these settings would change
            _send(sess, t)
        if on:
            api = "PYTORCH_TUNABLEOP_ENABLED=1" if pinned_on else _ENABLE_API
            try:
                # A new worker: wait, so a refusal shows here (the handshake's
                # allowances are those of the first connection).
                _turn_on(sess, api, cpb.TuningSettings(tunableop_enabled=True), wait=again)
            except ReflopError as e:
                if not again or not getattr(e, "tuning_refused", False):
                    raise
                # The Owner took tuning away since: the program goes on
                # without TunableOp, as the old worker already did.
                if pinned_on:
                    warnings.warn("reFLOP: TunableOp is off in the new worker although PYTORCH_TUNABLEOP_ENABLED=1 "
                                  "keeps is_enabled() True; it is on again after the next reflop.recover() or "
                                  f"reflop.resume() once the Owner allows tuning again: {e}", stacklevel=2)
                else:
                    with _P.lock:  # is_enabled() says what the worker does
                        _P.values["tunableop_enabled"] = False
                    warnings.warn("reFLOP: TunableOp is off in the new worker; call torch.cuda.tunable.enable(True) "
                                  f"once the Owner allows tuning again: {e}", stacklevel=2)
    except BaseException:
        sess.tuning_ready = False  # the next use asks again
        raise
    if files and _usable(sess):
        for path in files:
            _read_quietly(sess, path)


def _session(open_session):
    sess = open_session()
    if sess is not None and not sess.tuning_ready:
        ready(sess)
    return sess


def _first_use(sess) -> None:
    """TunableOp's first use in this process: fix the results file's name
    and read it, as PyTorch does when its first TunableOp runs."""
    with _P.lock:
        if _P.resolved is not None:
            return
        name = _P.filename
        if not name:
            env = os.environ.get("PYTORCH_TUNABLEOP_FILENAME")
            name = _with_ordinal(env or "tunableop_results.csv")
        _P.resolved = name
        # PyTorch reads no results while it records untuned GEMMs.
        recording = _P.value("tunableop_record_untuned")
    if os.path.isfile(name) and not recording:
        _read_quietly(sess, name)


def _read_quietly(sess, path: str) -> None:
    """A read PyTorch makes on its own: unsigned records are skipped, and
    a file reFLOP cannot read is reported, not raised."""
    try:
        _read(sess, "torch.cuda.tunable.enable", path, auto=True)
    except ReflopError as e:
        warnings.warn(f"reFLOP did not read the TunableOp results in {path}: {e}", stacklevel=4)


def _check_bool(api: str, v) -> bool:
    if not isinstance(v, bool):
        raise TypeError(f"{api} expects a bool, but got {type(v).__name__}")
    return v


def _check_int(api: str, v) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise TypeError(f"{api} expects an int, but got {type(v).__name__}")
    if not -_INT32 <= v < _INT32:
        raise RuntimeError("Overflow when unpacking long")
    return v


# ------------------------------------------------------------- results files


def _parse(api: str, path: str):
    size = os.path.getsize(path)
    if size > FILE_MAX:
        raise ReflopError(f"{api}: {path} is over {FILE_MAX >> 20} MiB, more than reFLOP reads")
    validators, records = [], []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f.read().splitlines():
            parts = line.split(",")
            if parts[0] == "Validator":
                if len(parts) >= 3:
                    validators.append(cpb.TunableOpValidator(key=parts[1], value=",".join(parts[2:])))
                continue
            if len(parts) not in (3, 4):
                continue  # PyTorch skips lines it cannot read
            try:
                ms = float(parts[3]) if len(parts) == 4 else 0.0
            except ValueError:
                continue
            records.append(cpb.TunableOpResult(op_signature=parts[0], params_signature=parts[1],
                                               solution=parts[2], time_ms=ms))
    if len(records) > RECORDS_MAX or len(validators) > VALIDATORS_MAX:
        raise ReflopError(f"{api}: {path} has more than {RECORDS_MAX} results, more than reFLOP reads")
    macs = []
    sig = path + SIG_SUFFIX
    if os.path.isfile(sig) and os.path.getsize(sig) <= SIG_MAX:
        with open(sig, encoding="ascii", errors="replace") as f:
            lines = f.read().splitlines()
        if lines and lines[0] == SIG_HEADER:
            for line in lines[1:RECORDS_MAX + 1]:
                try:
                    mac = bytes.fromhex(line)
                except ValueError:
                    continue
                if len(mac) == 32:
                    macs.append(mac)
    return validators, records, macs


def _read(sess, api: str, path: str, auto: bool) -> bool:
    try:
        validators, records, macs = _parse(api, path)
    except OSError:
        return False  # PyTorch: a file it cannot open reads as False
    try:
        r = state._request(sess, S.OP_READ_TUNABLEOP_RESULTS, tunableop_validators=validators,
                           tunableop_results=records, tunableop_macs=macs, tunableop_skip_unsigned=auto)
    except ReflopError as e:
        if getattr(e, "code", None) != cpb.ERROR_PERMISSION_DENIED:
            raise
        raise ReflopError(f"{api}: {path}: {getattr(e, 'message', e)}. reFLOP loads the results its Owner's "
                          f"workers found for you, signed in {os.path.basename(path)}{SIG_SUFFIX} beside them, "
                          "and records with the Default solution") from None
    if r.tunableop_read:
        refused = set(r.tunableop_refused_records)
        with _P.lock:
            # Skipped records are not loaded: tuned again, they count as new.
            _P.loaded.update((x.op_signature, x.params_signature) for i, x in enumerate(records) if i not in refused)
            if path not in _P.read_from:
                _P.read_from.append(path)
    if r.tunableop_refused:
        warnings.warn(f"reFLOP loaded no solution for {r.tunableop_refused} TunableOp results in {path}: the "
                      f"Owner's workers did not find them for you (no matching {SIG_SUFFIX} entry), so TunableOp "
                      "tunes those GEMMs again", stacklevel=3)
    return bool(r.tunableop_read)


def _checked(r: cpb.SessionRuntimeReply) -> cpb.SessionRuntimeReply:
    """r, whose TunableOp results the server sent, if TunableOp could have
    written them. They go into files that PyTorch reads back, a field or a
    line each, so anything else is refused (ADR-193)."""
    ok = (len(r.tunableop_results) <= RECORDS_MAX and len(r.tunableop_validators) <= VALIDATORS_MAX
          and sum(len(x) + 1 for x in r.tunableop_untuned) <= UNTUNED_MAX
          and all(_FIELD.fullmatch(v.key) and _LINE.fullmatch(v.value) for v in r.tunableop_validators)
          and all(_FIELD.fullmatch(x.op_signature) and _FIELD.fullmatch(x.params_signature)
                  and _FIELD.fullmatch(x.solution) for x in r.tunableop_results)
          and all(_LINE.fullmatch(x) for x in r.tunableop_untuned))
    if not ok:
        raise ReflopError("the server sent TunableOp results that TunableOp does not write")
    return r


def _write_results(path: str, r: cpb.SessionRuntimeReply) -> None:
    lines = [f"Validator,{v.key},{v.value}\n" for v in r.tunableop_validators]
    lines += [f"{x.op_signature},{x.params_signature},{x.solution},{x.time_ms:.6g}\n" for x in r.tunableop_results]
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    macs = [x.mac.hex() for x in r.tunableop_results if len(x.mac) == 32]
    with open(path + SIG_SUFFIX, "w", encoding="ascii") as f:
        f.write(SIG_HEADER + "\n")
        f.writelines(m + "\n" for m in macs)


def at_exit(sess) -> None:
    """When the process ends, before its session closes: write the results
    file if TunableOp found new results, and append the GEMMs it recorded
    untuned, as PyTorch does in a process with CUDA."""
    with _P.lock:
        ref = _P.session
        used, recorded, loaded = _P.used, _P.recorded, set(_P.loaded)
        name = _P.filename or _P.resolved or _with_ordinal("tunableop_results.csv")
    if ref is None or ref() is not sess or not (used or recorded) or not _usable(sess):
        return
    # Within the exit budget, and sending no queued work: what runs is
    # whatever the program's end left running.
    r = _checked(state._request(sess, S.OP_GET_TUNABLEOP_RESULTS, flush=False, timeout=EXIT_TIMEOUT_S))
    if used and any((x.op_signature, x.params_signature) not in loaded for x in r.tunableop_results):
        _write_results(name, r)
    # In-process, the worker is this process: PyTorch appended them itself.
    from .connection import LocalConnection

    if recorded and r.tunableop_untuned and not isinstance(sess.conn, LocalConnection):
        untuned = _with_ordinal(os.environ.get("PYTORCH_TUNABLEOP_UNTUNED_FILENAME") or "tunableop_untuned.csv")
        with open(untuned, "a", encoding="utf-8") as f:
            f.writelines(line + "\n" for line in r.tunableop_untuned)


def at_exit_hook(sess) -> None:
    try:
        at_exit(sess)
    except Exception as e:  # noqa: BLE001 - best effort at exit, as PyTorch's own write
        sys.stderr.write(f"reflop: could not write the TunableOp results: {sanitize(str(e))}\n")


# ----------------------------------------------------------------- bindings


class _DimsMask:
    """The handle push_dynamic_dims_mask returns (PyTorch's is a capsule)."""

    __slots__ = ("bits",)

    def __init__(self, bits: int) -> None:
        self.bits = bits


def install(target_session, open_session) -> None:
    from . import session as _session_mod

    table = bindings(target_session, open_session)
    for name, fn in table.items():
        setattr(torch._C, name, fn)
    # torch.backends.cudnn.benchmark_limit holds the bindings it found at
    # import, and exists only where cuDNN was available then.
    from torch.backends import ContextProp

    cudnn_module = type(torch.backends.cudnn)
    if cudnn_module.__name__ == "CudnnModule":
        cudnn_module.benchmark_limit = ContextProp(table["_cuda_get_cudnn_benchmark_limit"],
                                                   table["_cuda_set_cudnn_benchmark_limit"])
    _session_mod.exit_hooks.append(at_exit_hook)


def bindings(target_session, open_session) -> dict:
    """The torch._C bindings, by name, acting on the session target_session
    opens (open_session: the one open, or None)."""

    def worker_values(api: str) -> cpb.TuningSettings:
        sess = target_session()
        _need(sess, api)
        if not sess.tuning_ready:
            ready(sess)
        if sess.tuning_values is None:
            r = _checked(state._request(sess, S.OP_GET_TUNING, flush=False))
            sess.tuning_values = r.tuning
            sess.tuning_validators = tuple((v.key, v.value) for v in r.tunableop_validators)
        return sess.tuning_values

    def setting(api: str, field: str, value) -> None:
        """Keep value for field and give it to the open session's worker,
        after the ops queued so far. A pinned field keeps its pin."""
        sess = _session(open_session)  # first: a session made ready now gets the earlier settings
        with _P.lock:
            _P.values[field] = value
            pinned = field in _P.pinned()
        if pinned or sess is None:
            return
        _need(sess, api)
        _send(sess, cpb.TuningSettings(**{field: value}))

    def switch(field: str, api: str):
        def set_value(val):
            setting(api, field, _check_bool(api, val))
            if field == "tunableop_record_untuned" and _P.value(field):
                _P.recorded = True

        def is_enabled():
            v = _P.value(field)
            return _BOOL_DEFAULTS[field] if v is None else bool(v)

        return set_value, is_enabled

    def enable(val):
        _check_bool(_ENABLE_API, val)
        with _P.lock:
            before = _P.values.get("tunableop_enabled")
            _P.values["tunableop_enabled"] = val
            pinned = "tunableop_enabled" in _P.pinned()
        if pinned:
            return
        if not val:
            sess = _session(open_session)
            if _cuda(sess, _ENABLE_API):
                _send(sess, cpb.TuningSettings(tunableop_enabled=False))
            return
        try:
            sess = target_session()  # the Owner's allowance is checked now
            if not sess.tuning_ready:
                ready(sess)  # sends this setting with the rest
            else:
                _turn_on(sess, _ENABLE_API, cpb.TuningSettings(tunableop_enabled=True))
        except BaseException:
            # Raised before the worker took it (_turn_on raises nothing after).
            with _P.lock:
                if before is None:
                    _P.values.pop("tunableop_enabled", None)
                else:
                    _P.values["tunableop_enabled"] = before
            raise

    def number(field: str, api: str):
        def set_value(val):
            setting(api, field, _check_int(api, val))

        def get_value():
            v = _P.value(field)
            if v is not None:
                return int(v)
            t = worker_values(api)
            return int(getattr_field(t, field))

        return set_value, get_value

    def set_rotating(size):
        setting("torch.cuda.tunable.set_rotating_buffer_size", "tunableop_rotating_buffer_mb",
                _check_int("torch.cuda.tunable.set_rotating_buffer_size", size))

    def get_rotating():
        # In bytes, which the worker computes (a negative size means its GPU's L2 cache).
        return int(worker_values("torch.cuda.tunable.get_rotating_buffer_size").tunableop_rotating_buffer_bytes)

    def set_tolerances(enable_check, atol=1e-5, rtol=1e-5):
        api = "torch.cuda.tunable.set_numerical_check_tolerances"
        enable_check = _check_bool(api, enable_check)
        atol, rtol = float(atol), float(rtol)
        if not (atol > 0 and rtol > 0):  # PyTorch's check, before anything is kept
            raise RuntimeError(f"Numerical check tolerances must be positive. Got atol={atol:g}, rtol={rtol:g}")
        sess = _session(open_session)
        with _P.lock:
            _P.values["tunableop_atol"], _P.values["tunableop_rtol"] = atol, rtol
            _P.values["tunableop_numerical_check"] = enable_check
            if "tunableop_numerical_check" in _P.pinned():
                enable_check = True
        if sess is None:
            return
        _need(sess, api)
        _send(sess, cpb.TuningSettings(tunableop_numerical_check=enable_check, tunableop_atol=atol,
                                           tunableop_rtol=rtol))

    def set_filename(filename, insert_device_ordinal=False):
        api = "torch.cuda.tunable.set_filename"
        if not isinstance(filename, str):
            raise TypeError(f"{api} expects a str, but got {type(filename).__name__}")
        _check_bool(api, insert_device_ordinal)
        with _P.lock:
            _P.filename = _with_ordinal(filename) if insert_device_ordinal else filename
            # PyTorch reads its file at the first GEMM, after any name set
            # since enable(): if the file read at enable() was not there,
            # read this one instead.
            again = _P.resolved is not None and _P.resolved not in _P.read_from and _P.resolved != _P.filename
            if again:
                _P.resolved = None
        sess = open_session() if again else None
        if sess is not None and _usable(sess):
            _first_use(sess)
        elif again:
            with _P.lock:
                _P.resolved = None

    def get_filename():
        with _P.lock:
            return _P.filename or _P.resolved or ""

    def get_results():
        sess = _session(open_session)
        if not _cuda(sess, "torch.cuda.tunable.get_results"):
            return ()
        r = _checked(state._request(sess, S.OP_GET_TUNABLEOP_RESULTS))
        return tuple((x.op_signature, x.params_signature, x.solution, x.time_ms) for x in r.tunableop_results)

    def get_validators():
        worker_values("torch.cuda.tunable.get_validators")
        return target_session().tuning_validators

    def read_file(filename):
        api = "torch.cuda.tunable.read_file"
        if not isinstance(filename, str):
            raise TypeError(f"{api} expects a str, but got {type(filename).__name__}")
        if not filename:
            return False
        sess = target_session()
        _need(sess, api)
        if not sess.tuning_ready:
            ready(sess)
        return _read(sess, api, filename, auto=False)

    def clear_all():
        sess = _session(open_session)
        with _P.lock:
            _P.loaded.clear()
            _P.read_from.clear()  # a new worker does not get them back either
        if _cuda(sess, "torch.cuda.tunable._clear_all"):
            state._request(sess, S.OP_CLEAR_TUNABLEOP_RESULTS, wait=False)

    def push_mask(bits):
        api = "torch.cuda.tunable.dynamic_dims_mask"
        bits = _check_int(api, bits)
        if not 0 <= bits <= DIMS_MASK_MAX:
            raise RuntimeError(f"{api}: a dynamic dims mask is in [0, {DIMS_MASK_MAX}], got {bits}")
        sess = _session(open_session)
        with _P.lock:
            _P.masks.append(bits)
            top = _P.masks[-1]
        _send_mask(sess, top)
        return _DimsMask(bits)

    def pop_mask(handle):
        if not isinstance(handle, _DimsMask):
            raise TypeError("pop_dynamic_dims_mask expects the handle push_dynamic_dims_mask returned")
        sess = _session(open_session)
        with _P.lock:
            if _P.masks:  # PyTorch pops whichever mask is on top
                _P.masks.pop()
            top = _P.masks[-1] if _P.masks else 0
        _send_mask(sess, top)

    def _send_mask(sess, top: int) -> None:
        if not _cuda(sess, "torch.cuda.tunable.dynamic_dims_mask"):
            return
        _send(sess, cpb.TuningSettings(tunableop_dynamic_dims_mask=top))

    def workspace(field: str, reset: str, api: str):
        def set_size(size):
            size = index(size)
            if not 0 <= size < 1 << 62:
                raise RuntimeError(f"{api}: a workspace of {size} bytes is not valid")
            setting(api, field, size)

        def get_size():
            v = _P.value(field)
            return int(v) if v is not None else int(getattr_field(worker_values(api), field))

        def reset_size():
            sess = _session(open_session)
            with _P.lock:
                _P.values.pop(field, None)
            if not _cuda(sess, api):
                return
            _send(sess, cpb.TuningSettings(**{reset: True}))

        return set_size, get_size, reset_size

    enable_tuning, tuning_enabled = switch("tunableop_tuning", "torch.cuda.tunable.tuning_enable")
    enable_record, record_enabled = switch("tunableop_record_untuned", "torch.cuda.tunable.record_untuned_enable")
    enable_wildcard, wildcard_enabled = switch("tunableop_wildcard_fallback",
                                               "torch.cuda.tunable.wildcard_fallback_enable")
    _, is_enabled = switch("tunableop_enabled", _ENABLE_API)
    set_duration, get_duration = number("tunableop_max_tuning_duration_ms",
                                        "torch.cuda.tunable.set_max_tuning_duration")
    set_iterations, get_iterations = number("tunableop_max_tuning_iterations",
                                            "torch.cuda.tunable.set_max_tuning_iterations")
    set_algos, get_algos = number("tunableop_cublaslt_algo_count",
                                  "torch.cuda.tunable.set_cublaslt_requested_algo_count")
    set_limit, get_limit = number("cudnn_benchmark_limit", "torch.backends.cudnn.benchmark_limit")
    set_ws, get_ws, reset_ws = workspace("cublas_workspace_bytes", "reset_cublas_workspace",
                                         "torch._C._cuda_setCublasWorkspaceSize")
    set_lt, get_lt, reset_lt = workspace("cublaslt_workspace_bytes", "reset_cublaslt_workspace",
                                         "torch._C._cuda_setCublasLtWorkspaceSize")

    def set_empty_cache(val):
        setting("torch._C._cudnn_set_conv_benchmark_empty_cache", "conv_benchmark_empty_cache",
                _check_bool("torch._C._cudnn_set_conv_benchmark_empty_cache", val))

    def get_empty_cache():
        v = _P.value("conv_benchmark_empty_cache")
        if v is not None:
            return bool(v)
        return bool(worker_values("torch._C._cuda_get_conv_benchmark_empty_cache").conv_benchmark_empty_cache)

    table = {
        "_cuda_tunableop_enable": enable,
        "_cuda_tunableop_is_enabled": is_enabled,
        "_cuda_tunableop_tuning_enable": enable_tuning,
        "_cuda_tunableop_tuning_is_enabled": tuning_enabled,
        "_cuda_record_untuned_enable": enable_record,
        "_cuda_record_untuned_is_enabled": record_enabled,
        "_cuda_tunableop_wildcard_fallback_enable": enable_wildcard,
        "_cuda_tunableop_wildcard_fallback_is_enabled": wildcard_enabled,
        "_cuda_tunableop_set_max_tuning_duration": set_duration,
        "_cuda_tunableop_get_max_tuning_duration": get_duration,
        "_cuda_tunableop_set_max_tuning_iterations": set_iterations,
        "_cuda_tunableop_get_max_tuning_iterations": get_iterations,
        "_cuda_tunableop_set_cublaslt_requested_algo_count": set_algos,
        "_cuda_tunableop_get_cublaslt_requested_algo_count": get_algos,
        "_cuda_tunableop_set_rotating_buffer_size": set_rotating,
        "_cuda_tunableop_get_rotating_buffer_size": get_rotating,
        "_cuda_tunableop_set_numerical_check_tolerances": set_tolerances,
        "_cuda_tunableop_set_filename": set_filename,
        "_cuda_tunableop_get_filename": get_filename,
        "_cuda_tunableop_get_results": get_results,
        "_cuda_tunableop_get_validators": get_validators,
        "_cuda_tunableop_read_file": read_file,
        "_cuda_tunableop_clear_all": clear_all,
        "_cuda_tunableop_push_dynamic_dims_mask": push_mask,
        "_cuda_tunableop_pop_dynamic_dims_mask": pop_mask,
        "_cuda_getCublasWorkspaceSize": get_ws,
        "_cuda_setCublasWorkspaceSize": set_ws,
        "_cuda_resetCublasWorkspaceSize": reset_ws,
        "_cuda_getCublasLtWorkspaceSize": get_lt,
        "_cuda_setCublasLtWorkspaceSize": set_lt,
        "_cuda_resetCublasLtWorkspaceSize": reset_lt,
        "_cuda_get_cudnn_benchmark_limit": get_limit,
        "_cuda_set_cudnn_benchmark_limit": set_limit,
        "_cuda_get_conv_benchmark_empty_cache": get_empty_cache,
        "_cudnn_set_conv_benchmark_empty_cache": set_empty_cache,
    }
    for name, fn in table.items():
        fn.__name__ = fn.__qualname__ = name
    return table


def getattr_field(t: cpb.TuningSettings, field: str):
    """A TuningSettings field by one of this module's own names."""
    return {
        "tunableop_max_tuning_duration_ms": t.tunableop_max_tuning_duration_ms,
        "tunableop_max_tuning_iterations": t.tunableop_max_tuning_iterations,
        "tunableop_cublaslt_algo_count": t.tunableop_cublaslt_algo_count,
        "cudnn_benchmark_limit": t.cudnn_benchmark_limit,
        "cublas_workspace_bytes": t.cublas_workspace_bytes,
        "cublaslt_workspace_bytes": t.cublaslt_workspace_bytes,
    }[field]


def reapply(sess) -> None:
    """A new worker took over the session (reflop.recover, reflop.resume)."""
    ref = _P.session
    if ref is not None and ref() is sess:
        ready(sess, again=True)
