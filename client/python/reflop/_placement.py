# SPDX-License-Identifier: Apache-2.0
"""Placement policy (PLAN.md §13.3). Granularity is a tensor or a trace,
never a single op."""

from __future__ import annotations

import contextlib
import threading

from . import _backward
from ._files import open_regular
from .errors import ReflopError

_state = threading.local()
MODES = ("auto", "remote", "local", "remote-cpu")


def mode() -> str:
    m = getattr(_state, "mode", None)
    if m is not None:
        return m
    # PyTorch runs backward on its own thread: there, the mode of the thread
    # that called backward() (ADR-053).
    c = _backward.context()
    return c.mode if c is not None else "auto"


@contextlib.contextmanager
def override(m: str):
    if m not in MODES:
        raise ValueError(f"placement must be one of {MODES}")
    prev = getattr(_state, "mode", None)  # not mode(): keep a carried mode out of this thread's state
    _state.mode = m
    try:
        yield
    finally:
        if prev is None:
            del _state.mode
        else:
            _state.mode = prev


# Cost model (§13.3): t_local = F / P_local; t_remote = F / P_server + bytes /
# bandwidth + RTT. These defaults describe a LAN and a mid-range GPU; the
# local speed and the round-trip time measured by `reflop init` replace them
# for the server it measured (see _measured). Hysteresis: local execution
# must win by HYSTERESIS to be chosen.
P_LOCAL = 5e10
P_SERVER = 2e13
BANDWIDTH = 1e8
RTT = 1e-3
HYSTERESIS = 4.0

MEASUREMENTS = ".reflop.toml"  # in the working directory, where `reflop init` writes it
MAX_MEASUREMENTS = 64 << 10  # bytes; what `reflop init` writes is a few hundred
_measured_cache: dict = {}


def read_measurements(path: str = MEASUREMENTS) -> dict | None:
    """The usable values in a `reflop init` file: {"server", "p_local",
    "rtt"}, each None when missing or not a finite number in range (local
    speed above 0, round trip 0 or more). None when there is no file, or it is
    a symbolic link, not a regular file or over MAX_MEASUREMENTS (ADR-192)."""
    import math

    try:
        import tomllib  # Python 3.11+; on 3.10 the defaults apply
    except ImportError:
        return None
    try:
        with open_regular(path) as f:
            raw = f.read(MAX_MEASUREMENTS + 1)
        if len(raw) > MAX_MEASUREMENTS:
            return None
        d = tomllib.loads(raw.decode())
    except (OSError, ValueError, ReflopError, RecursionError):
        return None

    def number(key, lo, strict):
        v = d.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return None
        return float(v) if (v > lo if strict else v >= lo) else None

    rtt_ms = number("rtt_ms", 0, strict=False)
    server = d.get("server")
    return {"server": server if isinstance(server, str) else None, "p_local": number("local_flops", 0, strict=True),
            "rtt": None if rtt_ms is None else rtt_ms / 1000}


def _measured() -> dict | None:
    """read_measurements() of the working directory's file, read once."""
    if "m" not in _measured_cache:
        _measured_cache["m"] = read_measurements()
    return _measured_cache["m"]


def constants(server: str | None = None) -> tuple[float, float]:
    """(P_LOCAL, RTT) for a session on the pairing named server: measured
    values when the file was written for that pairing (or names none)."""
    m = _measured()
    if not m or (m["server"] is not None and server is not None and m["server"] != server):
        return P_LOCAL, RTT
    return m["p_local"] or P_LOCAL, RTT if m["rtt"] is None else m["rtt"]


def prefer_local(flops: float, remote_bytes: int, local_bytes: int, server: str | None = None) -> bool:
    """For an op mixing client tensors and server tensors: run it locally
    (fetching remote_bytes) instead of remotely (uploading local_bytes)?"""
    p_local, rtt = constants(server)
    t_local = flops / p_local + remote_bytes / BANDWIDTH + rtt
    t_remote = flops / P_SERVER + local_bytes / BANDWIDTH
    return t_local * HYSTERESIS < t_remote
