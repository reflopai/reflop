# SPDX-License-Identifier: Apache-2.0
"""Explicit generators of a reFLOP session (ADR-171).

torch.Generator(device="cuda") under reflop run, and torch.Generator(
device=<reflop device>), make a generator of the session's worker: a real
generator on its device, so random ops given it draw the numbers they
would draw from the same generator on a GPU of the Guest's own.

PyTorch hands a backend's dispatch a generator as a new Python wrapper of
the same C++ generator, so nothing set on the object reaches it. The
object is therefore a CPU torch.Generator whose own seed is the worker
generator's id, a random 63-bit number: any wrapper of it names it. Its
Python methods (manual_seed, get_state, ...) are the worker's; the CPU
state behind it is never used for numbers.

A generator the program drops is released on the Owner with the next
frees, after the work that used it (a trace keeps the object). After
reflop.recover() or reflop.resume() the new worker keeps the states a
checkpoint holds and makes the others again from their seeds.
"""

from __future__ import annotations

import secrets
import threading
import weakref
from operator import index

import torch

from . import _session_state as state
from ._pb import compute_pb2 as cpb
from .errors import ReflopError, ReflopRemoteError

S = cpb.SessionRuntime
A = cpb.GeneratorRequest
CAPABILITY = "session_generators"
VERSION = state.OWNER_ALLOW_VERSION  # the first reflopd with explicit generators
GENERATORS_MAX = 1024  # the worker's
RELEASE_MAX = GENERATORS_MAX
_U64 = (1 << 64) - 1
_BASE = torch._C.Generator

_live: weakref.WeakValueDictionary = weakref.WeakValueDictionary()  # id -> RemoteGenerator
_lock = threading.Lock()


class Generators:
    """A session's explicit generators."""

    def __init__(self) -> None:
        self.ids: set = set()  # made on this session's worker
        self.dropped: list = []  # to release there
        self.releasing: set = set()


def _of(sess) -> Generators:
    g = sess.generators
    if g is None:
        g = sess.generators = Generators()
    return g


def holds(sess) -> bool:
    """Whether the session has generators made or to release (the frees hook)."""
    g = sess.generators
    return g is not None and bool(g.ids or g.dropped or g.releasing)


def _new_id() -> int:
    with _lock:
        while True:
            n = secrets.randbits(63)
            if n and n not in _live:
                return n


def _request(sess, action: int, *, wait: bool, flush: bool = True, then=None, **fields):
    """A generator request after the ops queued so far, the generators the
    program dropped released first. A value PyTorch refuses on the worker
    is PyTorch's RuntimeError here. `then` runs under the same lock, so the
    Guest's own record changes in the order of the requests."""
    state._confirm_guards(sess)
    with sess.lock:
        g = _of(sess)
        if g.dropped:
            release(sess)
        try:
            r = state._request(sess, S.OP_GENERATOR, flush=flush, wait=wait,
                               generator=cpb.GeneratorRequest(action=action, **fields))
        except ReflopRemoteError as e:
            if e.code == cpb.ERROR_BINDING and wait:
                raise RuntimeError(e.message) from None
            raise
        if then is not None:
            then()
        return r


def release(sess) -> None:
    """Release the generators the program dropped; one the Owner refused goes
    back on the list. The caller holds the lock."""
    g = sess.generators
    n = len(g.dropped)
    ids = g.dropped[:n]
    del g.dropped[:n]
    for k in range(0, len(ids), RELEASE_MAX):
        batch = ids[k:k + RELEASE_MAX]
        g.releasing.update(batch)
        try:
            fut = sess.conn.request(cpb.Envelope(session_runtime=S(op=S.OP_GENERATOR, released_generators=batch)))
        except BaseException:
            g.releasing.difference_update(batch)
            g.dropped.extend(ids[k:])
            raise

        def done(f, batch=batch):
            g.releasing.difference_update(batch)
            if f.exception() is None:
                g.ids.difference_update(batch)
            else:
                g.dropped.extend(batch)  # appends only: safe from the reader thread

        fut.add_done_callback(done)
        sess._track(fut, "free")


def _dropped(sess_ref, n: int) -> None:
    sess = sess_ref()
    g = sess.generators if sess is not None else None
    if g is not None and n in g.ids:
        g.dropped.append(n)


def _hooks(sess) -> None:
    from ._shim_memory import update_hooks

    update_hooks(sess)  # the frees hook releases dropped generators


def reapply(sess) -> None:
    """A new worker took over the session: it keeps the generator states a
    checkpoint restored and makes the other live generators from their
    seeds; any other is dropped."""
    g = sess.generators
    if g is None or CAPABILITY not in sess.caps.capabilities:
        return
    g.dropped.clear()
    g.releasing.clear()
    live = [(n, gen) for n, gen in list(_live.items()) if gen._sess() is sess]
    g.ids = {n for n, _ in live}
    # Answered, so a refusal fails the recovery instead of a later op. The
    # answer has each one's seed now (a restored state's own): the seed a
    # later recovery remakes it from. Restored generators no longer share a
    # state, so neither do their seeds.
    r = state._request(sess, S.OP_GENERATOR, flush=False, wait=True, generator=cpb.GeneratorRequest(
        action=A.ACTION_SYNC, live=[n for n, _ in live], live_seeds=[gen._box[0] for _, gen in live]))
    if len(r.live_seeds) == len(live):
        for (_, gen), s in zip(live, r.live_seeds, strict=True):
            gen._box = [int(s)]


def make(sess, shown: torch.device, api: str) -> RemoteGenerator:
    """A new generator of the session, shown as device `shown`."""
    if CAPABILITY not in sess.caps.capabilities:
        from ._torch_compat import DeviceGeneratorError  # also a NotImplementedError, as before

        raise DeviceGeneratorError(f"{api} needs reflopd {VERSION} or newer on the Owner")
    return RemoteGenerator._made(sess, shown, None, None)


def arg(sess, v) -> RemoteGenerator:
    """The generator object v names, for a graph argument of an op on sess
    (trace.ArgEncoder): v is the wrapper PyTorch's dispatch hands over."""
    if isinstance(v, _BASE):
        gen = _live.get(_BASE.initial_seed(v))
        if gen is not None:
            if gen._sess() is not sess:
                raise ReflopError("this generator belongs to another reFLOP session")
            return gen
        # Natively a CUDA op refuses another device's generator.
        raise RuntimeError(f"Expected a 'cuda' device type for generator but found '{v.device.type}' (a reFLOP "
                           "op takes a generator made with torch.Generator(device=\"cuda\") under reflop run, or "
                           "with the reflop device)")
    raise TypeError(f"expected a torch.Generator, got {type(v).__name__}")


def is_remote(v) -> bool:
    """Whether v (any wrapper) is a reFLOP session generator."""
    return isinstance(v, _BASE) and _BASE.initial_seed(v) in _live


def _seed_value(seed) -> int:
    v = index(seed)
    if not -(1 << 63) <= v <= _U64:
        raise RuntimeError("Overflow when unpacking long")
    return v & _U64


_DEFAULT_SEED = 67280421310721  # PyTorch's default seed


class RemoteGenerator(_BASE):
    """A generator of a reFLOP session's worker (ADR-171)."""

    @classmethod
    def _made(cls, sess, shown, action, source):
        """A new generator: seeded with the default seed (action None), or
        made by action (CLONE_STATE, GRAPHSAFE_GET_STATE) from source."""
        n = _new_id()
        self = _BASE.__new__(cls, device="cpu")
        _BASE.manual_seed(self, n)  # the id, which every wrapper reads back
        self._id = n
        self._sess = weakref.ref(sess)
        self._shown = shown
        # The seed a new worker makes it from after a recovery, when no
        # checkpoint holds its state (reapply); initial_seed() reads the
        # worker's. Generators that share a state (graphsafe_get_state)
        # share it: a box. Set under the lock, in request order.
        self._box = [_DEFAULT_SEED]
        state._confirm_guards(sess)
        with sess.lock:
            # The worker's bound, kept here too: a construction the worker
            # refused would make every later sync of the table fail. The
            # check and the reservation are one step under the lock.
            g = _of(sess)
            if len(g.ids) - len(g.releasing) - len(g.dropped) >= GENERATORS_MAX:
                raise RuntimeError(f"a reFLOP session holds at most {GENERATORS_MAX} generators: drop some first")
            g.ids.add(n)
            _live[n] = self
        try:
            if source is None:
                _request(sess, A.ACTION_CREATE, wait=False, flush=False, id=n, seed=_DEFAULT_SEED)
            else:
                # Answered: PyTorch refuses some generators these at once
                # (a CPU generator has no graph-safe state).
                def take():
                    if action == A.ACTION_GRAPHSAFE_GET_STATE:
                        self._box = source._box  # the same state
                    else:
                        self._box = [source._box[0]]

                _request(sess, action, wait=True, id=source._id, other=n, then=take)
        except BaseException:
            with sess.lock:
                g.ids.discard(n)
                _live.pop(n, None)
            raise
        weakref.finalize(self, _dropped, self._sess, n)
        _hooks(sess)
        return self

    def _session(self):
        sess = self._sess()
        if sess is None:
            raise ReflopError("this generator's reFLOP session is closed")
        return sess

    @property
    def device(self):
        return self._shown

    def manual_seed(self, seed):
        s = _seed_value(seed)
        # In order with the ops queued so far: they draw from the old state.
        _request(self._session(), A.ACTION_MANUAL_SEED, wait=False, id=self._id, seed=s,
                 then=lambda: self._box.__setitem__(0, s))
        return self

    def seed(self):
        s = secrets.randbits(64)
        self.manual_seed(s)
        return s

    def initial_seed(self):
        # The seed is the first 8 bytes of a CUDA or CPU generator's state:
        # read from the worker, it is right after set_state, a graph-safe
        # share or a checkpoint recovery too.
        return int.from_bytes(bytes(self.get_state()[:8].tolist()), "little")

    def get_state(self):
        r = _request(self._session(), A.ACTION_GET_STATE, wait=True, id=self._id)
        if not 0 < len(r.generator_state) <= state.RNG_STATE_MAX:
            raise ReflopError(f"the reFLOP Owner sent a generator state of {len(r.generator_state)} bytes")
        return torch.frombuffer(bytearray(r.generator_state), dtype=torch.uint8)

    def set_state(self, new_state):
        if not isinstance(new_state, torch.Tensor) or new_state.dtype != torch.uint8:
            raise TypeError(f"expected a torch.ByteTensor, but got {type(new_state).__name__}")
        raw = bytes(new_state.detach().cpu().reshape(-1).tolist())  # numpy is optional
        _request(self._session(), A.ACTION_SET_STATE, wait=True, id=self._id, state=raw,
                 then=lambda: self._box.__setitem__(0, int.from_bytes(raw[:8], "little")))
        return self

    def get_offset(self):
        return _request(self._session(), A.ACTION_GET_OFFSET, wait=True, id=self._id).generator_offset

    def set_offset(self, offset):
        o = index(offset)
        if not 0 <= o <= _U64:
            raise RuntimeError("Overflow when unpacking long")
        _request(self._session(), A.ACTION_SET_OFFSET, wait=True, id=self._id, offset=o)
        return self

    def clone_state(self):
        return RemoteGenerator._made(self._session(), self._shown, A.ACTION_CLONE_STATE, self)

    def graphsafe_get_state(self):
        return RemoteGenerator._made(self._session(), self._shown, A.ACTION_GRAPHSAFE_GET_STATE, self)

    def graphsafe_set_state(self, state):
        if not isinstance(state, RemoteGenerator) or state._sess() is not self._sess():
            raise RuntimeError("graphsafe_set_state takes a generator of the same reFLOP session")
        _request(self._session(), A.ACTION_GRAPHSAFE_SET_STATE, wait=False, id=self._id, other=state._id,
                 then=lambda: setattr(self, "_box", state._box))
        return self

    def philox_state(self, increment):
        inc = index(increment)
        if not 0 <= inc <= _U64:
            raise RuntimeError("increment must be non-negative and at most 2**64 - 1")
        r = _request(self._session(), A.ACTION_PHILOX_STATE, wait=True, id=self._id, offset=inc)

        def i64(u):
            return torch.tensor([u - (1 << 64) if u >= 1 << 63 else u], dtype=torch.int64)

        return i64(r.generator_seed), i64(r.generator_offset), torch.zeros(1, dtype=torch.int64)

    def __reduce__(self):
        raise TypeError("a reFLOP generator cannot be pickled: its state is on the Owner (use get_state())")

    def __repr__(self) -> str:
        return f"<torch.Generator on {self._shown} (reFLOP)>"


for _name in ("manual_seed", "seed", "initial_seed", "get_state", "set_state", "get_offset", "set_offset",
              "clone_state", "graphsafe_get_state", "graphsafe_set_state", "philox_state"):
    _native = getattr(_BASE, _name, None)
    if _native is None:
        delattr(RemoteGenerator, _name)  # absent from this PyTorch
    elif _native.__doc__:
        getattr(RemoteGenerator, _name).__doc__ = _native.__doc__
del _name, _native
