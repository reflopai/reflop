# SPDX-License-Identifier: Apache-2.0
"""torch.cuda's allocator resets, cache and RNG state under reflop run (ADR-158).

PyTorch's own Python functions (reset_peak_memory_stats, empty_cache,
get_allocator_backend, get_rng_state_all and the rest) stay in place. They
call the torch._C bindings defined here, which act on the logical CUDA
device's session worker (_session_state). Without an open session there is
nothing to reset or empty, as in PyTorch before CUDA is initialized. The
allocator statistics stay unsupported (_shim_unsupported): each read would
be a round trip to the Owner.
"""

from __future__ import annotations

import torch

from . import _session_state as state
from ._pb import graph_pb2 as gpb
from .errors import ReflopError

_BACKENDS = ("native", "cudaMallocAsync")


def install(ordinal, target_session, open_session, device_info, accelerator_session) -> None:
    C, cuda = torch._C, torch.cuda
    S = state.S

    def opened(device):
        if device is not None:
            ordinal(device)
        return open_session()

    def resetter(op, takes_device=True):
        def reset(*args):
            sess = opened(args[0] if takes_device and args else None)
            if sess is not None:
                state.reset(sess, op)

        return reset

    def empty_cache():
        sess = open_session()
        if sess is not None:
            state.empty_cache(sess)

    def allocator_backend():
        sess = target_session()
        if sess.gdevice.kind != gpb.DEVICE_CUDA:
            raise ReflopError("torch.cuda.get_allocator_backend needs a CUDA device: the session's device has none")
        backend = device_info(sess).allocator_backend
        if not backend:
            raise ReflopError("torch.cuda.get_allocator_backend needs reflopd 0.8.6 or newer on the Owner")
        if backend not in _BACKENDS:
            raise ReflopError("the reFLOP Owner reported an unknown allocator backend")
        return backend

    bindings = {
        "_cuda_resetPeakMemoryStats": resetter(S.OP_RESET_PEAK_MEMORY),
        "_cuda_resetAccumulatedMemoryStats": resetter(S.OP_RESET_ACCUMULATED_MEMORY),
        "_cuda_resetPeakHostMemoryStats": resetter(S.OP_RESET_PEAK_HOST_MEMORY, takes_device=False),
        "_cuda_resetAccumulatedHostMemoryStats": resetter(S.OP_RESET_ACCUMULATED_HOST_MEMORY, takes_device=False),
        "_cuda_emptyCache": empty_cache,
        "_cuda_getAllocatorBackend": allocator_backend,
    }
    for name, fn in bindings.items():
        fn.__name__ = fn.__qualname__ = name
        setattr(C, name, fn)

    def get_rng_state(device="cuda"):
        ordinal(device)
        return state.get_rng_state(target_session(), "torch.cuda.get_rng_state")

    def set_rng_state(new_state, device="cuda"):
        ordinal(device)
        state.set_rng_state(target_session(), "torch.cuda.set_rng_state", new_state)

    def get_offset(device="cuda"):
        ordinal(device)
        return state.get_offset(target_session(), "torch.cuda._get_rng_state_offset")

    def set_offset(offset, device="cuda"):
        ordinal(device)
        state.set_offset(target_session(), "torch.cuda._set_rng_state_offset", offset)

    # get_rng_state_all and set_rng_state_all call these through the module.
    for mod in (cuda, cuda.random):
        mod.get_rng_state, mod.set_rng_state = get_rng_state, set_rng_state
    cuda._get_rng_state_offset, cuda._set_rng_state_offset = get_offset, set_offset

    # torch.accelerator names the logical device as "cuda" too under the shim.
    rnd = getattr(torch.accelerator, "random", None)
    generic = getattr(rnd, "get_rng_state", None)
    if generic is not None:
        def accelerator_rng_state(device=None, /):
            sess = accelerator_session(device)
            if sess is None:
                return generic(device)
            return state.get_rng_state(sess, "torch.accelerator.random.get_rng_state")

        accelerator_rng_state.__name__ = accelerator_rng_state.__qualname__ = "get_rng_state"
        rnd.get_rng_state = accelerator_rng_state
