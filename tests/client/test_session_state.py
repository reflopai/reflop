# SPDX-License-Identifier: Apache-2.0
"""The session worker's allocator and RNG state (reflop/_session_state.py,
ADR-158): RNG get/set in the session's order, resets and the cache, and
older Owners. The in-process worker shares this process, so on CUDA its
allocator is torch.cuda's own here."""

from __future__ import annotations

import pytest
import reflop
import torch
from reflop import _session_state as state
from reflop import session
from reflop.errors import ReflopError

API = "test"


@pytest.fixture(scope="module")
def dev(devname):
    return reflop.device(index=121, local=devname)


@pytest.fixture
def sess(dev):
    return session.of_device(dev)


def test_rng_state_replays_the_draws_after_it(dev, sess):
    reflop.seed(11)
    torch.rand(64, device=dev)  # queued before the read: the state comes after it
    s = state.get_rng_state(sess, API)
    assert s.dtype == torch.uint8 and s.device.type == "cpu"
    a = torch.rand(8, device=dev).cpu()
    b = torch.rand(8, device=dev).cpu()
    state.set_rng_state(sess, API, s)
    assert torch.equal(torch.rand(8, device=dev).cpu(), a)
    assert torch.equal(torch.rand(8, device=dev).cpu(), b)
    assert sess.conn.effective_seed == 11


def test_set_rng_state_checks_its_input(dev, sess):
    with pytest.raises(TypeError, match="ByteTensor"):
        state.set_rng_state(sess, API, torch.ones(16))
    with pytest.raises(ReflopError, match="not a valid RNG state"):
        state.set_rng_state(sess, API, torch.ones(3, dtype=torch.uint8))
    with pytest.raises(ReflopError, match="0 bytes is not valid"):
        state.set_rng_state(sess, API, torch.zeros(0, dtype=torch.uint8))
    with pytest.raises(RuntimeError):
        state.set_rng_state(sess, API, torch.zeros(state.RNG_STATE_MAX + 1, dtype=torch.uint8))
    assert (torch.ones(2, device=dev) * 2).cpu().tolist() == [2.0, 2.0]  # the session still works


def test_cuda_rng_state_matches_native_and_its_offset(dev, devname, sess):
    if devname != "cuda":
        with pytest.raises(RuntimeError, match="does not use offset"):
            state.get_offset(sess, API)
        return
    s = torch.tensor([42] + [0] * 15, dtype=torch.uint8)
    torch.cuda.set_rng_state(s)
    want = torch.nn.functional.dropout(torch.ones(16, device="cuda"), 0.5).cpu()
    state.set_rng_state(sess, API, s)
    got = torch.nn.functional.dropout(torch.ones(16, device=dev), 0.5).cpu()
    assert torch.equal(got, want) and sess.conn.effective_seed == 42
    state.set_offset(sess, API, 4096)
    assert state.get_offset(sess, API) == 4096
    with pytest.raises(RuntimeError, match="multiple of 4"):
        state.set_offset(sess, API, 5)
    for offset in (1 << 63, (1 << 64) - 4):
        state.set_offset(sess, API, offset)
        assert state.get_offset(sess, API) == offset
    for bad in (-4, 1 << 64):
        with pytest.raises(TypeError, match="unsigned 64-bit"):
            state.set_offset(sess, API, bad)


def test_resets_and_cache_act_on_the_session_allocator(dev, devname, sess):
    big = torch.ones(1 << 22, device=dev)
    del big
    state.reset(sess, state.S.OP_RESET_PEAK_MEMORY)
    state.empty_cache(sess)
    state.reset(sess, state.S.OP_RESET_ACCUMULATED_MEMORY)
    state.reset(sess, state.S.OP_RESET_PEAK_HOST_MEMORY)
    state.reset(sess, state.S.OP_RESET_ACCUMULATED_HOST_MEMORY)
    reflop.synchronize()  # neither waits: they are in flight until here
    if devname == "cuda":
        assert torch.cuda.memory_stats()["allocated_bytes.all.freed"] == 0
        assert torch.cuda.max_memory_allocated() < 1 << 24
        assert torch.cuda.memory_reserved() - torch.cuda.memory_allocated() < 1 << 22


def test_an_older_owner(dev, sess):
    caps = list(sess.caps.capabilities)
    del sess.caps.capabilities[:]
    sess.caps.capabilities.extend(c for c in caps if c != state.CAPABILITY)
    try:
        with pytest.raises(ReflopError, match="reflopd 0.8.6"):
            state.get_rng_state(sess, API)
        state.reset(sess, state.S.OP_RESET_PEAK_MEMORY)  # nothing to reset there
        state.empty_cache(sess)
    finally:
        del sess.caps.capabilities[:]
        sess.caps.capabilities.extend(caps)
    reflop.synchronize()


def test_accelerator_rng_state_for_the_reflop_device(dev, sess):
    if not hasattr(torch.accelerator, "random"):
        pytest.skip("torch.accelerator.random is new in PyTorch 2.14")
    if torch.accelerator.current_accelerator().type != "reflop":
        pytest.skip("another accelerator is current")
    s = torch.accelerator.random.get_rng_state(dev)
    assert torch.equal(s, state.get_rng_state(sess, API))
    with pytest.raises(ReflopError, match="not open"):
        torch.accelerator.random.get_rng_state(120)
    with pytest.raises(ValueError, match="doesn't match the current accelerator"):
        torch.accelerator.random.get_rng_state(torch.device("cpu"))  # PyTorch's own answer
