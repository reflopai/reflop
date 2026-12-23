# SPDX-License-Identifier: Apache-2.0
"""The session worker's allocator and RNG state (reflop/_session_state.py,
ADR-158): RNG get/set in the session's order, resets and the cache, and
older Owners. The in-process worker shares this process, so on CUDA its
allocator is torch.cuda's own here."""

from __future__ import annotations

import os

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
        torch.accelerator.random.get_rng_state(next(i for i in range(127, 0, -1) if i not in session._sessions))
    with pytest.raises(ValueError, match="doesn't match the current accelerator"):
        torch.accelerator.random.get_rng_state(torch.device("cpu"))  # PyTorch's own answer


# ADR-167: whole-GPU memory, telemetry and sleep need the Owner's allowance;
# the memory fraction and the caching switch need only a CUDA session.

def _without(sess, *gone):
    caps = list(sess.caps.capabilities)
    del sess.caps.capabilities[:]
    sess.caps.capabilities.extend(c for c in caps if c not in gone)
    return caps


def _restore(sess, caps):
    del sess.caps.capabilities[:]
    sess.caps.capabilities.extend(caps)


def test_owner_calls_say_who_can_allow_them(dev, sess):
    assert state.OWNER_ALLOW in sess.caps.capabilities  # the in-process Owner knows `reflopd allow`
    for call, allowance in ((lambda: state.mem_get_info(sess, API), "gpu-info"),
                            (lambda: state.gpu_sample(sess, API), "gpu-info"),
                            (lambda: state.sleep(sess, API, 10), "sleep")):
        with pytest.raises(ReflopError, match=f"has not allowed for you.*`reflopd allow .* {allowance}`"):
            call()
    caps = _without(sess, state.OWNER_ALLOW)
    try:  # an Owner too old to have `reflopd allow` says so instead
        with pytest.raises(ReflopError, match=f"reflopd {state.OWNER_ALLOW_VERSION} or newer"):
            state.mem_get_info(sess, API)
    finally:
        _restore(sess, caps)


def test_allocator_settings_need_a_new_enough_owner_and_cuda(dev, devname, sess):
    caps = _without(sess, state.ALLOCATOR)
    try:
        with pytest.raises(ReflopError, match=f"reflopd {state.OWNER_ALLOW_VERSION} or newer"):
            state.set_memory_fraction(sess, API, 0.5)
    finally:
        _restore(sess, caps)
    if devname == "cpu":
        with pytest.raises(ReflopError, match="needs a CUDA device"):
            state.set_caching(sess, API, False)
        assert sess.memory_fraction == 1.0 and sess.caching_enabled


@pytest.fixture(scope="module")
def allowed_dev(devname):
    """A session whose in-process Owner allowed gpu-info and sleep."""
    os.environ["REFLOP_LOCAL_ALLOW"] = "gpu-info,sleep"
    try:
        return reflop.device(index=122, local=devname)
    finally:
        del os.environ["REFLOP_LOCAL_ALLOW"]


@pytest.fixture
def allowed(allowed_dev):
    return session.of_device(allowed_dev)


def test_allowed_owner_calls(devname, allowed_dev, allowed):
    if devname != "cuda":
        with pytest.raises(ReflopError, match="needs a CUDA device"):
            state.mem_get_info(allowed, API)
        return
    big = torch.ones(1 << 24, device=allowed_dev)
    free, total = state.mem_get_info(allowed, API)  # after the queued allocation
    native_free, native_total = torch.cuda.mem_get_info()
    assert total == native_total and free <= native_free + (1 << 20)
    del big
    state.sleep(allowed, API, 1000)
    reflop.synchronize()
    # In-process sessions have no reflopd to run nvidia-smi.
    with pytest.raises(ReflopError, match="in-process"):
        state.gpu_sample(allowed, API)


def test_fraction_and_caching_reach_the_worker_allocator(devname, allowed):
    if devname != "cuda":
        pytest.skip("needs CUDA")
    try:
        state.set_memory_fraction(allowed, API, 0.5)
        state.set_caching(allowed, API, False)
        reflop.synchronize()
        assert torch.cuda.get_per_process_memory_fraction() == 0.5  # the in-process worker's allocator
        assert not torch._C._cuda_cudaCachingAllocator_is_enabled()
        assert allowed.memory_fraction == 0.5 and not allowed.caching_enabled
        torch.cuda.set_per_process_memory_fraction(1.0)
        torch.cuda.memory.caching_allocator_enable(True)
        state.reapply(allowed)  # what a recovered worker gets
        reflop.synchronize()
        assert torch.cuda.get_per_process_memory_fraction() == 0.5
        assert not torch._C._cuda_cudaCachingAllocator_is_enabled()
    finally:
        state.set_memory_fraction(allowed, API, 1.0)
        state.set_caching(allowed, API, True)
        reflop.synchronize()


def test_a_fraction_out_of_range_changes_nothing(devname, allowed):
    """Refused on the Guest, as natively, so recover/resume never send it."""
    if devname != "cuda":
        pytest.skip("needs CUDA")
    for bad in (float("nan"), -0.1, 1.5, float("inf")):
        with pytest.raises(RuntimeError, match="invalid fraction"):
            state.set_memory_fraction(allowed, API, bad)
    assert allowed.memory_fraction == 1.0


def test_an_allowance_the_handshake_missed_is_asked_for(devname, allowed):
    """The handshake's list is a snapshot: an allowance given since (here:
    missing from the list, given to the worker) still works, because the
    client asks instead of refusing."""
    if devname != "cuda":
        pytest.skip("needs CUDA")
    caps = _without(allowed, state.ALLOW + "gpu-info", state.ALLOW + "sleep")
    try:
        free, total = state.mem_get_info(allowed, API)
        assert 0 < free <= total
        state.sleep(allowed, API, 1000)  # waits for the answer when not listed
    finally:
        _restore(allowed, caps)
