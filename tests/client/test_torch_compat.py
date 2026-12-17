# SPDX-License-Identifier: Apache-2.0
"""Generic PyTorch APIs on the reflop device (reflop/_torch_compat.py).

Regressions: once reflop is PyTorch's current accelerator,
torch.accelerator.empty_cache() (accelerate's free_memory(), run by
Trainer.train()), synchronize() and the memory statistics failed with
"device_allocator INTERNAL ASSERT FAILED" (BUGS #133), and
torch.Generator(device=<reflop device>) with a message about
PrivateUse1HooksInterface (BUGS #132; timm's ModelEmaV3), which now makes
a generator of the session's worker (ADR-171).
"""

from __future__ import annotations

import copy
import pickle

import pytest
import torch
from reflop._torch_compat import NO_STATS, DeviceGeneratorError
from reflop.errors import ReflopError


@pytest.fixture(scope="module")
def dev():
    import reflop

    return reflop.device(index=3, local="cpu")


def test_reflop_is_the_current_accelerator(dev):
    assert torch.accelerator.current_accelerator().type == "reflop"


@pytest.mark.parametrize("mod", ["accelerator", "memory"])
def test_cache_and_sync_calls_work(dev, mod):
    m = torch.accelerator if mod == "accelerator" else torch.accelerator.memory
    t = torch.ones(3).to(dev) * 2
    m.empty_cache()
    m.reset_peak_memory_stats()
    m.reset_accumulated_memory_stats()
    torch.accelerator.synchronize()
    assert t.cpu().tolist() == [2.0, 2.0, 2.0]


@pytest.mark.parametrize("name", NO_STATS)
def test_memory_statistics_raise_a_reflop_error(dev, name):
    for m in (torch.accelerator, torch.accelerator.memory):
        with pytest.raises(ReflopError, match="not available on the reflop device"):
            getattr(m, name)()


def test_a_device_generator_is_the_sessions(dev):
    # A generator of the session's worker (ADR-171); on this CPU worker it
    # draws what a CPU generator seeded alike draws.
    g = torch.Generator(device=dev).manual_seed(5)
    assert isinstance(g, torch.Generator) and g.device == torch.device(dev) and g.initial_seed() == 5
    assert torch.equal(torch.randn(4, device=dev, generator=g).cpu(),
                       torch.randn(4, generator=torch.Generator().manual_seed(5)))
    with pytest.raises(DeviceGeneratorError, match="is not open"):
        torch.Generator(device="reflop:77")
    with pytest.raises(NotImplementedError):  # what PyTorch raised before, for code that catches it
        torch.Generator(device="reflop:77")


def test_other_generators_are_unchanged(dev):
    g = torch.Generator().manual_seed(3)
    assert type(g) is torch._C.Generator and g.device.type == "cpu"
    assert torch.Generator("cpu").device == torch.Generator(device=torch.device("cpu")).device
    assert isinstance(g, torch.Generator) and isinstance(torch.default_generator, torch.Generator)
    assert issubclass(torch._C.Generator, torch.Generator)
    assert torch.equal(torch.randn(4, generator=torch.Generator().manual_seed(0)),
                       torch.randn(4, generator=torch._C.Generator().manual_seed(0)))
    assert pickle.loads(pickle.dumps(g)).initial_seed() == 3
    assert copy.deepcopy(g).initial_seed() == 3
    loader = torch.utils.data.DataLoader(list(range(8)), shuffle=True, generator=torch.Generator().manual_seed(0))
    assert sorted(int(x) for x in loader) == list(range(8))
