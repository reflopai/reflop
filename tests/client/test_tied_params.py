# SPDX-License-Identifier: Apache-2.0
"""A parameter shared by two modules stays one parameter when the model
moves to reFLOP and back (ADR-090).

Regression: model.to(reflop_device) gave a language model's tied embedding
and output weights a Parameter each, so they trained apart and the model
silently stopped matching native training (live suite a15, GPT). PyTorch's
nn.Module._apply keeps a shared parameter only through `.data =`, which a
reFLOP tensor and a local tensor cannot trade.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn


class Tied(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(11, 6)
        self.mid = nn.Linear(6, 6)
        self.head = nn.Linear(6, 11, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, x):
        return self.head(torch.tanh(self.mid(self.tok(x))))


@pytest.fixture(scope="module")
def dev():
    import reflop

    yield reflop.device(index=61, local="cpu")
    reflop.close()


def _step(model, x, y, dev=None):
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    loss = nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten())
    loss.backward()
    opt.step()
    return model


def test_tied_parameter_survives_the_move(dev):
    torch.manual_seed(0)
    m = Tied().to(dev)
    assert m.head.weight is m.tok.weight
    assert len(list(m.parameters())) == 3
    assert isinstance(m.tok.weight, nn.Parameter) and m.tok.weight.requires_grad
    back = m.to("cpu")
    assert back.head.weight is back.tok.weight and back.tok.weight.device.type == "cpu"


def test_training_matches_native(dev):
    torch.manual_seed(0)
    native = Tied()
    remote = Tied()
    remote.load_state_dict(native.state_dict())
    x = torch.randint(0, 11, (3, 5))
    y = torch.randint(0, 11, (3, 5))
    _step(native, x, y)
    remote = _step(remote.to(dev), x.to(dev), y.to(dev)).to("cpu")
    assert remote.head.weight is remote.tok.weight
    for (k, a), b in zip(native.state_dict().items(), remote.state_dict().values()):
        torch.testing.assert_close(b, a, rtol=1e-5, atol=1e-6, msg=k)


def test_shared_parameter_with_grad_moves_once(dev):
    m = Tied()
    m.tok.weight.grad = torch.ones_like(m.tok.weight)
    m = m.to(dev)
    assert m.head.weight is m.tok.weight
    torch.testing.assert_close(m.tok.weight.grad.cpu(), torch.ones(11, 6))


def test_local_conversions_keep_native_behaviour():
    import reflop  # noqa: F401 - the wrapper is installed at import

    m = Tied()
    w = m.tok.weight
    m = m.double()
    assert m.head.weight is m.tok.weight is w and w.dtype == torch.float64
