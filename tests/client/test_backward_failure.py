# SPDX-License-Identifier: Apache-2.0
"""An op that fails in a backward must not end the program (ADR-053), also
when the gradient goes back to a leaf on the client."""

import pytest
import reflop
import torch
from reflop import tensor


@pytest.fixture
def dev():
    yield reflop.device(local="cpu")
    reflop.close()


UPLOADS = {"to": lambda c, d: c.to(d), "copy_": lambda c, d: torch.zeros(c.shape, device=d).copy_(c)}


@pytest.mark.parametrize("root", ["client", "session"])
@pytest.mark.parametrize("upload", UPLOADS.values(), ids=UPLOADS)
def test_a_failed_op_and_a_client_leaf(dev, monkeypatch, upload, root):
    leaf = torch.ones(2, 2, requires_grad=True)
    y = (upload(leaf, dev) * 2).tanh().sum()
    real = tensor.dispatch

    def dispatch(sess, func, *args, **kwargs):
        if "tanh_backward" in str(func):
            raise RuntimeError("the op failed")
        return real(sess, func, *args, **kwargs)

    monkeypatch.setattr(tensor, "dispatch", dispatch)
    if root == "session":
        with pytest.raises(RuntimeError, match="the op failed"):
            y.backward()
    else:  # PyTorch does not tell reFLOP about this call: the next read raises
        y.cpu().backward()
        with pytest.raises(RuntimeError, match="the op failed"):
            torch.ones(1, device=dev).item()
    assert leaf.grad is None or leaf.grad.isnan().all()
    assert (torch.ones(1, device=dev) + 1).item() == 2.0
