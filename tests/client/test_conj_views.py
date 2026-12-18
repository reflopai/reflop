# SPDX-License-Identifier: Apache-2.0
"""Conjugate views on reFLOP tensors (ADR-172): is_conj(), resolve_conj()
and view_as_real() answer as PyTorch does for a conj() view, and
as_strided over one gives the native values, on in-process sessions."""

from __future__ import annotations

import pytest
import reflop
import torch

A = torch.tensor([1 + 1j, 2 - 3j, 4j, 5 + 0j])
CASES = {
    "view": lambda x: x.conj(),
    "clone": lambda x: x.conj().clone(),
    "slice": lambda x: x.conj()[1:],
    "double": lambda x: x.conj().conj(),
    "resolve": lambda x: x.conj().resolve_conj(),
    "arith": lambda x: x.conj() + 1,
    "contiguous": lambda x: x.conj().contiguous(),
    "transpose": lambda x: x.conj().reshape(2, 2).t(),
    "as_strided": lambda x: x.conj().as_strided((2,), (2,)),
    "as_strided_of_slice": lambda x: x.conj()[1:].as_strided((2,), (1,), 1),
    "as_strided_double": lambda x: x.conj().conj().as_strided((2,), (2,)),
    "as_strided_of_reshape": lambda x: x.reshape(2, 2).conj().as_strided((2,), (2,)),
    "as_strided_twice": lambda x: x.conj().as_strided((3,), (1,)).as_strided((2,), (2,)),
    "real_conj": lambda x: torch.ones(2, device=x.device).conj(),
}


@pytest.fixture(scope="module")
def dev(devname):
    return reflop.device(index=113, local=devname)


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_conjugate_bit_and_values_are_native(dev, case):
    f = CASES[case]
    native, remote = f(A), f(A.to(dev))
    assert remote.is_conj() == native.is_conj() == torch.is_conj(remote)
    assert torch.equal(remote.resolve_conj().cpu(), native.resolve_conj())
    assert not remote.resolve_conj().is_conj()


def test_view_as_real_refuses_an_unresolved_view_as_pytorch_does(dev):
    a = A.to(dev)
    with pytest.raises(RuntimeError, match="unresolved conjugated tensors"):
        torch.view_as_real(a.conj())
    assert torch.equal(torch.view_as_real(a.conj().resolve_conj()).cpu(), torch.view_as_real(A.conj().resolve_conj()))
    assert torch.equal(torch.view_as_real(a).cpu(), torch.view_as_real(A))


def test_writes_and_gradients_through_a_conj_view(dev):
    b, bn = A.to(dev).clone().conj(), A.clone().conj()
    b[0], bn[0] = 9 + 9j, 9 + 9j
    assert torch.equal(b.resolve_conj().cpu(), bn.resolve_conj())
    x, xn = A.to(dev).clone().requires_grad_(), A.clone().requires_grad_()
    (x.conj().as_strided((2,), (2,)) * 2).abs().sum().backward()
    (xn.conj().as_strided((2,), (2,)) * 2).abs().sum().backward()
    assert torch.allclose(x.grad.cpu(), xn.grad)


def test_as_strided_on_a_conj_of_a_strided_view_is_refused(dev):
    # The conj() view reports a new tensor's layout, not its source's: an
    # as_strided built from its stride() or storage_offset() would read
    # other elements than natively, so it is refused, as is as_strided_.
    a = torch.arange(6, dtype=torch.float32).to(torch.complex64).to(dev)
    for v in (a[::2].conj(), a[1:].conj(), a.reshape(2, 3).t().conj(), a[1:].conj().conj(),
              a[::2].conj().conj(), a[1:].conj().view(5).conj(), a.conj()[1:].conj()):
        with pytest.raises(reflop.UnsupportedOperatorError, match="whole contiguous tensor"):
            v.as_strided(v.shape, v.stride(), v.storage_offset())
    with pytest.raises(reflop.UnsupportedOperatorError, match="as_strided_"):
        a.clone()[1:].conj().as_strided_((2,), (1,), 1)
    with pytest.raises(reflop.UnsupportedOperatorError, match="as_strided_"):
        a.clone().conj().as_strided_((2,), (2,))


def test_as_strided_across_a_dtype_changing_view_of_a_conj_is_refused(dev):
    """Moving the conj() past .imag would change the values (W8b review)."""
    z = torch.tensor([1 + 2j, 3 + 4j]).to(dev)
    with pytest.raises(reflop.UnsupportedOperatorError, match="changes the dtype"):
        z.conj().imag.as_strided((2,), (2,), 1)


def test_as_strided_twice_after_a_reshaped_conj_matches_pytorch(dev):
    """The first as_strided keeps the chain's metas, so the second can check
    its layout (W8b review)."""
    x = torch.tensor([1 + 1j, 2 - 3j, 4j, 5 + 0j])
    want = x.reshape(2, 2).conj().as_strided((4,), (1,), 0).as_strided((2,), (2,), 0)
    got = x.to(dev).reshape(2, 2).conj().as_strided((4,), (1,), 0).as_strided((2,), (2,), 0)
    assert got.is_conj() == want.is_conj()
    assert torch.equal(got.resolve_conj().cpu(), want.resolve_conj())


def test_a_gcapture_rerun_does_not_patch_a_conj_view_with_a_plain_tensor(dev):
    """reflop.gcapture's recovery copies a rerun's values into the tensors it
    handed out; a conj() view cannot take a plain tensor's (W8b review)."""
    from reflop.capture import _patch

    a = torch.tensor([1 + 1j, 2 - 3j]).to(dev)
    handed = a.conj()
    assert _patch(handed, a.clone()) is False
    for use in (handed.cpu, handed.is_conj, lambda: torch.view_as_real(handed), handed.resolve_conj):
        with pytest.raises(reflop.CaptureError):
            use()


def test_a_dtype_change_before_the_conj_keeps_as_strided(dev):
    r = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    want = torch.view_as_complex(r).conj().as_strided((2,), (2,))
    got = torch.view_as_complex(r.to(dev)).conj().as_strided((2,), (2,))
    assert got.is_conj() == want.is_conj()
    assert torch.equal(got.resolve_conj().cpu(), want.resolve_conj())


def test_a_gcapture_patch_of_outputs_sharing_a_storage_finishes(dev):
    """_patch reads the conjugate bit directly: a poison it set on a shared
    storage earlier in the same call must not abort it (W8b review)."""
    from reflop.capture import _patch

    y = torch.arange(4.0).to(dev) * 1
    w = torch.zeros(2).to(dev) * 1
    assert _patch((y, y[:1], w), (y[:1].clone(), (y * 3)[:1], torch.ones(2).to(dev))) is False
    with pytest.raises(reflop.CaptureError):  # the incompatible output's storage stays poisoned
        y[:1].cpu()
    assert w.cpu().tolist() == [1.0, 1.0]  # an independent output is patched


@pytest.mark.parametrize("mode", ["capture", "gcapture"])
def test_a_capture_specializes_on_the_conjugate_bit(dev, mode):
    """A step can branch on is_conj(): a plan recorded for a plain tensor
    does not replay for a conj() view (W8b review)."""
    def step(x):
        return x + (1 if x.is_conj() else 2)

    s = getattr(reflop, mode)(step)
    x = torch.tensor([1 + 1j, 2 - 1j]).to(dev)
    for _ in range(3):
        s(x)
    got = s(x.conj())
    assert torch.equal(got.resolve_conj().cpu(), (torch.tensor([1 + 1j, 2 - 1j]).conj() + 1).resolve_conj())
