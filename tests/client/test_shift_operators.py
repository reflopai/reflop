# SPDX-License-Identifier: Apache-2.0
"""x << y, x >> y and their in-place forms compute what native PyTorch does (GH#417)."""

import operator

import pytest
import torch

BOOL, U8, I32, I64 = (torch.tensor([1, 0, 1], dtype=d) for d in (torch.bool, torch.uint8, torch.int32, torch.int64))
OPERANDS = [(BOOL, U8), (BOOL, I64), (U8, BOOL), (I64, BOOL), (I32, I64), (U8, I32), (I64, I64),
            (BOOL, 1), (I32, 1), (U8, True), (3, I64), (1, U8), (I64, torch.tensor(True)), (BOOL, torch.tensor(2))]


@pytest.fixture(scope="module")
def dev(devname):
    import reflop

    reflop.close()
    yield reflop.device(local=devname)
    reflop.close()


def _both(f, dev, *args):
    def run(move):
        moved = [move(a.clone()) if isinstance(a, torch.Tensor) else a for a in args]
        out = f(*moved)
        return [t.cpu() for t in (out, *moved) if isinstance(t, torch.Tensor)]

    return run(lambda t: t), run(lambda t: t.to(dev))


@pytest.mark.parametrize("f", [operator.lshift, operator.rshift], ids=["lshift", "rshift"])
@pytest.mark.parametrize("a,b", OPERANDS)
def test_operator(dev, f, a, b):
    want, got = _both(f, dev, a, b)
    for w, g in zip(want, got, strict=True):
        assert w.dtype == g.dtype and torch.equal(w, g), (w, g)


@pytest.mark.parametrize("f", [operator.ilshift, operator.irshift], ids=["ilshift", "irshift"])
@pytest.mark.parametrize("a,b", [(I64, BOOL), (I32, I64), (U8, 1), (I64, True), (I64, I64)])
def test_in_place(dev, f, a, b):
    want, got = _both(f, dev, a, b)
    for w, g in zip(want, got, strict=True):  # the result, then x itself
        assert w.dtype == g.dtype and torch.equal(w, g), (w, g)


def test_in_place_writes_through_a_view(dev):
    x = torch.arange(6).to(dev)
    x[1:3] <<= 2
    assert x.tolist() == [0, 4, 8, 3, 4, 5]


@pytest.mark.parametrize("f", [operator.ilshift, operator.irshift], ids=["ilshift", "irshift"])
@pytest.mark.parametrize("b", [1, I64])
def test_an_integer_result_is_not_written_into_a_bool(dev, f, b):
    for x in (BOOL.clone(), BOOL.to(dev)):
        with pytest.raises(RuntimeError, match="can't be cast to the desired output type"):
            f(x, b.to(x.device) if isinstance(b, torch.Tensor) else b)
        assert x.tolist() == BOOL.tolist()


@pytest.mark.parametrize("a,b", [(BOOL, BOOL), (BOOL, True), (I64.float(), I64), (I64, I64.float()), (I64, 1.5)])
def test_refused_at_the_call(dev, a, b):
    with pytest.raises(NotImplementedError):
        a << b
    with pytest.raises(NotImplementedError):
        a.to(dev) << (b.to(dev) if isinstance(b, torch.Tensor) else b)
