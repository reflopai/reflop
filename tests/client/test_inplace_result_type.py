# SPDX-License-Identifier: Apache-2.0
"""An in-place or out= operator refuses a result its target's type cannot hold, as native PyTorch does (GH#421)."""

import pytest
import torch

LONG, BOOL, FLOAT, CPLX = (torch.tensor(v) for v in ([3, 4], [True, False], [1.5, 2.5], [3 + 4j, 1j]))
WIDE = torch.tensor([2**24 + 1, 2])  # float32 rounds the first one


@pytest.fixture(scope="module")
def dev(devname):
    import reflop

    reflop.close()
    yield reflop.device(local=devname)
    reflop.close()


def _foreach(op, *args):
    def f(x, *more):
        getattr(torch, op)([x], *(([m] if isinstance(m, torch.Tensor) else m) for m in (*args, *more)))

    return f


REFUSED = {
    "add scalar": (LONG, lambda x: x.add_(1.5)),
    "add tensor": (LONG, lambda x, y: x.add_(y), FLOAT),
    "add to a bool": (BOOL, lambda x: x.add_(1)),
    "mul": (LONG, lambda x, y: x.mul_(y), FLOAT),
    "div": (LONG, lambda x: x.div_(2)),
    "pow": (LONG, lambda x: x.pow_(1.0)),
    "sqrt": (LONG, lambda x: x.sqrt_()),
    "complex into float": (FLOAT, lambda x: x.add_(1j)),
    "abs of a complex": (CPLX, lambda x: x.abs_()),
    "empty": (LONG[:0], lambda x: x.add_(1.5)),
    "0-dim": (torch.tensor(3), lambda x: x.mul_(1.5)),
    "view": (LONG, lambda x: x[1:].add_(1.5)),
    "foreach scalar": (LONG, _foreach("_foreach_add_", 1.5)),
    "foreach list": (LONG, _foreach("_foreach_mul_"), FLOAT),
    "out=": (LONG, lambda x: torch.add(x, 1.5, out=x)),
    "mean out=": (torch.tensor(3), lambda x, y: torch.mean(y, 0, out=x), FLOAT),
}

ACCEPTED = {
    "int into int": (torch.tensor([3, 4], dtype=torch.int32), lambda x, y: x.add_(y), LONG),
    "int into uint8": (torch.tensor([3, 4], dtype=torch.uint8), lambda x: x.sub_(5)),
    "double into float": (FLOAT, lambda x, y: x.mul_(y), FLOAT.double() / 3),
    "float into half": (FLOAT.half(), lambda x, y: x.add_(y), FLOAT),
    "int into float": (FLOAT, lambda x, y: x.add_(y), LONG),
    "comparison": (LONG, lambda x: x.gt_(3)),
    "bool to a bool power": (BOOL, lambda x: x.pow_(False)),
    "floor of an int": (LONG, lambda x: x.floor_()),
    "copy_ casts": (LONG, lambda x, y: x.copy_(y), FLOAT),
    "fill_ casts": (LONG, lambda x: x.fill_(2.7)),
    "any into a bool": (torch.tensor(False), lambda x, y: torch.any(y, out=x), torch.tensor([0, 2], dtype=torch.uint8)),
    "bernoulli out=": (LONG, lambda x, y: torch.bernoulli(y, out=x), torch.ones(2)),
    "sum out=": (torch.tensor(0), lambda x, y: torch.sum(y, 0, out=x), WIDE.float() + FLOAT),
    "prod out=": (torch.tensor(0), lambda x, y: torch.prod(y, 0, out=x), FLOAT),
    "mean out= of a complex": (torch.tensor(0.0), lambda x, y: torch.mean(y, 0, out=x), CPLX),
    "mean out= in double": (torch.tensor(0.0, dtype=torch.float64), lambda x, y: torch.mean(y, 0, out=x), FLOAT / 3),
    "pow of one": (LONG, lambda x, y: torch.pow(1.0, y, out=x), FLOAT),
    "nansum out=": (torch.tensor(0.0, dtype=torch.float64), lambda x, y: torch.nansum(y, 0, out=x), FLOAT / 3),
    "cumsum out=": (LONG, lambda x, y: torch.cumsum(y, 0, out=x), FLOAT),
    "cumprod out=": (LONG, lambda x, y: torch.cumprod(y, 0, out=x), FLOAT),
    "sum out= with a dtype": (torch.tensor(0), lambda x, y: torch.sum(y, 0, dtype=torch.int64, out=x), FLOAT),
}


def _run(case, move):
    x, f, *args = case
    x = move(x.clone())
    f(x, *(move(a) for a in args))
    return x.cpu()


@pytest.mark.parametrize("name", REFUSED)
def test_refused(dev, name):
    x, f, *args = REFUSED[name]
    messages = []
    for move in (lambda t: t, lambda t: t.to(dev)):
        y = move(x.clone())
        with pytest.raises(RuntimeError, match="can't be cast to the desired output type|In-place abs") as e:
            f(y, *(move(a) for a in args))
        assert torch.equal(y.cpu(), x)  # and left as it was
        messages.append(str(e.value))
    assert messages[0] == messages[1]


@pytest.mark.parametrize("name", ACCEPTED)
def test_accepted(dev, name):
    want, got = _run(ACCEPTED[name], lambda t: t), _run(ACCEPTED[name], lambda t: t.to(dev))
    assert want.dtype == got.dtype and torch.equal(want, got), (want, got)


def test_refused_inside_a_captured_step(dev):
    import reflop

    @reflop.capture
    def step(i):
        i += 1.5
        return i

    with pytest.raises(RuntimeError, match="result type Float can't be cast to the desired output type Long"):
        step(LONG.clone().to(dev))


def test_no_output_is_written_when_one_is_refused(dev):
    for move in (lambda t: t, lambda t: t.to(dev)):
        mantissa, exponent = move(torch.tensor([9.0, 9.0])), move(BOOL.clone())
        with pytest.raises(RuntimeError):
            torch.frexp(move(FLOAT), out=(mantissa, exponent))
        assert mantissa.tolist() == [9, 9] and exponent.tolist() == BOOL.tolist()


@pytest.mark.parametrize("draw, dtype", [
    (lambda p, out: torch.multinomial(p, 2, out=out), torch.bool),
    (lambda p, out: torch.normal(p, 1.0, out=out), torch.int64),
    (lambda p, out: torch.normal(0.0, p, out=out), torch.int64),
    (lambda p, out: torch.normal(p, p, out=out), torch.int64),
], ids=["multinomial", "normal mean", "normal std", "normal both"])
def test_a_refused_draw_leaves_the_generator_alone(dev, draw, dtype):
    p = torch.ones(2, 4, device=dev)
    torch.manual_seed(5)
    want = torch.rand(3, device=dev).cpu()
    torch.manual_seed(5)
    with pytest.raises(RuntimeError, match="can't be cast to the desired output type"):
        draw(p, torch.empty(2, 2, dtype=dtype, device=dev))
    assert torch.equal(torch.rand(3, device=dev).cpu(), want)


def test_a_list_of_outputs(dev):
    y = torch.empty((), device=dev)
    torch.ops.aten._foreach_norm.Scalar_out([torch.tensor([3.0, 4.0], device=dev)], out=[y])
    assert y.item() == 5
