# SPDX-License-Identifier: Apache-2.0
"""A tensor goes only to the session the program names (ADR-197): with several
sessions open, an unopened reflop:0 raises like any other index, and library
code that groups tensors by device keeps each in its own session."""

import _thread
import contextlib
import threading

import pytest
import reflop
import torch
from reflop import _backward, session


@pytest.fixture(autouse=True)
def isolated_sessions(monkeypatch):
    monkeypatch.setattr(session, "_sessions", {})
    monkeypatch.setattr(session, "_default", [])
    monkeypatch.setattr(session, "_seed", None)
    monkeypatch.delenv("REFLOP_LOCAL", raising=False)
    yield
    reflop.close()


@pytest.fixture
def two():
    """Sessions 1 and 2, as on two Owners' servers; 2 is opened last."""
    return reflop.device(1, local="cpu"), reflop.device(2, local="cpu")


@pytest.fixture
def uploads(monkeypatch):
    """Device indexes of the sessions that got data from the client."""
    got = []
    for name in ("upload_tensor", "upload_value", "cpu_value"):
        orig = getattr(session.Session, name)

        def wrapper(self, *args, _orig=orig, **kwargs):
            got.append(self.device_index)
            return _orig(self, *args, **kwargs)

        monkeypatch.setattr(session.Session, name, wrapper)
    return got


CALLS = {
    "ones": lambda d: torch.ones(2, device=d),
    "empty": lambda d: torch.empty(2, device=d),
    "tensor": lambda d: torch.tensor([1.0, 2.0], device=d),
    "to": lambda d: torch.ones(2).to(d),
    "to(dtype)": lambda d: torch.ones(2).to(device=d, dtype=torch.float64),
    "ones_like": lambda d: torch.ones_like(torch.ones(2), device=d),
    "module": lambda d: torch.nn.Linear(2, 2).to(d).weight,
    "remote.to": lambda d: torch.ones(2, device="reflop:1").to(d),
}


@pytest.mark.parametrize("call", CALLS.values(), ids=CALLS)
def test_an_unopened_device_0_raises(two, uploads, call):
    if call is CALLS["remote.to"]:
        call("reflop:1")
    uploads.clear()
    with pytest.raises(RuntimeError, match="no reflop session for device reflop:0.*reflop:1, reflop:2"):
        call("reflop:0")
    assert 2 not in uploads
    with pytest.raises(RuntimeError, match="no reflop session for device reflop:5"):
        call("reflop:5")
    assert [call(d).device for d in ("reflop:1", "reflop:2")] == list(two)
    zero = reflop.device(0, local="cpu")
    assert call("reflop:0").device == zero


@pytest.mark.parametrize("call", CALLS.values(), ids=CALLS)
def test_one_session_answers_to_both_names(call):
    only = reflop.device(1, local="cpu")
    assert call("reflop").device == only
    assert call("reflop:0").device == only


def test_a_plain_name_means_the_session_opened_last(two):
    x = torch.ones(2, device="reflop:1")
    for got in (torch.ones(2, device="reflop"), torch.empty(2, device="reflop"), x.to("reflop"),
                torch.ones_like(torch.ones(2), device="reflop"), torch.nn.Linear(2, 2, device="reflop").weight):
        assert got.device == two[1]
    # C++ gives these index 0 already: they cannot be told from reflop:0.
    with pytest.raises(RuntimeError, match="cannot tell a plain"):
        torch.ones(2).to("reflop")


def _trained(device):
    m = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2)).to(device)
    m(torch.ones(1, 3, device=device)).square().sum().backward()
    return m


@pytest.mark.parametrize("zero", [False, True], ids=["0 not open", "0 open"])
@pytest.mark.parametrize("foreach", [None, False, True])
def test_clipping_stays_in_the_gradients_session(two, uploads, zero, foreach):
    if zero:
        reflop.device(0, local="cpu")
    torch.manual_seed(0)
    m = _trained("reflop:1")
    want = [p.grad.cpu() for p in m.parameters()]
    norm = torch.linalg.vector_norm(torch.stack([g.norm() for g in want]))
    uploads.clear()
    got = torch.nn.utils.clip_grad_norm_(m.parameters(), 0.1, foreach=foreach)
    torch.testing.assert_close(got.cpu(), norm)
    for p, g in zip(m.parameters(), want):
        torch.testing.assert_close(p.grad.cpu(), g * (0.1 / (norm + 1e-6)))
    assert set(uploads) <= {1}


@pytest.mark.parametrize("opt", [torch.optim.Adam, torch.optim.SGD], ids=["adam", "sgd"])
def test_a_foreach_optimizer_over_two_sessions(two, uploads, opt):
    torch.manual_seed(0)
    models = [_trained("reflop:1"), _trained("reflop:2")]
    ps = [p for m in models for p in m.parameters()]
    want = [torch.nn.Parameter(p.detach().cpu()) for p in ps]
    for w, p in zip(want, ps):
        w.grad = p.grad.cpu()
    for params in (ps, want):
        opt(params, lr=0.1, foreach=True).step()
    for w, p in zip(want, ps):
        torch.testing.assert_close(p.detach().cpu(), w.detach())
    assert [p.device for p in ps] == [two[0]] * 4 + [two[1]] * 4


def test_groups_keep_what_pytorch_returns(two):
    a, b, c = torch.ones(2, device="reflop:1"), torch.ones(2, device="reflop:2"), torch.ones(2)
    d = torch.ones(2, device="reflop:1", dtype=torch.float64)
    g = torch._C._group_tensors_by_device_and_dtype([[a, b, c, d, a], [None, b, c, d, None]], True)
    f32, f64 = torch.float32, torch.float64
    assert {k: v[1] for k, v in g.items()} == {(two[0], f32): [0, 4], (two[1], f32): [1], (c.device, f32): [2],
                                              (two[0], f64): [3]}
    assert g[two[0], f32][0][0][0] is a and g[two[0], f32][0][1] == [None, None]
    assert g[two[1], f32][0][1][0] is b
    # An optimizer passes an empty list for state it does not use.
    g = torch._C._group_tensors_by_device_and_dtype([[a, b], [], [a, b]], True)
    assert {k: ([len(x) for x in v[0]], v[1]) for k, v in g.items()} == {
        (two[0], f32): ([1, 0, 1], [0]), (two[1], f32): ([1, 0, 1], [1])}
    cpu = torch._C._group_tensors_by_device_and_dtype([[c], [], [None]], True)
    assert [len(x) for x in cpu[c.device, f32][0]] == [1, 0, 1]
    assert all(v[1] == [] for v in torch._C._group_tensors_by_device_and_dtype([[a, b]], False).values())


@pytest.mark.parametrize("zero", [False, True], ids=["0 not open", "0 open"])
def test_a_local_backward_stays_in_its_session(two, uploads, zero):
    if zero:
        reflop.device(0, local="cpu")
    x = torch.tensor([1.0, -2.0, 3.0]).to(two[0]).requires_grad_()
    y = torch.relu(x * 3).sum()
    uploads.clear()
    with reflop.placement("local"):
        y.backward()
    # With placement("local") the gradient stays on the client, as with one
    # session; what the engine makes on the way goes to session 1.
    assert x.grad.cpu().tolist() == [3.0, 0.0, 3.0]
    assert set(uploads) <= {1}


# How a loss computed on the client gets a tensor from the device.
TO_CLIENT = {
    "cpu": lambda t: t.cpu(),
    "to": lambda t: t.to("cpu", torch.float64),
    "copy_": lambda t: torch.zeros(t.shape).copy_(t),
    "view.copy_": lambda t: _into(torch.zeros(2, *t.shape), lambda b: b[1].copy_(t)),
    "setitem": lambda t: _into(torch.zeros(2, *t.shape), lambda b: b.__setitem__(0, t)),
}


def _into(buffer, write):
    write(buffer)
    return buffer


@pytest.mark.parametrize("zero", [False, True], ids=["0 not open", "0 open"])
@pytest.mark.parametrize("bring", TO_CLIENT.values(), ids=TO_CLIENT)
def test_a_gradient_from_the_client_returns_to_its_session(two, uploads, bring, zero):
    if zero:
        reflop.device(0, local="cpu")
    for i, dev in enumerate(two, 1):
        leaf = torch.tensor([1.0, 2.0], device=dev).requires_grad_()
        # A leaf on the client: nothing after the copy names the session.
        client = torch.tensor([1.0, 2.0], requires_grad=True)
        uploads.clear()
        bring(leaf * 3).sum().backward()
        assert leaf.grad.device == dev and leaf.grad.cpu().tolist() == [3.0, 3.0]
        bring(client.to(dev) * 3).sum().backward()
        assert client.grad.tolist() == [3.0, 3.0]
        assert set(uploads) == {i}


def test_a_client_loss_over_two_sessions(two, uploads):
    """Each half's gradients, and what its backward formulas make on the
    device, stay in its own session."""
    models = [torch.nn.Linear(3, 4).to(d) for d in two]
    x = torch.randn(5, 3)

    def loss(ms, devices):
        return sum(m(x.to(d)).split(2, 1)[1].cpu().square().sum() for m, d in zip(ms, devices))

    loss(models, two).backward()
    plain = [torch.nn.Linear(3, 4) for _ in two]
    for p, m, d in zip(plain, models, two):
        assert m.weight.grad.device == d
        p.load_state_dict({k: v.cpu() for k, v in m.state_dict().items()})
    loss(plain, ("cpu", "cpu")).backward()
    for p, m in zip(plain, models):
        torch.testing.assert_close(m.weight.grad.cpu(), p.weight.grad)
        torch.testing.assert_close(m.bias.grad.cpu(), p.bias.grad)


def test_a_gradient_crosses_the_client_between_sessions(two):
    """Backward from session 2, through the client, into session 1."""
    a = torch.tensor([1.0, 2.0], device=two[0]).requires_grad_()
    b = torch.tensor([3.0, 4.0], device=two[1]).requires_grad_()
    ((a * 2).cpu().to(two[1]) * b).sum().backward()
    assert (a.grad.device, b.grad.device) == two
    assert (a.grad.tolist(), b.grad.tolist()) == ([6.0, 8.0], [2.0, 4.0])


@pytest.mark.parametrize("root", ["client", "session"])
@pytest.mark.parametrize("move", ["direct", "through the client"])
def test_formulas_on_both_sides_of_a_move(two, root, move):
    """The backward of unbind and split makes zeros for the unused parts on
    the device, once in each session."""

    def loss(x, w, b):
        x = (x * 2).unbind(0)[1]
        x = x.to(b) if move == "direct" else x.cpu().to(b)
        y = (x * w).split(1)[0].sum()
        return y.cpu() if root == "client" else y

    for first, second in (two, two[::-1]):
        x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=first).requires_grad_()
        w = torch.tensor([5.0, 6.0], device=second).requires_grad_()
        loss(x, w, second).backward()
        assert (x.grad.device, w.grad.device) == (first, second)
        assert (x.grad.tolist(), w.grad.tolist()) == ([[0.0, 0.0], [10.0, 0.0]], [6.0, 0.0])


@pytest.mark.parametrize("root", ["client", "session"])
def test_formulas_without_a_leaf_on_the_device(two, root):
    """The inputs come from the client, so no leaf names either session."""
    leaves = [torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True) for _ in two]

    def half(x, d):
        return (x.to(d) * 2).unbind(0)[1].square()

    if root == "client":
        sum(half(x, d).cpu().sum() for x, d in zip(leaves, two)).backward()
    else:
        (half(leaves[0], two[0]).to(two[1]) + half(leaves[1], two[1])).sum().backward()
    assert [x.grad.tolist() for x in leaves] == [[[0.0, 0.0], [24.0, 32.0]]] * 2


def test_copies_out_of_a_call_with_several_results(two, uploads):
    x = torch.tensor([1.0, 2.0], device=two[0]).requires_grad_()
    with reflop.placement("local"):
        y = (x * 3).split(1)[1]
        uploads.clear()
        y.cpu().sum().backward()
    assert x.grad.cpu().tolist() == [0.0, 3.0]
    assert set(uploads) <= {1}


class _ClientGradient(torch.autograd.Function):
    """Its gradient is on the client; a single value the engine moves to the
    device. Between the two events, another backward call begins."""

    @staticmethod
    def forward(ctx, x, begun, wait):
        ctx.begun, ctx.wait = begun, wait
        return x * 1

    @staticmethod
    def backward(ctx, g):
        if ctx.begun is not None:
            ctx.begun.set()
            assert ctx.wait.wait(30)
        return torch.tensor(5.0), None, None


@pytest.mark.parametrize("zero", [False, True], ids=["0 not open", "0 open"])
def test_a_client_gradient_for_a_device_tensor(two, uploads, zero):
    if zero:
        reflop.device(0, local="cpu")
    for i, d in enumerate(two, 1):
        x = torch.tensor(1.0, device=d).requires_grad_()
        uploads.clear()
        _ClientGradient.apply(x, None, None).cpu().backward()
        assert (x.grad.device, x.grad.item()) == (d, 5.0) and set(uploads) <= {i}


@pytest.mark.parametrize("zero", [False, True], ids=["0 not open", "0 open"])
def test_backward_calls_at_the_same_time(two, uploads, zero):
    """One engine thread serves both calls; each keeps its own session."""
    if zero:
        reflop.device(0, local="cpu")
    x1 = torch.tensor(1.0, device=two[0]).requires_grad_()
    x2 = torch.tensor([1.0, 2.0], device=two[1]).requires_grad_()
    first, second = threading.Event(), threading.Event()
    # The engine moves the gradient, then unbind's formula makes zeros.
    y1 = _ClientGradient.apply((x1 * torch.ones(2, device=two[0])).unbind(0)[1], first, second)
    y2 = (x2 * 2).unbind(0)[1]
    errors = []

    def run(y):
        try:
            y.backward()
        except Exception as e:  # noqa: BLE001 - shown by the assertion
            errors.append(e)

    # The second call is made while the first one's node runs, so it is the
    # most recent call when the engine moves the first one's gradient.
    real = _backward.carried

    @contextlib.contextmanager
    def carried(mode, sess):
        with real(mode, sess) as c:
            if sess is x2._rf_storage.session:
                assert first.wait(30)
                second.set()
            yield c

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_backward, "carried", carried)
        uploads.clear()
        threads = [threading.Thread(target=run, args=(y,)) for y in (y1, y2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
    assert not errors
    assert (x1.grad.device, x2.grad.device) == two
    assert (x1.grad.tolist(), x2.grad.tolist()) == (5.0, [0.0, 2.0])
    assert set(uploads) == {1}  # the root's gradient and the one that the engine moves
    assert not _backward._active


def test_a_failed_formula_reports_to_its_own_session(two, monkeypatch):
    """A loss on the client: the error waits in the session that failed, and
    the one opened last stays usable."""
    x = torch.tensor([1.0, 2.0], device=two[0]).requires_grad_()
    y = (x * 2).unbind(0)[1].cpu()
    first, last = x._rf_storage.session, session.current()
    assert last is not first

    def fail(*args, **kwargs):
        raise RuntimeError("no memory")

    with monkeypatch.context() as mp:
        mp.setattr(first, "record_values", fail)
        y.backward()
    assert last.backward_error is None and "no memory" in str(first.backward_error)
    assert torch.ones(1, device=two[1]).item() == 1.0
    with pytest.raises(RuntimeError, match="no memory"):
        torch.ones(1, device=two[0]).item()


@pytest.mark.parametrize("start", ["threading", "_thread"])
def test_another_thread_is_not_part_of_a_backward(two, start):
    """A thread of the program's own, while a backward runs elsewhere, still
    has to name its device."""
    x = torch.ones(2, device="reflop:1").requires_grad_()
    out = []

    def other():
        for d in ("reflop:0", "reflop:2"):
            try:
                out.append(torch.ones(2).to(d).device)
            except RuntimeError as e:
                out.append(str(e)[:42])

    def hook(g):
        if start == "threading":
            t = threading.Thread(target=other)
            t.start()
            t.join()
            return
        done = threading.Event()  # a thread `threading` does not know, like the engine's
        _thread.start_new_thread(lambda: (other(), done.set()), ())
        assert done.wait(30)

    y = x * 2
    y.register_hook(hook)
    y.sum().backward()
    assert out == ["no reflop session for device reflop:0, and", two[1]]
