# SPDX-License-Identifier: Apache-2.0
"""nn.LSTM and nn.GRU on reflop tensors record one reflop.lstm (reflop.gru)
node per layer and direction, and one backward node each (ADR-077), instead
of ~30 ops per timestep; a unidirectional stack of 2-16 layers records one
reflop.lstm_stack (reflop.gru_stack) node each way (ADR-078). Calls the ops
do not cover (packed sequences, proj_size, empty dims, mixed dtypes) and
servers without them keep PyTorch's unrolled path. Results match PyTorch's
own RNN on the CPU.
"""

from __future__ import annotations

import collections
import copy
import itertools

import pytest
import torch
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence
from torch.utils._python_dispatch import TorchDispatchMode

NODES = ("reflop.lstm.default", "reflop.lstm_backward.default", "reflop.gru.default", "reflop.gru_backward.default")


def _nodes(cell, layers, bidir):
    """{op: count} each way: one stack node, one bidirectional node per layer
    (GH#107), or one node per layer."""
    if layers >= 2 and not bidir:
        return {f"reflop.{cell}_stack.default": 1, f"reflop.{cell}_stack_backward.default": 1,
                f"reflop.{cell}.default": 0}
    if bidir:
        return {f"reflop.{cell}_bidir.default": layers, f"reflop.{cell}_bidir_backward.default": layers,
                f"reflop.{cell}.default": 0, f"reflop.{cell}_stack.default": 0}
    return {f"reflop.{cell}.default": layers, f"reflop.{cell}_backward.default": layers,
            f"reflop.{cell}_stack.default": 0, f"reflop.{cell}_bidir.default": 0}


@pytest.fixture(scope="module")
def dev():
    import reflop

    d = reflop.device(index=61, local="cpu")
    yield d
    reflop.close()


class Ops(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.n = collections.Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.n[str(func)] += 1
        return func(*args, **(kwargs or {}))


def _pair(cell, dt=torch.float64, **kw):
    torch.manual_seed(0)
    m = (torch.nn.LSTM if cell == "lstm" else torch.nn.GRU)(5, 7, **kw).to(dt)
    return m, copy.deepcopy(m)


def _loss(cell, out):
    y, hid = out
    h = hid[0] if cell == "lstm" else hid
    loss = y.pow(2).sum() + h.sin().sum()
    if cell == "lstm":
        loss = loss + hid[1].cos().sum()
    return loss


def _check(cell, m, r, dev, x, hx=None, tol=1e-12):
    """Forward and backward on the CPU (m) and on dev (r): outputs, states
    and every parameter's and input's gradient agree."""
    x0 = x.clone().requires_grad_()
    x1 = x.to(dev).requires_grad_()
    out0 = m(x0, hx) if hx is not None else m(x0)
    hx1 = None if hx is None else (tuple(t.to(dev) for t in hx) if cell == "lstm" else hx.to(dev))
    ops = Ops()
    with ops:
        out1 = r(x1, hx1) if hx1 is not None else r(x1)
        _loss(cell, out1).backward()
    _loss(cell, out0).backward()
    flat0 = [out0[0], *(out0[1] if cell == "lstm" else [out0[1]])]
    flat1 = [out1[0], *(out1[1] if cell == "lstm" else [out1[1]])]
    for a, b in zip(flat0, flat1):
        torch.testing.assert_close(b.cpu(), a.detach(), atol=tol, rtol=tol)
    torch.testing.assert_close(x1.grad.cpu(), x0.grad, atol=tol, rtol=tol)
    for (n, p), q in zip(m.named_parameters(), r.parameters()):
        torch.testing.assert_close(q.grad.cpu(), p.grad, atol=tol, rtol=tol, msg=n)
    return ops.n


CONFIGS = list(itertools.product(("lstm", "gru"), (1, 2), (False, True), (True, False), (False, True)))


@pytest.mark.parametrize("cell,layers,bidir,bias,batch_first", CONFIGS, ids=str)
def test_one_node_per_layer_or_stack(dev, cell, layers, bidir, bias, batch_first):
    m, r = _pair(cell, num_layers=layers, bidirectional=bidir, bias=bias, batch_first=batch_first)
    r.to(dev)
    x = torch.randn(3, 6, 5, dtype=torch.float64) if batch_first else torch.randn(6, 3, 5, dtype=torch.float64)
    n = _check(cell, m, r, dev, x)
    for name, k in _nodes(cell, layers, bidir).items():
        assert n[name] == k, (name, n)
    assert n["aten._thnn_fused_lstm_cell.default"] == 0 and n["aten.mm.default"] == 0, n


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_given_initial_state(dev, cell):
    m, r = _pair(cell, num_layers=2, bidirectional=True)
    r.to(dev)
    h = torch.randn(4, 3, 7, dtype=torch.float64)
    hx = (h, torch.randn(4, 3, 7, dtype=torch.float64)) if cell == "lstm" else h
    _check(cell, m, r, dev, torch.randn(5, 3, 5, dtype=torch.float64), hx)


@pytest.mark.parametrize("cell", ["lstm", "gru"])
@pytest.mark.parametrize("shape", [(1, 3, 5), (4, 1, 5), (6, 5)], ids=str)
def test_one_step_one_sample_unbatched(dev, cell, shape):
    m, r = _pair(cell)
    r.to(dev)
    _check(cell, m, r, dev, torch.randn(*shape, dtype=torch.float64))


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_float32_within_rounding(dev, cell):
    m, r = _pair(cell, torch.float32, num_layers=2)
    r.to(dev)
    _check(cell, m, r, dev, torch.randn(9, 4, 5), tol=2e-5)


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_no_grad_records_the_forward_only(dev, cell):
    m, r = _pair(cell, num_layers=2)
    r.to(dev)
    x = torch.randn(4, 3, 5, dtype=torch.float64)
    ops = Ops()
    with torch.no_grad(), ops:
        y, _ = r(x.to(dev))
    assert ops.n[f"reflop.{cell}_stack.default"] == 1 and ops.n[f"reflop.{cell}_stack_backward.default"] == 0, ops.n
    torch.testing.assert_close(y.cpu(), m(x)[0].detach())


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_unused_outputs_send_no_gradients(dev, cell):
    """Only y[-1] reaches the loss (the live suite's classifier): the
    backward gets None for the states, not recorded zeros."""
    m, r = _pair(cell)
    r.to(dev)
    x = torch.randn(4, 3, 5, dtype=torch.float64)
    h = torch.randn(1, 3, 7, dtype=torch.float64)
    hx = (h, h.cos()) if cell == "lstm" else h
    hx1 = tuple(t.to(dev) for t in hx) if cell == "lstm" else hx.to(dev)
    ops = Ops()
    with ops:
        r(x.to(dev), hx1)[0][-1].sum().backward()
    m(x, hx)[0][-1].sum().backward()
    assert ops.n["aten.zeros_like.default"] == 0 and ops.n["aten.zeros.default"] == 0, ops.n
    for p, q in zip(m.parameters(), r.parameters()):
        torch.testing.assert_close(q.grad.cpu(), p.grad)


def test_dropout_between_layers_only(dev):
    """Dropout runs between layers, not after the last (PyTorch's order): a
    stack draws one mask per gap; in eval mode none."""
    _, r = _pair("lstm", torch.float32, num_layers=3, dropout=0.5)
    r.to(dev)
    x = torch.randn(4, 3, 5).to(dev)
    ops = Ops()
    with ops:
        r(x)[0].sum().backward()
    assert ops.n["reflop.lstm_stack.default"] == 1
    drops = ops.n["aten.native_dropout.default"] + ops.n["aten.bernoulli_.float"] + ops.n["aten.bernoulli.p"]
    assert drops == 2, ops.n
    r.eval()
    ops = Ops()
    with ops:
        r(x)
    assert ops.n["aten.native_dropout.default"] == 0 and ops.n["aten.bernoulli_.float"] == 0


def _unrolled(fn):
    """Run fn with the ops off: PyTorch's unrolled path."""
    from reflop import rnn

    saved = rnn.call
    rnn.call = lambda *a, **k: NotImplemented
    try:
        return fn()
    finally:
        rnn.call = saved


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_same_results_as_the_unrolled_path(dev, cell):
    _, r = _pair(cell, torch.float32, num_layers=2)
    r.to(dev)
    x = torch.randn(6, 3, 5)

    def step():
        r.zero_grad()
        out = r(x.to(dev))
        _loss(cell, out).backward()
        return [out[0].detach().cpu()] + [p.grad.cpu() for p in r.parameters()]

    for a, b in zip(step(), _unrolled(step)):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)


def test_packed_sequence_keeps_the_unrolled_path(dev):
    m, r = _pair("lstm")
    r.to(dev)
    x = torch.randn(5, 3, 5, dtype=torch.float64)
    p = pack_padded_sequence(x, torch.tensor([5, 3, 2]))
    ops = Ops()
    with ops:
        y, _ = r(PackedSequence(p.data.to(dev), p.batch_sizes, p.sorted_indices, p.unsorted_indices))
    assert ops.n["reflop.lstm.default"] == 0 and ops.n["aten._thnn_fused_lstm_cell.default"] == 5, ops.n
    torch.testing.assert_close(y.data.cpu(), m(p)[0].data.detach())


def test_proj_size_keeps_the_unrolled_path(dev):
    torch.manual_seed(0)
    m = torch.nn.LSTM(5, 7, proj_size=3).double()
    r = copy.deepcopy(m).to(dev)
    x = torch.randn(4, 2, 5, dtype=torch.float64)
    ops = Ops()
    with ops:
        y, _ = r(x.to(dev))
    assert ops.n["reflop.lstm.default"] == 0
    torch.testing.assert_close(y.cpu(), m(x)[0].detach())


def test_mixed_dtypes_keep_the_unrolled_path(dev):
    """Whatever PyTorch does with a float64 input to a float32 layer, the
    ops never see it."""
    _, r = _pair("gru", torch.float32)
    r.to(dev)
    ops = Ops()
    with ops, pytest.raises(Exception):  # noqa: B017 - PyTorch's own dtype error
        r(torch.randn(4, 2, 5, dtype=torch.float64).to(dev))[0].cpu()
    assert ops.n["reflop.gru.default"] == 0


def test_server_without_the_ops_keeps_the_unrolled_path(dev):
    from reflop.tensor import _session_for

    m, r = _pair("lstm")
    r.to(dev)
    sess = _session_for(dev)
    saved = set(sess.enabled)
    sess.enabled -= {"reflop.lstm_backward.default", "reflop.lstm_stack_backward.default"}
    try:
        n = _check("lstm", m, r, dev, torch.randn(4, 2, 5, dtype=torch.float64))
    finally:
        sess.enabled = saved
    assert n["reflop.lstm.default"] == 0 and n["reflop.lstm_stack.default"] == 0, n


def test_autocast_runs_it_in_bfloat16(dev):
    _, r = _pair("lstm", torch.float32, num_layers=2)
    r.to(dev)
    x = torch.randn(4, 2, 5)
    ops = Ops()
    with torch.autocast("reflop", dtype=torch.bfloat16), ops:
        y, (h, c) = r(x.to(dev))
    assert ops.n["reflop.lstm_stack.default"] == 1 and y.dtype == torch.bfloat16 and c.dtype == torch.bfloat16, ops.n
    y.float().sum().backward()
    assert r.weight_ih_l0.grad.dtype == torch.float32
    want = _unrolled(lambda: r.to(torch.bfloat16)(x.bfloat16().to(dev))[0].cpu())
    r.float()
    torch.testing.assert_close(y.cpu().float(), want.float(), atol=3e-2, rtol=3e-2)


def test_local_placement_runs_the_reference(dev):
    import reflop

    m, r = _pair("gru", num_layers=2, bidirectional=True)
    r.to(dev)
    x = torch.randn(4, 2, 5, dtype=torch.float64)
    with reflop.placement("local"), torch.no_grad():
        y, h = r(x.to(dev))
    torch.testing.assert_close(torch.as_tensor(y.cpu()), m(x)[0].detach())


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_double_backward(dev, cell):
    """A gradient penalty differentiates the RNN's gradients: with
    create_graph=True the backward records the unrolled layer's ops."""
    m, r = _pair(cell, num_layers=2)
    r.to(dev)
    x = torch.randn(4, 2, 5, dtype=torch.float64)

    def penalty(mod, xin):
        y = mod(xin)[0]
        gs = torch.autograd.grad(y.pow(2).sum(), list(mod.parameters()), create_graph=True)
        (sum(g.pow(2).sum() for g in gs) + y.sum()).backward()

    penalty(m, x)
    penalty(r, x.to(dev))
    for (n, p), q in zip(m.named_parameters(), r.parameters()):
        torch.testing.assert_close(q.grad.cpu(), p.grad, atol=1e-9, rtol=1e-9, msg=n)


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_captured_training_matches_eager(dev, cell):
    """reflop.capture replays the step with the ops in it."""
    import reflop

    def train(capture):
        _, r = _pair(cell, torch.float32, num_layers=2, batch_first=True)
        head = torch.nn.Linear(7, 3)
        mods = torch.nn.ModuleList([r, head]).to(dev)
        opt = torch.optim.SGD(mods.parameters(), lr=0.1, momentum=0.9)

        def step(x, y):
            opt.zero_grad(set_to_none=True)
            out = head(r(x)[0][:, -1])
            loss = torch.nn.functional.cross_entropy(out, y)
            loss.backward()
            opt.step()
            return loss

        f = reflop.capture(step) if capture else step
        g = torch.Generator().manual_seed(1)
        x, y = torch.randn(4, 6, 5, generator=g).to(dev), torch.randint(0, 3, (4,), generator=g).to(dev)
        losses = [float(f(x, y)) for _ in range(6)]
        return losses, [p.detach().cpu() for p in mods.parameters()], getattr(f, "replays", None)

    le, pe, _ = train(False)
    lc, pc, replays = train(True)
    assert replays, replays
    assert le == lc
    for a, b in zip(pe, pc):
        assert torch.equal(a, b)


def _stacks_off(sess):
    saved = set(sess.enabled)
    sess.enabled -= {f"reflop.{c}_stack{b}.default" for c in ("lstm", "gru") for b in ("", "_backward")}
    return saved


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_stack_dropout_masks_are_the_layers_own(dev, cell):
    """A stack's masks are drawn with the native_dropout calls the per-layer
    path makes on each layer's output, in the same order: the same seed
    gives the same masks, so the results agree to rounding (a different mask
    would change them by O(1))."""
    from reflop.tensor import _session_for

    def run(stack):
        _, r = _pair(cell, num_layers=3, dropout=0.5)
        r.to(dev)
        sess = _session_for(dev)
        saved = None if stack else _stacks_off(sess)
        try:
            torch.manual_seed(7)  # also seeds the reflop sessions (device.py)
            y, _ = r(torch.randn(6, 3, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(1)).to(dev))
            y.pow(2).sum().backward()
        finally:
            if saved is not None:
                sess.enabled = saved
        return [y.detach().cpu()] + [p.grad.cpu() for p in r.parameters()]

    for a, b in zip(run(True), run(False)):
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)


def test_stacks_beyond_the_limits_take_one_node_per_layer(dev):
    """17 layers is over a stack's limit; dropout 1 draws no masks in PyTorch."""
    for kw, layers in (({"num_layers": 17}, 17), ({"num_layers": 2, "dropout": 1.0}, 2)):
        m, r = _pair("gru", **kw)
        r.to(dev)
        ops = Ops()
        with ops:
            y, _ = r(torch.randn(3, 2, 5, dtype=torch.float64).to(dev))
        assert ops.n["reflop.gru_stack.default"] == 0 and ops.n["reflop.gru.default"] == layers, ops.n


# ---------------------------------------------------------------- bidirectional layers (GH#107)


def _bidir_off(sess):
    saved = set(sess.enabled)
    sess.enabled -= {f"reflop.{c}_bidir{b}.default" for c in ("lstm", "gru") for b in ("", "_backward")}
    return saved


@pytest.mark.parametrize("cell", ["lstm", "gru"])
@pytest.mark.parametrize("bias", [True, False])
def test_bidir_node_gives_the_per_direction_results_bit_for_bit(dev, cell, bias):
    """One node per bidirectional layer computes exactly what one node per
    direction and the recorded concatenation did: forward, every gradient."""
    from reflop.tensor import _session_for

    sess = _session_for(dev)

    def run(off):
        torch.manual_seed(0)
        _, r = _pair(cell, torch.float32, num_layers=2, bidirectional=True, bias=bias, dropout=0.0)
        r.to(dev)
        x = torch.randn(6, 3, 5).to(dev).requires_grad_()
        saved = _bidir_off(sess) if off else None
        ops = Ops()
        try:
            with ops:
                out = r(x)
                (out[0].pow(2).sum() + out[1].sum() if cell == "gru" else
                 out[0].pow(2).sum() + out[1][0].sum() + out[1][1].sum()).backward()
        finally:
            if saved is not None:
                sess.enabled = saved
        res = [out[0].detach().cpu(), x.grad.cpu()] + [p.grad.cpu() for p in r.parameters()]
        return res, ops.n

    a, na = run(False)
    b, nb = run(True)
    assert na[f"reflop.{cell}_bidir.default"] == 2 and na[f"reflop.{cell}.default"] == 0, na
    assert nb[f"reflop.{cell}_bidir.default"] == 0 and nb[f"reflop.{cell}.default"] == 4, nb
    for p, q in zip(a, b):
        assert torch.equal(p, q)


def test_bidir_dropout_between_layers_only(dev):
    _, r = _pair("gru", torch.float32, num_layers=3, bidirectional=True, dropout=0.5)
    r.to(dev)
    ops = Ops()
    with ops:
        r(torch.randn(4, 3, 5).to(dev))[0].sum().backward()
    assert ops.n["reflop.gru_bidir.default"] == 3 and ops.n["reflop.gru_bidir_backward.default"] == 3, ops.n
    drops = ops.n["aten.native_dropout.default"] + ops.n["aten.bernoulli_.float"] + ops.n["aten.bernoulli.p"]
    assert drops == 2, ops.n


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_bidir_double_backward(dev, cell):
    m, r = _pair(cell, num_layers=2, bidirectional=True)
    r.to(dev)
    x = torch.randn(4, 2, 5, dtype=torch.float64)

    def penalty(mod, xin):
        y = mod(xin)[0]
        gs = torch.autograd.grad(y.pow(2).sum(), list(mod.parameters()), create_graph=True)
        (sum(g.pow(2).sum() for g in gs) + y.sum()).backward()

    penalty(m, x)
    penalty(r, x.to(dev))
    for (n, p), q in zip(m.named_parameters(), r.parameters()):
        torch.testing.assert_close(q.grad.cpu(), p.grad, atol=1e-9, rtol=1e-9, msg=n)


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_bidir_captured_training_matches_eager(dev, cell):
    import reflop

    def train(capture):
        torch.manual_seed(0)
        _, r = _pair(cell, torch.float32, num_layers=2, bidirectional=True, batch_first=True)
        head = torch.nn.Linear(14, 3)
        mods = torch.nn.ModuleList([r, head]).to(dev)
        opt = torch.optim.SGD(mods.parameters(), lr=0.1, momentum=0.9)

        def step(x, y):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(head(r(x)[0][:, -1]), y)
            loss.backward()
            opt.step()
            return loss

        f = reflop.capture(step) if capture else step
        g = torch.Generator().manual_seed(1)
        x, y = torch.randn(4, 6, 5, generator=g).to(dev), torch.randint(0, 3, (4,), generator=g).to(dev)
        losses = [float(f(x, y)) for _ in range(6)]
        return losses, [p.detach().cpu() for p in mods.parameters()], getattr(f, "replays", None)

    le, pe, _ = train(False)
    lc, pc, replays = train(True)
    assert replays, replays
    assert le == lc
    for a, b in zip(pe, pc):
        assert torch.equal(a, b)


@pytest.mark.filterwarnings("ignore:.*running it on the client CPU")
@pytest.mark.parametrize("enforce_sorted", [True, False])
def test_pack_padded_sequence_of_reflop_tensors(dev, enforce_sorted):
    """GH#266: batch_sizes stays on the CPU, as PyTorch requires."""
    from torch.nn.utils.rnn import pad_packed_sequence

    m, r = _pair("lstm")
    r.to(dev)
    x = torch.randn(6, 4, 5, dtype=torch.float64, requires_grad=True)
    lengths = torch.tensor([6, 5, 3, 1] if enforce_sorted else [6, 3, 5, 1])

    def run(module, inp):
        y, n = pad_packed_sequence(module(pack_padded_sequence(inp, lengths, enforce_sorted=enforce_sorted))[0])
        y.sum().backward()
        g, x.grad = x.grad, None
        return y, n, g

    want, wn, wg = run(m, x)
    got, gn, gg = run(r, x.to(dev))
    assert gn.device.type == "cpu"
    torch.testing.assert_close(got.cpu(), want.detach())
    torch.testing.assert_close(gn, wn)
    torch.testing.assert_close(gg, wg)
