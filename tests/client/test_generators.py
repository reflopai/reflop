# SPDX-License-Identifier: Apache-2.0
"""Explicit generators of a reFLOP session (reflop/_generators.py, ADR-171),
on in-process sessions: a generator of the session's worker draws exactly
what the same generator draws on that device natively, its methods act on
the worker in order with the queued ops, and dropped generators are
released."""

from __future__ import annotations

import gc

import pytest
import reflop
import torch
from reflop import _generators as Gen
from reflop import session
from reflop._pb import compute_pb2 as cpb
from reflop.errors import ReflopError


@pytest.fixture(scope="module")
def dev(devname):
    return reflop.device(index=116, local=devname)


def _native(devname, seed):
    return torch.Generator(device=devname).manual_seed(seed)


def _worker(dev):
    return session.of_device(dev).conn.worker.generators


def test_draws_match_a_native_generator_on_the_device(dev, devname):
    g = torch.Generator(device=dev).manual_seed(1234)
    n = _native(devname, 1234)
    assert torch.equal(torch.randn(5, device=dev, generator=g).cpu(), torch.randn(5, device=devname, generator=n).cpu())
    x, y = torch.empty(6, device=dev), torch.empty(6, device=devname)
    x.uniform_(-1, 1, generator=g)
    y.uniform_(-1, 1, generator=n)
    assert torch.equal(x.cpu(), y.cpu())
    p = torch.full((16,), 0.3)
    assert torch.equal(torch.bernoulli(p.to(dev), generator=g).cpu(), torch.bernoulli(p.to(devname), generator=n).cpu())
    assert torch.equal(torch.multinomial(p.to(dev), 4, generator=g).cpu(),
                       torch.multinomial(p.to(devname), 4, generator=n).cpu())
    assert torch.equal(g.get_state(), n.get_state())
    if devname == "cuda":
        assert g.get_offset() == n.get_offset()
    # The default generator is not touched: its second draw is the same
    # with a draw from g between them.
    torch.manual_seed(0)
    torch.randn(3, device=dev).cpu()
    b = torch.randn(3, device=dev).cpu()
    torch.manual_seed(0)
    torch.randn(3, device=dev).cpu()
    torch.randn(3, device=dev, generator=g)
    assert torch.equal(torch.randn(3, device=dev).cpu(), b)


def test_methods_act_on_the_worker_in_order(dev, devname):
    g = torch.Generator(device=dev)
    assert g.initial_seed() == 67280421310721 == torch.Generator().initial_seed()
    assert g.manual_seed(9) is g and g.initial_seed() == 9
    first = torch.rand(4, device=dev, generator=g)  # queued, not sent yet
    g.manual_seed(9)  # after it: the queued op drew from the first seed
    second = torch.rand(4, device=dev, generator=g)
    assert torch.equal(first.cpu(), second.cpu())
    st = g.get_state()
    a = torch.rand(3, device=dev, generator=g).cpu()
    assert g.set_state(st) is g
    assert torch.equal(torch.rand(3, device=dev, generator=g).cpu(), a)
    c = g.clone_state()
    assert torch.equal(torch.rand(3, device=dev, generator=c).cpu(), torch.rand(3, device=dev, generator=g).cpu())
    if devname == "cuda":
        shared = g.graphsafe_get_state()
        x = torch.rand(2, device=dev, generator=shared).cpu()  # advances g too: one state
        g2 = torch.Generator(device=dev)
        g2.graphsafe_set_state(shared)
        assert not torch.equal(torch.rand(2, device=dev, generator=g2).cpu(), x)
    else:
        with pytest.raises(RuntimeError, match="not supported"):  # as a native CPU generator refuses it
            g.graphsafe_get_state()
    s = g.seed()
    assert g.initial_seed() == s and 0 <= s < 1 << 64
    with pytest.raises(RuntimeError, match="Overflow"):
        g.manual_seed(1 << 64)
    with pytest.raises(TypeError, match="ByteTensor"):
        g.set_state(torch.zeros(3))
    if devname == "cuda":
        with pytest.raises(RuntimeError, match="multiple of 4"):
            g.set_offset(3)
        assert g.set_offset(8) is g and g.get_offset() == 8
        if hasattr(torch._C.Generator, "philox_state"):
            seed, offset, intra = g.philox_state(4)
            assert (int(seed), int(offset), int(intra)) == (g.initial_seed() - (1 << 64) if g.initial_seed() >= 1 << 63
                                                           else g.initial_seed(), 8, 0)
    with pytest.raises(TypeError, match="cannot be pickled"):
        import pickle

        pickle.dumps(g)


def test_ops_the_client_would_run_locally_refuse_a_session_generator(dev):
    # The server has no randperm.generator, cauchy, poisson...: the client
    # CPU would draw from the local stand-in, not the generator (ADR-171).
    g = torch.Generator(device=dev)
    x = torch.rand(4, device=dev)
    for f in (lambda: torch.randperm(5, device=dev, generator=g), lambda: x.clone().cauchy_(generator=g),
              lambda: torch.poisson(x, generator=g)):
        with pytest.raises(reflop.UnsupportedOperatorError, match="cannot take a generator of the reflop device"):
            f()
    assert torch.equal(x.clone().exponential_(generator=g.manual_seed(1)).cpu(),
                       x.clone().exponential_(generator=torch.Generator(device=dev).manual_seed(1)).cpu())


def test_other_generators_are_refused_as_pytorch_refuses_them(dev):
    with pytest.raises(RuntimeError, match="Expected a 'cuda' device type for generator but found 'cpu'"):
        torch.randn(2, device=dev, generator=torch.Generator())
    other = reflop.device(index=114, local="cpu")
    g = torch.Generator(device=other)
    with pytest.raises(ReflopError, match="another reFLOP session"):
        torch.randn(2, device=dev, generator=g)


def test_dropped_generators_are_released(dev):
    sess = session.of_device(dev)
    g = torch.Generator(device=dev)
    n = g._id
    assert n in _worker(dev).t and "_send_frees" in vars(sess)
    keep = torch.randn(3, device=dev, generator=g)  # queued: the trace keeps g
    del g
    gc.collect()
    assert n in Gen._live  # not before its work is sent
    keep.cpu()
    gc.collect()
    (torch.ones(2, device=dev) + 1).cpu()  # the next frees carry the release
    sess.synchronize()
    assert n not in _worker(dev).t and n not in sess.generators.ids


def test_a_new_worker_keeps_or_remakes_live_generators(dev, monkeypatch):
    sess = session.of_device(dev)
    g = torch.Generator(device=dev).manual_seed(3)
    sent = []
    monkeypatch.setattr(Gen.state, "_request",
                        lambda s, op, **kw: sent.append(kw["generator"]) or cpb.SessionRuntimeReply())
    Gen.reapply(sess)
    (req,) = sent
    assert req.action == cpb.GeneratorRequest.ACTION_SYNC
    pairs = dict(zip(req.live, req.live_seeds, strict=True))
    assert pairs[g._id] == 3 and sess.generators.ids == set(req.live)


def test_the_worker_syncs_and_releases(dev):
    w = _worker(dev)
    g = torch.Generator(device=dev).manual_seed(4)
    req = cpb.GeneratorRequest(action=cpb.GeneratorRequest.ACTION_SYNC, live=[g._id, 77], live_seeds=[4, 9])
    r = cpb.SessionRuntimeReply()
    w.handle(req, r)
    assert 77 in w.t and w.t[77].initial_seed() == 9 and g._id in w.t
    assert list(r.live_seeds) == [4, 9]  # each one's seed now, in the request's order
    w.release([77])
    assert 77 not in w.t


def test_a_capture_replay_advances_the_generator(dev):
    g = torch.Generator(device=dev).manual_seed(11)

    def step(x):
        return x + torch.rand(4, device=dev, generator=g)

    f = reflop.capture(step)
    x = torch.zeros(4, device=dev)
    outs = [f(x).cpu() for _ in range(4)]
    assert len({tuple(o.tolist()) for o in outs}) == 4  # a new draw each call
    ref = torch.Generator(device=dev).manual_seed(11)
    want = [torch.rand(4, device=dev, generator=ref).cpu() for _ in range(4)]
    assert all(torch.equal(o, w) for o, w in zip(outs, want, strict=True))


def test_randint_and_bounded_random_draw_from_the_generator(dev, devname):
    g = torch.Generator(device=dev).manual_seed(5)
    n = _native(devname, 5)
    assert torch.equal(torch.randint(0, 100, (6,), device=dev, generator=g).cpu(),
                       torch.randint(0, 100, (6,), device=devname, generator=n).cpu())
    assert torch.equal(torch.empty(5, device=dev).random_(3, 9, generator=g).cpu(),
                       torch.empty(5, device=devname).random_(3, 9, generator=n).cpu())
    assert torch.equal(torch.empty(5, device=dev).random_(7, generator=g).cpu(),
                       torch.empty(5, device=devname).random_(7, generator=n).cpu())
    with pytest.raises(reflop.UnsupportedOperatorError, match="without bounds"):
        torch.empty(3, dtype=torch.int64, device=dev).random_(generator=g)
    with pytest.raises(reflop.UnsupportedOperatorError, match="without bounds"):
        torch.empty(3, device=dev).random_(generator=g)
    for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        # to=None: up to the largest integer the dtype holds exactly, as natively
        assert torch.equal(torch.empty(5, dtype=dt, device=dev).random_(5, None, generator=g).cpu(),
                           torch.empty(5, dtype=dt, device=devname).random_(5, None, generator=n).cpu()), dt
    with pytest.raises(RuntimeError, match="Expected a 'cuda' device type for generator"):
        torch.randint(0, 5, (2,), device=dev, generator=torch.Generator())


def test_a_cpu_generator_without_offsets_raises_pytorchs_error(dev, devname):
    if devname == "cuda":
        pytest.skip("CUDA generators have offsets")
    with pytest.raises(RuntimeError, match="does not use offset"):
        torch.Generator(device=dev).get_offset()


def test_an_older_owner_raises_a_not_implemented_error(dev, monkeypatch):
    from reflop._torch_compat import DeviceGeneratorError

    sess = session.of_device(dev)
    from types import SimpleNamespace

    monkeypatch.setattr(sess, "caps", SimpleNamespace(capabilities=[c for c in sess.caps.capabilities
                                                                    if c != Gen.CAPABILITY]))
    with pytest.raises(DeviceGeneratorError, match="or newer") as e:
        torch.Generator(device=dev)
    assert isinstance(e.value, NotImplementedError)


def test_random_on_the_default_generator_draws_the_dtypes_range(dev):
    # Up to 2**digits inclusive for floats, as natively; int64 and bool
    # with low only draw too.
    for dt, top in ((torch.float16, 2048), (torch.bfloat16, 256), (torch.float32, 1 << 24), (torch.float64, 1 << 53)):
        x = torch.empty(4000, dtype=dt, device=dev).random_().cpu().double()
        assert torch.equal(x, x.round()) and 0 <= x.min() and x.max() <= top, dt
        y = torch.empty(4000, dtype=dt, device=dev).random_(5, None).cpu().double()
        assert 5 <= y.min() and y.max() <= top, dt
    assert torch.empty(8, dtype=torch.int64, device=dev).random_(5, None).cpu().min() >= 5
    assert torch.empty(8, dtype=torch.bool, device=dev).random_(0, None).cpu().dtype == torch.bool
    with pytest.raises(reflop.UnsupportedOperatorError, match="int64"):
        torch.empty(3, dtype=torch.int64, device=dev).random_(5, None, generator=torch.Generator(device=dev))


def test_a_draw_nothing_reads_still_advances_its_generator(dev, devname):
    """Found by the live suite (GH#330) and in W8a's review: a random op
    whose result was dropped before a flush was left out of the graph, so
    the default generator, or an explicit one, did not advance."""
    def draws(d):
        torch.manual_seed(1)
        g = torch.Generator(device=d).manual_seed(5)
        torch.rand(4, device=d)  # dropped
        torch.rand(4, device=d, generator=g)  # dropped
        x = torch.empty(3, device=d).uniform_(generator=g)
        del x
        return torch.rand(4, device=d).cpu(), torch.rand(4, device=d, generator=g).cpu()

    for a, b in zip(draws(devname), draws(dev)):
        assert torch.equal(a, b)

    # Also when nothing else is live when the trace is sent: the read of a
    # generator's state sends the draw on its own.
    torch.manual_seed(1)
    torch.rand(4, device=devname)
    want = torch.rand(4, device=devname).cpu()
    torch.manual_seed(1)
    torch.rand(4, device=dev)
    session.of_device(dev).flush()
    assert torch.equal(torch.rand(4, device=dev).cpu(), want)


@pytest.mark.parametrize("layout", ["t", "step", "permute"])
@pytest.mark.parametrize("with_gen", [False, True])
def test_random_fills_a_strided_destination_in_memory_order(dev, devname, layout, with_gen):
    """random_(lo, hi) on a non-contiguous destination draws as natively:
    in its memory order (found in W8a's review)."""
    def draw(d):
        g = torch.Generator(device=d).manual_seed(3) if with_gen else None
        torch.manual_seed(3)
        x = {"t": lambda: torch.empty(4, 3, device=d).t(), "step": lambda: torch.empty(4, 6, device=d)[:, ::2],
             "permute": lambda: torch.empty(2, 3, 4, device=d).permute(2, 0, 1)}[layout]()
        return x.random_(0, 100, generator=g).cpu()

    assert torch.equal(draw(devname), draw(dev))


def test_initial_seed_follows_the_workers_state(dev, devname):
    g, h = torch.Generator(device=dev).manual_seed(1), torch.Generator(device=dev).manual_seed(9)
    assert g.set_state(h.get_state()) is g and g.initial_seed() == 9  # as natively: the state holds the seed
    if hasattr(g, "graphsafe_set_state") and devname == "cuda":
        assert g.graphsafe_set_state(h.graphsafe_get_state()) is g
    # The seed a recovery makes a generator from follows a reseeded alias
    # (they share one state), and a clone takes it.
    if hasattr(g, "graphsafe_get_state") and devname == "cuda":
        a = g.graphsafe_get_state()
        a.manual_seed(7)
        assert g._box[0] == 7 == g.clone_state()._box[0] == g.initial_seed()


def test_the_guest_keeps_the_workers_bound(dev, monkeypatch):
    keep = torch.Generator(device=dev)
    g = session.of_device(dev).generators
    monkeypatch.setattr(Gen, "GENERATORS_MAX", len(g.ids) - len(g.releasing) - len(g.dropped))
    with pytest.raises(RuntimeError, match="at most"):
        torch.Generator(device=dev)
    del keep


def test_local_placement_refuses_a_session_generator(dev):
    g = torch.Generator(device=dev)
    with reflop.placement("local"):
        with pytest.raises(reflop.UnsupportedOperatorError, match="cannot take a generator"):
            torch.bernoulli(torch.full((4,), 0.5).to(dev), generator=g)


def test_random_into_an_overlapping_destination_draws_nothing(dev, devname):
    """Refused before the draw is recorded, as natively (W8a review): the
    generator does not advance."""
    for gen, make in ((None, lambda: torch.empty(1, device=dev).expand(4)),
                      (torch.Generator(device=dev).manual_seed(2), lambda: torch.empty(1, device=dev).expand(4)),
                      # Strides PyTorch's own check calls too hard to tell:
                      # write() enumerates them and refuses.
                      (None, lambda: torch.empty(8, device=dev).as_strided((3, 2), (1, 1)))):
        if gen is not None:
            gen.manual_seed(2)
        torch.manual_seed(2)
        x = make()
        with pytest.raises(RuntimeError, match="single memory location"):
            x.random_(0, 100, generator=gen)
        got = torch.rand(4, device=dev, generator=gen).cpu()
        ref = torch.Generator(device=devname).manual_seed(2) if gen is not None else None
        torch.manual_seed(2)
        assert torch.equal(got, torch.rand(4, device=devname, generator=ref).cpu())


def test_a_capture_of_draws_only_still_draws(dev, devname):
    """A reflop.capture step whose only work is random draws runs them (W8a
    review): the generator advances as natively."""
    def step():
        torch.rand(4, device=dev)

    torch.manual_seed(5)
    s = reflop.capture(step)
    s()
    s()
    got = torch.rand(4, device=dev).cpu()
    torch.manual_seed(5)
    for _ in range(2):
        torch.rand(4, device=devname)
    assert torch.equal(got, torch.rand(4, device=devname).cpu())
