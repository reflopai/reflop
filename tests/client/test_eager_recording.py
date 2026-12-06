# SPDX-License-Identifier: Apache-2.0
"""The client's eager recording path, made cheaper for GH#109 (ADR-100).

Each shortcut must give exactly what the code it replaced gave:

- reflop._tree walks plain tuples, lists and dicts itself and must match
  torch.utils._pytree on every structure, including the nodes it hands back
  to pytree (torch.Size, namedtuples, structseqs, OrderedDict, deque).
- normalize and the argument encoder read each schema once: same values,
  same defaults, and a fresh default list every call.
- Each op's kind (view, in-place view, mutating, functional) is read from its
  schema once: the same kind for every op in the opset.
- A view carries the output metas of its chain, so reading or writing
  through it runs no meta kernel. The metas must be the ones a replay would
  compute, and must not be used once the chain or the storage meta changes,
  or after reflop.capture seeds a view argument with a contiguous copy.
"""

from __future__ import annotations

import collections
import os

import pytest
import reflop
import torch
from reflop import _opset_generated as opset
from reflop import _tree
from reflop import tensor as rtensor
from reflop import trace as rtrace
from torch.utils import _pytree as pt

DEVICE = "cuda" if torch.cuda.is_available() and os.environ.get("REFLOP_TEST_DEVICE", "cuda") == "cuda" else "cpu"
aten = torch.ops.aten
X = torch.randn(4, 6, 5, generator=torch.Generator().manual_seed(109))

# ------------------------------------------------------------------ _tree

Pair = collections.namedtuple("Pair", "a b")


class ListSub(list):
    pass


class DictSub(dict):
    pass


TREES = {
    "leaf": 3,
    "none": None,
    "tensor": torch.ones(2),
    "flat_tuple": (1, 2.5, None, "s"),
    "nested": (1, [2, (3, 4)], {"b": 5, "a": [6, {"c": 7}]}),
    "empty": ((), [], {}),
    "dict_order": {"z": 1, "a": 2, "m": (3, 4)},
    "size": (torch.Size([2, 3]), [torch.Size([])]),
    "namedtuple": [Pair(1, (2, 3)), Pair([4], None)],
    "structseq": torch.max(torch.tensor([[1.0, 5.0], [3.0, 2.0]]), 1),
    "ordered_dict": collections.OrderedDict([("y", 1), ("x", [2, 3])]),
    "defaultdict": collections.defaultdict(list, {"k": [1, 2]}),
    "deque": collections.deque([1, (2, 3)]),
    "list_subclass": [ListSub([1, 2]), 3],
    "dict_subclass": (DictSub(a=1), 2),
    "deep": [[[[[1]]], (((2,),),)]],
}


@pytest.mark.parametrize("name", sorted(TREES))
def test_leaves_match_pytree(name):
    tree = TREES[name]
    want = pt.tree_flatten(tree)[0]
    got = _tree.leaves(tree)
    assert len(got) == len(want) and all(a is b for a, b in zip(got, want))


@pytest.mark.parametrize("name", sorted(TREES))
def test_tree_map_matches_pytree(name):
    tree = TREES[name]

    def fn(x):
        return ("mapped", x)

    want = pt.tree_map(fn, tree)
    got = _tree.tree_map(fn, tree)
    assert pt.tree_structure(got) == pt.tree_structure(want)
    assert type(got) is type(want)
    assert pt.tree_flatten(got)[0] == pt.tree_flatten(want)[0]


def test_tree_map_visits_leaves_in_leaves_order():
    tree = TREES["nested"]
    seen = []
    _tree.tree_map(seen.append, tree)
    assert seen == _tree.leaves(tree)


# ------------------------------------------------------------------ schemas


def _overloads():
    """Every opset op that is a PyTorch overload."""
    out = []
    for name in opset.OPS:
        ns, op, ov = name.split(".")
        pkt = getattr(getattr(torch.ops, ns, None), op, None)
        f = getattr(pkt, ov, None) if pkt is not None else None
        if f is not None:
            out.append(f)
    return out


OVERLOADS = _overloads()


def _normalize_before(func, args, kwargs):
    """trace.normalize before GH#109, reading the C++ schema every call."""
    vals = []
    for i, a in enumerate(func._schema.arguments):
        if a.kwarg_only:
            if a.name in kwargs:
                vals.append(kwargs[a.name])
            elif a.has_default_value():
                vals.append(a.default_value)
            else:
                raise TypeError(f"{func}: missing keyword argument {a.name}")
        elif i < len(args):
            vals.append(args[i])
        elif a.name in kwargs:
            vals.append(kwargs[a.name])
        elif a.has_default_value():
            vals.append(a.default_value)
        else:
            raise TypeError(f"{func}: missing argument {a.name}")
    return vals


def test_there_are_overloads_to_check():
    assert len(OVERLOADS) > 500


def test_normalize_matches_the_schema_for_every_op():
    for f in OVERLOADS:
        params = f._schema.arguments
        required = [a for a in params if not a.has_default_value()]
        pos = tuple(object() for a in required if not a.kwarg_only)
        kw = {a.name: object() for a in required if a.kwarg_only}
        # Only the leading required positionals go in args, as callers pass them.
        lead = 0
        while lead < len(params) and not params[lead].kwarg_only and not params[lead].has_default_value():
            lead += 1
        args = pos[:lead]
        kw.update({params[i].name: v for i, v in zip(range(lead, len(params)), pos[lead:])})
        assert rtrace.normalize(f, args, kw) == _normalize_before(f, args, kw), f
        # Every positional argument passed by position, defaults for the rest.
        if not any(a.kwarg_only and not a.has_default_value() for a in params):
            full = tuple(object() for a in params if not a.kwarg_only)
            assert rtrace.normalize(f, full, {}) == _normalize_before(f, full, {}), f


def test_normalize_reports_a_missing_argument():
    with pytest.raises(TypeError, match="missing argument other"):
        rtrace.normalize(aten.add.Tensor, (torch.ones(1),), {})
    with pytest.raises(TypeError, match="missing keyword argument"):
        rtrace.normalize(aten.arange.start_out, (0, 4), {})


def test_normalize_gives_a_fresh_default_list_every_call():
    f = aten.sum.dim_IntList  # dim: int[1]?  keepdim=False  dtype=None
    f2 = aten.amax.default  # dim: int[1] dim=[]
    a = rtrace.normalize(f2, (torch.ones(2),), {})
    a[1].append(99)
    b = rtrace.normalize(f2, (torch.ones(2),), {})
    assert b[1] == [] and a[1] is not b[1]
    assert rtrace.normalize(f, (torch.ones(2), [0]), {})[2] is False


def test_argument_types_are_parsed_as_before():
    for name, entry in opset.OPS.items():
        for (aname, atype, opt, core), spec in zip(rtrace._arg_types(name, entry), entry[3], strict=True):
            t = rtrace._base(spec[1])
            assert (aname, atype, opt, core) == (spec[0], spec[1], t.endswith("?"), t.rstrip("?")), name


def _kind_before(func):
    if torch.Tag.inplace_view in func.tags:
        return rtensor._INPLACE_VIEW
    if func.is_view:
        return rtensor._VIEW
    if any(a.alias_info is not None and a.alias_info.is_write for a in func._schema.arguments):
        return rtensor._MUTATING
    return rtensor._FUNCTIONAL


def test_every_op_keeps_its_kind():
    for f in OVERLOADS:
        assert rtensor._kind(f) == (str(f), _kind_before(f)), f
    assert rtensor._kind(aten.add_.Tensor)[1] == rtensor._MUTATING
    assert rtensor._kind(aten.t.default)[1] == rtensor._VIEW
    assert rtensor._kind(aten.t_.default)[1] == rtensor._INPLACE_VIEW
    assert rtensor._kind(aten.mm.default)[1] == rtensor._FUNCTIONAL


def test_meta_keys_keep_their_distinctions():
    sig = rtensor._sig
    assert sig(True) != sig(1) and sig(1) != sig(1.0)
    assert sig([1, 2]) != sig((1, 2))
    assert sig(0.5) == sig(2.0)  # output metas never depend on a float's value
    assert sig(torch.Size([2])) != sig((2,))
    with pytest.raises(TypeError):
        sig(object())


# ------------------------------------------------------------------ the device


@pytest.fixture(scope="module")
def dev():
    yield reflop.device(index=109, local=DEVICE)
    reflop.close()


def test_a_cached_meta_is_a_new_tensor_every_time(dev):
    x = X.to(dev)
    a = x + x
    b = x + x
    assert a._rf_meta is not b._rf_meta
    assert (a._rf_meta.shape, a._rf_meta.stride()) == (b._rf_meta.shape, b._rf_meta.stride())


def _replayed(t):
    """The metas of every step of t's chain, computed from the storage meta
    as value_of did before GH#109."""
    out, cur = [], t._rf_storage.meta
    for func, rest, k in t._rf_chain:
        a, kw = rtensor._rebind(func, [cur, *rest])
        metas = rtensor._flat_tensors(rtensor.run_meta(func, a, kw))
        out.append(metas)
        cur = metas[k or 0]
    return out


def _layouts(metas):
    return [(tuple(m.shape), m.stride(), m.storage_offset(), m.dtype) for m in metas]


VIEWS = {
    "t": lambda x: x[0].t(),
    "transpose": lambda x: x.transpose(0, 2),
    "permute": lambda x: x.permute(2, 0, 1),
    "view": lambda x: x.view(24, 5),
    "reshape_view": lambda x: x.reshape(4, 30),
    "expand": lambda x: x[:, :1].expand(4, 3, 5),
    "slice_step": lambda x: x[1:, ::2],
    "select": lambda x: x[2],
    "narrow_select": lambda x: x.narrow(1, 1, 3)[:, 0],
    "unsqueeze_squeeze": lambda x: x.unsqueeze(1).squeeze(1),
    "diagonal": lambda x: x.diagonal(0, 1, 2),
    "as_strided": lambda x: x.as_strided((3, 2), (5, 1), 4),
    "unbind_one": lambda x: x.unbind(1)[3],
    "split_one": lambda x: x.split(2, 1)[1],
    "split_sizes_one": lambda x: x.split([1, 0, 3, 2], 1)[2],
    "chunk_of_transpose": lambda x: x.transpose(0, 2).chunk(2, 1)[1],
    "unfold": lambda x: x.unfold(2, 2, 1),
    "tt": lambda x: x[0].t().t(),
    "detach_view": lambda x: x.detach()[1:3],
    "chain_of_many": lambda x: x.transpose(0, 1)[1:].unsqueeze(0).expand(2, 5, 4, 5)[1].permute(2, 0, 1),
}


@pytest.mark.parametrize("case", sorted(VIEWS))
def test_a_views_metas_are_the_ones_a_replay_computes(dev, case):
    x = X.clone().to(dev)
    v = VIEWS[case](x)
    known = rtensor.chain_metas(v)
    assert known is not None, "a view made by ops keeps its chain's metas"
    assert [_layouts(m) for m in known] == [_layouts(m) for m in _replayed(v)]
    assert torch.equal(v.cpu(), VIEWS[case](X.clone()))


@pytest.mark.parametrize("case", sorted(VIEWS))
def test_writing_through_a_view_matches_pytorch(dev, case):
    if case in ("expand", "unfold", "as_strided", "chain_of_many"):
        pytest.skip("PyTorch refuses in-place writes to overlapping views")
    x, want = X.clone().to(dev), X.clone()
    VIEWS[case](x).mul_(-3).add_(1)
    VIEWS[case](want).mul_(-3).add_(1)
    assert torch.equal(x.cpu(), want)


def test_in_place_views_extend_the_metas(dev):
    x = X.clone().to(dev)
    v = x[1:]
    v.transpose_(0, 2)
    v.unsqueeze_(0)
    assert [_layouts(m) for m in rtensor.chain_metas(v)] == [_layouts(m) for m in _replayed(v)]
    want = X.clone()[1:]
    want.transpose_(0, 2)
    want.unsqueeze_(0)
    assert torch.equal(v.cpu(), want)
    v.mul_(2)
    want.mul_(2)
    assert torch.equal(v.cpu(), want)


def test_metas_follow_param_data_swaps(dev):
    p = torch.nn.Parameter(X.clone().to(dev))
    v = X.clone().to(dev).transpose(0, 1)
    p.data = v
    assert p._rf_vmeta is v._rf_vmeta and rtensor.chain_metas(p) is not None
    assert torch.equal(p.detach().cpu(), X.transpose(0, 1))


def test_metas_are_not_used_for_another_chain_or_storage_meta(dev):
    x = X.clone().to(dev)
    v = x.transpose(0, 1)
    assert rtensor.chain_metas(v) is not None
    v._rf_chain = tuple(list(v._rf_chain))  # equal, but not the chain the metas were made for
    assert rtensor.chain_metas(v) is None
    assert torch.equal(v.cpu(), X.transpose(0, 1))
    w = x.transpose(0, 1)
    st = w._rf_storage
    st.meta = torch.empty_strided(tuple(st.meta.shape), st.meta.stride(), dtype=st.meta.dtype, device="meta")
    assert rtensor.chain_metas(w) is None
    assert torch.equal(w.cpu(), X.transpose(0, 1))  # the replay runs the meta kernels again


def test_value_of_runs_no_meta_kernel_for_a_view(dev, monkeypatch):
    x = X.clone().to(dev)
    v = x.transpose(0, 2)[1:].unsqueeze(0)
    calls = []
    real = rtensor.run_meta

    def spy(func, args, kwargs):
        calls.append(str(func))
        return real(func, args, kwargs)

    monkeypatch.setattr(rtensor, "run_meta", spy)
    (v * 2).sum().item()
    assert not [c for c in calls if c.split(".")[1] in ("transpose", "slice", "unsqueeze")]


def test_capture_with_a_copied_view_argument_does_not_use_the_bases_metas(dev):
    # reflop.capture seeds a view argument with a contiguous copy; a view of
    # that argument inside the step must be laid out from the copy, not the base.
    base = torch.arange(60.0).reshape(6, 10)
    b = base.to(dev)
    s = reflop.capture(lambda a: (a[1] * torch.arange(6.0, device=a.device)).sum() + a[:, 2:4].sum())
    for lo in (0, 0, 2, 4, 0, 1):
        a = b[:, lo:lo + 5].t()
        want = (base[:, lo:lo + 5].t()[1] * torch.arange(6.0)).sum() + base[:, lo:lo + 5].t()[:, 2:4].sum()
        assert s(a).item() == want.item()
    assert s.replays > 0


def test_after_a_copy_seed_later_steps_are_laid_out_from_the_copy(dev):
    # As reflop.capture seeds a view argument (Captured._arg_handles): the
    # chain's value is a contiguous copy, so a step after it must not take
    # the metas made from the base's layout.
    b = torch.arange(60.0).reshape(6, 10).to(dev)
    a = b[:, 0:5].t()  # (5, 6), strides (1, 10)
    c = a.contiguous()  # (5, 6), strides (6, 1)
    st, sess = a._rf_storage, a._rf_storage.session
    with sess.lock:
        rtensor.value_of(c)
        st.view_cache[a._rf_chain] = ((st.version, sess.epoch), c._rf_storage.value, c._rf_meta, "copy")
        r = a[1]
        assert _layouts(rtensor.chain_metas(r)[-1]) == [((6,), (10,), 1, torch.float32)]  # from the base
        v = rtensor.value_of(r)
    assert (tuple(v.meta.shape), v.meta.stride(), v.meta.storage_offset()) == ((6,), (1,), 6)
    assert torch.equal(r.cpu(), torch.arange(60.0).reshape(6, 10)[:, 0:5].t()[1])


def test_eager_training_matches_pytorch(dev):
    torch.manual_seed(0)
    local = torch.nn.Sequential(torch.nn.Linear(5, 8), torch.nn.ReLU(), torch.nn.Linear(8, 3))
    import copy

    remote = copy.deepcopy(local).to(dev)
    opts = [torch.optim.SGD(m.parameters(), lr=0.1, momentum=0.9) for m in (local, remote)]
    g = torch.Generator().manual_seed(1)
    for _ in range(4):
        xb, yb = torch.randn(7, 5, generator=g), torch.randint(0, 3, (7,), generator=g)
        for m, o, d in ((local, opts[0], "cpu"), (remote, opts[1], dev)):
            o.zero_grad()
            torch.nn.functional.cross_entropy(m(xb.to(d)), yb.to(d)).backward()
            o.step()
    for a, b in zip(local.parameters(), remote.parameters()):
        torch.testing.assert_close(b.detach().cpu(), a.detach(), atol=1e-5, rtol=1e-5)
