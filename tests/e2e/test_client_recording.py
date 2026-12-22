# SPDX-License-Identifier: Apache-2.0
"""Client recording gaps found in the 2026-12-13 sweep (GH#267, GH#272).

Each case gave a wrong value, a wrong layout or an error where PyTorch on
the CPU gives a result: a conjugate-bit output meta, masked_select of 0-d
tensors, writes through expand/unfold/as_strided views, the autocast promote
policy, _batch_norm_with_update, and reflop.dataset(device=...) binding to
session 0.
"""

from __future__ import annotations

import os

import pytest
import reflop
import torch

DEVICE = "cuda" if torch.cuda.is_available() and os.environ.get("REFLOP_TEST_DEVICE", "cuda") == "cuda" else "cpu"


@pytest.fixture(scope="module")
def dev():
    return reflop.device(index=98, local=DEVICE)


@pytest.fixture(scope="module")
def dev2():
    return reflop.device(index=99, local=DEVICE)


def test_a_conjugate_output_meta_keeps_its_values_through_views(dev):
    # lu_solve(adjoint=True, left=False) of a complex system returns a
    # conjugate view; its meta carried the conj bit, which the server had
    # already resolved, so later views conjugated a second time.
    g = torch.Generator().manual_seed(0)
    a = torch.randn(4, 4, dtype=torch.complex64, generator=g) + 4 * torch.eye(4)
    b = torch.randn(3, 4, dtype=torch.complex64, generator=g)
    lu, piv = torch.linalg.lu_factor(a)
    want = torch.linalg.lu_solve(lu, piv, b, adjoint=True, left=False)
    got = torch.linalg.lu_solve(lu.to(dev), piv.to(dev), b.to(dev), adjoint=True, left=False)
    torch.testing.assert_close(got.cpu(), want)
    torch.testing.assert_close(got.t().cpu(), want.t())
    torch.testing.assert_close(got[1].cpu(), want[1])
    torch.testing.assert_close((got @ got.t()).cpu(), want @ want.t())


def test_masked_select_of_0d_tensors(dev):
    x = torch.tensor(-2.5)
    for m in (torch.tensor(True), torch.tensor(False)):
        got = torch.masked_select(x.to(dev), m.to(dev)).cpu()
        torch.testing.assert_close(got, torch.masked_select(x, m))


VIEWS = {
    "expand-same": lambda x: x[1:2].expand(1, 6),
    "unfold": lambda x: x.unfold(1, 2, 2),
    "slice-unfold": lambda x: x[1:].unfold(1, 3, 3),
    "slice-as_strided": lambda x: x[1:].as_strided((2, 2), (12, 2), 7),
    "interleaved-as_strided": lambda x: x.as_strided((3, 2), (2, 3)),  # offsets 0, 2, 3, 4, 5, 7
}


@pytest.mark.parametrize("name", VIEWS)
def test_write_through_a_view(dev, name):
    view = VIEWS[name]
    want = torch.arange(24.).reshape(4, 6)
    got = want.to(dev)
    view(want).mul_(-1)
    view(got).mul_(-1)
    torch.testing.assert_close(got.cpu(), want)


COMPLEX_VIEWS = {
    # Steps that change the element units or the values (view_as_real,
    # conj) stop the storage scatter: it scatters into their output and
    # inverts them.
    "view_as_real": (lambda x: torch.view_as_real(x)[:2].t().unfold(1, 2, 2), 1.0),
    "conj": (lambda x: x.view(2, 4).conj().t().unfold(1, 2, 2), 1j),
}


@pytest.mark.parametrize("name", COMPLEX_VIEWS)
def test_write_through_a_view_of_a_complex_tensor(dev, name):
    view, inc = COMPLEX_VIEWS[name]
    want = torch.full((8,), 2j, dtype=torch.complex64)
    got = want.to(dev)
    view(want).add_(inc)
    view(got).add_(inc)
    torch.testing.assert_close(got.cpu(), want)


@pytest.mark.parametrize("contiguous", [True, False])
def test_write_through_an_overlapping_view_raises_like_pytorch(dev, contiguous):
    x = torch.arange(24.).reshape(4, 6).to(dev)
    base = x if contiguous else x[1:]
    with pytest.raises(RuntimeError, match="single memory location"):
        base.unfold(0, 2, 1).mul_(-1)


def test_write_through_an_empty_overlapping_view(dev):
    x = torch.empty((0, 3)).to(dev)
    x.unfold(1, 2, 1).add_(1)
    assert x.cpu().shape == (0, 3)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_autocast_promotes_mixed_inputs(dev, dtype):
    a = torch.randn(8)
    b = torch.randn(8).to(dtype)
    with torch.autocast("reflop", dtype=dtype):
        got = torch.dot(a.to(dev), b.to(dev))
        same = torch.dot(b.to(dev), b.to(dev))
    assert got.dtype == torch.float32 and same.dtype == dtype
    torch.testing.assert_close(got.cpu(), torch.dot(a, b.float()))


def test_autocast_promote_ignores_cpu_tensors(dev):
    a = torch.randn(8).to(torch.bfloat16)
    with torch.autocast("reflop", dtype=torch.bfloat16):
        got = torch.atan2(a.to(dev), torch.tensor(0.5))
    assert got.dtype == torch.bfloat16


def test_autocast_promote_leaves_cpu_tensors_uncast(dev):
    a = torch.tensor([65504.0, 1.0], dtype=torch.float16)
    b = torch.tensor([65520.0, 1.0])  # 65520 is inf in float16
    with torch.autocast("reflop", dtype=torch.float16):
        got = torch.atan2(a.to(dev), b)
    torch.testing.assert_close(got.cpu(), torch.atan2(a, b))


@pytest.mark.parametrize("order", ["float16-first", "float32-first"])
def test_autocast_promote_does_not_depend_on_argument_order(dev, order):
    a, b = torch.randn(8).half(), torch.randn(8)
    args = (a, b) if order == "float16-first" else (b, a)
    with torch.autocast("reflop", dtype=torch.bfloat16):
        got = torch.dot(*(t.to(dev) for t in args))
    assert got.dtype == torch.float32
    torch.testing.assert_close(got.cpu(), torch.dot(a.float(), b))


def test_batch_norm_with_update(dev):
    g = torch.Generator().manual_seed(0)
    x, w, b = torch.randn(4, 3, 5, generator=g), torch.randn(3, generator=g), torch.randn(3, generator=g)
    rm, rv = torch.zeros(3), torch.ones(3)
    rm_r, rv_r = rm.to(dev), rv.to(dev)
    want = torch.ops.aten._batch_norm_with_update(x, w, b, rm, rv, 0.1, 1e-5)
    got = torch.ops.aten._batch_norm_with_update(x.to(dev), w.to(dev), b.to(dev), rm_r, rv_r, 0.1, 1e-5)
    for g_, w_ in zip(got[:3], want[:3]):
        torch.testing.assert_close(g_.cpu(), w_)
    assert got[3].shape == want[3].shape and got[3].dtype == want[3].dtype
    torch.testing.assert_close(rm_r.cpu(), rm)
    torch.testing.assert_close(rv_r.cpu(), rv)


@pytest.mark.parametrize("form", ["int", "str", "device"])
def test_dataset_binds_to_the_named_device(dev, dev2, monkeypatch, form):
    from reflop import session
    from reflop._pb import compute_pb2 as cpb
    from reflop._pb import data_pb2 as dpb
    from reflop._pb import graph_pb2 as gpb

    sess = session.by_index(99)
    asked = []

    def call(env, timeout=None):
        asked.append(env.WhichOneof("body"))
        info = dpb.DatasetInfo(name="d", dataset_id=b"x" * 16, num_samples=3)
        info.tensors.add(name="x").meta.CopyFrom(gpb.TensorMeta(dtype=gpb.DTYPE_FLOAT32, shape=[3, 2]))
        lst = dpb.DatasetList(datasets=[info])
        return cpb.Envelope(dataset_list=lst)

    monkeypatch.setattr(sess.conn, "call", call)
    device = {"int": 99, "str": "reflop:99", "device": torch.device("reflop", 99)}[form]
    ds = reflop.dataset("d", device=device)
    assert ds.sess is sess and len(ds) == 3 and asked == ["list_datasets"]


@pytest.mark.parametrize("device", ["cpu", torch.device("cuda", 99), 120])
def test_dataset_refuses_a_device_that_is_not_an_open_reflop_device(device):
    with pytest.raises(ValueError):
        reflop.dataset("d", device=device)
