# SPDX-License-Identifier: Apache-2.0
"""GH#364: the Tier 2 capabilities the Owner turns off reach the worker by
name, and its dtype gates follow them: with "complex" off no complex tensor
enters the session, by graph, dtype argument, upload or restore, not only the
operators flagged "complex"."""

import os

import pytest
import torch
from helpers import NONE, B, F, I, call, graph, make_session, meta, register, tin
from reflop_worker import safetensors as st
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker._pb import graph_pb2 as gpb
from reflop_worker._pb import worker_pb2 as wpb
from reflop_worker.errors import ReflopError

C64, F32 = torch.complex64, torch.float32
H1 = b"\x01" * 16


def _refused(sess, env):
    r = call(sess, env)[0]
    assert r.WhichOneof("body") == "error", r
    assert "requires capability 'complex'" in r.error.message, r.error.message
    return r.error


@pytest.mark.parametrize("off", [(), ("complex",)])
def test_graph_meta(off):
    s = make_session(capabilities_off=off)
    assert ("complex" in s.caps) == (not off)
    g = graph(s, [(C64, (4,))], [("aten.neg.default", [tin(0)])], [(C64, (4,))])
    if not off:
        assert register(s, g).WhichOneof("body") == "graph_registered"
    else:
        _refused(s, cpb.Envelope(request_id=1, register_graph=cpb.RegisterGraph(graph=g)))


def test_dtype_argument():
    s = make_session(capabilities_off=("complex",))
    a = gpb.Arg(dtype=gpb.DTYPE_COMPLEX64)
    g = graph(s, [(F32, (4,))], [("aten._to_copy.default", [tin(0), a, NONE, NONE, NONE, B(False), NONE])],
              [(F32, (4,))])  # a float output, so the argument is what is refused
    _refused(s, cpb.Envelope(request_id=1, register_graph=cpb.RegisterGraph(graph=g)))


def test_upload():
    s = make_session(capabilities_off=("complex",))
    up = cpb.UploadTensor(handle=H1, meta=meta(C64, (4,)), data=torch.zeros(4, dtype=C64).numpy().tobytes(),
                          final=True)
    err = _refused(s, cpb.Envelope(request_id=1, upload_tensor=up))
    assert err.code == cpb.ERROR_BINDING and H1 not in s.handles.t


def test_restore(tmp_path):
    s = make_session(capabilities_off=("complex",))
    p = tmp_path / "snap"
    hb, _ = st.header([("a", C64, (4,))])
    p.write_bytes(hb + st.tensor_bytes(torch.zeros(4, dtype=C64)))
    fd = os.open(p, os.O_RDONLY)
    with pytest.raises(ReflopError) as e:
        s.snapshot_read(wpb.SnapshotRead(request_id=1, keys=["a"], handles=[H1]), fd)
    assert e.value.code == cpb.ERROR_BINDING and "capability 'complex'" in str(e.value)
    assert len(s.handles) == 0


def test_other_capabilities_stay():
    s = make_session(capabilities_off=("complex",))
    assert "linalg" in s.caps and "ctc" in s.caps
    g = graph(s, [(F32, (4,))], [("aten.mul.Scalar", [tin(0), F(2.0)]), ("aten.add.Scalar", [tin(0), I(1), I(1)])],
              [(F32, (4,)), (F32, (4,))], outputs=[(0, 0), (1, 0)])
    assert register(s, g).WhichOneof("body") == "graph_registered"


# float8 storage needs no float8 compute: a CPU session (no "fp8" capability)
# still takes float8 uploads and restores unless the Owner turned fp8 off
# (#390's review: the first version of this gate refused them).
@pytest.mark.parametrize("off", [(), ("fp8",)])
def test_fp8_storage_follows_the_owner_not_the_device(off, tmp_path):
    s = make_session(capabilities_off=off)
    assert "fp8" not in s.caps  # a CPU session
    f8 = torch.float8_e4m3fn
    up = cpb.UploadTensor(handle=H1, meta=meta(f8, (4,)), data=torch.zeros(4, dtype=f8).view(torch.uint8).numpy()
                          .tobytes(), final=True)
    r = call(s, cpb.Envelope(request_id=1, upload_tensor=up))[0]
    assert (r.WhichOneof("body") == "uploaded") == (not off), r
    p = tmp_path / "snap"
    hb, _ = st.header([("a", f8, (4,))])
    p.write_bytes(hb + st.tensor_bytes(torch.zeros(4, dtype=f8)))
    H2 = b"\x02" * 16
    fd = os.open(p, os.O_RDONLY)
    if off:
        with pytest.raises(ReflopError):
            s.snapshot_read(wpb.SnapshotRead(request_id=1, keys=["a"], handles=[H2]), fd)
    else:
        s.snapshot_read(wpb.SnapshotRead(request_id=1, keys=["a"], handles=[H2]), fd)
        assert H2 in s.handles.t


# An empty operator list is no operator when reflopd says it is the whole
# set (the Owner disabled every one); unset, it is the probe's "no
# restriction" (#390's review).
def test_an_empty_operator_list_restricts_when_reflopd_says_so():
    from helpers import make_session as ms
    from reflop_worker.core import Session

    base = ms()
    init = wpb.WorkerInit()
    init.CopyFrom(base.init)
    del init.enabled_op_ids[:]
    assert Session(init).enabled  # the probe: everything the device has
    init.enabled_ops_restricted = True
    assert Session(init).enabled == []
