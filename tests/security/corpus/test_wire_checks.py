# SPDX-License-Identifier: Apache-2.0
"""Invariant I11 on decoded frames (wire.py): unknown fields and undeclared
enum values are rejected anywhere in the tree.

wire.py runs a check generated per message type (wire_generated.py,
ADR-117) that reads only message and enum fields. These tests hold it to
the plain ListFields walk it replaced, kept here as the reference, on
random message trees with unknown fields and undeclared enum values planted
at random depths, and on hand-made frames."""

from __future__ import annotations

import random

import pytest
from reflop_worker import wire
from reflop_worker._pb import compute_pb2 as cpb
from reflop_worker._pb import graph_pb2 as gpb
from reflop_worker._pb import worker_pb2 as wpb

UNKNOWN = b"\xa8\x1f\x01"  # field 501, varint 1: no reFLOP message has a field 501


# ---------------------------------------------------------------- reference


def _rep(fd) -> bool:
    # FieldDescriptor.label is gone in protobuf 7; is_repeated is newer.
    return fd.is_repeated if hasattr(fd, "is_repeated") else fd.label == fd.LABEL_REPEATED


def ref_no_unknown(msg) -> None:
    from google.protobuf import unknown_fields

    if len(unknown_fields.UnknownFieldSet(msg)) > 0:
        raise wire.ProtocolError("unknown")
    for fd, value in msg.ListFields():
        if fd.message_type is None:
            continue
        if _rep(fd):
            for v in value:
                ref_no_unknown(v)
        else:
            ref_no_unknown(value)


def ref_enums(msg) -> None:
    for fd, value in msg.ListFields():
        if fd.enum_type is not None:
            for v in (value if _rep(fd) else [value]):
                if v not in fd.enum_type.values_by_number:
                    raise wire.ProtocolError("enum")
        elif fd.message_type is not None:
            for v in (value if _rep(fd) else [value]):
                ref_enums(v)


def rejects(f, msg) -> bool:
    try:
        f(msg)
    except wire.ProtocolError:
        return True
    return False


# ---------------------------------------------------------------- random trees


def fill(msg, rng: random.Random, depth: int, plant: list) -> None:
    """Set random fields of msg; plant: (probability of an unknown field,
    probability of an undeclared enum value)."""
    desc = msg.DESCRIPTOR
    in_oneof = {}
    for o in desc.oneofs:
        if o.fields and rng.random() < 0.7:
            in_oneof[o.name] = rng.choice(o.fields).name
    for fd in desc.fields:
        o = fd.containing_oneof
        if o is not None and in_oneof.get(o.name) != fd.name:
            continue
        if o is None and rng.random() < 0.5:
            continue
        n = rng.randint(0, 3) if _rep(fd) else 1
        for _ in range(n):
            if fd.message_type is not None:
                if depth >= 8:
                    break
                sub = getattr(msg, fd.name).add() if _rep(fd) else getattr(msg, fd.name)
                if not _rep(fd):
                    sub.SetInParent()
                fill(sub, rng, depth + 1, plant)
            elif fd.enum_type is not None:
                declared = [v.number for v in fd.enum_type.values]
                v = rng.choice([max(declared) + 1, -3, 1 << 20]) if rng.random() < plant[1] else rng.choice(declared)
                if _rep(fd):
                    getattr(msg, fd.name).append(v)
                else:
                    setattr(msg, fd.name, v)
            elif fd.type == fd.TYPE_BYTES:
                v = rng.randbytes(rng.randint(0, 8))
                if _rep(fd):
                    getattr(msg, fd.name).append(v)
                else:
                    setattr(msg, fd.name, v)
            elif fd.type == fd.TYPE_STRING:
                v = "x" * rng.randint(0, 4)
                if _rep(fd):
                    getattr(msg, fd.name).append(v)
                else:
                    setattr(msg, fd.name, v)
            elif fd.type == fd.TYPE_BOOL:
                if _rep(fd):
                    getattr(msg, fd.name).append(True)
                else:
                    setattr(msg, fd.name, True)
            elif fd.cpp_type in (fd.CPPTYPE_FLOAT, fd.CPPTYPE_DOUBLE):
                if _rep(fd):
                    getattr(msg, fd.name).append(1.5)
                else:
                    setattr(msg, fd.name, 1.5)
            else:
                if _rep(fd):
                    getattr(msg, fd.name).append(rng.randint(0, 100))
                else:
                    setattr(msg, fd.name, rng.randint(0, 100))
    if rng.random() < plant[0]:
        msg.MergeFromString(UNKNOWN)


# Enum fields are a small part of a random WorkerEnvelope tree: 0.2 plants
# one in a few percent of the trees, whatever the seed.
@pytest.mark.parametrize("plant", [(0.0, 0.0), (0.02, 0.0), (0.0, 0.2), (0.02, 0.2)])
def test_same_verdicts_as_the_listfields_walk(plant):
    rng = random.Random(hash(plant) & 0xFFFF)
    seen = {"unknown": 0, "enum": 0, "clean": 0}
    for _ in range(400):
        env = wpb.WorkerEnvelope()
        fill(env, rng, 0, plant)
        # Through the wire as the worker gets it.
        msg = wpb.WorkerEnvelope()
        msg.ParseFromString(env.SerializeToString())
        u, e = rejects(ref_no_unknown, msg), rejects(ref_enums, msg)
        assert rejects(wire.check_no_unknown, msg) == u
        assert rejects(wire.check_enums, msg) == e
        assert rejects(wire.check_frame, msg) == (u or e)
        seen["unknown"] += u
        seen["enum"] += e
        seen["clean"] += not (u or e)
    # The generator reached each outcome it was set up for.
    assert seen["clean"] > 0
    if plant[0]:
        assert seen["unknown"] > 0
    if plant[1]:
        assert seen["enum"] > 0


# ---------------------------------------------------------------- hand-made frames


def _execute() -> wpb.WorkerEnvelope:
    ex = cpb.Execute(graph_hash=b"\x01" * 32)
    for i in range(3):
        ex.bindings.add(handle=bytes([i]) * 16)
    ex.bindings.add(scalar=cpb.InlineScalar(i=3))
    for _ in range(3):
        ex.outputs.add(kind=cpb.OutputSpec.KIND_STORE, handle=b"\x02" * 16)
    return wpb.WorkerEnvelope(client=cpb.Envelope(request_id=1, execute=ex))


def _parsed(msg) -> wpb.WorkerEnvelope:
    out = wpb.WorkerEnvelope()
    out.ParseFromString(msg.SerializeToString())
    return out


def test_clean_execute_passes():
    wire.check_frame(_parsed(_execute()))


def test_unknown_field_in_a_repeated_element():
    env = _execute()
    env.client.execute.outputs[2].MergeFromString(UNKNOWN)
    with pytest.raises(wire.ProtocolError, match="OutputSpec"):
        wire.check_frame(_parsed(env))


def test_unknown_field_under_a_oneof_member():
    env = _execute()
    env.client.execute.bindings[3].scalar.MergeFromString(UNKNOWN)
    with pytest.raises(wire.ProtocolError, match="InlineScalar"):
        wire.check_frame(_parsed(env))


def test_undeclared_enum_in_a_repeated_element():
    env = _execute()
    env.client.execute.outputs[1].kind = 99
    with pytest.raises(wire.ProtocolError, match="kind"):
        wire.check_frame(_parsed(env))


def test_undeclared_enum_under_a_oneof_member():
    env = _execute()
    env.client.execute.bindings[0].inline.meta.dtype = 1000
    with pytest.raises(wire.ProtocolError, match="dtype"):
        wire.check_frame(_parsed(env))


def test_undeclared_enum_in_a_graph():
    g = gpb.Graph(device=gpb.Device(kind=77))
    with pytest.raises(wire.ProtocolError):
        wire.check_frame(_parsed(wpb.WorkerEnvelope(client=cpb.Envelope(register_graph=cpb.RegisterGraph(graph=g)))))


def test_every_message_type_has_a_check():
    """A message type without a generated check is refused, not passed."""
    from reflop_worker import wire_generated
    from reflop_worker._pb import auth_pb2, capabilities_pb2, data_pb2

    seen = []

    def collect(d):
        seen.append(d.full_name)
        for nd in d.nested_types:
            collect(nd)

    for m in (auth_pb2, capabilities_pb2, cpb, data_pb2, gpb, wpb):
        for d in m.DESCRIPTOR.message_types_by_name.values():
            collect(d)
    have = {c.DESCRIPTOR.full_name for c in wire_generated.CHECKS}
    assert set(seen) == have

    from google.protobuf import struct_pb2

    with pytest.raises(wire.ProtocolError, match="no frame check"):
        wire.check_frame(struct_pb2.Struct())


def test_upload_data_is_not_read():
    """The check reads no bytes field: a large upload chunk costs it nothing."""
    env = wpb.WorkerEnvelope(client=cpb.Envelope(upload_tensor=cpb.UploadTensor(data=b"\x00" * (64 << 20))))
    msg = _parsed(env)
    import time

    t0 = time.perf_counter()
    wire.check_frame(msg)
    assert time.perf_counter() - t0 < 0.005
    msg.client.upload_tensor.MergeFromString(UNKNOWN)
    with pytest.raises(wire.ProtocolError):
        wire.check_frame(msg)


def test_undeclared_value_after_declared_ones_in_a_repeated_enum():
    from reflop_worker._pb import capabilities_pb2 as kpb

    info = kpb.DeviceInfo()
    info.dtypes.extend([gpb.DTYPE_FLOAT32, gpb.DTYPE_INT64, 1000])
    with pytest.raises(wire.ProtocolError, match="dtypes"):
        wire.check_enums(info)
