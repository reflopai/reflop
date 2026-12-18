# SPDX-License-Identifier: Apache-2.0
"""GH#356: a server message with a field this client does not know is still refused (fail closed, I11), and the
error says that the Owner's reflopd is probably newer and how to update the client."""

from __future__ import annotations

import pytest


def _with_unknown_field(msg, number: int = 999):
    """msg's bytes plus a varint field `number` that msg's schema does not have, parsed back into msg's type."""
    from google.protobuf.internal import encoder

    raw = msg.SerializeToString() + encoder.TagBytes(number, 0) + encoder._VarintBytes(1)
    out = type(msg)()
    out.ParseFromString(raw)
    return out


def test_an_unknown_nested_field_names_the_update():
    import reflop
    from reflop._pb import auth_pb2 as apb
    from reflop._pb import capabilities_pb2 as kpb
    from reflop.client import _check_unknown
    from reflop.errors import ReflopError

    # The real case: a newer reflopd's DeviceInfo, inside AuthResult.capabilities.devices.
    dev = _with_unknown_field(kpb.DeviceInfo(name="gpu"))
    auth = apb.AuthResult(identity_name="guest", capabilities=kpb.ServerCapabilities(devices=[dev]))
    auth = apb.AuthResult.FromString(auth.SerializeToString())
    with pytest.raises(ReflopError) as e:
        _check_unknown(auth)
    text = str(e.value)
    assert text.startswith("server message has unknown fields")
    assert f"({reflop.__version__})" in text
    assert "reflop update" in text and "pip install -U reflop" in text


def test_known_fields_pass():
    from reflop._pb import auth_pb2 as apb
    from reflop._pb import capabilities_pb2 as kpb
    from reflop.client import _check_unknown

    _check_unknown(apb.AuthResult(identity_name="guest",
                                  capabilities=kpb.ServerCapabilities(devices=[kpb.DeviceInfo(name="gpu")])))
