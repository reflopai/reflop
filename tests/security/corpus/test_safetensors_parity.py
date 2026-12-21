# SPDX-License-Identifier: Apache-2.0
"""The worker's safetensors parser and reflopd's (store/safetensors.go) agree
(ADR-188): the headers TestSafetensorsAgreesWithTheWorker refuses in Go are
refused here, and those it accepts are accepted."""

from __future__ import annotations

import struct

import pytest
from reflop_worker.safetensors import SafetensorsError, parse_header

OK = '"x":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}'

REFUSE = {
    "null in shape": '{"x":{"dtype":"U8","shape":[null,2],"data_offsets":[0,0]}}',
    "null in offsets": '{"x":{"dtype":"U8","shape":[2],"data_offsets":[null,2]}}',
    "float in shape": '{"x":{"dtype":"U8","shape":[2.0],"data_offsets":[0,2]}}',
    "bool in shape": '{"x":{"dtype":"U8","shape":[true],"data_offsets":[0,1]}}',
    "duplicate inner key": '{"x":{"dtype":"U8","shape":[2],"shape":[2],"data_offsets":[0,2]}}',
    "duplicate metadata": '{"__metadata__":{},"__metadata__":{},' + OK + "}",
    "metadata not object": '{"__metadata__":[1],' + OK + "}",
    "metadata number value": '{"__metadata__":{"a":1},' + OK + "}",
    "metadata dup key": '{"__metadata__":{"a":"b","a":"c"},' + OK + "}",
    "long name": '{"' + "n" * 257 + '":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}',
    "lone high surrogate": '{"x\\ud800":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}',
    "lone low surrogate": '{"x\\udc00":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}',
    "zero beside huge dims": '{"x":{"dtype":"U8","shape":[3,0,4611686018427387904],"data_offsets":[0,0]},'
                             '"y":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}',
}

ACCEPT = {
    "paired surrogates": '{"x\\ud83d\\ude00":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}',
    "tab and newline": "{" + OK + "}\t\n\r ",
    "escaped backslash u": '{"x\\\\ud800":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}',
    "surrogate in metadata": '{"__metadata__":{"note\\ud800":"\\udc00"},' + OK + "}",
}


def _file(hdr: bytes, data: bytes = b"\0\0") -> bytes:
    return struct.pack("<Q", len(hdr)) + hdr + data


@pytest.mark.parametrize("name", sorted(REFUSE))
def test_refused_like_go(name):
    f = _file(REFUSE[name].encode())
    with pytest.raises(SafetensorsError):
        parse_header(memoryview(f), len(f))


def test_invalid_utf8_refused():
    hdr = bytearray(("{" + OK + "}").encode())
    hdr[2] = 0xFF  # inside the name
    f = _file(bytes(hdr))
    with pytest.raises(SafetensorsError):
        parse_header(memoryview(f), len(f))


@pytest.mark.parametrize("name", sorted(ACCEPT))
def test_accepted_like_go(name):
    f = _file(ACCEPT[name].encode())
    parse_header(memoryview(f), len(f))
