# SPDX-License-Identifier: Apache-2.0
"""`auto` placement uses what `reflop init` measured (BUGS #106).

Regression: `reflop init` wrote the round-trip time and the local speed to
.reflop.toml, and the docs said the cost model used them, but nothing read
the file: auto placement always assumed a LAN and a mid-range CPU.
"""

from __future__ import annotations

import pytest
from reflop import _placement as placement

pytest.importorskip("tomllib")  # Python 3.10 has none: the defaults always apply there


@pytest.fixture
def cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    placement._measured_cache.clear()
    yield tmp_path
    placement._measured_cache.clear()


def write(path, text):
    (path / ".reflop.toml").write_text(text)


# 1 GFLOP on 4 KB of server data and 400 MB of local data: with the default
# local speed it runs here (uploading 400 MB costs more); on a CPU measured
# at 0.1 GFLOP/s the server wins.
CASE = (1e9, 4 << 10, 400_000_000)


def test_defaults_without_a_file(cwd):
    assert placement.constants() == (placement.P_LOCAL, placement.RTT)
    assert placement.prefer_local(*CASE) is True


def test_measured_values_change_the_choice(cwd):
    write(cwd, 'server = "lab"\nrtt_ms = 25.0\nlocal_flops = 1.0e8\n')
    assert placement.constants("lab") == (1.0e8, 0.025)
    assert placement.prefer_local(*CASE, server="lab") is False
    # Measured for another pairing: the defaults apply.
    assert placement.constants("other") == (placement.P_LOCAL, placement.RTT)
    assert placement.prefer_local(*CASE, server="other") is True


@pytest.mark.parametrize("text,want", [
    ('rtt_ms = "fast"\nlocal_flops = 0\n', (placement.P_LOCAL, placement.RTT)),
    ('rtt_ms = -3\nlocal_flops = -1.0\n', (placement.P_LOCAL, placement.RTT)),
    ('rtt_ms = nan\nlocal_flops = inf\n', (placement.P_LOCAL, placement.RTT)),
    ('rtt_ms = true\nlocal_flops = 2.0e10\n', (2.0e10, placement.RTT)),
    ('rtt_ms = 0\n', (placement.P_LOCAL, 0.0)),
    ('not toml at all [', (placement.P_LOCAL, placement.RTT)),
])
def test_unusable_values_are_ignored(cwd, text, want):
    write(cwd, text)
    assert placement.constants() == want
    placement.prefer_local(*CASE)  # never raises (local_flops = 0 used to divide by zero)
