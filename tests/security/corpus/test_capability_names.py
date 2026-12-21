# SPDX-License-Identifier: Apache-2.0
"""reflopd's [ops.capabilities] refuses a key it does not know (GH#364). The
Go config keeps two lists: the Tier 2 switches (its default keys) and the
protocol capabilities a worker reports (hide-only, ADR-171). Every name the
worker can report must be on one of them, or an Owner hiding it would have
their config refused."""

import re
from pathlib import Path

import torch
from reflop_worker import core

ROOT = Path(__file__).resolve().parents[3]
CONFIG = (ROOT / "server/reflopd/internal/config/config.go").read_text()


def _go_strings(var: str) -> set[str]:
    m = re.search(var + r" = (?:\[\]string|map\[string\]bool)\{(.*?)\n\t?\}", CONFIG, re.S)
    assert m, var
    return set(re.findall(r'"([a-z0-9_]+)"', m.group(1)))


def test_worker_capabilities_are_known_to_reflopd():
    protocol = _go_strings("protocolCapabilities")
    tier2 = _go_strings("c.Ops.Capabilities")
    assert set(core.CAPABILITY_KEYS) <= tier2
    names = set(core.detect_capabilities(torch.device("cpu"), None))
    # Reported on CUDA only: rnn_fused and fp8 (Tier 2), sdpa_flash and
    # sdpa_efficient_<dtype> (protocol; reflopd takes the prefix).
    names |= {"rnn_fused", "fp8", "sdpa_flash"}
    unknown = sorted(n for n in names if n not in tier2 | protocol)
    assert not unknown, f"add to protocolCapabilities in config.go: {unknown}"
    src = Path(core.__file__).read_text()
    for prefix in re.findall(r'caps\.add\("([a-z_]+)" \+', src):
        assert prefix == "sdpa_efficient_", f"a new capability prefix {prefix!r}: teach reflopd's knownCapability"
    # The efficient kernel's dtypes the worker probes: knownCapability takes these suffixes.
    m = re.search(r'"efficient": frozenset\(dt for dt in \(([^)]*)\)', src)
    assert m, "the efficient attention probe moved"
    probed = {d.strip().removeprefix("torch.") for d in m.group(1).split(",") if d.strip()}
    m2 = re.search(r'efficientDtypes = \[\]string\{([^}]*)\}', CONFIG)
    assert m2, "reflopd's efficientDtypes moved"
    accepted = set(re.findall(r'"([a-z0-9]+)"', m2.group(1)))
    assert probed and probed <= accepted, (probed, accepted)
