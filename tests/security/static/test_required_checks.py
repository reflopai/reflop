# SPDX-License-Identifier: Apache-2.0
"""The isolation probes are required checks on main. A path or branch filter
that skips them on a PR leaves the check "expected" and blocks it (ADR-201)."""

from __future__ import annotations

from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parents[3] / ".github/workflows/isolation.yml"


def test_the_isolation_probes_run_on_every_pull_request():
    w = yaml.safe_load(WORKFLOW.read_text())
    on = w[True]  # YAML 1.1 reads the key `on` as true
    assert "pull_request" in on and on["pull_request"] is None
    job = w["jobs"]["probes"]
    assert "if" not in job and job["strategy"]["matrix"] == {"userns": ["0", "1"]}
    # The names the ruleset on main asks for.
    assert job["name"] == "Sandbox probes (user namespaces ${{ matrix.userns == '1' && 'on' || 'off' }})"
