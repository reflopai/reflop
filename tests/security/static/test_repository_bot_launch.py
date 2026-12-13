# SPDX-License-Identifier: Apache-2.0
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]


def test_coderabbit_configuration_only_opts_in_via_the_ci_label():
    policy = json.loads((ROOT / ".github/repository-bot.json").read_text())
    source = yaml.safe_load((ROOT / ".coderabbit.yaml").read_text())
    auto_review = source["reviews"]["auto_review"]
    assert auto_review == {
        "enabled": False,
        "auto_incremental_review": False,
        "drafts": True,
        "labels": [policy["coderabbit_label"]],
    }
    assert "/.coderabbit.yaml " in (ROOT / ".github/CODEOWNERS").read_text()


def test_review_label_events_share_a_queue():
    workflow = yaml.load((ROOT / ".github/workflows/repository-bot.yml").read_text(), Loader=yaml.BaseLoader)
    jobs = workflow["jobs"]
    review = jobs["review_label"]
    assert "github.event.action == 'synchronize'" in review["if"]
    assert "github.event_name == 'workflow_run'" in review["if"]
    group = review["concurrency"]["group"]
    assert "github.event.pull_request.head.repo.id || github.event.workflow_run.head_repository.id" in group
    assert "github.event.pull_request.head.ref || github.event.workflow_run.head_branch" in group
    assert review["concurrency"]["queue"] == "max"
    assert review["env"]["REFLOP_BOT_JOB"] == "review-label"
    assert review["steps"] is jobs["triage"]["steps"]


def test_privileged_bot_launch_ignores_checkout_import_paths(tmp_path):
    github = tmp_path / ".github"
    github.mkdir()
    for name in ("CODEOWNERS", "repository-bot.json"):
        shutil.copyfile(ROOT / ".github" / name, github / name)
    shutil.copytree(ROOT / "scripts/reflop_bot", tmp_path / "scripts/reflop_bot", ignore=shutil.ignore_patterns("__pycache__"))

    # These modules would shadow the standard library or identify the checkout
    # as importable if either the root or the scripts directory leaked onto sys.path.
    for path in ("json.py", "scripts/json.py", "scripts/__init__.py"):
        (tmp_path / path).write_text("raise ImportError('checkout module was loaded')\n")
    (tmp_path / "sitecustomize.py").write_text("print('unexpected site hook')\n")

    event = tmp_path / "event.json"
    event.write_text(json.dumps({
        "action": "opened",
        "repository": {"full_name": "reflopai/reflop"},
        "sender": {"login": "fixture[bot]"},
    }))
    workflow = yaml.load((ROOT / ".github/workflows/repository-bot.yml").read_text(), Loader=yaml.BaseLoader)
    step = next(step for step in workflow["jobs"]["triage"]["steps"] if step.get("name") == "Apply repository policy")
    result = subprocess.run(
        ["bash", "-ec", step["run"]],
        cwd=tmp_path,
        env={
            "PATH": os.pathsep.join((str(Path(sys.executable).parent), os.defpath)),
            "PYTHONPATH": os.pathsep.join((str(tmp_path), str(tmp_path / "scripts"))),
            "GITHUB_REPOSITORY": "reflopai/reflop",
            "GITHUB_EVENT_NAME": "issues",
            "GITHUB_EVENT_PATH": str(event),
            "REFLOP_BOT_SLUG": "fixture",
            "REFLOP_BOT_TOKEN": "fixture",
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
