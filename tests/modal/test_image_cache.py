# SPDX-License-Identifier: Apache-2.0
"""The build cache of the Modal harness (runs in CI, without modal)."""

import importlib
import os
import sys
import types
from pathlib import Path

import pytest


@pytest.fixture
def image(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "modal", types.SimpleNamespace(Image=object))
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    monkeypatch.delitem(sys.modules, "image", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "shared"))  # not used
    yield importlib.import_module("image")
    sys.modules.pop("image", None)


def test_builds_are_kept_where_only_this_user_writes(image, tmp_path):
    d = image.cache_dir()
    assert d == tmp_path / ".cache" / "reflop-modal" and d.stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize("mode", [0o777, 0o720, 0o702])
def test_a_directory_others_could_write_to_is_refused(image, mode):
    d = image.cache_dir()
    (d / "build-1").mkdir()
    d.chmod(mode)
    with pytest.raises(SystemExit, match="others can write"):
        image.cache_dir()


def test_a_link_in_its_place_is_refused(image, tmp_path):
    (tmp_path / ".cache").mkdir()
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / ".cache" / "reflop-modal").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(SystemExit, match="not a directory of yours"):
        image.cache_dir()


def test_another_users_directory_is_refused(image, monkeypatch):
    image.cache_dir()
    monkeypatch.setattr(image.os, "getuid", lambda: os.geteuid() + 1)
    with pytest.raises(SystemExit, match="not a directory of yours"):
        image.cache_dir()


def test_a_build_that_fails_leaves_nothing_to_reuse(image):
    out = image.cache_dir() / "build-1"

    def broken(d):
        (d / "half").touch()
        raise RuntimeError("no network")

    with pytest.raises(RuntimeError):
        image.filled(out, broken)
    assert list(out.parent.iterdir()) == []
    assert (image.filled(out, lambda d: (d / "whole").touch()) / "whole").exists()
    image.filled(out, broken)  # kept, so not made again


def test_two_runs_of_one_build_share_the_first_result(image):
    out = image.cache_dir() / "build-1"

    def slower(d):
        (d / "second").touch()
        image.filled(out, lambda first: (first / "first").touch())

    assert [p.name for p in image.filled(out, slower).iterdir()] == ["first"]
    assert list(out.parent.iterdir()) == [out]
