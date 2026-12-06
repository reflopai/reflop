# SPDX-License-Identifier: Apache-2.0
"""Files the client writes on the Guest machine (sweep D-7/I-7 and H-14).

The private key must end up mode 0600 even when an older, readable file is
in the way, and a key file others can read is refused. Resume files are
written through fresh temporary files, never through a predictable name
someone else could have placed, and odd file names in the resume directory
do not crash a resume."""

import os

import pytest


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("REFLOP_CLIENT_HOME", str(tmp_path))
    monkeypatch.setenv("REFLOP_NO_KEYCHAIN", "1")
    return tmp_path


def test_key_file_is_private_even_over_a_readable_one(home):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from reflop import keys

    f = home / "id_ed25519"
    f.write_bytes(b"an old key from a backup\n")
    f.chmod(0o644)  # O_CREAT|O_TRUNC used to keep this mode
    key = Ed25519PrivateKey.generate()
    assert keys.write_key_file(key) == f
    assert f.stat().st_mode & 0o777 == 0o600
    got = serialization.load_ssh_private_key(f.read_bytes(), password=None)
    assert got.public_key().public_bytes_raw() == key.public_key().public_bytes_raw()
    assert [p.name for p in home.iterdir()] == ["id_ed25519"]  # no temporary file left


def test_key_files_others_can_read_are_refused(home):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from reflop import keys

    f = keys.write_key_file(Ed25519PrivateKey.generate())
    assert keys.load_existing() is not None
    for mode in (0o640, 0o604):
        f.chmod(mode)
        with pytest.raises(PermissionError, match="readable by other users"):
            keys.load_existing()
    f.chmod(0o600)
    key_id = keys.public_bytes(keys.new_ssh_pairing_key()).hex()
    p = keys._scoped_path(key_id)
    p.chmod(0o644)
    with pytest.raises(PermissionError, match="readable by other users"):
        keys.pairing_key(key_id)


def test_resume_files_never_write_through_a_planted_name(tmp_path):
    from reflop.resuming import _atomic_write

    victim = tmp_path / "victim"
    victim.write_bytes(b"keep me")
    path = tmp_path / "reflop-resume.json"
    # The temporary name used to be predictable (<path>.tmp-<pid>), and it
    # was opened with O_TRUNC, following a link placed there.
    os.symlink(victim, f"{path}.tmp-{os.getpid()}")
    _atomic_write(str(path), b"{}")
    assert victim.read_bytes() == b"keep me"
    assert path.read_bytes() == b"{}"
    assert path.stat().st_mode & 0o777 == 0o600
    assert not [n for n in os.listdir(tmp_path) if n.startswith(".reflop-resume.json.tmp-")]


def test_generation_numbers_are_ascii_digits():
    from reflop.resuming import _is_number, _is_our_temp

    assert _is_number("12")
    assert not _is_number("²")  # isdigit() is True, int() raises ValueError
    assert not _is_number("١٢")  # Arabic-Indic digits: int() takes them, the files never have them
    assert not _is_number("")
    assert _is_our_temp(".cut-3.safetensors.tmp-abc123")
    assert _is_our_temp(".reflop-resume.json.tmp-x")
    assert not _is_our_temp("cut-3.safetensors")
    assert not _is_our_temp(".bashrc")
