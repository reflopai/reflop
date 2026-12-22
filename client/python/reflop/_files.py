# SPDX-License-Identifier: Apache-2.0
"""Reading and writing files in directories the Guest may not have filled:
a checkout with a `.reflop.toml`, a TensorPack somebody else built (ADR-192).
A symbolic link there names a file its author chose, so none is followed."""

from __future__ import annotations

import contextlib
import errno
import os
import secrets
import stat
from typing import BinaryIO

from .errors import ReflopError


def open_regular(path: str | os.PathLike) -> BinaryIO:
    """Open a regular file for reading. Raises ReflopError for a symbolic
    link, a device, a pipe or a directory, and OSError as open() does."""
    try:
        # O_NONBLOCK: opening a pipe nobody writes to must not wait.
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as e:
        if e.errno == errno.ELOOP:
            raise ReflopError(f"{os.fspath(path)} is a symbolic link; reflop reads only regular files here") from None
        raise
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ReflopError(f"{os.fspath(path)} is not a regular file")
    return os.fdopen(fd, "rb")


def check_replaceable(path: str | os.PathLike) -> os.stat_result | None:
    """The status of the regular file at path, or None if nothing is there.
    Raises ReflopError for anything else."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(st.st_mode):
        what = "a symbolic link" if stat.S_ISLNK(st.st_mode) else "not a regular file"
        raise ReflopError(f"{os.fspath(path)} is {what}; remove it and try again")
    return st


def replace_text(path: str | os.PathLike, text: str) -> None:
    """Write text to a new file and rename it over path, so nothing is ever
    written through a link: one made after the check is itself replaced. A
    replaced file's permissions are kept; a new one gets the umask's."""
    old = check_replaceable(path)
    tmp = f"{os.fspath(path)}.{secrets.token_hex(8)}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o666 if old is None else 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            if old is not None:
                os.fchmod(fd, old.st_mode & 0o777)
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise
