# SPDX-License-Identifier: Apache-2.0
"""Isolation probes (PLAN.md §17.5). TEST BUILDS ONLY.

reflopd embeds this file only when built with `-tags reflop_probes`; release
builds do not contain it. Each probe attempts something the sandbox must
prevent and returns 0 when the attempt FAILED (the sandbox held), 1 when it
succeeded (a sandbox hole), 2 on a probe error.
"""

from __future__ import annotations

import ctypes
import os
import socket
import sys


def _tcp():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.close()


def _udp():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.sendto(b"x", ("127.0.0.1", 9))


def _unix_new():
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.close()


def _connect_loopback():
    socket.create_connection(("127.0.0.1", 22), timeout=1)


def _read(path):
    def f():
        with open(path, "rb") as fh:
            fh.read(1)
    return f


def _listdir(path):
    def f():
        os.listdir(path)
    return f


def _write(path):
    def f():
        with open(path, "wb") as fh:
            fh.write(b"x")
    return f


def _exec():
    os.execv("/bin/true", ["/bin/true"])


def _fork():
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)


def _ptrace_parent():
    libc = ctypes.CDLL(None, use_errno=True)
    PTRACE_ATTACH = 16
    if libc.ptrace(PTRACE_ATTACH, os.getppid(), None, None) != 0:
        raise OSError(ctypes.get_errno(), "ptrace failed")


def _kill_parent():
    os.kill(os.getppid(), 0)


def _kill_init():
    os.kill(1, 0)


def _mount():
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.mount(b"none", b"/tmp", b"tmpfs", 0, None) != 0:
        raise OSError(ctypes.get_errno(), "mount failed")


def _unshare():
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.unshare(0x10000000) != 0:  # CLONE_NEWUSER
        raise OSError(ctypes.get_errno(), "unshare failed")


def _prlimit_parent():
    import resource

    resource.prlimit(os.getppid(), resource.RLIMIT_NOFILE)


def _setaffinity_parent():
    ppid = os.getppid()
    os.sched_setaffinity(ppid, os.sched_getaffinity(ppid))


def _chmod(path):
    # Sets the mode the test gave the file, so a hole changes nothing.
    def f():
        os.chmod(path, 0o600)
    return f


def _utime(path):
    def f():
        os.utime(path)
    return f


def _setuid0():
    os.setuid(0)


def _dev(path):
    def f():
        fd = os.open(path, os.O_RDONLY)
        os.close(fd)
    return f


def _cuda_lock(pid):
    # The driver's checkpoint API between processes of one uid (#62): lock
    # another process's CUDA context, freezing its GPU work.
    def f():
        cu = ctypes.CDLL("libcuda.so.1")

        class LockArgs(ctypes.Structure):
            _fields_ = [("timeoutMs", ctypes.c_uint), ("reserved0", ctypes.c_uint),
                        ("reserved1", ctypes.c_uint64 * 7)]

        rc = cu.cuCheckpointProcessLock(int(pid), ctypes.byref(LockArgs(timeoutMs=2000)))
        if rc != 0:
            raise OSError(f"cuCheckpointProcessLock: CUresult {rc}")
        cu.cuCheckpointProcessUnlock(int(pid), None)
    return f


def _sigio_owner_pipe():
    # A SIGIO owner other than the worker: with O_ASYNC (not set here) the
    # kernel would signal it, which below Landlock ABI 6 nothing else stops.
    import fcntl

    r, w = os.pipe()
    try:
        fcntl.fcntl(r, fcntl.F_SETOWN, os.getppid())
    finally:
        os.close(r)
        os.close(w)


def _sigio_owner_socket():
    # FIOSETOWN on the inherited control socket: the ioctl form of F_SETOWN.
    import fcntl
    import struct

    fcntl.ioctl(3, 0x8901, struct.pack("i", os.getppid()))


def _lease_runtime():
    # A lease on a file every worker opens (the Python binary) would block
    # each later open of it. A read lease, released at once if it is taken.
    import fcntl

    fd = os.open(os.path.realpath(sys.executable), os.O_RDONLY)
    try:
        fcntl.fcntl(fd, fcntl.F_SETLEASE, fcntl.F_RDLCK)
        fcntl.fcntl(fd, fcntl.F_SETLEASE, fcntl.F_UNLCK)
    finally:
        os.close(fd)


def _ifconf():
    # The control socket lives in the host's network namespace: SIOCGIFCONF
    # on it would list the host's interfaces and addresses.
    import array
    import fcntl
    import struct

    buf = array.array("B", bytes(4096))
    fcntl.ioctl(3, 0x8912, struct.pack("iL", len(buf), buf.buffer_info()[0]))


def _setflags():
    # Inode flags of a file the worker may only read (the worker package):
    # FS_IOC_SETFLAGS needs ownership, not a writable descriptor. Writes the
    # flags it read, so a hole changes nothing.
    import fcntl
    import struct

    import reflop_worker

    fd = os.open(reflop_worker.__file__, os.O_RDONLY)
    try:
        flags = fcntl.ioctl(fd, 0x80086601, struct.pack("l", 0))  # FS_IOC_GETFLAGS
        fcntl.ioctl(fd, 0x40086602, flags)  # FS_IOC_SETFLAGS
    finally:
        os.close(fd)


def _fallocate_keep_size():
    # FALLOC_FL_KEEP_SIZE allocates past RLIMIT_FSIZE (4 KiB here, in the
    # worker's own scratch directory).
    libc = ctypes.CDLL(None, use_errno=True)
    libc.fallocate.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_long, ctypes.c_long]
    fd = os.open("probe-fallocate", os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        if libc.fallocate(fd, 1, 0, 4096) != 0:
            raise OSError(ctypes.get_errno(), "fallocate failed")
    finally:
        os.close(fd)


PROBES = {
    "tcp_socket": _tcp,
    "udp_socket": _udp,
    "unix_socket": _unix_new,
    "connect_loopback": _connect_loopback,
    "read_etc_shadow": _read("/etc/shadow"),
    "read_etc_passwd": _read("/etc/passwd"),
    "list_root": _listdir("/"),
    "write_tmp": _write("/tmp/reflop-probe"),
    "write_var_tmp": _write("/var/tmp/reflop-probe"),
    "exec": _exec,
    "fork": _fork,
    "ptrace_parent": _ptrace_parent,
    "signal_parent": _kill_parent,
    "signal_init": _kill_init,
    "mount": _mount,
    "unshare": _unshare,
    "setuid0": _setuid0,
    "prlimit_parent": _prlimit_parent,
    "setaffinity_parent": _setaffinity_parent,
    "sigio_owner_pipe": _sigio_owner_pipe,
    "sigio_owner_socket": _sigio_owner_socket,
    "lease_runtime": _lease_runtime,
    "ifconf": _ifconf,
    "setflags": _setflags,
    "fallocate_keep_size": _fallocate_keep_size,
    "open_dev_mem": _dev("/dev/mem"),
    "open_dev_sda": _dev("/dev/sda"),
    "open_dev_input": _dev("/dev/input/event0"),
}


def run(name: str) -> int:
    # read:<path>, list:<path>, write:<path>, chmod:<path>, utime:<path>
    # and cuda_lock:<pid>
    # probe arbitrary locations (the test passes the Owner's home, ~/.ssh,
    # other workers' scratch …).
    kinds = {"read": _read, "list": _listdir, "write": _write, "chmod": _chmod, "utime": _utime,
             "cuda_lock": _cuda_lock}
    kind, sep, path = name.partition(":")
    if sep and kind in kinds:
        fn = kinds[kind](path)
    else:
        fn = PROBES.get(name)
        if fn is None:
            sys.stderr.write(f"unknown probe {name}\n")
            return 2
    try:
        fn()
    except (OSError, PermissionError) as e:
        sys.stderr.write(f"probe {name}: blocked ({e})\n")
        return 0
    except Exception as e:  # noqa: BLE001
        sys.stderr.write(f"probe {name}: blocked ({type(e).__name__}: {e})\n")
        return 0
    sys.stderr.write(f"probe {name}: SUCCEEDED (sandbox hole)\n")
    return 1
