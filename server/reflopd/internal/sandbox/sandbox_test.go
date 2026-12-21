// SPDX-License-Identifier: Apache-2.0

package sandbox

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"testing"
	"unsafe"

	"golang.org/x/sys/unix"
)

const (
	childEnv     = "REFLOP_SECCOMP_CHILD"
	childFileEnv = "REFLOP_SECCOMP_CHILD_FILE"
)

func TestMain(m *testing.M) {
	if len(os.Args) > 1 && os.Args[1] == HelperArg {
		RunHelper()
		return
	}
	if os.Getenv(childEnv) == "1" {
		os.Exit(seccompChild())
	}
	switch os.Getenv(daemonChildEnv) {
	case "filter":
		os.Exit(daemonFilterChild())
	case "partly":
		os.Exit(partlySandboxedChild())
	}
	os.Exit(m.Run())
}

// seccompChild installs the worker filter (TSYNC) and checks syscalls.
func seccompChild() int {
	runtime.LockOSThread()
	// An Owner file the worker can name: metadata changes on it must fail.
	// Every check below is a no-op if it wrongly succeeds (same mode, same
	// mask, a read-only prlimit), so a hole never disturbs the test runner.
	ownerFile := os.Getenv(childFileEnv)
	ownerFd, err := unix.Open(ownerFile, unix.O_RDONLY, 0)
	if err != nil {
		fmt.Println("open owner file:", err)
		return 2
	}
	var ppidMask unix.CPUSet
	if err := unix.SchedGetaffinity(os.Getppid(), &ppidMask); err != nil {
		fmt.Println("sched_getaffinity(ppid):", err)
		return 2
	}
	// Made before the filter, which denies new sockets and lets fcntl,
	// ioctl and fallocate through by argument only.
	pipeR, pipeW, err := os.Pipe()
	if err != nil {
		fmt.Println("pipe:", err)
		return 2
	}
	sp, err := unix.Socketpair(unix.AF_UNIX, unix.SOCK_STREAM, 0)
	if err != nil {
		fmt.Println("socketpair:", err)
		return 2
	}
	scratchFd, err := unix.Open(ownerFile+".scratch", unix.O_RDWR|unix.O_CREAT|unix.O_EXCL, 0o600)
	if err != nil {
		fmt.Println("open scratch file:", err)
		return 2
	}
	// The flags the owner file has now: a FS_IOC_SETFLAGS that wrongly
	// succeeds writes them back unchanged. 0 where the filesystem has none.
	ownerFlags, _ := unix.IoctlGetUint32(ownerFd, unix.FS_IOC_GETFLAGS)
	if err := unix.Prctl(unix.PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0); err != nil {
		fmt.Println("nnp:", err)
		return 2
	}
	f, err := Policy{SelfPID: os.Getpid()}.Filter()
	if err != nil {
		fmt.Println(err)
		return 2
	}
	fp := sockFprog{Len: uint16(len(f)), Filter: &f[0]}
	if _, _, e := unix.Syscall(unix.SYS_SECCOMP, 1, 1 /* TSYNC */, uintptr(unsafe.Pointer(&fp))); e != 0 {
		fmt.Println("seccomp:", e)
		return 2
	}
	fails := 0
	expectErr := func(name string, err error) {
		if err == nil {
			fmt.Println("ALLOWED:", name)
			fails++
		}
	}
	expectOK := func(name string, err error) {
		if err != nil {
			fmt.Println("BLOCKED (should work):", name, err)
			fails++
		}
	}
	_, err = unix.Socket(unix.AF_INET, unix.SOCK_STREAM, 0)
	expectErr("socket(AF_INET)", err)
	_, err = unix.Socket(unix.AF_INET6, unix.SOCK_DGRAM, 0)
	expectErr("socket(AF_INET6)", err)
	_, err = unix.Socket(unix.AF_UNIX, unix.SOCK_STREAM, 0)
	expectErr("socket(AF_UNIX)", err)
	_, err = unix.Socket(unix.AF_NETLINK, unix.SOCK_RAW, 0)
	expectErr("socket(AF_NETLINK)", err)
	_, _, e := unix.RawSyscall(unix.SYS_EXECVE, 0, 0, 0)
	expectErr("execve", errnoErr(e))
	_, _, e = unix.RawSyscall6(unix.SYS_CLONE, uintptr(syscall.SIGCHLD), 0, 0, 0, 0, 0)
	expectErr("clone(fork)", errnoErr(e))
	_, _, e = unix.RawSyscall(unix.SYS_CLONE3, 0, 0, 0)
	if e != unix.ENOSYS {
		fmt.Println("clone3 should be ENOSYS, got", e)
		fails++
	}
	expectErr("ptrace(attach ppid)", unix.PtraceAttach(os.Getppid()))
	expectErr("kill(1, 0)", unix.Kill(1, 0))
	expectErr("kill(-1, 0)", unix.Kill(-1, 0))
	expectErr("kill(ppid, 0)", unix.Kill(os.Getppid(), 0))
	expectOK("kill(self, 0)", unix.Kill(os.Getpid(), 0))
	expectErr("unshare(NEWUSER)", unix.Unshare(unix.CLONE_NEWUSER))
	expectErr("mount", unix.Mount("none", "/tmp", "tmpfs", 0, ""))
	_, _, e = unix.Syscall(unix.SYS_BPF, 0, 0, 0)
	expectErr("bpf", errnoErr(e))
	_, _, e = unix.Syscall(unix.SYS_USERFAULTFD, 0, 0, 0)
	expectErr("userfaultfd", errnoErr(e))
	_, _, e = unix.Syscall(unix.SYS_IO_URING_SETUP, 1, 0, 0)
	expectErr("io_uring_setup", errnoErr(e))
	expectErr("setuid(0)", unix.Setuid(0))
	// Resource limits and CPU affinity: this process only.
	var rl unix.Rlimit
	expectErr("prlimit64(ppid, get)", unix.Prlimit(os.Getppid(), unix.RLIMIT_NOFILE, nil, &rl))
	expectErr("prlimit64(1, get)", unix.Prlimit(1, unix.RLIMIT_NOFILE, nil, &rl))
	expectOK("prlimit64(0, get)", unix.Prlimit(0, unix.RLIMIT_NOFILE, nil, &rl))
	expectOK("prlimit64(self, get)", unix.Prlimit(os.Getpid(), unix.RLIMIT_NOFILE, nil, &rl))
	expectOK("getrlimit", unix.Getrlimit(unix.RLIMIT_NOFILE, &rl))
	expectOK("setrlimit (unchanged)", unix.Setrlimit(unix.RLIMIT_NOFILE, &rl))
	expectErr("sched_setaffinity(ppid)", unix.SchedSetaffinity(os.Getppid(), &ppidMask))
	var own unix.CPUSet
	expectOK("sched_getaffinity(0)", unix.SchedGetaffinity(0, &own))
	expectOK("sched_setaffinity(0)", unix.SchedSetaffinity(0, &own))
	expectOK("sched_setaffinity(self)", unix.SchedSetaffinity(os.Getpid(), &own))
	// File metadata: Landlock does not mediate it.
	expectErr("chmod", unix.Chmod(ownerFile, 0o600))
	expectErr("fchmodat", unix.Fchmodat(unix.AT_FDCWD, ownerFile, 0o600, 0))
	expectErr("fchmod(read-only fd)", unix.Fchmod(ownerFd, 0o600))
	ownerPath, _ := unix.BytePtrFromString(ownerFile)
	atCWD := unix.AT_FDCWD
	_, _, e = unix.Syscall6(unix.SYS_FCHMODAT2, uintptr(atCWD), uintptr(unsafe.Pointer(ownerPath)), 0o600, 0, 0, 0)
	expectErr("fchmodat2", errnoErr(e))
	expectErr("utimensat(path)", unix.UtimesNanoAt(unix.AT_FDCWD, ownerFile, nil, 0))
	_, _, e = unix.Syscall6(unix.SYS_UTIMENSAT, uintptr(ownerFd), 0, 0, 0, 0, 0)
	expectErr("futimens", errnoErr(e))
	// fcntl and ioctl cannot set a SIGIO owner: with O_ASYNC the kernel
	// would signal that pid, which below Landlock ABI 6 nothing stops.
	// Owners only, never O_ASYNC, so a hole signals nobody.
	expectEPERM := func(name string, err error) {
		if err != unix.EPERM {
			fmt.Printf("%s: got %v, want EPERM from the filter\n", name, err)
			fails++
		}
	}
	rfd := int(pipeR.Fd())
	_, err = unix.FcntlInt(uintptr(rfd), unix.F_SETOWN, os.Getppid())
	expectEPERM("fcntl(F_SETOWN, ppid)", err)
	_, err = unix.FcntlInt(uintptr(rfd), unix.F_SETOWN, os.Getpid())
	expectEPERM("fcntl(F_SETOWN, self)", err)
	owner := struct{ Type, Pid int32 }{1 /* F_OWNER_PID */, int32(os.Getppid())}
	_, _, e = unix.Syscall(unix.SYS_FCNTL, uintptr(rfd), unix.F_SETOWN_EX, uintptr(unsafe.Pointer(&owner)))
	expectEPERM("fcntl(F_SETOWN_EX, ppid)", errnoErr(e))
	_, err = unix.FcntlInt(uintptr(rfd), unix.F_SETSIG, int(unix.SIGKILL))
	expectEPERM("fcntl(F_SETSIG)", err)
	// Leases block other processes' opens of the file; F_NOTIFY signals.
	_, err = unix.FcntlInt(uintptr(ownerFd), unix.F_SETLEASE, unix.F_RDLCK)
	expectEPERM("fcntl(F_SETLEASE)", err)
	_, err = unix.FcntlInt(uintptr(rfd), unix.F_NOTIFY, 0)
	expectEPERM("fcntl(F_NOTIFY)", err)
	_, err = unix.FcntlInt(uintptr(rfd), 1029, 0) // not a command (yet): denied
	expectEPERM("fcntl(unknown command)", err)
	err = unix.IoctlSetPointerInt(sp[0], 0x8901 /* FIOSETOWN */, os.Getppid())
	expectEPERM("ioctl(FIOSETOWN)", err)
	err = unix.IoctlSetPointerInt(sp[0], unix.SIOCSPGRP, os.Getppid())
	expectEPERM("ioctl(SIOCSPGRP)", err)
	// The control socket's network namespace is the host's: no interface list.
	ifbuf := make([]byte, 4096)
	ifc := struct {
		Len int32
		_   int32
		Buf uintptr
	}{Len: int32(len(ifbuf)), Buf: uintptr(unsafe.Pointer(&ifbuf[0]))}
	_, _, e = unix.Syscall(unix.SYS_IOCTL, uintptr(sp[0]), unix.SIOCGIFCONF, uintptr(unsafe.Pointer(&ifc)))
	expectEPERM("ioctl(SIOCGIFCONF)", errnoErr(e))
	runtime.KeepAlive(ifbuf)
	// Inode flags need only ownership, not a writable descriptor.
	_, err = unix.IoctlGetUint32(ownerFd, unix.FS_IOC_GETFLAGS)
	expectEPERM("ioctl(FS_IOC_GETFLAGS)", err)
	err = unix.IoctlSetPointerInt(ownerFd, unix.FS_IOC_SETFLAGS, int(ownerFlags))
	expectEPERM("ioctl(FS_IOC_SETFLAGS)", err)
	var fsx [28]byte // struct fsxattr
	_, _, e = unix.Syscall(unix.SYS_IOCTL, uintptr(ownerFd), 0x401c5820 /* FS_IOC_FSSETXATTR */, uintptr(unsafe.Pointer(&fsx)))
	expectEPERM("ioctl(FS_IOC_FSSETXATTR)", errnoErr(e))
	// fallocate: mode 0 only (FALLOC_FL_KEEP_SIZE ignores RLIMIT_FSIZE).
	expectEPERM("fallocate(KEEP_SIZE)", unix.Fallocate(scratchFd, unix.FALLOC_FL_KEEP_SIZE, 0, 4096))
	expectEPERM("fallocate(PUNCH_HOLE)", unix.Fallocate(scratchFd, unix.FALLOC_FL_PUNCH_HOLE|unix.FALLOC_FL_KEEP_SIZE, 0, 4096))
	// Mode 0 reaches the kernel; a filesystem without fallocate says so.
	if err := unix.Fallocate(scratchFd, 0, 0, 4096); err != unix.EOPNOTSUPP {
		expectOK("fallocate(0)", err)
	}
	// What the C library, Python and the GPU driver use keeps working.
	fl, err := unix.FcntlInt(uintptr(rfd), unix.F_GETFL, 0)
	expectOK("fcntl(F_GETFL)", err)
	_, err = unix.FcntlInt(uintptr(rfd), unix.F_SETFL, fl|unix.O_NONBLOCK)
	expectOK("fcntl(F_SETFL, O_NONBLOCK)", err)
	_, err = unix.FcntlInt(uintptr(rfd), unix.F_SETFD, unix.FD_CLOEXEC)
	expectOK("fcntl(F_SETFD)", err)
	dup, err := unix.FcntlInt(uintptr(rfd), unix.F_DUPFD_CLOEXEC, 0)
	expectOK("fcntl(F_DUPFD_CLOEXEC)", err)
	unix.Close(dup)
	_, err = unix.FcntlInt(uintptr(rfd), unix.F_GETPIPE_SZ, 0)
	expectOK("fcntl(F_GETPIPE_SZ)", err)
	lk := unix.Flock_t{Type: unix.F_WRLCK}
	expectOK("fcntl(F_OFD_SETLK)", unix.FcntlFlock(uintptr(scratchFd), unix.F_OFD_SETLK, &lk))
	_, err = unix.IoctlGetInt(rfd, 0x541b /* FIONREAD */)
	expectOK("ioctl(FIONREAD)", err)
	_, err = unix.IoctlGetTermios(rfd, unix.TCGETS)
	if err != unix.ENOTTY {
		fmt.Println("ioctl(TCGETS) on a pipe should reach the kernel (ENOTTY), got", err)
		fails++
	}
	pipeR.Close()
	pipeW.Close()
	unix.Close(sp[0])
	unix.Close(sp[1])
	unix.Close(scratchFd)
	unix.Close(ownerFd)
	// Normal work keeps running, threads included.
	done := make(chan int)
	for i := 0; i < 8; i++ {
		go func(i int) {
			b := make([]byte, 1<<20)
			b[i] = 1
			done <- int(b[i])
		}(i)
	}
	s := 0
	for i := 0; i < 8; i++ {
		s += <-done
	}
	if s != 8 {
		fails++
	}
	fd, err := unix.Open("/dev/null", unix.O_RDONLY, 0)
	expectOK("open /dev/null", err)
	unix.Close(fd)
	if fails > 0 {
		return 1
	}
	return 0
}

func errnoErr(e unix.Errno) error {
	if e == 0 {
		return nil
	}
	return e
}

func TestWorkerSeccompFilter(t *testing.T) {
	if !SeccompAvailable() {
		t.Skip("seccomp unavailable")
	}
	owner := filepath.Join(t.TempDir(), "owner-file")
	if err := os.WriteFile(owner, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(os.Args[0], "-test.run=^$")
	cmd.Env = append(os.Environ(), childEnv+"=1", childFileEnv+"="+owner)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("seccomp child failed: %v\n%s", err, out)
	}
	st, err := os.Stat(owner)
	if err != nil {
		t.Fatal(err)
	}
	if st.Mode().Perm() != 0o600 {
		t.Fatalf("owner file mode changed to %v", st.Mode())
	}
}

func TestFilterFits(t *testing.T) {
	f, err := Policy{SelfPID: 1234}.Filter()
	if err != nil {
		t.Fatal(err)
	}
	if len(f) > 4096 || len(Encode(f)) != 8*len(f) {
		t.Fatalf("bad filter size %d", len(f))
	}
	d, _ := DaemonFilter()
	if len(d) == 0 {
		t.Fatal("empty daemon filter")
	}
}

// TestFilterFitsKernelLimit pins the seccomp program well below the
// kernel's 4096-instruction limit. Filter() fails past the limit, and a
// failure must never mean "run without seccomp" (SEC_SWEEP M2), so growth
// of the allow/deny lists should trip this test long before the limit.
func TestFilterFitsKernelLimit(t *testing.T) {
	f, err := Policy{SelfPID: 4242}.Filter()
	if err != nil {
		t.Fatal(err)
	}
	const budget = 3072
	if len(f) > budget {
		t.Fatalf("seccomp filter has %d instructions; keep it under %d (kernel limit 4096)", len(f), budget)
	}
	t.Logf("seccomp filter: %d instructions", len(f))
}

// Both layers are required (ADR-082): Landlock ABI 1 is enough, ABI 0 or no
// seccomp is a missing layer.
func TestMissingLayers(t *testing.T) {
	for _, c := range []struct {
		abi     int
		seccomp bool
		want    string
	}{
		{8, true, ""}, {1, true, ""}, {0, true, "Landlock"}, {-1, true, "Landlock"},
		{3, false, "seccomp"}, {0, false, "Landlock,seccomp"},
	} {
		if got := strings.Join(missingLayers(c.abi, c.seccomp), ","); got != c.want {
			t.Errorf("missingLayers(%d, %v) = %q, want %q", c.abi, c.seccomp, got, c.want)
		}
	}
}

// The helper hands the worker stdio, fds 3, 4 and 6 and nothing else. It
// marks the rest close-on-exec rather than closing them (the Go runtime's
// own descriptors live in that range, GH#367), so an inherited fd 7 must
// still be gone in the program it execs. Each descriptor is checked by what
// it names (readlink opens nothing, so no new descriptor takes a number).
func TestHelperPassesOnlyTheWorkerFDs(t *testing.T) {
	cfg, err := json.Marshal(ExecConfig{
		Argv:  []string{"/bin/sh", "-c", "for f in 3 4 6 7; do readlink /proc/self/fd/$f || echo none; done"},
		Rules: []PathRule{{Path: "/", Access: AccessRead | AccessExec}},
	})
	if err != nil {
		t.Fatal(err)
	}
	cfgR, cfgW, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := cfgW.Write(cfg); err != nil {
		t.Fatal(err)
	}
	cfgW.Close()
	dir := t.TempDir()
	file := func(name string) *os.File {
		f, err := os.Create(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		return f
	}
	cmd := exec.Command(os.Args[0], HelperArg)
	cmd.ExtraFiles = []*os.File{file("fd3"), file("fd4"), cfgR, file("fd6"), file("fd7")} // fds 3, 4, 5, 6, 7
	var stdout, stderr strings.Builder
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	if err := cmd.Run(); err != nil {
		t.Fatalf("helper: %v\n%s", err, stderr.String())
	}
	want := []string{filepath.Join(dir, "fd3"), filepath.Join(dir, "fd4"), filepath.Join(dir, "fd6"), "none"}
	if got := strings.Fields(stdout.String()); strings.Join(got, " ") != strings.Join(want, " ") {
		t.Fatalf("descriptors 3, 4, 6, 7 in the exec'd program: %v, want %v (fd 7 must be gone)", got, want)
	}
}
