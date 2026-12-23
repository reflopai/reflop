// SPDX-License-Identifier: Apache-2.0

package sandbox

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"strings"
	"testing"
	"unsafe"

	"golang.org/x/sys/unix"
)

const daemonChildEnv = "REFLOP_DAEMON_SANDBOX_CHILD"

func runDaemonChild(t *testing.T, mode string) string {
	t.Helper()
	cmd := exec.Command(os.Args[0], "-test.run=^$")
	cmd.Env = append(os.Environ(), daemonChildEnv+"="+mode, "TMPDIR="+t.TempDir())
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("child %s failed: %v\n%s", mode, err, out)
	}
	return string(out)
}

// daemonFilterChild installs the daemon filter on its locked thread and
// calls the syscalls the filter must deny. Each call is chosen to fail with
// another errno (or do nothing) without the filter, so EPERM proves the
// filter answered.
func daemonFilterChild() int {
	runtime.LockOSThread()
	if err := unix.Prctl(unix.PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0); err != nil {
		fmt.Println("nnp:", err)
		return 2
	}
	f, _ := DaemonFilter()
	if err := InstallFilterSelf(f); err != nil {
		fmt.Println("seccomp:", err)
		return 2
	}
	missing, _ := unix.BytePtrFromString("/nonexistent-reflop-chroot-target")
	calls := []struct {
		name string
		call func() unix.Errno
	}{
		// unshare(0) succeeds without the filter.
		{"unshare", func() unix.Errno { _, _, e := unix.RawSyscall(unix.SYS_UNSHARE, 0, 0, 0); return e }},
		// chroot of a missing path is ENOENT without the filter.
		{"chroot", func() unix.Errno {
			_, _, e := unix.RawSyscall(unix.SYS_CHROOT, uintptr(unsafe.Pointer(missing)), 0, 0)
			return e
		}},
		// process_madvise on fd -1 is EBADF without the filter.
		{"process_madvise", func() unix.Errno {
			_, _, e := unix.RawSyscall6(unix.SYS_PROCESS_MADVISE, ^uintptr(0), 0, 0, 0, 0, 0)
			return e
		}},
	}
	bad := 0
	for _, c := range calls {
		if e := c.call(); e != unix.EPERM {
			fmt.Printf("%s: got errno %d (%v), want EPERM\n", c.name, int(e), e)
			bad++
		}
	}
	if bad > 0 {
		return 1
	}
	return 0
}

func TestDaemonFilterDeniesNamespaceSyscalls(t *testing.T) {
	if !SeccompAvailable() {
		t.Skip("seccomp unavailable")
	}
	runDaemonChild(t, "filter")
}

// partlySandboxedChild makes the seccomp step of ReexecSandboxed fail after
// Landlock confined the thread. The error must say the process is only
// partly sandboxed, so that `reflopd serve` stops instead of serving.
func partlySandboxedChild() int {
	installDaemonFilter = func([]unix.SockFilter) error { return unix.EINVAL }
	tmp, err := os.MkdirTemp("", "reflop-partly-")
	if err != nil {
		fmt.Println(err)
		return 2
	}
	err = ReexecSandboxed([]PathRule{{Path: tmp, Access: AccessRead}}, nil, []string{"/nonexistent"})
	if !errors.Is(err, ErrPartlySandboxed) {
		fmt.Printf("ReexecSandboxed after Landlock returned %v; want ErrPartlySandboxed\n", err)
		return 1
	}
	fmt.Println("ok:", err)
	return 0
}

func TestReexecSandboxedReportsAPartialSandbox(t *testing.T) {
	if LandlockABI() <= 0 || !SeccompAvailable() {
		t.Skip("needs Landlock and seccomp")
	}
	if out := runDaemonChild(t, "partly"); !strings.Contains(out, "partly sandboxed") {
		t.Fatalf("unexpected child output:\n%s", out)
	}
}
