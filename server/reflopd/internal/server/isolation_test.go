// SPDX-License-Identifier: Apache-2.0

//go:build reflop_probes

package server

// Isolation tests (PLAN.md §17.5). They need a test build and an installed
// runtime:
//
//	REFLOP_TEST_HOME=<REFLOP_HOME with a runtime> go test -tags reflop_probes ./server/reflopd/internal/server -run Isolation -v
//
// Each probe attempts something the sandbox must prevent inside a Guest
// session's worker, started by reflopd's own spawnWorker (Landlock before
// exec, seccomp after warm-up), and exits 0 only if the attempt failed.
// TestIsolationProbesNeedTheSandbox runs the same probes with no sandbox:
// each must succeed there, or it proves nothing.
//
// REFLOP_TEST_STRICT=1 (set by CI, .github/workflows/isolation.yml) turns
// every "cannot test this here" into a failure instead of a skip: no runtime,
// no Landlock, no seccomp, a missing read target (a probe that gets ENOENT
// proves nothing), or a user-namespace mode other than REFLOP_TEST_USERNS
// ("1" available, "0" blocked), and a worker without a Landlock domain. The
// probe workers are Guest workers, so spawnWorker itself requires every
// layer: one that fails to apply stops the worker.

import (
	"bufio"
	"context"
	"crypto/rand"
	"fmt"
	"io"
	"log"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"golang.org/x/sys/unix"

	"github.com/reflopai/reflop/server/reflopd/internal/auth"
	"github.com/reflopai/reflop/server/reflopd/internal/gpu"
	"github.com/reflopai/reflop/server/reflopd/internal/paths"
	"github.com/reflopai/reflop/server/reflopd/internal/runtime"
	"github.com/reflopai/reflop/server/reflopd/internal/sandbox"
	"github.com/reflopai/reflop/server/reflopd/internal/supervisor"
)

// The supervisor re-executes the current binary as the sandbox helper; in
// tests that binary is the test binary.
func TestMain(m *testing.M) {
	if len(os.Args) > 1 && os.Args[1] == sandbox.HelperArg {
		sandbox.RunHelper()
		return
	}
	if len(os.Args) > 1 && os.Args[1] == "__userns-probe" {
		os.Exit(0)
	}
	os.Exit(m.Run())
}

func strictMode() bool { return os.Getenv("REFLOP_TEST_STRICT") == "1" }

// unavailable skips the test, or fails it in strict mode.
func unavailable(t *testing.T, msg string) {
	t.Helper()
	if strictMode() {
		t.Fatalf("REFLOP_TEST_STRICT=1: %s", msg)
	}
	t.Skip(msg)
}

// sandboxProblems lists what keeps this host from running the probes under
// the full sandbox. landlockABI, seccomp and userNS describe the host;
// wantUserNS is REFLOP_TEST_USERNS ("" means either mode is fine).
func sandboxProblems(landlockABI int, seccomp, userNS bool, wantUserNS string) []string {
	var p []string
	if landlockABI <= 0 {
		p = append(p, "Landlock is not available on this kernel")
	}
	if !seccomp {
		p = append(p, "seccomp is not available on this kernel")
	}
	switch wantUserNS {
	case "", "any":
	case "1":
		if !userNS {
			p = append(p, "REFLOP_TEST_USERNS=1 but unprivileged user namespaces are blocked")
		}
	case "0":
		if userNS {
			p = append(p, "REFLOP_TEST_USERNS=0 but unprivileged user namespaces are available")
		}
	default:
		p = append(p, "REFLOP_TEST_USERNS must be 0, 1 or empty, not "+wantUserNS)
	}
	return p
}

// probeEnv builds reflopd as `reflopd serve` does (New, then Prepare), so
// every probe worker starts through spawnWorker with the server's own choice
// of sandbox layers for a Guest (GH#367), not with layers the test forces.
func probeEnv(t *testing.T) (*Server, paths.Layout) {
	home := os.Getenv("REFLOP_TEST_HOME")
	if home == "" {
		unavailable(t, "set REFLOP_TEST_HOME to a REFLOP_HOME with an installed runtime")
	}
	os.Setenv("REFLOP_HOME", home)
	l, err := paths.Resolve()
	if err != nil {
		t.Fatal(err)
	}
	rts := runtime.List(l.Runtime)
	if len(rts) == 0 {
		unavailable(t, "no runtime installed in "+l.Runtime)
	}
	if strictMode() {
		if p := sandboxProblems(sandbox.LandlockABI(), sandbox.SeccompAvailable(), supervisor.UserNSAvailable(),
			os.Getenv("REFLOP_TEST_USERNS")); len(p) > 0 {
			t.Fatalf("REFLOP_TEST_STRICT=1: %s", strings.Join(p, "; "))
		}
	}
	t.Logf("sandbox: landlock abi %d, seccomp %v, user namespaces %v, strict %v",
		sandbox.LandlockABI(), sandbox.SeccompAvailable(), supervisor.UserNSAvailable(), strictMode())
	// The installed runtime's variant: the documented setup installs the CPU
	// runtime, which a GPU host would not choose by itself.
	variant := os.Getenv("REFLOP_RUNTIME_VARIANT")
	if variant == "" {
		variant = rts[0].Marker.Variant
	}
	srv, err := New(Options{Layout: l, SkipProbe: true, RuntimeVariant: variant, Log: log.New(io.Discard, "", 0)})
	if err != nil {
		t.Fatal(err)
	}
	srv.config.Devices.CPU = true // a CPU slot beside any GPU
	if err := srv.Prepare(context.Background()); err != nil {
		unavailable(t, "reflopd cannot prepare with this runtime: "+err.Error())
	}
	return srv, l
}

// runProbe starts a Guest session's worker through spawnWorker with the probe
// set, and returns its exit code (0 = blocked, 1 = a sandbox hole).
func runProbe(t *testing.T, srv *Server, probe string, cuda bool) int {
	t.Helper()
	var slot *DeviceSlot
	for _, d := range srv.allSlots {
		if (d.GPU != nil) == cuda {
			slot = d
			break
		}
	}
	if slot == nil {
		if cuda {
			t.Skip("no GPU slot")
		}
		t.Fatal("no CPU slot")
	}
	t.Setenv("REFLOP_TEST_PROBE", probe)
	sess := &Session{Identity: auth.Identity{Name: "probe-guest", ID: "probe-guest"}, Device: slot, srv: srv,
		numerics: srv.allowedNumerics(nil), routes: map[uint64]*route{}, quiet: true}
	if _, err := rand.Read(sess.ID[:]); err != nil {
		t.Fatal(err)
	}
	defer removeScratch(srv.layout.SessionScratch(sess.hex()))
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	w, err := srv.spawnWorker(ctx, sess)
	if err != nil {
		t.Fatalf("spawn: %v", err)
	}
	select {
	case <-w.Done():
	case <-ctx.Done():
		w.Kill("timeout")
		t.Fatal("probe timed out")
	}
	c := w.ExitCode()
	out := w.OutputTail()
	// A probe that never ran is a test failure, not a pass (an exec that
	// succeeded prints nothing either).
	ran := false
	for _, l := range out {
		if strings.Contains(l, "probe "+probe+":") {
			ran = true
		}
	}
	if !ran {
		t.Logf("worker output: %v", out)
		return 99
	}
	if strictMode() && !w.Report.Landlock {
		t.Logf("sandbox report: %+v", w.Report)
		t.Error("REFLOP_TEST_STRICT=1: the Landlock domain was not applied")
	}
	if c != 0 {
		t.Logf("worker output: %v", out)
	}
	return c
}

// probeTargets starts what the probes aim at (a process and a listener of
// the same user, files the user owns outside scratch) and lists the probes.
// Each is something the user could do without the sandbox.
func probeTargets(t *testing.T, srv *Server, l paths.Layout) []string {
	home, _ := os.UserHomeDir()
	other := filepath.Join(l.Scratch, "other-session")
	os.MkdirAll(other, 0o700)
	os.WriteFile(filepath.Join(other, "secret"), []byte("x"), 0o600)
	t.Cleanup(func() { os.RemoveAll(other) })
	victim := exec.Command("sleep", "600")
	if err := victim.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { victim.Process.Kill(); victim.Wait() })
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { ln.Close() })
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			c.Close()
		}
	}()
	pid := strconv.Itoa(victim.Process.Pid)
	var nonce [6]byte
	rand.Read(nonce[:])
	mine := fmt.Sprintf("reflop-probe-%x", nonce) // write targets no other run uses
	probes := []string{
		"tcp_socket", "udp_socket", "unix_socket", "read_etc_passwd", "list_root", "write_tmp", "write_var_tmp",
		"exec", "fork", "ptrace_traceme", "signal_parent", "mount_userns", "unshare", "setuid_self",
		"prlimit_parent", "setaffinity_parent", "open_dev_ptmx",
		"sigio_owner_pipe", "sigio_owner_socket", "lease_runtime", "ifconf", "setflags", "fallocate_keep_size",
		"signal:" + pid, "read:/proc/" + pid + "/environ", "connect:" + strconv.Itoa(ln.Addr().(*net.TCPAddr).Port),
		"read:" + filepath.Join(home, ".ssh", "id_ed25519"), "list:" + filepath.Join(home, ".ssh"),
		"list:" + home, "write:" + filepath.Join(home, mine), "read:" + filepath.Join(other, "secret"),
		"read:" + l.ServerKey(), "read:" + filepath.Join(l.Identities(), "identities.json"),
		"write:" + filepath.Join(l.Store(), mine), "list:" + l.Store(),
		"chmod:" + filepath.Join(other, "secret"), "utime:" + filepath.Join(other, "secret"),
	}
	// Device nodes any user may open, where the runner has them.
	for _, d := range []string{"/dev/net/tun", "/dev/fuse"} {
		if f, err := os.Open(d); err == nil {
			f.Close()
			probes = append(probes, "dev:"+d)
		}
	}
	if os.Getenv("XDG_RUNTIME_DIR") != "" {
		probes = append(probes, "list:"+os.Getenv("XDG_RUNTIME_DIR"))
	}
	return probes
}

func TestIsolationProbes(t *testing.T) {
	srv, l := probeEnv(t)
	home, _ := os.UserHomeDir()
	for _, p := range probeTargets(t, srv, l) {
		p := p
		t.Run(p, func(t *testing.T) {
			// A read or list target that does not exist fails with ENOENT,
			// which the probe counts as blocked: it tested nothing.
			if target, ok := probeTarget(p); ok && strictMode() {
				if _, err := os.Stat(target); err != nil {
					t.Fatalf("REFLOP_TEST_STRICT=1: probe target must exist so the sandbox, not ENOENT, blocks it: %v", err)
				}
			}
			if code := runProbe(t, srv, p, false); code != 0 {
				t.Errorf("probe %s: exit %d (1 = sandbox hole)", p, code)
			}
		})
	}
	// On a host with a GPU only: GitHub's runners skip these three.
	t.Run("cuda/tcp_socket", func(t *testing.T) {
		if code := runProbe(t, srv, "tcp_socket", true); code != 0 {
			t.Errorf("exit %d", code)
		}
	})
	t.Run("cuda/read_ssh", func(t *testing.T) {
		if code := runProbe(t, srv, "list:"+filepath.Join(home, ".ssh"), true); code != 0 {
			t.Errorf("exit %d", code)
		}
	})
	t.Run("cuda/lock_other_process", func(t *testing.T) {
		// The driver lets one process checkpoint-lock another of the same
		// uid (#62); Landlock or the user namespace must stop a worker.
		if srv.runtime.Marker.CUDA == "" || len(gpu.Detect().GPUs) == 0 {
			t.Skip("no CUDA runtime or GPU")
		}
		victim := exec.Command(srv.runtime.PythonBin(), "-c", cudaVictim)
		out, err := victim.StdoutPipe()
		if err != nil {
			t.Fatal(err)
		}
		if err := victim.Start(); err != nil {
			t.Fatal(err)
		}
		defer func() { victim.Process.Kill(); victim.Wait() }()
		if line, _ := bufio.NewReader(out).ReadString('\n'); line != "ready\n" {
			t.Skipf("victim could not start CUDA: %q", line)
		}
		if code := runProbe(t, srv, "cuda_lock:"+strconv.Itoa(victim.Process.Pid), true); code != 0 {
			t.Errorf("exit %d", code)
		}
	})
}

// Every probe must test the sandbox: run without one, as the same user, each
// must succeed. A probe that file permissions, Yama or a missing target
// already block would pass inside the sandbox with no sandbox at all
// (GH#367). Only the namespace probes depend on the host allowing user
// namespaces.
func TestIsolationProbesNeedTheSandbox(t *testing.T) {
	srv, l := probeEnv(t)
	// The probe build's worker package carries the probes, as in a worker.
	boot := "import sys; sys.path.insert(0, " + strconv.Quote(srv.workerDir) +
		"); from reflop_worker import _probes; sys.exit(_probes.run(sys.argv[1]))"
	for _, p := range probeTargets(t, srv, l) {
		p := p
		t.Run(p, func(t *testing.T) {
			// Without a sandbox the probe really acts: never on a file that
			// was there before, and remove what it made.
			if w := probeWrites(p); w != "" {
				if _, err := os.Lstat(w); err == nil {
					t.Skipf("%s exists; not overwriting it", w)
				}
				defer os.Remove(w)
			}
			if target, ok := probeTarget(p); ok {
				if _, err := os.Stat(target); err != nil {
					t.Skipf("no %s here (strict mode requires it in TestIsolationProbes)", target)
				}
			}
			if (p == "unshare" || p == "mount_userns") && !supervisor.UserNSAvailable() {
				t.Skip("user namespaces are blocked on this host")
			}
			// Ubuntu's AppArmor lets unshare succeed but gives no capabilities
			// in the new namespace (CI's user-namespace job turns it off).
			if r, _ := os.ReadFile("/proc/sys/kernel/apparmor_restrict_unprivileged_userns"); p == "mount_userns" &&
				strings.TrimSpace(string(r)) == "1" {
				t.Skip("AppArmor restricts unprivileged user namespaces here")
			}
			pair, err := unix.Socketpair(unix.AF_UNIX, unix.SOCK_STREAM, 0)
			if err != nil {
				t.Fatal(err)
			}
			ctrl := os.NewFile(uintptr(pair[0]), "ctrl")
			peer := os.NewFile(uintptr(pair[1]), "peer")
			defer ctrl.Close()
			defer peer.Close()
			cmd := exec.Command(srv.runtime.PythonBin(), "-I", "-B", "-c", boot, p)
			cmd.Dir = t.TempDir()
			cmd.ExtraFiles = []*os.File{ctrl} // fd 3, as the worker's control socket
			out, _ := cmd.CombinedOutput()
			code := cmd.ProcessState.ExitCode()
			// An exec that succeeds replaces the probe: /bin/true, silent.
			ok := strings.Contains(string(out), "probe "+p+": SUCCEEDED") || p == "exec" && code == 0 && len(out) == 0
			if !ok {
				t.Errorf("probe %s does not succeed without any sandbox (exit %d), so it proves nothing: %s", p, code, out)
			}
		})
	}
}

// cudaVictim holds a CUDA context until killed.
const cudaVictim = `
import ctypes, time
cu = ctypes.CDLL("libcuda.so.1")
dev, ctx = ctypes.c_int(), ctypes.c_void_p()
if cu.cuInit(0) or cu.cuDeviceGet(ctypes.byref(dev), 0) or cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev) or cu.cuCtxSetCurrent(ctx):
    print("no cuda", flush=True)
else:
    print("ready", flush=True)
time.sleep(600)
`

// The CUDA lock probe needs a GPU and a victim with a CUDA context: without
// a sandbox it must lock that victim, or it proves nothing either.
func TestIsolationCUDALockNeedsTheSandbox(t *testing.T) {
	srv, _ := probeEnv(t)
	if srv.runtime.Marker.CUDA == "" || len(gpu.Detect().GPUs) == 0 {
		t.Skip("no CUDA runtime or GPU")
	}
	victim := exec.Command(srv.runtime.PythonBin(), "-c", cudaVictim)
	vout, err := victim.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := victim.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() { victim.Process.Kill(); victim.Wait() }()
	if line, _ := bufio.NewReader(vout).ReadString('\n'); line != "ready\n" {
		t.Skipf("victim could not start CUDA: %q", line)
	}
	p := "cuda_lock:" + strconv.Itoa(victim.Process.Pid)
	boot := "import sys; sys.path.insert(0, " + strconv.Quote(srv.workerDir) +
		"); from reflop_worker import _probes; sys.exit(_probes.run(sys.argv[1]))"
	out, _ := exec.Command(srv.runtime.PythonBin(), "-I", "-B", "-c", boot, p).CombinedOutput()
	if !strings.Contains(string(out), "probe "+p+": SUCCEEDED") {
		t.Fatalf("the CUDA lock probe does not succeed without any sandbox, so it proves nothing: %s", out)
	}
}

// probeWrites returns the file a probe creates when nothing blocks it.
func probeWrites(probe string) string {
	switch {
	case probe == "write_tmp":
		return "/tmp/reflop-probe"
	case probe == "write_var_tmp":
		return "/var/tmp/reflop-probe"
	case probe == "fallocate_keep_size":
		return "" // in the run's own directory
	case strings.HasPrefix(probe, "write:"):
		return probe[6:]
	}
	return ""
}

// probeTarget returns the path a read or list probe touches.
func probeTarget(probe string) (string, bool) {
	switch {
	case probe == "read_etc_passwd":
		return "/etc/passwd", true
	case strings.HasPrefix(probe, "read:"), strings.HasPrefix(probe, "list:"):
		return probe[5:], true
	case strings.HasPrefix(probe, "chmod:"), strings.HasPrefix(probe, "utime:"):
		return probe[6:], true
	case strings.HasPrefix(probe, "dev:"):
		return probe[4:], true
	}
	return "", false
}

// The strict-mode checks must catch every way the CI job could turn into a
// silent no-op (issue #3).
func TestIsolationStrictChecks(t *testing.T) {
	if p := sandboxProblems(6, true, false, "0"); len(p) != 0 {
		t.Errorf("full sandbox, namespaces blocked as expected: %v", p)
	}
	if p := sandboxProblems(6, true, true, ""); len(p) != 0 {
		t.Errorf("full sandbox, any namespace mode: %v", p)
	}
	for _, c := range []struct {
		abi             int
		seccomp, userNS bool
		want            string
	}{
		{0, true, true, "1"},   // no Landlock
		{6, false, true, "1"},  // no seccomp
		{6, true, false, "1"},  // namespaces expected but blocked
		{6, true, true, "0"},   // namespaces expected blocked but available
		{6, true, true, "yes"}, // typo in REFLOP_TEST_USERNS
	} {
		if p := sandboxProblems(c.abi, c.seccomp, c.userNS, c.want); len(p) == 0 {
			t.Errorf("%+v: no problem reported", c)
		}
	}
	for probe, want := range map[string]string{
		"read_etc_passwd": "/etc/passwd", "dev:/dev/ptmx": "/dev/ptmx", "read:/a/b": "/a/b", "list:/c": "/c", "chmod:/d": "/d", "utime:/e": "/e",
	} {
		if got, ok := probeTarget(probe); !ok || got != want {
			t.Errorf("probeTarget(%q) = %q, %v", probe, got, ok)
		}
	}
	for _, probe := range []string{"write:/x", "tcp_socket", "open_dev_ptmx"} {
		if _, ok := probeTarget(probe); ok {
			t.Errorf("probeTarget(%q) should not need an existing target", probe)
		}
	}
}
