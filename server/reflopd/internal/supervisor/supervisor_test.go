// SPDX-License-Identifier: Apache-2.0

package supervisor

import (
	"context"
	"errors"
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"golang.org/x/sys/unix"

	"github.com/reflopai/reflop/server/reflopd/internal/cgroup"
)

func openFDs(t *testing.T) int {
	t.Helper()
	ents, err := os.ReadDir("/proc/self/fd")
	if err != nil {
		t.Skip("no /proc/self/fd")
	}
	return len(ents)
}

// A spawn that fails after its sockets and pipes exist (here: the worker's
// cgroup cannot be created) closes them all, without waiting for the GC.
func TestFailedSpawnClosesItsFDs(t *testing.T) {
	dir := t.TempDir()
	spec := Spec{
		Name:    "leak",
		Scratch: filepath.Join(dir, "scratch"),
		CG:      &cgroup.Manager{Root: filepath.Join(dir, "no-such-cgroup")},
	}
	if _, err := Spawn(context.Background(), spec); err == nil {
		t.Fatal("spawn succeeded without a cgroup")
	}
	before := openFDs(t)
	for range 20 {
		if _, err := Spawn(context.Background(), spec); err == nil {
			t.Fatal("spawn succeeded without a cgroup")
		}
	}
	if after := openFDs(t); after != before {
		t.Fatalf("open fds went from %d to %d over 20 failed spawns", before, after)
	}
}

// The worker's cgroup is removed as soon as it exits. A session that asks
// for the exit reason after Done must still learn about an OOM kill (GH#278).
func TestExitReasonKeepsOOMAfterCgroupRemoval(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "w")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "memory.events"), []byte("low 0\noom 1\noom_kill 1\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	a, b := unixPair(t)
	w := &Worker{done: make(chan struct{}), ctrl: a, fdpass: b}
	go w.reap(errors.New("signal: killed"), &cgroup.Worker{Dir: dir, FD: -1})
	<-w.Done()
	os.RemoveAll(dir) // what Remove does to a real cgroup
	if got := w.ExitReason(); !strings.Contains(got, "OOM") {
		t.Fatalf("ExitReason() = %q, want the OOM rail", got)
	}
}

func unixPair(t *testing.T) (*net.UnixConn, *net.UnixConn) {
	t.Helper()
	fds, err := unix.Socketpair(unix.AF_UNIX, unix.SOCK_STREAM, 0)
	if err != nil {
		t.Fatal(err)
	}
	conn := func(fd int) *net.UnixConn {
		f := os.NewFile(uintptr(fd), "pair")
		defer f.Close()
		c, err := net.FileConn(f)
		if err != nil {
			t.Fatal(err)
		}
		return c.(*net.UnixConn)
	}
	return conn(fds[0]), conn(fds[1])
}

// The worker's PyTorch must keep no cached cuBLAS workspaces: with
// TORCH_CUBLAS_WORKSPACE_CACHE=1 a cached workspace is baked into the
// worker's CUDA graphs, and the Guest's torch._C._cuda_clearCublasWorkspaces,
// which the shim treats as a no-op, would be unsafe to forward (ADR-161).
// The Owner's own setting must not reach the worker either.
func TestWorkerEnvLeavesCuBLASWorkspacesUncached(t *testing.T) {
	t.Setenv("TORCH_CUBLAS_WORKSPACE_CACHE", "1")
	t.Setenv("TORCH_CUBLASLT_UNIFIED_WORKSPACE", "1")
	env := Env(Spec{Scratch: t.TempDir()})
	found := false
	for _, kv := range env {
		if strings.HasPrefix(kv, "TORCH_CUBLAS") {
			t.Errorf("worker env sets %s", kv)
		}
		if kv == "CUBLAS_WORKSPACE_CONFIG=:4096:8" {
			found = true
		}
	}
	if !found {
		t.Errorf("worker env lacks CUBLAS_WORKSPACE_CONFIG=:4096:8: %v", env)
	}
}
