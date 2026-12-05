// SPDX-License-Identifier: Apache-2.0

package cgroup

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"golang.org/x/sys/unix"
)

// unixClose closes the directory fd (Remove does it otherwise).
func unixClose(w *Worker) { unix.Close(w.FD) }

func read(t *testing.T, p string) string {
	t.Helper()
	b, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	return strings.TrimSpace(string(b))
}

// The files a worker leaf gets (a plain directory stands in for cgroupfs).
func TestNewWorkerWritesItsOwnMemoryLimit(t *testing.T) {
	root := t.TempDir()
	if err := os.Mkdir(filepath.Join(root, "workers"), 0o755); err != nil {
		t.Fatal(err)
	}
	m := &Manager{Root: root}
	w, err := m.NewWorker("a", 64, 3<<30)
	if err != nil {
		t.Fatal(err)
	}
	if got := read(t, filepath.Join(w.Dir, "memory.max")); got != "3221225472" {
		t.Fatalf("memory.max = %q", got)
	}
	if got := read(t, filepath.Join(w.Dir, "pids.max")); got != "64" {
		t.Fatalf("pids.max = %q", got)
	}
	if err := w.SetMemoryMax(0); err != nil {
		t.Fatal(err)
	}
	if got := read(t, filepath.Join(w.Dir, "memory.max")); got != "max" {
		t.Fatalf("memory.max after SetMemoryMax(0) = %q, want max", got)
	}
	if err := w.SetMemoryMax(123 << 20); err != nil {
		t.Fatal(err)
	}
	if got := read(t, filepath.Join(w.Dir, "memory.max")); got != "128974848" {
		t.Fatalf("memory.max = %q", got)
	}
	unixClose(w)

	w2, err := m.NewWorker("b", 64, 0)
	if err != nil {
		t.Fatal(err)
	}
	if got := read(t, filepath.Join(w2.Dir, "memory.max")); got != "max" {
		t.Fatalf("no limit: memory.max = %q, want max", got)
	}
	unixClose(w2)
}

// Freeze writes cgroup.freeze and waits until cgroup.events reports the
// state; a cgroup that never gets there is an error, not a hang.
func TestFreezeWaitsForTheKernel(t *testing.T) {
	dir := t.TempDir()
	w := &Worker{Dir: dir}
	os.WriteFile(filepath.Join(dir, "cgroup.events"), []byte("populated 1\nfrozen 1\n"), 0o644)
	if err := w.Freeze(true, time.Second); err != nil {
		t.Fatal(err)
	}
	if got := read(t, filepath.Join(dir, "cgroup.freeze")); got != "1" {
		t.Fatalf("cgroup.freeze = %q", got)
	}
	if err := w.Freeze(false, 50*time.Millisecond); err == nil || !strings.Contains(err.Error(), "frozen 0") {
		t.Fatalf("thaw that the kernel never reports: %v", err)
	}
	os.WriteFile(filepath.Join(dir, "cgroup.events"), []byte("populated 1\nfrozen 0\n"), 0o644)
	if err := w.Freeze(false, time.Second); err != nil {
		t.Fatal(err)
	}
}

// A leaf left by a reflopd that died mid-probe does not block the next
// worker of that name; a leaf that still holds processes is not taken over.
func TestNewWorkerReplacesAnEmptyLeftoverLeaf(t *testing.T) {
	root := t.TempDir()
	m := &Manager{Root: root}
	if err := os.MkdirAll(filepath.Join(root, "workers", "probe"), 0o755); err != nil {
		t.Fatal(err)
	}
	w, err := m.NewWorker("probe", 64, 0)
	if err != nil {
		t.Fatalf("leftover empty leaf: %v", err)
	}
	unixClose(w)

	busy := filepath.Join(root, "workers", "busy")
	if err := os.Mkdir(busy, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(busy, "cgroup.procs"), []byte("4242\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := m.NewWorker("busy", 64, 0); err == nil || !strings.Contains(err.Error(), "still holds processes") {
		t.Fatalf("leaf with processes: err = %v", err)
	}
	if read(t, filepath.Join(busy, "cgroup.procs")) != "4242" {
		t.Fatal("leaf with processes was changed")
	}
}
