// SPDX-License-Identifier: Apache-2.0

package supervisor

import (
	"context"
	"os"
	"path/filepath"
	"testing"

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
