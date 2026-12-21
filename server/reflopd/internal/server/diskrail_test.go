// SPDX-License-Identifier: Apache-2.0

package server

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/reflopai/reflop/server/reflopd/internal/audit"
	"github.com/reflopai/reflop/server/reflopd/internal/auth"
	"github.com/reflopai/reflop/server/reflopd/internal/config"
	"github.com/reflopai/reflop/server/reflopd/internal/rails"
)

// writeReal writes n bytes of data (allocated blocks, not a hole).
func writeReal(t *testing.T, path string, n int) {
	t.Helper()
	if err := os.WriteFile(path, bytes.Repeat([]byte{1}, n), 0o600); err != nil {
		t.Fatal(err)
	}
}

// Scratch use counts allocated blocks and entries: many files each under
// RLIMIT_FSIZE add up, and a sparse file's size costs nothing.
func TestScratchUsage(t *testing.T) {
	dir := t.TempDir()
	for i := 0; i < 3; i++ {
		writeReal(t, filepath.Join(dir, "fill"+string(rune('0'+i))), 64<<10)
	}
	if u, over := scratchUsage(dir, scratchUse{bytes: 1 << 20, files: 100}); over || u.bytes < 3*64<<10 || u.files != 4 {
		t.Fatalf("three 64 KiB files: %+v over=%v", u, over)
	}
	if _, over := scratchUsage(dir, scratchUse{bytes: 128 << 10, files: 100}); !over {
		t.Fatal("192 KiB in three files is over a 128 KiB allowance")
	}
	if _, over := scratchUsage(dir, scratchUse{bytes: 1 << 30, files: 3}); !over {
		t.Fatal("four entries are over a three-file allowance")
	}
	sparse := t.TempDir()
	f, err := os.Create(filepath.Join(sparse, "hole"))
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Truncate(1 << 30); err != nil {
		t.Fatal(err)
	}
	f.Close()
	if u, over := scratchUsage(sparse, scratchUse{bytes: 1 << 20, files: 100}); over {
		t.Fatalf("a 1 GiB hole allocates nothing: %+v", u)
	}
	if u, over := scratchUsage(filepath.Join(dir, "missing"), scratchUse{bytes: 1, files: 1}); over || u.files != 0 {
		t.Fatalf("a missing directory: %+v over=%v", u, over)
	}
}

func TestBelowFloor(t *testing.T) {
	dir := t.TempDir()
	r := config.Rails{}
	if below, err := rails.BelowFloor(r, dir); err != nil || below {
		t.Fatalf("no floor: below=%v err=%v", below, err)
	}
	r = config.Rails{DiskFreeFloorBytes: 1 << 62}
	if below, err := rails.BelowFloor(r, dir); err != nil || !below {
		t.Fatalf("a floor above the disk's size: below=%v err=%v", below, err)
	}
	if _, err := rails.BelowFloor(r, filepath.Join(dir, "missing")); err == nil {
		t.Fatal("statfs of a missing path should fail")
	}
}

// Under the floor, the disk rail ends the session whose scratch is over its
// allowance and removes that scratch; the others keep running. Above the
// floor it ends nothing, whatever the scratch holds.
func TestDiskRailEndsTheScratchFiller(t *testing.T) {
	old := scratchAllowance
	scratchAllowance = scratchUse{bytes: 1 << 20, files: 1000}
	defer func() { scratchAllowance = old }()

	srv := testServer(8)
	root := t.TempDir()
	srv.layout.Scratch = filepath.Join(root, "scratch")
	lg, err := audit.Open(filepath.Join(root, "audit"), 30)
	if err != nil {
		t.Fatal(err)
	}
	srv.audit = lg
	filler := &Session{ID: [16]byte{1}, Identity: auth.Identity{Name: "mallory", ID: "m"}, srv: srv, routes: map[uint64]*route{}}
	quiet := &Session{ID: [16]byte{2}, Identity: auth.Identity{Name: "alice", ID: "a"}, srv: srv, routes: map[uint64]*route{}}
	srv.sessions[filler.hex()], srv.sessions[quiet.hex()] = filler, quiet
	for _, s := range []*Session{filler, quiet} {
		if err := os.MkdirAll(srv.layout.SessionScratch(s.hex()), 0o700); err != nil {
			t.Fatal(err)
		}
	}
	// Two files, each well under any per-file limit, over the allowance together.
	writeReal(t, filepath.Join(srv.layout.SessionScratch(filler.hex()), "a"), 768<<10)
	writeReal(t, filepath.Join(srv.layout.SessionScratch(filler.hex()), "b"), 768<<10)
	writeReal(t, filepath.Join(srv.layout.SessionScratch(quiet.hex()), "tunableop-load.csv"), 4<<10)

	run := func() {
		srv.diskRail()
		deadline := time.Now().Add(10 * time.Second)
		for srv.diskWalk.Load() {
			if time.Now().After(deadline) {
				t.Fatal("disk rail walk did not finish")
			}
			time.Sleep(5 * time.Millisecond)
		}
	}

	srv.config.Rails.DiskFreeFloorPercent, srv.config.Rails.DiskFreeFloorBytes = 0, 0
	run()
	if filler.isClosed() || quiet.isClosed() {
		t.Fatal("above the floor the disk rail ended a session")
	}

	srv.config.Rails.DiskFreeFloorBytes = 1 << 62
	run()
	if !filler.isClosed() || filler.lostWhy != "disk safety rail" {
		t.Fatalf("the session over its scratch allowance kept running (closed=%v, why=%q)", filler.isClosed(), filler.lostWhy)
	}
	if _, err := os.Stat(srv.layout.SessionScratch(filler.hex())); !os.IsNotExist(err) {
		t.Fatalf("the ended session's scratch was not removed: %v", err)
	}
	if quiet.isClosed() {
		t.Fatal("a session within its allowance was ended")
	}
	if len(srv.allSessions()) != 1 {
		t.Fatalf("sessions left: %d, want 1", len(srv.allSessions()))
	}
	logs, _ := filepath.Glob(filepath.Join(root, "audit", "*"))
	var all []byte
	for _, p := range logs {
		b, _ := os.ReadFile(p)
		all = append(all, b...)
	}
	if !strings.Contains(string(all), `"rail":"disk"`) || !strings.Contains(string(all), "mallory") {
		t.Fatalf("no disk rail_hit record in the audit log:\n%s", all)
	}
}
