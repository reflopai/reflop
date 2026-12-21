// SPDX-License-Identifier: Apache-2.0

package server

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"syscall"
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
	// The rail removes the scratch itself and ends the session in the
	// background, so a slow client cannot hold up the next floor reading.
	for deadline := time.Now().Add(10 * time.Second); ; time.Sleep(5 * time.Millisecond) {
		_, err := os.Stat(srv.layout.SessionScratch(filler.hex()))
		if os.IsNotExist(err) && filler.isClosed() && len(srv.allSessions()) == 1 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("the session over its scratch allowance kept running (closed=%v, sessions=%d, scratch err=%v)",
				filler.isClosed(), len(srv.allSessions()), err)
		}
	}
	if filler.lostWhy != "disk safety rail" {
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

// A directory the worker made without read permission hides nothing: the
// walk counts it as over the allowance, and removal still deletes it.
func TestScratchUnreadableDirectory(t *testing.T) {
	dir := t.TempDir()
	hidden := filepath.Join(dir, "hidden")
	if err := os.Mkdir(hidden, 0o700); err != nil {
		t.Fatal(err)
	}
	writeReal(t, filepath.Join(hidden, "data"), 4<<10)
	if err := os.Mkdir(filepath.Join(hidden, "sealed"), 0o000); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(hidden, 0o300); err != nil {
		t.Fatal(err)
	}
	if os.Geteuid() != 0 {
		if _, over := scratchUsage(dir, scratchUse{bytes: 1 << 30, files: 100}); !over {
			t.Fatal("an unreadable directory in scratch was not counted as over")
		}
	}
	removeScratch(dir)
	if _, err := os.Stat(dir); !os.IsNotExist(err) {
		t.Fatalf("scratch with unreadable directories was not removed: %v", err)
	}
}

// Files the worker keeps open after unlinking them hold their blocks: they
// count. A deleted file it still maps counts as over.
func TestHeldUsage(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "gone")
	writeReal(t, p, 256<<10)
	f, err := os.Open(p)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	// The test process may hold other unlinked files on this filesystem.
	base, over, err := heldUsage("/proc/self", dir)
	if err != nil || over {
		t.Fatalf("before unlink: %+v over=%v err=%v", base, over, err)
	}
	if err := os.Remove(p); err != nil {
		t.Fatal(err)
	}
	u, over, err := heldUsage("/proc/self", dir)
	if err != nil || over || u.files != base.files+1 || u.bytes < base.bytes+256<<10 {
		t.Fatalf("an open unlinked file: %+v (before %+v) over=%v err=%v", u, base, over, err)
	}
	// A second descriptor to the same file counts once.
	g, err := os.Open(fmt.Sprintf("/proc/self/fd/%d", f.Fd()))
	if err != nil {
		t.Fatal(err)
	}
	if u2, _, err := heldUsage("/proc/self", dir); err != nil || u2 != u {
		t.Fatalf("two descriptors to one unlinked file: %+v, want %+v (err %v)", u2, u, err)
	}
	g.Close()
	// A live file whose name ends in " (deleted)" is not deleted.
	named := filepath.Join(dir, "x (deleted)")
	writeReal(t, named, 4096)
	nf, err := os.Open(named)
	if err != nil {
		t.Fatal(err)
	}
	nm, err := syscall.Mmap(int(nf.Fd()), 0, 4096, syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		t.Fatal(err)
	}
	nf.Close()
	if _, over, err := heldUsage("/proc/self", dir); err != nil || over {
		t.Fatalf("a mapped live file named like a deleted one: over=%v err=%v", over, err)
	}
	syscall.Munmap(nm)
	m, err := syscall.Mmap(int(f.Fd()), 0, 4096, syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		t.Fatal(err)
	}
	defer syscall.Munmap(m)
	f.Close()
	if _, over, err := heldUsage("/proc/self", dir); err != nil || !over {
		t.Fatalf("a mapped deleted file: over=%v err=%v", over, err)
	}
	if _, over, err := heldUsage("/proc/self", filepath.Join(dir, "missing")); err != nil || over {
		t.Fatalf("a missing scratch directory: over=%v err=%v", over, err)
	}
}

// A directory read in batches still counts every entry; a file with two
// links costs its blocks once, each entry still counts.
func TestScratchUsageBatchesAndLinks(t *testing.T) {
	dir := t.TempDir()
	for i := 0; i < 3*scratchBatch+7; i++ {
		f, err := os.Create(filepath.Join(dir, fmt.Sprint(i)))
		if err != nil {
			t.Fatal(err)
		}
		f.Close()
	}
	if u, over := scratchUsage(dir, scratchUse{bytes: 1 << 30, files: 1 << 20}); over || u.files != 3*scratchBatch+8 {
		t.Fatalf("batched walk: %+v over=%v, want %d entries", u, over, 3*scratchBatch+8)
	}
	linked := t.TempDir()
	writeReal(t, filepath.Join(linked, "a"), 600<<10)
	if err := os.Link(filepath.Join(linked, "a"), filepath.Join(linked, "b")); err != nil {
		t.Fatal(err)
	}
	u, over := scratchUsage(linked, scratchUse{bytes: 1 << 20, files: 100})
	if over || u.files != 3 || u.bytes > 700<<10 {
		t.Fatalf("a 600 KiB file with two links: %+v over=%v (charged twice?)", u, over)
	}
}

// Only files from the session's scratch count: a store file the worker was
// passed, deleted while it holds or maps it, is not its scratch.
func TestHeldUsageOutsideScratch(t *testing.T) {
	scratch, store := t.TempDir(), t.TempDir()
	p := filepath.Join(store, "blob")
	writeReal(t, p, 64<<10)
	f, err := os.Open(p)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	m, err := syscall.Mmap(int(f.Fd()), 0, 4096, syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		t.Fatal(err)
	}
	defer syscall.Munmap(m)
	if err := os.Remove(p); err != nil {
		t.Fatal(err)
	}
	if u, over, err := heldUsage("/proc/self", scratch); err != nil || over || u.files != 0 {
		t.Fatalf("a deleted store file: %+v over=%v err=%v", u, over, err)
	}
	// A live mapped file whose name holds a newline (printed as \012).
	nl := filepath.Join(scratch, "x\n (deleted)")
	writeReal(t, nl, 4096)
	g, err := os.Open(nl)
	if err != nil {
		t.Fatal(err)
	}
	gm, err := syscall.Mmap(int(g.Fd()), 0, 4096, syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		t.Fatal(err)
	}
	defer syscall.Munmap(gm)
	g.Close()
	if _, over, err := heldUsage("/proc/self", scratch); err != nil || over {
		t.Fatalf("a mapped live file with a newline in its name: over=%v err=%v", over, err)
	}
}

func TestTruncAtACharacterBoundary(t *testing.T) {
	if got := trunc("aé", 2); got != "a" {
		t.Fatalf("trunc cut inside a character: %q", got)
	}
	if got := trunc("abc", 5); got != "abc" {
		t.Fatalf("%q", got)
	}
}

// The first use of an allowance is audited once per session; a record the
// audit bounds dropped is tried again at the next use.
func TestAllowanceUseRetriedAfterADrop(t *testing.T) {
	srv := testServer(8)
	dir := t.TempDir()
	lg, err := audit.Open(dir, 30)
	if err != nil {
		t.Fatal(err)
	}
	srv.audit = lg
	below := true
	lg.SetFloor(func() bool { return below })
	sess := &Session{ID: [16]byte{9}, Identity: auth.Identity{Name: "g", ID: "g"}, srv: srv}
	sess.used("gpu-info")
	if sess.allowUsed["gpu-info"] {
		t.Fatal("a dropped allowance_used record counted as written")
	}
	below = false
	lg.SetFloor(func() bool { return below }) // read again now
	sess.used("gpu-info")
	if !sess.allowUsed["gpu-info"] {
		t.Fatal("the record was not written on the next use")
	}
	n := 0
	audit.Scan(dir, time.Time{}, func(r audit.Record) {
		if r.Event == "allowance_used" {
			n++
		}
	})
	if n != 1 {
		t.Fatalf("%d allowance_used records", n)
	}
}
