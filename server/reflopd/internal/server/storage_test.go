// SPDX-License-Identifier: Apache-2.0

package server

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"
	"time"

	"golang.org/x/sys/unix"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/server/reflopd/internal/config"
	"github.com/reflopai/reflop/server/reflopd/internal/store"
)

// diskWrite is a snapshot write with its disk target set up as startWrite
// does: reflopd's file and a pipe whose write end the worker gets.
func diskWrite(t *testing.T, rid uint64) (*pendingWrite, *os.File) {
	t.Helper()
	dir := t.TempDir()
	tmp := filepath.Join(dir, ".s.tmp")
	f, err := os.OpenFile(tmp, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if err != nil {
		t.Fatal(err)
	}
	pr, pwr, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	return &pendingWrite{rid: rid, tmp: tmp, final: filepath.Join(dir, "s.safetensors"), file: f, pipeR: pr}, pwr
}

// The worker writes through a pipe: exactly the bytes it announced reach the
// file, and what it writes past them fails (ADR-188).
func TestDiskTargetTakesOnlyTheAnnouncedBytes(t *testing.T) {
	_, sess, _, _ := snapFixture(t)
	pw, w := diskWrite(t, 7)
	sess.writing = pw
	if g := sess.cutVerdict(pw, &pb.SnapshotCut{RequestId: 7, Bytes: 64 << 10}); g == nil || !g.Proceed {
		t.Fatalf("cut refused: %v", g)
	}
	wrote := make(chan error, 1)
	go func() {
		buf := bytes.Repeat([]byte{1}, 32<<10)
		var err error
		for i := 0; i < 256 && err == nil; i++ { // 8 MiB, far past the 64 KiB announced
			_, err = w.Write(buf)
		}
		w.Close()
		wrote <- err
	}()
	if err := sess.publish(pw); err != nil {
		t.Fatal(err)
	}
	if err := <-wrote; err == nil {
		t.Fatal("the worker wrote 8 MiB into a 64 KiB snapshot without an error")
	}
	if fi, err := os.Stat(pw.final); err != nil || fi.Size() != 64<<10 {
		t.Fatalf("published file: %v, %v", fi, err)
	}
	sess.clearWrite(pw)
}

// One cut per write: a second reserves nothing and is not answered; an
// announcement too large to add up safely is refused.
func TestSecondCutAndHugeCut(t *testing.T) {
	srv, sess, _, _ := snapFixture(t)
	pw, w := diskWrite(t, 7)
	defer w.Close()
	sess.writing = pw
	if g := sess.cutVerdict(pw, &pb.SnapshotCut{RequestId: 7, Bytes: 1 << 20}); g == nil || !g.Proceed {
		t.Fatalf("first cut: %v", g)
	}
	if g := sess.cutVerdict(pw, &pb.SnapshotCut{RequestId: 7, Bytes: 1}); g != nil {
		t.Fatalf("a second cut was answered: %v", g)
	}
	sess.clearWrite(pw)
	if srv.diskReserved != 0 || len(srv.idReserved) != 0 {
		t.Fatalf("reservations left after the write: %d %v", srv.diskReserved, srv.idReserved)
	}
	pw2, w2 := diskWrite(t, 8)
	defer w2.Close()
	sess.writing = pw2
	if g := sess.cutVerdict(pw2, &pb.SnapshotCut{RequestId: 8, Bytes: 1 << 63}); g == nil || g.Proceed {
		t.Fatalf("a 2^63-byte cut: %v", g)
	}
	sess.clearWrite(pw2)
	if srv.diskReserved != 0 {
		t.Fatalf("a refused cut reserved %d", srv.diskReserved)
	}
}

// Datasets and snapshots count against one storage quota, in both orders.
func TestOneStorageQuota(t *testing.T) {
	srv, _, _, _ := snapFixture(t)
	const q = 1 << 20
	srv.store = store.New(srv.layout.Store(), 4<<20, 1<<40, func() config.Rails { return srv.cfg().Rails },
		func(string) uint64 { return q })
	srv.store.Other = srv.storageOutsideStore
	// Snapshots hold 900 KiB: a 200 KiB dataset no longer fits.
	os.MkdirAll(srv.layout.IdentitySnapshots("aa"), 0o700)
	os.WriteFile(filepath.Join(srv.layout.IdentitySnapshots("aa"), "s.safetensors"), make([]byte, 900<<10), 0o600)
	m := []byte(`{"format_version":1,"num_samples":1,"tensors":[{"name":"x","dtype":"uint8","shape":[1,204800]}],` +
		`"shards":[{"file":"shard-00000.safetensors","sha256":"` + string(bytes.Repeat([]byte("a"), 64)) + `","size_bytes":204900,"num_samples":1}]}`)
	if _, err := srv.store.Begin("aa", &pb.PackBegin{Name: "d", Manifest: m}, 1<<20); err == nil {
		t.Fatal("a dataset upload fit beside snapshots that fill the quota")
	}
	// A pending upload of 900 KiB: a 200 KiB snapshot no longer fits.
	os.Remove(filepath.Join(srv.layout.IdentitySnapshots("aa"), "s.safetensors"))
	m = bytes.ReplaceAll(m, []byte("204800"), []byte("921600"))
	m = bytes.ReplaceAll(m, []byte("204900"), []byte("921700"))
	if _, err := srv.store.Begin("aa", &pb.PackBegin{Name: "d", Manifest: m}, 1<<20); err != nil {
		t.Fatalf("the upload alone: %v", err)
	}
	if _, err := srv.reserveWriteQuota("aa", q, 200<<10, 0); err == nil {
		t.Fatal("a snapshot reservation fit beside a pending upload that fills the quota")
	}
}

// Disk writes of snapshots and checkpoints draw on one budget per identity:
// about one full device state per MinCheckpointInterval, two at once.
func TestDiskWriteBudget(t *testing.T) {
	srv, _, _, _ := snapFixture(t)
	const state = 1 << 30
	for i := 0; i < 2; i++ {
		if _, ok := srv.takeDiskWrite("aa", state, state); !ok {
			t.Fatalf("write %d of the burst refused", i)
		}
	}
	wait, ok := srv.takeDiskWrite("aa", state, state)
	if ok || wait < config.MinCheckpointInterval-time.Second || wait > config.MinCheckpointInterval+time.Second {
		t.Fatalf("a third full state at once: ok=%v wait=%v", ok, wait)
	}
	if _, ok := srv.takeDiskWrite("bb", state, state); !ok {
		t.Fatal("another identity's budget was used")
	}
	if wait, ok := srv.takeDiskWrite("dd", 3*state, state); ok || wait >= 0 {
		t.Fatalf("more than the budget holds: ok=%v wait=%v, want never", ok, wait)
	}
	srv.giveDiskWrite("aa", state)
	if _, ok := srv.takeDiskWrite("aa", state, state); !ok {
		t.Fatal("bytes given back were not available")
	}
	// A checkpoint on disk does not empty a budget that did not exist yet.
	srv.noteDiskCheckpoint("cc", time.Now())
	if _, ok := srv.takeDiskWrite("cc", state, state); !ok {
		t.Fatal("a new identity's first write refused after noteDiskCheckpoint")
	}
	if srv.identityLastDisk("cc").IsZero() {
		t.Fatal("the identity's last disk checkpoint was not kept")
	}
}

// A write in progress counts once: by its reservation, not also by the
// temporary file it is filling.
func TestDirUsageLeavesOutWritesInProgress(t *testing.T) {
	dir := t.TempDir()
	os.WriteFile(filepath.Join(dir, "s.safetensors"), make([]byte, 100), 0o600)
	os.WriteFile(filepath.Join(dir, ".s.safetensors.tmp-a1b2c3d4"), make([]byte, 1000), 0o600)
	if got := dirUsage(dir); got != 100 {
		t.Fatalf("dirUsage = %d, want 100", got)
	}
}

// reflopd's own disk writes (a RAM checkpoint written out for recovery) are
// never refused, but they are charged: later snapshots wait for them.
func TestChargedWritesAreNeverRefusedButCount(t *testing.T) {
	srv, _, _, _ := snapFixture(t)
	const state = 1 << 30
	for i := 0; i < 5; i++ {
		srv.chargeDiskWrite("aa", state, state)
	}
	if _, ok := srv.takeDiskWrite("aa", 1, state); ok {
		t.Fatal("a snapshot fit right after five charged full states")
	}
	srv.diskMu.Lock()
	tok := srv.writeBudgets["aa"].tokens
	srv.diskMu.Unlock()
	if tok < -2*float64(state)-1 {
		t.Fatalf("debt %v past one burst", tok)
	}
}

// With every checkpoint going to disk (RAM checkpoints off), a new session
// of the identity cannot write one before the identity's disk interval.
func TestCheckpointIntervalAcrossSessions(t *testing.T) {
	srv, sess, c, out := snapFixture(t)
	off := false
	srv.config.Checkpoints = config.Checkpoints{Enabled: true, Interval: config.Duration(10 * time.Minute), RAM: &off}
	srv.noteDiskCheckpoint(sess.Identity.ID, time.Now()) // another session's, a moment ago
	env := &pb.Envelope{RequestId: 3}
	if err := sess.checkpoint(c, env, &pb.Checkpoint{}); err != nil {
		t.Fatal(err)
	}
	if e := lastError(t, out); e.Code != pb.ErrorCode_ERROR_RESOURCE_LIMIT {
		t.Fatalf("a disk checkpoint inside the identity's interval: %v", e)
	}
}

// Writes a previous run left unfinished are removed at start: the quota
// counts writes in progress by their reservations, not their files.
func TestLeftoverWritesRemoved(t *testing.T) {
	root := t.TempDir()
	ck := filepath.Join(root, "aa", checkpointsDir)
	os.MkdirAll(ck, 0o700)
	keep := []string{filepath.Join(root, "aa", "s.safetensors"), filepath.Join(ck, "a1.safetensors")}
	gone := []string{filepath.Join(root, "aa", ".s.safetensors.tmp-a1b2c3d4"), filepath.Join(ck, ".a1.safetensors.tmp-a1b2c3d4-ram")}
	for _, p := range append(append([]string{}, keep...), gone...) {
		os.WriteFile(p, []byte("x"), 0o600)
	}
	removeLeftoverWrites(root)
	for _, p := range keep {
		if _, err := os.Stat(p); err != nil {
			t.Errorf("%s removed", p)
		}
	}
	for _, p := range gone {
		if _, err := os.Stat(p); err == nil {
			t.Errorf("%s kept", p)
		}
	}
}

// Closing the pipe ends a copy whose worker wrote nothing more: the read
// end stays non-blocking (its size is set through SyscallConn).
func TestStuckCopyEndsOnClose(t *testing.T) {
	_, sess, _, _ := snapFixture(t)
	pw, w := diskWrite(t, 7)
	defer w.Close()
	setPipeSize(pw.pipeR) // as startWrite does
	sess.writing = pw
	if g := sess.cutVerdict(pw, &pb.SnapshotCut{RequestId: 7, Bytes: 1 << 20}); g == nil || !g.Proceed {
		t.Fatalf("cut: %v", g)
	}
	done := pw.copied
	// The copy must be inside a read when the pipe closes: a read that starts
	// after the close fails in either mode. It takes the one byte, then waits
	// for more; the pause covers the step from one read to the next.
	if _, err := w.Write([]byte{1}); err != nil {
		t.Fatal(err)
	}
	for start := time.Now(); ; time.Sleep(time.Millisecond) {
		if n, err := unix.IoctlGetInt(int(w.Fd()), unix.TIOCINQ); err != nil {
			t.Fatal(err)
		} else if n == 0 {
			break
		}
		if time.Since(start) > 5*time.Second {
			t.Fatal("the copy did not start")
		}
	}
	time.Sleep(50 * time.Millisecond)
	sess.clearWrite(pw) // the session ends; the worker writes no more
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("the copy stayed blocked after the pipe was closed")
	}
}

// An acknowledged RAM checkpoint written out for recovery is checked
// against the store's bytes on disk, not an upload's declared size.
func TestRecoveryWriteNotBlockedByAnUpload(t *testing.T) {
	srv, _, _, _ := snapFixture(t)
	const q = 1 << 20
	srv.store = store.New(srv.layout.Store(), 4<<20, 1<<40, func() config.Rails { return srv.cfg().Rails },
		func(string) uint64 { return q })
	srv.store.Other = srv.storageOutsideStore
	m := []byte(`{"format_version":1,"num_samples":1,"tensors":[{"name":"x","dtype":"uint8","shape":[1,921600]}],` +
		`"shards":[{"file":"shard-00000.safetensors","sha256":"` + string(bytes.Repeat([]byte("e"), 64)) + `","size_bytes":921700,"num_samples":1}]}`)
	if _, err := srv.store.Begin("aa", &pb.PackBegin{Name: "d", Manifest: m}, 1<<20); err != nil {
		t.Fatal(err)
	}
	if _, err := srv.reserveWriteQuota("aa", q, 200<<10, 0); err == nil {
		t.Fatal("a snapshot fit beside the upload's reservation")
	}
	if _, err := srv.reserveRecoveryWriteQuota("aa", q, 200<<10, 0); err != nil {
		t.Fatalf("a recovery write was refused for an upload with nothing on disk: %v", err)
	}
	srv.releaseWrite("aa", 200<<10)
	// It is still under the quota: 1.2 MiB of snapshots on disk is not.
	os.MkdirAll(srv.layout.IdentitySnapshots("aa"), 0o700)
	os.WriteFile(filepath.Join(srv.layout.IdentitySnapshots("aa"), "s.safetensors"), make([]byte, 1200<<10), 0o600)
	if _, err := srv.reserveRecoveryWriteQuota("aa", q, 200<<10, 0); err == nil {
		t.Fatal("a recovery write past the quota of what is on disk was admitted")
	}
}
