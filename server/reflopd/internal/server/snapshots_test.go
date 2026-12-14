// SPDX-License-Identifier: Apache-2.0

package server

import (
	"bytes"
	"encoding/hex"
	"errors"
	"io"
	"log"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/pkg/wire"
	"github.com/reflopai/reflop/server/reflopd/internal/audit"
	"github.com/reflopai/reflop/server/reflopd/internal/auth"
	"github.com/reflopai/reflop/server/reflopd/internal/config"
	"github.com/reflopai/reflop/server/reflopd/internal/paths"
	"github.com/reflopai/reflop/server/reflopd/internal/store"
)

// snapFixture is a server with a temporary state directory and one session
// of identity "a" whose responses go to out.
func snapFixture(t *testing.T) (*Server, *Session, *clientConn, *bytes.Buffer) {
	t.Helper()
	dir := t.TempDir()
	l := paths.Layout{Config: filepath.Join(dir, "config"), State: filepath.Join(dir, "state"), Runtime: filepath.Join(dir, "runtime"),
		Run: filepath.Join(dir, "run"), Scratch: filepath.Join(dir, "scratch")}
	if err := l.Ensure(); err != nil {
		t.Fatal(err)
	}
	al, err := audit.Open(l.Audit(), 30)
	if err != nil {
		t.Fatal(err)
	}
	cfg := config.Defaults()
	cfg.Rails.DiskFreeFloorBytes, cfg.Rails.DiskFreeFloorPercent = config.MinDiskFreeFloorBytes, 1
	srv := &Server{config: cfg, layout: l, audit: al, logger: log.New(io.Discard, "", 0), sessions: map[string]*Session{},
		conns: map[*clientConn]bool{}, preauth: map[string]int{}, idReserved: map[string]uint64{},
		persisting: map[string]chan struct{}{}}
	srv.store = store.New(l.Store(), 4<<20, 1<<40, func() config.Rails { return srv.cfg().Rails }, func(string) uint64 { return 0 })
	if srv.ids, err = auth.Open(filepath.Join(dir, "ids")); err != nil {
		t.Fatal(err)
	}
	out := &bytes.Buffer{}
	c := &clientConn{srv: srv, w: wire.NewWriter(out, 64<<20), gen: 1}
	sess := &Session{ID: [16]byte{0xa1}, Identity: auth.Identity{Name: "alice", ID: "aa"}, srv: srv,
		routes: map[uint64]*route{}, conn: c, Device: &DeviceSlot{Name: "cpu"}}
	srv.sessions[sess.hex()] = sess
	return srv, sess, c, out
}

func lastError(t *testing.T, out *bytes.Buffer) *pb.Error {
	t.Helper()
	r := wire.NewReader(bytes.NewReader(out.Bytes()), 64<<20)
	var last *pb.Envelope
	for {
		env := &pb.Envelope{}
		if err := r.Read(env); err != nil {
			break
		}
		last = env
	}
	if last == nil || last.GetError() == nil {
		t.Fatalf("no error response (got %v)", last)
	}
	return last.GetError()
}

func ckEnv() *pb.Envelope {
	return &pb.Envelope{RequestId: 5, Body: &pb.Envelope_Checkpoint{Checkpoint: &pb.Checkpoint{}}}
}

// Checkpoints are off unless the Owner turns them on (ADR-029).
func TestCheckpointNeedsTheOwner(t *testing.T) {
	_, sess, c, out := snapFixture(t)
	env := ckEnv()
	if err := sess.checkpoint(c, env, env.GetCheckpoint()); err != nil {
		t.Fatal(err)
	}
	if e := lastError(t, out); e.Code != pb.ErrorCode_ERROR_PERMISSION_DENIED {
		t.Fatalf("got %v, want PERMISSION_DENIED", e)
	}
}

// The server, not the client, enforces the Owner's interval: the disk
// interval with RAM checkpoints off, the RAM interval with them on.
func TestCheckpointIntervalEnforced(t *testing.T) {
	srv, sess, c, out := snapFixture(t)
	off := false
	for _, ck := range []struct {
		cfg  config.Checkpoints
		ago  time.Duration
		want string
	}{
		{config.Checkpoints{Enabled: true, Interval: config.Duration(config.MinCheckpointInterval), RAM: &off},
			4 * time.Minute, "one checkpoint every 5m0s"},
		{config.Checkpoints{Enabled: true, Interval: config.Duration(config.MinCheckpointInterval)},
			45 * time.Second, "one checkpoint every 1m0s"},
	} {
		srv.config.Checkpoints = ck.cfg
		sess.lastCheckpoint = time.Now().Add(-ck.ago)
		env := ckEnv()
		if err := sess.checkpoint(c, env, env.GetCheckpoint()); err != nil {
			t.Fatal(err)
		}
		if e := lastError(t, out); e.Code != pb.ErrorCode_ERROR_RESOURCE_LIMIT || !strings.Contains(e.Message, ck.want) {
			t.Fatalf("got %v, want RESOURCE_LIMIT %q", e, ck.want)
		}
		out.Reset()
	}
	env := &pb.Envelope{RequestId: 6, Body: &pb.Envelope_Checkpoint{Checkpoint: &pb.Checkpoint{Tag: make([]byte, maxTagBytes+1)}}}
	if err := sess.checkpoint(c, env, env.GetCheckpoint()); err != nil {
		t.Fatal(err)
	}
	if e := lastError(t, out); e.Code != pb.ErrorCode_ERROR_RESOURCE_LIMIT {
		t.Fatalf("oversized tag: got %v", e)
	}
}

// A file whose size is not what the worker announced is never published,
// and the previous snapshot stays.
func TestPublishKeepsPreviousOnFailure(t *testing.T) {
	_, sess, _, _ := snapFixture(t)
	dir := sess.snapshotDir()
	os.MkdirAll(dir, 0o700)
	final := filepath.Join(dir, "run.safetensors")
	tmp := filepath.Join(dir, ".run.tmp")
	os.WriteFile(final, []byte("previous"), 0o600)
	os.WriteFile(tmp, []byte("short"), 0o600)
	pw := &pendingWrite{tmp: tmp, final: final, expect: 100}
	if err := sess.publish(pw); err == nil {
		t.Fatal("a file of the wrong size was published")
	}
	if b, _ := os.ReadFile(final); string(b) != "previous" {
		t.Fatalf("previous snapshot changed: %q", b)
	}
	// The right size publishes, durably, and replaces the previous one.
	os.WriteFile(tmp, bytes.Repeat([]byte{1}, 100), 0o600)
	if err := sess.publish(pw); err != nil {
		t.Fatal(err)
	}
	if st, _ := os.Stat(final); st.Size() != 100 {
		t.Fatal("not replaced")
	}
	if _, err := os.Stat(tmp); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("temporary file left behind")
	}
}

// A session ended on purpose never gets a checkpoint back, even when its
// write finishes after the end, and it cannot be recovered.
func TestEndedOnPurposeIsNeverRevived(t *testing.T) {
	_, sess, c, out := snapFixture(t)
	dir := sess.checkpointDir()
	os.MkdirAll(dir, 0o700)
	final := checkpointPath(dir, sess.ID[:])
	os.WriteFile(final, []byte("old checkpoint"), 0o600)
	sess.final = true
	sess.deleteCheckpoint()
	tmp := final + ".tmp"
	os.WriteFile(tmp, bytes.Repeat([]byte{1}, 10), 0o600)
	if err := sess.publish(&pendingWrite{tmp: tmp, final: final, expect: 10, checkpoint: true}); !errors.Is(err, errSessionFinal) {
		t.Fatalf("late publish after a final close: %v", err)
	}
	if _, err := os.Stat(final); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("the checkpoint of a session ended on purpose exists")
	}
	// A new session of the same identity cannot recover it.
	next := &Session{ID: [16]byte{0xb2}, Identity: sess.Identity, srv: sess.srv, routes: map[uint64]*route{}, conn: c}
	delete(sess.srv.sessions, sess.hex())
	env := &pb.Envelope{RequestId: 9, Body: &pb.Envelope_RecoverSession{RecoverSession: &pb.RecoverSession{FromSessionId: sess.ID[:]}}}
	if err := next.recoverSession(c, env, env.GetRecoverSession()); err != nil {
		t.Fatal(err)
	}
	if e := lastError(t, out); e.Code != pb.ErrorCode_ERROR_UNKNOWN_SESSION {
		t.Fatalf("got %v, want UNKNOWN_SESSION", e)
	}
}

// RecoverSession finds checkpoints only in the caller's own identity
// directory (I7, I8), and never while the old session still runs.
func TestRecoverIsIdentityScoped(t *testing.T) {
	srv, sess, c, out := snapFixture(t)
	// Bob's checkpoint of session b0...
	bob := srv.layout.IdentitySnapshots("bb")
	os.MkdirAll(filepath.Join(bob, checkpointsDir), 0o700)
	bobSession := [16]byte{0xb0}
	os.WriteFile(checkpointPath(filepath.Join(bob, checkpointsDir), bobSession[:]), []byte("x"), 0o600)
	env := &pb.Envelope{RequestId: 3, Body: &pb.Envelope_RecoverSession{RecoverSession: &pb.RecoverSession{FromSessionId: bobSession[:]}}}
	if err := sess.recoverSession(c, env, env.GetRecoverSession()); err != nil {
		t.Fatal(err)
	}
	if e := lastError(t, out); e.Code != pb.ErrorCode_ERROR_UNKNOWN_SESSION {
		t.Fatalf("alice reached bob's checkpoint: %v", e)
	}
	// A running session of alice is resumed, not recovered.
	out.Reset()
	other := &Session{ID: [16]byte{0xa2}, Identity: sess.Identity, srv: srv, routes: map[uint64]*route{}}
	srv.sessions[other.hex()] = other
	env = &pb.Envelope{RequestId: 4, Body: &pb.Envelope_RecoverSession{RecoverSession: &pb.RecoverSession{FromSessionId: other.ID[:]}}}
	if err := sess.recoverSession(c, env, env.GetRecoverSession()); err != nil {
		t.Fatal(err)
	}
	if e := lastError(t, out); !strings.Contains(e.Message, "still running") {
		t.Fatalf("got %v", e)
	}
}

// A corrupt checkpoint fails closed before anything reaches the worker.
func TestRecoverCorruptCheckpointFailsClosed(t *testing.T) {
	_, sess, c, out := snapFixture(t)
	dir := sess.checkpointDir()
	os.MkdirAll(dir, 0o700)
	old := [16]byte{0xa0}
	for _, body := range [][]byte{nil, []byte("\x10\x00\x00\x00\x00\x00\x00\x00{\"a\":1}"), bytes.Repeat([]byte{0xff}, 64)} {
		os.WriteFile(checkpointPath(dir, old[:]), body, 0o600)
		out.Reset()
		env := &pb.Envelope{RequestId: 3, Body: &pb.Envelope_RecoverSession{RecoverSession: &pb.RecoverSession{FromSessionId: old[:]}}}
		if err := sess.recoverSession(c, env, env.GetRecoverSession()); err != nil {
			t.Fatal(err)
		}
		if e := lastError(t, out); e.Code != pb.ErrorCode_ERROR_PROTOCOL {
			t.Fatalf("corrupt checkpoint %q: got %v", body, e)
		}
	}
}

// Writes in progress count against the storage quota together, so two
// writes cannot each fit and together exceed it.
func TestReserveWriteQuota(t *testing.T) {
	srv, _, _, _ := snapFixture(t)
	if _, err := srv.reserveWriteQuota("aa", 1000, 600, 0); err != nil {
		t.Fatal(err)
	}
	if code, err := srv.reserveWriteQuota("aa", 1000, 600, 0); err == nil || code != pb.ErrorCode_ERROR_QUOTA {
		t.Fatalf("second write past the quota allowed: %v %v", code, err)
	}
	// Replacing a file counts its size as freed.
	os.MkdirAll(srv.layout.IdentitySnapshots("aa"), 0o700)
	os.WriteFile(filepath.Join(srv.layout.IdentitySnapshots("aa"), "x.safetensors"), make([]byte, 300), 0o600)
	srv.releaseWrite("aa", 600)
	if _, err := srv.reserveWriteQuota("aa", 1000, 900, 300); err != nil {
		t.Fatalf("replacing a 300-byte file with 900 bytes under a 1000-byte quota: %v", err)
	}
	srv.releaseWrite("aa", 900)
	if srv.diskReserved != 0 || len(srv.idReserved) != 0 {
		t.Fatalf("reservations leaked: %d %v", srv.diskReserved, srv.idReserved)
	}
}

// Keys the worker refuses are refused here too (writer/reader agreement).
func TestSnapshotKeyRules(t *testing.T) {
	for _, k := range []string{"", "__metadata__", "__reflop__/meta", "__reflop__/rng/cpu", strings.Repeat("k", 257)} {
		if keyError(k) == "" {
			t.Errorf("key %q accepted", k)
		}
	}
	for _, k := range []string{"0.weight", "layer.1.bias", "__other__", strings.Repeat("k", 256)} {
		if why := keyError(k); why != "" {
			t.Errorf("key %q refused: %s", k, why)
		}
	}
}

func TestSweepCheckpoints(t *testing.T) {
	srv, sess, _, _ := snapFixture(t)
	dir := sess.checkpointDir()
	os.MkdirAll(dir, 0o700)
	old := time.Now().Add(-2 * checkpointKeep)
	write := func(name string, mt time.Time) string {
		p := filepath.Join(dir, name)
		os.WriteFile(p, []byte("x"), 0o600)
		os.Chtimes(p, mt, mt)
		return p
	}
	live := write(sess.hex()+".safetensors", old)
	orphan := write(hex.EncodeToString([]byte{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16})+".safetensors", old)
	recent := write(hex.EncodeToString(bytes.Repeat([]byte{7}, 16))+".safetensors", time.Now())
	tmp := write(".x.safetensors.tmp-1234", old)
	srv.sweepCheckpoints()
	for p, want := range map[string]bool{live: true, orphan: false, recent: true, tmp: false} {
		_, err := os.Stat(p)
		if (err == nil) != want {
			t.Errorf("%s: exists=%v, want %v", filepath.Base(p), err == nil, want)
		}
	}
}

// CloseSession ends a session on purpose and deletes its checkpoint;
// with keep_checkpoint the end is not on purpose: the checkpoint, also one
// still in RAM, reaches the disk for RecoverSession (ADR-075).
func TestCloseSessionKeepCheckpoint(t *testing.T) {
	for _, keep := range []bool{false, true} {
		_, sess, c, out := snapFixture(t)
		c.session = sess
		disk := checkpointPath(sess.checkpointDir(), sess.ID[:])
		if err := os.MkdirAll(filepath.Dir(disk), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(disk, []byte("generation 6"), 0o600); err != nil {
			t.Fatal(err)
		}
		if !sess.adoptRAM(memCheckpoint(t, 7, []byte("state at generation 7")), 0) {
			t.Fatal("not adopted")
		}
		env := &pb.Envelope{RequestId: 9, Body: &pb.Envelope_CloseSession{CloseSession: &pb.CloseSession{KeepCheckpoint: keep}}}
		if err := c.route(env); err != nil {
			t.Fatal(err)
		}
		sess.srv.waitPersist(sess.hex(), 10*time.Second)
		if c.session != nil || !sess.isClosed() || sess.srv.sessions[sess.hex()] != nil {
			t.Fatalf("keep=%v: session still open", keep)
		}
		got, err := os.ReadFile(disk)
		if keep && string(got) != "state at generation 7" {
			t.Fatalf("keep: disk checkpoint %q, %v; want the RAM one", got, err)
		}
		if !keep && !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("closed on purpose, but the checkpoint is still there: %v", err)
		}
		if !sess.srv.waitAllPersists(10*time.Second) || sess.srv.ramHeld != 0 {
			t.Fatalf("keep=%v: %d bytes of RAM checkpoints still held", keep, sess.srv.ramHeld)
		}
		r := wire.NewReader(bytes.NewReader(out.Bytes()), 64<<20)
		env = &pb.Envelope{}
		if err := r.Read(env); err != nil || env.GetSessionClosed() == nil {
			t.Fatalf("keep=%v: reply %v, %v", keep, env, err)
		}
	}
}

// With require_checkpoint, reflopd ends a live session only when it holds a
// checkpoint of it, in RAM or on disk; otherwise the session keeps running
// (reflop.recover() on a live session, ADR-152, GH#214).
func TestCloseSessionRequireCheckpoint(t *testing.T) {
	closeReq := func(keep, require bool) *pb.Envelope {
		return &pb.Envelope{RequestId: 9, Body: &pb.Envelope_CloseSession{CloseSession: &pb.CloseSession{
			KeepCheckpoint: keep, RequireCheckpoint: require}}}
	}
	t.Run("none", func(t *testing.T) {
		_, sess, c, out := snapFixture(t)
		c.session = sess
		if err := c.route(closeReq(true, true)); err != nil {
			t.Fatal(err)
		}
		if c.session != sess || sess.isClosed() || sess.srv.sessions[sess.hex()] != sess {
			t.Fatal("ended a session that has no checkpoint")
		}
		if e := lastError(t, out); e.Code != pb.ErrorCode_ERROR_UNKNOWN_SESSION || !strings.Contains(e.Message, "keeps running") {
			t.Fatalf("error %v", e)
		}
	})
	t.Run("without keep", func(t *testing.T) {
		_, sess, c, out := snapFixture(t)
		c.session = sess
		if !sess.adoptRAM(memCheckpoint(t, 3, []byte("state")), 0) {
			t.Fatal("not adopted")
		}
		if err := c.route(closeReq(false, true)); err != nil {
			t.Fatal(err)
		}
		if sess.isClosed() || lastError(t, out).Code != pb.ErrorCode_ERROR_PROTOCOL {
			t.Fatal("require_checkpoint without keep_checkpoint was not refused")
		}
		sess.dropRAM()
	})
	t.Run("disk", func(t *testing.T) {
		_, sess, c, out := snapFixture(t)
		c.session = sess
		disk := checkpointPath(sess.checkpointDir(), sess.ID[:])
		if err := os.MkdirAll(filepath.Dir(disk), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(disk, []byte("generation 6"), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := c.route(closeReq(true, true)); err != nil {
			t.Fatal(err)
		}
		if c.session != nil || !sess.isClosed() {
			t.Fatal("not closed")
		}
		if got, _ := os.ReadFile(disk); string(got) != "generation 6" {
			t.Fatalf("disk checkpoint %q", got)
		}
		r := wire.NewReader(bytes.NewReader(out.Bytes()), 64<<20)
		env := &pb.Envelope{}
		if err := r.Read(env); err != nil || env.GetSessionClosed() == nil {
			t.Fatalf("reply %v, %v", env, err)
		}
	})
	t.Run("ram not written", func(t *testing.T) {
		// The RAM checkpoint reaches the disk before the worker ends; when
		// it cannot, the session keeps running and the hold is let go.
		srv, sess, c, out := snapFixture(t)
		c.session = sess
		if err := os.MkdirAll(filepath.Dir(sess.checkpointDir()), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(sess.checkpointDir(), []byte("not a directory"), 0o600); err != nil {
			t.Fatal(err)
		}
		if !sess.adoptRAM(memCheckpoint(t, 7, make([]byte, 1000)), 0) {
			t.Fatal("not adopted")
		}
		if err := c.route(closeReq(true, true)); err != nil {
			t.Fatal(err)
		}
		if c.session != sess || sess.isClosed() || sess.ram == nil || sess.ramHold {
			t.Fatalf("closed %v, ram %v, held %v", sess.isClosed(), sess.ram != nil, sess.ramHold)
		}
		if e := lastError(t, out); e.Code != pb.ErrorCode_ERROR_UNKNOWN_SESSION || !strings.Contains(e.Message, "could not write") {
			t.Fatalf("error %v", e)
		}
		sess.dropRAM()
		if !srv.waitAllPersists(10*time.Second) || srv.ramHeld != 0 {
			t.Fatalf("%d bytes of RAM checkpoints still held", srv.ramHeld)
		}
	})
	t.Run("ram", func(t *testing.T) {
		srv, sess, c, _ := snapFixture(t)
		c.session = sess
		if !sess.adoptRAM(memCheckpoint(t, 7, make([]byte, 1000)), 0) {
			t.Fatal("not adopted")
		}
		// Once held, RAM pressure leaves the checkpoint for the recovery.
		if why := sess.holdCheckpoint(); why != "" {
			t.Fatal(why)
		}
		if n := srv.trimRAMCheckpoints(1, 0); n != 0 || sess.ram == nil {
			t.Fatalf("RAM pressure dropped a held checkpoint (%d bytes)", n)
		}
		if err := c.route(closeReq(true, true)); err != nil {
			t.Fatal(err)
		}
		srv.waitPersist(sess.hex(), 10*time.Second)
		if !sess.isClosed() {
			t.Fatal("not closed")
		}
		if got, err := os.ReadFile(checkpointPath(sess.checkpointDir(), sess.ID[:])); err != nil || len(got) != 1000 {
			t.Fatalf("the RAM checkpoint did not reach the disk: %d bytes, %v", len(got), err)
		}
		if !srv.waitAllPersists(10*time.Second) || srv.ramHeld != 0 {
			t.Fatalf("%d bytes of RAM checkpoints still held", srv.ramHeld)
		}
	})
}
