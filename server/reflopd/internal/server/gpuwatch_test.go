// SPDX-License-Identifier: Apache-2.0

package server

import (
	"encoding/hex"
	"net"
	"strings"
	"sync"
	"testing"
	"time"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/server/reflopd/internal/audit"
	"github.com/reflopai/reflop/server/reflopd/internal/config"
	"github.com/reflopai/reflop/server/reflopd/internal/supervisor"
)

// The worker's GPU watchdog reports ERROR_TIMEOUT before it exits: reflopd
// ends the session as its own watchdog does, with a watchdog audit record.
// Any other fatal is a worker bug, as before.
func TestGPUWatchdogEndsTheSession(t *testing.T) {
	srv, sess, _, _ := snapFixture(t)
	srv.config.Quotas = map[string]config.Quota{"alice": {ExecuteWallMS: 150}}
	sess.onFatal(&pb.Error{Code: pb.ErrorCode_ERROR_TIMEOUT, Message: "execute 5 ran on the GPU for 0.2 s"})
	deadline := time.Now().Add(5 * time.Second)
	for !sess.isClosed() && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if !sess.isClosed() {
		t.Fatal("the session was not ended")
	}
	sess.mu.Lock()
	why := sess.lostWhy
	sess.mu.Unlock()
	if !strings.Contains(why, "wall-clock quota on the GPU") {
		t.Fatalf("ended with %q", why)
	}
	// Ended by the worker's exit before its fatal frame was read: the exit
	// status gives the reason, and the watchdog record is written too.
	s2 := &Session{ID: [16]byte{0x77}, Identity: sess.Identity, srv: srv, routes: map[uint64]*route{}}
	s2.lost(supervisor.GPUTimeoutReason)
	recs, err := audit.Query(srv.layout.Audit(), "alice", time.Now().Add(-time.Hour), 0)
	if err != nil {
		t.Fatal(err)
	}
	n := 0
	for _, r := range recs {
		if r.Event == "watchdog" && r.Session == s2.hex() {
			n++
		}
	}
	if n != 1 {
		t.Fatalf("%d watchdog records for the exit-first session, want 1", n)
	}
	// The record is written as the session's end finishes: wait for it.
	own := 0
	for end := time.Now().Add(5 * time.Second); own == 0 && time.Now().Before(end); time.Sleep(10 * time.Millisecond) {
		if recs, err = audit.Query(srv.layout.Audit(), "alice", time.Now().Add(-time.Hour), 0); err != nil {
			t.Fatal(err)
		}
		for _, r := range recs {
			if r.Event == "watchdog" && r.Session == sess.hex() && r.Fields["gpu"] == true {
				own++
			}
		}
	}
	if own != 1 {
		t.Fatalf("%d GPU watchdog records for the fatal-frame session, want 1: %+v", own, recs)
	}
}

// The wall limit reaches the worker at start and when it changes.
func TestWallLimitReachesTheWorker(t *testing.T) {
	srv, sess, _, _ := snapFixture(t)
	srv.config.Quotas = map[string]config.Quota{"alice": {ExecuteWallMS: 900}}
	if init := srv.workerInit(sess, false); init.Limits.GetQuotaExecuteWallMs() != 900 {
		t.Fatalf("init limit %d", init.Limits.GetQuotaExecuteWallMs())
	}
	srv.config.Quotas = map[string]config.Quota{"alice": {ExecuteWallMS: 300}}
	if u := sess.allowedUpdate(); u == nil || u.GetExecuteWallMs() != 300 {
		t.Fatalf("update %v", u)
	}
}

// A session ended for good (reflopd kill, revoke, unpair, CloseSession) is
// marked before it leaves the session table and until its checkpoint is
// deleted: RecoverSession refuses it in between, so the Guest cannot revive
// a session the Owner killed.
func TestKilledSessionCannotBeRecovered(t *testing.T) {
	srv, sess, c, out := snapFixture(t)
	killed := [16]byte{0xee}
	srv.mu.Lock()
	srv.endingFinal = map[string]bool{hex.EncodeToString(killed[:]): true}
	srv.mu.Unlock()
	env := &pb.Envelope{RequestId: 9, Body: &pb.Envelope_RecoverSession{RecoverSession: &pb.RecoverSession{FromSessionId: killed[:]}}}
	if err := sess.recoverSession(c, env, env.GetRecoverSession()); err != nil {
		t.Fatal(err)
	}
	if e := lastError(t, out); e.GetCode() != pb.ErrorCode_ERROR_UNKNOWN_SESSION || !strings.Contains(e.GetMessage(), "ended") {
		t.Fatalf("recover of a session being ended: %v", e)
	}
	// closeFinal marks the session while it runs and clears the mark after.
	victim := &Session{ID: [16]byte{0xef}, Identity: sess.Identity, srv: srv, routes: map[uint64]*route{}}
	victim.closeFinal("killed by the Owner")
	srv.mu.Lock()
	_, left := srv.endingFinal[victim.hex()]
	srv.mu.Unlock()
	if left {
		t.Fatal("the mark outlived closeFinal")
	}
}

// A session ending while its RAM checkpoint is being finished: finishRAM
// takes the memfd under the session lock before sealing it, so clearWrite
// never closes a file finishRAM is using (run with -race).
func TestFinishRAMAndClearWriteDoNotRace(t *testing.T) {
	for i := 0; i < 50; i++ {
		_, sess, c, _ := snapFixture(t)
		mf, err := newMemfd("test")
		if err != nil {
			t.Skip("memfd: ", err)
		}
		mf.Write([]byte("checkpoint"))
		pw := &pendingWrite{memfd: mf, expect: 10}
		var wg sync.WaitGroup
		wg.Add(2)
		go func() {
			defer wg.Done()
			sess.finishRAM(c, 1, pw, &pb.Envelope{Body: &pb.Envelope_CheckpointSaved{CheckpointSaved: &pb.CheckpointSaved{}}})
		}()
		go func() { defer wg.Done(); sess.clearWrite(pw) }()
		wg.Wait()
		if pw.memfd != nil {
			t.Fatal("the memfd was left in the pending write")
		}
	}
}

// A Guest that reads a large reply slowly holds its connection's writer:
// at shutdown its session's end waits on that writer. Shutdown ends every
// session at once and, after the wait, closes every connection, so it
// finishes and the other sessions end too.
func TestShutdownIsNotHeldBySlowReader(t *testing.T) {
	srv, sess, _, _ := snapFixture(t)
	client, srvSide := net.Pipe() // nobody reads client: writes block
	defer client.Close()
	c := srv.newClientConn(srvSide, "tls", "10.0.0.2:1", "")
	srv.conns[c] = true
	sess.conn = c
	sess.routes[1] = &route{gen: c.gen, rid: 1, kind: "execute"}
	other := &Session{ID: [16]byte{0xb0}, Identity: sess.Identity, srv: srv, routes: map[uint64]*route{}}
	srv.sessions[other.hex()] = other
	// A large reply in flight to the slow reader holds the writer.
	go c.send(&pb.Envelope{RequestId: 2, Body: &pb.Envelope_FetchChunk{FetchChunk: &pb.FetchChunk{Data: make([]byte, 4<<20)}}})
	time.Sleep(50 * time.Millisecond)
	start := time.Now()
	srv.closeSessionsForShutdown(200 * time.Millisecond)
	if d := time.Since(start); d > 5*time.Second {
		t.Fatalf("shutdown took %v", d)
	}
	if !sess.isClosed() || !other.isClosed() {
		t.Fatal("a session was left running")
	}
}
