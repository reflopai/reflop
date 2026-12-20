// SPDX-License-Identifier: Apache-2.0

package server

import (
	"crypto/ed25519"
	"crypto/rand"
	"net"
	"sync"
	"testing"
	"time"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/server/reflopd/internal/auth"
)

// detachedSession adds a session that waits for its client, and a fresh
// connection of the same identity that may resume it.
func detachedSession(t *testing.T, srv *Server, id byte) (*Session, *clientConn) {
	t.Helper()
	sess, _, _ := addSession(srv, id)
	sess.conn = nil
	sess.detached = time.Now()
	a, b := net.Pipe()
	t.Cleanup(func() { b.Close() })
	c := srv.newClientConn(a, "tls", "10.0.0.2:1", "")
	c.identity = &auth.Identity{Name: "bob", ID: "bb"}
	return sess, c
}

// A connection that Reload closes while its loop resumes a session must not
// keep that session: close detached only the session it saw, so the resumed
// one stayed attached to a dead connection and the TTL reaper never ended it.
func TestResumeOnClosedConnLeavesSessionDetached(t *testing.T) {
	srv := testServer(8)
	sess, c := detachedSession(t, srv, 0x71)
	c.close()
	err := c.openSession(1, &pb.OpenSession{ResumeSessionId: sess.ID[:]})
	if err != errConnClosed {
		t.Fatalf("openSession on a closed connection: %v, want errConnClosed", err)
	}
	if c.currentSession() != nil {
		t.Fatal("a closed connection took a session")
	}
	sess.mu.Lock()
	conn, detached := sess.conn, sess.detached
	sess.mu.Unlock()
	if conn != nil || detached.IsZero() {
		t.Fatal("the session stays attached to a closed connection; the TTL reaper skips it")
	}
}

// close (on Reload's goroutine) and the loop's resume must not race on the
// connection's session; run with -race.
func TestCloseRacesResume(t *testing.T) {
	srv := testServer(8)
	sess, c := detachedSession(t, srv, 0x72)
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		c.openSession(1, &pb.OpenSession{ResumeSessionId: sess.ID[:]})
	}()
	c.close()
	wg.Wait()
	sess.mu.Lock()
	defer sess.mu.Unlock()
	if sess.conn != nil {
		t.Fatal("the session stays attached to a closed connection")
	}
}

// Reload and Unpair revoke an identity and then end its sessions. A session
// still being opened was not among them yet: addSession must refuse it.
func TestAddSessionRefusesRevokedIdentity(t *testing.T) {
	srv, _, _ := unpairServer(t)
	pub, _, _ := ed25519.GenerateKey(rand.Reader)
	id, err := srv.ids.AddKey("alice", pub, "tls", "")
	if err != nil {
		t.Fatal(err)
	}
	live := &Session{ID: [16]byte{0x73}, Identity: *id}
	if !srv.addSession(live, nil) {
		t.Fatal("an active identity's session was refused")
	}
	if _, err := srv.ids.GuestUnpair(id.ID); err != nil {
		t.Fatal(err)
	}
	late := &Session{ID: [16]byte{0x74}, Identity: *id}
	if srv.addSession(late, nil) {
		t.Fatal("a revoked identity's session was registered after the revocation")
	}
	if _, ok := srv.sessions[late.hex()]; ok {
		t.Fatal("the refused session is in srv.sessions")
	}
}
