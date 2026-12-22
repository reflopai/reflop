// SPDX-License-Identifier: Apache-2.0

package server

import (
	"crypto/ed25519"
	"crypto/rand"
	"encoding/binary"
	"errors"
	"fmt"
	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/pkg/wire"
	"github.com/reflopai/reflop/server/reflopd/internal/auth"
	"io"
	"log"
	"net"
	"strings"
	"testing"
	"time"

	"github.com/reflopai/reflop/server/reflopd/internal/config"
)

func testServer(maxConns uint32) *Server {
	cfg := config.Defaults()
	cfg.Limits.MaxConnections = maxConns
	return &Server{config: cfg, logger: log.New(io.Discard, "", 0), sessions: map[string]*Session{},
		conns: map[*clientConn]bool{}, preauth: map[string]int{}}
}

// SEC_SWEEP M1: connections count from accept, and one source cannot hold
// more than maxPreAuthPerSource unauthenticated connections.
func TestAdmission(t *testing.T) {
	s := testServer(2*maxPreAuthPerSource + 8)
	var held []*admission
	for i := 0; i < maxPreAuthPerSource; i++ {
		a := s.admit("10.0.0.1:1234", true)
		if a == nil {
			t.Fatalf("connection %d from one source refused early", i)
		}
		held = append(held, a)
	}
	if s.admit("10.0.0.1:9999", true) != nil {
		t.Fatal("per-source pre-auth limit not enforced")
	}
	held[0].authenticated() // an authenticated connection frees its pre-auth slot
	if a := s.admit("10.0.0.1:1", true); a == nil {
		t.Fatal("slot not freed by authentication")
	} else {
		held = append(held, a)
	}
	// Authenticated connections fill the rest; the bridge counts too.
	for len(held) < 2*maxPreAuthPerSource+7 {
		a := s.admit("10.0.0.2:1", true)
		if a == nil {
			t.Fatalf("refused at %d of %d", len(held), 2*maxPreAuthPerSource+8)
		}
		a.authenticated()
		held = append(held, a)
	}
	if a := s.admit("ssh", false); a == nil {
		t.Fatal("bridge refused below max_connections")
	} else {
		held = append(held, a)
	}
	if s.admit("10.0.0.3:1", true) != nil || s.admit("ssh", false) != nil {
		t.Fatal("max_connections not enforced")
	}
	for _, a := range held {
		a.release()
		a.release() // idempotent
	}
	if s.nconns != 0 || len(s.preauth) != 0 || s.npreauth != 0 {
		t.Fatalf("leaked slots: %d conns, %d preauth, %v", s.nconns, s.npreauth, s.preauth)
	}
}

// A peer with many addresses: an IPv6 /64 counts as one source, and
// unauthenticated connections from every source together hold at most half
// of max_connections, so Guests that authenticate always find a slot.
func TestAdmissionAcrossManyAddresses(t *testing.T) {
	s := testServer(64)
	var held []*admission
	defer func() {
		for _, a := range held {
			a.release()
		}
	}()
	n := 0
	for i := 0; i < 100; i++ {
		if a := s.admit(fmt.Sprintf("[2001:db8:1:2::%x]:1", i+1), true); a != nil {
			held = append(held, a)
			n++
		}
	}
	if n != maxPreAuthPerSource {
		t.Fatalf("one /64 got %d unauthenticated connections, want %d", n, maxPreAuthPerSource)
	}
	for i := 0; i < 100; i++ {
		if a := s.admit(fmt.Sprintf("10.0.%d.1:1", i), true); a != nil {
			held = append(held, a)
		}
	}
	if s.npreauth != 32 || s.nconns != 32 {
		t.Fatalf("%d unauthenticated of 64, want 32", s.npreauth)
	}
	for i := 0; i < 32; i++ { // authenticating Guests still get in
		if a := s.admit("ssh", false); a == nil {
			t.Fatalf("authenticated slot %d refused", i)
		} else {
			held = append(held, a)
		}
	}
	for _, c := range []struct{ remote, want string }{
		{"[2001:db8:1:2:aaaa::1]:5", "2001:db8:1:2::/64"},
		{"10.1.2.3:4", "10.1.2.3"},
		{"[::ffff:10.1.2.3]:4", "10.1.2.3"},
	} {
		if got := sourceKey(c.remote); got != c.want {
			t.Errorf("sourceKey(%s) = %s, want %s", c.remote, got, c.want)
		}
	}
}

func TestPreAuthFrameCap(t *testing.T) {
	s := testServer(8)
	client, server := net.Pipe()
	done := make(chan struct{})
	go func() {
		s.handleConn(server, "tls", "10.0.0.1:1", "", nil)
		close(done)
	}()
	var hdr [4]byte
	binary.BigEndian.PutUint32(hdr[:], preAuthMaxFrame+1)
	client.SetDeadline(time.Now().Add(5 * time.Second))
	if _, err := client.Write(hdr[:]); err != nil {
		t.Fatal(err)
	}
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("reflopd kept the connection open after an oversized pre-auth frame header")
	}
	client.Close()
}

// SEC_SWEEP L8: failed-handshake audit records are rate-limited per source
// and globally; suppressed records are counted in the next one written.
func TestFailLimiter(t *testing.T) {
	var f failLimiter
	now := time.Unix(1_700_000_000, 0)
	for i := 0; i < failBurst; i++ {
		if ok, _ := f.allow("10.0.0.1:5", now); !ok {
			t.Fatalf("record %d refused within the burst", i)
		}
	}
	for i := 0; i < 50; i++ {
		if ok, _ := f.allow("10.0.0.1:6", now); ok {
			t.Fatal("per-source limit not enforced")
		}
	}
	ok, suppressed := f.allow("10.0.0.1:7", now.Add(failRefill))
	if !ok || suppressed != 50 {
		t.Fatalf("after refill: ok=%v suppressed=%d", ok, suppressed)
	}
	// Many sources: the global bucket caps the total.
	written := 0
	for i := 0; i < 10*failGlobalBurst; i++ {
		ip := net.IPv4(10, 1, byte(i>>8), byte(i)).String()
		if ok, _ := f.allow(ip+":1", now.Add(failRefill)); ok {
			written++
		}
	}
	if written > failGlobalBurst {
		t.Fatalf("%d records written in one instant across sources; global cap is %d", written, failGlobalBurst)
	}
}

// dialAs opens a connection and authenticates as name with a new key of
// its own; it returns the reply to Authenticate.
func dialAs(t *testing.T, s *Server, name string) (*pb.Envelope, *wire.Writer, *wire.Reader, chan struct{}) {
	t.Helper()
	return dialVia(t, s, name, "tls")
}

func dialVia(t *testing.T, s *Server, name, via string) (*pb.Envelope, *wire.Writer, *wire.Reader, chan struct{}) {
	t.Helper()
	pub, priv, _ := ed25519.GenerateKey(rand.Reader)
	if _, err := s.ids.AddKey(name, pub, via, ""); err != nil {
		t.Fatal(err)
	}
	w, r, nonce, done := dialPipe(t, s)
	fp := s.key.Fingerprint[:]
	if err := w.Write(&pb.Envelope{RequestId: 2, Body: &pb.Envelope_Authenticate{Authenticate: &pb.Authenticate{
		PublicKey: pub, Signature: ed25519.Sign(priv, auth.AuthMessage(nonce, fp, pub))}}}); err != nil {
		t.Fatal(err)
	}
	env := &pb.Envelope{}
	if err := r.Read(env); err != nil {
		t.Fatal(err)
	}
	return env, w, r, done
}

// One Guest cannot hold every connection slot: past
// max_connections_per_identity its next connection is refused with
// ERROR_BUSY, while another Guest still gets in; a closed connection gives
// its slot back.
func TestConnectionsPerIdentity(t *testing.T) {
	s, _, _ := unpairServer(t)
	cfg := s.cfg()
	cfg.Limits.MaxConnectionsPerIdentity = 2
	s.config = cfg
	for i := 0; i < 2; i++ {
		if env, _, _, _ := dialAs(t, s, "alice"); env.GetAuthResult() == nil {
			t.Fatalf("connection %d refused: %v", i, env)
		}
	}
	env, _, _, done := dialAs(t, s, "alice")
	if env.GetError().GetCode() != pb.ErrorCode_ERROR_BUSY || !strings.Contains(env.GetError().GetMessage(), "2 connections") {
		t.Fatalf("third connection: %v", env)
	}
	<-done
	if env, _, _, _ := dialAs(t, s, "bob"); env.GetAuthResult() == nil {
		t.Fatalf("another Guest refused: %v", env)
	}
	s.mu.Lock()
	n := s.identConns[mustID(t, s, "alice")]
	s.mu.Unlock()
	if n != 2 {
		t.Fatalf("alice holds %d slots, want 2", n)
	}
}

func mustID(t *testing.T, s *Server, name string) string {
	id, ok := s.ids.Get(name)
	if !ok {
		t.Fatalf("no identity %s", name)
	}
	return id.ID
}

// An authenticated connection with no session and no event subscription
// is closed after idleNoSession without a frame; one that subscribed to
// events stays.
func TestIdleConnectionWithoutSessionIsClosed(t *testing.T) {
	old := idleNoSession
	idleNoSession = 300 * time.Millisecond
	t.Cleanup(func() { idleNoSession = old })
	s, _, _ := unpairServer(t)
	_, _, _, done := dialAs(t, s, "alice")
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("an idle connection without a session stayed open")
	}
	env, w, _, done2 := dialAs(t, s, "bob")
	if env.GetAuthResult() == nil {
		t.Fatal(env)
	}
	if err := w.Write(&pb.Envelope{RequestId: 3, Body: &pb.Envelope_SubscribeEvents{SubscribeEvents: &pb.SubscribeEvents{}}}); err != nil {
		t.Fatal(err)
	}
	select {
	case <-done2:
		t.Fatal("a connection subscribed to events was closed as idle")
	case <-time.After(4 * idleNoSession):
	}
	s.mu.Lock()
	_, alice := s.identConns[mustID(t, s, "alice")]
	s.mu.Unlock()
	if alice {
		t.Fatal("the idle connection's identity slot was not given back")
	}
}

// Past failSources sources, the failure limiter neither grows its table nor
// sweeps it on every call.
func TestFailLimiterTableIsBounded(t *testing.T) {
	var f failLimiter
	now := time.Now()
	start := time.Now()
	for i := 0; i < 4*failSources; i++ {
		f.allow(fmt.Sprintf("10.%d.%d.%d:1", i>>16&255, i>>8&255, i&255), now)
	}
	if len(f.perSource) > failSources {
		t.Fatalf("%d sources tracked, cap %d", len(f.perSource), failSources)
	}
	if d := time.Since(start); d > 2*time.Second {
		t.Fatalf("%d failures took %v", 4*failSources, d)
	}
}

// A session that ends while its connection's read waits with no deadline
// starts the idle limit on that read, so the connection does not keep its
// identity slot for good.
func TestLostSessionStartsTheIdleLimit(t *testing.T) {
	old := idleNoSession
	idleNoSession = 200 * time.Millisecond
	t.Cleanup(func() { idleNoSession = old })
	s := testServer(8)
	client, srvSide := net.Pipe()
	defer client.Close()
	c := s.newClientConn(srvSide, "tls", "10.0.0.2:1", "")
	c.identity = &auth.Identity{Name: "alice", ID: "aa"}
	sess := &Session{srv: s}
	c.sessMu.Lock()
	c.session = sess // a live session: the read waits with no deadline
	c.sessMu.Unlock()
	errc := make(chan error, 1)
	go func() { _, err := c.read(0); errc <- err }()
	select {
	case err := <-errc:
		t.Fatalf("a read with a live session ended: %v", err)
	case <-time.After(3 * idleNoSession):
	}
	sess.mu.Lock()
	sess.closed = true
	sess.mu.Unlock()
	c.sessionLost(sess)
	select {
	case err := <-errc:
		var ne net.Error
		if !errors.As(err, &ne) || !ne.Timeout() {
			t.Fatalf("read ended with %v, want a timeout", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the waiting read did not end after the session was lost")
	}
}

// When unauthenticated connections hold their half of max_connections, a
// new one closes the connection that has handshaken longest instead of
// being refused, so peers that never finish a handshake cannot keep a Guest
// from starting one.
func TestPreAuthEvictsTheOldestHandshake(t *testing.T) {
	s := testServer(8)
	closed := map[int]bool{}
	var held []*admission
	for i := 0; i < 4; i++ {
		a := s.admit(fmt.Sprintf("10.0.0.%d:1", i+1), true)
		if a == nil {
			t.Fatalf("admission %d refused", i)
		}
		a.onEvict(func() { closed[i] = true })
		held = append(held, a)
	}
	a := s.admit("10.0.9.9:1", true)
	if a == nil || !closed[0] || len(closed) != 1 {
		t.Fatalf("admitted %v, closed %v: want the oldest closed for the new one", a != nil, closed)
	}
	// The newcomer took the victim's slot: the totals did not grow while
	// the victim's handler is still on its way out.
	if s.nconns != 4 || s.npreauth != 4 {
		t.Fatalf("after eviction: %d conns, %d handshaking, want 4 and 4", s.nconns, s.npreauth)
	}
	if held[0].authenticated() {
		t.Fatal("an evicted connection authenticated")
	}
	held[0].release() // the evicted connection ends
	a.authenticated() // the new one authenticates: not evictable any more
	filler := s.admit("10.0.9.10:1", true)
	filler.onEvict(func() { closed[9] = true })
	b := s.admit("10.0.9.11:1", true)
	if filler == nil || b == nil || !closed[1] || closed[9] {
		t.Fatalf("next eviction: closed %v, want the oldest still handshaking (1)", closed)
	}
	for _, x := range append(held[1:], a, filler, b) {
		x.release()
	}
	if s.nconns != 0 || s.npreauth != 0 || len(s.handshaking) != 0 {
		t.Fatalf("leaked: %d conns, %d preauth, %d handshaking", s.nconns, s.npreauth, len(s.handshaking))
	}
}

// A Guest at its connection limit that pairs a new key (an invite for its
// name) still authenticates on that connection, so the client keeps the
// pairing; the invite is used up and the key saved by then.
func TestPairingCompletesAtTheConnectionLimit(t *testing.T) {
	s, _, _ := unpairServer(t)
	cfg := s.cfg()
	cfg.Limits.MaxConnectionsPerIdentity = 1
	s.config = cfg
	if env, _, _, _ := dialAs(t, s, "carol"); env.GetAuthResult() == nil {
		t.Fatalf("first connection: %v", env)
	}
	inv, err := s.ids.CreateInvite("carol", time.Hour)
	if err != nil {
		t.Fatal(err)
	}
	pub, priv, _ := ed25519.GenerateKey(rand.Reader)
	w, r, nonce, _ := dialPipe(t, s)
	fp := s.key.Fingerprint[:]
	if err := w.Write(&pb.Envelope{RequestId: 2, Body: &pb.Envelope_Pair{Pair: pairMsg(t, inv, priv, nonce, fp)}}); err != nil {
		t.Fatal(err)
	}
	var env pb.Envelope
	if err := r.Read(&env); err != nil || env.GetPairResult() == nil {
		t.Fatalf("pair: %v %v", err, &env)
	}
	if err := w.Write(&pb.Envelope{RequestId: 3, Body: &pb.Envelope_Authenticate{Authenticate: &pb.Authenticate{
		PublicKey: pub, Signature: ed25519.Sign(priv, auth.AuthMessage(nonce, fp, pub))}}}); err != nil {
		t.Fatal(err)
	}
	env.Reset()
	if err := r.Read(&env); err != nil || env.GetAuthResult() == nil {
		t.Fatalf("authenticate after pairing at the limit: %v %v", err, &env)
	}
	// A plain connection is still refused.
	if env, _, _, _ := dialAs(t, s, "carol"); env.GetError().GetCode() != pb.ErrorCode_ERROR_BUSY {
		t.Fatalf("a third connection: %v", env)
	}
}

// Evicted handlers that have not exited yet (a failed authentication waits
// 500 ms) are bounded: past half of max_connections of them, a new
// connection is refused rather than evicting another.
func TestEvictedHandlersAreBounded(t *testing.T) {
	s := testServer(8) // 4 handshaking, at most 4 evicted handlers
	var held []*admission
	defer func() {
		for _, a := range held {
			a.release()
		}
	}()
	admit := func(i int) *admission {
		a := s.admit(fmt.Sprintf("10.0.%d.1:1", i), true)
		if a != nil {
			a.onEvict(func() {}) // closed, but its handler stays until released
			held = append(held, a)
		}
		return a
	}
	for i := 0; i < 4; i++ {
		admit(i)
	}
	for i := 4; i < 8; i++ { // four evictions; the victims do not exit
		if admit(i) == nil {
			t.Fatalf("eviction %d refused", i-3)
		}
	}
	if admit(8) != nil {
		t.Fatal("a fifth eviction while four evicted handlers still run")
	}
	if s.evicting != 4 || s.nconns != 4 {
		t.Fatalf("%d evicting, %d conns", s.evicting, s.nconns)
	}
	held[0].release() // one evicted handler exits
	if admit(9) == nil {
		t.Fatal("refused after an evicted handler exited")
	}
}

// The TLS listener refuses a key registered for SSH pipe mode, in the words
// of any other failure (ADR-195).
func TestAnSSHKeyIsRefusedOnTLS(t *testing.T) {
	s, _, _ := unpairServer(t)
	env, _, _, _ := dialVia(t, s, "alice", "ssh")
	if e := env.GetError(); e.GetCode() != pb.ErrorCode_ERROR_UNAUTHENTICATED || e.GetMessage() != "authentication failed" {
		t.Fatalf("got %v", env)
	}
}
