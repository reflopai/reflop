// SPDX-License-Identifier: Apache-2.0

package server

import (
	"bytes"
	"crypto/tls"
	"errors"
	"fmt"
	"io"
	"net"
	"strings"
	"testing"
	"time"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/pkg/wire"
	"github.com/reflopai/reflop/server/reflopd/internal/auth"
)

// events reads every event written to out, in order.
func events(t *testing.T, out *bytes.Buffer) []*pb.Event {
	t.Helper()
	var got []*pb.Event
	r := wire.NewReader(bytes.NewReader(out.Bytes()), 64<<20)
	for {
		env := &pb.Envelope{}
		if err := r.Read(env); err != nil {
			return got
		}
		if ev := env.GetEvent(); ev != nil {
			got = append(got, ev)
		}
	}
}

// flushEvents waits until queued events are written: connections write
// their events on their own goroutine (ADR-080).
func flushEvents(t *testing.T, srv *Server) {
	t.Helper()
	if !srv.events.flush(5 * time.Second) {
		t.Fatal("queued events were not written within 5s")
	}
}

func subscribe(t *testing.T, c *clientConn, rid uint64) {
	t.Helper()
	env := &pb.Envelope{RequestId: rid, Body: &pb.Envelope_SubscribeEvents{SubscribeEvents: &pb.SubscribeEvents{}}}
	if err := c.route(env); err != nil {
		t.Fatal(err)
	}
}

// GH#84: the PAUSED broadcast reaches only connections subscribed when the
// Owner pauses. A Guest that connects while sharing is paused must be told
// on subscribe, not wait silently on its first request until resume.
func TestSubscribeWhilePausedSendsTheState(t *testing.T) {
	cases := []struct {
		name              string
		paused, yielding  bool
		wantKind          pb.Event_Kind
		wantText          string
		wantNoEventsAtAll bool
	}{
		{name: "running", wantNoEventsAtAll: true},
		{name: "paused", paused: true, wantKind: pb.Event_KIND_PAUSED, wantText: pausedNowText},
		{name: "auto-yield", paused: true, yielding: true, wantKind: pb.Event_KIND_YIELDING, wantText: yieldingNowText},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv, _, c, out := snapFixture(t)
			srv.events = newBroadcaster()
			srv.paused.Store(tc.paused)
			srv.yielding.Store(tc.yielding)
			subscribe(t, c, 7)
			flushEvents(t, srv)
			got := events(t, out)
			if tc.wantNoEventsAtAll {
				if len(got) != 0 {
					t.Fatalf("subscribing while running sent %d events: %v", len(got), got)
				}
				return
			}
			if len(got) != 1 || got[0].Kind != tc.wantKind || got[0].Text != tc.wantText {
				t.Fatalf("got %v, want one %v %q", got, tc.wantKind, tc.wantText)
			}
		})
	}
}

// The state event uses the subscription's request id, like every broadcast,
// and a later Resume still reaches the connection.
func TestPauseStateThenResumeBroadcast(t *testing.T) {
	srv, _, c, out := snapFixture(t)
	srv.events = newBroadcaster()
	srv.paused.Store(true)
	subscribe(t, c, 42)
	srv.paused.Store(false)
	srv.events.publish(pb.Event_KIND_RESUMED, "GPU sharing resumed")
	flushEvents(t, srv)

	r := wire.NewReader(bytes.NewReader(out.Bytes()), 64<<20)
	var kinds []pb.Event_Kind
	for {
		env := &pb.Envelope{}
		if err := r.Read(env); err != nil {
			break
		}
		if env.RequestId != 42 {
			t.Fatalf("event sent with request id %d, want the subscription's 42", env.RequestId)
		}
		kinds = append(kinds, env.GetEvent().GetKind())
	}
	if len(kinds) != 2 || kinds[0] != pb.Event_KIND_PAUSED || kinds[1] != pb.Event_KIND_RESUMED {
		t.Fatalf("events %v, want [PAUSED RESUMED]", kinds)
	}
}

// pipeConn is a connection built as handleConn builds it, over an in-memory
// pipe; the test holds the Guest's end.
func pipeConn(t *testing.T, srv *Server) (*clientConn, net.Conn) {
	t.Helper()
	guest, owner := net.Pipe()
	c := srv.newClientConn(owner, "tls", "pipe", "")
	t.Cleanup(func() { guest.Close(); c.close() })
	return c, guest
}

func shortWriteStall(t *testing.T, d time.Duration) {
	t.Helper()
	old := writeStall
	writeStall = d
	t.Cleanup(func() { writeStall = old })
}

// returnsWithin fails the test unless f returns within d.
func returnsWithin(t *testing.T, d time.Duration, what string, f func()) {
	t.Helper()
	ok := make(chan struct{})
	go func() { f(); close(ok) }()
	select {
	case <-ok:
	case <-time.After(d):
		t.Fatalf("%s blocked for %s", what, d)
	}
}

// BUGS sweep A-1: a subscribed Guest that never reads its connection must
// not hold up the Owner's pause and resume, or any other broadcast. Before
// the fix, publish wrote to each subscriber in turn and blocked on the
// first that stopped reading, for good.
func TestStalledGuestDoesNotBlockOwnerCommands(t *testing.T) {
	shortWriteStall(t, 200*time.Millisecond)
	srv, _, _, _ := snapFixture(t)
	srv.sessions = map[string]*Session{}
	srv.events = newBroadcaster()
	stalled, _ := pipeConn(t, srv)
	subscribe(t, stalled, 1)

	honest, guest := pipeConn(t, srv)
	subscribe(t, honest, 2)
	got := make(chan pb.Event_Kind, 16)
	go func() {
		r := wire.NewReader(guest, 64<<20)
		for {
			env := &pb.Envelope{}
			if r.Read(env) != nil {
				close(got)
				return
			}
			got <- env.GetEvent().GetKind()
		}
	}()

	returnsWithin(t, 2*time.Second, "Pause with a stalled Guest", func() { srv.Pause(false, "test") })
	returnsWithin(t, 2*time.Second, "Resume with a stalled Guest", func() { srv.Resume("test") })
	returnsWithin(t, 2*time.Second, "say with a stalled Guest", func() { srv.events.publish(pb.Event_KIND_OWNER_MESSAGE, "hi") })

	// The honest Guest still gets every event, in order.
	want := []pb.Event_Kind{pb.Event_KIND_PAUSED, pb.Event_KIND_RESUMED, pb.Event_KIND_OWNER_MESSAGE}
	for i, w := range want {
		select {
		case k := <-got:
			if k != w {
				t.Fatalf("event %d is %v, want %v", i, k, w)
			}
		case <-time.After(2 * time.Second):
			t.Fatalf("the honest Guest did not get event %d (%v)", i, w)
		}
	}

	// The stalled connection is closed once its write makes no progress
	// for writeStall, and shutdown's flush does not wait on it.
	if !srv.events.flush(2 * time.Second) {
		t.Fatal("the stalled connection's events never drained")
	}
	if err := stalled.send(&pb.Envelope{}); err == nil {
		t.Fatal("the stalled connection is still open")
	}
}

// A Guest that stops reading cannot make reflopd queue events without
// bound: a full queue closes its connection, and publish never blocks.
func TestEventQueueOverflowClosesTheConnection(t *testing.T) {
	srv, _, _, _ := snapFixture(t)
	srv.events = newBroadcaster()
	c, guest := pipeConn(t, srv)
	subscribe(t, c, 1)
	returnsWithin(t, 2*time.Second, "publishing past a full queue", func() {
		for i := 0; i < 4*eventQueueLen; i++ {
			srv.events.publish(pb.Event_KIND_OWNER_MESSAGE, fmt.Sprint(i))
		}
	})
	// The Guest's end sees the connection closed, after at most the event
	// that was being written.
	guest.SetReadDeadline(time.Now().Add(5 * time.Second))
	if _, err := io.Copy(io.Discard, guest); err != nil {
		t.Fatalf("the Guest's end was not closed: %v", err)
	}
}

// Every write to a Guest is bounded: a response to a Guest that stopped
// reading fails after writeStall instead of blocking its sender for good.
func TestStalledWriteFailsAfterWriteStall(t *testing.T) {
	shortWriteStall(t, 100*time.Millisecond)
	srv, _, _, _ := snapFixture(t)
	c, _ := pipeConn(t, srv)
	var err error
	returnsWithin(t, 2*time.Second, "a write to a stalled Guest", func() {
		err = c.send(&pb.Envelope{Body: &pb.Envelope_Error{Error: &pb.Error{Message: "x"}}})
	})
	var ne net.Error
	if !errors.As(err, &ne) || !ne.Timeout() {
		t.Fatalf("write error %v, want a timeout", err)
	}
	if err := c.send(&pb.Envelope{}); err == nil {
		t.Fatal("the connection stayed open after a stalled write")
	}
}

// The same over TLS on a real socket, where the kernel's buffers fill
// first. Closing the connection must not wait on a close_notify alert,
// which the stalled Guest would never take either.
func TestStalledTLSWriteFailsAndCloses(t *testing.T) {
	shortWriteStall(t, 300*time.Millisecond)
	srv, _, _, _ := snapFixture(t)
	dir := t.TempDir()
	key, err := auth.LoadOrCreateServerKey(dir+"/server.key", dir+"/server.crt")
	if err != nil {
		t.Fatal(err)
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	accepted := make(chan *tls.Conn, 1)
	go func() {
		conn, err := ln.Accept()
		if err != nil {
			close(accepted)
			return
		}
		tc := tls.Server(conn, &tls.Config{Certificates: []tls.Certificate{key.Cert}, MinVersion: tls.VersionTLS13})
		if tc.Handshake() != nil {
			close(accepted)
			return
		}
		accepted <- tc
	}()
	guest, err := tls.Dial("tcp", ln.Addr().String(), &tls.Config{InsecureSkipVerify: true, MinVersion: tls.VersionTLS13})
	if err != nil {
		t.Fatal(err)
	}
	defer guest.Close()
	tc := <-accepted
	if tc == nil {
		t.Fatal("TLS handshake failed")
	}
	c := srv.newClientConn(tc, "tls", "test", "")
	defer c.close()

	big := &pb.Envelope{Body: &pb.Envelope_Error{Error: &pb.Error{Message: strings.Repeat("a", 48<<20)}}}
	returnsWithin(t, 5*time.Second, "a large write to a stalled TLS Guest", func() { err = c.send(big) })
	var ne net.Error
	if !errors.As(err, &ne) || !ne.Timeout() {
		t.Fatalf("write error %v, want a timeout", err)
	}
	// The socket is closed: the Guest reads what was buffered, then the end.
	guest.SetReadDeadline(time.Now().Add(5 * time.Second))
	if _, err := io.Copy(io.Discard, guest); err != nil && (errors.As(err, &ne) && ne.Timeout()) {
		t.Fatalf("the Guest's socket was not closed: %v", err)
	}
}

// A slow Guest that keeps reading is never cut off: the deadline applies
// to each chunk, not to the whole frame. The Guest takes 4 KiB every 20 ms,
// so a chunk goes out well within writeStall, the frame does not.
func TestSlowReaderIsNotCutOff(t *testing.T) {
	shortWriteStall(t, 200*time.Millisecond)
	srv, _, _, _ := snapFixture(t)
	c, guest := pipeConn(t, srv)
	msg := strings.Repeat("a", 20*writeChunk)
	read := make(chan error, 1)
	go func() {
		env := &pb.Envelope{}
		err := wire.NewReader(&slowReader{guest, 4 << 10, 20 * time.Millisecond}, 64<<20).Read(env)
		if err == nil && env.GetError().GetMessage() != msg {
			err = errors.New("the frame arrived damaged")
		}
		read <- err
	}()
	start := time.Now()
	if err := c.send(&pb.Envelope{Body: &pb.Envelope_Error{Error: &pb.Error{Message: msg}}}); err != nil {
		t.Fatalf("a slow but steady Guest was cut off after %s: %v", time.Since(start), err)
	}
	if took := time.Since(start); took < 4*writeStall {
		t.Fatalf("the write took %s, not much more than writeStall; the test proves nothing", took)
	}
	if err := <-read; err != nil {
		t.Fatal(err)
	}
}

// slowReader reads at most n bytes at a time, waiting before each read.
type slowReader struct {
	r     io.Reader
	n     int
	delay time.Duration
}

func (s *slowReader) Read(p []byte) (int, error) {
	time.Sleep(s.delay)
	return s.r.Read(p[:min(len(p), s.n)])
}
