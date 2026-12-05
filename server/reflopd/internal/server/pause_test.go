// SPDX-License-Identifier: Apache-2.0

package server

import (
	"bytes"
	"io"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/pkg/wire"
	"github.com/reflopai/reflop/server/reflopd/internal/auth"
	"github.com/reflopai/reflop/server/reflopd/internal/supervisor"
)

// pipeWorker gives sess a worker without a process. With reading, what
// reflopd sends it arrives on the returned channel; without, nothing reads,
// so Send blocks like a worker busy in a long kernel.
func pipeWorker(t *testing.T, sess *Session, reading bool) <-chan *pb.WorkerEnvelope {
	t.Helper()
	pr, pw := io.Pipe()
	t.Cleanup(func() { pr.Close() }) // a blocked Send returns now
	sess.worker = supervisor.NewPipe(strings.NewReader(""), pw)
	got := make(chan *pb.WorkerEnvelope, 16)
	if reading {
		go func() {
			r := wire.NewReader(pr, 64<<20)
			for {
				e := &pb.WorkerEnvelope{}
				if r.Read(e) != nil {
					return
				}
				got <- e
			}
		}()
	}
	return got
}

func received(t *testing.T, got <-chan *pb.WorkerEnvelope, what string) *pb.WorkerEnvelope {
	t.Helper()
	select {
	case e := <-got:
		return e
	case <-time.After(2 * time.Second):
		t.Fatalf("the worker never received %s", what)
		return nil
	}
}

func pauseFixture(t *testing.T) (*Server, *Session, *clientConn, *bytes.Buffer) {
	t.Helper()
	srv, sess, c, out := snapFixture(t)
	srv.events = newBroadcaster()
	return srv, sess, c, out
}

func addSession(srv *Server, id byte) (*Session, *clientConn, *bytes.Buffer) {
	out := &bytes.Buffer{}
	c := &clientConn{srv: srv, w: wire.NewWriter(out, 64<<20), gen: uint64(id)}
	sess := &Session{ID: [16]byte{id}, Identity: auth.Identity{Name: "bob", ID: "bb"}, srv: srv,
		routes: map[uint64]*route{}, streams: map[[2]uint64]uint64{}, conn: c, Device: &DeviceSlot{Name: "cpu"}}
	srv.sessions[sess.hex()] = sess
	return sess, c, out
}

// fakeResume counts the workers resumeSharing brings back.
func fakeResume(t *testing.T) *atomic.Int32 {
	t.Helper()
	var n atomic.Int32
	old := resumeWorker
	resumeWorker = func(*Server, *Session, bool) error { n.Add(1); return nil }
	t.Cleanup(func() { resumeWorker = old })
	return &n
}

// Suspend-resume bug 42: Resume released each session's held requests in
// turn on the caller's goroutine (the monitor's, for auto-yield). A worker
// that did not read held up every later session and the caller.
func TestResumeDoesNotWaitForAStuckWorker(t *testing.T) {
	srv, a, ca, _ := pauseFixture(t)
	pipeWorker(t, a, false)
	b, cb, _ := addSession(srv, 0xb2)
	gotB := pipeWorker(t, b, true)
	srv.Pause(false, "test")
	a.forward(ca, heldExecute(1, 8))
	b.forward(cb, heldExecute(1, 8))
	returnsWithin(t, 2*time.Second, "Resume with a stuck worker", func() { srv.Resume("test") })
	if e := received(t, gotB, "the held execute"); e.GetClient().GetExecute() == nil {
		t.Fatalf("worker got %v, want the held execute", e)
	}
}

// Bug 42 too: `reflopd top` asked each worker for statistics without a
// deadline on the write.
func TestStatsDoesNotBlockOnAStuckWorker(t *testing.T) {
	_, sess, _, _ := pauseFixture(t)
	pipeWorker(t, sess, false)
	returnsWithin(t, 2*time.Second, "stats of a stuck worker", func() {
		sess.stats(50 * time.Millisecond)
		sess.stats(50 * time.Millisecond)
	})
	sess.mu.Lock()
	defer sess.mu.Unlock()
	if len(sess.statsWait) != 0 {
		t.Fatalf("%d stats waiters left behind", len(sess.statsWait))
	}
}

// release runs once per session and stops while paused. This session has
// no worker: dispatching anything would panic.
func TestReleaseStopsWhenPausedAgain(t *testing.T) {
	srv, sess, c, _ := pauseFixture(t)
	srv.paused.Store(true)
	sess.forward(c, heldExecute(1, 8))
	sess.forward(c, heldExecute(2, 8))
	sess.release() // paused again before it ran
	if len(sess.held) != 2 || sess.releasing {
		t.Fatalf("held %d, releasing %v: want both kept for the next resume", len(sess.held), sess.releasing)
	}
	srv.paused.Store(false)
	sess.releasing = true // another release is forwarding the queue
	sess.release()
	if len(sess.held) != 2 {
		t.Fatalf("a second release took %d requests", 2-len(sess.held))
	}
}

// Suspend-resume bug 43: a resume during a suspend still in flight ran the
// helper's resume on a worker not yet suspended (and then ended the
// session), or the suspend finished after the resume and left the worker
// locked while execution ran. Resume now waits for the suspend.
func TestResumeWaitsForASuspendInFlight(t *testing.T) {
	srv, sess, _, _ := pauseFixture(t)
	resumed := fakeResume(t)
	srv.decidePause()
	srv.suspendMu.Lock() // suspendAll is suspending sess
	sess.suspended = true
	done := make(chan struct{})
	go func() { srv.Resume("test"); close(done) }()
	time.Sleep(100 * time.Millisecond)
	if resumed.Load() != 0 || !srv.paused.Load() {
		t.Fatal("resume ran while the suspend was in flight")
	}
	srv.suspendMu.Unlock()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("Resume did not finish after the suspend")
	}
	if resumed.Load() != 1 || srv.paused.Load() || sess.suspended {
		t.Fatalf("resumed %d workers, paused %v, suspended %v; want 1, false, false",
			resumed.Load(), srv.paused.Load(), sess.suspended)
	}
}

// The newest decision wins, whatever order their work runs in: an
// auto-yield resume that runs after a newer pause, or a suspend that runs
// after a newer resume, does nothing.
func TestOvertakenDecisionsDoNothing(t *testing.T) {
	srv, sess, _, _ := pauseFixture(t)
	resumed := fakeResume(t)
	sess.suspended = true
	r := srv.decideResume()
	srv.decidePause()
	srv.resumeSharing(r, "test")
	if resumed.Load() != 0 || !srv.paused.Load() {
		t.Fatal("an overtaken resume brought workers back or ended the pause")
	}

	sess.suspended = false
	p := srv.decidePause()
	srv.Resume("test")
	// Not overtaken, this would freeze the CPU session, which has no worker.
	if res := srv.suspendAll(p, true, "test"); res.Frozen+res.Suspended+res.Killed != 0 || sess.suspended {
		t.Fatalf("an overtaken suspend acted: %+v", res)
	}
}

func uploadChunk(rid uint64, final bool) *pb.Envelope {
	return &pb.Envelope{RequestId: rid, Body: &pb.Envelope_UploadTensor{UploadTensor: &pb.UploadTensor{
		Handle: []byte{9}, Data: []byte{1, 2, 3, 4}, Final: final}}}
}

// Suspend-resume bug 44: an upload the worker ended early (a bad first
// chunk) left its stream behind, so the client's next chunk with that
// request id went to the dead upload.
func TestUploadStreamEndsWithTheWorkersError(t *testing.T) {
	_, sess, c, out := pauseFixture(t)
	sess.streams = map[[2]uint64]uint64{}
	got := pipeWorker(t, sess, true)
	sess.forward(c, uploadChunk(5, false))
	id := received(t, got, "the first chunk").GetClient().GetRequestId()
	sess.deliver(&pb.Envelope{RequestId: id, End: true, Body: &pb.Envelope_Error{Error: &pb.Error{
		Code: pb.ErrorCode_ERROR_PROTOCOL, Message: "bad chunk"}}})
	if len(sess.streams) != 0 || len(sess.routes) != 0 {
		t.Fatalf("streams %v, routes %d left after the upload ended", sess.streams, len(sess.routes))
	}
	if lastError(t, out).Code != pb.ErrorCode_ERROR_PROTOCOL {
		t.Fatal("the client did not get the worker's error")
	}
}

// Bug 44 too: when the connection goes, its unfinished uploads can never
// finish. reflopd forgets them and tells the worker to free their buffers;
// the connection's held requests go too.
func TestDetachAbortsUnfinishedUploads(t *testing.T) {
	srv, sess, c, _ := pauseFixture(t)
	sess.streams = map[[2]uint64]uint64{}
	got := pipeWorker(t, sess, true)
	sess.forward(c, uploadChunk(5, false))
	id := received(t, got, "the first chunk").GetClient().GetRequestId()
	srv.paused.Store(true)
	sess.forward(c, heldExecute(6, 8))
	sess.detach(c)
	if len(sess.streams) != 0 || len(sess.routes) != 0 || len(sess.held) != 0 || sess.heldBytes != 0 || srv.heldBytes.Load() != 0 {
		t.Fatalf("after detach: streams %v, routes %d, held %d (%d bytes, server %d)", sess.streams, len(sess.routes),
			len(sess.held), sess.heldBytes, srv.heldBytes.Load())
	}
	ab := received(t, got, "UploadAbort").GetUploadAbort()
	if ab == nil || len(ab.RequestIds) != 1 || ab.RequestIds[0] != id {
		t.Fatalf("worker got abort %v, want [%d]", ab, id)
	}
}

// Suspend-resume bug 45: a snapshot, checkpoint, restore or recovery that
// ended after a reconnect answered the old connection.
func TestSnapshotReplyAfterReconnectIsDropped(t *testing.T) {
	_, sess, c, out := pauseFixture(t)
	id := sess.newRoute(c, 7, "restore", func(resp *pb.Envelope) { sess.reply(c, 7, resp) })
	sess.detach(c)
	out2 := &bytes.Buffer{}
	sess.conn = &clientConn{srv: sess.srv, w: wire.NewWriter(out2, 64<<20), gen: 2}
	sess.deliver(&pb.Envelope{RequestId: id, End: true, Body: &pb.Envelope_Restored{Restored: &pb.Restored{}}})
	if out.Len() != 0 || out2.Len() != 0 {
		t.Fatalf("the old request's reply was sent (%d bytes old, %d bytes new connection)", out.Len(), out2.Len())
	}
}
