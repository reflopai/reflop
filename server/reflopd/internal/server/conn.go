// SPDX-License-Identifier: Apache-2.0

package server

import (
	"crypto/rand"
	"crypto/tls"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net"
	"sync"
	"sync/atomic"
	"time"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/pkg/wire"
	"github.com/reflopai/reflop/server/reflopd/internal/audit"
	"github.com/reflopai/reflop/server/reflopd/internal/auth"
)

// ProtocolVersion is reflop.v1.
const ProtocolVersion = 1

var connGen atomic.Uint64

// clientConn is one authenticated (or authenticating) connection.
type clientConn struct {
	srv        *Server
	rw         io.ReadWriteCloser
	r          *wire.Reader
	w          *wire.Writer
	gen        uint64
	transport  string // "tls" or "ssh"
	remote     string
	sshID      string // SSH mode: identity id fixed by the forced command
	nonce      []byte
	identity   *auth.Identity
	sessMu     sync.Mutex // guards session and closed: close runs on other goroutines (Reload)
	session    *Session
	closed     bool // close has run; no session may attach any more
	closeOnce  sync.Once
	done       chan struct{}
	bytesUp    atomic.Uint64
	bytesDown  atomic.Uint64
	eventsRID  atomic.Uint64
	subscribed atomic.Bool
	deadlineMu sync.Mutex // orders every read deadline change: read, frame start, stalls, sessionLost // SubscribeEvents received
	identSlot  bool       // holds one of its identity's connection slots
	adm        *admission // its slot; nil in tests and for the SSH bridge
	paired     bool       // a Pair succeeded on this connection
	events     eventQueue
	account    atomic.Pointer[auth.Identity] // the authenticated identity, readable from other goroutines
	lastFrame  int                           // bytes of the last frame read, with its length prefix
	idle       bool                          // authenticated: a started frame gets readStall per read
	inFrame    atomic.Bool                   // a frame read after authentication has started: its bytes must keep coming
	data       chan *pb.Envelope             // dataset requests for dataLoop; made by the first one
}

// handleConn serves one connection. adm (from admit) is released by the
// caller; handleConn only gives back its pre-authentication slot.
func (s *Server) handleConn(rw io.ReadWriteCloser, transport, remote, sshID string, adm *admission) {
	c := s.newClientConn(rw, transport, remote, sshID)
	c.adm = adm
	max := uint32(s.cfg().Limits.MaxFrameBytes)
	defer c.close()
	if err := c.handshake(); err != nil {
		s.logf("connection from %s: %v", remote, err)
		return
	}
	c.r.SetMax(max)
	adm.authenticated() // done in the handshake, before AuthResult
	s.addConn(c)
	defer s.removeConn(c)
	c.loop()
}

func (s *Server) newClientConn(rw io.ReadWriteCloser, transport, remote, sshID string) *clientConn {
	c := &clientConn{
		srv: s, rw: rw, transport: transport, remote: remote, sshID: sshID,
		gen:  connGen.Add(1),
		done: make(chan struct{}),
	}
	// Until AuthResult, frames are capped at a few KiB: an unauthenticated
	// peer cannot make reflopd hold max_frame_bytes per connection (M1).
	c.r = wire.NewReader(&countingReader{stallReader{c}, &c.bytesUp}, preAuthMaxFrame)
	c.r.OnHeader = func(uint32) {
		c.deadlineMu.Lock()
		c.inFrame.Store(c.idle)
		c.deadlineMu.Unlock()
	}
	c.w = wire.NewWriter(&countingWriter{stallWriter{c, writeStall}, &c.bytesDown}, uint32(s.cfg().Limits.MaxFrameBytes))
	return c
}

func (c *clientConn) close() {
	c.closeOnce.Do(func() {
		close(c.done)
		c.rw.Close()
		c.sessMu.Lock()
		c.closed = true
		sess := c.session
		c.sessMu.Unlock()
		if sess != nil {
			sess.detach(c)
		}
		if c.identSlot {
			c.srv.releaseIdentityConn(c.identity.ID)
		}
		if c.identity != nil {
			c.srv.audit.Write(audit.Record{Identity: c.identity.Name, ID: c.identity.ID, Event: "disconnect",
				Fields: map[string]any{"bytes_up": c.bytesUp.Load(), "bytes_down": c.bytesDown.Load()}})
			c.srv.usage.Transfer(c.identity.ID, c.identity.Name, c.bytesUp.Load(), c.bytesDown.Load())
		}
	})
}

// attach makes sess the connection's session, unless close has already
// run: close detaches only the session it saw, so one attached later would
// stay on a dead connection that the TTL reaper never ends.
func (c *clientConn) attach(sess *Session) bool {
	c.sessMu.Lock()
	defer c.sessMu.Unlock()
	if c.closed {
		return false
	}
	c.session = sess
	return true
}

func (c *clientConn) currentSession() *Session {
	c.sessMu.Lock()
	defer c.sessMu.Unlock()
	return c.session
}

func (c *clientConn) send(env *pb.Envelope) error { return c.w.Write(env) }

// abort closes the transport under the connection, so blocked writes and
// the read loop fail and the loop's close() cleans up as usual. A TLS
// connection is closed without its close_notify alert, which would wait on
// the same stalled peer.
func (c *clientConn) abort() {
	if c.rw == nil {
		return
	}
	if tc, ok := c.rw.(*tls.Conn); ok {
		tc.NetConn().Close()
		return
	}
	c.rw.Close()
}

// A write to a peer may make no progress for writeStall before reflopd
// gives up on the connection. Without a limit, a Guest that stops reading
// blocked every writer to its connection for good, and with it the
// broadcasts and Owner commands that write to it (ADR-080).
var writeStall = 30 * time.Second // a variable for tests

// writeChunk is one TLS record. Each chunk must go out within writeStall,
// so a link is cut off only below about 550 bytes/s; smaller chunks would
// cost more deadline updates per byte.
const writeChunk = 16 << 10

// stallWriter writes to the transport in chunks, each with a fresh write
// deadline of writeStall, so a slow link that keeps moving is never cut
// off. Any write error closes the connection: a frame may have been cut
// short, and the stream cannot be resynchronized.
type stallWriter struct {
	c     *clientConn
	stall time.Duration
}

func (s stallWriter) Write(p []byte) (int, error) {
	d, _ := s.c.rw.(interface{ SetWriteDeadline(time.Time) error })
	n := 0
	for n < len(p) {
		end := min(n+writeChunk, len(p))
		if d != nil {
			d.SetWriteDeadline(time.Now().Add(s.stall))
		}
		k, err := s.c.rw.Write(p[n:end])
		n += k
		if err != nil {
			var ne net.Error
			if errors.As(err, &ne) && ne.Timeout() {
				s.c.srv.logf("connection from %s: a write made no progress for %s; closing it", s.c.remote, s.stall)
			}
			s.c.abort()
			return n, err
		}
	}
	return n, nil
}

// quiet reports a connection with no live session and no event
// subscription.
func (c *clientConn) quiet() bool {
	sess := c.currentSession()
	return (sess == nil || sess.isClosed()) && !c.subscribed.Load()
}

// sessionLost starts the idle limit on a read that waits with no deadline
// when ended, the session it held, ends. Under deadlineMu with read, so
// neither undoes the other; a connection that already holds a live
// replacement session is left alone (ADR-182).
func (c *clientConn) sessionLost(ended *Session) {
	c.deadlineMu.Lock()
	defer c.deadlineMu.Unlock()
	// A started frame keeps its readStall deadline; the next read decides.
	if cur := c.currentSession(); c.identity == nil || c.inFrame.Load() || (cur != nil && cur != ended) || !c.quiet() {
		return
	}
	if d, ok := c.rw.(interface{ SetReadDeadline(time.Time) error }); ok {
		d.SetReadDeadline(time.Now().Add(idleNoSession))
	}
}

// readStall is how long the rest of a started frame may stop arriving
// before reflopd gives up on the connection. Between frames an
// authenticated connection may stay quiet for as long as it likes; inside
// one, a peer that stops sending would otherwise keep its partial frame
// buffered for good (ADR-181).
var readStall = 30 * time.Second // a variable for tests

// stallReader gives each read inside a started frame a fresh deadline of
// readStall, so a slow link that keeps moving is never cut off.
type stallReader struct{ c *clientConn }

func (s stallReader) Read(p []byte) (int, error) {
	if s.c.inFrame.Load() {
		if d, ok := s.c.rw.(interface{ SetReadDeadline(time.Time) error }); ok {
			s.c.deadlineMu.Lock() // ordered with sessionLost
			d.SetReadDeadline(time.Now().Add(readStall))
			s.c.deadlineMu.Unlock()
		}
	}
	return s.c.rw.Read(p)
}

// sendErr answers with an error. Text of a failed file or worker start can
// name the Owner's directories: hidePaths takes them out.
func (c *clientConn) sendErr(rid uint64, code pb.ErrorCode, msg string) {
	if c.srv != nil {
		msg = c.srv.hidePaths(msg)
	}
	_ = c.send(&pb.Envelope{RequestId: rid, End: true, Body: &pb.Envelope_Error{Error: &pb.Error{Code: code, Message: msg}}})
}

// read reads the next request. timeout bounds the whole frame (the
// handshake); 0 after authentication means no deadline between frames
// while the connection holds a live session or an event subscription, and
// idleNoSession otherwise (ADR-182).
func (c *clientConn) read(timeout time.Duration) (*request, error) {
	c.deadlineMu.Lock()
	if timeout == 0 && c.identity != nil && c.quiet() {
		timeout = idleNoSession
	}
	if d, ok := c.rw.(interface{ SetReadDeadline(time.Time) error }); ok {
		if timeout > 0 {
			d.SetReadDeadline(time.Now().Add(timeout))
		} else {
			d.SetReadDeadline(time.Time{})
		}
	}
	c.deadlineMu.Unlock()
	// After authentication a started frame must keep arriving, whatever
	// the deadline between frames; before it the handshake's deadline
	// covers the whole frame.
	c.idle = c.identity != nil
	c.inFrame.Store(false)
	defer c.inFrame.Store(false)
	// Read into the connection's reused buffer (GH#182): a decoded body
	// copies every field, and a forwarded one is copied when it is held
	// (request.hold) or encoded for the worker.
	b, err := c.r.ReadFrameReused()
	if err != nil {
		return nil, err
	}
	c.lastFrame = len(b) + frameHeaderBytes
	r, err := parseFrame(b, c.identity == nil)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", errDecode, err)
	}
	return r, nil
}

// decoded returns the request's envelope: for a forwarded kind, one with
// no body, which the handshake refuses like any other unexpected message.
func (r *request) decoded() *pb.Envelope {
	if r.env != nil {
		return r.env
	}
	return &pb.Envelope{RequestId: r.rid, End: r.end}
}

var errDecode = errors.New("malformed message")

// frameHeaderBytes is the length prefix of every frame (pkg/wire).
const frameHeaderBytes = 4

// handshake: Hello → HelloResponse → (Pair →) Authenticate → AuthResult.
func (c *clientConn) handshake() error {
	req, err := c.read(15 * time.Second)
	if err != nil {
		return err
	}
	env := req.decoded()
	h := env.GetHello()
	if h == nil {
		c.sendErr(env.RequestId, pb.ErrorCode_ERROR_PROTOCOL, "expected Hello")
		return errors.New("first message was not Hello")
	}
	if !contains(h.ProtocolVersions, ProtocolVersion) || !contains(h.OpsetVersions, 1) {
		c.sendErr(env.RequestId, pb.ErrorCode_ERROR_UNSUPPORTED_VERSION,
			fmt.Sprintf("this server speaks protocol %d and opset 1", ProtocolVersion))
		return errors.New("unsupported client version")
	}
	// Before pairing or authentication: an old client would refuse what this
	// server sends it later, with a message that does not say to update.
	if msg := clientUpdateMessage(h.ClientKind, h.ClientVersion); msg != "" {
		c.sendErr(env.RequestId, pb.ErrorCode_ERROR_UNSUPPORTED_VERSION, msg)
		return fmt.Errorf("refused client %.20q %.40q: older than %s", h.ClientKind, h.ClientVersion, MinClientVersion)
	}
	c.nonce = make([]byte, 32)
	if _, err := rand.Read(c.nonce); err != nil {
		return err
	}
	fp := c.srv.key.Fingerprint
	if err := c.send(&pb.Envelope{RequestId: env.RequestId, End: true, Body: &pb.Envelope_HelloResponse{
		HelloResponse: &pb.HelloResponse{ProtocolVersion: ProtocolVersion, ServerNonce: c.nonce, ServerKeyFingerprint: fp[:]}}}); err != nil {
		return err
	}
	for attempts := 0; attempts < 3; attempts++ {
		req, err = c.read(30 * time.Second)
		if err != nil {
			return err
		}
		env = req.decoded()
		switch b := env.Body.(type) {
		case *pb.Envelope_Pair:
			if c.transport != "tls" {
				c.sendErr(env.RequestId, pb.ErrorCode_ERROR_PERMISSION_DENIED, "pairing is only available in daemon mode")
				return errors.New("pair over ssh")
			}
			id, err := c.srv.ids.Redeem(b.Pair, c.nonce, fp[:])
			if err != nil {
				fields := map[string]any{"remote": c.remote}
				var ie *auth.InviteError
				var kr *auth.KeyRegisteredError
				switch {
				case errors.As(err, &ie):
					fields["reason"] = ie.Reason
				case errors.As(err, &kr):
					fields["reason"] = "key already registered to " + kr.Name
					c.srv.logf("%s tried to pair with the key of %q again: that Guest forgot this server without "+
						"telling it. To let them pair again, run: reflopd unpair %s", c.remote, c.srv.shown(kr.Name), c.srv.shown(kr.Name))
				default:
					fields["reason"] = "the pairing could not be stored or read"
					c.srv.logf("%s tried to pair: %v", c.remote, err)
				}
				c.auditFailure("pair_failed", fields)
				// The peer is a stranger until its invite is checked. Only a
				// KeyRegisteredError, which comes after that, is told in full.
				msg := auth.ErrInvite.Error()
				switch {
				case kr != nil:
					msg = kr.Error()
				case !errors.Is(err, auth.ErrInvite):
					msg = "this server cannot pair now; the Owner finds the reason in reflopd's log"
				}
				c.sendErr(env.RequestId, pb.ErrorCode_ERROR_INVITE, msg)
				return err
			}
			c.paired = true
			c.srv.audit.Write(audit.Record{Identity: id.Name, ID: id.ID, Event: "paired", Fields: map[string]any{"remote": c.remote}})
			c.srv.logf("paired a new key for %q from %s", c.srv.shown(id.Name), c.remote)
			if err := c.send(&pb.Envelope{RequestId: env.RequestId, End: true, Body: &pb.Envelope_PairResult{
				PairResult: &pb.PairResult{IdentityName: id.Name, IdentityId: id.IDBytes()}}}); err != nil {
				return err
			}
		case *pb.Envelope_Authenticate:
			id, err := c.srv.ids.Authenticate(b.Authenticate, c.nonce, fp[:], c.sshID)
			if err != nil {
				fields := map[string]any{"remote": c.remote, "transport": c.transport}
				if errors.Is(err, auth.ErrSSHOnly) {
					fields["reason"] = "key registered for ssh"
				}
				c.auditFailure("auth_failed", fields)
				time.Sleep(500 * time.Millisecond)
				c.sendErr(env.RequestId, pb.ErrorCode_ERROR_UNAUTHENTICATED, "authentication failed")
				return err
			}
			// A connection that just paired authenticates even at the
			// limit: its invite is used up and its key saved, and the
			// client keeps the pairing only once it authenticates.
			if !c.srv.claimIdentityConn(id.ID, c.paired) {
				n := c.srv.cfg().Limits.MaxConnectionsPerIdentity
				c.srv.logf("%q already has %d connections (limits.max_connections_per_identity); refused one more from %s",
					c.srv.shown(id.Name), n, c.remote)
				c.sendErr(env.RequestId, pb.ErrorCode_ERROR_BUSY, fmt.Sprintf(
					"you already have %d connections to this server, its limit per Guest; close one and try again", n))
				return errors.New("too many connections for one identity")
			}
			c.identSlot = true
			c.identity = id
			// Commit the admission before AuthResult: a handshake evicted
			// meanwhile ends here, without a success the client would trust.
			if !c.adm.authenticated() {
				return errors.New("closed to make room for a newer handshake")
			}
			c.account.Store(id)
			caps := c.srv.capabilitiesFor(id)
			c.srv.audit.Write(audit.Record{Identity: id.Name, ID: id.ID, Event: "connect",
				Fields: map[string]any{"remote": c.remote, "transport": c.transport}})
			return c.send(&pb.Envelope{RequestId: env.RequestId, End: true, Body: &pb.Envelope_AuthResult{
				AuthResult: &pb.AuthResult{IdentityName: id.Name, IdentityId: id.IDBytes(), Capabilities: caps, GpuUuid: id.GPUUUID}}})
		default:
			c.sendErr(env.RequestId, pb.ErrorCode_ERROR_UNAUTHENTICATED, "authenticate first")
			return errors.New("request before authentication")
		}
	}
	return errors.New("too many handshake messages")
}

// auditFailure writes a failed-handshake record, rate-limited per source
// address and globally (L8). Suppressed records are counted in the next one.
func (c *clientConn) auditFailure(event string, fields map[string]any) {
	ok, suppressed := c.srv.fails.allow(c.remote, time.Now())
	if !ok {
		return
	}
	if suppressed > 0 {
		fields["suppressed_before"] = suppressed
	}
	c.srv.audit.Write(audit.Record{Identity: "?", Event: event, Fields: fields})
}

func contains(xs []uint32, v uint32) bool {
	for _, x := range xs {
		if x == v {
			return true
		}
	}
	return false
}

// loop routes requests until the connection ends.
func (c *clientConn) loop() {
	for {
		req, err := c.read(0)
		if err != nil {
			if errors.Is(err, errDecode) || errors.Is(err, wire.ErrFrameTooLarge) {
				c.sendErr(0, pb.ErrorCode_ERROR_PROTOCOL, err.Error())
				c.srv.audit.Write(audit.Record{Identity: c.identity.Name, ID: c.identity.ID, Event: "validation_failed",
					Fields: map[string]any{"stage": "V0/V1", "error": err.Error()}})
			}
			return
		}
		if !c.srv.ids.IsActive(c.identity.ID) {
			c.sendErr(req.rid, pb.ErrorCode_ERROR_UNAUTHENTICATED, revokedMessage)
			return
		}
		// The upload-bandwidth quota covers every byte the Guest sends
		// (GH#17): datasets, tensor uploads, inline tensors, graphs and
		// control messages, on all of the identity's connections. Not
		// reading meanwhile makes TCP slow the sender down.
		if q := c.srv.quota(c.identity.Name); q.UploadBytesPerSec > 0 {
			c.srv.throttle(c.identity.ID, uint64(c.lastFrame), uint64(q.UploadBytesPerSec))
		}
		if err := c.routeRequest(req); err != nil {
			if !errors.Is(err, errUnpaired) && !errors.Is(err, errConnClosed) {
				c.srv.logf("%s: %v", c.srv.shown(c.identity.Name), err)
			}
			return
		}
	}
}

// routeRequest routes one request: a forwarded kind straight to the
// session, any other through route.
func (c *clientConn) routeRequest(req *request) error {
	if req.env != nil && !sessionKind(req.env) {
		return c.route(req.env)
	}
	sess := c.currentSession()
	if sess == nil {
		c.sendErr(req.rid, pb.ErrorCode_ERROR_UNKNOWN_SESSION, "open a session first")
		return nil
	}
	return sess.forwardRequest(c, req)
}

// sessionKind reports a decoded request the session answers or forwards:
// it goes to the session with its request, which carries its decoded cost
// for the held queue.
func sessionKind(env *pb.Envelope) bool {
	switch env.Body.(type) {
	case *pb.Envelope_Snapshot, *pb.Envelope_Restore, *pb.Envelope_Checkpoint, *pb.Envelope_RecoverSession,
		*pb.Envelope_NativeBaseline, *pb.Envelope_SessionRuntime:
		return true
	}
	return false
}

func (c *clientConn) route(env *pb.Envelope) error {
	rid := env.RequestId
	if sessionKind(env) || forwarded[bodyNumber(env)] {
		return c.routeRequest(envRequest(env)) // from a test or the self-test
	}
	switch b := env.Body.(type) {
	case *pb.Envelope_Ping:
		return c.send(&pb.Envelope{RequestId: rid, End: true, Body: &pb.Envelope_Pong{Pong: &pb.Pong{Nonce: b.Ping.Nonce}}})
	case *pb.Envelope_Unpair:
		return c.unpair(rid)
	case *pb.Envelope_GetUsage:
		return c.send(&pb.Envelope{RequestId: rid, End: true, Body: &pb.Envelope_UsageReport{UsageReport: c.srv.guestUsage(c.identity.ID, c.identity.Name)}})
	case *pb.Envelope_GetGpuTelemetry:
		return c.gpuTelemetry(rid)
	case *pb.Envelope_SubscribeEvents:
		c.eventsRID.Store(rid)
		c.subscribed.Store(true)
		c.srv.events.subscribe(c)
		c.srv.sendPauseState(c)
		return nil
	case *pb.Envelope_OpenSession:
		return c.openSession(rid, b.OpenSession)
	case *pb.Envelope_CloseSession:
		if b.CloseSession.RequireCheckpoint && !b.CloseSession.KeepCheckpoint {
			c.sendErr(rid, pb.ErrorCode_ERROR_PROTOCOL, "require_checkpoint needs keep_checkpoint")
			return nil
		}
		if sess := c.currentSession(); sess != nil {
			if b.CloseSession.RequireCheckpoint {
				// reflop.recover() rolls a live session back (ADR-152): end
				// it only when a checkpoint will be there to recover.
				why := sess.holdCheckpoint()
				if why == "" {
					why = sess.persistHeld()
				}
				if why != "" {
					c.sendErr(rid, pb.ErrorCode_ERROR_UNKNOWN_SESSION, why)
					return nil
				}
			}
			if b.CloseSession.KeepCheckpoint {
				// Not on purpose: a new Guest process takes over from the
				// checkpoint (ADR-075). The Guest could get the same by
				// dropping the connection and waiting out the session TTL.
				sess.close("closed by client; checkpoint kept")
			} else {
				sess.closeFinal("closed by client")
			}
			c.attach(nil)
		}
		return c.send(&pb.Envelope{RequestId: rid, End: true, Body: &pb.Envelope_SessionClosed{SessionClosed: &pb.SessionClosed{}}})
	case *pb.Envelope_PackBegin, *pb.Envelope_PackChunk, *pb.Envelope_PackCommit, *pb.Envelope_ListDatasets,
		*pb.Envelope_DeleteDataset:
		return c.queueData(env)
	case *pb.Envelope_ListSnapshots, *pb.Envelope_DeleteSnapshot, *pb.Envelope_DescribeSnapshot:
		return c.snapshotAdmin(env)
	case *pb.Envelope_Snapshot, *pb.Envelope_Restore, *pb.Envelope_Checkpoint, *pb.Envelope_RecoverSession,
		*pb.Envelope_NativeBaseline, *pb.Envelope_SessionRuntime:
		sess := c.currentSession()
		if sess == nil {
			c.sendErr(rid, pb.ErrorCode_ERROR_UNKNOWN_SESSION, "open a session first")
			return nil
		}
		return sess.forward(c, env)
	default:
		c.sendErr(rid, pb.ErrorCode_ERROR_PROTOCOL, "unexpected message")
		return errors.New("unexpected client message")
	}
}

// revokedMessage is sent to a connection whose identity was revoked.
const revokedMessage = "this identity was revoked; run `reflop unpair` to forget this server"

// errUnpaired ends the connection after a successful Unpair.
var errUnpaired = errors.New("unpaired by the Guest")

// errConnClosed ends the loop of a connection that close already ended.
var errConnClosed = errors.New("connection closed")

// unpair revokes the connection's own identity at the Guest's request
// (`reflop unpair`, ADR-025), ends its sessions and closes the connection.
// The identity stays in the store, marked, until the Owner deletes it.
func (c *clientConn) unpair(rid uint64) error {
	id, err := c.srv.ids.GuestUnpair(c.identity.ID)
	if err != nil {
		c.sendErr(rid, pb.ErrorCode_ERROR_UNAUTHENTICATED, revokedMessage)
		return err
	}
	c.srv.audit.Write(audit.Record{Identity: id.Name, ID: id.ID, Event: "guest_unpaired",
		Fields: map[string]any{"remote": c.remote, "keys": len(id.Keys)}})
	c.srv.logf("%q ran `reflop unpair` from %s: its keys are revoked. To delete it and its data and free "+
		"the name, run: reflopd unpair %s", c.srv.shown(id.Name), c.remote, c.srv.shown(id.Name))
	c.srv.kill("the Guest unpaired", func(sess *Session) bool { return sess.Identity.ID == id.ID })
	if err := c.send(&pb.Envelope{RequestId: rid, End: true, Body: &pb.Envelope_Unpaired{
		Unpaired: &pb.Unpaired{IdentityName: id.Name}}}); err != nil {
		return err
	}
	return errUnpaired
}

func (c *clientConn) openSession(rid uint64, req *pb.OpenSession) error {
	// A session whose worker died may be replaced on the same connection
	// (the client then recovers it from its checkpoint).
	if cur := c.currentSession(); cur != nil && !cur.isClosed() {
		c.sendErr(rid, pb.ErrorCode_ERROR_PROTOCOL, "this connection already has a session")
		return nil
	}
	if len(req.ResumeSessionId) > 0 {
		sess, err := c.srv.resume(c, req.ResumeSessionId)
		if err != nil {
			c.sendErr(rid, pb.ErrorCode_ERROR_UNKNOWN_SESSION, err.Error())
			return nil
		}
		if !c.attach(sess) {
			// The connection closed while the session was being resumed:
			// leave it detached, for the client to resume again or the TTL.
			sess.detach(c)
			return errConnClosed
		}
		return c.send(&pb.Envelope{RequestId: rid, End: true, Body: &pb.Envelope_SessionOpened{SessionOpened: &pb.SessionOpened{
			SessionId: sess.ID[:], Resumed: true, Numerics: sess.numerics, Seed: sess.seed,
			EnabledOpIds: c.srv.filterOps(sess.Device)}}})
	}
	sess, err := c.srv.openSession(c, req)
	if err != nil {
		var se *statusError
		if errors.As(err, &se) {
			c.sendErr(rid, se.code, se.msg)
			return nil
		}
		c.sendErr(rid, pb.ErrorCode_ERROR_INTERNAL, err.Error())
		return nil
	}
	if !c.attach(sess) {
		// No client knows this session's id: end it now.
		sess.closeFinal("the connection closed while the session opened")
		return errConnClosed
	}
	return c.send(&pb.Envelope{RequestId: rid, End: true, Body: &pb.Envelope_SessionOpened{SessionOpened: &pb.SessionOpened{
		SessionId: sess.ID[:], Numerics: sess.numerics, Seed: sess.seed, EnabledOpIds: c.srv.filterOps(sess.Device)}}})
}

type statusError struct {
	code pb.ErrorCode
	msg  string
}

func (e *statusError) Error() string { return e.msg }

func statusf(code pb.ErrorCode, f string, a ...any) error {
	return &statusError{code: code, msg: fmt.Sprintf(f, a...)}
}

type countingReader struct {
	r io.Reader
	n *atomic.Uint64
}

func (c *countingReader) Read(p []byte) (int, error) {
	n, err := c.r.Read(p)
	c.n.Add(uint64(n))
	return n, err
}

type countingWriter struct {
	w io.Writer
	n *atomic.Uint64
}

func (c *countingWriter) Write(p []byte) (int, error) {
	n, err := c.w.Write(p)
	c.n.Add(uint64(n))
	return n, err
}

func hexID(b []byte) string { return hex.EncodeToString(b) }

var _ net.Conn = (*net.TCPConn)(nil)
