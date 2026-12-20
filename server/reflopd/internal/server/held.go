// SPDX-License-Identifier: Apache-2.0

package server

import (
	"fmt"

	"github.com/reflopai/reflop/server/reflopd/internal/audit"
)

// Requests a session sends while the Owner has paused execution wait in
// reflopd until resume (issue #15). Without a bound, a Guest that keeps
// sending during a pause grows reflopd until its cgroup OOM-kills it, which
// ends every session. An honest client sends little while paused, because
// it soon waits on a result.
const maxHeldRequests = 4096 // per session

// maxHeldBytesTotal caps all sessions together (a variable for tests).
var maxHeldBytesTotal int64 = 1 << 30

type heldReq struct {
	req  *request
	conn *clientConn
	size int64
}

// maxHeldBytes is the per-session cap: two of the largest frames, so one
// maximum-size request always fits, but never more than the total cap.
func (s *Session) maxHeldBytes() int64 {
	return min(2*int64(s.srv.cfg().Limits.MaxFrameBytes), maxHeldBytesTotal)
}

// holdLocked queues r behind earlier held requests. A held request is
// counted by the memory it takes: a forwarded body's bytes, or a decoded
// one's estimated size (ADR-181). When the session or
// reflopd already holds too much it returns the message for an ERROR_PAUSED
// answer instead, which the caller sends after unlocking s.mu: a Guest that
// stops reading must not be able to block the session lock with it.
func (s *Session) holdLocked(r *request, c *clientConn) (reject string) {
	n := r.cost
	full := ""
	switch {
	case len(s.held) >= maxHeldRequests:
		full = fmt.Sprintf("%d requests are already waiting", len(s.held))
	case s.heldBytes+n > s.maxHeldBytes():
		full = fmt.Sprintf("%d MiB of requests are already waiting", s.heldBytes>>20)
	case s.srv.heldBytes.Add(n) > maxHeldBytesTotal:
		s.srv.heldBytes.Add(-n)
		full = "the server is holding too many requests from all Guests"
	}
	if full != "" {
		if !s.heldFullLogged {
			s.heldFullLogged = true
			s.srv.audit.Write(audit.Record{Identity: s.Identity.Name, ID: s.Identity.ID, Session: s.hex(),
				Event: "held_queue_full", Fields: map[string]any{"requests": len(s.held), "bytes": s.heldBytes}})
		}
		return "the Owner has paused execution and " + full + "; send this request again after execution resumes"
	}
	r.hold()
	s.held = append(s.held, heldReq{req: r, conn: c, size: n})
	s.heldBytes += n
	return ""
}

// release forwards the held requests in order. Requests that arrive while it
// runs are queued behind them (s.releasing), so nothing overtakes a held one.
// Only one release runs per session: a second one, from a resume that came
// while the first still dispatches, returns at once and leaves the queue to
// it. It stops when execution is paused again; the next resume goes on.
func (s *Session) release() {
	s.mu.Lock()
	if s.releasing {
		s.mu.Unlock()
		return
	}
	if len(s.held) == 0 {
		s.heldFullLogged = false
		s.mu.Unlock()
		return
	}
	s.releasing = true
	s.mu.Unlock()
	for {
		s.mu.Lock()
		if len(s.held) == 0 || s.closed || s.srv.paused.Load() {
			s.releasing = false
			if len(s.held) == 0 {
				s.heldFullLogged = false
			}
			s.mu.Unlock()
			return
		}
		h := s.held[0]
		s.held[0] = heldReq{}
		s.held = s.held[1:]
		s.heldBytes -= h.size
		s.mu.Unlock()
		s.srv.heldBytes.Add(-h.size)
		_ = s.dispatchRequest(h.conn, h.req)
	}
}

// dropHeldOfLocked drops the held requests of connection c, which has gone:
// its client already counts them as failed, and their answers would reach
// nobody. s.mu is held.
func (s *Session) dropHeldOfLocked(c *clientConn) {
	kept := s.held[:0]
	for _, h := range s.held {
		if h.conn == c {
			s.heldBytes -= h.size
			s.srv.heldBytes.Add(-h.size)
			continue
		}
		kept = append(kept, h)
	}
	clear(s.held[len(kept):])
	s.held = kept
}

// dropHeldLocked empties the queue of a session that ended and returns what
// was in it, so the caller can answer each request. s.mu is held.
func (s *Session) dropHeldLocked() []heldReq {
	held := s.held
	s.held, s.releasing = nil, false
	s.srv.heldBytes.Add(-s.heldBytes)
	s.heldBytes = 0
	return held
}
