// SPDX-License-Identifier: Apache-2.0

package server

import (
	"sync"
	"time"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
)

// broadcaster delivers informational events to subscribed connections.
// Events have a fixed schema and never cause client actions (§6.2, §12).
type broadcaster struct {
	mu   sync.Mutex
	subs map[*clientConn]bool
}

func newBroadcaster() *broadcaster { return &broadcaster{subs: map[*clientConn]bool{}} }

func (b *broadcaster) subscribe(c *clientConn) {
	b.mu.Lock()
	b.subs[c] = true
	b.mu.Unlock()
}

func (b *broadcaster) unsubscribe(c *clientConn) {
	b.mu.Lock()
	delete(b.subs, c)
	b.mu.Unlock()
}

func newEvent(kind pb.Event_Kind, text string) *pb.Event {
	if len(text) > 1000 {
		text = text[:1000]
	}
	return &pb.Event{Kind: kind, Text: text, TimeUnixMs: time.Now().UnixMilli()}
}

func (b *broadcaster) publish(kind pb.Event_Kind, text string) {
	ev := newEvent(kind, text)
	b.mu.Lock()
	subs := make([]*clientConn, 0, len(b.subs))
	for c := range b.subs {
		subs = append(subs, c)
	}
	b.mu.Unlock()
	for _, c := range subs {
		c.sendEvent(ev)
	}
}

func (c *clientConn) sendEvent(ev *pb.Event) {
	_ = c.send(&pb.Envelope{RequestId: c.eventsRID.Load(), Body: &pb.Envelope_Event{Event: ev}})
}

// Texts of the events a connection gets when it subscribes while sharing is
// paused (GH#84).
const (
	pausedNowText   = "the Owner has paused GPU sharing; your requests wait until the Owner resumes it"
	yieldingNowText = "the Owner is using the GPU; Guest work waits until the Owner is done"
)

// sendPauseState tells a connection that just subscribed that sharing is
// paused or yielding. The broadcast reaches only connections subscribed at
// the time, so a Guest that connected later blocked on its first request
// with no message until resume (GH#84). If a resume races with this, the
// connection gets RESUMED after it, so the last event it sees is current.
func (s *Server) sendPauseState(c *clientConn) {
	if !s.paused.Load() {
		return
	}
	if s.yielding.Load() {
		c.sendEvent(newEvent(pb.Event_KIND_YIELDING, yieldingNowText))
	} else {
		c.sendEvent(newEvent(pb.Event_KIND_PAUSED, pausedNowText))
	}
	if !s.paused.Load() {
		c.sendEvent(newEvent(pb.Event_KIND_RESUMED, "GPU sharing resumed"))
	}
}
