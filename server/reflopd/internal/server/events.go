// SPDX-License-Identifier: Apache-2.0

package server

import (
	"sync"
	"sync/atomic"
	"time"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
)

// broadcaster delivers informational events to subscribed connections.
// Events have a fixed schema and never cause client actions (§6.2, §12).
// publish only queues them: each connection writes its own (eventQueue), so
// a Guest that stops reading cannot hold up the Owner's commands, auto-yield
// or shutdown, which publish (ADR-080).
type broadcaster struct {
	mu   sync.Mutex
	subs map[*clientConn]bool
}

func newBroadcaster() *broadcaster { return &broadcaster{subs: map[*clientConn]bool{}} }

func (b *broadcaster) subscribe(c *clientConn) {
	c.startEvents()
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
	for _, c := range b.subscribers() {
		c.sendEvent(ev)
	}
}

func (b *broadcaster) subscribers() []*clientConn {
	b.mu.Lock()
	defer b.mu.Unlock()
	subs := make([]*clientConn, 0, len(b.subs))
	for c := range b.subs {
		subs = append(subs, c)
	}
	return subs
}

// flush waits until every subscriber has written its queued events, its
// connection is closed, or d has passed. Shutdown uses it so that Guests
// get SHUTDOWN before their connections close.
func (b *broadcaster) flush(d time.Duration) bool {
	end := time.Now().Add(d)
	for {
		idle := true
		for _, c := range b.subscribers() {
			if c.events.pending.Load() > 0 && !c.isClosed() {
				idle = false
				break
			}
		}
		if idle {
			return true
		}
		if time.Now().After(end) {
			return false
		}
		time.Sleep(5 * time.Millisecond)
	}
}

// eventQueueLen events may wait for a connection's writer. Events are rare
// (Owner commands, auto-yield), so a full queue means the Guest stopped
// reading; its connection is closed rather than blocking or dropping events
// silently.
const eventQueueLen = 64

// shutdownEventWait bounds how long shutdown waits for SHUTDOWN to reach
// the Guests.
const shutdownEventWait = 2 * time.Second

// eventQueue holds a connection's events in order until its writer
// goroutine sends them.
type eventQueue struct {
	once    sync.Once
	ch      chan *pb.Event
	pending atomic.Int64
}

func (c *clientConn) startEvents() {
	c.events.once.Do(func() {
		c.events.ch = make(chan *pb.Event, eventQueueLen)
		go c.writeEvents()
	})
}

func (c *clientConn) writeEvents() {
	for {
		select {
		case ev := <-c.events.ch:
			_ = c.send(&pb.Envelope{RequestId: c.eventsRID.Load(), Body: &pb.Envelope_Event{Event: ev}})
			c.events.pending.Add(-1)
		case <-c.done:
			return
		}
	}
}

// sendEvent queues ev for c without blocking.
func (c *clientConn) sendEvent(ev *pb.Event) {
	c.startEvents()
	c.events.pending.Add(1)
	select {
	case c.events.ch <- ev:
	default:
		c.events.pending.Add(-1)
		c.srv.logf("connection from %s: %d events wait unsent; closing it", c.remote, eventQueueLen)
		c.abort()
	}
}

func (c *clientConn) isClosed() bool {
	select {
	case <-c.done:
		return true
	default:
		return false
	}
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
