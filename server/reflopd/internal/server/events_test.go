// SPDX-License-Identifier: Apache-2.0

package server

import (
	"bytes"
	"testing"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/pkg/wire"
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
