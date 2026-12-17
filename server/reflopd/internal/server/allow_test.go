// SPDX-License-Identifier: Apache-2.0

package server

import (
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/pkg/wire"
	"github.com/reflopai/reflop/server/reflopd/internal/audit"
	"github.com/reflopai/reflop/server/reflopd/internal/auth"
	"github.com/reflopai/reflop/server/reflopd/internal/gpu"
)

// ADR-167: the handshake says this reflopd knows allowances, and lists the
// identity's own.
func TestAllowancesInCapabilities(t *testing.T) {
	s := testServer(8)
	s.config.Allow = map[string][]string{"alice": {"gpu-info"}}
	empty := []*DeviceSlot{}
	s.slots.Store(&empty)
	a := s.capabilitiesFor(&auth.Identity{Name: "alice"}).Capabilities
	b := s.capabilitiesFor(&auth.Identity{Name: "bob"}).Capabilities
	if !slices.Contains(a, "owner_allow") || !slices.Contains(a, "allow:gpu-info") || slices.Contains(a, "allow:sleep") {
		t.Fatalf("alice: %v", a)
	}
	if !slices.Contains(b, "owner_allow") || slices.ContainsFunc(b, func(c string) bool { return strings.HasPrefix(c, "allow:") }) {
		t.Fatalf("bob: %v", b)
	}
}

func runtimeEnv(op pb.SessionRuntime_Op) *pb.Envelope {
	return &pb.Envelope{RequestId: 7, Body: &pb.Envelope_SessionRuntime{SessionRuntime: &pb.SessionRuntime{Op: op}}}
}

// reflopd refuses an op the Owner has not allowed before it reaches the
// worker, naming the command, and audits the first use in a session once.
func TestRuntimeOpsNeedTheAllowance(t *testing.T) {
	srv, sess, c, out := snapFixture(t)
	for _, op := range []pb.SessionRuntime_Op{pb.SessionRuntime_OP_MEM_GET_INFO, pb.SessionRuntime_OP_SLEEP} {
		out.Reset()
		if err := sess.dispatch(c, runtimeEnv(op)); err != nil {
			t.Fatal(err)
		}
		e := lastError(t, out)
		want := "reflopd allow alice " + runtimeAllowance(op)
		if e.Code != pb.ErrorCode_ERROR_PERMISSION_DENIED || !strings.Contains(e.Message, want) {
			t.Fatalf("%v: %v %q", op, e.Code, e.Message)
		}
	}
	for _, op := range []pb.SessionRuntime_Op{pb.SessionRuntime_OP_SET_MEMORY_FRACTION,
		pb.SessionRuntime_OP_SET_CACHING_ALLOCATOR, pb.SessionRuntime_OP_EMPTY_CACHE} {
		if a := runtimeAllowance(op); a != "" {
			t.Fatalf("%v needs %q: the worker's own allocator needs no allowance", op, a)
		}
	}
	srv.config.Allow = map[string][]string{"alice": {"gpu-info"}}
	for range 3 {
		if !sess.allow(c, 1, "gpu-info") {
			t.Fatal("allowed gpu-info refused")
		}
	}
	if sess.allow(c, 1, "sleep") {
		t.Fatal("sleep allowed")
	}
	recs, err := audit.QueryFunc(srv.layout.Audit(), func(r audit.Record) bool { return r.Event == "allowance_used" },
		time.Now().Add(-time.Hour), 10)
	if err != nil {
		t.Fatal(err)
	}
	if len(recs) != 1 || recs[0].Fields["allowance"] != "gpu-info" || recs[0].Session != sess.hex() {
		t.Fatalf("audit: %+v", recs)
	}
}

// Telemetry: one nvidia-smi run per GPU per interval whatever the number of
// Guests; samples go to allowed connections as events and stop when the
// Owner takes gpu-info away.
func TestGPUTelemetry(t *testing.T) {
	srv, sess, _, _ := snapFixture(t)
	var runs atomic.Int32
	util := uint32(42)
	srv.telemetry = newTelemetryHub()
	srv.telemetry.interval = 30 * time.Millisecond
	interval := srv.telemetry.interval
	srv.telemetry.sample = func(g gpu.GPU) (gpu.Sample, bool) {
		if g.UUID != "GPU-a" {
			t.Errorf("sampled %q", g.UUID)
		}
		runs.Add(1)
		return gpu.Sample{Utilization: &util}, true
	}
	sess.Device = &DeviceSlot{Name: "cuda:0", GPU: &gpu.GPU{UUID: "GPU-a"}}

	type got struct {
		reply, events atomic.Int32
		errs          chan *pb.Error
	}
	open := func() (*clientConn, *got) {
		c, guest := pipeConn(t, srv)
		c.session = sess
		g := &got{errs: make(chan *pb.Error, 4)}
		go func() {
			r := wire.NewReader(guest, 1<<20)
			for {
				env := &pb.Envelope{}
				if r.Read(env) != nil {
					return
				}
				switch {
				case env.GetError() != nil:
					g.errs <- env.GetError()
				case env.GetGpuSample() != nil:
					if env.GetGpuSample().GetUtilization() != 42 {
						t.Errorf("reply %v", env.GetGpuSample())
					}
					g.reply.Add(1)
				case env.GetEvent().GetKind() == pb.Event_KIND_GPU_TELEMETRY:
					if env.GetEvent().GetGpuSample().GetUtilization() != 42 {
						t.Errorf("event %v", env.GetEvent())
					}
					g.events.Add(1)
				}
			}
		}()
		return c, g
	}

	c1, g1 := open()
	if err := c1.gpuTelemetry(1); err != nil {
		t.Fatal(err)
	}
	if e := <-g1.errs; e.Code != pb.ErrorCode_ERROR_PERMISSION_DENIED || runs.Load() != 0 {
		t.Fatalf("not allowed: %v, %d runs", e, runs.Load())
	}

	srv.cfgMu.Lock()
	srv.config.Allow = map[string][]string{"alice": {"gpu-info"}}
	srv.cfgMu.Unlock()
	c2, g2 := open()
	start := time.Now()
	for _, c := range []*clientConn{c1, c2} {
		if err := c.gpuTelemetry(2); err != nil {
			t.Fatal(err)
		}
	}
	time.Sleep(10 * interval)
	if g1.reply.Load() != 1 || g2.reply.Load() != 1 || g1.events.Load() < 3 || g2.events.Load() < 3 {
		t.Fatalf("replies %d %d, events %d %d", g1.reply.Load(), g2.reply.Load(), g1.events.Load(), g2.events.Load())
	}
	// One per tick for both Guests, plus the first reply (measured against
	// the time that really passed: a loaded machine oversleeps).
	ticks := int32(time.Since(start)/interval) + 2
	if n := runs.Load(); n > ticks {
		t.Fatalf("%d nvidia-smi runs in %d intervals for two Guests", n, ticks-2)
	}

	srv.cfgMu.Lock()
	srv.config.Allow = nil
	srv.cfgMu.Unlock()
	time.Sleep(3 * interval)
	before := g1.events.Load() + g2.events.Load()
	time.Sleep(5 * interval)
	if after := g1.events.Load() + g2.events.Load(); after != before {
		t.Fatalf("samples went on after disallow: %d → %d", before, after)
	}
	srv.telemetry.mu.Lock()
	n := len(srv.telemetry.byGPU)
	srv.telemetry.mu.Unlock()
	if n != 0 {
		t.Fatal("the sampler still runs with no Guest left")
	}

	sess.Device = &DeviceSlot{Name: "cpu"}
	srv.cfgMu.Lock()
	srv.config.Allow = map[string][]string{"alice": {"gpu-info"}}
	srv.cfgMu.Unlock()
	if err := c1.gpuTelemetry(3); err != nil {
		t.Fatal(err)
	}
	if e := <-g1.errs; e.Code != pb.ErrorCode_ERROR_PROTOCOL {
		t.Fatalf("CPU session: %v", e)
	}
}

// telemetryConn opens a connection on sess and collects what it receives.
func telemetryConn(t *testing.T, srv *Server, sess *Session) (*clientConn, chan *pb.Envelope) {
	c, guest := pipeConn(t, srv)
	c.session = sess
	got := make(chan *pb.Envelope, 64)
	go func() {
		r := wire.NewReader(guest, 1<<20)
		for {
			env := &pb.Envelope{}
			if r.Read(env) != nil {
				return
			}
			got <- env
		}
	}()
	return c, got
}

// A failing nvidia-smi is rate-limited too: requests within an interval
// get the failure without another run.
func TestTelemetryCountsFailedRuns(t *testing.T) {
	srv, sess, _, _ := snapFixture(t)
	var runs atomic.Int32
	srv.telemetry = newTelemetryHub()
	srv.telemetry.interval = time.Hour
	srv.telemetry.sample = func(gpu.GPU) (gpu.Sample, bool) { runs.Add(1); return gpu.Sample{}, false }
	sess.Device = &DeviceSlot{Name: "cuda:0", GPU: &gpu.GPU{UUID: "GPU-a"}}
	srv.cfgMu.Lock()
	srv.config.Allow = map[string][]string{"alice": {"gpu-info"}}
	srv.cfgMu.Unlock()
	c, got := telemetryConn(t, srv, sess)
	for i := range 5 {
		if err := c.gpuTelemetry(uint64(i + 1)); err != nil {
			t.Fatal(err)
		}
		if e := (<-got).GetError(); e.GetCode() != pb.ErrorCode_ERROR_INTERNAL {
			t.Fatalf("request %d: %v", i, e)
		}
	}
	if n := runs.Load(); n != 1 {
		t.Fatalf("%d nvidia-smi runs in one interval", n)
	}
}

// The allowance taken away while nvidia-smi runs: the sample is not sent.
func TestTelemetryChecksTheAllowanceAfterSampling(t *testing.T) {
	srv, sess, _, _ := snapFixture(t)
	srv.telemetry = newTelemetryHub()
	srv.telemetry.sample = func(gpu.GPU) (gpu.Sample, bool) {
		srv.cfgMu.Lock()
		srv.config.Allow = nil // `reflopd disallow` and its reload, meanwhile
		srv.cfgMu.Unlock()
		return gpu.Sample{}, true
	}
	sess.Device = &DeviceSlot{Name: "cuda:0", GPU: &gpu.GPU{UUID: "GPU-a"}}
	srv.cfgMu.Lock()
	srv.config.Allow = map[string][]string{"alice": {"gpu-info"}}
	srv.cfgMu.Unlock()
	c, got := telemetryConn(t, srv, sess)
	if err := c.gpuTelemetry(1); err != nil {
		t.Fatal(err)
	}
	env := <-got
	if env.GetError().GetCode() != pb.ErrorCode_ERROR_PERMISSION_DENIED {
		t.Fatalf("got %v", env)
	}
	srv.telemetry.mu.Lock()
	defer srv.telemetry.mu.Unlock()
	for _, sm := range srv.telemetry.byGPU {
		if sm.subs[c] {
			t.Fatal("still subscribed")
		}
	}
}
