// SPDX-License-Identifier: Apache-2.0

package server

import (
	"fmt"
	"strconv"
	"sync"
	"time"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/server/reflopd/internal/audit"
	"github.com/reflopai/reflop/server/reflopd/internal/gpu"
)

// Owner allowances (ADR-167). Some PyTorch calls under `reflop run` show the
// whole GPU or hold it beyond the Guest's own work, so a Guest may use them
// only when the Owner allows it for that identity (`reflopd allow`). reflopd
// checks the allowance in force on every such request, so taking it away
// applies at once; the worker checks the allowances its session started
// with as well. The first use of each allowance in a session is audited.

// runtimeAllowance names the allowance a SessionRuntime op needs, if any.
func runtimeAllowance(op pb.SessionRuntime_Op) string {
	switch op {
	case pb.SessionRuntime_OP_MEM_GET_INFO:
		return "gpu-info"
	case pb.SessionRuntime_OP_SLEEP:
		return "sleep"
	}
	return ""
}

// notAllowed is the error text for a request the identity's allowances
// do not cover. It names the command the Owner would run.
func (s *Server) notAllowed(name, allowance string) string {
	shown := s.shown(name)
	return fmt.Sprintf("the reFLOP Owner has not allowed %s for %s; the Owner turns it on with `reflopd allow %s %s`",
		allowance, shown, shown, allowance)
}

// allow reports whether sess's identity may use allowance a now, audits its
// first use in the session, and answers a refusal on c.
func (sess *Session) allow(c *clientConn, rid uint64, a string) bool {
	if !sess.srv.cfg().Allowed(sess.Identity.Name, a) {
		c.sendErr(rid, pb.ErrorCode_ERROR_PERMISSION_DENIED, sess.srv.notAllowed(sess.Identity.Name, a))
		return false
	}
	sess.mu.Lock()
	first := !sess.allowUsed[a]
	if first {
		if sess.allowUsed == nil {
			sess.allowUsed = map[string]bool{}
		}
		sess.allowUsed[a] = true
	}
	sess.mu.Unlock()
	if first {
		sess.srv.audit.Write(audit.Record{Identity: sess.Identity.Name, ID: sess.Identity.ID, Session: sess.hex(),
			Event: "allowance_used", Fields: map[string]any{"allowance": a}})
	}
	return true
}

// telemetryInterval is how often a GPU's telemetry is sampled while
// connections follow it, and how old a sample may be when one asks.
var telemetryInterval = time.Second

// telemetryHub runs nvidia-smi for Guests that follow a GPU's telemetry:
// one sampler per GPU, at most one run per telemetryInterval.
type telemetryHub struct {
	mu     sync.Mutex
	byGPU  map[string]*gpuSampler
	sample func(gpu.GPU) (gpu.Sample, bool) // gpu.Telemetry; tests replace it
}

type gpuSampler struct {
	key     string
	g       gpu.GPU
	subs    map[*clientConn]bool // guarded by telemetryHub.mu
	running bool                 // guarded by telemetryHub.mu

	smu    sync.Mutex // serializes nvidia-smi runs
	last   *pb.GpuSample
	lastAt time.Time
}

func newTelemetryHub() *telemetryHub {
	return &telemetryHub{byGPU: map[string]*gpuSampler{}, sample: gpu.Telemetry}
}

func gpuKey(g *gpu.GPU) string {
	if g.UUID != "" {
		return g.UUID
	}
	return "#" + strconv.Itoa(g.Index)
}

// current returns a sample at most telemetryInterval old, taking one if
// needed.
func (h *telemetryHub) current(sm *gpuSampler, fresh bool) *pb.GpuSample {
	sm.smu.Lock()
	defer sm.smu.Unlock()
	if !fresh && sm.last != nil && time.Since(sm.lastAt) < telemetryInterval {
		return sm.last
	}
	smp, ok := h.sample(sm.g)
	if !ok {
		return nil
	}
	now := time.Now()
	sm.last = &pb.GpuSample{MemoryUsedBytes: smp.MemoryUsedBytes, MemoryUtilization: smp.MemoryUtilization,
		Utilization: smp.Utilization, TemperatureC: smp.TemperatureC, SmClockMhz: smp.SMClockMHz,
		PowerMw: smp.PowerMW, TimeUnixMs: now.UnixMilli()}
	sm.lastAt = now
	return sm.last
}

// gpuTelemetry answers GetGpuTelemetry: a sample now, then one about every
// telemetryInterval as an event, while c keeps a session on that GPU and the
// allowance holds.
func (c *clientConn) gpuTelemetry(rid uint64) error {
	sess := c.currentSession()
	if sess == nil {
		c.sendErr(rid, pb.ErrorCode_ERROR_UNKNOWN_SESSION, "open a session first")
		return nil
	}
	if sess.Device.GPU == nil {
		c.sendErr(rid, pb.ErrorCode_ERROR_PROTOCOL, "the session's device is not a GPU")
		return nil
	}
	if !sess.allow(c, rid, "gpu-info") {
		return nil
	}
	h := c.srv.telemetry
	if h == nil {
		c.sendErr(rid, pb.ErrorCode_ERROR_INTERNAL, "this reflopd samples no GPU telemetry")
		return nil
	}
	key := gpuKey(sess.Device.GPU)
	h.mu.Lock()
	sm := h.byGPU[key]
	if sm == nil {
		sm = &gpuSampler{key: key, g: *sess.Device.GPU, subs: map[*clientConn]bool{}}
		h.byGPU[key] = sm
	}
	h.mu.Unlock()
	t := h.current(sm, false)
	if t == nil {
		c.sendErr(rid, pb.ErrorCode_ERROR_INTERNAL, "the Owner's nvidia-smi did not report this GPU's telemetry")
		return nil
	}
	if err := c.send(&pb.Envelope{RequestId: rid, End: true, Body: &pb.Envelope_GpuSample{GpuSample: t}}); err != nil {
		return err
	}
	h.mu.Lock()
	sm.subs[c] = true
	start := !sm.running
	sm.running = true
	h.mu.Unlock()
	if start {
		go h.run(c.srv, sm)
	}
	return nil
}

// following reports whether c still gets sm's samples: its connection is
// open, its session is on sm's GPU and the Owner still allows gpu-info.
func (s *Server) following(c *clientConn, sm *gpuSampler) bool {
	if c.isClosed() {
		return false
	}
	sess := c.currentSession()
	return sess != nil && sess.Device.GPU != nil && gpuKey(sess.Device.GPU) == sm.key &&
		s.cfg().Allowed(sess.Identity.Name, "gpu-info")
}

func (h *telemetryHub) run(s *Server, sm *gpuSampler) {
	tick := time.NewTicker(telemetryInterval)
	defer tick.Stop()
	for range tick.C {
		h.mu.Lock()
		subs := make([]*clientConn, 0, len(sm.subs))
		for c := range sm.subs {
			subs = append(subs, c)
		}
		h.mu.Unlock()
		var keep []*clientConn
		for _, c := range subs {
			if s.following(c, sm) {
				keep = append(keep, c)
			} else {
				h.drop(c)
			}
		}
		if len(keep) == 0 {
			h.mu.Lock()
			if len(sm.subs) == 0 { // none subscribed since the copy above
				sm.running = false
				delete(h.byGPU, sm.key)
				h.mu.Unlock()
				return
			}
			h.mu.Unlock()
			continue
		}
		t := h.current(sm, true)
		if t == nil {
			continue
		}
		ev := &pb.Event{Kind: pb.Event_KIND_GPU_TELEMETRY, TimeUnixMs: t.TimeUnixMs, GpuSample: t}
		for _, c := range keep {
			c.sendEvent(ev)
		}
	}
}

// drop stops sending samples to c (its connection ended).
func (h *telemetryHub) drop(c *clientConn) {
	if h == nil { // a Server built without one (tests)
		return
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	for _, sm := range h.byGPU {
		delete(sm.subs, c)
	}
}
