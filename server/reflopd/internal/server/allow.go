// SPDX-License-Identifier: Apache-2.0

package server

import (
	"crypto/hmac"
	"crypto/sha256"
	"fmt"
	"slices"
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

// runtimeAllowance names the allowance a SessionRuntime request needs, if
// any. Of the tuning settings, only turning TunableOp on needs one: the
// others take effect only while it is on, or act on the Guest's own worker
// (ADR-168).
func runtimeAllowance(m *pb.SessionRuntime) string {
	switch m.GetOp() {
	case pb.SessionRuntime_OP_MEM_GET_INFO:
		return "gpu-info"
	case pb.SessionRuntime_OP_SLEEP:
		return "sleep"
	case pb.SessionRuntime_OP_SET_TUNING:
		if m.GetTuning().GetTunableopEnabled() {
			return "tuning"
		}
	}
	return ""
}

// allowedUpdate returns the allowances sess's identity has now when they
// differ from what its worker has, or nil.
// allowedUpdate returns what sess's worker should now have, when the
// allowances or the quotas in force differ from what it has (ADR-168,
// ADR-183); nil when nothing changed.
func (sess *Session) allowedUpdate() *pb.OwnerAllowed {
	now := sess.srv.allowances(sess.Identity.Name)
	q := sess.srv.quota(sess.Identity.Name)
	mem, flops, wall := uint64(q.DeviceMemoryBytes), q.ExecuteFLOPs, q.ExecuteWallMS
	sess.mu.Lock()
	defer sess.mu.Unlock()
	if sess.closed || (slices.Equal(now, sess.workerAllowed) && [3]uint64{mem, flops, wall} == sess.workerQuota) {
		return nil
	}
	if now == nil {
		now = []string{}
	}
	return &pb.OwnerAllowed{Allowed: now, DeviceMemoryQuotaBytes: &mem, ExecuteFlopsQuota: &flops, ExecuteWallMs: &wall}
}

// pushAllowed sends sess's worker the allowances and quotas in force when
// they changed. Each send reads the configuration again under allowMu, so of
// two quick reloads the worker ends with the later one.
func (sess *Session) pushAllowed() {
	sess.allowMu.Lock()
	defer sess.allowMu.Unlock()
	now := sess.allowedUpdate()
	if now == nil || sess.worker == nil {
		return
	}
	if err := sess.worker.Send(&pb.WorkerEnvelope{Body: &pb.WorkerEnvelope_OwnerAllowed{OwnerAllowed: now}}); err != nil {
		return // the worker is gone; its session ends
	}
	sess.mu.Lock()
	sess.workerAllowed = now.Allowed
	sess.workerQuota = [3]uint64{now.GetDeviceMemoryQuotaBytes(), now.GetExecuteFlopsQuota(), now.GetExecuteWallMs()}
	sess.mu.Unlock()
}

// tuningKey is the key the workers of identity id sign and check
// TunableOp results with (ADR-168): derived from the server key, so a
// results file written in one session loads in the identity's later
// sessions, and in no other identity's.
func (s *Server) tuningKey(id string) []byte {
	if s.key == nil {
		return nil
	}
	m := hmac.New(sha256.New, s.key.Private.Seed())
	m.Write([]byte("reflop tunableop results v1\x00"))
	m.Write([]byte(id))
	return m.Sum(nil)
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
// redactDeviceFree zeroes the whole GPU's free memory in a worker's OOM
// error or memory snapshot unless the identity is allowed gpu-info now
// (ADR-169). The worker checks the allowances it has; this checks the
// configuration in force, as allow does for requests.
func (sess *Session) redactDeviceFree(env *pb.Envelope) {
	oom := env.GetError().GetOom()
	snap := env.GetSessionRuntimeReply().GetMemorySnapshot()
	if oom == nil && snap == nil {
		return
	}
	if sess.Identity.Name != "" && sess.srv.cfg().Allowed(sess.Identity.Name, "gpu-info") {
		if oom.GetDeviceFree() != 0 || slices.ContainsFunc(snap.GetTraces(), func(t *pb.MemoryTrace) bool {
			return t.GetDeviceFree() != 0
		}) {
			sess.used("gpu-info") // it shows the whole GPU: the session's first use is audited
		}
		return
	}
	if oom != nil {
		oom.DeviceFree = 0
	}
	for _, t := range snap.GetTraces() {
		if t.DeviceFree != nil {
			*t.DeviceFree = 0
		}
	}
}

func (sess *Session) allow(c *clientConn, rid uint64, a string) bool {
	if !sess.srv.cfg().Allowed(sess.Identity.Name, a) {
		c.sendErr(rid, pb.ErrorCode_ERROR_PERMISSION_DENIED, sess.srv.notAllowed(sess.Identity.Name, a))
		return false
	}
	sess.used(a)
	return true
}

// used records the session's first use of allowance a (audit
// allowance_used), once per session; a failed write is tried again at the
// next use.
func (sess *Session) used(a string) {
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
		err := sess.srv.audit.Write(audit.Record{Identity: sess.Identity.Name, ID: sess.Identity.ID, Session: sess.hex(),
			Event: "allowance_used", Fields: map[string]any{"allowance": a}})
		if err != nil { // the next use tries the record again
			sess.mu.Lock()
			delete(sess.allowUsed, a)
			sess.mu.Unlock()
		}
	}
}

// telemetryInterval is how often a GPU's telemetry is sampled while
// connections follow it, and how old a sample may be when one asks.
const telemetryInterval = time.Second

// telemetryHub runs nvidia-smi for Guests that follow a GPU's telemetry:
// one sampler per GPU, at most one run (failed or not) per
// interval, whoever asks.
type telemetryHub struct {
	mu sync.Mutex
	// byGPU keeps a sampler for good, also with no Guest left: it holds the
	// time of the last run, and a new one would run nvidia-smi again inside
	// the interval (GH#378). There is at most one per GPU of the machine.
	byGPU    map[string]*gpuSampler
	sample   func(gpu.GPU) (gpu.Sample, bool) // gpu.Telemetry; tests replace it
	interval time.Duration                    // telemetryInterval; tests shorten it
}

type gpuSampler struct {
	key     string
	g       gpu.GPU
	subs    map[*clientConn]bool // guarded by telemetryHub.mu
	running bool                 // guarded by telemetryHub.mu

	smu   sync.Mutex // serializes nvidia-smi runs
	last  *pb.GpuSample
	tried time.Time // the last run, failed or not
}

func newTelemetryHub() *telemetryHub {
	return &telemetryHub{byGPU: map[string]*gpuSampler{}, sample: gpu.Telemetry, interval: telemetryInterval}
}

func gpuKey(g *gpu.GPU) string {
	if g.UUID != "" {
		return g.UUID
	}
	return "#" + strconv.Itoa(g.Index)
}

// current returns the newest sample, running nvidia-smi first when the last
// run is telemetryInterval old. Nil means no run has worked lately.
func (h *telemetryHub) current(sm *gpuSampler) *pb.GpuSample {
	sm.smu.Lock()
	defer sm.smu.Unlock()
	if !sm.tried.IsZero() && time.Since(sm.tried) < h.interval {
		return sm.last
	}
	sm.tried = time.Now()
	smp, ok := h.sample(sm.g)
	if !ok {
		sm.last = nil // a stale sample is not passed off as the GPU's state
		return nil
	}
	now := time.Now()
	sm.last = &pb.GpuSample{MemoryUsedBytes: smp.MemoryUsedBytes, MemoryUtilization: smp.MemoryUtilization,
		Utilization: smp.Utilization, TemperatureC: smp.TemperatureC, SmClockMhz: smp.SMClockMHz,
		PowerMw: smp.PowerMW, TimeUnixMs: now.UnixMilli()}
	return sm.last
}

// nextRun is when current may run nvidia-smi for sm again.
func (h *telemetryHub) nextRun(sm *gpuSampler) time.Time {
	sm.smu.Lock()
	defer sm.smu.Unlock()
	return sm.tried.Add(h.interval)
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
	// Subscribe before sampling, so that run does not stop while this request
	// waits for nvidia-smi.
	key := gpuKey(sess.Device.GPU)
	h.mu.Lock()
	sm := h.byGPU[key]
	if sm == nil {
		sm = &gpuSampler{key: key, g: *sess.Device.GPU, subs: map[*clientConn]bool{}}
		h.byGPU[key] = sm
	}
	sm.subs[c] = true
	start := !sm.running
	sm.running = true
	h.mu.Unlock()
	if start {
		go h.run(c.srv, sm)
	}
	t := h.current(sm)
	// The allowance is checked again after sampling, right before the
	// reply: the Owner may have taken it away meanwhile.
	switch {
	case t == nil:
		h.unsubscribe(sm, c)
		c.sendErr(rid, pb.ErrorCode_ERROR_INTERNAL, "the Owner's nvidia-smi did not report this GPU's telemetry")
		return nil
	case !c.srv.following(c, sm):
		h.unsubscribe(sm, c)
		c.sendErr(rid, pb.ErrorCode_ERROR_PERMISSION_DENIED, c.srv.notAllowed(sess.Identity.Name, "gpu-info"))
		return nil
	}
	if err := c.send(&pb.Envelope{RequestId: rid, End: true, Body: &pb.Envelope_GpuSample{GpuSample: t}}); err != nil {
		h.unsubscribe(sm, c)
		return err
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

// run samples sm's GPU about once per telemetryInterval and sends each new
// sample to the connections that still follow it. It stops when none is left;
// the next request starts it again.
func (h *telemetryHub) run(s *Server, sm *gpuSampler) {
	var sent *pb.GpuSample
	for more := true; more; {
		time.Sleep(time.Until(h.nextRun(sm)))
		sent, more = h.round(s, sm, sent)
	}
}

// round is one round of run, after its wait: sample, then send to whoever
// follows. sent is the last sample sent; round returns the new one, and false
// when nobody follows and run is to stop.
func (h *telemetryHub) round(s *Server, sm *gpuSampler, sent *pb.GpuSample) (*pb.GpuSample, bool) {
	t := h.current(sm) // nil: the run failed; try again next interval
	// Who follows is decided after sampling, just before sending, so a
	// Guest whose allowance went while nvidia-smi ran gets nothing.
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
			h.unsubscribe(sm, c)
		}
	}
	if len(keep) == 0 {
		h.mu.Lock()
		defer h.mu.Unlock()
		sm.running = len(sm.subs) > 0 // one may have subscribed since the copy above
		return sent, sm.running
	}
	if t == nil || t == sent { // a request's run took this interval's sample, already sent
		return sent, true
	}
	ev := &pb.Event{Kind: pb.Event_KIND_GPU_TELEMETRY, TimeUnixMs: t.TimeUnixMs, GpuSample: t}
	for _, c := range keep {
		c.sendEvent(ev)
	}
	return t, true
}

func (h *telemetryHub) unsubscribe(sm *gpuSampler, c *clientConn) {
	h.mu.Lock()
	delete(sm.subs, c)
	h.mu.Unlock()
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
