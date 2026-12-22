// SPDX-License-Identifier: Apache-2.0

package server

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"sort"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/server/reflopd/internal/audit"
	"github.com/reflopai/reflop/server/reflopd/internal/auth"
	"github.com/reflopai/reflop/server/reflopd/internal/gpu"
	"github.com/reflopai/reflop/server/reflopd/internal/store"
	"github.com/reflopai/reflop/server/reflopd/internal/supervisor"
)

type route struct {
	gen    uint64
	rid    uint64
	kind   string
	start  time.Time
	nodes  int
	hash   []byte
	onDone func(*pb.Envelope)
	onLost func() // the worker ended before answering (onDone never runs)
}

// Session is one worker-backed unit of work (PLAN.md §6.1).
type Session struct {
	ID       [16]byte
	Identity auth.Identity
	Device   *DeviceSlot
	srv      *Server
	worker   *supervisor.Worker
	numerics *pb.Numerics
	opsGen   uint64 // Server.opsGen when its worker took the [ops] in force (workerInit)
	tookOps  bool   // workerInit gave its worker an operator set (not the probe)
	seed     uint64
	// The client predicts output layouts from the GPU's compute capability
	// (OpenSession.capability_metas, GH#237); passed to the worker.
	capabilityMetas bool
	created         time.Time
	quiet           bool // probe or self-test: worker stderr is not logged (see workerLog)

	mu             sync.Mutex
	conn           *clientConn
	detached       time.Time
	nextID         uint64
	routes         map[uint64]*route
	streams        map[[2]uint64]uint64 // (gen, client rid) → internal id, for upload streams
	held           []heldReq            // queued while the Owner has paused execution (held.go)
	heldBytes      int64
	releasing      bool // release is forwarding held requests; newer ones queue behind them
	heldFullLogged bool
	datasets       map[string]bool
	closed         bool
	lostWhy        string
	executes       uint64
	flops          uint64
	statsWait      []chan *pb.WorkerStats
	workerAllowed  []string   // the allowances the worker has (WorkerInit, then OwnerAllowed)
	workerQuota    [3]uint64  // the device-memory, FLOP and wall-clock quotas the worker has, likewise
	evicting       bool       // claimed by evictDetached: resume refuses it
	endWhy         string     // why the session ends when its worker exits on its own (the GPU watchdog)
	allowMu        sync.Mutex // serializes OwnerAllowed sends
	statsAsked     bool       // a StatsRequest is on its way to the worker or not yet answered
	lastStats      *pb.WorkerStats

	// Snapshots and checkpoints (snapshots.go).
	writing        *pendingWrite // at most one write in progress
	final          bool          // ended on purpose: no checkpoint survives it
	lastCheckpoint time.Time     // the last checkpoint saved, in RAM or on disk
	checkpointGen  uint64
	lastDisk       time.Time      // the last checkpoint that reached the disk
	diskGen        uint64         // its generation
	ram            *ramCheckpoint // the newest checkpoint, when kept in RAM (ADR-061)
	ramRefused     uint64         // the size of the last checkpoint that did not fit in RAM
	ramHold        bool           // being ended for a recovery (CloseSession.require_checkpoint, ADR-152): RAM pressure leaves its checkpoint
	stalled        bool           // the worker copies a checkpoint before serving requests
	// suspended: the worker's GPU memory is in host RAM (ADR-030), or, with
	// frozen, a CPU worker is frozen (ADR-061). Either way it runs nothing.
	suspended bool
	frozen    bool
	// allowUsed: the allowances this session has used (ADR-167), each
	// audited once.
	allowUsed map[string]bool
	// tuned: the session asked for settings that change how fast its worker
	// runs, so a native baseline it measures is its own only (baseline.go).
	tuned bool
}

func (s *Server) openSession(c *clientConn, req *pb.OpenSession) (*Session, error) {
	slot := s.slotForIdentity(req.Device, c.identity.GPUUUID)
	if slot == nil {
		if c.identity.GPUUUID != "" {
			if requested := s.slotFor(req.Device); req.Device != nil && requested != nil {
				return nil, statusf(pb.ErrorCode_ERROR_PERMISSION_DENIED, "this pairing does not grant access to that device")
			}
			return nil, statusf(pb.ErrorCode_ERROR_INVALID_GRAPH, "the paired GPU or requested device is unavailable")
		}
		return nil, statusf(pb.ErrorCode_ERROR_INVALID_GRAPH, "this server has no such device")
	}
	// The slot is reserved before the worker spawns, which takes seconds:
	// opens that arrive meanwhile count it (ADR-183). addSession turns the
	// reservation into the session under one lock; a failed open gives it
	// back.
	reserved := false
	defer func() {
		if reserved {
			s.unreserveSession(c.identity.ID)
		}
	}()
	if q := s.quota(c.identity.Name); q.MaxSessions > 0 {
		if !s.reserveSession(c.identity.ID, int(q.MaxSessions)) {
			return nil, statusf(pb.ErrorCode_ERROR_BUSY, "identity %q already has %d sessions (Owner quota)", c.identity.Name, q.MaxSessions)
		}
		reserved = true
	}
	if slot.GPU != nil && s.reclaimed.Load() {
		return nil, statusf(pb.ErrorCode_ERROR_PAUSED, "the Owner has taken the GPU back (pause --now, or their own GPU work); open the session after GPU sharing resumes")
	}
	if m := s.missingIsolation(); len(m) > 0 {
		return nil, statusf(pb.ErrorCode_ERROR_PERMISSION_DENIED, "the server cannot fully sandbox workers (this kernel lacks %s); the Owner must fix this or pass --accept-weak-isolation", strings.Join(m, " and "))
	}
	sess := &Session{Identity: *c.identity, Device: slot, srv: s, routes: map[uint64]*route{},
		streams: map[[2]uint64]uint64{}, datasets: map[string]bool{}, created: time.Now()}
	if _, err := rand.Read(sess.ID[:]); err != nil {
		return nil, err
	}
	sess.seed = req.Seed
	if !req.HasSeed {
		var b [8]byte
		rand.Read(b[:])
		sess.seed = uint64(b[0]) | uint64(b[1])<<8 | uint64(b[2])<<16 | uint64(b[3])<<24 | uint64(b[4])<<32 |
			uint64(b[5])<<40 | uint64(b[6])<<48 | uint64(b[7]&0x7f)<<56
	}
	sess.numerics = s.allowedNumerics(req.Numerics)
	sess.capabilityMetas = req.CapabilityMetas
	w, err := s.spawnWorker(context.Background(), sess)
	// A detached session belongs to a client that went away; its worker still
	// holds GPU memory until the session TTL. Reclaim those before refusing.
	for err != nil && isOOM(err) && slot.GPU != nil {
		victim := s.oldestDetached(slot)
		if victim == nil || !s.evictDetached(victim, slot, c.identity.ID, 0, "ended while detached: the GPU was needed for a new session") {
			break
		}
		s.logf("GPU full while starting a session for %q: ended detached session %s of %q", s.shown(c.identity.Name), victim.hex()[:8], s.shown(victim.Identity.Name))
		s.audit.Write(audit.Record{Identity: victim.Identity.Name, ID: victim.Identity.ID, Session: victim.hex(), Event: "session_evicted",
			Fields: map[string]any{"reason": "gpu_full", "for": c.identity.Name}})
		w, err = s.spawnWorker(context.Background(), sess)
	}
	if err != nil {
		s.logf("session for %q: %v", s.shown(c.identity.Name), err)
		if isOOM(err) {
			return nil, statusf(pb.ErrorCode_ERROR_OUT_OF_MEMORY, "the GPU has no free memory for a new session (other sessions or the Owner are using it): %v", firstLine(err.Error()))
		}
		return nil, statusf(pb.ErrorCode_ERROR_INTERNAL, "could not start a worker: %v", firstLine(err.Error()))
	}
	sess.worker = w
	sess.conn = c
	switch err := s.publishSession(sess, &reserved); {
	case errors.Is(err, errReclaimed):
		sess.closeFinal("the Owner took the GPU back while the session started")
		return nil, statusf(pb.ErrorCode_ERROR_PAUSED, "the Owner has taken the GPU back (pause --now, or their own GPU work); open the session after GPU sharing resumes")
	case errors.Is(err, errOpsChanged):
		sess.closeFinal("the operator settings changed while the session started")
		return nil, statusf(pb.ErrorCode_ERROR_BUSY, "the Owner changed the server's operator settings while the session started; open it again")
	case err != nil:
		sess.closeFinal("identity revoked")
		return nil, statusf(pb.ErrorCode_ERROR_UNAUTHENTICATED, revokedMessage)
	}
	// A reload between workerInit and now changed nothing in this worker:
	// send it what is in force (only if it differs), before the client can
	// send it anything.
	sess.pushAllowed()
	go sess.readWorker()
	go func() {
		<-w.Done()
		sess.lost(w.ExitReason())
	}()
	s.usage.SessionOpen(sess.Identity.ID, sess.Identity.Name)
	s.audit.Write(audit.Record{Identity: sess.Identity.Name, ID: sess.Identity.ID, Session: sess.hex(), Event: "session_open",
		Fields: map[string]any{"device": slot.Name, "sandbox": w.Ready.GetSandbox(), "landlock_abi": w.Report.LandlockABI}})
	return sess, nil
}

func (s *Session) hex() string { return hex.EncodeToString(s.ID[:]) }

func isOOM(err error) bool {
	return strings.Contains(strings.ToLower(err.Error()), "out of memory")
}

// freeableOOM reports whether e is a GPU allocation that failed while the
// worker ran, the only kind of OOM that ending a detached session can help.
// An OOM from validation (STAGE_V*, e.g. a graph larger than the whole
// device) allocated nothing: evicting for it would let any Guest end other
// Guests' detached sessions at no cost. Unknown stages do not evict.
func freeableOOM(e *pb.Error) bool {
	if e.GetCode() != pb.ErrorCode_ERROR_OUT_OF_MEMORY {
		return false
	}
	switch e.GetStage() {
	case pb.ValidationStage_STAGE_NONE, // torch.OutOfMemoryError outside a graph (uploads)
		pb.ValidationStage_STAGE_E1_BINDINGS,
		pb.ValidationStage_STAGE_E2_RUNTIME,
		pb.ValidationStage_STAGE_E3_EXECUTE:
		return true
	}
	return false
}

// evictionVictim returns the detached session to end so that the request
// that failed with e may succeed on retry, or nil.
func (s *Session) evictionVictim(e *pb.Error) *Session {
	if s.Device.GPU == nil || !freeableOOM(e) {
		return nil
	}
	if victim := s.srv.oldestDetached(s.Device); victim != s {
		return victim
	}
	return nil
}

// oldestDetached returns the session on slot that has been detached longest.
// deviceMemory reads a GPU's memory use in MiB (a variable for tests).
var deviceMemory = gpu.MemoryUse

const (
	// evictHeadroom: a failed allocation ends another Guest's detached
	// session only when the GPU has no more than this free beyond what it
	// asked for. More free means the session's own limits refused it.
	evictHeadroom = 256 << 20
	// evictEvery: at most one eviction for one Guest's failures per this.
	evictEvery = 30 * time.Second
)

// mayEvict reports whether a failed allocation of need bytes by identity
// id on slot may end another Guest's detached session (ADR-022, ADR-183):
// only when reflopd itself measures the GPU as nearly full (a session's
// own memory fraction or quota makes allocations fail on an empty GPU, and
// a worker's own report is not trusted for this), and at most once per
// evictEvery for that identity.
func (s *Server) mayEvict(slot *DeviceSlot, id string, need uint64) bool {
	if slot.GPU == nil {
		return false
	}
	s.mu.Lock()
	last, seen := s.lastEviction[id]
	s.mu.Unlock()
	if seen && time.Since(last) < evictEvery {
		return false // checked again below, after the reading
	}
	used, total, ok := deviceMemory(*slot.GPU)
	if !ok {
		return false
	}
	free := uint64(0)
	if total > used {
		free = (total - used) << 20
	}
	if free > need+evictHeadroom {
		return false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if last, seen := s.lastEviction[id]; seen && time.Since(last) < evictEvery {
		return false // another failure of this Guest's evicted meanwhile
	}
	if s.lastEviction == nil {
		s.lastEviction = map[string]time.Time{}
	}
	s.lastEviction[id] = time.Now()
	return true
}

// evictDetached ends victim, a detached session, for need bytes that a
// session of identity id failed to get on slot, if mayEvict agrees. The
// victim is claimed while still detached before the GPU is measured, so a
// client cannot resume it meanwhile and lose it; the claim goes if nothing
// is ended (ADR-183).
func (s *Server) evictDetached(victim *Session, slot *DeviceSlot, id string, need uint64, why string) bool {
	victim.mu.Lock()
	ok := victim.conn == nil && !victim.closed && !victim.detached.IsZero() && !victim.evicting
	if ok {
		victim.evicting = true // another attempt's claim is never touched
	}
	victim.mu.Unlock()
	if !ok {
		return false
	}
	if !s.mayEvict(slot, id, need) {
		victim.mu.Lock()
		victim.evicting = false
		victim.mu.Unlock()
		return false
	}
	victim.close(why)
	return true
}

func (s *Server) oldestDetached(slot *DeviceSlot) *Session {
	var best *Session
	var since time.Time
	for _, sess := range s.allSessions() {
		if sess.Device != slot {
			continue
		}
		sess.mu.Lock()
		// A suspended session holds no GPU memory: ending it frees nothing.
		d, ok := sess.detached, sess.conn == nil && !sess.closed && !sess.suspended && !sess.detached.IsZero() && !sess.evicting
		sess.mu.Unlock()
		if ok && (best == nil || d.Before(since)) {
			best, since = sess, d
		}
	}
	return best
}

func (s *Server) resume(c *clientConn, id []byte) (*Session, error) {
	if len(id) != 16 {
		return nil, errors.New("bad session id")
	}
	s.mu.Lock()
	sess := s.sessions[hex.EncodeToString(id)]
	s.mu.Unlock()
	if sess == nil || sess.Identity.ID != c.identity.ID || !sess.Device.allowed(c.identity.GPUUUID) {
		return nil, errors.New("no such session (it may have expired)")
	}
	sess.mu.Lock()
	defer sess.mu.Unlock()
	if sess.closed {
		return nil, errors.New("session ended: " + sess.lostWhy)
	}
	if sess.conn != nil {
		return nil, errors.New("session is attached to another connection")
	}
	// An eviction is deciding on this session (it measures the GPU, which
	// can take seconds): wait for the outcome rather than refuse a resume
	// the client would not retry.
	for deadline := time.Now().Add(20 * time.Second); sess.evicting && time.Now().Before(deadline); {
		sess.mu.Unlock()
		time.Sleep(20 * time.Millisecond)
		sess.mu.Lock()
	}
	switch {
	case sess.closed:
		return nil, errors.New("session ended: " + sess.lostWhy)
	case sess.evicting:
		return nil, errors.New("session is being ended to free GPU memory for another session")
	case sess.conn != nil:
		return nil, errors.New("session is attached to another connection")
	}
	sess.conn = c
	sess.detached = time.Time{}
	return sess, nil
}

// detach leaves the session to wait for its client to come back. Uploads the
// connection had not finished can never finish (a new connection uses new
// request ids): forget them, and tell the worker to free their buffers.
func (s *Session) detach(c *clientConn) {
	s.mu.Lock()
	if s.conn != c {
		s.mu.Unlock()
		return
	}
	s.conn = nil
	s.detached = time.Now()
	s.dropHeldOfLocked(c)
	var abort []uint64
	for key, id := range s.streams {
		if key[0] == c.gen {
			delete(s.streams, key)
			delete(s.routes, id)
			abort = append(abort, id)
		}
	}
	s.mu.Unlock()
	if len(abort) > 0 && s.worker != nil {
		// Not under s.mu, and not on the connection's goroutine: Send
		// waits while the worker is busy.
		go s.worker.Send(&pb.WorkerEnvelope{Body: &pb.WorkerEnvelope_UploadAbort{UploadAbort: &pb.UploadAbort{RequestIds: abort}}})
	}
}

// forward sends a client request to the worker with a session-internal id.
func (s *Session) forward(c *clientConn, env *pb.Envelope) error {
	return s.forwardRequest(c, envRequest(env))
}

func (s *Session) forwardRequest(c *clientConn, r *request) error {
	s.mu.Lock()
	if s.closed {
		why := s.lostWhy
		s.mu.Unlock()
		c.sendErr(r.rid, pb.ErrorCode_ERROR_SESSION_LOST, "session lost: "+why)
		return nil
	}
	isUpload := r.kind == numUpload
	// Hold while paused (uploads go on), and keep order behind held requests.
	// The memory tags of an execute or upload, and the pool creates they
	// name (ADR-169), are never held or refused: the worker keys tags to the
	// request they name, which may be held, an upload goes on while paused,
	// and a create allocates nothing. Only when they release no pool.
	if r.env != nil && bypassesHold(r.env) {
		s.mu.Unlock()
		return s.dispatchRequest(c, r)
	}
	// Uploads go on during a plain pause, but not while the Owner has taken
	// the GPU's memory back: they would allocate it again (ADR-183).
	gpuBack := s.Device != nil && s.Device.GPU != nil && s.srv.reclaimed.Load()
	if (s.srv.paused.Load() && (!isUpload || gpuBack)) || len(s.held) > 0 || s.releasing {
		reject := s.holdLocked(r, c)
		s.mu.Unlock()
		if reject != "" {
			c.sendErr(r.rid, pb.ErrorCode_ERROR_PAUSED, reject)
		}
		return nil
	}
	s.mu.Unlock()
	return s.dispatchRequest(c, r)
}

func bypassesHold(env *pb.Envelope) bool {
	m := env.GetSessionRuntime()
	switch m.GetOp() {
	case pb.SessionRuntime_OP_TAG_NEXT_EXECUTE, pb.SessionRuntime_OP_TAG_NEXT_UPLOAD,
		pb.SessionRuntime_OP_CREATE_MEM_POOL:
		// A release of pools, green contexts or generators must wait its
		// turn: work queued before it may still use them (ADR-169..171).
		return len(m.GetReleasedPools()) == 0 && len(m.GetReleasedGreenContexts()) == 0 &&
			len(m.GetReleasedGenerators()) == 0
	}
	return false
}

func (s *Session) dispatch(c *clientConn, env *pb.Envelope) error {
	return s.dispatchRequest(c, envRequest(env))
}

func (s *Session) dispatchRequest(c *clientConn, req *request) error {
	s.mu.Lock()
	gone := s.conn != c
	s.mu.Unlock()
	if gone {
		// A held request whose connection went away while release
		// forwarded the queue (see detach).
		return nil
	}
	if req.body != nil && !req.scanned {
		if err := req.scan(); err != nil { // a held copy of bytes already walked once
			c.sendErr(req.rid, pb.ErrorCode_ERROR_PROTOCOL, "malformed request")
			return nil
		}
	}
	rt := &route{gen: c.gen, rid: req.rid, start: time.Now(), kind: "other"}
	var registered *graphCounts
	switch req.kind {
	case numExecute:
		if err := s.ensureDatasets(req.datasets); err != nil {
			var se *statusError
			if errors.As(err, &se) {
				c.sendErr(req.rid, se.code, se.msg)
				return nil
			}
			c.sendErr(req.rid, pb.ErrorCode_ERROR_DATASET, err.Error())
			return nil
		}
		rt.kind, rt.hash = "execute", bytes.Clone(req.hash)
	case numRegister:
		rt.kind, rt.nodes, registered = "register", req.graph.nodes, req.graph
	case numUpload:
		rt.kind = "upload"
	}
	if req.env != nil {
		switch b := req.env.Body.(type) {
		case *pb.Envelope_Snapshot:
			return s.snapshot(c, req.env, b.Snapshot)
		case *pb.Envelope_Restore:
			return s.restore(c, req.env, b.Restore)
		case *pb.Envelope_Checkpoint:
			return s.checkpoint(c, req.env, b.Checkpoint)
		case *pb.Envelope_RecoverSession:
			return s.recoverSession(c, req.env, b.RecoverSession)
		case *pb.Envelope_NativeBaseline:
			return s.nativeBaseline(c, req.env, b.NativeBaseline)
		case *pb.Envelope_SessionRuntime:
			if a := runtimeAllowance(b.SessionRuntime); a != "" && !s.allow(c, req.rid, a) {
				return nil
			}
			if !keepsSpeed(b.SessionRuntime.GetOp()) {
				s.mu.Lock()
				s.tuned = true
				s.mu.Unlock()
			}
		}
	}
	final := req.kind == numUpload && req.final
	s.mu.Lock()
	if s.conn != c {
		s.mu.Unlock()
		return nil
	}
	key := [2]uint64{c.gen, req.rid}
	id, streaming := s.streams[key]
	if !streaming {
		s.nextID++
		id = s.nextID
		if req.kind == numUpload && !final {
			s.streams[key] = id
		}
		s.routes[id] = rt
	} else if final {
		delete(s.streams, key)
	}
	s.mu.Unlock()
	var err error
	if req.env != nil {
		fwd := &pb.Envelope{RequestId: id, End: req.end, Body: req.env.Body}
		err = s.worker.Send(&pb.WorkerEnvelope{Body: &pb.WorkerEnvelope_Client{Client: fwd}})
	} else {
		err = s.worker.SendEncoded(req.workerFrame(id))
	}
	if err != nil {
		c.sendErr(req.rid, pb.ErrorCode_ERROR_SESSION_LOST, "worker is gone")
	} else if registered != nil {
		s.auditRegister(registered)
	}
	return nil
}

func (s *Session) auditRegister(g *graphCounts) {
	type kv struct {
		Op    uint32 `json:"op"`
		Count int    `json:"n"`
	}
	var top []kv
	for k, v := range g.ops {
		top = append(top, kv{k, v})
	}
	sort.Slice(top, func(i, j int) bool { return top[i].Count > top[j].Count })
	if len(top) > 20 {
		top = top[:20]
	}
	s.srv.audit.Write(audit.Record{Identity: s.Identity.Name, ID: s.Identity.ID, Session: s.hex(), Event: "register",
		Fields: map[string]any{"nodes": g.nodes, "inputs": g.inputs, "ops": top}})
}

// readWorker routes worker responses back to the attached connection.
func (s *Session) readWorker() {
	for {
		env, err := s.worker.Recv()
		if err != nil {
			return
		}
		switch b := env.Body.(type) {
		case *pb.WorkerEnvelope_Client:
			s.deliver(b.Client)
		case *pb.WorkerEnvelope_SnapshotCut:
			s.onCut(b.SnapshotCut)
		case *pb.WorkerEnvelope_Stats:
			s.mu.Lock()
			s.lastStats = b.Stats
			s.statsAsked = false
			waiters := s.statsWait
			s.statsWait = nil
			s.mu.Unlock()
			for _, ch := range waiters {
				ch <- b.Stats
			}
		case *pb.WorkerEnvelope_Fatal:
			s.onFatal(b.Fatal)
		}
	}
}

// onFatal handles a worker's last message before it exits.
func (s *Session) onFatal(e *pb.Error) {
	if e.Code == pb.ErrorCode_ERROR_TIMEOUT {
		// The worker's GPU watchdog: an execute ran on the GPU past the
		// Owner's execute_wall_ms (ADR-184). As the watchdog does. The
		// worker exits now, with a status its ExitReason names, so the
		// session ends with this reason whichever path ends it first.
		// lost writes the watchdog record for this reason, once.
		why := supervisor.GPUTimeoutReason
		s.mu.Lock()
		s.endWhy = why
		s.mu.Unlock()
		go s.close(why)
		return
	}
	// The worker cuts its message to 2000 characters; a worker that does
	// not is not believed further (ADR-187).
	msg := trunc(e.Message, 2000)
	s.srv.logf("session %s worker fatal: %s", s.hex()[:8], msg)
	s.srv.audit.Write(audit.Record{Identity: s.Identity.Name, ID: s.Identity.ID, Session: s.hex(),
		Event: "worker_fatal", Fields: map[string]any{"message": msg, "bug": true}})
}

func (s *Session) deliver(env *pb.Envelope) {
	s.mu.Lock()
	r := s.routes[env.RequestId]
	if r == nil {
		s.mu.Unlock()
		return
	}
	if env.End {
		delete(s.routes, env.RequestId)
		if r.kind == "upload" {
			// An upload the worker ended early (a bad chunk) leaves no
			// stream behind: the client's next request with this id is new.
			key := [2]uint64{r.gen, r.rid}
			if s.streams[key] == env.RequestId {
				delete(s.streams, key)
			}
		}
	}
	conn := s.conn
	if r.kind == "execute" && env.End {
		s.executes++
		if er := env.GetExecuteResult(); er != nil {
			s.flops += er.Flops
		}
	}
	s.mu.Unlock()
	s.redactDeviceFree(env)
	if r.onDone != nil && env.End {
		r.onDone(env)
		return
	}
	if e := env.GetError(); e != nil {
		if victim := s.evictionVictim(e); victim != nil {
			// The GPU reading (nvidia-smi) can take seconds: not on the
			// goroutine that reads this worker's responses.
			need := e.GetOom().GetSize()
			go func() {
				if s.srv.evictDetached(victim, s.Device, s.Identity.ID, need, "ended while detached: the GPU was needed by another session") {
					s.srv.logf("GPU out of memory in session %s of %q: ended detached session %s of %q", s.hex()[:8], s.srv.shown(s.Identity.Name), victim.hex()[:8], s.srv.shown(victim.Identity.Name))
					s.srv.audit.Write(audit.Record{Identity: victim.Identity.Name, ID: victim.Identity.ID, Session: victim.hex(), Event: "session_evicted",
						Fields: map[string]any{"reason": "gpu_full", "for": s.Identity.Name}})
				}
			}()
			e.Message += " (a disconnected session may be holding GPU memory; reflopd ends it if the GPU is full, and retrying may then succeed)"
		}
		s.srv.audit.Write(audit.Record{Identity: s.Identity.Name, ID: s.Identity.ID, Session: s.hex(), Event: "request_failed",
			Fields: map[string]any{"kind": r.kind, "code": e.Code.String(), "stage": e.Stage.String(), "message": trunc(e.Message, 300)}})
	} else if er := env.GetExecuteResult(); er != nil && env.End {
		s.srv.usage.Execute(s.Identity.ID, s.Identity.Name, s.Device.Name, er.DurationUs, er.Flops, er.PeakMemoryBytes)
		s.srv.audit.Write(audit.Record{Identity: s.Identity.Name, ID: s.Identity.ID, Session: s.hex(), Event: "execute",
			Fields: map[string]any{"us": er.DurationUs, "flops": er.Flops, "peak": er.PeakMemoryBytes}})
	}
	if conn == nil || conn.gen != r.gen {
		return // detached: the response is dropped
	}
	out := &pb.Envelope{RequestId: r.rid, End: env.End, Body: env.Body}
	if err := conn.send(out); err != nil {
		conn.close()
	}
}

// trunc cuts s to at most n bytes, at a UTF-8 character boundary.
func trunc(s string, n int) string {
	if len(s) <= n {
		return s
	}
	for n > 0 && !utf8.RuneStart(s[n]) {
		n--
	}
	return s[:n]
}

func (s *Session) lost(why string) {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return
	}
	s.closed = true
	if s.endWhy != "" {
		why = s.endWhy
	}
	s.lostWhy = why
	if why == supervisor.GPUTimeoutReason {
		// The worker's GPU watchdog ended it (ADR-184), whether reflopd saw
		// its fatal frame or its exit first: one watchdog record.
		defer s.srv.audit.Write(audit.Record{Identity: s.Identity.Name, ID: s.Identity.ID, Session: s.hex(),
			Event: "watchdog", Fields: map[string]any{"limit_ms": s.srv.quota(s.Identity.Name).ExecuteWallMS, "gpu": true}})
	}
	conn := s.conn
	routes := s.routes
	s.routes = map[uint64]*route{}
	held := s.dropHeldLocked()
	pw := s.writing
	rc, final := s.ram, s.final
	s.ram = nil
	s.mu.Unlock()
	if pw != nil {
		s.clearWrite(pw)
	}
	s.srv.removeSession(s)
	// The worker has exited: its scratch goes before the newest checkpoint
	// is written, so the space it frees is there for it, and before any
	// client is told, so a slow one cannot hold it up.
	scratch := s.srv.layout.SessionScratch(s.hex())
	// The newest checkpoint may be in RAM only (ADR-061): write it to disk
	// for RecoverSession, unless the session was ended on purpose. The write
	// is registered before the scratch removal it waits for, so a
	// RecoverSession meanwhile waits for it.
	if rc != nil && !final {
		s.persistAfter(rc, "worker ended: "+trunc(why, 100), true, func() { removeScratch(scratch) })
	} else {
		if rc != nil {
			s.srv.releaseRAM(rc)
		}
		removeScratch(scratch)
	}
	for _, r := range routes {
		if r.onLost != nil {
			r.onLost()
		}
	}
	if conn != nil {
		conn.sessionLost(s) // first: the sends below can wait on a slow reader
		for _, r := range routes {
			if r.gen == conn.gen {
				conn.sendErr(r.rid, pb.ErrorCode_ERROR_SESSION_LOST, "session lost: "+why)
			}
		}
	}
	// Requests held during a pause never reached the worker: answer them too.
	for _, h := range held {
		h.conn.sendErr(h.req.rid, pb.ErrorCode_ERROR_SESSION_LOST, "session lost: "+why)
	}
	s.srv.usage.SessionEnd(s.Identity.ID, s.Identity.Name, time.Since(s.created))
	s.srv.audit.Write(audit.Record{Identity: s.Identity.Name, ID: s.Identity.ID, Session: s.hex(), Event: "session_end",
		Fields: map[string]any{"reason": why, "executes": s.executes, "flops": s.flops}})
}

// close ends the session; its last checkpoint stays for RecoverSession
// (a crash, the watchdog, a rail, eviction, TTL, pause --now). Use
// closeFinal for an end on purpose.
func (s *Session) close(why string) {
	if s.worker != nil { // nil only in tests
		s.worker.Kill(why)
		<-s.worker.Done()
	}
	s.lost(why)
}

func (s *Session) isClosed() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.closed
}

// stats asks the worker for live statistics. It never waits longer than
// timeout: a worker that does not read its socket (a long kernel, a full
// buffer) must not hang `reflopd top`. At most one request is in flight;
// until the worker answers it, callers get the last statistics.
func (s *Session) stats(timeout time.Duration) *pb.WorkerStats {
	ch := make(chan *pb.WorkerStats, 1)
	s.mu.Lock()
	s.statsWait = append(s.statsWait, ch)
	send := !s.statsAsked
	s.statsAsked = true
	s.mu.Unlock()
	if send {
		go func() {
			if err := s.worker.Send(&pb.WorkerEnvelope{Body: &pb.WorkerEnvelope_StatsRequest{StatsRequest: &pb.StatsRequest{}}}); err != nil {
				s.mu.Lock()
				s.statsAsked = false
				s.mu.Unlock()
			}
		}()
	}
	select {
	case st := <-ch:
		return st
	case <-time.After(timeout):
		s.mu.Lock()
		defer s.mu.Unlock()
		for i, w := range s.statsWait {
			if w == ch {
				s.statsWait = append(s.statsWait[:i], s.statsWait[i+1:]...)
				break
			}
		}
		return s.lastStats
	}
}

// ---------------------------------------------------------------- datasets

// ensureDatasets opens, for the worker, each dataset an execute binds that
// the session has not opened yet. ids are the bindings' dataset ids.
func (s *Session) ensureDatasets(ids [][]byte) error {
	for _, dsID := range ids {
		key := hex.EncodeToString(dsID)
		s.mu.Lock()
		open := s.datasets[key]
		s.mu.Unlock()
		if open {
			continue
		}
		rec, err := s.srv.store.Get(s.Identity.ID, dsID)
		if err != nil {
			return statusf(pb.ErrorCode_ERROR_UNKNOWN_DATASET, "unknown dataset")
		}
		files, err := s.srv.store.OpenShards(s.Identity.ID, rec)
		if err != nil {
			return err
		}
		msg := &pb.DatasetOpen{DatasetId: dsID}
		for _, t := range rec.Manifest.Tensors {
			msg.Tensors = append(msg.Tensors, &pb.DatasetTensor{Name: t.Name,
				Meta: &pb.TensorMeta{Dtype: store.ManifestDTypeToPB[t.DType], Shape: t.Shape}})
		}
		for i, sh := range rec.Manifest.Shards {
			msg.Shards = append(msg.Shards, &pb.DatasetShard{Index: uint32(i), NumSamples: sh.NumSamples})
		}
		fds := make([]int, len(files))
		for i, f := range files {
			fds[i] = int(f.Fd())
		}
		err = s.worker.SendFDs(dsID, fds)
		for _, f := range files {
			f.Close()
		}
		if err != nil {
			return err
		}
		if err := s.worker.Send(&pb.WorkerEnvelope{Body: &pb.WorkerEnvelope_DatasetOpen{DatasetOpen: msg}}); err != nil {
			return err
		}
		s.mu.Lock()
		s.datasets[key] = true
		s.mu.Unlock()
	}
	return nil
}

// dataQueue is how many dataset requests a connection holds behind the one
// being stored (GH#206). The read loop hands them to dataLoop, so reading,
// decrypting and decoding the next chunk overlap hashing and writing this
// one. A chunk longer than the store's chunk size is refused before it is
// queued, so a connection holds at most dataQueue+1 chunks plus the frame
// being read.
const dataQueue = 2

// queueData passes a dataset request to the connection's dataLoop, starting
// it on the first one. All of a connection's dataset requests go through
// that one goroutine, in the order they arrived. When the queue is full the
// read loop waits, and TCP slows the Guest down.
func (c *clientConn) queueData(env *pb.Envelope) error {
	if b, ok := env.Body.(*pb.Envelope_PackChunk); ok && int64(len(b.PackChunk.Data)) > c.srv.store.Chunk {
		c.dataFailed(env.RequestId, fmt.Errorf("chunk has the wrong length"), pb.ErrorCode_ERROR_DATASET)
		return nil
	}
	if c.data == nil {
		c.data = make(chan *pb.Envelope, dataQueue)
		go c.dataLoop(c.data)
	}
	select {
	case c.data <- env:
	case <-c.done:
	}
	return nil
}

// dataLoop serves one connection's dataset requests until it closes.
// Requests still queued when it closes are dropped; `reflop data push`
// resumes from the chunks the store has.
func (c *clientConn) dataLoop(q <-chan *pb.Envelope) {
	for {
		select {
		case <-c.done:
			return
		case env := <-q:
			select {
			case <-c.done:
				return
			default:
			}
			// clientConn.loop checked this when it read the frame; check
			// again, since the request may have waited in the queue.
			if !c.srv.ids.IsActive(c.identity.ID) {
				c.sendErr(env.RequestId, pb.ErrorCode_ERROR_UNAUTHENTICATED, revokedMessage)
				c.abort()
				return
			}
			if err := c.dataRequest(env); err != nil {
				c.srv.logf("%s: %v", c.srv.shown(c.identity.Name), err)
				c.abort()
				return
			}
		}
	}
}

func (c *clientConn) dataFailed(rid uint64, err error, code pb.ErrorCode) {
	var se *store.Error
	if errors.As(err, &se) {
		c.sendErr(rid, se.Code, se.Msg)
	} else {
		c.sendErr(rid, code, err.Error())
	}
	c.srv.audit.Write(audit.Record{Identity: c.identity.Name, ID: c.identity.ID, Event: "data_failed",
		Fields: map[string]any{"error": trunc(err.Error(), 500)}})
}

func (c *clientConn) dataRequest(env *pb.Envelope) error {
	st := c.srv.store
	id := c.identity.ID
	rid := env.RequestId
	fail := func(err error) error {
		c.dataFailed(rid, err, pb.ErrorCode_ERROR_INTERNAL)
		return nil
	}
	switch b := env.Body.(type) {
	case *pb.Envelope_PackBegin:
		res, err := st.Begin(id, b.PackBegin, int(c.srv.cfg().Limits.MaxManifestBytes))
		if err != nil {
			return fail(err)
		}
		return c.send(&pb.Envelope{RequestId: rid, End: true, Body: &pb.Envelope_PackStatus{PackStatus: res}})
	case *pb.Envelope_PackChunk:
		// The upload quota was applied when the frame was read (clientConn.loop),
		// and queueData refused a chunk longer than the store's chunk size.
		if err := st.PutChunk(id, b.PackChunk); err != nil {
			return fail(err)
		}
		return c.send(&pb.Envelope{RequestId: rid, End: true, Body: &pb.Envelope_Freed{Freed: &pb.Freed{}}})
	case *pb.Envelope_PackCommit:
		info, err := st.Commit(id, b.PackCommit.PackId)
		if err != nil {
			return fail(err)
		}
		c.srv.audit.Write(audit.Record{Identity: c.identity.Name, ID: id, Event: "dataset_added",
			Fields: map[string]any{"name": info.Name, "bytes": info.Bytes, "samples": info.NumSamples}})
		return c.send(&pb.Envelope{RequestId: rid, End: true, Body: &pb.Envelope_DatasetInfo{DatasetInfo: info}})
	case *pb.Envelope_ListDatasets:
		out := &pb.DatasetList{}
		for _, r := range st.List(id) {
			out.Datasets = append(out.Datasets, r.Info())
		}
		return c.send(&pb.Envelope{RequestId: rid, End: true, Body: &pb.Envelope_DatasetList{DatasetList: out}})
	case *pb.Envelope_DeleteDataset:
		if err := st.Delete(id, b.DeleteDataset.DatasetId); err != nil {
			return fail(err)
		}
		return c.send(&pb.Envelope{RequestId: rid, End: true, Body: &pb.Envelope_DatasetDeleted{DatasetDeleted: &pb.DatasetDeleted{}}})
	}
	return fmt.Errorf("unexpected data request")
}
