// SPDX-License-Identifier: Apache-2.0

// Package server is reflopd's daemon: listeners, authentication, sessions,
// workers, rails, Owner controls and audit (PLAN.md §9).
package server

import (
	"context"
	"crypto/tls"
	"errors"
	"fmt"
	"io"
	"log"
	"maps"
	"net"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"google.golang.org/protobuf/proto"

	"github.com/reflopai/reflop/pkg/opset"
	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/server/reflopd/internal/audit"
	"github.com/reflopai/reflop/server/reflopd/internal/auth"
	"github.com/reflopai/reflop/server/reflopd/internal/buildinfo"
	"github.com/reflopai/reflop/server/reflopd/internal/cgroup"
	"github.com/reflopai/reflop/server/reflopd/internal/config"
	"github.com/reflopai/reflop/server/reflopd/internal/gpu"
	"github.com/reflopai/reflop/server/reflopd/internal/paths"
	"github.com/reflopai/reflop/server/reflopd/internal/rails"
	"github.com/reflopai/reflop/server/reflopd/internal/runtime"
	"github.com/reflopai/reflop/server/reflopd/internal/sandbox"
	"github.com/reflopai/reflop/server/reflopd/internal/store"
	"github.com/reflopai/reflop/server/reflopd/internal/supervisor"
	"github.com/reflopai/reflop/server/reflopd/internal/usage"
)

// DeviceSlot is one device this server exposes.
type DeviceSlot struct {
	PB      *pb.Device
	Name    string
	GPU     *gpu.GPU // nil for CPU
	Nodes   []string
	Info    *pb.DeviceInfo
	Enabled []uint32
	Caps    []string
	Runtime *pb.RuntimeInfo
	opened  atomic.Uint64 // sessions ever added on it (baseline.go)
}

// Options configure a Server.
type Options struct {
	Layout              paths.Layout
	AcceptWeakIsolation bool
	Log                 *log.Logger
	Listen              []string // overrides config
	GPUs                []string // physical indexes or UUIDs, overrides config
	RuntimeVariant      string
	SkipProbe           bool // tests: do not spawn probe workers
	// SkipLeftoverCleanup leaves unfinished snapshot writes alone: a
	// self-test may run beside a daemon that is writing one.
	SkipLeftoverCleanup bool
}

// Server is the reflopd daemon.
type Server struct {
	layout    paths.Layout
	opts      Options
	cfgMu     sync.RWMutex
	config    config.Config
	key       *auth.ServerKey
	ids       *auth.Store
	audit     *audit.Log
	usage     *usage.Ledger
	baselines *baselineCache // native baselines for `reflop test` (baseline.go)
	store     *store.Store
	runtime   runtime.Installed
	workerDir string
	gpuInfo   gpu.Info
	gpuIndex  map[string]int // stable GPU UUID → physical index, for showing names
	cg        *cgroup.Manager
	userNS    bool
	slots     atomic.Pointer[[]*DeviceSlot] // probed slots only; replaced, never modified
	logger    *log.Logger

	// GPUs whose startup probe failed because their memory was full. They
	// are not served (an unprobed slot has no operator table to filter)
	// until retryPending probes them.
	pendingMu sync.Mutex
	allSlots  []*DeviceSlot // every slot, in order
	pending   map[*DeviceSlot]bool
	probing   atomic.Bool
	lastRetry time.Time

	mu           sync.Mutex
	sessions     map[string]*Session
	conns        map[*clientConn]bool
	nconns       int                     // accepted and not yet closed, authenticated or not
	preauth      map[string]int          // unauthenticated connections per source (sourceKey)
	npreauth     int                     // unauthenticated connections from all sources
	handshaking  map[*admission]struct{} // unauthenticated admissions, to evict the oldest
	admitted     uint64                  // admissions so far, for their order
	evicting     int                     // evicted connections whose handlers have not exited
	lastEviction map[string]time.Time    // identity ID -> its last eviction of a detached session
	opening      map[string]int          // identity ID -> sessions starting (max_sessions reservations)
	reclaimed    atomic.Bool             // pause --now or auto-yield suspended GPU work: until resume, no new GPU session, uploads held
	opsGen       atomic.Uint64           // bumped by a reload that changes [ops]: a worker started before it is not published
	starting     map[int]bool            // pids of workers still starting, ours for auto-yield
	endingFinal  map[string]bool         // sessions closeFinal is ending: no RecoverSession until their checkpoint is gone
	identConns   map[string]int          // authenticated connections per identity ID
	fails        failLimiter
	paused       atomic.Bool
	heldBytes    atomic.Int64 // requests held during a pause, all sessions (held.go)
	ramErrLogged atomic.Bool
	yielding     atomic.Bool
	events       *broadcaster
	telemetry    *telemetryHub // GPU telemetry for Guests allowed gpu-info (allow.go)
	throttles    map[string]*bucket

	// The disk rail (monitor.go): a statfs error was logged; a scratch walk
	// is running.
	diskErrLogged atomic.Bool
	diskWalk      atomic.Bool

	// Pause and resume ordering (control.go). pauseMu orders the decisions
	// and the writes of paused; suspendMu serializes the slow work that
	// carries them out (suspending and resuming workers).
	pauseMu    sync.Mutex
	decision   uint64 // the newest pause or resume decision
	lastPause  uint64
	lastResume uint64
	suspendMu  sync.Mutex

	// Disk bytes reserved by snapshot and checkpoint writes in progress.
	diskMu       sync.Mutex
	diskReserved uint64
	idReserved   map[string]uint64
	// writeBudgets limit each identity's snapshot and checkpoint disk
	// writes (snapshots.go, ADR-188); under diskMu.
	writeBudgets map[string]*writeBudget

	// RAM checkpoints (ramckpt.go): bytes held by complete ones and
	// reserved by writes in progress; sessions whose RAM checkpoint is
	// being written to disk.
	ramMu       sync.Mutex
	ramHeld     uint64
	ramReserved uint64
	persisting  map[string]chan struct{}
	persistWG   sync.WaitGroup

	listeners []net.Listener
	started   time.Time
}

// New prepares a server (no listening yet).
func New(opts Options) (*Server, error) {
	l := opts.Layout
	if err := l.Ensure(); err != nil {
		return nil, err
	}
	cfg, err := config.Load(l.ConfigFile(), filepath.Join(l.State, "settings.json"))
	if err != nil {
		return nil, err
	}
	if opts.AcceptWeakIsolation {
		cfg.Sandbox.AcceptWeakIsolation = true
	}
	key, err := auth.LoadOrCreateServerKey(l.ServerKey(), l.ServerCert())
	if err != nil {
		return nil, err
	}
	ids, err := auth.Open(l.Identities())
	if err != nil {
		return nil, err
	}
	al, err := audit.Open(l.Audit(), cfg.Audit.RetentionDays)
	if err != nil {
		return nil, err
	}

	ul, err := usage.Open(filepath.Join(l.State, "usage.json"), l.Audit(), ids.All)
	if err != nil {
		return nil, err
	}
	logger := opts.Log
	if logger == nil {
		logger = log.New(os.Stderr, "reflopd: ", log.LstdFlags)
	}
	ul.RecoveredRetentionDays = cfg.Audit.RetentionDays
	if ul.Recovered != "" {
		logger.Printf("usage ledger was unreadable; moved it to %s and rebuilt usage from the audit log", ul.Recovered)
	}
	s := &Server{layout: l, opts: opts, config: cfg, key: key, ids: ids, audit: al, usage: ul, logger: logger,
		sessions: map[string]*Session{}, conns: map[*clientConn]bool{}, preauth: map[string]int{}, events: newBroadcaster(),
		telemetry: newTelemetryHub(),
		throttles: map[string]*bucket{}, started: time.Now(), idReserved: map[string]uint64{},
		persisting: map[string]chan struct{}{}}
	s.baselines = newBaselineCache(s.baselinesFile())
	s.store = store.New(l.Store(), int64(cfg.Limits.UploadChunkBytes), cfg.Limits.MaxTensorNumel,
		func() config.Rails { return s.cfg().Rails },
		func(name string) uint64 { return uint64(s.quotaByID(name).StorageBytes) })
	// Guest records stop under the disk floor (ADR-187); without a reading,
	// as under it.
	al.SetFloor(func() bool {
		below, err := rails.BelowFloor(s.cfg().Rails, l.Audit())
		return err != nil || below
	})
	// Datasets and snapshots count against one storage quota (ADR-188).
	s.store.Other = s.storageOutsideStore
	if !opts.SkipLeftoverCleanup {
		removeLeftoverWrites(l.Snapshots())
	}
	return s, nil
}

func (s *Server) cfg() config.Config {
	s.cfgMu.RLock()
	defer s.cfgMu.RUnlock()
	return s.config
}

func (s *Server) logf(format string, args ...any) { s.logger.Printf(format, args...) }

// shown is how the Owner sees an identity's name: alice@gpu0 rather than
// alice@<gpu-uuid> (ADR-101). Guests and the audit log keep the stored name.
func (s *Server) shown(name string) string { return auth.ShortName(name, s.gpuIndex) }

// workerLog is where a worker's stderr lines go. Probe and self-test
// workers are quiet: one that fails to start carries its last lines in its
// error, and a GPU that is full would otherwise log them at every retry.
func (s *Server) workerLog(sess *Session) func(string, ...any) {
	if sess.quiet {
		return nil
	}
	return s.logf
}

// Reload re-reads identities and runtime-changeable settings.
func (s *Server) Reload() error {
	cfg, err := config.Load(s.layout.ConfigFile(), filepath.Join(s.layout.State, "settings.json"))
	if err != nil {
		return err
	}
	if s.opts.AcceptWeakIsolation {
		cfg.Sandbox.AcceptWeakIsolation = true
	}
	s.cfgMu.Lock()
	old := s.config
	s.config = cfg
	s.cfgMu.Unlock()
	if !slices.Equal(old.Ops.Disabled, cfg.Ops.Disabled) || !maps.Equal(old.Ops.Capabilities, cfg.Ops.Capabilities) {
		// A worker gets its operator set when it starts (GH#364). One that
		// started with the old set and is not in the table yet is refused
		// at publication (publishSession); those in it are counted here.
		s.opsGen.Add(1)
		s.mu.Lock()
		n := len(s.sessions)
		s.mu.Unlock()
		if n > 0 {
			s.logf("[ops] changed: new sessions get the new operator set; the %d running session(s) keep theirs "+
				"until they end (`reflopd kill <identity>` ends one now)", n)
		}
	}
	if err := s.ids.Reload(); err != nil {
		return err
	}
	// A deleted identity's usage is forgotten (ADR-101); the audit log
	// keeps its history.
	if err := s.usage.Forget(); err != nil {
		s.logf("usage ledger: %v", err)
	}
	// Revoked identities lose their sessions immediately (§15.1).
	s.mu.Lock()
	var kill, live []*Session
	for _, sess := range s.sessions {
		if !s.ids.IsActive(sess.Identity.ID) {
			kill = append(kill, sess)
		} else if sess.Identity.Name != "" {
			live = append(live, sess)
		}
	}
	var drop []*clientConn
	for c := range s.conns {
		if c.identity != nil && !s.ids.IsActive(c.identity.ID) {
			drop = append(drop, c)
		}
	}
	s.mu.Unlock()
	for _, sess := range kill {
		go sess.closeFinal("identity revoked")
	}
	// Changed allowances reach running workers too (ADR-168): a worker
	// that loses tuning turns TunableOp off.
	for _, sess := range live {
		go sess.pushAllowed()
	}
	for _, c := range drop {
		c.close()
	}
	return nil
}

// Prepare detects hardware, picks the installed runtime and probes devices.
func (s *Server) Prepare(ctx context.Context) error {
	s.gpuInfo = gpu.Detect()
	s.gpuIndex = map[string]int{}
	for _, g := range s.gpuInfo.GPUs {
		if u := g.StableUUID(); u != "" {
			s.gpuIndex[u] = g.Index
		}
	}
	selected, err := gpu.Select(s.gpuInfo, s.opts.GPUs, s.cfg().Devices.CUDA)
	if err != nil {
		return err
	}
	lock, err := runtime.Load()
	if err != nil {
		return err
	}
	variant := s.opts.RuntimeVariant
	if variant == "" {
		variant = os.Getenv("REFLOP_RUNTIME_VARIANT")
	}
	choice, err := lock.Choose(selected, variant)
	if err != nil {
		return err
	}
	if choice.Variant == "cpu" && len(s.opts.GPUs) > 0 {
		return fmt.Errorf("the selected GPUs cannot be served with the CPU runtime")
	}
	arch, err := runtime.Arch()
	if err != nil {
		return err
	}
	if err := runtime.Use(s.layout.Runtime, lock.ID(choice.Variant, arch)); err != nil {
		return err
	}
	inst, ok := runtime.Find(s.layout.Runtime, lock.ID(choice.Variant, arch))
	if !ok {
		return fmt.Errorf("the %s compute runtime is not installed; run `reflopd up` (or `reflopd runtime install`)", choice.Variant)
	}
	s.runtime = inst
	wd, err := runtime.EnsureWorker(s.layout.Runtime)
	if err != nil {
		return fmt.Errorf("worker package: %w", err)
	}
	s.workerDir = wd
	// Only manage cgroups inside a scope or unit that belongs to reflopd
	// (never the shell's own scope, which other processes share).
	if os.Getenv("REFLOP_SCOPED") == "" {
		s.logf("cgroup rails: not running in a reflopd scope or unit (falling back to RLIMIT_NPROC and memory polling)")
	} else if cg, err := cgroup.Setup(); err == nil {
		s.cg = cg
	} else {
		s.logf("cgroup rails: %v (falling back to RLIMIT_NPROC and memory polling)", err)
	}
	if s.cfg().Sandbox.TryUserNamespaces {
		s.userNS = supervisor.UserNSAvailable()
	}
	all := s.buildSlots(choice.Variant, selected.GPUs)
	s.allSlots = all
	if s.opts.SkipProbe {
		s.slots.Store(&all)
		return nil
	}
	s.pending = map[*DeviceSlot]bool{}
	s.lastRetry = time.Now()
	for _, slot := range all {
		if err := s.probe(ctx, slot); err != nil {
			if gpuFull(slot, err) {
				// The Owner's own programs hold the GPU. Serve the other
				// devices now and this one once a probe succeeds.
				s.logf("device %s: %s. Not serving it until its memory is free (checked every %s)",
					slot.Name, gpuFullNote(slot, gpu.MemoryUse), probeRetryInterval)
				s.pending[slot] = true
				continue
			}
			return fmt.Errorf("probe %s: %w", slot.Name, err)
		}
	}
	s.publishSlots()
	return nil
}

// probeRetryInterval is how often a GPU that was full at startup is probed again.
const probeRetryInterval = 30 * time.Second

// devices returns the slots being served.
func (s *Server) devices() []*DeviceSlot {
	if p := s.slots.Load(); p != nil {
		return *p
	}
	return nil
}

// publishSlots makes every slot that is not pending visible, in order. A
// slot's fields are complete before it is published and never change after.
func (s *Server) publishSlots() {
	var ready []*DeviceSlot
	for _, sl := range s.allSlots {
		if !s.pending[sl] {
			ready = append(ready, sl)
		}
	}
	s.slots.Store(&ready)
}

// pendingDevices names the GPUs waiting for memory.
func (s *Server) pendingDevices() []string {
	s.pendingMu.Lock()
	defer s.pendingMu.Unlock()
	var out []string
	for _, sl := range s.allSlots {
		if s.pending[sl] {
			out = append(out, sl.Name)
		}
	}
	return out
}

// retryPending probes the GPUs that were full at startup, at most once per
// probeRetryInterval and one at a time, and serves those that now work. It
// runs from the monitor, never because of a Guest request.
func (s *Server) retryPending(ctx context.Context) {
	s.pendingMu.Lock()
	due := len(s.pending) > 0 && time.Since(s.lastRetry) >= probeRetryInterval
	if due {
		s.lastRetry = time.Now()
	}
	s.pendingMu.Unlock()
	if !due || !s.probing.CompareAndSwap(false, true) {
		return
	}
	go func() {
		defer s.probing.Store(false)
		s.pendingMu.Lock()
		var todo []*DeviceSlot
		for _, sl := range s.allSlots {
			if s.pending[sl] {
				todo = append(todo, sl)
			}
		}
		s.pendingMu.Unlock()
		for _, sl := range todo {
			if err := s.probe(ctx, sl); err != nil {
				if !gpuFull(sl, err) {
					s.logf("device %s: probe failed: %v; not serving it", sl.Name, firstLine(err.Error()))
				}
				continue
			}
			s.pendingMu.Lock()
			delete(s.pending, sl)
			s.publishSlots()
			s.pendingMu.Unlock()
			s.logf("device %s: GPU memory is free again; serving it", sl.Name)
		}
	}()
}

func (s *Server) buildSlots(variant string, selected []gpu.GPU) []*DeviceSlot {
	cfg := s.cfg()
	var slots []*DeviceSlot
	if variant != "cpu" {
		for idx, g := range selected {
			slots = append(slots, &DeviceSlot{
				PB:    &pb.Device{Kind: pb.DeviceKind_DEVICE_CUDA, Index: uint32(idx)},
				Name:  fmt.Sprintf("cuda:%d (%s)", idx, g.Name),
				GPU:   &g,
				Nodes: gpu.DeviceNodes([]gpu.GPU{g}, s.gpuInfo.WSL),
			})
		}
	}
	if cfg.Devices.CPU || len(slots) == 0 {
		slots = append(slots, &DeviceSlot{PB: &pb.Device{Kind: pb.DeviceKind_DEVICE_CPU}, Name: "cpu"})
	}
	return slots
}

func (s *Server) slotFor(d *pb.Device) *DeviceSlot {
	return s.slotForIdentity(d, "")
}

func (s *Server) slotForIdentity(d *pb.Device, uuid string) *DeviceSlot {
	var cpu *DeviceSlot
	for _, sl := range s.devices() {
		if !sl.allowed(uuid) {
			continue
		}
		if d == nil && sl.PB.Kind == pb.DeviceKind_DEVICE_CUDA {
			return sl
		}
		if d != nil && sl.PB.Kind == d.Kind && sl.PB.Index == d.Index {
			return sl
		}
		if sl.PB.Kind == pb.DeviceKind_DEVICE_CPU {
			cpu = sl
		}
	}
	if d == nil && uuid == "" {
		return cpu
	}
	return nil
}

func (slot *DeviceSlot) allowed(uuid string) bool {
	if uuid == "" {
		return true
	}
	return slot != nil && (slot.PB.Kind == pb.DeviceKind_DEVICE_CPU ||
		(slot.PB.Kind == pb.DeviceKind_DEVICE_CUDA && slot.GPU != nil && slot.GPU.StableUUID() == uuid))
}

// enabledFor filters a device's op table by Owner settings.
func (s *Server) enabledFor(slot *DeviceSlot) []uint32 {
	return slot.Enabled
}

// probe starts one worker to learn the device's capabilities.
func (s *Server) probe(ctx context.Context, slot *DeviceSlot) error {
	sess := &Session{Device: slot, srv: s, seed: 0, numerics: s.allowedNumerics(nil), quiet: true}
	copy(sess.ID[:], []byte("probe-"+slot.PB.Kind.String()))
	w, err := s.spawnWorker(ctx, sess)
	if err != nil {
		return err
	}
	defer func() { w.Kill("probe done"); <-w.Done() }()
	slot.Info = w.Ready.Devices[0]
	slot.Caps = w.Ready.Capabilities
	slot.Runtime = w.Ready.RuntimeInfo
	slot.Enabled = w.Ready.EnabledOpIds
	s.logf("device %s: %d operators, capabilities %v, sandbox %v", slot.Name, len(slot.Enabled), slot.Caps,
		describeSandbox(w))
	return nil
}

func describeSandbox(w *supervisor.Worker) string {
	r := w.Ready.GetSandbox()
	parts := []string{}
	if r.GetNoNewPrivs() {
		parts = append(parts, "no_new_privs")
	}
	if w.Report.Landlock {
		parts = append(parts, fmt.Sprintf("landlock(abi %d)", w.Report.LandlockABI))
	}
	if r.GetSeccomp() {
		parts = append(parts, "seccomp")
	}
	if w.Spec.UserNS {
		parts = append(parts, "userns+netns")
	}
	if w.Spec.CG != nil {
		parts = append(parts, "cgroup")
	}
	return strings.Join(parts, ", ")
}

// AcceptsWeakIsolation reports whether the Owner allowed serving Guests
// without the full worker sandbox (flag or config).
func (s *Server) AcceptsWeakIsolation() bool { return s.cfg().Sandbox.AcceptWeakIsolation }

// sandboxMissingLayers is a variable so tests can fake a kernel without a layer.
var sandboxMissingLayers = sandbox.MissingLayers

// missingIsolation lists the sandbox layers that keep reflopd from serving
// Guests: none when every layer works or the Owner accepted weak isolation.
func (s *Server) missingIsolation() []string {
	if s.cfg().Sandbox.AcceptWeakIsolation {
		return nil
	}
	return sandboxMissingLayers()
}

// workerInit is what a session's worker starts with, all but its host
// memory budget.
func (s *Server) workerInit(sess *Session, requireSeccomp bool) *pb.WorkerInit {
	slot := sess.Device
	init := &pb.WorkerInit{
		SessionId: sess.ID[:], Device: slot.PB, Seed: sess.seed, Numerics: sess.numerics,
		Limits: s.limits(), RequireSeccomp: requireSeccomp, CapabilityMetas: sess.capabilityMetas,
	}
	if slot.Enabled != nil {
		// A session's worker. The probe (Enabled nil) reports what the device
		// supports, whatever the Owner's switches: a reload that turns a
		// capability back on must find its operators in the device's table.
		// The generation before the config: a reload in between makes the
		// session look older than it is (refused, safe), never newer.
		sess.opsGen, sess.tookOps = s.opsGen.Load(), true
		cfg := s.cfg() // one snapshot for both
		init.EnabledOpIds = filterOps(cfg, slot)
		init.EnabledOpsRestricted = true // an empty list is no operator, not every one
		init.CapabilitiesOff = capabilitiesOff(cfg)
	}
	init.CudaGraphs = s.cudaGraphs(slot)
	init.TuningKey = s.tuningKey(sess.Identity.ID)
	if sess.Identity.Name != "" {
		init.OwnerAllowed = s.allowances(sess.Identity.Name)
		sess.mu.Lock()
		sess.workerAllowed = init.OwnerAllowed
		sess.mu.Unlock()
		q := s.quota(sess.Identity.Name)
		init.DeviceMemoryQuotaBytes = uint64(q.DeviceMemoryBytes)
		init.ExecuteFlopsQuota = q.ExecuteFLOPs
		init.Limits.QuotaExecuteWallMs = q.ExecuteWallMS // the worker times GPU work against it (ADR-184)
		sess.mu.Lock()
		sess.workerQuota = [3]uint64{init.DeviceMemoryQuotaBytes, init.ExecuteFlopsQuota, q.ExecuteWallMS}
		sess.mu.Unlock()
	}
	return init
}

// workerLayers says which sandbox layers a worker must have, or fail to
// start (ADR-082, ADR-186): every layer the kernel has, for every worker,
// whatever --accept-weak-isolation says; a Guest's worker also the layers the
// kernel lacks, unless the Owner accepted weak isolation, so it fails
// instead of running without one even if the session gate were bypassed.
// The flag only lets Guests be served on a kernel that lacks a layer.
func workerLayers(guest, weak bool, landlockABI int, seccomp bool) (needLandlock, needSeccomp bool) {
	strictGuest := guest && !weak
	return landlockABI > 0 || strictGuest, seccomp || strictGuest
}

// spawnWorker starts a sandboxed worker for a session.
func (s *Server) spawnWorker(ctx context.Context, sess *Session) (*supervisor.Worker, error) {
	cfg := s.cfg()
	slot := sess.Device
	needLandlock, needSeccomp := workerLayers(sess.Identity.ID != "", cfg.Sandbox.AcceptWeakIsolation,
		sandbox.LandlockABI(), sandbox.SeccompAvailable())
	init := s.workerInit(sess, needSeccomp)
	m, err := rails.Memory()
	if err != nil {
		return nil, fmt.Errorf("the host RAM safety rail cannot read memory use (%v); not starting a worker", err)
	}
	// What this worker may use: the pool's free headroom now. (WorkerBudget
	// is for all workers together; others already use part of it.)
	headroom := workerHeadroom(rails.WorkerBudget(cfg.Rails, m, s.workersMemory()), s.workersMemory())
	init.HostMemoryBudgetBytes = max(headroom, minWorkerMemory)
	var uuids []string
	if slot.GPU != nil {
		uuids = []string{slot.GPU.UUID}
		if slot.GPU.UUID == "" {
			uuids = []string{fmt.Sprint(slot.GPU.Index)}
		}
	}
	name := sess.hex()
	scratch := s.layout.SessionScratch(name)
	spec := supervisor.Spec{
		Name: name, Python: s.runtime.PythonBin(), RuntimeDir: s.runtime.Dir, WorkerDir: s.workerDir, Scratch: scratch,
		GPUUUIDs: uuids, DeviceNodes: slot.Nodes, WSL: s.gpuInfo.WSL, Init: init,
		UserNS: s.userNS, CG: s.cg, MaxPIDs: cfg.Rails.MaxPIDs, MemoryMax: max(headroom, minWorkerMemory),
		RequireLandlock: needLandlock,
		FSize:           rails.DiskBudget(cfg.Rails, s.layout.State),
		MaxFrame:        uint32(cfg.Limits.MaxFrameBytes) + 1<<20,
		Log:             s.workerLog(sess),
		TestProbe:       os.Getenv("REFLOP_TEST_PROBE"),
	}
	if spec.FSize == 0 {
		spec.FSize = 1 << 20
	}
	// The filter needs the worker's pid, so it is built right after fork.
	// From then on the worker counts as ours for auto-yield, though it is in
	// no session yet (ADR-183).
	var started int
	w, err := supervisor.SpawnWithFilter(ctx, spec, func(pid int) ([]byte, error) {
		started = pid
		s.startingWorker(pid, true)
		if !sandbox.SeccompAvailable() {
			return nil, nil
		}
		f, err := sandbox.Policy{SelfPID: pid}.Filter()
		if err != nil {
			// Fail closed (SEC_SWEEP M2): the kernel has seccomp, so the
			// filter is required (workerLayers); never start without it.
			return nil, fmt.Errorf("seccomp filter: %w", err)
		}
		return sandbox.Encode(f), nil
	})
	if err != nil {
		if started != 0 {
			s.startingWorker(started, false)
		}
		removeScratch(scratch)
		return nil, err
	}
	// The pid stays ours until addSession moves it into the session table,
	// under the same lock, or the worker exits (a self-test or probe
	// worker, or a session that never joined the table).
	if started != 0 {
		go func() {
			<-w.Done()
			s.startingWorker(started, false)
		}()
	}
	return w, nil
}

var fusedAttentionOps = map[string]bool{"reflop.sdpa.default": true, "reflop.sdpa_backward.default": true}

// dtypeCapability: the dtypes a Tier 2 switch also gates (the worker's
// dtypes.CAPABILITY).
var dtypeCapability = map[pb.DType]string{
	pb.DType_DTYPE_COMPLEX64: "complex", pb.DType_DTYPE_COMPLEX128: "complex",
	pb.DType_DTYPE_FLOAT8_E4M3FN: "fp8", pb.DType_DTYPE_FLOAT8_E5M2: "fp8",
}

// advertisedInfo is the probe's device info as Guests get it: without the
// dtypes of a capability the Owner turned off, which the worker refuses.
// The probe's own info stays whole, for a reload that turns one back on.
func advertisedInfo(info *pb.DeviceInfo, cfg config.Config) *pb.DeviceInfo {
	off := capabilitiesOff(cfg)
	if len(off) == 0 {
		return info
	}
	out := proto.CloneOf(info)
	out.Dtypes = slices.DeleteFunc(out.Dtypes, func(d pb.DType) bool {
		c, ok := dtypeCapability[d]
		return ok && slices.Contains(off, c)
	})
	return out
}

// capabilitiesOff lists the Tier 2 capabilities the Owner turned off, sorted:
// the worker drops them from its own set, dtype gates included (complex,
// fp8), not only the operators flagged with them. A protocol capability set
// false is only hidden from Guests (ADR-171), so it is not sent.
func capabilitiesOff(cfg config.Config) []string {
	tier2 := config.KnownCapabilities()
	var off []string
	for c, on := range cfg.Ops.Capabilities {
		if !on && slices.Contains(tier2, c) {
			off = append(off, c)
		}
	}
	sort.Strings(off)
	return off
}

func (s *Server) filterOps(slot *DeviceSlot) []uint32 { return filterOps(s.cfg(), slot) }

func filterOps(cfg config.Config, slot *DeviceSlot) []uint32 {
	disabled := map[string]bool{}
	for _, n := range cfg.Ops.Disabled {
		disabled[n] = true
	}
	var out []uint32
	for _, id := range slot.Enabled {
		o, _ := opset.ByID(id)
		name := o.Name
		if disabled[name] {
			continue
		}
		if c := o.Capability; c != "" {
			if on, ok := cfg.Ops.Capabilities[c]; ok && !on {
				continue
			}
		}
		// On a GPU, reflop.sdpa runs the flash and efficient attention
		// kernels (ADR-071), so the Owner's fused_attention switch turns it
		// off there; CPU sessions keep it (CPU flash was always allowed).
		if fusedAttentionOps[name] && slot.PB != nil && slot.PB.Kind == pb.DeviceKind_DEVICE_CUDA {
			if on, ok := cfg.Ops.Capabilities["fused_attention"]; ok && !on {
				continue
			}
		}
		out = append(out, id)
	}
	return out
}

// SwitchedOffGroup is a Tier 2 group the Owner turned off, and what a Guest
// loses with it.
type SwitchedOffGroup struct {
	Name      string
	Operators int  // how many operators go with it on a GPU
	OnCPU     int  // and on the CPU
	Dtypes    bool // tensors of its dtypes are refused too
}

// SwitchedOff is what [ops.capabilities] turns off, for `reflopd doctor`
// (GH#389): the Tier 2 groups, and the protocol capabilities that are only
// hidden from Guests (ADR-171). filterOps does the counting, so the numbers
// are what a session loses.
func SwitchedOff(cfg config.Config) (groups []SwitchedOffGroup, hidden []string) {
	all := opset.All()
	ids := make([]uint32, len(all))
	for i, o := range all {
		ids[i] = o.ID
	}
	removed := func(c string, kind pb.DeviceKind) int {
		var only config.Config
		only.Ops.Capabilities = map[string]bool{c: false}
		return len(ids) - len(filterOps(only, &DeviceSlot{PB: &pb.Device{Kind: kind}, Enabled: ids}))
	}
	off := capabilitiesOff(cfg)
	for _, c := range off {
		g := SwitchedOffGroup{Name: c, Operators: removed(c, pb.DeviceKind_DEVICE_CUDA), OnCPU: removed(c, pb.DeviceKind_DEVICE_CPU)}
		for _, d := range dtypeCapability {
			g.Dtypes = g.Dtypes || d == c
		}
		groups = append(groups, g)
	}
	for c, on := range cfg.Ops.Capabilities {
		if !on && !slices.Contains(off, c) {
			hidden = append(hidden, c)
		}
	}
	sort.Strings(hidden)
	return groups, hidden
}

// cudaGraphs is whether a worker on this slot may replay captured programs
// as CUDA graphs: GPU slots only, on unless the Owner turned it off (ADR-076).
func (s *Server) cudaGraphs(slot *DeviceSlot) bool {
	if slot.PB == nil || slot.PB.Kind != pb.DeviceKind_DEVICE_CUDA {
		return false
	}
	on, ok := s.cfg().Ops.Capabilities["cuda_graphs"]
	return on || !ok
}

func (s *Server) limits() *pb.Limits {
	cfg := s.cfg()
	l := cfg.Limits
	m, _ := rails.Memory()
	return &pb.Limits{
		MaxFrameBytes: uint64(l.MaxFrameBytes), MaxNodes: l.MaxNodes, MaxGraphInputs: l.MaxGraphInputs,
		MaxDims: l.MaxDims, MaxTensorNumel: l.MaxTensorNumel, MaxInlineTensorBytes: uint64(l.MaxInlineTensorBytes),
		MaxConstantBytes: uint64(l.MaxConstantBytes), MaxFetchBytes: uint64(l.MaxFetchBytes),
		MaxListLength: l.MaxListLength, UploadChunkBytes: uint64(l.UploadChunkBytes),
		MaxHandlesPerSession: l.MaxHandlesPerSession, MaxGraphsPerSession: l.MaxGraphsPerSession,
		MaxManifestBytes:   uint64(l.MaxManifestBytes),
		DiskFreeFloorBytes: uint64(cfg.Rails.DiskFreeFloorBytes), DiskFreeFloorPercent: cfg.Rails.DiskFreeFloorPercent,
		HostRamFloorBytes: rails.RAMFloor(cfg.Rails, m.Total),
	}
}

func (s *Server) capabilitiesFor(id *auth.Identity) *pb.ServerCapabilities {
	c := &pb.ServerCapabilities{ProtocolVersions: []uint32{ProtocolVersion}, OpsetVersions: []uint32{1}}
	toggles := s.cfg().Ops.Capabilities
	seen := map[string]bool{}
	for _, slot := range s.devices() {
		if !slot.allowed(id.GPUUUID) {
			continue
		}
		if len(c.Devices) == 0 {
			c.EnabledOpIds = s.filterOps(slot)
			if slot.Runtime != nil {
				c.RuntimeInfo = proto.CloneOf(slot.Runtime)
			}
		}
		if slot.Info != nil {
			c.Devices = append(c.Devices, advertisedInfo(slot.Info, s.cfg()))
		} else {
			c.Devices = append(c.Devices, &pb.DeviceInfo{Device: slot.PB, Name: slot.Name})
		}
		for _, k := range slot.Caps {
			// A capability the Owner turned off is not offered, like its
			// operators (filterOps): the worker reports what the device
			// supports, not what the Owner allows.
			if on, ok := toggles[k]; ok && !on {
				continue
			}
			if !seen[k] {
				seen[k] = true
				c.Capabilities = append(c.Capabilities, k)
			}
		}
	}
	c.Capabilities = s.sdpaOnEveryGPU(id, c.Capabilities)
	c.Capabilities = append(c.Capabilities, "usage", "snapshots", "checkpoints", "native_baseline", "keep_checkpoint", "require_checkpoint")
	// owner_allow: this reflopd knows `reflopd allow`, so a call the
	// identity lacks an "allow:" entry for is one the Owner has not allowed,
	// not one an older Owner lacks (ADR-167).
	c.Capabilities = append(c.Capabilities, "owner_allow")
	for _, a := range s.allowances(id.Name) {
		c.Capabilities = append(c.Capabilities, AllowCapability+a)
	}
	if ck := s.cfg().Checkpoints; ck.Enabled {
		c.CheckpointIntervalS = uint64(ck.GuestInterval() / time.Second)
		c.CheckpointDiskIntervalS = uint64(time.Duration(ck.Interval) / time.Second)
	}
	if c.RuntimeInfo == nil {
		c.RuntimeInfo = &pb.RuntimeInfo{}
	}
	c.RuntimeInfo.ReflopdVersion = buildinfo.Version
	c.RuntimeInfo.DriverVersion = s.gpuInfo.Driver
	c.RuntimeInfo.RuntimeVariant = s.runtime.Marker.Variant
	c.Numerics = s.allowedNumerics(nil)
	c.Limits = s.limits()
	q := s.quota(id.Name)
	c.Limits.QuotaDeviceMemoryBytes = uint64(q.DeviceMemoryBytes)
	c.Limits.QuotaMaxSessions = q.MaxSessions
	c.Limits.QuotaExecuteWallMs = q.ExecuteWallMS
	c.Limits.QuotaExecuteFlops = q.ExecuteFLOPs
	c.Limits.QuotaStorageBytes = uint64(q.StorageBytes)
	c.Limits.QuotaUploadBytesPerSec = uint64(q.UploadBytesPerSec)
	return c
}

// enabledOpsFor returns the op ids enabled on a given device for clients.
func (s *Server) enabledOpsFor(d *pb.Device) []uint32 {
	if slot := s.slotFor(d); slot != nil {
		return s.filterOps(slot)
	}
	return nil
}

// allowedNumerics applies the Owner's allowlist to a client request.
func (s *Server) allowedNumerics(req *pb.Numerics) *pb.Numerics {
	n := s.cfg().Numerics
	out := &pb.Numerics{Tf32Matmul: n.TF32Matmul, Tf32Cudnn: n.TF32CuDNN, Deterministic: n.Deterministic, CudnnBenchmark: n.CuDNNBenchmark}
	if req != nil {
		// All four switches only trade speed for precision or reproducibility
		// within the Guest's own session, so clients may set them.
		out.Tf32Matmul = req.Tf32Matmul
		out.Tf32Cudnn = req.Tf32Cudnn
		out.Deterministic = req.Deterministic
		out.CudnnBenchmark = req.CudnnBenchmark
	}
	return out
}

func (s *Server) quota(name string) config.Quota { return s.cfg().Quotas[name] }

// AllowCapability prefixes an allowance the identity has in its capabilities.
const AllowCapability = "allow:"

// allowances lists what the Owner allows identity name now (ADR-167), in
// the order of config.Allowances.
func (s *Server) allowances(name string) []string {
	cfg := s.cfg()
	var out []string
	for _, a := range config.Allowances {
		if cfg.Allowed(name, a.Name) {
			out = append(out, a.Name)
		}
	}
	return out
}

func (s *Server) quotaByID(idHex string) config.Quota {
	for _, id := range s.ids.List() {
		if id.ID == idHex {
			return s.quota(id.Name)
		}
	}
	return config.Quota{}
}

// ---------------------------------------------------------------- registry

// addSession registers sess unless its identity is no longer active.
// Reload and Unpair revoke first and then end the identity's sessions under
// s.mu, so a session added after that would escape them; this check, under
// the same lock, refuses it instead.
// addSession puts sess in the table. When *reserved, its max_sessions
// reservation becomes the session under the same lock, and *reserved is
// cleared.
func (s *Server) addSession(sess *Session, reserved *bool) bool {
	return s.publishSession(sess, reserved) == nil
}

var (
	errRevoked    = errors.New("identity revoked")
	errReclaimed  = errors.New("the Owner took the GPU back")
	errOpsChanged = errors.New("the Owner changed the operator settings while the session started")
)

// publishSession puts sess in the table, or says why not: the identity was
// revoked, or the Owner took the GPU back while its worker started. The
// reclaimed check is under s.mu, which suspendAll's snapshot of the table
// takes after marking the GPU: a GPU session is either in that snapshot,
// and suspended, or refused here (ADR-183).
func (s *Server) publishSession(sess *Session, reserved *bool) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.ids != nil && !s.ids.IsActive(sess.Identity.ID) {
		return errRevoked
	}
	if sess.Device != nil && sess.Device.GPU != nil && s.reclaimed.Load() {
		return errReclaimed
	}
	if sess.tookOps && sess.opsGen != s.opsGen.Load() {
		// Its worker took the [ops] in force before a reload changed them,
		// and Reload's count and `reflopd kill` would miss it (GH#364).
		return errOpsChanged
	}
	s.sessions[sess.hex()] = sess
	if sess.Device != nil {
		sess.Device.opened.Add(1)
	}
	if reserved != nil && *reserved {
		if s.opening[sess.Identity.ID]--; s.opening[sess.Identity.ID] <= 0 {
			delete(s.opening, sess.Identity.ID)
		}
		*reserved = false
	}
	if sess.worker != nil {
		delete(s.starting, sess.worker.PID()) // now ours as a session's
	}
	return nil
}

func (s *Server) removeSession(sess *Session) {
	s.mu.Lock()
	delete(s.sessions, sess.hex())
	s.mu.Unlock()
}

// reserveSession takes one of identity id's max sessions for a session
// still starting, or reports false when its sessions and those starting
// already reach max. unreserveSession gives it back once the session is in
// the table or failed to start.
func (s *Server) reserveSession(id string, max int) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	n := s.opening[id]
	for _, sess := range s.sessions {
		if sess.Identity.ID == id {
			n++
		}
	}
	if n >= max {
		return false
	}
	if s.opening == nil {
		s.opening = map[string]int{}
	}
	s.opening[id]++
	return true
}

func (s *Server) unreserveSession(id string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.opening[id]--; s.opening[id] <= 0 {
		delete(s.opening, id)
	}
}

func (s *Server) addConn(c *clientConn) {
	s.mu.Lock()
	s.conns[c] = true
	s.mu.Unlock()
}

func (s *Server) removeConn(c *clientConn) {
	s.mu.Lock()
	delete(s.conns, c)
	s.mu.Unlock()
	s.events.unsubscribe(c)
	s.telemetry.drop(c)
}

func (s *Server) allSessions() []*Session {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]*Session, 0, len(s.sessions))
	for _, x := range s.sessions {
		out = append(out, x)
	}
	return out
}

func (s *Server) workersMemory() uint64 {
	if s.cg != nil {
		return s.cg.MemoryCurrent()
	}
	var n uint64
	for _, sess := range s.allSessions() {
		if sess.worker != nil {
			n += sess.worker.Memory()
		}
	}
	return n
}

// ---------------------------------------------------------------- serving

// TLSConfig is the daemon-mode TLS configuration.
func (s *Server) TLSConfig() *tls.Config {
	return &tls.Config{
		Certificates: []tls.Certificate{s.key.Cert},
		MinVersion:   tls.VersionTLS13,
		NextProtos:   []string{"reflop/1"},
		ClientAuth:   tls.NoClientCert, // clients authenticate inside the channel (ADR-006)
	}
}

// Listen opens the TCP listeners and the internal sockets.
func (s *Server) Listen() error {
	addrs := s.cfg().Listen
	if len(s.opts.Listen) > 0 {
		addrs = s.opts.Listen
	}
	for _, a := range addrs {
		ln, err := tls.Listen("tcp", a, s.TLSConfig())
		if err != nil {
			s.closeListeners()
			return fmt.Errorf("listen %s: %w", a, err)
		}
		s.listeners = append(s.listeners, ln)
		s.logf("listening on %s (TLS 1.3)", ln.Addr())
		if !IsLoopback(a) {
			s.logf("warning: %s is reachable from the network; prefer a Tailscale/WireGuard address", a)
		}
	}
	return nil
}

// IsLoopback reports whether the listen address addr is one that only this
// machine reaches. A name other than localhost can point anywhere.
func IsLoopback(addr string) bool {
	h, _, err := net.SplitHostPort(addr)
	if err != nil {
		return false
	}
	ip := net.ParseIP(h)
	return h == "localhost" || (ip != nil && ip.IsLoopback())
}

func (s *Server) closeListeners() {
	for _, ln := range s.listeners {
		ln.Close()
	}
}

// Addrs returns the bound listener addresses.
func (s *Server) Addrs() []string {
	var out []string
	for _, ln := range s.listeners {
		out = append(out, ln.Addr().String())
	}
	return out
}

// Fingerprint is the server key fingerprint.
func (s *Server) Fingerprint() [32]byte { return s.key.Fingerprint }

// Serve accepts connections until ctx is done.
func (s *Server) Serve(ctx context.Context) error {
	ctl, err := s.listenControl()
	if err != nil {
		return err
	}
	bridge, err := s.listenBridge()
	if err != nil {
		ctl.Close()
		return err
	}
	go s.monitor(ctx)
	usageCtx, stopUsage := context.WithCancel(context.Background())
	usageDone := make(chan struct{})
	go func() {
		s.usage.Run(usageCtx, 30*time.Second)
		close(usageDone)
	}()
	go s.acceptControl(ctx, ctl)
	go s.acceptBridge(ctx, bridge)
	var wg sync.WaitGroup
	for _, ln := range s.listeners {
		wg.Add(1)
		go func(ln net.Listener) {
			defer wg.Done()
			s.acceptTLS(ctx, ln)
		}(ln)
	}
	<-ctx.Done()
	s.events.publish(pb.Event_KIND_SHUTDOWN, "reflopd is shutting down")
	s.events.flush(shutdownEventWait)
	s.closeListeners()
	ctl.Close()
	bridge.Close()
	os.Remove(s.layout.ControlSocket())
	os.Remove(s.bridgePath())
	s.closeSessionsForShutdown(shutdownSessionWait)
	// Ending the workers wrote their RAM checkpoints out (ADR-061).
	if !s.waitAllPersists(persistWait) {
		s.logf("stopping before every RAM checkpoint reached the disk (waited %s)", persistWait)
	}
	s.mu.Lock()
	for c := range s.conns {
		c.rw.Close()
	}
	s.mu.Unlock()
	wg.Wait()
	stopUsage()
	<-usageDone
	s.audit.Flush(true)
	s.audit.Close()
	return nil
}

func (s *Server) acceptTLS(ctx context.Context, ln net.Listener) {
	for {
		conn, err := ln.Accept()
		if err != nil {
			if errors.Is(err, net.ErrClosed) || ctx.Err() != nil {
				return
			}
			time.Sleep(50 * time.Millisecond)
			continue
		}
		// The slot is taken before the TLS handshake, so connections that
		// never authenticate still count against max_connections (M1).
		adm := s.admit(conn.RemoteAddr().String(), true)
		if adm == nil {
			conn.Close()
			continue
		}
		// Eviction closes the TCP connection under TLS: a TLS close
		// could wait on its peer.
		if tc, ok := conn.(*tls.Conn); ok {
			adm.onEvict(func() { tc.NetConn().Close() })
		} else {
			adm.onEvict(func() { conn.Close() })
		}
		go func() {
			defer adm.release()
			tc := conn.(*tls.Conn)
			tc.SetDeadline(time.Now().Add(15 * time.Second))
			if err := tc.HandshakeContext(ctx); err != nil {
				conn.Close()
				return
			}
			tc.SetDeadline(time.Time{})
			s.handleConn(tc, "tls", conn.RemoteAddr().String(), "", adm)
		}()
	}
}

// ServeStdio handles one SSH pipe connection in this process's stdio by
// bridging it to the running daemon (PLAN.md §15.4).
func ServeStdio(layout paths.Layout, identityID string, stdin io.Reader, stdout io.Writer) error {
	return bridgeStdio(layout, identityID, stdin, stdout)
}

func firstLine(s string) string { l, _, _ := strings.Cut(s, "\n"); return l }

// sdpaOnEveryGPU keeps the "sdpa_" capabilities (the attention kernels a
// worker's reflop.sdpa runs, ADR-172) only if every CUDA GPU the identity
// may use reports the same set: they are facts about one GPU. Shared ones
// alone could predict a fallback kernel where the session's GPU runs flash
// (a wrong yes from can_use_*_attention); with none the answer is no.
func (s *Server) sdpaOnEveryGPU(id *auth.Identity, caps []string) []string {
	var first []string
	same, seen := true, false
	for _, slot := range s.devices() {
		if !slot.allowed(id.GPUUUID) || slot.PB == nil || slot.PB.Kind != pb.DeviceKind_DEVICE_CUDA {
			continue
		}
		var set []string
		for _, k := range slot.Caps {
			if strings.HasPrefix(k, "sdpa_") {
				set = append(set, k)
			}
		}
		slices.Sort(set)
		if seen && !slices.Equal(set, first) {
			same = false
		}
		first, seen = set, true
	}
	if same {
		return caps
	}
	out := caps[:0]
	for _, k := range caps {
		if !strings.HasPrefix(k, "sdpa_") {
			out = append(out, k)
		}
	}
	return out
}

// startingWorker records (on) or forgets the pid of a worker that has
// started but is in no session yet.
func (s *Server) startingWorker(pid int, on bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if on {
		if s.starting == nil {
			s.starting = map[int]bool{}
		}
		s.starting[pid] = true
	} else {
		delete(s.starting, pid)
	}
}

// shutdownSessionWait bounds how long ending the sessions may take at
// shutdown before every connection is closed (a variable for tests).
var shutdownSessionWait = 10 * time.Second

// closeSessionsForShutdown ends every session, all at once. A session's end
// answers its pending requests on its connection, and a Guest that reads a
// large reply slowly can hold that connection's writer for as long as it
// likes; after wait, every connection is closed, which ends those writes,
// and the sessions finish ending (ADR-184).
func (s *Server) closeSessionsForShutdown(wait time.Duration) {
	var wg sync.WaitGroup
	for _, sess := range s.allSessions() {
		wg.Add(1)
		go func() {
			defer wg.Done()
			sess.close("reflopd stopped")
		}()
	}
	done := make(chan struct{})
	go func() {
		wg.Wait()
		close(done)
	}()
	select {
	case <-done:
		return
	case <-time.After(wait):
	}
	s.logf("ending the sessions took over %s (a connection reading slowly?); closing every connection", wait)
	s.mu.Lock()
	for c := range s.conns {
		c.rw.Close()
	}
	s.mu.Unlock()
	<-done
}
