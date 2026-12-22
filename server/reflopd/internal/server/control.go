// SPDX-License-Identifier: Apache-2.0

package server

import (
	"bufio"
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"os/user"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/server/reflopd/internal/audit"
	"github.com/reflopai/reflop/server/reflopd/internal/auth"
	"github.com/reflopai/reflop/server/reflopd/internal/buildinfo"
	"github.com/reflopai/reflop/server/reflopd/internal/config"
	"github.com/reflopai/reflop/server/reflopd/internal/gpu"
	"github.com/reflopai/reflop/server/reflopd/internal/paths"
	"github.com/reflopai/reflop/server/reflopd/internal/rails"
	"github.com/reflopai/reflop/server/reflopd/internal/sandbox"
	"github.com/reflopai/reflop/server/reflopd/internal/suspend"
	"github.com/reflopai/reflop/server/reflopd/internal/usage"
)

// ControlRequest is one Owner command on the control socket.
type ControlRequest struct {
	Cmd  string          `json:"cmd"`
	Args json.RawMessage `json:"args,omitempty"`
}

// ControlResponse answers a ControlRequest.
type ControlResponse struct {
	OK    bool            `json:"ok"`
	Error string          `json:"error,omitempty"`
	Data  json.RawMessage `json:"data,omitempty"`
}

func listenUnix(path string) (net.Listener, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return nil, err
	}
	if c, err := net.DialTimeout("unix", path, 200*time.Millisecond); err == nil {
		c.Close()
		return nil, fmt.Errorf("another reflopd is already running (%s answers)", path)
	}
	os.Remove(path)
	old := umask(0o177)
	ln, err := net.Listen("unix", path)
	umask(old)
	if err != nil {
		return nil, err
	}
	os.Chmod(path, 0o600)
	return ln, nil
}

func (s *Server) listenControl() (net.Listener, error) { return listenUnix(s.layout.ControlSocket()) }

func (s *Server) bridgePath() string { return filepath.Join(s.layout.Run, "bridge.sock") }

func (s *Server) listenBridge() (net.Listener, error) { return listenUnix(s.bridgePath()) }

// peerIsOwner checks SO_PEERCRED: only the Owner's uid (or root) may use the
// internal sockets, even if file permissions were loosened by mistake.
func peerIsOwner(c net.Conn) bool {
	uc, ok := c.(*net.UnixConn)
	if !ok {
		return false
	}
	uid, ok := peerUID(uc)
	return ok && (uid == os.Getuid() || uid == 0)
}

// daemonPeerUID is peerUID; tests replace it to play another user's daemon.
var daemonPeerUID = peerUID

// clientIsRoot and systemDaemonUID are replaced by tests.
var (
	clientIsRoot    = func() bool { return os.Geteuid() == 0 }
	systemDaemonUID = func() (int, bool) {
		u, err := user.Lookup(SystemUser)
		if err != nil {
			return 0, false
		}
		uid, err := strconv.Atoi(u.Uid)
		return uid, err == nil
	}
)

// SystemUser is the account the Level 1 service runs as.
const SystemUser = "reflop"

// daemonIsOwn checks SO_PEERCRED from the client side: the process behind
// the control or bridge socket must run as this user (or root). Without it,
// a local user who got hold of the run directory could answer as reflopd.
// Root, on the Level 1 layout (sudo reflopd --system update), also accepts
// the service account: root controls that account anyway.
func daemonIsOwn(c net.Conn, l paths.Layout) error {
	uc, ok := c.(*net.UnixConn)
	if !ok {
		return errors.New("the reflopd socket is not a Unix socket")
	}
	uid, ok := daemonPeerUID(uc)
	if !ok {
		return errors.New("could not read the uid of the process behind the reflopd socket")
	}
	if l.System && clientIsRoot() {
		if su, ok := systemDaemonUID(); ok && uid == su {
			return nil
		}
	}
	if uid != os.Geteuid() && uid != 0 {
		return fmt.Errorf("the process behind the reflopd socket runs as uid %d, not as you (uid %d); "+
			"refusing to talk to it", uid, os.Geteuid())
	}
	return nil
}

func (s *Server) acceptControl(ctx context.Context, ln net.Listener) {
	for {
		c, err := ln.Accept()
		if err != nil {
			if ctx.Err() != nil || errors.Is(err, net.ErrClosed) {
				return
			}
			continue
		}
		if !peerIsOwner(c) {
			c.Close()
			continue
		}
		go s.serveControl(ctx, c)
	}
}

func (s *Server) acceptBridge(ctx context.Context, ln net.Listener) {
	for {
		c, err := ln.Accept()
		if err != nil {
			if ctx.Err() != nil || errors.Is(err, net.ErrClosed) {
				return
			}
			continue
		}
		if !peerIsOwner(c) {
			c.Close()
			continue
		}
		// sshd already authenticated the Guest; the slot still counts.
		adm := s.admit("ssh", false)
		if adm == nil {
			c.Close()
			continue
		}
		go func() {
			defer adm.release()
			c.SetReadDeadline(time.Now().Add(10 * time.Second))
			br := bufio.NewReader(c)
			line, err := br.ReadString('\n')
			if err != nil {
				c.Close()
				return
			}
			c.SetReadDeadline(time.Time{})
			f := strings.Fields(line)
			if len(f) != 3 || f[0] != "reflop-bridge" || f[1] != "1" || len(f[2]) != 32 {
				c.Close()
				return
			}
			if _, err := hex.DecodeString(f[2]); err != nil {
				c.Close()
				return
			}
			s.handleConn(&bufferedConn{Conn: c, r: br}, "ssh", "ssh", f[2], adm)
		}()
	}
}

type bufferedConn struct {
	net.Conn
	r *bufio.Reader
}

func (b *bufferedConn) Read(p []byte) (int, error) { return b.r.Read(p) }

func (s *Server) serveControl(ctx context.Context, c net.Conn) {
	defer c.Close()
	sc := bufio.NewScanner(c)
	sc.Buffer(make([]byte, 64<<10), 1<<20)
	enc := json.NewEncoder(c)
	for sc.Scan() {
		var req ControlRequest
		if err := json.Unmarshal(sc.Bytes(), &req); err != nil {
			enc.Encode(ControlResponse{Error: "bad request"})
			continue
		}
		data, err := s.control(ctx, req)
		resp := ControlResponse{OK: err == nil}
		if err != nil {
			resp.Error = err.Error()
		}
		if data != nil {
			resp.Data, _ = json.Marshal(data)
		}
		enc.Encode(resp)
	}
}

// SessionView is what `reflopd top` shows per session.
type SessionView struct {
	ID          string `json:"id"`
	Identity    string `json:"identity"`
	Device      string `json:"device"`
	Attached    bool   `json:"attached"`
	Age         string `json:"age"`
	Executes    uint64 `json:"executes"`
	FLOPs       uint64 `json:"flops"`
	HostMemory  uint64 `json:"host_memory"`
	DeviceAlloc uint64 `json:"device_memory"`
	Handles     uint32 `json:"handles"`
	Graphs      uint32 `json:"graphs"`
	PID         int    `json:"pid"`
	Suspended   bool   `json:"suspended,omitempty"`
}

// StatusView is `reflopd status`.
type StatusView struct {
	Version     string        `json:"version"`
	Uptime      string        `json:"uptime"`
	Listen      []string      `json:"listen"`
	Fingerprint string        `json:"fingerprint"`
	Runtime     string        `json:"runtime"`
	Devices     []string      `json:"devices"`
	GPUs        []GPUView     `json:"gpus"`
	Paused      bool          `json:"paused"`
	Yielding    bool          `json:"yielding"`
	Connections int           `json:"connections"`
	Sessions    []SessionView `json:"sessions"`
	Sandbox     []string      `json:"sandbox"`
	Level       int           `json:"level"`
	Checkpoints string        `json:"checkpoints"` // "off" or the interval
}

// GPUView describes a physical card and its state on the daemon.
type GPUView struct {
	Index int    `json:"index"`
	UUID  string `json:"uuid"`
	Name  string `json:"name"`
	State string `json:"state"` // serving, pending, or disabled
}

func (s *Server) gpuInventory() []GPUView {
	ready := make(map[*DeviceSlot]bool)
	for _, slot := range s.devices() {
		ready[slot] = true
	}
	states := make(map[int]string)
	for _, slot := range s.allSlots {
		if slot.GPU != nil {
			state := "pending"
			if ready[slot] {
				state = "serving"
			}
			states[slot.GPU.Index] = state
		}
	}
	out := make([]GPUView, 0, len(s.gpuInfo.GPUs))
	for _, g := range s.gpuInfo.GPUs {
		state := states[g.Index]
		if state == "" {
			state = "disabled"
		}
		out = append(out, GPUView{Index: g.Index, UUID: g.StableUUID(), Name: g.Name, State: state})
	}
	return out
}

func (s *Server) sandboxLayers() []string {
	var out []string
	if abi := sandbox.LandlockABI(); abi > 0 {
		out = append(out, fmt.Sprintf("landlock abi %d", abi))
	}
	if sandbox.SeccompAvailable() {
		out = append(out, "seccomp")
	}
	if s.userNS {
		out = append(out, "user+network namespaces")
	}
	if s.cg != nil {
		out = append(out, "cgroup v2 (memory, pids)")
	} else {
		out = append(out, "RLIMIT_NPROC + memory polling (no delegated cgroup)")
	}
	if s.AcceptsWeakIsolation() {
		if m := sandbox.MissingLayers(); len(m) > 0 {
			out = append(out, "WEAK ISOLATION: Guests served without "+strings.Join(m, " and "))
		} else {
			out = append(out, "weak isolation accepted (no effect: every layer present)")
		}
	}
	return out
}

func (s *Server) status(withStats bool) StatusView {
	fp := s.key.Fingerprint
	v := StatusView{
		Version: buildinfo.Version, Uptime: time.Since(s.started).Truncate(time.Second).String(),
		Listen: s.Addrs(), Fingerprint: hex.EncodeToString(fp[:]),
		Runtime: s.runtime.Marker.ID, Paused: s.paused.Load(), Yielding: s.yielding.Load(), Sandbox: s.sandboxLayers(),
		Checkpoints: "off", GPUs: s.gpuInventory(),
	}
	if ck := s.cfg().Checkpoints; ck.Enabled {
		v.Checkpoints = "every " + time.Duration(ck.Interval).String()
		if ck.RAMOn() {
			n, b := s.ramStatus()
			v.Checkpoints = fmt.Sprintf("in RAM every %s, on disk every %s (%d in RAM, %s)", ck.GuestInterval(),
				time.Duration(ck.Interval), n, config.Bytes(b))
		}
	}
	if s.layout.System {
		v.Level = 1
	}
	for _, sl := range s.devices() {
		v.Devices = append(v.Devices, sl.Name)
	}
	for _, name := range s.pendingDevices() {
		v.Devices = append(v.Devices, name+" (not served: no free GPU memory; retried every "+probeRetryInterval.String()+")")
	}
	s.mu.Lock()
	v.Connections = len(s.conns)
	s.mu.Unlock()
	for _, sess := range s.allSessions() {
		sess.mu.Lock()
		sv := SessionView{ID: sess.hex(), Identity: sess.Identity.Name, Device: sess.Device.Name,
			Attached: sess.conn != nil, Age: time.Since(sess.created).Truncate(time.Second).String(),
			Executes: sess.executes, FLOPs: sess.flops, Suspended: sess.suspended}
		sess.mu.Unlock()
		if sess.worker != nil {
			sv.PID = sess.worker.PID()
			sv.HostMemory = sess.worker.Memory()
		}
		if withStats && !sv.Suspended {
			if st := sess.stats(500 * time.Millisecond); st != nil {
				sv.DeviceAlloc = st.DeviceMemoryAllocated
				sv.Handles = st.Handles
				sv.Graphs = st.Graphs
			}
		}
		v.Sessions = append(v.Sessions, sv)
	}
	return v
}

// usageNow is the ledger plus what live sessions and connections have used
// so far (held time and traffic are only booked when they end), keyed by
// identity id. A non-empty id restricts it to that identity.
func (s *Server) usageNow(id string) usage.Report {
	rep := s.usage.Snapshot()
	if id != "" {
		t := rep.Identities[id]
		rep.Identities = map[string]*usage.Totals{}
		if t != nil {
			rep.Identities[id] = t
		}
	}
	for _, sess := range s.allSessions() {
		if sess.Identity.ID != "" && (id == "" || sess.Identity.ID == id) {
			rep.Get(sess.Identity.ID, sess.Identity.Name).SessionUs += uint64(time.Since(sess.created).Microseconds())
		}
	}
	s.mu.Lock()
	for c := range s.conns {
		if a := c.account.Load(); a != nil && (id == "" || a.ID == id) {
			t := rep.Get(a.ID, a.Name)
			t.BytesUp += c.bytesUp.Load()
			t.BytesDown += c.bytesDown.Load()
		}
	}
	s.mu.Unlock()
	return rep
}

// guestUsage is what a Guest may see: its own totals only.
func (s *Server) guestUsage(id, name string) *pb.UsageReport {
	rep := s.usageNow(id)
	t := rep.Get(id, name)
	u := &pb.UsageReport{IdentityName: name, SinceUnix: rep.Since.Unix(), Executes: t.Executes, DeviceUs: t.DeviceUs,
		Flops: t.FLOPs, PeakMemoryBytes: t.PeakMemory, Sessions: t.Sessions, SessionUs: t.SessionUs,
		BytesUp: t.BytesUp, BytesDown: t.BytesDown}
	if !t.First.IsZero() {
		u.FirstUnix, u.LastUnix = t.First.Unix(), t.Last.Unix()
	}
	devs := make([]string, 0, len(t.ByDevice))
	for d := range t.ByDevice {
		devs = append(devs, d)
	}
	sort.Strings(devs)
	for _, d := range devs {
		u.ByDevice = append(u.ByDevice, &pb.DeviceUsage{Device: d, DeviceUs: t.ByDevice[d]})
	}
	return u
}

func (s *Server) control(ctx context.Context, req ControlRequest) (any, error) {
	switch req.Cmd {
	case "usage":
		return s.usageNow(""), nil
	case "status":
		return s.status(false), nil
	case "top":
		return s.status(true), nil
	case "pause":
		var a struct {
			Now bool `json:"now"`
		}
		json.Unmarshal(req.Args, &a)
		return s.Pause(a.Now, "Owner"), nil
	case "resume":
		s.Resume("Owner")
		return nil, nil
	case "say":
		var a struct {
			Text string `json:"text"`
		}
		json.Unmarshal(req.Args, &a)
		s.events.publish(pb.Event_KIND_OWNER_MESSAGE, a.Text)
		return nil, nil
	case "kill":
		var a struct {
			Target string `json:"target"`
			// NamesOnly is set by `reflopd revoke`: the target is a Guest,
			// never a session id prefix.
			NamesOnly bool `json:"names_only"`
		}
		json.Unmarshal(req.Args, &a)
		n := s.kill("killed by the Owner", s.killMatch(a.Target, a.NamesOnly))
		if n == 0 {
			if !a.NamesOnly && !s.namesAGuest(a.Target) && isHex(a.Target) && len(a.Target) < minSessionPrefix {
				return nil, fmt.Errorf("no Guest is named %q, and a session id needs at least %d characters, as `reflopd status` prints it",
					a.Target, minSessionPrefix)
			}
			return nil, fmt.Errorf("no session or identity matches %q", a.Target)
		}
		return map[string]int{"killed": n}, nil
	case "reload":
		return nil, s.Reload()
	case "yield":
		var a struct {
			Auto    bool  `json:"auto"`
			Suspend *bool `json:"suspend"`
		}
		json.Unmarshal(req.Args, &a)
		s.cfgMu.Lock()
		s.config.Yield.Auto = a.Auto
		if a.Suspend != nil {
			s.config.Yield.Suspend = *a.Suspend
		}
		s.cfgMu.Unlock()
		return nil, nil
	case "stop":
		go func() {
			time.Sleep(100 * time.Millisecond)
			if p, err := os.FindProcess(os.Getpid()); err == nil {
				p.Signal(os.Interrupt)
			}
		}()
		return nil, nil
	}
	return nil, fmt.Errorf("unknown command %q", req.Cmd)
}

// Pause queues new executes. With now, GPU workers are also suspended:
// their GPU memory moves to host RAM and comes back on Resume (ADR-030).
// CPU workers are frozen (cgroup.freeze, or SIGSTOP without a cgroup) and
// thawed on Resume (ADR-061). A worker that cannot be suspended or frozen
// (not enough free host RAM, a kernel that does not finish within
// suspend.LockTimeout, a driver without the API) is killed, as before; its
// last checkpoint stays recoverable.
func (s *Server) Pause(now bool, by string) PauseResult {
	seq := s.decidePause()
	s.events.publish(pb.Event_KIND_PAUSED, "the Owner paused GPU sharing; queued work resumes later")
	s.audit.Write(audit.Record{Identity: "owner", Event: "pause", Fields: map[string]any{"now": now, "by": by}})
	if !now {
		return PauseResult{}
	}
	return s.suspendAll(seq, true, "the Owner paused GPU sharing now (pause --now)")
}

// Pause and resume decisions come from the control socket and from the
// monitor's auto-yield, and the work that carries one out (suspending or
// resuming workers) can take seconds. Each decision takes a number in
// order; the work runs under suspendMu, one at a time, and skips a decision
// that a newer opposite one has overtaken. The newest decision always wins,
// whichever order the work runs in.

// decidePause records a pause. New executes are held from now on.
func (s *Server) decidePause() uint64 {
	s.pauseMu.Lock()
	defer s.pauseMu.Unlock()
	s.decision++
	s.lastPause = s.decision
	s.paused.Store(true)
	return s.decision
}

// decideResume records a resume. Execution stays paused until resume(seq)
// has brought suspended workers back.
func (s *Server) decideResume() uint64 {
	s.pauseMu.Lock()
	defer s.pauseMu.Unlock()
	s.decision++
	s.lastResume = s.decision
	return s.decision
}

// overtaken says whether a decision newer than seq has replaced it: a
// pause for a resume, a resume for a pause.
func (s *Server) overtaken(seq uint64, resume bool) bool {
	s.pauseMu.Lock()
	defer s.pauseMu.Unlock()
	if resume {
		return s.lastPause > seq
	}
	return s.lastResume > seq
}

// PauseResult is what `reflopd pause --now` reports.
type PauseResult struct {
	Suspended int      `json:"suspended"`
	Frozen    int      `json:"frozen,omitempty"`
	Killed    int      `json:"killed"`
	Notes     []string `json:"notes,omitempty"`
}

// suspendAll carries out the pause decision seq: it suspends every running
// GPU session. With kill, a session that cannot be suspended is ended
// (pause --now); without, it keeps running paused (auto-yield). It does
// nothing when a resume came after seq.
func (s *Server) suspendAll(seq uint64, kill bool, why string) PauseResult {
	s.suspendMu.Lock()
	defer s.suspendMu.Unlock()
	var res PauseResult
	if s.overtaken(seq, false) {
		return res
	}
	// From now until resume, new GPU sessions are refused and uploads are
	// held: the Owner took the GPU's memory back (ADR-183).
	s.reclaimed.Store(true)
	sessions := s.allSessions()
	procMem, smiOK := gpu.ProcessMemory()
	headroom := uint64(0)
	if m, err := rails.Memory(); err == nil {
		using := s.workersMemory()
		if b := rails.WorkerBudget(s.cfg().Rails, m, using); b > using {
			headroom = b - using
		}
	}
	type job struct {
		sess *Session
		pid  int
	}
	var jobs []job
	end := func(sess *Session, reason string) {
		if !kill {
			return
		}
		res.Killed++
		res.Notes = append(res.Notes, fmt.Sprintf("session %s of %q: killed (%s)", sess.hex()[:8], s.shown(sess.Identity.Name), reason))
		s.audit.Write(audit.Record{Identity: sess.Identity.Name, ID: sess.Identity.ID, Session: sess.hex(), Event: "killed",
			Fields: map[string]any{"reason": why + ": " + reason}})
		go sess.close("killed by the Owner (pause --now): " + reason)
	}
	for _, sess := range sessions {
		sess.mu.Lock()
		done := sess.suspended || sess.closed
		sess.mu.Unlock()
		if done || sess.worker == nil {
			continue
		}
		if sess.Device.GPU == nil {
			if !kill {
				continue // auto-yield frees the GPU: a CPU session keeps running, paused
			}
			// It holds no GPU memory: stop it where it is instead of
			// ending it.
			sess.mu.Lock()
			sess.suspended, sess.frozen = true, true
			sess.mu.Unlock()
			if err := sess.worker.Freeze(true); err != nil {
				sess.mu.Lock()
				sess.suspended, sess.frozen = false, false
				sess.mu.Unlock()
				_ = sess.worker.Freeze(false)
				end(sess, "could not freeze it: "+firstLine(err.Error()))
				continue
			}
			res.Frozen++
			s.audit.Write(audit.Record{Identity: sess.Identity.Name, ID: sess.Identity.ID, Session: sess.hex(),
				Event: "frozen", Fields: map[string]any{"by": why}})
			s.logf("session %s of %q frozen until resume (CPU)", sess.hex()[:8], s.shown(sess.Identity.Name))
			continue
		}
		pid := sess.worker.PID()
		need := procMem[pid]
		switch {
		case !smiOK:
			end(sess, "nvidia-smi could not report its GPU memory")
		case need+need/8 > headroom:
			end(sess, fmt.Sprintf("suspending needs %s of host RAM; %s is free above the RAM floor",
				config.Bytes(need), config.Bytes(headroom)))
		default:
			headroom -= need + need/8
			jobs = append(jobs, job{sess, pid})
		}
	}
	type outcome struct {
		sess *Session
		err  error
	}
	results := make(chan outcome, len(jobs))
	for _, j := range jobs {
		go func(j job) {
			sess := j.sess
			// Mark first: the watchdog must not count the time the lock
			// waits for a kernel, and no request should start meanwhile.
			sess.mu.Lock()
			sess.suspended = true
			sess.mu.Unlock()
			// Its GPU memory is about to move into its host RAM: lift the
			// worker's own limit (the headroom was reserved above).
			_ = sess.worker.SetMemoryMax(0)
			err := sess.worker.WithPID(s.suspendHelper(sess).Suspend)
			results <- outcome{sess, err}
		}(j)
	}
	for range jobs {
		o := <-results
		if o.err == nil {
			res.Suspended++
			s.audit.Write(audit.Record{Identity: o.sess.Identity.Name, ID: o.sess.Identity.ID, Session: o.sess.hex(),
				Event: "suspended", Fields: map[string]any{"by": why}})
			s.logf("session %s of %q suspended: its GPU memory is in host RAM until resume", o.sess.hex()[:8], s.shown(o.sess.Identity.Name))
			continue
		}
		o.sess.mu.Lock()
		o.sess.suspended = false
		o.sess.mu.Unlock()
		s.logf("session %s: suspend failed: %v", o.sess.hex()[:8], o.err)
		if errors.Is(o.err, suspend.ErrLockTimeout) || errors.Is(o.err, suspend.ErrUnsupported) {
			end(o.sess, o.err.Error())
			continue
		}
		// Unknown driver state: the worker may be locked. End it either way.
		res.Killed++
		res.Notes = append(res.Notes, fmt.Sprintf("session %s of %q: killed (suspend failed: %v)", o.sess.hex()[:8], s.shown(o.sess.Identity.Name), o.err))
		go o.sess.close("suspend failed: " + firstLine(o.err.Error()))
	}
	if res.Suspended > 0 {
		s.events.publish(pb.Event_KIND_SUSPENDED, "the Owner needs the GPU now: your session's GPU memory was moved to "+
			"host RAM and comes back when sharing resumes")
	}
	if res.Frozen > 0 {
		s.events.publish(pb.Event_KIND_SUSPENDED, "the Owner paused sharing now: CPU sessions are frozen and continue "+
			"where they stopped when sharing resumes")
	}
	return res
}

func (s *Server) suspendHelper(sess *Session) suspend.Helper {
	h := suspend.Helper{Python: s.runtime.PythonBin()}
	if sess.Device.GPU != nil {
		h.GPUUUID = sess.Device.GPU.UUID
	}
	return h
}

// resumeWorker thaws a frozen worker or moves a suspended worker's memory
// back to the GPU (a variable for tests).
var resumeWorker = func(s *Server, sess *Session, frozen bool) error {
	if frozen {
		return sess.worker.Freeze(false)
	}
	return sess.worker.WithPID(s.suspendHelper(sess).Resume)
}

// resumeSuspended brings suspended workers back before held work is
// released. s.suspendMu is held, so no suspend is in flight.
func (s *Server) resumeSuspended() {
	var wg sync.WaitGroup
	for _, sess := range s.allSessions() {
		sess.mu.Lock()
		sus := sess.suspended && !sess.closed
		sess.mu.Unlock()
		if !sus {
			continue
		}
		wg.Add(1)
		go func(sess *Session) {
			defer wg.Done()
			sess.mu.Lock()
			frozen := sess.frozen
			sess.mu.Unlock()
			err := resumeWorker(s, sess, frozen)
			sess.mu.Lock()
			sess.suspended, sess.frozen = false, false
			now := time.Now()
			for _, r := range sess.routes {
				r.start = now // the watchdog does not count the suspension
			}
			sess.mu.Unlock()
			if err != nil {
				s.logf("session %s: resume failed: %v", sess.hex()[:8], err)
				sess.close("could not resume after a suspend: " + firstLine(err.Error()))
				return
			}
			s.audit.Write(audit.Record{Identity: sess.Identity.Name, ID: sess.Identity.ID, Session: sess.hex(), Event: "resumed"})
		}(sess)
	}
	wg.Wait()
}

// Resume brings suspended workers back and releases queued work.
func (s *Server) Resume(by string) { s.resumeSharing(s.decideResume(), by) }

// resumeSharing carries out the resume decision seq. It waits for a suspend in
// flight (ADR-030: a suspended worker comes back, it is not ended) and does
// nothing when a pause came after seq. Each session's held requests are
// released on their own goroutine: a worker that does not read must not
// hold up the others or the caller.
func (s *Server) resumeSharing(seq uint64, by string) {
	s.suspendMu.Lock()
	stale := s.overtaken(seq, true)
	if !stale {
		s.resumeSuspended()
		s.pauseMu.Lock()
		if stale = s.lastPause > seq; !stale {
			s.paused.Store(false)
			s.reclaimed.Store(false)
		}
		s.pauseMu.Unlock()
	}
	s.suspendMu.Unlock()
	s.audit.Write(audit.Record{Identity: "owner", Event: "resume", Fields: map[string]any{"by": by, "superseded": stale}})
	if stale {
		return
	}
	s.events.publish(pb.Event_KIND_RESUMED, "GPU sharing resumed")
	for _, sess := range s.allSessions() {
		go sess.release()
	}
}

// Kill terminates sessions matching an identity name or session id prefix.
func (s *Server) Kill(target, why string) int {
	return s.kill(why, s.killMatch(target, false))
}

// minSessionPrefix is the shortest session id prefix `reflopd kill` takes:
// as many characters as `reflopd status` prints. Shorter hex strings are
// also Guest names (a, b1, cafe), and would match every 16th session.
const minSessionPrefix = 8

// killMatch is which sessions `reflopd kill target` ends. A target that
// names a Guest reaches that Guest's sessions only: by its name (every
// GPU, ADR-062), as the Owner sees one identity (alice@gpu0, ADR-101), or
// as it is stored. Any other target is a session id prefix of at least
// minSessionPrefix characters. With namesOnly, never a session id.
func (s *Server) killMatch(target string, namesOnly bool) func(*Session) bool {
	switch {
	case target == "":
		return func(*Session) bool { return false }
	case namesOnly || s.namesAGuest(target):
		return func(sess *Session) bool { return s.isGuest(sess.Identity.Name, target) }
	case len(target) < minSessionPrefix || !isHex(target):
		return func(*Session) bool { return false }
	}
	return func(sess *Session) bool { return strings.HasPrefix(sess.hex(), target) }
}

func (s *Server) isGuest(name, target string) bool {
	return auth.OfGuest(name, target) || s.shown(name) == target
}

// namesAGuest says whether target is the name of a paired identity (revoked
// ones too) or of a running session's identity.
func (s *Server) namesAGuest(target string) bool {
	if target == "" {
		return false
	}
	if s.ids != nil {
		for _, id := range s.ids.List() {
			if s.isGuest(id.Name, target) {
				return true
			}
		}
	}
	for _, sess := range s.allSessions() {
		if s.isGuest(sess.Identity.Name, target) {
			return true
		}
	}
	return false
}

func isHex(t string) bool {
	return t != "" && strings.Trim(t, "0123456789abcdef") == ""
}

func (s *Server) kill(why string, match func(*Session) bool) int {
	n := 0
	for _, sess := range s.allSessions() {
		if match(sess) {
			s.audit.Write(audit.Record{Identity: sess.Identity.Name, ID: sess.Identity.ID, Session: sess.hex(), Event: "killed",
				Fields: map[string]any{"reason": why}})
			go sess.closeFinal(why)
			n++
		}
	}
	return n
}

// ControlClient talks to a running daemon.
func ControlClient(layout paths.Layout, req ControlRequest, timeout time.Duration) (ControlResponse, error) {
	c, err := net.DialTimeout("unix", layout.ControlSocket(), 2*time.Second)
	if err != nil {
		return ControlResponse{}, fmt.Errorf("reflopd is not running (%w)", err)
	}
	defer c.Close()
	if err := daemonIsOwn(c, layout); err != nil {
		return ControlResponse{}, err
	}
	c.SetDeadline(time.Now().Add(timeout))
	if err := json.NewEncoder(c).Encode(req); err != nil {
		return ControlResponse{}, err
	}
	var resp ControlResponse
	if err := json.NewDecoder(c).Decode(&resp); err != nil {
		return resp, err
	}
	if !resp.OK {
		return resp, errors.New(resp.Error)
	}
	return resp, nil
}

func bridgeStdio(layout paths.Layout, identityID string, stdin io.Reader, stdout io.Writer) error {
	// The Guest reads these errors through ssh: they name no directory or
	// uid of the Owner's.
	c, err := net.DialTimeout("unix", filepath.Join(layout.Run, "bridge.sock"), 5*time.Second)
	if err != nil {
		return errors.New("reflopd is not running on this host; its Owner can check with `reflopd status`")
	}
	defer c.Close()
	if err := daemonIsOwn(c, layout); err != nil {
		return errors.New("refusing to use the reflopd socket on this host: another user may run it; " +
			"its Owner can check with `reflopd status`")
	}
	if _, err := fmt.Fprintf(c, "reflop-bridge 1 %s\n", identityID); err != nil {
		return err
	}
	done := make(chan struct{}, 2)
	go func() { io.Copy(c, stdin); c.(*net.UnixConn).CloseWrite(); done <- struct{}{} }()
	go func() { io.Copy(stdout, c); done <- struct{}{} }()
	<-done
	return nil
}
