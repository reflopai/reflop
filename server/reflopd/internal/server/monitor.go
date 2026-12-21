// SPDX-License-Identifier: Apache-2.0

package server

import (
	"context"
	"io/fs"
	"maps"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/server/reflopd/internal/audit"
	"github.com/reflopai/reflop/server/reflopd/internal/rails"
	"github.com/reflopai/reflop/server/reflopd/internal/store"
)

// monitor enforces the host-RAM and disk rails, session TTLs, the optional watchdog
// and the optional auto-yield.
func (s *Server) monitor(ctx context.Context) {
	tick := time.NewTicker(500 * time.Millisecond)
	defer tick.Stop()
	var lastYield, lastSweep time.Time
	for {
		select {
		case <-ctx.Done():
			return
		case <-tick.C:
		}
		if time.Since(lastSweep) > time.Hour {
			lastSweep = time.Now()
			go s.store.SweepStale(store.UploadTTL) // abandoned uploads (L4)
			go s.sweepCheckpoints()
		}
		s.ramRail()
		s.diskRail()
		s.retryPending(ctx)
		s.reapDetached()
		s.watchdog()
		cfg := s.cfg()
		if cfg.Yield.Auto && time.Since(lastYield) >= time.Duration(cfg.Yield.Interval) {
			lastYield = time.Now()
			s.autoYield()
		} else if !cfg.Yield.Auto && s.yielding.Load() {
			s.yielding.Store(false)
			go s.resumeSharing(s.decideResume(), "auto-yield off")
		}
	}
}

// minWorkerMemory is the smallest memory limit reflopd sets (shared or per
// worker), so a nearly full machine never gets a limit of zero.
const minWorkerMemory = 64 << 20

// workerHeadroom is the memory all workers together may still add.
func workerHeadroom(budget, using uint64) uint64 {
	if budget > using {
		return budget - using
	}
	return 0
}

// workerLimit is a worker's own memory.max: what it uses plus the pool's
// free headroom, less a margin. A worker that grows into the margin hits its
// own limit, so the kernel kills that worker, not whichever worker is
// biggest when the shared limit is reached (issue #16). Without the margin
// the two limits coincide, and anything another worker adds before the next
// tick (500 ms) makes the shared limit fail first. One worker alone can still
// take most of the pool in one allocation, and all of it step by step, since
// the limit follows its use every tick. A suspended worker has no limit of
// its own (0): suspending moves its GPU memory into its host RAM, which
// suspendAll has already checked against the headroom.
func workerLimit(own, headroom uint64, suspended bool) uint64 {
	if suspended {
		return 0
	}
	margin := min(max(headroom/8, workerLimitMargin), headroom)
	return max(own+headroom-margin, minWorkerMemory)
}

// workerLimitMargin is the least of the pool's free headroom kept out of
// every worker's own limit (see workerLimit).
const workerLimitMargin = 32 << 20

// setWorkerLimits gives every worker its own limit (see workerLimit).
func (s *Server) setWorkerLimits(headroom uint64) {
	for _, sess := range s.allSessions() {
		sess.mu.Lock()
		w, suspended := sess.worker, sess.suspended
		sess.mu.Unlock()
		if w == nil {
			continue
		}
		_ = w.SetMemoryMax(workerLimit(w.Memory(), headroom, suspended))
	}
}

// ramRail keeps the host RAM floor available for the Owner (§9.6).
func (s *Server) ramRail() {
	m, err := rails.Memory()
	if err != nil {
		// Fail closed (L5): with no reading, workers may not grow, and
		// spawnWorker refuses new ones.
		if s.ramErrLogged.CompareAndSwap(false, true) {
			s.logf("host RAM rail: %v; freezing worker memory and refusing new sessions", err)
		}
		if s.cg != nil {
			s.cg.SetMemoryMax(max(s.workersMemory(), minWorkerMemory))
			s.setWorkerLimits(0)
		}
		return
	}
	s.ramErrLogged.Store(false)
	r := s.cfg().Rails
	using := s.workersMemory()
	budget := rails.WorkerBudget(r, m, using)
	// RAM checkpoints go before any worker is limited or killed (ADR-061).
	// With a cgroup, workersMemory includes their pages; without, add them.
	ramUsing := using
	if s.cg == nil {
		s.ramMu.Lock()
		ramUsing += s.ramHeld
		s.ramMu.Unlock()
	}
	if s.trimRAMCheckpoints(rails.WorkerBudget(r, m, ramUsing), sub64(m.Available, rails.RAMFloor(r, m.Total))) > 0 {
		if s.cg == nil {
			return // freed now; look again next tick before killing anything
		}
		using = s.workersMemory()
	}
	if s.cg != nil {
		if ceiling := m.Total - rails.RAMFloor(r, m.Total); ceiling > 512<<20 {
			s.cg.SetDaemonMemoryMax(ceiling)
		}
		// The kernel enforces it: an over-budget worker is OOM-killed inside
		// its own cgroup, never the Owner's processes.
		s.cg.SetMemoryMax(max(budget, minWorkerMemory))
		s.setWorkerLimits(workerHeadroom(budget, using))
		return
	}
	if m.Available >= rails.RAMFloor(r, m.Total) {
		return
	}
	// No cgroup: kill the largest worker.
	sessions := s.allSessions()
	sort.Slice(sessions, func(i, j int) bool { return sessions[i].worker.Memory() > sessions[j].worker.Memory() })
	if len(sessions) > 0 && sessions[0].worker.Memory() > 0 {
		victim := sessions[0]
		s.audit.Write(audit.Record{Identity: victim.Identity.Name, ID: victim.Identity.ID, Session: victim.hex(),
			Event: "rail_hit", Fields: map[string]any{"rail": "host_ram", "available": m.Available}})
		s.logf("host RAM floor reached (%d MiB available): killing session %s of %q", m.Available>>20, victim.hex()[:8], s.shown(victim.Identity.Name))
		go victim.close("host memory safety rail")
	}
}

// scratchAllowance is what a worker's scratch directory may hold while the
// disk is under its floor: CUDA's JIT cache (CUDA_CACHE_MAXSIZE, 256 MiB by
// default) and the TunableOp file fit with room to spare.
var scratchAllowance = scratchUse{bytes: 1 << 30, files: 100_000}

type scratchUse struct{ bytes, files uint64 }

// diskRail keeps the disk free floor against what workers write to their
// scratch directories (§9.6). RLIMIT_FSIZE bounds one file only, so a worker
// could otherwise fill the disk with many. While the scratch filesystem is
// under the floor, each session whose scratch holds more than
// scratchAllowance ends, and its scratch is removed with it. The floor is
// checked every tick with one statfs; scratch is walked only under it.
func (s *Server) diskRail() {
	below, err := rails.BelowFloor(s.cfg().Rails, s.layout.Scratch)
	if err != nil {
		// Fail closed: with no reading, look for a worker over its allowance.
		if s.diskErrLogged.CompareAndSwap(false, true) {
			s.logf("disk rail: %v; checking every worker's scratch use", err)
		}
		below = true
	} else {
		s.diskErrLogged.Store(false)
	}
	if !below || !s.diskWalk.CompareAndSwap(false, true) {
		return
	}
	go func() {
		// Until the sessions are closed and their scratch removed, so the
		// next tick does not walk and close them again.
		defer s.diskWalk.Store(false)
		for _, v := range overScratch(s.allSessions(), s.layout.SessionScratch, scratchAllowance) {
			sess, use := v.sess, v.use
			s.audit.Write(audit.Record{Identity: sess.Identity.Name, ID: sess.Identity.ID, Session: sess.hex(),
				Event: "rail_hit", Fields: map[string]any{"rail": "disk", "scratch_bytes": use.bytes, "scratch_files": use.files}})
			s.logf("disk free floor reached: session %s of %q holds over %d MiB or %d files in scratch; ending it",
				sess.hex()[:8], s.shown(sess.Identity.Name), scratchAllowance.bytes>>20, scratchAllowance.files)
			sess.close("disk safety rail")
		}
	}()
}

type scratchHit struct {
	sess *Session
	use  scratchUse
}

// overScratch returns the sessions whose scratch directory holds more than
// limit: allocated blocks (not file sizes, so sparse files cost nothing and
// preallocated ones count) or directory entries.
func overScratch(sessions []*Session, dir func(string) string, limit scratchUse) []scratchHit {
	var out []scratchHit
	for _, sess := range sessions {
		if use, over := scratchUsage(dir(sess.hex()), limit); over {
			out = append(out, scratchHit{sess, use})
		}
	}
	return out
}

// scratchUsage walks dir until its use passes limit.
func scratchUsage(dir string, limit scratchUse) (scratchUse, bool) {
	var u scratchUse
	over := false
	_ = filepath.WalkDir(dir, func(_ string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		u.files++
		if fi, err := d.Info(); err == nil {
			if st, ok := fi.Sys().(*syscall.Stat_t); ok {
				u.bytes += uint64(st.Blocks) * 512
			}
		}
		if u.bytes > limit.bytes || u.files > limit.files {
			over = true
			return filepath.SkipAll
		}
		return nil
	})
	return u, over
}

func (s *Server) reapDetached() {
	ttl := time.Duration(s.cfg().Session.TTL)
	for _, sess := range s.allSessions() {
		sess.mu.Lock()
		expired := sess.conn == nil && !sess.detached.IsZero() && time.Since(sess.detached) > ttl
		sess.mu.Unlock()
		if expired {
			go sess.close("session expired after disconnect")
		}
	}
}

func (s *Server) watchdog() {
	for _, sess := range s.allSessions() {
		q := s.quota(sess.Identity.Name)
		if q.ExecuteWallMS == 0 {
			continue
		}
		limit := time.Duration(q.ExecuteWallMS) * time.Millisecond
		sess.mu.Lock()
		if sess.suspended || sess.stalled {
			// Suspended by the Owner, or copying a checkpoint that fills
			// the GPU (ADR-061): its executes are not running.
			sess.mu.Unlock()
			continue
		}
		over := false
		for _, r := range sess.routes {
			if r.kind == "execute" && time.Since(r.start) > limit {
				over = true
			}
		}
		sess.mu.Unlock()
		if over {
			s.audit.Write(audit.Record{Identity: sess.Identity.Name, ID: sess.Identity.ID, Session: sess.hex(),
				Event: "watchdog", Fields: map[string]any{"limit_ms": q.ExecuteWallMS}})
			go sess.close("execute exceeded the Owner's wall-clock quota (CUDA kernels cannot be preempted)")
		}
	}
}

// autoYield pauses Guests while non-reflop processes use the GPU (§9.7).
// It runs on the monitor goroutine, so the slow parts (suspending and
// resuming workers, releasing held work) run on their own goroutines; the
// decision numbers keep them in order (control.go).
func (s *Server) autoYield() {
	busy := s.foreignGPUProcesses()
	switch {
	case busy && !s.yielding.Load():
		s.yielding.Store(true)
		seq := s.decidePause()
		s.events.publish(pb.Event_KIND_YIELDING, "the Owner is using the GPU; Guest work is paused")
		s.audit.Write(audit.Record{Identity: "owner", Event: "yield", Fields: map[string]any{"busy": true}})
		if s.cfg().Yield.Suspend {
			// Owner option (ADR-030): also give the GPU memory back. A
			// session that cannot be suspended stays paused, not killed.
			go s.suspendAll(seq, false, "auto-yield")
		}
	case !busy && s.yielding.Load():
		s.yielding.Store(false)
		go s.resumeSharing(s.decideResume(), "auto-yield")
	}
}

// computePIDs lists the pids of the GPU's compute processes (nvidia-smi; a
// variable for tests).
var computePIDs = func() ([]int, bool) {
	out, err := exec.Command("nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader").Output()
	if err != nil {
		return nil, false
	}
	var pids []int
	for _, f := range strings.Fields(string(out)) {
		if pid, err := strconv.Atoi(strings.TrimSpace(f)); err == nil {
			pids = append(pids, pid)
		}
	}
	return pids, true
}

func (s *Server) foreignGPUProcesses() bool {
	pids, ok := computePIDs()
	if !ok {
		return false
	}
	// Workers still starting are ours too: otherwise a Guest that opens
	// sessions in a loop would look like the Owner using the GPU.
	s.mu.Lock()
	ours := maps.Clone(s.starting)
	s.mu.Unlock()
	if ours == nil {
		ours = map[int]bool{}
	}
	for _, sess := range s.allSessions() {
		ours[sess.worker.PID()] = true
	}
	for _, pid := range pids {
		if !ours[pid] {
			return true
		}
	}
	return false
}

// bucket is a simple token bucket for the optional upload-bandwidth quota,
// one per identity, shared by its connections. throttle charges n bytes and
// sleeps until the identity is back under its rate.
type bucket struct {
	mu   sync.Mutex
	last time.Time
	debt float64
}

func (s *Server) throttle(id string, n, rate uint64) {
	s.mu.Lock()
	b := s.throttles[id]
	if b == nil {
		b = &bucket{last: time.Now()}
		s.throttles[id] = b
	}
	s.mu.Unlock()
	b.mu.Lock()
	now := time.Now()
	b.debt -= now.Sub(b.last).Seconds() * float64(rate)
	if b.debt < 0 {
		b.debt = 0
	}
	b.last = now
	b.debt += float64(n)
	wait := time.Duration(b.debt / float64(rate) * float64(time.Second))
	b.mu.Unlock()
	if wait > 0 {
		time.Sleep(wait)
	}
}
