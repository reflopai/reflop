// SPDX-License-Identifier: Apache-2.0

package server

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"os"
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
	"github.com/reflopai/reflop/server/reflopd/internal/supervisor"
)

// monitor enforces the host-RAM and disk rails, session TTLs, the optional
// watchdog and the optional auto-yield.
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
		s.audit.Flush(false)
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
	if !s.belowDiskFloor() || !s.diskWalk.CompareAndSwap(false, true) {
		return
	}
	go func() {
		// Until the scratch of each session ended is removed, so the next
		// tick does not walk and end it again.
		defer s.diskWalk.Store(false)
		for _, v := range overScratch(s.allSessions(), s.layout.SessionScratch, scratchAllowance) {
			// An earlier session's scratch may have freed enough.
			if !s.belowDiskFloor() {
				return
			}
			sess, use := v.sess, v.use
			s.audit.Write(audit.Record{Identity: sess.Identity.Name, ID: sess.Identity.ID, Session: sess.hex(),
				Event: "rail_hit", Fields: map[string]any{"rail": "disk", "scratch_bytes": use.bytes, "scratch_files": use.files}})
			s.logf("disk free floor reached: session %s of %q holds over %d MiB or %d files in scratch; ending it",
				sess.hex()[:8], s.shown(sess.Identity.Name), scratchAllowance.bytes>>20, scratchAllowance.files)
			// The rail reclaims the space itself, so whichever goroutine ends
			// the session, and however slowly its client reads the error,
			// the next floor reading sees it freed.
			if w := sess.worker; w != nil {
				w.Kill("disk safety rail")
				<-w.Done()
			}
			removeScratch(s.layout.SessionScratch(sess.hex()))
			go sess.close("disk safety rail")
		}
	}()
}

// belowDiskFloor reads the scratch filesystem. Without a reading it fails
// closed: under the floor, so workers over their allowance still end.
func (s *Server) belowDiskFloor() bool {
	below, err := rails.BelowFloor(s.cfg().Rails, s.layout.Scratch)
	if err != nil {
		if s.diskErrLogged.CompareAndSwap(false, true) {
			s.logf("disk rail: %v; checking every worker's scratch use", err)
		}
		return true
	}
	s.diskErrLogged.Store(false)
	return below
}

// scratchBatch is how many entries a scratch walk reads from a directory at
// once: a worker can make a directory of millions.
const scratchBatch = 256

// walkScratch visits dir and everything under it, depth first, without
// following symlinks. A directory is visited before it is read, so visit
// can make it readable. visit gets lstat's result, or the error that kept an
// entry from being read (a missing entry is skipped), and returns false to
// stop the walk; walkScratch then returns false too.
func walkScratch(dir string, visit func(path string, st *syscall.Stat_t, err error) bool) bool {
	var st syscall.Stat_t
	if err := syscall.Lstat(dir, &st); err != nil {
		return errors.Is(err, fs.ErrNotExist) || visit(dir, nil, err)
	}
	if !visit(dir, &st, nil) {
		return false
	}
	if st.Mode&syscall.S_IFMT != syscall.S_IFDIR {
		return true
	}
	f, err := os.Open(dir)
	if err != nil {
		return errors.Is(err, fs.ErrNotExist) || visit(dir, nil, err)
	}
	defer f.Close()
	for {
		names, err := f.Readdirnames(scratchBatch)
		for _, n := range names {
			if !walkScratch(filepath.Join(dir, n), visit) {
				return false
			}
		}
		if err == io.EOF {
			return true
		}
		if err != nil {
			return visit(dir, nil, err)
		}
	}
}

// removeScratch deletes a session's scratch directory once its worker has
// exited. The worker may have made directories without read or write
// permission (mkdir takes a mode; only chmod is filtered): make each usable
// before reading it, so nothing it wrote stays on disk.
func removeScratch(dir string) {
	walkScratch(dir, func(p string, st *syscall.Stat_t, err error) bool {
		if err == nil && st.Mode&syscall.S_IFMT == syscall.S_IFDIR {
			os.Chmod(p, 0o700)
		}
		return true
	})
	os.RemoveAll(dir)
}

// namesInode reports whether path names the inode numbered ino (decimal).
func namesInode(path, ino string) bool {
	var st syscall.Stat_t
	return syscall.Lstat(path, &st) == nil && strconv.FormatUint(st.Ino, 10) == ino
}

type scratchHit struct {
	sess *Session
	use  scratchUse
}

// overScratch returns the sessions whose scratch holds more than limit:
// what its directory holds (scratchUsage) plus the files from it the worker
// holds open after unlinking them (heldUsage).
func overScratch(sessions []*Session, dir func(string) string, limit scratchUse) []scratchHit {
	var out []scratchHit
	for _, sess := range sessions {
		d := dir(sess.hex())
		use, over := scratchUsage(d, limit)
		if !over && sess.worker != nil {
			var held scratchUse
			err := sess.worker.WithPID(func(pid int) error {
				var err error
				held, over, err = heldUsage(fmt.Sprintf("/proc/%d", pid), d)
				return err
			})
			switch {
			case errors.Is(err, supervisor.ErrExited):
			case err != nil:
				over = true // fail closed: what it holds cannot be read
			default:
				use.bytes += held.bytes
				use.files += held.files
				over = over || use.bytes > limit.bytes || use.files > limit.files
			}
		}
		if over {
			out = append(out, scratchHit{sess, use})
		}
	}
	return out
}

// scratchUsage walks dir until its use passes limit: allocated blocks (not
// file sizes, so sparse files cost nothing and preallocated ones count; a
// file with several links once) and directory entries. An entry it cannot
// read counts as over the limit (a worker may make a directory without
// read permission); a missing dir is empty.
func scratchUsage(dir string, limit scratchUse) (scratchUse, bool) {
	var u scratchUse
	over := false
	linked := map[uint64]bool{} // inodes with more than one link, already charged
	walkScratch(dir, func(_ string, st *syscall.Stat_t, err error) bool {
		if err != nil {
			over = true
			return false
		}
		u.files++
		if st.Nlink <= 1 || st.Mode&syscall.S_IFMT == syscall.S_IFDIR || !linked[st.Ino] {
			if st.Nlink > 1 && st.Mode&syscall.S_IFMT != syscall.S_IFDIR {
				linked[st.Ino] = true
			}
			u.bytes += uint64(st.Blocks) * 512
		}
		if u.bytes > limit.bytes || u.files > limit.files {
			over = true
			return false
		}
		return true
	})
	return u, over
}

// inScratch reports whether path (as /proc prints it, " (deleted)" removed)
// lies under dir.
func inScratch(path, dir string) bool {
	return strings.HasPrefix(path, dir+"/")
}

// heldUsage counts the files from dir that the process at procDir holds
// open after unlinking them: the walk does not see them, but they keep their
// blocks until closed. Their last path tells them apart from store files
// (datasets) the worker was passed: a worker cannot move a file out of its
// scratch. A deleted file from dir that the process still maps counts as
// over: its blocks cannot be read from the mapping. memfds are on other
// filesystems and count against the RAM rail.
func heldUsage(procDir, dir string) (u scratchUse, over bool, err error) {
	if _, err := os.Lstat(dir); err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return u, false, nil
		}
		return u, false, err
	}
	entries, err := os.ReadDir(filepath.Join(procDir, "fd"))
	if err != nil {
		return u, false, err
	}
	seen := map[uint64]bool{} // inodes: several descriptors may share one file
	for _, e := range entries {
		fdPath := filepath.Join(procDir, "fd", e.Name())
		var st syscall.Stat_t
		if syscall.Stat(fdPath, &st) != nil {
			continue // closed meanwhile
		}
		if st.Nlink != 0 || st.Mode&syscall.S_IFMT != syscall.S_IFREG || seen[st.Ino] {
			continue
		}
		if l, err := os.Readlink(fdPath); err != nil || !inScratch(strings.TrimSuffix(l, " (deleted)"), dir) {
			continue
		}
		seen[st.Ino] = true
		u.bytes += uint64(st.Blocks) * 512
		u.files++
	}
	maps, err := os.ReadFile(filepath.Join(procDir, "maps"))
	if err != nil {
		return u, false, err
	}
	for _, line := range strings.Split(string(maps), "\n") {
		// address perms offset dev inode path. The path is the rest of the
		// line from its first "/" (the fields before it hold none); the
		// kernel prints a newline in it as \012.
		f := strings.Fields(line)
		i := strings.IndexByte(line, '/')
		if len(f) < 7 || i < 0 || f[len(f)-1] != "(deleted)" {
			continue
		}
		printed := line[i:]
		trimmed := strings.TrimSuffix(printed, " (deleted)")
		if !inScratch(trimmed, dir) {
			continue
		}
		// A live file may be named "x (deleted)", or "x\012" literally: the
		// mapping is of a deleted file only if no reading of its printed
		// path still names its inode.
		live := false
		for _, p := range []string{printed, trimmed, unescapeNL(printed), unescapeNL(trimmed)} {
			if namesInode(p, f[4]) {
				live = true
				break
			}
		}
		if !live {
			return u, true, nil
		}
	}
	return u, false, nil
}

// unescapeNL undoes the kernel's escaping of a newline in a printed path.
func unescapeNL(p string) string { return strings.ReplaceAll(p, `\012`, "\n") }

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
