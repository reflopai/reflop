// SPDX-License-Identifier: Apache-2.0

// Package supervisor spawns, watches and kills sandboxed workers: one
// process per (identity, session), invariant I5.
package supervisor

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
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"golang.org/x/sys/unix"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/pkg/wire"
	"github.com/reflopai/reflop/server/reflopd/internal/cgroup"
	"github.com/reflopai/reflop/server/reflopd/internal/sandbox"
)

// Spec describes one worker.
type Spec struct {
	Name        string // cgroup / log name (session hex)
	Python      string // runtime interpreter
	RuntimeDir  string
	WorkerDir   string // directory holding the reflop_worker package
	Scratch     string
	GPUUUIDs    []string // exposed GPUs; empty = CPU only
	DeviceNodes []string
	WSL         bool
	Init        *pb.WorkerInit

	UserNS          bool
	CG              *cgroup.Manager
	MaxPIDs         uint32
	MemoryMax       uint64 // the worker cgroup's own memory.max (0: none)
	RequireLandlock bool
	FSize           uint64
	ExtraRules      []sandbox.PathRule
	MaxFrame        uint32
	ReadyTimeout    time.Duration
	Log             func(format string, args ...any)
	// TestProbe, when non-empty, runs reflop_worker's isolation probe mode
	// instead of the server loop (test builds only; see tests/security/isolation).
	TestProbe string
}

// Worker is a running worker process.
type Worker struct {
	Spec   Spec
	cmd    *exec.Cmd
	ctrl   *net.UnixConn
	fdpass *net.UnixConn
	cg     *cgroup.Worker
	r      *wire.Reader
	w      *wire.Writer

	Ready  *pb.WorkerReady
	Report sandbox.HelperReport

	done    chan struct{}
	mu      sync.Mutex
	exited  bool         // the process has exited (not yet reaped, maybe): no more signals by number
	pidMu   sync.RWMutex // held (read) by WithPID; the reaper takes it before marking exited
	exitErr error
	killed  string
	// oomKilled is read from the cgroup before Done closes; the cgroup is
	// removed right after, so ExitReason cannot read it then.
	oomKilled bool
	stderr    []string
}

// TuningLoadFile is the name of the worker's TunableOp load file in its
// scratch directory (sandbox.FDTuning).
const TuningLoadFile = "tunableop-load.csv"

// WorkerRules is the Landlock policy for workers (PLAN.md §4.3, §9.4).
// Everything not listed, the Owner's home included, is denied.
func WorkerRules(runtimeDir, scratch string, devices []string, wsl bool) []sandbox.PathRule {
	var ro uint64 = sandbox.AccessRead
	var rx uint64 = sandbox.AccessRead | sandbox.AccessExec
	rules := []sandbox.PathRule{
		{Path: runtimeDir, Access: rx},
		{Path: scratch, Access: sandbox.AccessScratch},
		// Shared libraries: glibc and the NVIDIA driver's user-space libs.
		{Path: "/usr/lib", Access: rx, Optional: true},
		{Path: "/usr/lib64", Access: rx, Optional: true},
		{Path: "/lib", Access: rx, Optional: true},
		{Path: "/lib64", Access: rx, Optional: true},
		{Path: "/usr/local/lib", Access: rx, Optional: true},
		{Path: "/etc/ld.so.cache", Access: ro, Optional: true},
		{Path: "/etc/localtime", Access: ro, Optional: true},
		// Hardware topology read by glibc, OpenMP and the CUDA driver.
		{Path: "/proc/cpuinfo", Access: ro},
		{Path: "/proc/meminfo", Access: ro},
		{Path: "/proc/stat", Access: ro, Optional: true},
		{Path: "/proc/devices", Access: ro, Optional: true},
		{Path: "/proc/sys/vm/mmap_min_addr", Access: ro, Optional: true},
		{Path: "/proc/sys/vm/max_map_count", Access: ro, Optional: true},
		{Path: "/proc/sys/kernel/osrelease", Access: ro, Optional: true},
		{Path: "/proc/sys/vm/overcommit_memory", Access: ro, Optional: true},
		{Path: "/proc/sys/kernel/numa_balancing", Access: ro, Optional: true},
		{Path: "/proc/driver/nvidia", Access: ro, Optional: true},
		{Path: "/sys/devices/system/cpu", Access: ro, Optional: true},
		{Path: "/sys/devices/system/node", Access: ro, Optional: true},
		{Path: "/sys/fs/cgroup", Access: ro, Optional: true},
		{Path: "/sys/bus/pci", Access: ro, Optional: true},
		{Path: "/sys/devices", Access: ro, Optional: true},
		{Path: "/sys/module/nvidia", Access: ro, Optional: true},
		{Path: "/dev/null", Access: sandbox.AccessRead | sandbox.AccessWrite},
		{Path: "/dev/zero", Access: ro},
		{Path: "/dev/urandom", Access: ro},
	}
	if wsl {
		rules = append(rules, sandbox.PathRule{Path: "/usr/lib/wsl", Access: rx, Optional: true})
	}
	for _, d := range devices {
		rules = append(rules, sandbox.PathRule{Path: d, Access: sandbox.AccessDevice, Optional: true})
	}
	return rules
}

// Env is the worker's complete environment: nothing is inherited from the
// Owner (PLAN.md §4.3 step 1).
func Env(spec Spec) []string {
	env := []string{
		"LANG=C.UTF-8",
		"HOME=" + spec.Scratch,
		"TMPDIR=" + filepath.Join(spec.Scratch, "tmp"),
		"XDG_CACHE_HOME=" + filepath.Join(spec.Scratch, "cache"),
		"CUDA_CACHE_PATH=" + filepath.Join(spec.Scratch, "nvcache"),
		"CUDA_MODULE_LOADING=LAZY",
		"CUDA_DEVICE_ORDER=PCI_BUS_ID",
		"TORCHINDUCTOR_DISABLE=1",
		"PYTORCH_NVML_BASED_CUDA_CHECK=0",
	}
	env = append(env, "CUDA_VISIBLE_DEVICES="+strings.Join(spec.GPUUUIDs, ","))
	env = append(env, "CUBLAS_WORKSPACE_CONFIG=:4096:8")
	if spec.TestProbe != "" {
		env = append(env, "REFLOP_TEST_PROBE="+spec.TestProbe)
	}
	if spec.WSL {
		env = append(env, "LD_LIBRARY_PATH=/usr/lib/wsl/lib")
	}
	return env
}

// Spawn starts a worker and waits for WorkerReady.
func Spawn(ctx context.Context, spec Spec) (*Worker, error) { return SpawnWithFilter(ctx, spec, nil) }

// SpawnWithFilter is Spawn with a seccomp filter built for the worker's pid
// (signals are restricted to the worker itself). If filter returns an
// error, the worker is killed before it receives its configuration.
func SpawnWithFilter(ctx context.Context, spec Spec, filter func(pid int) ([]byte, error)) (*Worker, error) {
	if spec.ReadyTimeout == 0 {
		spec.ReadyTimeout = 3 * time.Minute
	}
	if spec.Log == nil {
		spec.Log = func(string, ...any) {}
	}
	for _, d := range []string{spec.Scratch, filepath.Join(spec.Scratch, "tmp"), filepath.Join(spec.Scratch, "cache")} {
		if err := os.MkdirAll(d, 0o700); err != nil {
			return nil, err
		}
	}
	// Every fd is an *os.File closed on return: the child has its own
	// copies once started, and net.FileConn dups the parent's ends.
	ctrlPair, err := unix.Socketpair(unix.AF_UNIX, unix.SOCK_STREAM|unix.SOCK_CLOEXEC, 0)
	if err != nil {
		return nil, err
	}
	ctrlF := os.NewFile(uintptr(ctrlPair[0]), "ctrl-parent")
	childCtrl := os.NewFile(uintptr(ctrlPair[1]), "ctrl")
	defer ctrlF.Close()
	defer childCtrl.Close()
	passPair, err := unix.Socketpair(unix.AF_UNIX, unix.SOCK_SEQPACKET|unix.SOCK_CLOEXEC, 0)
	if err != nil {
		return nil, err
	}
	passF := os.NewFile(uintptr(passPair[0]), "pass-parent")
	childPass := os.NewFile(uintptr(passPair[1]), "pass")
	defer passF.Close()
	defer childPass.Close()
	cfgR, cfgW, err := os.Pipe()
	if err != nil {
		return nil, err
	}
	defer cfgR.Close()
	defer cfgW.Close()
	// The file the worker loads TunableOp results from (ADR-168), in its
	// own scratch directory: a fresh, empty regular file.
	tuning, err := os.OpenFile(filepath.Join(spec.Scratch, TuningLoadFile),
		os.O_RDWR|os.O_CREATE|os.O_TRUNC|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0o600)
	if err != nil {
		return nil, err
	}
	defer tuning.Close()

	// /proc/self/exe is the running binary even if the file on disk was
	// replaced (an upgrade); reflopd's own Landlock rule covers exactly it.
	self := "/proc/self/exe"
	// -I: isolated mode (no environment, user site or cwd on sys.path). The
	// worker package path is fixed by reflopd, never by a Guest.
	boot := bootCode(spec.WorkerDir)
	argv := []string{spec.Python, "-I", "-B", "-c", boot}
	cfg := sandbox.ExecConfig{
		Argv: argv,
		Env:  Env(spec),
		Dir:  spec.Scratch,
		Rules: append(append(WorkerRules(spec.RuntimeDir, spec.Scratch, spec.DeviceNodes, spec.WSL),
			sandbox.PathRule{Path: spec.WorkerDir, Access: sandbox.AccessRead}), spec.ExtraRules...),
		AllowProcSelf:   true,
		RequireLandlock: spec.RequireLandlock,
		NoFile:          8192,
		FSize:           spec.FSize,
	}
	if spec.CG == nil {
		// No cgroup: fall back to RLIMIT_NPROC (counts all of the Owner's
		// processes, so leave headroom above the current count).
		cfg.NProc = uint64(countUserTasks()) + uint64(spec.MaxPIDs)
	}
	stderrR, stderrW, err := os.Pipe()
	if err != nil {
		return nil, err
	}
	defer stderrW.Close()
	devnull, _ := os.Open(os.DevNull)
	defer devnull.Close()
	cmd := &exec.Cmd{
		Path:       self,
		Args:       []string{"reflop-worker", sandbox.HelperArg},
		Env:        []string{},
		Stdin:      devnull,
		Stdout:     devnull,
		Stderr:     stderrW,
		ExtraFiles: []*os.File{childCtrl, childPass, cfgR, tuning}, // fds 3, 4, 5, 6
	}
	attr := &syscall.SysProcAttr{Setpgid: true, Pdeathsig: syscall.SIGKILL}
	var cgw *cgroup.Worker
	var ctrlC, passC net.Conn
	// Until the Worker owns them, an error return kills and reaps the child
	// and releases its cgroup, the stderr pipe and the connections.
	handedOff := false
	defer func() {
		if handedOff {
			return
		}
		if cmd.Process != nil {
			cmd.Process.Kill()
			cmd.Wait()
		}
		if cgw != nil {
			cgw.Remove()
		}
		stderrR.Close()
		for _, c := range []net.Conn{ctrlC, passC} {
			if c != nil {
				c.Close()
			}
		}
	}()
	if spec.CG != nil {
		cgw, err = spec.CG.NewWorker(spec.Name, spec.MaxPIDs, spec.MemoryMax)
		if err != nil {
			return nil, fmt.Errorf("worker cgroup: %w", err)
		}
		attr.UseCgroupFD = true
		attr.CgroupFD = cgw.FD
	}
	if spec.UserNS {
		uid, gid := os.Getuid(), os.Getgid()
		attr.Cloneflags = syscall.CLONE_NEWUSER | syscall.CLONE_NEWNET
		attr.UidMappings = []syscall.SysProcIDMap{{ContainerID: uid, HostID: uid, Size: 1}}
		attr.GidMappings = []syscall.SysProcIDMap{{ContainerID: gid, HostID: gid, Size: 1}}
		attr.GidMappingsEnableSetgroups = false
	}
	cmd.SysProcAttr = attr
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("start worker: %w", err)
	}
	stderrW.Close()
	// An error return from here kills the child before it has its
	// configuration (it is still in the sandbox helper, waiting on fd 5).
	if filter != nil && spec.Init != nil {
		f, err := filter(cmd.Process.Pid)
		if err != nil {
			return nil, err
		}
		spec.Init.SeccompFilter = f
	}
	if spec.Init != nil && spec.Init.RequireSeccomp && len(spec.Init.SeccompFilter) == 0 {
		return nil, errors.New("seccomp is required but no filter was built; not starting the worker")
	}
	if ctrlC, err = net.FileConn(ctrlF); err != nil {
		return nil, err
	}
	if passC, err = net.FileConn(passF); err != nil {
		return nil, err
	}
	b, _ := json.Marshal(cfg)
	cfgW.Write(b)
	cfgW.Close()

	handedOff = true
	w := &Worker{
		Spec: spec, cmd: cmd, ctrl: ctrlC.(*net.UnixConn), fdpass: passC.(*net.UnixConn), cg: cgw,
		done: make(chan struct{}),
	}
	w.r = wire.NewReader(w.ctrl, spec.MaxFrame)
	w.w = wire.NewWriter(w.ctrl, spec.MaxFrame)
	reportCh := make(chan sandbox.HelperReport, 1)
	go w.readStderr(stderrR, reportCh)
	go func() {
		// Wait for the exit without reaping, and mark it under w.mu: until
		// then the worker's pid (and process group) cannot be reused, so a
		// signal by number sent before the mark reaches this worker
		// (ADR-184). Then reap.
		var info unix.Siginfo
		for {
			err := unix.Waitid(unix.P_PID, cmd.Process.Pid, &info, unix.WEXITED|unix.WNOWAIT, nil)
			if err != unix.EINTR {
				break
			}
		}
		w.pidMu.Lock() // a WithPID call in progress finishes first
		w.mu.Lock()
		w.exited = true
		w.mu.Unlock()
		w.pidMu.Unlock()
		w.reap(cmd.Wait(), cgw)
	}()

	if err := w.Send(&pb.WorkerEnvelope{Body: &pb.WorkerEnvelope_Init{Init: spec.Init}}); err != nil {
		w.Kill("init failed")
		return nil, w.failure(fmt.Errorf("send init: %w", err))
	}
	if spec.TestProbe != "" {
		return w, nil // the probe runs after the sandbox is complete, then exits
	}
	type res struct {
		env *pb.WorkerEnvelope
		err error
	}
	ch := make(chan res, 1)
	go func() { e, err := w.Recv(); ch <- res{e, err} }()
	select {
	case r := <-ch:
		if r.err != nil {
			w.Kill("startup failed")
			return nil, w.failure(r.err)
		}
		switch b := r.env.Body.(type) {
		case *pb.WorkerEnvelope_Ready:
			w.Ready = b.Ready
			// Fail closed (SEC_SWEEP M2): a worker that reports no seccomp
			// when it is required never serves a Guest.
			if spec.Init != nil && spec.Init.RequireSeccomp && !b.Ready.GetSandbox().GetSeccomp() {
				w.Kill("seccomp missing")
				return nil, w.failure(errors.New("the worker started without its seccomp filter although seccomp is required"))
			}
		case *pb.WorkerEnvelope_Fatal:
			w.Kill("startup failed")
			return nil, w.failure(errors.New(b.Fatal.Message))
		default:
			w.Kill("protocol error")
			return nil, errors.New("worker sent an unexpected message before ready")
		}
	case <-time.After(spec.ReadyTimeout):
		w.Kill("startup timeout")
		return nil, w.failure(errors.New("worker did not become ready in time"))
	case <-ctx.Done():
		w.Kill("cancelled")
		return nil, ctx.Err()
	}
	// The helper wrote its report before it executed the worker, so it is in
	// the pipe by now: wait for the stderr reader to deliver it rather than
	// return a zero report (the self-test checks it at once, GH#367).
	select {
	case rep := <-reportCh:
		w.mu.Lock()
		w.Report = rep
		w.mu.Unlock()
	case <-time.After(5 * time.Second):
		w.Spec.Log("worker %s: no sandbox report from the helper", w.Spec.Name)
	}
	return w, nil
}

func (w *Worker) failure(err error) error {
	<-w.done
	w.mu.Lock()
	defer w.mu.Unlock()
	tail := w.stderr
	if len(tail) > 20 {
		tail = tail[len(tail)-20:]
	}
	if len(tail) == 0 {
		return err
	}
	return fmt.Errorf("%w\nworker output:\n  %s", err, strings.Join(tail, "\n  "))
}

// bootCode is the worker's `python -c` program. The package directory goes
// in as hex and is decoded with os.fsdecode, so any path reaches sys.path
// byte for byte (Go's %q is not a Python literal for every string).
func bootCode(workerDir string) string {
	return fmt.Sprintf("import os, sys; sys.path.insert(0, os.fsdecode(bytes.fromhex(%q))); "+
		"from reflop_worker.main import main; main()", hex.EncodeToString([]byte(workerDir)))
}

// What reflopd keeps and logs of a worker's stderr (ADR-187): a worker is
// not trusted to keep it small. The honest worker cuts its messages to
// 2000 characters.
const (
	// maxStderrLine caps one stderr line; the rest of a longer line is dropped.
	maxStderrLine = 4 << 10
	// maxStderrTail is how many bytes of the latest lines are kept for
	// error reports (OutputTail).
	maxStderrTail      = 64 << 10
	maxStderrTailLines = 200
	// stderrLogLines lines are logged per stderrLogWindow; the rest are
	// counted, and the count is logged when the window ends.
	stderrLogLines  = 200
	stderrLogWindow = 10 * time.Second
)

// readStderr logs the worker's stderr. Only the first sandbox report counts:
// the helper writes it before it executes the worker, so a later line that
// looks like a report came from the worker itself and is logged as output.
func (w *Worker) readStderr(r *os.File, report chan<- sandbox.HelperReport) {
	defer r.Close()
	br := bufio.NewReaderSize(r, 64<<10)
	seen := false
	var logged, skipped int
	window := stderrNow()
	defer func() {
		if skipped > 0 {
			w.Spec.Log("worker %s: %d stderr lines not logged (over %d per %s)", w.Spec.Name, skipped, stderrLogLines, stderrLogWindow)
		}
	}()
	for {
		line, err := readLine(br, maxStderrLine)
		if err != nil && line == "" {
			return
		}
		if rep, ok := sandbox.ParseReport(line); ok && !seen {
			seen = true
			select {
			case report <- rep:
			default:
			}
			w.mu.Lock()
			w.Report = rep
			w.mu.Unlock()
			if rep.Error != "" {
				w.Spec.Log("worker %s sandbox: %s", w.Spec.Name, rep.Error)
			}
		} else {
			w.mu.Lock()
			w.stderr = keepTail(append(w.stderr, line), maxStderrTail)
			w.mu.Unlock()
			if now := stderrNow(); now.Sub(window) >= stderrLogWindow {
				if skipped > 0 {
					w.Spec.Log("worker %s: %d stderr lines not logged (over %d per %s)", w.Spec.Name, skipped, stderrLogLines, stderrLogWindow)
				}
				logged, skipped, window = 0, 0, now
			}
			if logged < stderrLogLines {
				logged++
				w.Spec.Log("worker %s: %s", w.Spec.Name, line)
			} else {
				skipped++
			}
		}
		if err != nil {
			return
		}
	}
}

// readLine reads one line without its line ending, keeping at most max
// bytes of it; the rest of a longer line is read and dropped, so one long
// line never stops the reader (which would leave the worker writing into a
// closed pipe).
func readLine(br *bufio.Reader, max int) (string, error) {
	var buf []byte
	cut := false
	for {
		frag, err := br.ReadSlice('\n')
		if room := max - len(buf); room > 0 {
			if len(frag) > room {
				frag, cut = frag[:room], true
			}
			buf = append(buf, frag...)
		} else if len(frag) > 0 {
			cut = true
		}
		if err == bufio.ErrBufferFull {
			continue
		}
		line := strings.TrimRight(string(buf), "\r\n")
		if cut {
			line += " [line cut]"
		}
		return line, err
	}
}

// NewPipe returns a Worker without a process that writes to w and reads
// from r. Tests use it in place of a spawned worker; only Send, Recv and
// Done work.
func NewPipe(r io.Reader, w io.Writer) *Worker {
	return &Worker{r: wire.NewReader(r, 64<<20), w: wire.NewWriter(w, 64<<20), done: make(chan struct{})}
}

// Send writes one envelope.
func (w *Worker) Send(e *pb.WorkerEnvelope) error { return w.w.Write(e) }

// SendEncoded writes an envelope already encoded after a 4-byte gap for the
// frame header (reflopd forwards client bodies without decoding them).
func (w *Worker) SendEncoded(b []byte) error { return w.w.WriteEncoded(b) }

// Recv reads one envelope.
func (w *Worker) Recv() (*pb.WorkerEnvelope, error) {
	e := &pb.WorkerEnvelope{}
	if err := w.r.Read(e); err != nil {
		return nil, err
	}
	return e, nil
}

// SendFDs passes file descriptors on the fd channel with a tag.
func (w *Worker) SendFDs(tag []byte, fds []int) error {
	rights := unix.UnixRights(fds...)
	_, _, err := w.fdpass.WriteMsgUnix(tag, rights, nil)
	return err
}

// Kill terminates the worker (and its cgroup) with a reason.
func (w *Worker) Kill(reason string) {
	w.mu.Lock()
	if w.killed == "" {
		w.killed = reason
	}
	w.mu.Unlock()
	if w.cg != nil {
		w.cg.Kill()
	}
	if w.cmd.Process != nil {
		// The process group by number only while the worker is unreaped;
		// Process.Kill uses a pidfd.
		w.mu.Lock()
		if !w.exited {
			_ = syscall.Kill(-w.cmd.Process.Pid, syscall.SIGKILL)
		}
		w.mu.Unlock()
		_ = w.cmd.Process.Kill()
	}
}

// reap records how the worker ended and releases what it held. The OOM
// count is read before Done closes and before the cgroup is removed, so
// ExitReason still sees it.
func (w *Worker) reap(err error, cg *cgroup.Worker) {
	oom := cg != nil && cg.OOMKills() > 0
	w.mu.Lock()
	w.exitErr = err
	w.oomKilled = oom
	w.mu.Unlock()
	close(w.done)
	w.ctrl.Close()
	w.fdpass.Close()
	if cg != nil {
		cg.Remove()
	}
}

// ExitGPUTimeout is the exit status of a worker its GPU watchdog ended
// (ADR-184; EXIT_GPU_TIMEOUT in the worker's main.py).
const ExitGPUTimeout = 7

// GPUTimeoutReason is why such a worker ended.
const GPUTimeoutReason = "execute exceeded the Owner's wall-clock quota on the GPU (CUDA kernels cannot be preempted)"

// Done is closed when the process has exited.
func (w *Worker) Done() <-chan struct{} { return w.done }

// ExitReason describes why the worker ended.
func (w *Worker) ExitReason() string {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.killed != "" {
		return w.killed
	}
	if w.oomKilled {
		return "host memory safety rail (OOM in worker cgroup)"
	}
	if ee, ok := w.exitErr.(*exec.ExitError); ok && ee.ExitCode() == ExitGPUTimeout {
		return GPUTimeoutReason
	}
	if w.exitErr != nil {
		return w.exitErr.Error()
	}
	return "exited"
}

// ExitCode is the process exit code after Done (-1 if killed by a signal).
func (w *Worker) ExitCode() int {
	if w.cmd.ProcessState == nil {
		return -1
	}
	return w.cmd.ProcessState.ExitCode()
}

// PID returns the worker pid.
func (w *Worker) PID() int { return w.cmd.Process.Pid }

// ErrExited is WithPID's error for a worker that has already exited.
var ErrExited = errors.New("the worker has exited")

// WithPID runs f with the worker's pid while the worker cannot be reaped,
// so a helper that takes the pid by number (the suspend helper) never acts
// on another process that reused it (ADR-184).
func (w *Worker) WithPID(f func(pid int) error) error {
	w.pidMu.RLock()
	defer w.pidMu.RUnlock()
	w.mu.Lock()
	exited := w.exited
	w.mu.Unlock()
	if exited {
		return ErrExited
	}
	return f(w.cmd.Process.Pid)
}

// Freeze stops (on) or resumes the worker. In its cgroup the kernel freezes
// every thread at once; without one, SIGSTOP and SIGCONT do the same for the
// worker process. A frozen worker keeps its memory and uses no CPU.
func (w *Worker) Freeze(on bool) error {
	if w.cg != nil {
		return w.cg.Freeze(on, 5*time.Second)
	}
	sig := unix.SIGCONT
	if on {
		sig = unix.SIGSTOP
	}
	return w.cmd.Process.Signal(sig) // by pidfd: never another process
}

// SetMemoryMax sets the worker's own host memory limit (0: none). Without a
// cgroup it does nothing.
func (w *Worker) SetMemoryMax(bytes uint64) error {
	if w.cg == nil {
		return nil
	}
	return w.cg.SetMemoryMax(bytes)
}

// Memory returns host memory used by the worker.
func (w *Worker) Memory() uint64 {
	if w.cg != nil {
		return w.cg.MemoryCurrent()
	}
	return rss(w.cmd.Process.Pid)
}

// OutputTail returns recent worker stderr lines.
func (w *Worker) OutputTail() []string {
	w.mu.Lock()
	defer w.mu.Unlock()
	return append([]string(nil), w.stderr...)
}

func rss(pid int) uint64 {
	b, err := os.ReadFile("/proc/" + strconv.Itoa(pid) + "/smaps_rollup")
	if err != nil {
		b, err = os.ReadFile("/proc/" + strconv.Itoa(pid) + "/status")
		if err != nil {
			return 0
		}
	}
	for _, l := range strings.Split(string(b), "\n") {
		if v, ok := strings.CutPrefix(l, "Rss:"); ok {
			return parseKB(v)
		}
		if v, ok := strings.CutPrefix(l, "VmRSS:"); ok {
			return parseKB(v)
		}
	}
	return 0
}

func parseKB(v string) uint64 {
	f := strings.Fields(v)
	if len(f) == 0 {
		return 0
	}
	n, _ := strconv.ParseUint(f[0], 10, 64)
	return n * 1024
}

func countUserTasks() int {
	uid := strconv.Itoa(os.Getuid())
	ents, _ := os.ReadDir("/proc")
	n := 0
	for _, e := range ents {
		if _, err := strconv.Atoi(e.Name()); err != nil {
			continue
		}
		b, err := os.ReadFile("/proc/" + e.Name() + "/status")
		if err != nil {
			continue
		}
		var owner, threads string
		for _, l := range strings.Split(string(b), "\n") {
			if v, ok := strings.CutPrefix(l, "Uid:"); ok {
				if f := strings.Fields(v); len(f) > 0 {
					owner = f[0]
				}
			}
			if v, ok := strings.CutPrefix(l, "Threads:"); ok {
				threads = strings.TrimSpace(v)
			}
		}
		if owner == uid {
			t, _ := strconv.Atoi(threads)
			n += t
		}
	}
	return n
}

// UserNSAvailable probes whether unprivileged user+network namespaces can
// be created. The answer depends on the kernel and its settings, not just the
// distribution: with Ubuntu 24.04's AppArmor restriction on, `unshare -Urn`
// fails, but this probe (the parent writes the ID maps) can still succeed.
func UserNSAvailable() bool {
	cmd := exec.Command("/proc/self/exe", "__userns-probe")
	cmd.Env = []string{}
	uid, gid := os.Getuid(), os.Getgid()
	cmd.SysProcAttr = &syscall.SysProcAttr{
		Cloneflags:                 syscall.CLONE_NEWUSER | syscall.CLONE_NEWNET,
		UidMappings:                []syscall.SysProcIDMap{{ContainerID: uid, HostID: uid, Size: 1}},
		GidMappings:                []syscall.SysProcIDMap{{ContainerID: gid, HostID: gid, Size: 1}},
		GidMappingsEnableSetgroups: false,
	}
	return cmd.Run() == nil
}

// stderrNow is the stderr reader's clock (tests set it).
var stderrNow = time.Now

// keepTail drops the oldest lines until the rest hold at most max bytes,
// each line counted with its newline (so empty lines cost too) and with at
// most maxStderrTailLines lines.
func keepTail(lines []string, max int) []string {
	n := 0
	for i := len(lines) - 1; i >= 0; i-- {
		if n += len(lines[i]) + 1; n > max || len(lines)-i > maxStderrTailLines {
			return append([]string(nil), lines[i+1:]...)
		}
	}
	return lines
}
