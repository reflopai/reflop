// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"context"
	"errors"
	"fmt"
	"log"
	"net"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/spf13/cobra"

	"github.com/reflopai/reflop/server/reflopd/internal/auth"
	"github.com/reflopai/reflop/server/reflopd/internal/cgroup"
	"github.com/reflopai/reflop/server/reflopd/internal/config"
	"github.com/reflopai/reflop/server/reflopd/internal/gpu"
	"github.com/reflopai/reflop/server/reflopd/internal/paths"
	"github.com/reflopai/reflop/server/reflopd/internal/runtime"
	"github.com/reflopai/reflop/server/reflopd/internal/sandbox"
	"github.com/reflopai/reflop/server/reflopd/internal/server"
)

const unitName = "reflopd.service"

type serveFlags struct {
	listen     []string
	gpus       []string
	variant    string
	weak       bool
	stdio      bool
	identity   string
	runDir     string
	foreground bool
	noSandbox  bool
}

func serveCmd() *cobra.Command {
	var f serveFlags
	cmd := &cobra.Command{
		Use:   "serve",
		Short: "Run the daemon in the foreground (used by the service unit)",
		Long: `Run reflopd in the foreground. ` + "`reflopd up`" + ` runs this as a systemd user
service; use it directly to watch logs or in containers without systemd.

  reflopd serve --listen 100.64.0.1:7460      bind a Tailscale address
  reflopd serve --stdio --identity <id>       SSH pipe mode (forced command only)`,
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error { return runServe(f) },
	}
	cmd.Flags().StringSliceVar(&f.listen, "listen", nil, "address to listen on (repeatable); default 127.0.0.1:7460")
	cmd.Flags().StringSliceVar(&f.gpus, "gpu", nil, "physical GPU index or UUID to serve (repeatable)")
	cmd.Flags().StringVar(&f.variant, "variant", "", "runtime variant (cu132, cu126, cpu)")
	cmd.Flags().BoolVar(&f.weak, "accept-weak-isolation", false, "serve Guests even if Landlock or seccomp is unavailable (dangerous)")
	cmd.Flags().BoolVar(&f.stdio, "stdio", false, "SSH pipe mode: speak the protocol on stdin/stdout")
	cmd.Flags().StringVar(&f.identity, "identity", "", "SSH pipe mode: the identity id this key belongs to")
	cmd.Flags().StringVar(&f.runDir, "run-dir", "", "SSH pipe mode: the daemon's run directory, written by invite")
	cmd.Flags().BoolVar(&f.noSandbox, "no-self-sandbox", false, "do not apply Landlock/seccomp to reflopd itself (debugging)")
	return cmd
}

// serveArgv is the command line that re-executes this process as
// `reflopd serve` with the same settings. `reflopd up --foreground` (and
// --no-service) also ends in runServe; re-executing os.Args there ran all of
// `up` again (detection, runtime check, self-test, invite) once per re-exec.
func serveArgv(f serveFlags) []string {
	argv := []string{os.Args[0], "serve"}
	for _, a := range f.listen {
		argv = append(argv, "--listen="+a)
	}
	for _, g := range f.gpus {
		argv = append(argv, "--gpu="+g)
	}
	if f.variant != "" {
		argv = append(argv, "--variant="+f.variant)
	}
	if f.weak {
		argv = append(argv, "--accept-weak-isolation")
	}
	if f.noSandbox {
		argv = append(argv, "--no-self-sandbox")
	}
	return argv
}

// refuseRoot stops reflopd from serving as root (ADR-186): its workers would
// run as uid 0 in their user namespace, with every capability there and
// root's standing toward the GPU driver and other processes. Level 1 drops to
// the reflop user before it gets here (main.go), so euid 0 means level 0.
func refuseRoot(euid int) error {
	if euid != 0 {
		return nil
	}
	return exitWith(ExitUnsafe, errors.New("reflopd does not serve as root: its workers would run as root. "+
		"Run it as a normal user (level 0), or install the system service with `sudo reflopd install --system` (level 1)"))
}

func runServe(f serveFlags) error {
	if err := refuseRoot(os.Geteuid()); err != nil {
		return err
	}
	l, err := layout()
	if err != nil {
		return err
	}
	if f.stdio {
		return runStdio(l, f.identity, f.runDir)
	}
	if f.runDir != "" {
		return exitWith(ExitUsage, errors.New("--run-dir is only for --stdio"))
	}
	cfg, err := config.Load(l.ConfigFile(), filepath.Join(l.State, "settings.json"))
	if err != nil {
		return err
	}
	listen := cfg.Listen
	if len(f.listen) > 0 {
		listen = f.listen
	}
	// Get a delegated cgroup for the worker safety rails when running from
	// a terminal (the systemd unit already has Delegate=yes).
	if os.Getenv("REFLOP_SCOPED") == "" && os.Getenv("REFLOP_NO_SCOPE") == "" && systemdUser() {
		if path, err := exec.LookPath("systemd-run"); err == nil {
			args := append([]string{path, "--user", "--scope", "--quiet", "--collect", "-p", "Delegate=yes", "--"}, serveArgv(f)...)
			env := append(os.Environ(), "REFLOP_SCOPED=1")
			if err := syscall.Exec(path, args, env); err != nil {
				fmt.Fprintf(os.Stderr, "reflopd: systemd-run: %v (continuing without a delegated cgroup)\n", err)
			}
		}
	}
	if err := l.Ensure(); err != nil {
		return err
	}
	// Compile the bytecode of a runtime installed before reflopd 0.4.5 and
	// unpack the worker package before the daemon confines itself (its
	// Landlock domain keeps the runtime tree read-only).
	for _, inst := range runtime.List(l.Runtime) {
		if inst.Marker.Bytecode >= runtime.BytecodeVersion {
			continue
		}
		fmt.Fprintf(os.Stderr, "reflopd: compiling runtime %s's Python bytecode once (workers start faster)\n", inst.Marker.ID)
		if _, err := runtime.EnsureBytecode(context.Background(), inst); err != nil {
			fmt.Fprintf(os.Stderr, "reflopd: runtime %s: %v (workers start without it)\n", inst.Marker.ID, err)
		}
	}
	if _, err := runtime.EnsureWorker(l.Runtime); err != nil {
		return fmt.Errorf("worker package: %w", err)
	}
	if os.Getenv(sandbox.DaemonSandboxEnv) == "" && !f.noSandbox {
		if err := sandbox.ReexecSandboxed(daemonRules(l), listenPorts(listen), serveArgv(f)); err != nil {
			// Part of the sandbox may already apply to this thread only; a
			// daemon half inside it is worse than none, so stop.
			if errors.Is(err, sandbox.ErrPartlySandboxed) {
				return fmt.Errorf("could not sandbox the daemon itself: %w (start with --no-self-sandbox to run without it)", err)
			}
			fmt.Fprintf(os.Stderr, "reflopd: could not sandbox the daemon itself: %v\n", err)
		}
	}
	logger := log.New(os.Stderr, "reflopd: ", log.LstdFlags)
	srv, err := server.New(server.Options{Layout: l, AcceptWeakIsolation: f.weak, Log: logger, Listen: f.listen,
		GPUs: f.gpus, RuntimeVariant: f.variant})
	if err != nil {
		return err
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	if err := srv.Prepare(ctx); err != nil {
		return err
	}
	if err := srv.Listen(); err != nil {
		return err
	}
	// Through a temp file and rename: never follows a link at the pid file's path.
	if err := config.WriteFileAtomic(l.PIDFile(), []byte(strconv.Itoa(os.Getpid())+"\n"), 0o600); err != nil {
		logger.Printf("pid file: %v", err)
	}
	defer os.Remove(l.PIDFile())
	hup := make(chan os.Signal, 1)
	signal.Notify(hup, syscall.SIGHUP)
	go func() {
		for range hup {
			if err := srv.Reload(); err != nil {
				logger.Printf("reload: %v", err)
			}
		}
	}()
	fp := srv.Fingerprint()
	logger.Printf("ready; server key %x", fp[:8])
	if m := sandbox.MissingLayers(); len(m) > 0 {
		if srv.AcceptsWeakIsolation() {
			logger.Printf("WARNING: serving Guests with weak isolation: this kernel lacks %s (--accept-weak-isolation)", strings.Join(m, " and "))
		} else {
			logger.Printf("refusing Guest sessions: this kernel lacks %s (see `reflopd doctor`, or --accept-weak-isolation)", strings.Join(m, " and "))
		}
	}
	return srv.Serve(ctx)
}

// daemonRules is reflopd's own Landlock policy: system files read-only,
// its own directories read-write, the Owner's home otherwise denied.
func daemonRules(l paths.Layout) []sandbox.PathRule {
	var ro uint64 = sandbox.AccessRead
	var rx uint64 = sandbox.AccessRead | sandbox.AccessExec
	var rw uint64 = sandbox.AccessAll
	rules := []sandbox.PathRule{
		{Path: "/usr", Access: rx, Optional: true}, {Path: "/lib", Access: rx, Optional: true},
		{Path: "/lib64", Access: rx, Optional: true}, {Path: "/bin", Access: rx, Optional: true},
		{Path: "/sbin", Access: rx, Optional: true}, {Path: "/opt", Access: rx, Optional: true},
		// /proc is writable in the daemon's outer domain only so workers can
		// write their own /proc/<pid> (their inner domain allows nothing else).
		{Path: "/etc", Access: ro, Optional: true}, {Path: "/proc", Access: ro | sandbox.AccessWrite},
		{Path: "/sys", Access: ro, Optional: true},
		{Path: "/dev", Access: sandbox.AccessDevice | sandbox.AccessRead, Optional: true},
		{Path: l.Runtime, Access: rx}, {Path: l.Config, Access: rw}, {Path: l.State, Access: rw},
		{Path: l.Run, Access: rw}, {Path: l.Scratch, Access: rw},
	}
	if exe, err := os.Executable(); err == nil {
		rules = append(rules, sandbox.PathRule{Path: exe, Access: rx})
	}
	if self, err := cgroup.Self(); err == nil && os.Getenv("REFLOP_SCOPED") != "" {
		rules = append(rules, sandbox.PathRule{Path: self, Access: rw, Optional: true})
	}
	if l.System {
		rules = append(rules, sandbox.PathRule{Path: "/var/lib/reflop", Access: rw, Optional: true})
	}
	return rules
}

func listenPorts(addrs []string) []uint16 {
	var out []uint16
	for _, a := range addrs {
		_, p, err := net.SplitHostPort(a)
		if err != nil {
			continue
		}
		n, err := strconv.Atoi(p)
		if err == nil && n > 0 && n < 65536 {
			out = append(out, uint16(n))
		}
	}
	return out
}

func delegated() bool {
	self, err := cgroup.Self()
	if err != nil {
		return false
	}
	if filepath.Base(self) == "daemon" {
		self = filepath.Dir(self)
	}
	return cgroup.Delegated(self) == nil
}

func systemdUser() bool {
	if _, err := exec.LookPath("systemctl"); err != nil {
		return false
	}
	return exec.Command("systemctl", "--user", "show-environment").Run() == nil
}

// userService reports whether the reflopd user unit manages this daemon. The
// unit always serves the default home, so a REFLOP_HOME daemon never touches it.
func userService() bool {
	return os.Getenv("REFLOP_HOME") == "" && systemdUser()
}

// runStdio is SSH pipe mode (PLAN.md §15.4).
func runStdio(l paths.Layout, identity, runDir string) error {
	if len(identity) != 32 {
		return exitWith(ExitUsage, errors.New("--stdio requires --identity <32 hex chars>"))
	}
	// The forced command ignores what the client asked to run, except the
	// one value the reflop client sends.
	if oc, ok := os.LookupEnv("SSH_ORIGINAL_COMMAND"); ok && oc != "" && oc != "reflop-stdio" {
		return exitWith(ExitUsage, errors.New("this key can only be used by the reflop client"))
	}
	run, err := stdioRunDir(runDir, l.Run)
	if err != nil {
		// The Guest reads this through ssh: the directory stays out of it.
		return exitWith(ExitUsage, errors.New("the forced command's --run-dir is not valid; its Owner should invite this Guest again"))
	}
	l.Run = run
	return server.ServeStdio(l, identity, os.Stdin, os.Stdout)
}

// stdioRunDir picks where SSH pipe mode looks for the daemon's bridge
// socket. sshd's session can resolve a different run directory than the
// daemon (another XDG_RUNTIME_DIR, or none), so invite writes the daemon's
// own into the forced command (ADR-092). That one is used while it has the
// socket; when it does not, for example after the Owner moved the daemon to
// a systemd user session, the resolved one is. Both come from the Owner's
// authorized_keys and environment, never from the Guest.
func stdioRunDir(recorded, resolved string) (string, error) {
	if recorded == "" {
		return resolved, nil
	}
	if !filepath.IsAbs(recorded) || filepath.Clean(recorded) != recorded {
		return "", fmt.Errorf("--run-dir must be a clean absolute path, not %q", recorded)
	}
	if fi, err := os.Stat(filepath.Join(recorded, "bridge.sock")); err == nil && fi.Mode()&os.ModeSocket != 0 {
		return recorded, nil
	}
	if fi, err := os.Stat(filepath.Join(resolved, "bridge.sock")); err == nil && fi.Mode()&os.ModeSocket != 0 {
		return resolved, nil
	}
	return recorded, nil
}

func upCmd() *cobra.Command {
	var variant, invite string
	var foreground, noService, weak bool
	var listen, gpuSelectors []string
	cmd := &cobra.Command{
		Use:   "up",
		Short: "Set up and start reflopd (first run: fetch the runtime, self-test, print an invite)",
		Long: `Bring reflopd up without root:

  1. detect the GPU, driver and kernel sandbox features
  2. fetch the pinned compute runtime (CPython + PyTorch, SHA-256 verified)
  3. run the self-test (a sandboxed worker on every device)
  4. start serving as a systemd user service (or in the foreground)
  5. on first run, print a one-time invite code

Everything lives under your user (~/.local/share/reflop, ~/.config/reflop).`,
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			out := cmd.OutOrStdout()
			if err := refuseRoot(os.Geteuid()); err != nil {
				return err
			}
			l, err := layout()
			if err != nil {
				return err
			}
			if err := l.Ensure(); err != nil {
				return err
			}
			inf := gpu.Detect()
			describeHost(out, inf)
			cfg, err := config.Load(l.ConfigFile(), settingsPath(l))
			if err != nil {
				return err
			}
			selected, err := gpu.Select(inf, gpuSelectors, cfg.Devices.CUDA)
			if err != nil {
				return exitWith(ExitUsage, err)
			}
			var gpuUUIDs []string
			if len(gpuSelectors) != 0 {
				for _, g := range selected.GPUs {
					uuid := g.StableUUID()
					if uuid == "" {
						return fmt.Errorf("GPU %d has no detectable hardware UUID", g.Index)
					}
					gpuUUIDs = append(gpuUUIDs, uuid)
				}
			}
			lock, err := runtime.Load()
			if err != nil {
				return err
			}
			runtimeVariant := variant
			if runtimeVariant == "" {
				runtimeVariant = os.Getenv("REFLOP_RUNTIME_VARIANT")
			}
			choice, err := lock.Choose(selected, runtimeVariant)
			if err != nil {
				return err
			}
			if choice.Variant == "cpu" && len(gpuUUIDs) > 0 {
				return exitWith(ExitUsage, errors.New("the selected GPUs cannot be served with the CPU runtime"))
			}
			flags := serveFlags{listen: listen, weak: weak, gpus: gpuUUIDs, variant: runtimeVariant}
			for _, w := range choice.Warn {
				fmt.Fprintf(out, "  note: %s\n", w)
			}
			fmt.Fprintf(out, "runtime: %s (%s)\n", choice.Variant, choice.Reason)
			ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
			defer stop()
			inst, err := lock.Install(ctx, l.Runtime, choice.Variant, func(f string, a ...any) {
				fmt.Fprintf(out, "  "+f+"\n", a...)
			})
			if err != nil {
				return fmt.Errorf("runtime install: %w", err)
			}
			fmt.Fprintf(out, "runtime ready: %s\n", inst.Marker.ID)
			if m := sandbox.MissingLayers(); !weak && len(m) > 0 {
				return exitWith(ExitUnsafe, fmt.Errorf("this kernel lacks %s; reflopd will not serve Guests without the full worker sandbox (see `reflopd doctor`, or --accept-weak-isolation)", strings.Join(m, " and ")))
			}
			fmt.Fprintln(out, "self-test:")
			skipped, err := runSelftest(ctx, out, server.Options{Layout: l, AcceptWeakIsolation: weak,
				GPUs: flags.gpus, RuntimeVariant: flags.variant}, false)
			if err != nil {
				return fmt.Errorf("self-test failed: %w", err)
			}
			if len(skipped) > 0 {
				// A full GPU is the Owner's own use, not a fault: serve the
				// devices that passed, and the GPU once memory frees up.
				fmt.Fprintln(out, "  note: starting anyway; the GPU is served once its memory is free (`reflopd status` shows it)")
			}
			first := false
			if ids, err := auth.Open(l.Identities()); err == nil && len(ids.List()) == 0 {
				first = true
			}
			useService := !foreground && !noService && userService()
			if useService {
				if err := installUserService(flags); err != nil {
					return err
				}
				fmt.Fprintf(out, "started the %s user service (logs: journalctl --user -u reflopd -f)\n", unitName)
				if err := waitRunning(l, 60*time.Second); err != nil {
					return err
				}
				lingerHint(out)
			}
			if first || invite != "" {
				name := invite
				if name == "" {
					name = "guest"
				}
				if choice.Variant != "cpu" && len(selected.GPUs) > 1 {
					fmt.Fprintf(out, "\nChoose a GPU from `reflopd gpu list` and run:\n\n  reflopd invite --name %s --gpu <index>\n", name)
				} else {
					var target server.GPUView
					if choice.Variant != "cpu" && len(selected.GPUs) == 1 {
						g := selected.GPUs[0]
						target, err = inviteGPU([]server.GPUView{{Index: g.Index, UUID: g.StableUUID(), Name: g.Name}}, "")
						if err != nil {
							fmt.Fprintf(out, "\nNo GPU invite created: %v\n", err)
						}
					}
					if err == nil {
						code, err := makeInvite(l, name, 24*time.Hour, nil, listen, target)
						if err != nil {
							return err
						}
						fmt.Fprintf(out, "\nInvite for %q (one-time, expires in 24h):\n\n  %s\n\nOn the Guest machine: reflop pair <code>\n", name, code)
					}
				}
				if len(listen) == 0 {
					fmt.Fprintln(out, "\nreflopd listens on 127.0.0.1 only. To serve other machines, restart with\n  reflopd up --listen <tailscale-or-lan-ip>:7460")
				}
			}
			if !useService {
				fmt.Fprintln(out, "serving in the foreground (Ctrl-C to stop)")
				return runServe(flags)
			}
			return nil
		},
	}
	cmd.Flags().StringVar(&variant, "variant", "", "force a runtime variant (cu132, cu126, cpu)")
	cmd.Flags().StringVar(&invite, "invite", "", "also create an invite for this name")
	cmd.Flags().StringSliceVar(&gpuSelectors, "gpu", nil, "physical GPU index or UUID to serve (repeatable)")
	cmd.Flags().BoolVar(&foreground, "foreground", false, "serve in this terminal instead of a user service")
	cmd.Flags().BoolVar(&noService, "no-service", false, "never install a systemd user service")
	cmd.Flags().BoolVar(&weak, "accept-weak-isolation", false, "serve Guests even if Landlock or seccomp is unavailable (dangerous)")
	cmd.Flags().StringSliceVar(&listen, "listen", nil, "address(es) to listen on; default 127.0.0.1:7460")
	return cmd
}

func describeHost(out interface{ Write([]byte) (int, error) }, inf gpu.Info) {
	if len(inf.GPUs) == 0 {
		fmt.Fprintln(out, "GPU: none detected (the server CPU will be served)")
	}
	for _, g := range inf.GPUs {
		fmt.Fprintf(out, "GPU %d: %s, %d MiB, compute capability %d.%d\n", g.Index, g.Name, g.MemoryMiB, g.CCMajor, g.CCMinor)
	}
	if inf.Driver != "" {
		kind := "proprietary"
		if inf.Open {
			kind = "open"
		}
		if inf.WSL {
			kind = "WSL2"
		}
		fmt.Fprintf(out, "driver: %s (%s)\n", inf.Driver, kind)
	}
	abi := sandbox.LandlockABI()
	fmt.Fprintf(out, "sandbox: landlock abi %d, seccomp %v\n", abi, sandbox.SeccompAvailable())
	if abi >= 1 && abi < 6 {
		fmt.Fprintf(out, "sandbox: Landlock ABI %d does not scope signals (kernel < 6.12); seccomp alone keeps a worker's signals to itself\n", abi)
	}
}

func installUserService(flags serveFlags) error {
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	exe, _ = filepath.EvalSymlinks(exe)
	args := serveArgv(flags)
	args[0] = exe
	dir := userUnitDir()
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	unit := userUnit(args)
	if err := os.WriteFile(filepath.Join(dir, unitName), []byte(unit), 0o644); err != nil {
		return err
	}
	for _, a := range [][]string{{"daemon-reload"}, {"enable", unitName}, {"restart", unitName}} {
		if out, err := exec.Command("systemctl", append([]string{"--user"}, a...)...).CombinedOutput(); err != nil {
			return fmt.Errorf("systemctl --user %s: %v: %s", strings.Join(a, " "), err, strings.TrimSpace(string(out)))
		}
	}
	return nil
}

// layoutEnv are the variables paths.Resolve reads to place the Config,
// State and Scratch directories. The user's systemd manager does not get
// the ones a shell exports, so the unit repeats them: otherwise the
// service would use a different state directory from the CLI that
// installed it. XDG_RUNTIME_DIR is left to systemd, which sets it.
var layoutEnv = []string{"REFLOP_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME"}

// userUnitDir holds the reflopd.service `reflopd up` installs.
func userUnitDir() string {
	if v := os.Getenv("XDG_CONFIG_HOME"); v != "" {
		return filepath.Join(v, "systemd", "user")
	}
	home, _ := os.UserHomeDir()
	return filepath.Join(home, ".config", "systemd", "user")
}

// userUnit is the reflopd.service of `reflopd up` for ExecStart args.
func userUnit(args []string) string {
	env := "Environment=REFLOP_SCOPED=1"
	for _, k := range layoutEnv {
		v := os.Getenv(k)
		if k == "REFLOP_HOME" && v != "" {
			v, _ = filepath.Abs(v) // as paths.Resolve reads it
		}
		if v != "" && filepath.IsAbs(v) {
			env += "\n" + systemdEnv(k, v)
		}
	}
	return fmt.Sprintf(`# Generated by reflopd up. Edit with care: reflopd up rewrites this file.
[Unit]
Description=reFLOP daemon (reflopd)
After=network-online.target

[Service]
Type=simple
ExecStart=%s
Restart=on-failure
RestartSec=3
# Workers get their own cgroups below this unit (memory and pids rails).
Delegate=yes
NoNewPrivileges=yes
%s

[Install]
WantedBy=default.target
`, quoteArgs(args), env)
}

// quoteArgs writes args as a systemd ExecStart= command line. systemd
// expands %-specifiers and $VAR there, so % and $ are doubled; an argument
// with blanks, quotes or backslashes is quoted.
func quoteArgs(args []string) string {
	out := make([]string, len(args))
	for i, a := range args {
		if strings.ContainsAny(a, " \t\"'\\") {
			a = strconv.Quote(a)
		}
		a = strings.NewReplacer("%", "%%", "$", "$$").Replace(a)
		out[i] = a
	}
	return strings.Join(out, " ")
}

// systemdEnv is an Environment= line setting k to v. systemd expands
// %-specifiers there (not $VAR), and the quotes take C-style escapes.
func systemdEnv(k, v string) string {
	q := strconv.Quote(k + "=" + v)
	return "Environment=" + strings.ReplaceAll(q, "%", "%%")
}

func waitRunning(l paths.Layout, d time.Duration) error {
	deadline := time.Now().Add(d)
	for time.Now().Before(deadline) {
		if _, err := server.ControlClient(l, server.ControlRequest{Cmd: "status"}, 2*time.Second); err == nil {
			return nil
		}
		time.Sleep(500 * time.Millisecond)
	}
	return errors.New("reflopd did not start; see: journalctl --user -u reflopd -n 50")
}

func lingerHint(out interface{ Write([]byte) (int, error) }) {
	u := os.Getenv("USER")
	b, err := exec.Command("loginctl", "show-user", u, "--property=Linger").Output()
	if err == nil && strings.TrimSpace(string(b)) == "Linger=no" {
		fmt.Fprintf(out, "note: reflopd stops when you log out. To keep it running: loginctl enable-linger %s\n", u)
	}
}

func stopCmd() *cobra.Command {
	return &cobra.Command{
		Use:   "stop",
		Short: "Stop the daemon (all sessions end)",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			if userService() && exec.Command("systemctl", "--user", "is-active", "--quiet", unitName).Run() == nil {
				if out, err := exec.Command("systemctl", "--user", "stop", unitName).CombinedOutput(); err != nil {
					return fmt.Errorf("systemctl: %v: %s", err, out)
				}
				fmt.Fprintln(cmd.OutOrStdout(), "stopped")
				return nil
			}
			if err := control("stop", nil, nil); err != nil {
				return err
			}
			fmt.Fprintln(cmd.OutOrStdout(), "stopping")
			return nil
		},
	}
}
