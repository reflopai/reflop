// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/user"
	"path/filepath"
	"slices"
	"sort"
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
	"github.com/reflopai/reflop/server/reflopd/internal/rails"
	"github.com/reflopai/reflop/server/reflopd/internal/runtime"
	"github.com/reflopai/reflop/server/reflopd/internal/sandbox"
	"github.com/reflopai/reflop/server/reflopd/internal/server"
	"github.com/reflopai/reflop/server/reflopd/internal/sshpipe"
	"github.com/reflopai/reflop/server/reflopd/internal/supervisor"
)

func doctorCmd() *cobra.Command {
	return &cobra.Command{
		Use:   "doctor",
		Short: "Explain which protections are active on this machine",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			return runDoctor(cmd.OutOrStdout())
		},
	}
}

// landlockCheck rates the kernel's Landlock ABI for workers. Below ABI 6
// signals are not scoped, so seccomp alone keeps a worker's signals (a SIGIO
// owner included) to itself: one layer where newer kernels have two.
func landlockCheck(r *report, abi int) {
	const unscoped = "signals not scoped (kernel < 6.12): seccomp alone keeps a worker's signals to itself"
	switch {
	case abi >= 6:
		r.ok("Landlock ABI %d: filesystem confined, TCP denied, abstract sockets and signals scoped", abi)
	case abi >= 4:
		r.w("Landlock ABI %d: filesystem confined, TCP denied; %s", abi, unscoped)
	case abi >= 1:
		r.w("Landlock ABI %d: filesystem confined; no network rules (kernel < 6.7); %s", abi, unscoped)
	default:
		r.bad("Landlock unavailable (kernel < 5.13, or disabled: add landlock to the lsm= boot parameter); reflopd refuses Guest sessions unless started with --accept-weak-isolation")
	}
}

// unitCommand is the command line reflopd.service starts with: systemd's
// effective ExecStart (drop-ins included), or, without systemctl, the unit
// file's ExecStart= lines (comments ignored). Empty if there is no unit.
func unitCommand(user bool, file string) string {
	args := []string{"show", "-p", "ExecStart", "--value", unitName}
	if user {
		args = append([]string{"--user"}, args...)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if out, err := exec.CommandContext(ctx, "systemctl", args...).Output(); err == nil && len(out) > 0 {
		// { path=… ; argv[]=/…/reflopd serve --listen=… ; … }
		if _, argv, ok := strings.Cut(string(out), "argv[]="); ok {
			argv, _, _ = strings.Cut(argv, " ;")
			return argv
		}
	}
	b, err := os.ReadFile(file)
	if err != nil {
		return ""
	}
	// Comments go first (a comment ending in a backslash does not continue);
	// then a line ending in a backslash continues on the next one.
	var kept []string
	for _, l := range strings.Split(string(b), "\n") {
		if t := strings.TrimSpace(l); !strings.HasPrefix(t, "#") && !strings.HasPrefix(t, ";") {
			kept = append(kept, l)
		}
	}
	text := strings.ReplaceAll(strings.Join(kept, "\n"), "\\\n", " ")
	var cmd []string
	for _, l := range strings.Split(text, "\n") {
		k, v, ok := strings.Cut(l, "=")
		if !ok || strings.TrimSpace(k) != "ExecStart" {
			continue
		}
		if v = strings.TrimSpace(v); v == "" {
			cmd = nil // an empty assignment resets the list, as in systemd
		} else {
			cmd = append(cmd, v)
		}
	}
	return strings.Join(cmd, "\n")
}

// weakFlagSet reports whether a command line sets --accept-weak-isolation:
// bare, or =value in any form pflag accepts, the last one deciding as in
// pflag. Quotes around an argument are systemd's, not part of it.
func weakFlagSet(cmd string) bool {
	const flag = "--accept-weak-isolation"
	set := false
	for _, a := range strings.Fields(cmd) {
		a = strings.Trim(a, `"'`)
		if a == flag {
			set = true
		} else if v, ok := strings.CutPrefix(a, flag+"="); ok {
			if on, err := strconv.ParseBool(v); err == nil {
				set = on
			}
		}
	}
	return set
}

// weakIsolationCheck shows that the Owner accepted weak isolation, in the
// config or in a service's command line (the flag stays there once `up`
// writes it). It waives only the layers this kernel lacks (ADR-186).
func weakIsolationCheck(r *report, inConfig bool, units map[string]string, missing []string) {
	var where []string
	if inConfig {
		where = append(where, "accept_weak_isolation in reflopd.toml")
	}
	for unit, cmd := range units {
		if weakFlagSet(cmd) {
			where = append(where, "--accept-weak-isolation in "+unit)
		}
	}
	if len(where) == 0 {
		return
	}
	sort.Strings(where)
	if len(missing) > 0 {
		r.w("weak isolation accepted (%s): Guests are served without %s", strings.Join(where, ", "), strings.Join(missing, " and "))
	} else {
		r.info("weak isolation accepted (%s); it has no effect while this kernel has every layer", strings.Join(where, ", "))
	}
}

// switchedOffCheck lists what [ops] in reflopd.toml keeps from Guests
// (GH#389). None of it is a problem: these are the Owner's choices.
func switchedOffCheck(r *report, cfg config.Config) {
	disabled := slices.Clone(cfg.Ops.Disabled)
	slices.Sort(disabled)
	disabled = slices.Compact(disabled)
	groups, hidden := server.SwitchedOff(cfg)
	if len(disabled)+len(groups)+len(hidden) == 0 {
		r.ok("[ops] in reflopd.toml switches nothing off")
		return
	}
	if len(disabled) > 0 {
		r.info("operators switched off (ops.disabled): %s", strings.Join(disabled, ", "))
	}
	for _, g := range groups {
		what := operators(g.Operators)
		if g.OnCPU != g.Operators {
			what += " on a GPU, " + operators(g.OnCPU) + " on the CPU"
		}
		if g.Dtypes {
			what += ", and tensors of its dtypes"
		}
		r.info("group switched off (ops.capabilities): %s (%s)", g.Name, what)
	}
	if len(hidden) > 0 {
		r.info("capabilities hidden from Guests, but not refused (ops.capabilities): %s", strings.Join(hidden, ", "))
	}
}

func operators(n int) string {
	switch n {
	case 0:
		return "no operators"
	case 1:
		return "1 operator"
	}
	return fmt.Sprintf("%d operators", n)
}

type report struct {
	out      io.Writer
	critical int
	warn     int
}

func (r *report) ok(f string, a ...any)   { fmt.Fprintf(r.out, "  ok    "+f+"\n", a...) }
func (r *report) info(f string, a ...any) { fmt.Fprintf(r.out, "  info  "+f+"\n", a...) }
func (r *report) w(f string, a ...any)    { r.warn++; fmt.Fprintf(r.out, "  warn  "+f+"\n", a...) }
func (r *report) bad(f string, a ...any)  { r.critical++; fmt.Fprintf(r.out, "  FAIL  "+f+"\n", a...) }

// rootCheck fails doctor when it runs as root at either level: Level 1
// runs as the reflop user, so root there means `--system` found no such
// user, or REFLOP_SYSTEM=1 was set by hand.
func rootCheck(r *report, system bool, euid int) {
	switch {
	case euid != 0:
	case system:
		r.bad("running as root: level 1 runs as the reflop user; run `sudo reflopd install --system` if that user is missing")
	default:
		r.bad("running as root: run reflopd as a normal user (level 0) or install the system service (level 1)")
	}
}

func runDoctor(out io.Writer) error {
	r := &report{out: out}
	l, err := layout()
	if err != nil {
		return err
	}
	cfg, cfgErr := config.Load(l.ConfigFile(), settingsPath(l))
	if cfgErr != nil {
		r.bad("config: %v", cfgErr)
	}
	level := 0
	if l.System {
		level = 1
	}
	fmt.Fprintf(out, "deployment\n")
	if level == 0 {
		r.info("level 0 (rootless): reflopd and workers run as your user; a sandbox escape would land in your account. `sudo reflopd install --system` moves them to a dedicated account")
	} else {
		r.ok("level 1: dedicated system user, hardened systemd unit")
	}
	rootCheck(r, l.System, os.Geteuid())

	fmt.Fprintf(out, "sandbox layers (workers)\n")
	landlockCheck(r, sandbox.LandlockABI())
	weakIsolationCheck(r, cfg.Sandbox.AcceptWeakIsolation, map[string]string{
		"the user service":   unitCommand(true, filepath.Join(userUnitDir(), unitName)),
		"the system service": unitCommand(false, systemUnit)}, sandbox.MissingLayers())
	if sandbox.SeccompAvailable() {
		r.ok("seccomp-BPF: no exec, no fork, no new sockets, no ptrace/mount/bpf after warm-up")
	} else {
		r.bad("seccomp unavailable (kernel without CONFIG_SECCOMP_FILTER); reflopd refuses Guest sessions unless started with --accept-weak-isolation")
	}
	if supervisor.UserNSAvailable() {
		r.ok("unprivileged user namespaces: workers also get an empty network namespace")
	} else {
		r.info("unprivileged user namespaces are restricted (Ubuntu 24.04 default); seccomp and Landlock cover networking instead")
	}
	if self, err := cgroup.Self(); err == nil {
		if err := cgroup.Delegated(self); err == nil {
			r.ok("cgroup v2 delegated (%s): memory and pids rails are kernel-enforced", self)
		} else if systemdUser() {
			r.info("this shell's cgroup is not delegated; `reflopd serve` asks systemd for a delegated scope, and the user service has Delegate=yes")
		} else {
			r.w("no delegated cgroup and no systemd user manager: rails fall back to RLIMIT_NPROC and memory polling")
		}
	}

	fmt.Fprintf(out, "safety rails\n")
	if u, err := rails.Disk(l.State); err == nil {
		floor := rails.DiskFloor(cfg.Rails, u.Total)
		if u.Free < floor {
			r.w("disk: %s free on the store filesystem, below the %s floor; uploads are refused", humanBytes(u.Free), humanBytes(floor))
		} else {
			r.ok("disk: %s free, floor %s (max of %d%% and %s)", humanBytes(u.Free), humanBytes(floor), cfg.Rails.DiskFreeFloorPercent, cfg.Rails.DiskFreeFloorBytes)
		}
	}
	if m, err := rails.Memory(); err == nil {
		r.ok("host RAM: %s total, floor %s kept available for you", humanBytes(m.Total), humanBytes(rails.RAMFloor(cfg.Rails, m.Total)))
	}

	if cfgErr == nil {
		fmt.Fprintf(out, "operators and capabilities\n")
		switchedOffCheck(r, cfg)
	}

	fmt.Fprintf(out, "hardware and runtime\n")
	inf := gpu.Detect()
	for _, n := range inf.Notes {
		r.info("%s", n)
	}
	for _, g := range inf.GPUs {
		r.ok("GPU %d: %s (cc %d.%d, %d MiB), driver %s", g.Index, g.Name, g.CCMajor, g.CCMinor, g.MemoryMiB, inf.Driver)
	}
	lock, err := runtime.Load()
	if err == nil {
		ch, err := lock.Choose(inf, "")
		if err == nil {
			arch, _ := runtime.Arch()
			if inst, ok := runtime.Find(l.Runtime, lock.ID(ch.Variant, arch)); ok {
				r.ok("runtime %s installed (torch %s, CUDA %s)", inst.Marker.ID, inst.Marker.Torch, orNone(inst.Marker.CUDA))
			} else {
				r.w("runtime %s is not installed: run `reflopd up`", ch.Variant)
			}
			for _, w := range ch.Warn {
				r.info("%s", w)
			}
		}
	}
	if glibc := glibcVersion(); glibc != "" {
		r.info("glibc %s (the runtime needs ≥ 2.28)", glibc)
	}

	fmt.Fprintf(out, "network\n")
	running, err := daemonListens(l)
	unit := unitCommand(true, filepath.Join(userUnitDir(), unitName))
	if l.System {
		unit = unitCommand(false, systemUnit)
	} else if os.Getenv("REFLOP_HOME") != "" {
		unit = "" // the unit serves the default home
	}
	listenCheck(r, running, listenFlags(unit), cfg.Listen)
	switch {
	case err == nil:
		r.ok("the daemon is running")
	case errors.Is(err, os.ErrNotExist), errors.Is(err, syscall.ECONNREFUSED):
		r.info("the daemon is not running (`reflopd up`)")
	default:
		r.w("the daemon did not say where it listens, so the lines above are from its configuration: %v", err)
	}

	fmt.Fprintf(out, "ssh pipe mode\n")
	if ak, err := sshpipe.AuthorizedKeysPath(); err == nil {
		fs, err := sshpipe.Scan(ak)
		if err != nil {
			r.w("cannot read %s: %v", ak, err)
		}
		if len(fs) == 0 {
			r.ok("%s: no unsafe reflop keys", ak)
		}
		for _, f := range fs {
			r.bad("%s line %d: %s", ak, f.Line, f.Msg)
		}
		if n, err := sshpipe.Managed(ak); err == nil && n > 0 || sshGuests(l) || l.System {
			sshdCheck(r, sshpipe.SSHDEnvironment, sshpipe.AddressRules())
		}
		if l.System {
			otherKeysCheck(r, ak)
		}
	}
	fmt.Fprintf(out, "\n%d critical, %d warnings\n", r.critical, r.warn)
	if r.critical > 0 {
		return exitWith(ExitUnsafe, fmt.Errorf("%d critical problem(s)", r.critical))
	}
	return nil
}

// sshGuests reports whether a Guest was invited for ssh. The key line may be
// in another file than the account's own (the guide's level 1 setup). At
// level 1 doctor asks sshd in any case: a line there can outlive its Guest.
func sshGuests(l paths.Layout) bool {
	ids, err := auth.Open(l.Identities())
	if err != nil {
		return false
	}
	for _, id := range ids.List() {
		for _, k := range id.Keys {
			if k.Via == "ssh" && !id.Revoked {
				return true
			}
		}
	}
	return false
}

// daemonListens asks the running daemon for its addresses.
func daemonListens(l paths.Layout) ([]string, error) {
	resp, err := server.ControlClient(l, server.ControlRequest{Cmd: "status"}, 5*time.Second)
	if err != nil {
		return nil, err
	}
	var st server.StatusView
	if err := json.Unmarshal(resp.Data, &st); err != nil {
		return nil, err
	}
	return st.Listen, nil
}

// listenCheck reports where reflopd listens: what the running daemon says,
// else its unit's --listen, which overrides the configuration, else that.
func listenCheck(r *report, running, unit, config []string) {
	addrs, verb := running, "listens"
	if len(addrs) == 0 {
		verb = "will listen"
		if addrs = unit; len(addrs) == 0 {
			addrs = config
		}
	}
	for _, a := range addrs {
		if server.IsLoopback(a) {
			r.ok("%s on %s (loopback only)", verb, a)
		} else {
			r.info("%s on %s: reachable from the network; prefer a Tailscale/WireGuard address", verb, a)
		}
	}
}

// listenFlags returns the --listen addresses in a unit's command line.
func listenFlags(cmd string) []string {
	var out []string
	args := strings.Fields(cmd)
	for i, a := range args {
		a = strings.Trim(a, `"'`)
		v, ok := strings.CutPrefix(a, "--listen=")
		if !ok && a == "--listen" && i+1 < len(args) {
			v, ok = args[i+1], true
		}
		if ok {
			out = append(out, strings.Split(strings.Trim(v, `"'`), ",")...)
		}
	}
	return out
}

// sshdCheck warns about variables a Guest's ssh may set for the forced
// command.
func sshdCheck(r *report, ask func(string) ([]string, error), addressRules bool) {
	u, err := user.Current()
	if err != nil {
		r.info("sshd's settings were not checked: %v", err)
		return
	}
	fs, err := ask(u.Username)
	switch {
	case err != nil:
		r.info("sshd's settings were not checked: %v", err)
	case len(fs) == 0:
		r.ok("the sshd of this machine passes only language and color settings from an ssh client")
	default:
		r.w("%s", sshdWarning(fs))
	}
	if err == nil && addressRules {
		r.info("%s", sshdPartial)
	}
}

const sshdPartial = "sshd_config has Match rules for client or server addresses. They were not checked: see that none of " +
	"them has AcceptEnv for more than language and colors, or PermitUserEnvironment"

func sshdWarning(fs []string) string {
	return fmt.Sprintf("sshd lets an ssh client set environment variables (%s). They act before the forced command "+
		"starts, so a Guest in SSH pipe mode could run programs as this user: remove them from sshd_config, or set "+
		"them for other accounts only (Match User)", strings.Join(fs, ", "))
}

// otherKeysCheck reports keys of the level 1 account that reflopd did not
// add. The service can write that file, and such a key opens a login
// outside its unit's limits.
func otherKeysCheck(r *report, ak string) {
	lines, err := sshpipe.Unmanaged(ak)
	if err != nil {
		return // Scan reported it
	}
	for _, n := range lines {
		r.w("%s line %d: a key reflopd did not add; it can log in as the service's account", ak, n)
	}
}

func orNone(s string) string {
	if s == "" {
		return "none"
	}
	return s
}

func glibcVersion() string {
	out, err := exec.Command("ldd", "--version").Output()
	if err != nil {
		return ""
	}
	l, _, _ := strings.Cut(string(out), "\n")
	f := strings.Fields(l)
	if len(f) == 0 {
		return ""
	}
	return f[len(f)-1]
}
