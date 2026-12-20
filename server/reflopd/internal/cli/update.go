// SPDX-License-Identifier: Apache-2.0
// Adapted from recom (same sole author; relicensed under Apache-2.0, ADR-007).

package cli

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/user"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/spf13/cobra"

	"github.com/reflopai/reflop/server/reflopd/internal/buildinfo"
	"github.com/reflopai/reflop/server/reflopd/internal/paths"
	"github.com/reflopai/reflop/server/reflopd/internal/selfupdate"
	"github.com/reflopai/reflop/server/reflopd/internal/server"
)

func updateCmd() *cobra.Command {
	var check, force bool
	var version string
	cmd := &cobra.Command{
		Use:   "update",
		Short: "Update reflopd to the latest release",
		Long: `Download the latest reflopd release from GitHub, verify it against the
release's SHA-256 checksums, and atomically replace this binary. Then run
` + "`reflopd runtime install`" + ` if the release pins a new runtime, and restart.

  reflopd update                  install the latest release if it is newer
  reflopd update --check          only report whether an update is available
  reflopd update --version v0.2.6 install a specific release (also downgrades)

Only --version installs a release older than this reflopd. --force reinstalls
the latest release, but refuses one older than this binary: that would mean
the release host named the wrong release.

Every release is checked against an offline signature on its checksums.txt
before anything from it runs. Releases before 0.1.6 are unsigned and are
refused.

The installer puts reflopd in ~/.local/bin, so no sudo is needed. If reflopd
lives in a directory you cannot write to (e.g. /usr/local/bin), run
` + "`sudo reflopd update`" + `, or reinstall into ~/.local/bin and remove the old copy.

At Level 1, ` + "`sudo reflopd --system update`" + ` replaces the service's binary
(` + systemBin + `), installs the runtime it pins as the reflop user, and
restarts the service.`,
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			out, errw := cmd.OutOrStdout(), cmd.ErrOrStderr()
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
			defer cancel()
			u, err := selfupdate.New()
			if err != nil {
				return err
			}
			exe, err := selfupdate.Executable()
			if err != nil {
				return fmt.Errorf("cannot locate the reflopd binary: %w", err)
			}
			current := buildinfo.Version
			// --system targets the service's own binary, not this one (GH#277).
			level1 := os.Getenv("REFLOP_SYSTEM") == "1"
			if level1 {
				if os.Geteuid() != 0 && !check {
					return fmt.Errorf("%s belongs to root: run `sudo reflopd --system update`", systemBin)
				}
				exe = systemBin
				if current, err = binaryVersion(exe); err != nil {
					return fmt.Errorf("%s: %w (is Level 1 installed? sudo reflopd install --system)", exe, err)
				}
			}
			if pm := selfupdate.ManagedBy(exe); pm != "" && !check {
				return fmt.Errorf("%s was installed with %s, which no longer distributes reflopd; remove it (brew uninstall reflopd) and reinstall with:\n  %s", exe, pm, selfupdate.InstallScript)
			}
			cur, curOK := selfupdate.Parse(current)
			tag := version
			if tag == "" {
				if tag, err = u.Latest(ctx); err != nil {
					return err
				}
			} else if !strings.HasPrefix(tag, "v") {
				tag = "v" + tag
			}
			want, ok := selfupdate.Parse(tag)
			if !ok {
				return exitWith(ExitUsage, fmt.Errorf("invalid version %q (expected e.g. v0.2.6)", version))
			}
			// Which release is the latest comes from an unsigned redirect.
			// Each release is signed, but nothing signs "latest", so an
			// older one there is never installed without --version.
			olderLatest := curOK && version == "" && want.Less(cur)
			switch {
			case olderLatest && force && !check:
				return fmt.Errorf("not installing %s: %s names it the latest release, but it is older than this reflopd (%s), and --force only reinstalls; to downgrade on purpose: reflopd update --version %s",
					tag, u.BaseURL, cur, tag)
			case olderLatest:
				fmt.Fprintf(out, "reflopd %s is up to date (latest release: %s)\n", cur, tag)
				fmt.Fprintf(errw, "note: %s names %s the latest release, which is older than this reflopd", u.BaseURL, tag)
				fmt.Fprintln(errw)
				return nil
			case !curOK:
				fmt.Fprintf(errw, "this is a development build (%s); the latest release is %s", current, tag)
				fmt.Fprintln(errw)
				if check {
					return nil
				}
				if !force && version == "" {
					return errors.New("not replacing a development build; pass --force to install the release anyway")
				}
			case version == "" && !cur.Less(want) && !force:
				fmt.Fprintf(out, "reflopd %s is up to date (latest release: %s)\n", cur, tag)
				return nil
			case check && !cur.Less(want):
				fmt.Fprintf(out, "reflopd %s is not older than %s; `reflopd update --version %s` would downgrade or reinstall\n", cur, want, tag)
				return nil
			case check:
				fmt.Fprintf(out, "update available: reflopd %s → %s (run `%s`)\n", cur, want, updateCommand(level1))
				return nil
			}
			if check {
				return nil
			}
			fmt.Fprintf(errw, "downloading %s", u.Archive(tag))
			fmt.Fprintln(errw)
			bin, err := u.Fetch(ctx, tag)
			if err != nil {
				return err
			}
			fmt.Fprintf(errw, "checksum verified")
			fmt.Fprintln(errw)
			var prev []byte
			if level1 {
				// Kept to put back if the service does not come up on the
				// new binary, so a retry redoes the whole update.
				if prev, err = os.ReadFile(exe); err != nil {
					return err
				}
			}
			if err := selfupdate.Install(exe, bin, want.String()); err != nil {
				if errors.Is(err, selfupdate.ErrPermission) {
					return fmt.Errorf("%v; reinstall into ~/.local/bin (no sudo) and remove %s:\n  %s\nor run `sudo reflopd update`", err, exe, selfupdate.InstallScript)
				}
				return err
			}
			from := current
			if curOK {
				from = cur.String()
			}
			fmt.Fprintf(out, "updated %s: reflopd %s → %s\n", exe, from, want)
			if level1 {
				return finishLevel1(out, systemLevel1Steps(out, prev, current), want.String(), current)
			}
			fmt.Fprintln(errw, "next: reflopd runtime install && reflopd stop && reflopd up")
			return nil
		},
	}
	cmd.Flags().BoolVar(&check, "check", false, "only check whether a newer release exists")
	cmd.Flags().StringVar(&version, "version", "", "install this release tag instead of the latest (e.g. v0.2.6)")
	cmd.Flags().BoolVar(&force, "force", false, "reinstall the latest release even if already up to date (or replace a development build); never an older one")
	return cmd
}

func updateCommand(level1 bool) string {
	if level1 {
		return "sudo reflopd --system update"
	}
	return "reflopd update"
}

// binaryVersion is the version another reflopd binary reports.
func binaryVersion(exe string) (string, error) {
	b, err := exec.Command(exe, "version").Output()
	if err != nil {
		return "", err
	}
	f := strings.Fields(string(b))
	if len(f) < 2 || f[0] != "reflopd" {
		return "", fmt.Errorf("unexpected version output %q", strings.TrimSpace(string(b)))
	}
	return f[1], nil
}

// hasFlag reports whether exe's subcommand help lists flag.
func hasFlag(exe, flag string, sub ...string) bool {
	b, err := exec.Command(exe, append(sub, "--help")...).Output()
	return err == nil && slices.Contains(strings.Fields(string(b)), flag)
}

// level1Steps are the steps of a Level 1 update after the new binary is in
// place; tests replace them.
type level1Steps struct {
	installRuntime func() error
	restart        func() error
	ready          func(version string) error // the service answers as version
	restore        func() error               // puts the previous binary back
}

// finishLevel1 installs the runtime the new binary pins, restarts the
// service and waits until it answers as the new version. If any of that
// fails, the previous binary goes back (and the service restarts on it), so
// the service keeps running and a plain retry redoes the whole update.
func finishLevel1(out io.Writer, st level1Steps, want, prev string) error {
	fmt.Fprintln(out, "installing the runtime the new release pins, as the reflop user")
	if err := st.installRuntime(); err != nil {
		if rerr := st.restore(); rerr != nil {
			return fmt.Errorf("runtime install: %w; putting reflopd %s back also failed: %v", err, prev, rerr)
		}
		return fmt.Errorf("runtime install: %w; put reflopd %s back, which the service still runs", err, prev)
	}
	err := st.restart()
	if err == nil {
		err = st.ready(want)
	}
	if err == nil {
		fmt.Fprintf(out, "restarted reflopd.service on %s\n", want)
		return nil
	}
	if rerr := st.restore(); rerr != nil {
		return fmt.Errorf("reflopd.service did not come up on %s: %w; putting reflopd %s back also failed: %v", want, err, prev, rerr)
	}
	rerr := st.restart()
	if rerr == nil {
		rerr = st.ready(prev)
	}
	if rerr != nil {
		return fmt.Errorf("reflopd.service did not come up on %s: %w; put reflopd %s back, but the service did not come up on it either: %v", want, err, prev, rerr)
	}
	return fmt.Errorf("reflopd.service did not come up on %s: %w; put reflopd %s back and restarted the service on it", want, err, prev)
}

// systemLevel1Steps are the real steps: the runtime is installed by the new
// binary as the reflop user, with the service's --gpu and --variant so it
// is the runtime the service picks.
func systemLevel1Steps(out io.Writer, prev []byte, prevVersion string) level1Steps {
	return level1Steps{
		installRuntime: func() error {
			u, err := user.Lookup(systemUser)
			if err != nil {
				return fmt.Errorf("the %s user does not exist: %w", systemUser, err)
			}
			uid, _ := strconv.Atoi(u.Uid)
			gid, _ := strconv.Atoi(u.Gid)
			args := []string{"runtime", "install"}
			if l, err := layout(); err == nil {
				if gpus, variant, ok := unitServeFlags(l); ok {
					// A release older than runtime install --gpu (a
					// downgrade) picks over every GPU, as it always did.
					if len(gpus) > 0 && hasFlag(systemBin, "--gpu", "runtime", "install") {
						for _, g := range gpus {
							args = append(args, "--gpu", g)
						}
					}
					if variant != "" {
						args = append(args, "--variant", variant)
					}
				}
			}
			c := exec.Command(systemBin, args...)
			c.Env = []string{"REFLOP_SYSTEM=1", "PATH=/usr/sbin:/usr/bin:/sbin:/bin", "HOME=" + paths.SystemRoot}
			c.SysProcAttr = &syscall.SysProcAttr{Credential: &syscall.Credential{Uid: uint32(uid), Gid: uint32(gid)}}
			c.Stdout, c.Stderr = out, out
			return c.Run()
		},
		restart: func() error { return run(out, "systemctl", "restart", "reflopd.service") },
		ready:   func(v string) error { return waitServing(v, 2*time.Minute) },
		restore: func() error { return selfupdate.Install(systemBin, prev, prevVersion) },
	}
}

// waitServing waits until the running reflopd answers status as version.
func waitServing(version string, timeout time.Duration) error {
	want := strings.TrimPrefix(version, "v")
	var last error
	for end := time.Now().Add(timeout); time.Now().Before(end); time.Sleep(time.Second) {
		var st server.StatusView
		if last = control("status", nil, &st); last == nil {
			if strings.TrimPrefix(st.Version, "v") == want {
				return nil
			}
			last = fmt.Errorf("it reports version %s", st.Version)
		}
	}
	return fmt.Errorf("not serving after %s (%v)", timeout, last)
}
