// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"

	"github.com/spf13/cobra"

	"github.com/reflopai/reflop/server/reflopd/internal/config"
	"github.com/reflopai/reflop/server/reflopd/internal/gpu"
	"github.com/reflopai/reflop/server/reflopd/internal/paths"
	"github.com/reflopai/reflop/server/reflopd/internal/runtime"
	"github.com/reflopai/reflop/server/reflopd/internal/server"
)

func runtimeCmd() *cobra.Command {
	cmd := &cobra.Command{Use: "runtime", Short: "Manage the pinned compute runtime (Owner only)"}
	var variant string
	var gpus []string
	install := &cobra.Command{
		Use:     "install",
		Aliases: []string{"upgrade"},
		Short:   "Install (or upgrade to) the runtime pinned by this reflopd build",
		Long: `Download the CPython and PyTorch build pinned by this reflopd release and
verify every file's SHA-256. After ` + "`reflopd update`" + `, run this to move to the
newly pinned runtime, then restart reflopd. Guests can never trigger it.
It picks the runtime as ` + "`reflopd serve`" + ` does: over the GPUs --gpu and
[devices] cuda select, with --variant or REFLOP_RUNTIME_VARIANT.`,
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			l, err := layout()
			if err != nil {
				return err
			}
			if err := l.Ensure(); err != nil {
				return err
			}
			lock, err := runtime.Load()
			if err != nil {
				return err
			}
			cfg, err := config.Load(l.ConfigFile(), settingsPath(l))
			if err != nil {
				return err
			}
			ch, err := serveChoice(lock, gpu.Detect(), gpus, cfg.Devices.CUDA, variant)
			if err != nil {
				return err
			}
			ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
			defer stop()
			out := cmd.OutOrStdout()
			inst, err := lock.Install(ctx, l.Runtime, ch.Variant, func(f string, a ...any) { fmt.Fprintf(out, "  "+f+"\n", a...) })
			if err != nil {
				return err
			}
			fmt.Fprintf(out, "installed %s; restart reflopd to use it (reflopd stop && reflopd up)\n", inst.Marker.ID)
			return nil
		},
	}
	install.Flags().StringVar(&variant, "variant", "", "force a variant (cu132, cu126, cpu)")
	install.Flags().StringSliceVar(&gpus, "gpu", nil, "physical GPU index or UUID the service serves (repeatable)")
	list := &cobra.Command{
		Use:   "list",
		Short: "List installed runtimes",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			l, err := layout()
			if err != nil {
				return err
			}
			for _, r := range runtime.List(l.Runtime) {
				fmt.Fprintf(cmd.OutOrStdout(), "%s  torch %s  CUDA %s  installed %s\n", r.Marker.ID, r.Marker.Torch,
					orNone(r.Marker.CUDA), r.Marker.Installed.Format("2006-01-02"))
			}
			return nil
		},
	}
	var force bool
	prune := &cobra.Command{
		Use:   "prune",
		Short: "Remove runtimes reflopd would not use, and the download cache",
		Long: `Remove installed runtimes and the download cache. Kept: every runtime a
running reflopd uses, the one reflopd picks for this machine (with
REFLOP_RUNTIME_VARIANT and [devices] cuda), and the one the installed
service's --variant and --gpu pick. Removing every runtime needs --force.`,
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			l, err := layout()
			if err != nil {
				return err
			}
			keep, err := keptRuntimes(l)
			if err != nil {
				return err
			}
			installed := runtime.List(l.Runtime)
			var remove []runtime.Installed
			for _, r := range installed {
				if !keep[r.Marker.ID] {
					remove = append(remove, r)
				}
			}
			if len(remove) == len(installed) && len(installed) > 0 && !force {
				return exitWith(ExitUsage, errors.New("this would remove every installed runtime, and reflopd could not "+
					"start until `reflopd runtime install`; pass --force to confirm"))
			}
			for _, r := range remove {
				removed, err := runtime.RemoveUnused(r)
				if err != nil {
					return err
				}
				if removed {
					fmt.Fprintf(cmd.OutOrStdout(), "removed %s\n", r.Marker.ID)
				} else {
					fmt.Fprintf(cmd.OutOrStdout(), "kept %s: a running reflopd uses it\n", r.Marker.ID)
				}
			}
			os.RemoveAll(l.Runtime + "/downloads")
			return nil
		},
	}
	prune.Flags().BoolVar(&force, "force", false, "remove the runtimes even if none would be left")
	cmd.AddCommand(install, list, prune)
	return cmd
}

// serveChoice is the runtime `reflopd serve` picks with these --gpu
// selectors and --variant: [devices] cuda applies, and an empty variant
// falls back to REFLOP_RUNTIME_VARIANT, as in server.Prepare.
func serveChoice(lock *runtime.Lock, inf gpu.Info, selectors []string, configured []int, variant string) (runtime.Choice, error) {
	selected, err := gpu.Select(inf, selectors, configured)
	if err != nil {
		return runtime.Choice{}, err
	}
	if variant == "" {
		variant = os.Getenv("REFLOP_RUNTIME_VARIANT")
	}
	return lock.Choose(selected, variant)
}

// keptRuntimes are the runtime IDs prune keeps (GH#276).
func keptRuntimes(l paths.Layout) (map[string]bool, error) {
	keep := map[string]bool{}
	var st server.StatusView
	if control("status", nil, &st) == nil && st.Runtime != "" {
		keep[st.Runtime] = true
	}
	lock, err := runtime.Load()
	if err != nil {
		return nil, err
	}
	arch, err := runtime.Arch()
	if err != nil {
		return nil, err
	}
	inf := gpu.Detect()
	var configured []int
	if cfg, err := config.Load(l.ConfigFile(), settingsPath(l)); err == nil {
		configured = cfg.Devices.CUDA
	}
	pick := func(selectors []string, variant string) {
		selected, err := gpu.Select(inf, selectors, configured)
		if err != nil {
			selected = inf
		}
		if ch, err := lock.Choose(selected, variant); err == nil {
			keep[lock.ID(ch.Variant, arch)] = true
		}
	}
	pick(nil, os.Getenv("REFLOP_RUNTIME_VARIANT"))
	if gpus, variant, ok := unitServeFlags(l); ok {
		pick(gpus, variant)
	}
	return keep, nil
}

// unitServeFlags reads --gpu and --variant from the ExecStart of the
// installed reflopd.service.
func unitServeFlags(l paths.Layout) (gpus []string, variant string, ok bool) {
	unit := systemUnit
	if !l.System {
		unit = filepath.Join(userUnitDir(), unitName)
	}
	b, err := os.ReadFile(unit)
	if err != nil {
		return nil, "", false
	}
	for _, line := range strings.Split(string(b), "\n") {
		exec, found := strings.CutPrefix(strings.TrimSpace(line), "ExecStart=")
		if !found {
			continue
		}
		args := unitWords(exec)
		for i, a := range args {
			name, val, hasVal := strings.Cut(a, "=")
			if !hasVal && i+1 < len(args) {
				val = args[i+1]
			}
			switch name {
			case "--gpu":
				gpus = append(gpus, val)
			case "--variant":
				variant = val
			}
		}
		return gpus, variant, true
	}
	return nil, "", false
}

// unitWords splits an ExecStart= value into words as systemd does: double
// or single quotes group a word and are removed, and a backslash escapes
// the next character, inside quotes too.
func unitWords(s string) []string {
	var words []string
	var w strings.Builder
	inWord := false
	var quote rune
	escaped := false
	for _, r := range s {
		switch {
		case escaped:
			switch r {
			case 'n':
				r = '\n'
			case 't':
				r = '\t'
			}
			w.WriteRune(r)
			escaped = false
		case r == '\\':
			escaped, inWord = true, true
		case quote != 0:
			if r == quote {
				quote = 0
			} else {
				w.WriteRune(r)
			}
		case r == '"' || r == '\'':
			quote, inWord = r, true
		case r == ' ' || r == '\t':
			if inWord {
				words = append(words, w.String())
				w.Reset()
				inWord = false
			}
		default:
			w.WriteRune(r)
			inWord = true
		}
	}
	if inWord {
		words = append(words, w.String())
	}
	return words
}
