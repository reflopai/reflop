// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"errors"
	"fmt"
	"io"
	"slices"
	"strings"

	"github.com/spf13/cobra"

	"github.com/reflopai/reflop/server/reflopd/internal/audit"
	"github.com/reflopai/reflop/server/reflopd/internal/auth"
	"github.com/reflopai/reflop/server/reflopd/internal/config"
)

// allowHelp lists the allowances for the commands' long help.
func allowHelp() string {
	var b strings.Builder
	for _, a := range config.Allowances {
		fmt.Fprintf(&b, "  %-9s %s\n", a.Name, a.Summary)
	}
	return b.String()
}

func allowCmd() *cobra.Command {
	var gpuSel string
	cmd := &cobra.Command{
		Use:   "allow <name> [allowance...]",
		Short: "Let a Guest use PyTorch calls that show or hold the whole GPU (none by default)",
		Long: `Some PyTorch calls under ` + "`reflop run`" + ` show the whole GPU or keep it busy beyond
the Guest's own work, so a Guest gets them only when you allow them for that
Guest. Allowances:

` + allowHelp() + `
Turn one on only for a Guest you trust with it, or on a GPU nobody else uses:
gpu-info shows your and other Guests' use of the GPU to that Guest. The
Guest's sessions started after this get it; ` + "`reflopd disallow`" + ` takes it away
at once. Each change, and the first use in each session, is in ` + "`reflopd audit`" + `.

  reflopd allow alice gpu-info     let alice see whole-GPU memory and telemetry
  reflopd allow alice              show what alice is allowed

A Guest paired with several GPUs needs --gpu, as for quotas.`,
		Args: cobra.MinimumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			return changeAllowances(cmd, args[0], args[1:], gpuSel, true, false)
		},
	}
	cmd.Flags().StringVar(&gpuSel, "gpu", "", "physical GPU index or UUID")
	return cmd
}

func disallowCmd() *cobra.Command {
	var gpuSel string
	var all bool
	cmd := &cobra.Command{
		Use:   "disallow <name> [allowance...|--all]",
		Short: "Take back what `reflopd allow` gave a Guest (at once, also in running sessions)",
		Args:  cobra.MinimumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			if all == (len(args) > 1) {
				return exitWith(ExitUsage, fmt.Errorf("name the allowances to take back, or pass --all"))
			}
			return changeAllowances(cmd, args[0], args[1:], gpuSel, false, all)
		},
	}
	cmd.Flags().StringVar(&gpuSel, "gpu", "", "physical GPU index or UUID")
	cmd.Flags().BoolVar(&all, "all", false, "take back every allowance")
	return cmd
}

// changeAllowances adds (on) or removes the named allowances of the
// identity. With none named and on set, it shows the identity's allowances.
func changeAllowances(cmd *cobra.Command, guest string, names []string, gpuSel string, on, all bool) error {
	out := cmd.OutOrStdout()
	for _, n := range names {
		if !config.KnownAllowance(n) {
			return exitWith(ExitUsage, fmt.Errorf("unknown allowance %q; the allowances are:\n%s", n, allowHelp()))
		}
	}
	l, err := layout()
	if err != nil {
		return err
	}
	ids, err := auth.Open(l.Identities())
	if err != nil {
		return err
	}
	name, err := quotaIdentity(out, ids, guest, gpuSel)
	if err != nil {
		return err
	}
	if on && len(names) == 0 {
		cfg, err := config.Load(l.ConfigFile(), settingsPath(l))
		if err != nil {
			return err
		}
		printAllowances(out, name, cfg.Allow[name])
		return nil
	}
	file, err := config.LoadFile(l.ConfigFile())
	if err != nil {
		return err
	}
	var before, after []string
	err = config.UpdateSettings(settingsPath(l), func(s *config.Settings) error {
		// Start from the entry in force: settings.json's replaces
		// reflopd.toml's whole entry for the name.
		cur, stored := s.Allow[name]
		if !stored {
			cur = file.Allow[name]
		}
		before = slices.Clone(cur)
		var next []string
		for _, a := range config.Allowances {
			has := slices.Contains(cur, a.Name)
			named := slices.Contains(names, a.Name)
			switch {
			case all:
			case on && (has || named):
				next = append(next, a.Name)
			case !on && has && !named:
				next = append(next, a.Name)
			}
		}
		after = next
		if slices.Equal(before, after) {
			return errNoChange
		}
		if s.Allow == nil {
			s.Allow = map[string][]string{}
		}
		if _, inFile := file.Allow[name]; len(next) == 0 && !inFile {
			delete(s.Allow, name)
		} else {
			s.Allow[name] = append([]string{}, next...) // an empty list still overrides reflopd.toml
		}
		return nil
	})
	if err == errNoChange {
		// Nothing to save, but the daemon may have missed an earlier
		// reload: ask again, so running the command again applies it.
		printAllowances(out, name, after)
		return applyAllowances()
	}
	if err != nil {
		return err
	}
	var added, removed []string
	for _, a := range after {
		if !slices.Contains(before, a) {
			added = append(added, a)
		}
	}
	for _, a := range before {
		if !slices.Contains(after, a) {
			removed = append(removed, a)
		}
	}
	fields := map[string]any{"by": "owner"}
	if len(added) > 0 {
		fields["added"] = added
	}
	if len(removed) > 0 {
		fields["removed"] = removed
	}
	lg, err := audit.Open(l.Audit(), 0)
	if err == nil {
		err = lg.Write(audit.Record{Identity: name, Event: "allowances_changed", Fields: fields})
		lg.Close()
	}
	if err != nil {
		fmt.Fprintf(cmd.ErrOrStderr(), "warning: the change is saved, but not in the audit log: %v\n", err)
	}
	printAllowances(out, name, after)
	return applyAllowances()
}

// applyAllowances has a running daemon apply the saved allowances. With no
// daemon running there is nothing to do: the next start reads them. A
// daemon that refuses the reload keeps the allowances it had, so say so.
func applyAllowances() error {
	err := control("reload", nil, nil)
	var ee *exitError
	if err == nil || (errors.As(err, &ee) && ee.code == ExitNotRun) {
		return nil
	}
	return fmt.Errorf("the change is saved, but the running reflopd did not apply it and keeps the allowances it had: %w; "+
		"fix that, then run this command again", err)
}

func printAllowances(out io.Writer, name string, list []string) {
	if len(list) == 0 {
		fmt.Fprintf(out, "%q is allowed nothing beyond the default\n", shown(name))
		return
	}
	fmt.Fprintf(out, "%q is allowed: %s\n", shown(name), strings.Join(list, ", "))
}
