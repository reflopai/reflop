// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"bufio"
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net"
	"os"
	"os/user"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/spf13/cobra"

	pb "github.com/reflopai/reflop/pkg/reflopv1"
	"github.com/reflopai/reflop/pkg/sshhost"
	"github.com/reflopai/reflop/server/reflopd/internal/audit"
	"github.com/reflopai/reflop/server/reflopd/internal/auth"
	"github.com/reflopai/reflop/server/reflopd/internal/config"
	"github.com/reflopai/reflop/server/reflopd/internal/paths"
	"github.com/reflopai/reflop/server/reflopd/internal/server"
	"github.com/reflopai/reflop/server/reflopd/internal/sshpipe"
)

// makeInvite creates a one-time invite. explicit are the addresses the Owner
// passed with --address; otherwise reflopd.toml's advertise, else listen
// (or where the running daemon listens) say where Guests dial.
func makeInvite(l paths.Layout, name string, ttl time.Duration, explicit, listen []string, target server.GPUView) (string, error) {
	if err := l.Ensure(); err != nil {
		return "", err
	}
	cfg, err := config.Load(l.ConfigFile(), settingsPath(l))
	if err != nil {
		return "", err
	}
	addrs, err := inviteAddresses(cfg, explicit, listen)
	if err != nil {
		return "", err
	}
	ids, err := auth.Open(l.Identities())
	if err != nil {
		return "", err
	}
	key, err := auth.LoadOrCreateServerKey(l.ServerKey(), l.ServerCert())
	if err != nil {
		return "", err
	}
	inv, err := ids.CreateGPUInvite(name, ttl, target.UUID)
	if err != nil {
		return "", err
	}
	idb, _ := hex.DecodeString(inv.ID)
	code, err := auth.EncodeInvite(&pb.InviteCode{Version: 1, Transport: pb.TransportKind_TRANSPORT_TLS, Addresses: addrs,
		ServerKeyFingerprint: key.Fingerprint[:], InviteId: idb, Secret: inv.Secret, ExpiresUnix: inv.Expires.Unix(),
		IdentityName: name, GpuUuid: target.UUID, GpuName: target.Name})
	if err != nil {
		return "", err
	}
	audit.Open(l.Audit(), 0)
	return code, nil
}

// inviteAddresses are the addresses an invite carries, checked before the
// invite is created so a bad address does not use one up.
func inviteAddresses(cfg config.Config, explicit, listen []string) ([]string, error) {
	var addrs []string
	switch {
	case len(explicit) > 0:
		for _, a := range explicit {
			if !hostPort(a) {
				return nil, exitWith(ExitUsage, fmt.Errorf("--address %q: want host:port, e.g. gpu.example:7460", a))
			}
		}
		addrs = advertised(explicit, nil)
	case len(cfg.Advertise) > 0:
		for _, a := range cfg.Advertise {
			if !hostPort(a) {
				return nil, fmt.Errorf("reflopd.toml advertise %q: want host:port, e.g. gpu.example:7460", a)
			}
		}
		addrs = cfg.Advertise
	default:
		if len(listen) == 0 {
			// Prefer what the running daemon actually listens on.
			var st server.StatusView
			if control("status", nil, &st) == nil && len(st.Listen) > 0 {
				listen = st.Listen
			}
		}
		addrs = advertised(listen, cfg.Listen)
	}
	if len(addrs) == 0 {
		return nil, errors.New("no address for Guests to dial: pass --address host:port, or set advertise in reflopd.toml")
	}
	return addrs, nil
}

// hostPort reports whether a is host:port with a non-empty port
// (net.SplitHostPort accepts "host:").
func hostPort(a string) bool {
	_, port, err := net.SplitHostPort(a)
	return err == nil && port != ""
}

// advertised turns listen addresses into addresses Guests can dial; a
// wildcard bind becomes every non-loopback interface address.
func advertised(flags, cfg []string) []string {
	src := cfg
	if len(flags) > 0 {
		src = flags
	}
	var out []string
	for _, a := range src {
		h, p, err := net.SplitHostPort(a)
		if err != nil {
			continue
		}
		ip := net.ParseIP(h)
		if h == "" || (ip != nil && ip.IsUnspecified()) {
			ifs, _ := net.InterfaceAddrs()
			for _, ia := range ifs {
				if n, ok := ia.(*net.IPNet); ok && !n.IP.IsLoopback() && !n.IP.IsLinkLocalUnicast() {
					out = append(out, net.JoinHostPort(n.IP.String(), p))
				}
			}
			continue
		}
		out = append(out, a)
	}
	return out
}

func inviteCmd() *cobra.Command {
	var name, via, key, sshTarget, hostKeys, selector string
	var addresses []string
	var expires time.Duration
	var yes bool
	cmd := &cobra.Command{
		Use:   "invite --name <name>",
		Short: "Create a one-time pairing code for a Guest",
		Long: `Create a one-time invite. The code carries the server's addresses, its key
fingerprint (the Guest pins it), and a one-time secret.

  reflopd invite --name alice                 daemon mode (TLS)
  reflopd invite --name alice --gpu 2         grant access to physical GPU 2
  reflopd invite --name alice --expires 2h
  reflopd invite --name alice --via ssh --key "ssh-ed25519 AAAA… alice@mac" --ssh-target me@gpu-box

SSH pipe mode adds the Guest's key to authorized_keys with
restrict,command="reflopd serve --stdio …": SSH becomes a pipe that can only
run that command. For GPU invites, get a new key with: reflop key --ssh --new
For CPU-only invites, use: reflop key --ssh
The key works only over ssh; reflopd refuses it on its TLS address.

SSH invites also carry this machine's sshd host keys (/etc/ssh/ssh_host_*.pub)
and the Guest's ssh trusts only those. If the Guest reaches sshd somewhere else
(a container, a jump host's target), point --ssh-host-keys at that sshd's keys.`,
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			out := cmd.OutOrStdout()
			l, err := layout()
			if err != nil {
				return err
			}
			if name == "" {
				return exitWith(ExitUsage, errors.New("--name is required"))
			}
			if expires <= 0 {
				return exitWith(ExitUsage, fmt.Errorf("--expires %s would make an invite that has already expired", expires))
			}
			gpus, err := ownerGPUs()
			if err != nil {
				return err
			}
			target, err := inviteGPU(gpus, selector)
			if err != nil {
				return err
			}
			switch via {
			case "", "tls":
				code, err := makeInvite(l, name, expires, addresses, nil, target)
				if err != nil {
					return err
				}
				fmt.Fprintf(out, "Invite for %q (expires %s):\n\n  %s\n\nOn the Guest machine: reflop pair <code>\n", name,
					time.Now().Add(expires).Format(time.RFC1123), code)
				return nil
			case "ssh":
				return inviteSSH(cmd, l, name, key, sshTarget, hostKeys, yes, target)
			default:
				return exitWith(ExitUsage, fmt.Errorf("--via must be tls or ssh"))
			}
		},
	}
	cmd.Flags().StringVar(&name, "name", "", "identity name for the Guest (a-z 0-9 _ -)")
	cmd.Flags().StringVar(&selector, "gpu", "", "physical GPU index or UUID (required if sharing multiple GPUs)")
	cmd.Flags().DurationVar(&expires, "expires", 24*time.Hour, "invite lifetime")
	cmd.Flags().StringSliceVar(&addresses, "address", nil, "address(es) Guests should dial, as host:port (default: advertise in reflopd.toml, else where reflopd listens)")
	cmd.Flags().StringVar(&via, "via", "tls", "transport: tls (daemon) or ssh (forced-command pipe)")
	cmd.Flags().StringVar(&key, "key", "", "ssh: the Guest's public key (from `reflop key --ssh`)")
	cmd.Flags().StringVar(&sshTarget, "ssh-target", "", "ssh: user@host[:port] the Guest should connect to")
	cmd.Flags().StringVar(&hostKeys, "ssh-host-keys", "", "ssh: glob of the sshd public host keys to pin (default /etc/ssh/ssh_host_*_key.pub)")
	cmd.Flags().BoolVarP(&yes, "yes", "y", false, "ssh: append to authorized_keys without asking")
	return cmd
}

func inviteSSH(cmd *cobra.Command, l paths.Layout, name, key, target, hostKeyGlob string, yes bool, device server.GPUView) error {
	out := cmd.OutOrStdout()
	hostKeys, err := sshhost.LocalHostKeys(hostKeyGlob)
	if err != nil {
		return exitWith(ExitUsage, fmt.Errorf("--ssh-host-keys: %w", err))
	}
	if len(hostKeys) == 0 {
		if hostKeyGlob != "" {
			return exitWith(ExitUsage, fmt.Errorf("no SSH host keys match %s", hostKeyGlob))
		}
		fmt.Fprintln(out, "warning: no sshd host keys found in /etc/ssh; the Guest's ssh will rely on its own known_hosts.\n"+
			"  Pass --ssh-host-keys to pin the keys of the sshd the Guest connects to.")
	}
	pub, comment, err := sshpipe.ParseEd25519(key)
	if err != nil {
		return exitWith(ExitUsage, err)
	}
	if err := l.Ensure(); err != nil {
		return err
	}
	ids, err := auth.Open(l.Identities())
	if err != nil {
		return err
	}
	id, err := ids.AddGPUKey(name, pub, "ssh", comment, device.UUID)
	if err != nil {
		return err
	}
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	exe, _ = filepath.EvalSymlinks(exe)
	line, err := sshpipe.AuthorizedKeysLine(exe, id.ID, key, l)
	if err != nil {
		return err
	}
	ak, err := sshpipe.AuthorizedKeysPath()
	if err != nil {
		return err
	}
	fmt.Fprintf(out, "authorized_keys line for %q:\n\n  %s\n\n", name, line)
	if u, err := user.Current(); err == nil {
		fs, err := sshpipe.SSHDEnvironment(u.Username)
		if err != nil {
			fmt.Fprintf(out, "note: sshd's settings were not checked: %v\n\n", err)
		} else if len(fs) > 0 {
			fmt.Fprintf(out, "warning: %s\n\n", sshdWarning(fs))
		}
		if hostKeyGlob != "" {
			fmt.Fprintf(out, "note: only the sshd of this machine was checked. If the Guest connects to another one (a container, "+
				"a forwarded port), see that it has no AcceptEnv for more than language and colors\n\n")
		}
		if err == nil && sshpipe.AddressRules() {
			fmt.Fprintf(out, "note: %s\n\n", sshdPartial)
		}
	}
	ok := yes
	if !ok && isTerminal(os.Stdin) {
		fmt.Fprintf(out, "Append it to %s? [y/N] ", ak)
		r := bufio.NewReader(os.Stdin)
		s, _ := r.ReadString('\n')
		ok = strings.HasPrefix(strings.ToLower(strings.TrimSpace(s)), "y")
	}
	if ok {
		if err := sshpipe.Append(ak, line); err != nil {
			return err
		}
		fmt.Fprintf(out, "appended to %s\n", ak)
	} else {
		fmt.Fprintln(out, "not changed; add the line yourself")
	}
	key2, err := auth.LoadOrCreateServerKey(l.ServerKey(), l.ServerCert())
	if err != nil {
		return err
	}
	if target == "" {
		h, _ := os.Hostname()
		target = os.Getenv("USER") + "@" + h
	}
	var guestPub []byte
	if device.UUID != "" {
		guestPub = pub
	}
	code, err := auth.EncodeInvite(&pb.InviteCode{Version: 1, Transport: pb.TransportKind_TRANSPORT_SSH,
		Addresses: []string{target}, ServerKeyFingerprint: key2.Fingerprint[:], IdentityName: name, ReflopdPath: exe,
		SshHostKeys: hostKeys, ExpiresUnix: time.Now().Add(365 * 24 * time.Hour).Unix(),
		GpuUuid: device.UUID, GpuName: device.Name, SshGuestPublicKey: guestPub})
	if err != nil {
		return err
	}
	fmt.Fprintf(out, "\nGuest pairing code (SSH):\n\n  %s\n\nOn the Guest machine: reflop pair <code>\n", code)
	notifyReload()
	return nil
}

func usersCmd() *cobra.Command {
	cmd := &cobra.Command{
		Use:   "users",
		Short: "List paired identities",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			l, err := layout()
			if err != nil {
				return err
			}
			ids, err := auth.Open(l.Identities())
			if err != nil {
				return err
			}
			tw := tabwriter.NewWriter(cmd.OutOrStdout(), 0, 4, 2, ' ', 0)
			fmt.Fprintln(tw, "NAME\tGPU\tKEYS\tVIA\tCREATED\tSTATE")
			for _, id := range ids.List() {
				via := map[string]bool{}
				for _, k := range id.Keys {
					via[k.Via] = true
				}
				var vs []string
				for v := range via {
					vs = append(vs, v)
				}
				sort.Strings(vs)
				name, uuid, _ := strings.Cut(id.Name, "@")
				fmt.Fprintf(tw, "%s\t%s\t%d\t%s\t%s\t%s\n", name, gpuLabel(uuid), len(id.Keys), strings.Join(vs, ","), id.Created.Format("2006-01-02"), identityState(id))
			}
			if err := tw.Flush(); err != nil {
				return err
			}
			printGuestUnpaired(cmd.OutOrStdout(), ids.List())
			return nil
		},
	}
	cmd.AddCommand(usersDeleteCmd())
	return cmd
}

var identityIDRe = regexp.MustCompile(`^[0-9a-f]{32}$`)

func usersDeleteCmd() *cobra.Command {
	var selector string
	cmd := &cobra.Command{
		Use:     "delete <name>",
		Aliases: []string{"rm"},
		Short:   "Delete a revoked identity, its stored datasets and snapshots, its quotas, its allowances and its usage",
		Long: `Delete a revoked identity from reflopd. This removes it from ` + "`reflopd users`" + `,
deletes its datasets and snapshots on disk, clears its quotas and
allowances, removes it
from ` + "`reflopd usage`" + `, and frees the name for a new invite. The audit log
keeps its history.

Only revoked identities can be deleted; revoke an active one first:

  reflopd revoke alice
  reflopd users delete alice

Without --gpu this deletes every identity of the Guest (one per GPU it
paired with); with --gpu, or a name as shown (alice@gpu0), only that GPU's.`,
		Args: cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			l, err := layout()
			if err != nil {
				return err
			}
			ids, err := auth.Open(l.Identities())
			if err != nil {
				return err
			}
			targets, err := guestIdentities(ids, args[0], selector)
			if err != nil {
				return err
			}
			var active []auth.Identity
			for _, id := range targets {
				if !id.Revoked {
					active = append(active, id)
				}
			}
			if len(active) > 0 {
				// All or nothing: a half-deleted Guest is harder to reason about.
				arg := withGPU(args[0], selector)
				return exitWith(ExitUsage, fmt.Errorf("still active: %s; revoke it first with `reflopd revoke %s`, "+
					"or do both with `reflopd unpair %s`", identityNames(active), arg, arg))
			}
			for _, id := range targets {
				if err := deleteIdentity(cmd.OutOrStdout(), l, ids, id); err != nil {
					return err
				}
			}
			return nil
		},
	}
	cmd.Flags().StringVar(&selector, "gpu", "", "physical GPU index or UUID")
	return cmd
}

// deleteIdentity removes a revoked identity, its data, quotas, usage and SSH
// lines.
func deleteIdentity(out io.Writer, l paths.Layout, ids *auth.Store, id auth.Identity) error {
	name := id.Name
	// The id comes from our own file, but it becomes a path to delete.
	if !identityIDRe.MatchString(id.ID) {
		return fmt.Errorf("identity %q has a malformed id %q; not deleting any files", name, id.ID)
	}
	// The identity goes first: if that fails (the Guest was re-activated
	// meanwhile), its data must still be there.
	if _, err := ids.Delete(name); err != nil {
		if errors.Is(err, auth.ErrNotRevoked) {
			return exitWith(ExitUsage, err)
		}
		return err
	}
	for _, dir := range []string{l.IdentityStore(id.ID), l.IdentitySnapshots(id.ID)} {
		if err := os.RemoveAll(dir); err != nil {
			return fmt.Errorf("deleted %q, but not its data: %w; remove %s by hand", shown(name), err, dir)
		}
	}
	err := config.UpdateSettings(settingsPath(l), func(s *config.Settings) error {
		// Allowances go too (ADR-167): a later Guest paired under the same
		// name must not inherit them.
		_, hadQuota := s.Quotas[name]
		_, hadAllow := s.Allow[name]
		if !hadQuota && !hadAllow {
			return errNoChange
		}
		delete(s.Quotas, name)
		delete(s.Allow, name)
		return nil
	})
	if err != nil && !errors.Is(err, errNoChange) {
		return fmt.Errorf("deleted %q and its data, but not its quotas or allowances: %w", shown(name), err)
	}
	if ak, err := sshpipe.AuthorizedKeysPath(); err == nil {
		if n, err := sshpipe.RemoveIdentity(ak, id.ID); err == nil && n > 0 {
			fmt.Fprintf(out, "removed %d line(s) from %s\n", n, ak)
		}
	}
	if err := forgetUsage(l, id.ID); err != nil {
		return fmt.Errorf("deleted %q, but its usage is still in %s: %w", shown(name), usagePath(l), err)
	}
	fmt.Fprintf(out, "deleted %q, its stored datasets and snapshots, its quotas, its allowances and its usage\n", shown(name))
	if cfg, err := config.Load(l.ConfigFile(), settingsPath(l)); err == nil {
		if _, still := cfg.Quotas[name]; still {
			fmt.Fprintf(out, "note: %s still sets quotas for %q; a new identity with that name would get them\n", l.ConfigFile(), name)
		}
		if len(cfg.Allow[name]) > 0 {
			fmt.Fprintf(out, "note: %s still allows %s for %q; a new identity with that name would get them\n",
				l.ConfigFile(), strings.Join(cfg.Allow[name], ", "), name)
		}
	}
	return nil
}

func revokeCmd() *cobra.Command {
	var selector string
	cmd := &cobra.Command{
		Use:   "revoke <name>",
		Short: "Revoke a Guest: its keys stop working and its sessions end now",
		Long: `Revoke a Guest. Its keys stop working and its sessions end now.

Without --gpu this revokes every identity of the Guest (one per GPU it
paired with); with --gpu, or a name as shown (alice@gpu0), only that GPU's.`,
		Args: cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			l, err := layout()
			if err != nil {
				return err
			}
			ids, err := auth.Open(l.Identities())
			if err != nil {
				return err
			}
			targets, err := guestIdentities(ids, args[0], selector)
			if err != nil {
				return err
			}
			out := cmd.OutOrStdout()
			tellGuest := false
			for _, t := range targets {
				if t.Revoked {
					fmt.Fprintf(out, "%q was already revoked\n", shown(t.Name))
					continue
				}
				id, err := revokeIdentity(out, ids, t.Name)
				if err != nil {
					return err
				}
				fmt.Fprintf(out, "revoked %q\n", shown(t.Name))
				tellGuest = tellGuest || id.GuestUnpaired == nil
			}
			if tellGuest {
				fmt.Fprintln(out, "On the Guest machine, run `reflop status` and `reflop unpair <name>` to forget this pairing.")
			}
			fmt.Fprintf(out, "To delete it and its data and free the name: reflopd users delete %s\n", withGPU(args[0], selector))
			return nil
		},
	}
	cmd.Flags().StringVar(&selector, "gpu", "", "physical GPU index or UUID")
	return cmd
}

// revokeIdentity revokes name, removes its SSH lines and ends its sessions.
func revokeIdentity(out io.Writer, ids *auth.Store, name string) (*auth.Identity, error) {
	id, err := ids.Revoke(name)
	if err != nil {
		return nil, err
	}
	if ak, err := sshpipe.AuthorizedKeysPath(); err == nil {
		if n, err := sshpipe.RemoveIdentity(ak, id.ID); err == nil && n > 0 {
			fmt.Fprintf(out, "removed %d line(s) from %s\n", n, ak)
		}
	}
	notifyReload()
	// The name only: a hex-like name (cafe) must not reach session ids.
	_ = control("kill", map[string]any{"target": name, "names_only": true}, nil)
	return id, nil
}

func identityState(id auth.Identity) string {
	switch {
	case id.Revoked && id.GuestUnpaired != nil:
		return "unpaired by guest"
	case id.Revoked:
		return "revoked"
	}
	return "active"
}

// printGuestUnpaired asks the Owner to finish what `reflop unpair` started
// (ADR-025): the Guest revoked its own key, the Owner deletes the identity.
func printGuestUnpaired(out io.Writer, list []auth.Identity) {
	var names []string
	for _, id := range list {
		if id.Revoked && id.GuestUnpaired != nil {
			names = append(names, shown(id.Name))
		}
	}
	if len(names) == 0 {
		return
	}
	fmt.Fprintf(out, "\n%s ran `reflop unpair`: their keys no longer work. To delete them and their data and free the name:\n",
		strings.Join(names, ", "))
	for _, n := range names {
		fmt.Fprintf(out, "  reflopd unpair %s\n", n)
	}
}

func unpairCmd() *cobra.Command {
	var yes bool
	var selector string
	cmd := &cobra.Command{
		Use:   "unpair <name>",
		Short: "Forget a Guest: revoke it, then delete it, its datasets, snapshots, quotas and usage",
		Long: `Unpair a Guest: ` + "`reflopd revoke`" + ` and ` + "`reflopd users delete`" + ` in one step.
Its keys stop working, its sessions end, its datasets and snapshots are
deleted, it leaves ` + "`reflopd usage`" + `, and its name can be invited again. The
audit log keeps its history.

The Guest forgets this pairing with ` + "`reflop unpair <name>`" + `. Either side may go
first; after both, a new invite pairs them as if for the first time.

Without --gpu this unpairs every identity of the Guest (one per GPU it
paired with); with --gpu, or a name as shown (alice@gpu0), only that GPU's.
The question lists them.`,
		Args: cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			out := cmd.OutOrStdout()
			l, err := layout()
			if err != nil {
				return err
			}
			ids, err := auth.Open(l.Identities())
			if err != nil {
				return err
			}
			targets, err := guestIdentities(ids, args[0], selector)
			if err != nil {
				return err
			}
			names := identityNames(targets)
			if !yes {
				if !isTerminal(os.Stdin) {
					return exitWith(ExitUsage, fmt.Errorf("unpairing %s deletes its datasets and snapshots; pass --yes to confirm", names))
				}
				fmt.Fprintf(out, "Unpair %s? Its keys stop working and its datasets and snapshots are deleted. [y/N] ", names)
				ans, _ := bufio.NewReader(os.Stdin).ReadString('\n')
				if !strings.HasPrefix(strings.ToLower(strings.TrimSpace(ans)), "y") {
					fmt.Fprintln(out, "not changed")
					return nil
				}
			}
			for _, id := range targets {
				name := id.Name
				if !id.Revoked {
					if _, err := revokeIdentity(out, ids, name); err != nil {
						return err
					}
					fmt.Fprintf(out, "revoked %q\n", shown(name))
					var ok bool
					if id, ok = ids.Get(name); !ok {
						return fmt.Errorf("identity %q disappeared while unpairing", name)
					}
				}
				if err := deleteIdentity(out, l, ids, id); err != nil {
					return err
				}
				if id.GuestUnpaired != nil {
					fmt.Fprintf(out, "unpaired %q; the Guest had already run `reflop unpair`, so a new invite pairs them again\n", shown(name))
				} else {
					fmt.Fprintf(out, "unpaired %q. On the Guest machine, run `reflop status` and `reflop unpair <name>`; then pair with a new invite\n", shown(name))
				}
			}
			return nil
		},
	}
	cmd.Flags().BoolVarP(&yes, "yes", "y", false, "do not ask for confirmation")
	cmd.Flags().StringVar(&selector, "gpu", "", "physical GPU index or UUID")
	return cmd
}

func settingsPath(l paths.Layout) string { return filepath.Join(l.State, "settings.json") }

// head is s cut to its first n bytes: status and audit records come from
// files and a socket, and a short field must not crash the command.
func head(s string, n int) string {
	if len(s) < n {
		return s
	}
	return s[:n]
}

// errNoChange tells config.UpdateSettings that there is nothing to write.
var errNoChange = errors.New("no change")

// parseQuotaBytes reads a quota size. "unlimited" (or "none") clears it; 0
// is rejected, because 0 means unset and would allow everything (L5).
func parseQuotaBytes(flag, v string) (config.Bytes, error) {
	if isUnlimited(v) {
		return 0, nil
	}
	b, err := config.ParseBytes(v)
	if err != nil {
		return 0, fmt.Errorf("--%s: %w", flag, err)
	}
	if b == 0 {
		return 0, fmt.Errorf("--%s 0 would mean no limit; pass --%s unlimited to remove this quota", flag, flag)
	}
	return b, nil
}

func parseQuotaCount(flag, v string, max uint64) (uint64, error) {
	if isUnlimited(v) {
		return 0, nil
	}
	n, err := strconv.ParseUint(strings.TrimSpace(v), 10, 64)
	if err != nil {
		return 0, fmt.Errorf("--%s: %q is not a number or \"unlimited\"", flag, v)
	}
	if n == 0 {
		return 0, fmt.Errorf("--%s 0 would mean no limit; pass --%s unlimited to remove this quota", flag, flag)
	}
	if n > max {
		return 0, fmt.Errorf("--%s: at most %d", flag, max)
	}
	return n, nil
}

func isUnlimited(v string) bool {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "unlimited", "none":
		return true
	}
	return false
}

func quotaCmd() *cobra.Command {
	cmd := &cobra.Command{Use: "quota", Short: "Optional per-identity quotas (none are set by default)"}
	var devMem, storage, bw, sessions, wallMS, flops string
	var setGPU, clearGPU string
	set := &cobra.Command{
		Use:   "set <name>",
		Short: "Set quotas for an identity",
		Long: `Quotas are about fairness and are off by default: Owner and Guests agree on
usage among themselves. Only the values you pass change.

  reflopd quota set alice --device-memory 6GiB --max-sessions 1
  reflopd quota set alice --execute-wall-ms 60000 --storage 50GiB --upload-bandwidth 20MiB
  reflopd quota set alice --storage unlimited     remove one quota

A Guest paired with one GPU gets the quota on that GPU's pairing; one
paired with several needs --gpu. 0 is not accepted: use "unlimited" to
remove a quota.`,
		Args: cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			l, err := layout()
			if err != nil {
				return err
			}
			ids, err := auth.Open(l.Identities())
			if err != nil {
				return err
			}
			name, err := quotaIdentity(cmd.OutOrStdout(), ids, args[0], setGPU)
			if err != nil {
				return err
			}
			file, err := config.LoadFile(l.ConfigFile())
			if err != nil {
				return err
			}
			var cur config.Quota
			err = config.UpdateSettings(settingsPath(l), func(s *config.Settings) error {
				if s.Quotas == nil {
					s.Quotas = map[string]config.Quota{}
				}
				// Start from the quota in force: settings.json's entry
				// replaces reflopd.toml's whole entry for the name.
				var stored bool
				if cur, stored = s.Quotas[name]; !stored {
					cur = file.Quotas[name]
				}
				if err := applyQuotaFlags(cmd, &cur, devMem, storage, bw, sessions, wallMS, flops); err != nil {
					return err
				}
				// An empty entry still overrides one in reflopd.toml.
				if _, inFile := file.Quotas[name]; cur.IsZero() && !inFile {
					delete(s.Quotas, name)
				} else {
					s.Quotas[name] = cur
				}
				return nil
			})
			if err != nil {
				return err
			}
			notifyReload()
			fmt.Fprintf(cmd.OutOrStdout(), "quota for %q: %s\n", shown(name), describeQuota(cur))
			return nil
		},
	}
	set.Flags().StringVar(&devMem, "device-memory", "", "max device memory per graph (or unlimited)")
	set.Flags().StringVar(&sessions, "max-sessions", "", "max concurrent sessions (or unlimited)")
	set.Flags().StringVar(&wallMS, "execute-wall-ms", "", "wall-clock limit per execute, kills the worker (or unlimited)")
	set.Flags().StringVar(&flops, "execute-flops", "", "estimated FLOPs per execute (or unlimited)")
	set.Flags().StringVar(&storage, "storage", "", "dataset storage (or unlimited)")
	set.Flags().StringVar(&bw, "upload-bandwidth", "", "bytes per second the Guest may send: tensors, datasets, graphs (or unlimited)")
	set.Flags().StringVar(&setGPU, "gpu", "", "physical GPU index or UUID")
	clear := &cobra.Command{
		Use:   "clear <name>",
		Short: "Remove all quotas for an identity",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			l, err := layout()
			if err != nil {
				return err
			}
			name := args[0]
			err = config.UpdateSettings(settingsPath(l), func(s *config.Settings) error {
				// A quota stored under exactly this name goes, even one that
				// limits nobody (`reflopd quota show` marks those).
				if _, stored := s.Quotas[name]; !stored || clearGPU != "" {
					ids, err := auth.Open(l.Identities())
					if err != nil {
						return err
					}
					if name, err = quotaIdentity(cmd.OutOrStdout(), ids, args[0], clearGPU); err != nil {
						return err
					}
				}
				delete(s.Quotas, name)
				return nil
			})
			if err != nil {
				return err
			}
			notifyReload()
			fmt.Fprintf(cmd.OutOrStdout(), "cleared quotas for %q\n", shown(name))
			if file, err := config.LoadFile(l.ConfigFile()); err == nil {
				if q, ok := file.Quotas[name]; ok && !q.IsZero() {
					fmt.Fprintf(cmd.OutOrStdout(), "%s still sets %s for %q; remove it from that file too\n",
						l.ConfigFile(), describeQuota(q), shown(name))
				}
			}
			return nil
		},
	}
	clear.Flags().StringVar(&clearGPU, "gpu", "", "physical GPU index or UUID")
	show := &cobra.Command{
		Use:   "show",
		Short: "Show quotas",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			l, err := layout()
			if err != nil {
				return err
			}
			cfg, err := config.Load(l.ConfigFile(), settingsPath(l))
			if err != nil {
				return err
			}
			if len(cfg.Quotas) == 0 {
				fmt.Fprintln(cmd.OutOrStdout(), "no quotas set (the default)")
				return nil
			}
			ids, err := auth.Open(l.Identities())
			if err != nil {
				return err
			}
			for _, n := range slices.Sorted(maps.Keys(cfg.Quotas)) {
				fmt.Fprintf(cmd.OutOrStdout(), "%s: %s\n", shown(n), describeQuota(cfg.Quotas[n]))
				if orphanQuota(ids, n) {
					fmt.Fprintf(cmd.OutOrStdout(), "  limits nobody: no identity is named %q. Remove it with "+
						"`reflopd quota clear %s` and set it again (see `reflopd users`)\n", n, n)
				}
			}
			return nil
		},
	}
	cmd.AddCommand(set, clear, show)
	return cmd
}

// applyQuotaFlags sets the quotas `quota set` was given on cur. Counts are
// capped at the same bounds the config file is checked against.
func applyQuotaFlags(cmd *cobra.Command, cur *config.Quota, devMem, storage, bw, sessions, wallMS, flops string) error {
	f := cmd.Flags()
	for _, b := range []struct {
		flag string
		v    string
		dst  *config.Bytes
	}{{"device-memory", devMem, &cur.DeviceMemoryBytes}, {"storage", storage, &cur.StorageBytes},
		{"upload-bandwidth", bw, &cur.UploadBytesPerSec}} {
		if !f.Changed(b.flag) {
			continue
		}
		v, err := parseQuotaBytes(b.flag, b.v)
		if err != nil {
			return exitWith(ExitUsage, err)
		}
		*b.dst = v
	}
	for _, c := range []struct {
		flag string
		v    string
		max  uint64
		set  func(uint64)
	}{
		{"max-sessions", sessions, config.MaxQuotaSessions, func(n uint64) { cur.MaxSessions = uint32(n) }},
		{"execute-wall-ms", wallMS, config.MaxQuotaExecuteWallMS, func(n uint64) { cur.ExecuteWallMS = n }},
		{"execute-flops", flops, config.MaxQuotaExecuteFLOPs, func(n uint64) { cur.ExecuteFLOPs = n }},
	} {
		if !f.Changed(c.flag) {
			continue
		}
		n, err := parseQuotaCount(c.flag, c.v, c.max)
		if err != nil {
			return exitWith(ExitUsage, err)
		}
		c.set(n)
	}
	return nil
}

func describeQuota(q config.Quota) string {
	if q.IsZero() {
		return "none"
	}
	var p []string
	if q.DeviceMemoryBytes > 0 {
		p = append(p, "device memory "+q.DeviceMemoryBytes.String())
	}
	if q.MaxSessions > 0 {
		p = append(p, fmt.Sprintf("%d sessions", q.MaxSessions))
	}
	if q.ExecuteWallMS > 0 {
		p = append(p, fmt.Sprintf("%d ms per execute", q.ExecuteWallMS))
	}
	if q.ExecuteFLOPs > 0 {
		p = append(p, fmt.Sprintf("%d FLOPs per execute", q.ExecuteFLOPs))
	}
	if q.StorageBytes > 0 {
		p = append(p, "storage "+q.StorageBytes.String())
	}
	if q.UploadBytesPerSec > 0 {
		p = append(p, "upload "+q.UploadBytesPerSec.String()+"/s")
	}
	return strings.Join(p, ", ")
}

func railsCmd() *cobra.Command {
	cmd := &cobra.Command{Use: "rails", Short: "Safety rails that keep the machine alive (always on)"}
	show := &cobra.Command{
		Use:   "show",
		Short: "Show the active safety rails",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			l, err := layout()
			if err != nil {
				return err
			}
			cfg, err := config.Load(l.ConfigFile(), settingsPath(l))
			if err != nil {
				return err
			}
			r := cfg.Rails
			out := cmd.OutOrStdout()
			fmt.Fprintf(out, "disk free floor:  max(%d%%, %s) of the store filesystem\n", r.DiskFreeFloorPercent, r.DiskFreeFloorBytes)
			fmt.Fprintf(out, "host RAM floor:   %s stays available for you\n", r.HostRAMFloorBytes)
			fmt.Fprintf(out, "worker pids:      %d\n", r.MaxPIDs)
			l2 := cfg.Limits
			fmt.Fprintf(out, "protocol limits:  frame %s, %d nodes, %d dims, %d elements per tensor\n",
				l2.MaxFrameBytes, l2.MaxNodes, l2.MaxDims, l2.MaxTensorNumel)
			return nil
		},
	}
	var pct uint32
	var disk, ram string
	var pids uint32
	var force bool
	set := &cobra.Command{
		Use:   "set",
		Short: "Change a safety rail",
		Long: `Change safety rails. Defaults: disk max(10%, 20GiB), host RAM 4GiB, 4096 pids.

  reflopd rails set --disk-percent 15 --disk 50GiB
  reflopd rails set --ram 8GiB

The rails cannot be turned off: the minimums are 1% and 1GiB of disk, 512MiB
of RAM and 64 pids. Only the rails you pass change; the rest keep their
values, including ones set in reflopd.toml. Lowering one below its default
needs --force.`,
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			l, err := layout()
			if err != nil {
				return err
			}
			file, err := config.LoadFile(l.ConfigFile())
			if err != nil {
				return err
			}
			err = config.UpdateSettings(settingsPath(l), func(s *config.Settings) error {
				// Start from the rails in force, so a rail set in
				// reflopd.toml is kept.
				r := file.Rails
				if s.Rails != nil {
					r = *s.Rails
				}
				was := r
				f := cmd.Flags()
				if f.Changed("disk-percent") {
					r.DiskFreeFloorPercent = pct
				}
				if f.Changed("disk") {
					b, err := config.ParseBytes(disk)
					if err != nil {
						return err
					}
					r.DiskFreeFloorBytes = b
				}
				if f.Changed("ram") {
					b, err := config.ParseBytes(ram)
					if err != nil {
						return err
					}
					r.HostRAMFloorBytes = b
				}
				if f.Changed("pids") {
					r.MaxPIDs = pids
				}
				c := config.Defaults()
				c.Rails = r
				if err := c.Validate(); err != nil {
					return exitWith(ExitUsage, err)
				}
				// Only a value this command lowers below a default needs
				// --force; one already below was confirmed when it was set.
				low := r.LoweredBelowDefaults(was)
				if len(low) > 0 && !force {
					return exitWith(ExitUsage, fmt.Errorf("below the defaults (%s); pass --force to confirm", strings.Join(low, ", ")))
				}
				s.Rails = &r
				return nil
			})
			if err != nil {
				return err
			}
			notifyReload()
			fmt.Fprintln(cmd.OutOrStdout(), "rails updated")
			return nil
		},
	}
	set.Flags().Uint32Var(&pct, "disk-percent", 10, "keep this percent of the store filesystem free")
	set.Flags().StringVar(&disk, "disk", "20GiB", "keep at least this much disk free")
	set.Flags().StringVar(&ram, "ram", "4GiB", "keep at least this much host RAM available")
	set.Flags().Uint32Var(&pids, "pids", 4096, "max processes/threads per worker")
	set.Flags().BoolVar(&force, "force", false, "allow values below the defaults (never below the minimums)")
	cmd.AddCommand(show, set)
	return cmd
}

func pauseCmd() *cobra.Command {
	var now bool
	cmd := &cobra.Command{
		Use:   "pause",
		Short: "Queue new Guest work (with --now, also free the GPU right away)",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			var r server.PauseResult
			if err := control("pause", map[string]bool{"now": now}, &r); err != nil {
				return err
			}
			fmt.Fprintln(cmd.OutOrStdout(), "paused")
			if now {
				fmt.Fprintf(cmd.OutOrStdout(), "%d session(s) suspended (GPU memory moved to host RAM until `reflopd resume`), "+
					"%d CPU session(s) frozen, %d killed\n", r.Suspended, r.Frozen, r.Killed)
				for _, n := range r.Notes {
					fmt.Fprintln(cmd.OutOrStdout(), "  "+n)
				}
			}
			return nil
		},
	}
	cmd.Flags().BoolVar(&now, "now", false, "also suspend running GPU workers (their GPU memory moves to host RAM) "+
		"and freeze CPU workers; workers that cannot be suspended are killed")
	return cmd
}

func resumeCmd() *cobra.Command {
	return &cobra.Command{Use: "resume", Short: "Resume Guest work", Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			if err := control("resume", nil, nil); err != nil {
				return err
			}
			fmt.Fprintln(cmd.OutOrStdout(), "resumed")
			return nil
		}}
}

func killCmd() *cobra.Command {
	return &cobra.Command{Use: "kill <name|session-id>", Short: "Kill a Guest's sessions (on every GPU) or one session",
		Args: cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			var r map[string]int
			if err := control("kill", map[string]string{"target": args[0]}, &r); err != nil {
				return err
			}
			fmt.Fprintf(cmd.OutOrStdout(), "killed %d session(s)\n", r["killed"])
			return nil
		}}
}

func yieldCmd() *cobra.Command {
	var auto, off, susp bool
	cmd := &cobra.Command{
		Use:   "yield [--auto [--suspend] | --off]",
		Short: "Pause Guests automatically while you use the GPU (no flags: show the setting)",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			l, err := layout()
			if err != nil {
				return err
			}
			if !auto && !off && !susp {
				cfg, err := config.Load(l.ConfigFile(), settingsPath(l))
				if err != nil {
					return err
				}
				fmt.Fprintf(cmd.OutOrStdout(), "auto-yield %s\n", yieldState(cfg.Yield.Auto, cfg.Yield.Suspend))
				return nil
			}
			if auto == off {
				return exitWith(ExitUsage, errors.New("pass --auto or --off"))
			}
			if susp && !auto {
				return exitWith(ExitUsage, errors.New("--suspend goes with --auto"))
			}
			err = config.UpdateSettings(settingsPath(l), func(s *config.Settings) error {
				v, sv := auto, susp
				s.Yield, s.YieldSuspend = &v, &sv
				return nil
			})
			if err != nil {
				return err
			}
			_ = control("yield", map[string]bool{"auto": auto, "suspend": susp}, nil)
			fmt.Fprintf(cmd.OutOrStdout(), "auto-yield %s\n", yieldState(auto, susp))
			return nil
		},
	}
	cmd.Flags().BoolVar(&auto, "auto", false, "turn auto-yield on")
	cmd.Flags().BoolVar(&off, "off", false, "turn auto-yield off")
	cmd.Flags().BoolVar(&susp, "suspend", false, "with --auto: also move paused Guests' GPU memory to host RAM (needs free host RAM)")
	return cmd
}

// yieldState describes an auto-yield setting; suspend counts only with auto.
func yieldState(auto, suspend bool) string {
	if !auto {
		return "off"
	}
	if suspend {
		return "on (suspending Guests: their GPU memory moves to host RAM while you use the GPU)"
	}
	return "on"
}

func sayCmd() *cobra.Command {
	return &cobra.Command{Use: "say <message>", Short: "Send a message to connected Guests", Args: cobra.MinimumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			return control("say", map[string]string{"text": strings.Join(args, " ")}, nil)
		}}
}

func statusCmd() *cobra.Command {
	var asJSON bool
	cmd := &cobra.Command{
		Use:   "status",
		Short: "Show whether reflopd runs, where it listens, and its sessions",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			var st server.StatusView
			if err := control("status", nil, &st); err != nil {
				return err
			}
			if asJSON {
				return json.NewEncoder(cmd.OutOrStdout()).Encode(st)
			}
			if err := printStatus(cmd.OutOrStdout(), st, false); err != nil {
				return err
			}
			if l, err := layout(); err == nil {
				if ids, err := auth.Open(l.Identities()); err == nil {
					printGuestUnpaired(cmd.OutOrStdout(), ids.List())
				}
			}
			return nil
		},
	}
	cmd.Flags().BoolVar(&asJSON, "json", false, "JSON output")
	return cmd
}

func topCmd() *cobra.Command {
	var watch bool
	cmd := &cobra.Command{
		Use:   "top",
		Short: "Live view of sessions (memory, executes, FLOPs)",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			for {
				var st server.StatusView
				if err := control("top", nil, &st); err != nil {
					return err
				}
				if watch {
					fmt.Fprint(cmd.OutOrStdout(), "\x1b[H\x1b[2J")
				}
				printStatus(cmd.OutOrStdout(), st, true)
				if !watch {
					return nil
				}
				time.Sleep(2 * time.Second)
			}
		},
	}
	cmd.Flags().BoolVarP(&watch, "watch", "w", false, "refresh every 2 seconds")
	return cmd
}

func printStatus(out io.Writer, st server.StatusView, detail bool) error {
	state := "serving"
	if st.Paused {
		state = "paused"
	}
	if st.Yielding {
		state = "yielding to the Owner"
	}
	// Every string from the daemon goes through clean: some of them carry
	// text that Guest requests shaped.
	fmt.Fprintf(out, "reflopd %s, up %s, %s (level %d)\n", clean(st.Version), clean(st.Uptime), state, st.Level)
	fmt.Fprintf(out, "listen:   %s\n", strings.Join(cleanAll(st.Listen), ", "))
	fmt.Fprintf(out, "key:      %s\n", clean(head(st.Fingerprint, 16)))
	fmt.Fprintf(out, "runtime:  %s\n", clean(st.Runtime))
	fmt.Fprintf(out, "devices:  %s\n", strings.Join(cleanAll(st.Devices), "; "))
	fmt.Fprintf(out, "sandbox:  %s\n", strings.Join(cleanAll(st.Sandbox), ", "))
	if st.Checkpoints != "" {
		fmt.Fprintf(out, "checkpoints: %s\n", clean(st.Checkpoints))
	}
	fmt.Fprintf(out, "%d connection(s), %d session(s)\n", st.Connections, len(st.Sessions))
	if len(st.Sessions) == 0 {
		return nil
	}
	tw := tabwriter.NewWriter(out, 0, 4, 2, ' ', 0)
	if detail {
		fmt.Fprintln(tw, "SESSION\tIDENTITY\tDEVICE\tAGE\tEXECUTES\tTFLOP\tHOST MEM\tDEVICE MEM\tHANDLES\tGRAPHS")
	} else {
		fmt.Fprintln(tw, "SESSION\tIDENTITY\tDEVICE\tAGE\tEXECUTES\tATTACHED")
	}
	for _, s := range st.Sessions {
		s.ID, s.Identity, s.Device, s.Age = clean(s.ID), clean(s.Identity), clean(s.Device), clean(s.Age)
		if detail {
			fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%d\t%.2f\t%s\t%s\t%d\t%d\n", head(s.ID, 8), shown(s.Identity), s.Device, s.Age, s.Executes,
				float64(s.FLOPs)/1e12, humanBytes(s.HostMemory), humanBytes(s.DeviceAlloc), s.Handles, s.Graphs)
		} else {
			att := fmt.Sprint(s.Attached)
			if s.Suspended {
				att += " (suspended)"
			}
			fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%d\t%s\n", head(s.ID, 8), shown(s.Identity), s.Device, s.Age, s.Executes, att)
		}
	}
	return tw.Flush()
}

func auditCmd() *cobra.Command {
	var name string
	var since time.Duration
	var limit int
	cmd := &cobra.Command{
		Use:   "audit",
		Short: "Show the audit log (never tensor contents)",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			l, err := layout()
			if err != nil {
				return err
			}
			// The log keeps every identity's history, deleted ones too.
			match := func(r audit.Record) bool { return name == "" || matchesName(r.Identity, name) }
			recs, err := audit.QueryFunc(l.Audit(), match, time.Now().Add(-since), limit)
			if err != nil {
				return err
			}
			for _, r := range recs {
				fields := ""
				if len(r.Fields) > 0 {
					keys := make([]string, 0, len(r.Fields))
					for k := range r.Fields {
						keys = append(keys, k)
					}
					sort.Strings(keys)
					var parts []string
					for _, k := range keys {
						parts = append(parts, fmt.Sprintf("%s=%v", k, r.Fields[k]))
					}
					fields = " " + strings.Join(parts, " ")
				}
				sess := ""
				if r.Session != "" {
					sess = " " + head(r.Session, 8)
				}
				// Fields hold worker error messages and other text that
				// Guest requests shaped.
				line := fmt.Sprintf("%s %-10s%s %s%s", r.Time.Local().Format("01-02 15:04:05"), shown(r.Identity), sess, r.Event, fields)
				fmt.Fprintln(cmd.OutOrStdout(), clean(line))
			}
			return nil
		},
	}
	cmd.Flags().StringVar(&name, "name", "", "only this Guest (every GPU) or identity (alice@gpu0)")
	cmd.Flags().DurationVar(&since, "since", 24*time.Hour, "how far back")
	cmd.Flags().IntVar(&limit, "limit", 200, "max records")
	return cmd
}

func selftestCmd() *cobra.Command {
	var security, weak bool
	cmd := &cobra.Command{
		Use:   "selftest",
		Short: "Run a sandboxed worker on every device and check it",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			l, err := layout()
			if err != nil {
				return err
			}
			skipped, err := runSelftest(context.Background(), cmd.OutOrStdout(),
				server.Options{Layout: l, AcceptWeakIsolation: weak}, security)
			if err == nil && len(skipped) > 0 {
				err = fmt.Errorf("not every device was tested (%d skipped); run the self-test again once GPU memory is free", len(skipped))
			}
			return err
		},
	}
	cmd.Flags().BoolVar(&security, "security", false, "also verify isolation (no_new_privs, seccomp, environment, sockets)")
	cmd.Flags().BoolVar(&weak, "accept-weak-isolation", false, "test workers even if Landlock or seccomp is unavailable (dangerous)")
	return cmd
}

// runSelftest returns the devices it skipped because their GPU memory was
// full (see Server.SelfTest).
func runSelftest(ctx context.Context, out io.Writer, opts server.Options, security bool) ([]string, error) {
	opts.SkipProbe = true
	opts.SkipLeftoverCleanup = true // a running daemon may be writing
	srv, err := server.New(opts)
	if err != nil {
		return nil, err
	}
	if err := srv.Prepare(ctx); err != nil {
		return nil, err
	}
	return srv.SelfTest(ctx, out, security)
}
