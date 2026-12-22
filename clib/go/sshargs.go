// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os/exec"
	"strings"
	"time"
)

// sshOptions are the options of every SSH pipe connection, the same as the
// Python client's (_sshhost.py). ssh reads no configuration file (-F none):
// options cannot take back what a file adds to a list, such as SendEnv or
// another IdentityFile. userSSHOptions brings back what the connection
// itself needs (ADR-195).
var sshOptions = []string{"-F", "none", "-o", "PreferredAuthentications=publickey", "-o", "IdentityAgent=none",
	"-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "-o", "IdentitiesOnly=yes",
	"-o", "ForwardAgent=no", "-o", "ForwardX11=no", "-o", "ClearAllForwardings=yes",
	"-o", "PermitLocalCommand=no", "-o", "StrictHostKeyChecking=yes", "-o", "UpdateHostKeys=no"}

// What userSSHOptions keeps of the user's ssh configuration, by the names
// `ssh -G` prints: see _sshhost.py.
var (
	sshReach = []string{"hostname", "port", "user"}
	sshKeep  = []string{"addressfamily", "bindaddress", "bindinterface", "canonicaldomains", "ciphers", "compression",
		"connectionattempts", "connecttimeout", "ipqos", "kexalgorithms", "macs", "proxyusefdpass", "rekeylimit",
		"serveralivecountmax", "tcpkeepalive",
		"requiredrsasize", "revokedhostkeys"} // these two only refuse keys
	sshKeepUnpinned = []string{"checkhostip", "globalknownhostsfile", "hostkeyalias", "knownhostscommand",
		"userknownhostsfile", "verifyhostkeydns"}
)

func sshArgs(bin string, e *serverEntry) ([]string, error) {
	if len(e.Addresses) == 0 {
		return nil, errors.New("servers.json: no SSH target")
	}
	pinned, err := pinnedHostArgs(e)
	if err != nil {
		return nil, err
	}
	user, err := userSSHOptions(bin, e.Addresses[0], e.SSHPort, pinned != nil)
	if err != nil {
		return nil, err
	}
	args := append([]string{"-T"}, sshOptions...)
	args = append(args, pinned...)
	args = append(args, user...)
	args = append(args, "-i", e.keyPath())
	if e.SSHPort != nil {
		args = append(args, "-p", fmt.Sprint(*e.SSHPort))
	}
	return append(args, "--", e.Addresses[0], "reflop-stdio"), nil
}

// userSSHOptions returns the user's ssh settings for target that say how to
// reach it, as options. `ssh -G` prints them and connects to nothing.
func userSSHOptions(bin, target string, port *int, pinned bool) ([]string, error) {
	var args []string
	if port != nil {
		args = []string{"-p", fmt.Sprint(*port)}
	}
	// With the command: a "Match command" or "Match sessiontype" may choose the
	// route. ssh refuses one next to a RemoteCommand of the user's.
	args = append(args, "--", target, "reflop-stdio")
	mine, err := sshSettings(bin, target, append([]string{"-G", "-o", "RemoteCommand=none"}, args...))
	if err != nil {
		return nil, err
	}
	def, err := sshSettings(bin, target, append([]string{"-G", "-F", "none"}, args...))
	if err != nil {
		return nil, err
	}
	var out []string
	for _, k := range sshReach {
		if v, ok := mine[k]; ok {
			// ssh expands HostName again: "%" (an IPv6 zone) must be doubled.
			// Newer versions expand User too; ask only if it matters.
			twice := k == "hostname"
			if k == "user" && strings.Contains(v, "%") {
				a, err := sshSettings(bin, target, []string{"-G", "-F", "none", "-o", "User=a%%b", "--", "h"})
				if err != nil {
					return nil, err
				}
				twice = a["user"] == "a%b"
			}
			if twice {
				v = strings.ReplaceAll(v, "%", "%%")
			}
			out = append(out, "-o", k+"="+sshWord(v))
		}
	}
	keep := sshKeep
	if !pinned {
		keep = append(keep[:len(keep):len(keep)], sshKeepUnpinned...)
	}
	for _, k := range keep {
		if v, ok := mine[k]; ok && v != def[k] {
			if strings.HasSuffix(k, "knownhostsfile") {
				v = sshFiles(k, v)
			} else if k == "revokedhostkeys" {
				v = sshWord(strings.ReplaceAll(v, "%", "%%")) // expanded again, like HostName
			}
			out = append(out, "-o", k+"="+v)
		}
	}
	if v := mine["proxyjump"]; v != "" && v != "none" {
		out = append(out, "-o", "proxycommand="+jumpCommand(bin, v))
	} else if v := mine["proxycommand"]; v != "" && v != "none" {
		out = append(out, "-o", "proxycommand="+v)
	}
	return out, nil
}

// sshFiles quotes the files of a list as `ssh -G` prints it: one space
// between two, and no quotes around a name that has spaces itself. A new name
// starts with "/" or "~"; any other word belongs to the name before it. ssh
// prints the user's files with their "%h" expanded and expands them again; it
// never expands the global ones.
func sshFiles(key, value string) string {
	var names []string
	for i, w := range strings.Split(value, " ") {
		if i == 0 || strings.HasPrefix(w, "/") || strings.HasPrefix(w, "~") {
			names = append(names, w)
		} else {
			names[len(names)-1] += " " + w
		}
	}
	for i, n := range names {
		if key == "userknownhostsfile" {
			n = strings.ReplaceAll(n, "%", "%%")
		}
		names[i] = sshWord(n)
	}
	return strings.Join(names, " ")
}

// sshWord is one word of an option, quoted if ssh would read it as another.
func sshWord(v string) string {
	if !strings.ContainsAny(v, " \t\"'\\#") {
		return v
	}
	return `"` + strings.NewReplacer(`\`, `\\`, `"`, `\"`).Replace(v) + `"`
}

func sshSettings(bin, target string, args []string) (map[string]string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, bin, args...)
	cmd.WaitDelay = time.Second
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	if err := cmd.Run(); err != nil {
		if why := strings.TrimSpace(stderr.String()); why != "" {
			return nil, fmt.Errorf("ssh cannot read its settings for %s (ssh: %.300s)", target, sanitize(why))
		}
		return nil, fmt.Errorf("ssh cannot read its settings for %s: %w", target, err)
	}
	out := map[string]string{}
	for line := range strings.Lines(stdout.String()) {
		k, v, _ := strings.Cut(strings.TrimRight(line, "\r\n"), " ")
		if k = strings.ToLower(k); out[k] == "" {
			out[k] = v
		}
	}
	return out, nil
}

// jumpCommand is ProxyJump as the ProxyCommand ssh makes of it, but without
// -F: the jump hosts are the user's own, with the user's settings for them.
// Tokens in them ("jump-%h") are left for ssh to expand, as it does itself.
func jumpCommand(bin, hops string) string {
	first, last := "", hops
	if i := strings.LastIndexByte(hops, ','); i >= 0 {
		first, last = hops[:i], hops[i+1:]
	}
	user, host, port := "", last, ""
	if i := strings.LastIndexByte(last, '@'); i >= 0 {
		user, host = last[:i], last[i+1:]
	}
	if rest, ok := strings.CutPrefix(host, "["); ok { // an address
		host, port, _ = strings.Cut(rest, "]")
		port = strings.TrimPrefix(port, ":")
	} else if i := strings.LastIndexByte(host, ':'); i >= 0 {
		host, port = host[:i], host[i+1:]
	}
	q := func(s string) string { return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'" }
	cmd := strings.ReplaceAll(q(bin), "%", "%%")
	for _, o := range [][2]string{{" -l ", user}, {" -p ", port}, {" -J ", first}} {
		if o[1] != "" {
			cmd += o[0] + q(o[1])
		}
	}
	return cmd + " -W '[%h]:%p' -- " + q(host)
}
