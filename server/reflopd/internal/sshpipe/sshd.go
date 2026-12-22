// SPDX-License-Identifier: Apache-2.0

package sshpipe

import (
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"encoding/pem"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"golang.org/x/crypto/ssh"
)

// safeEnv are the variables distributions let ssh clients set: language and
// terminal colors. They change nothing about which programs run.
var safeEnv = []string{"LANG", "LANGUAGE", "LC_*", "COLORTERM", "NO_COLOR"}

// SSHDEnvironment reports what sshd lets an ssh client put into the
// environment of a forced command. sshd starts the command through the
// account's shell, so a variable such as LD_PRELOAD or BASH_ENV acts before
// the command line is read, and neither `restrict` nor the line itself can
// stop it (ADR-195). It asks sshd for its settings for user, which needs no
// root: sshd only wants a host key, and gets a new one. The answer is for a
// client on this machine; see AddressRules.
func SSHDEnvironment(user string) ([]string, error) {
	bin, err := sshd()
	if err != nil {
		return nil, err
	}
	dir, err := os.MkdirTemp("", "reflop-sshd-")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(dir)
	_, key, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		return nil, err
	}
	block, err := ssh.MarshalPrivateKey(key, "")
	if err != nil {
		return nil, err
	}
	hostKey := filepath.Join(dir, "key")
	if err := os.WriteFile(hostKey, pem.EncodeToMemory(block), 0o600); err != nil {
		return nil, err
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, bin, "-T", "-h", hostKey, "-C", "user="+user+",host=localhost,addr=127.0.0.1,laddr=127.0.0.1,lport=22")
	out, err := cmd.Output()
	if err != nil {
		var x *exec.ExitError
		if errors.As(err, &x) {
			return nil, fmt.Errorf("%s -T: %.300s", bin, strings.TrimSpace(string(x.Stderr)))
		}
		return nil, err
	}
	return envFindings(string(out)), nil
}

var sshdConfig = "/etc/ssh/sshd_config"

// AddressRules reports whether sshd's configuration has Match rules that
// depend on where a client connects from or to. Such a rule can allow more
// than SSHDEnvironment sees.
func AddressRules() bool { return addressRules(sshdConfig, 0) }

func addressRules(file string, depth int) bool {
	if depth > 16 {
		return false // sshd stops there too, with an error
	}
	b, err := os.ReadFile(file)
	if err != nil {
		return false
	}
	for line := range strings.Lines(string(b)) {
		key, args := directive(line)
		switch key {
		case "match":
			for _, w := range args {
				w, _, _ = strings.Cut(strings.ToLower(w), "=")
				if slices.Contains([]string{"address", "localaddress", "host", "localport", "rdomain"}, w) {
					return true
				}
			}
		case "include":
			for _, p := range args {
				if !filepath.IsAbs(p) {
					p = filepath.Join(filepath.Dir(sshdConfig), p)
				}
				files, _ := filepath.Glob(p)
				for _, inc := range files {
					if addressRules(inc, depth+1) {
						return true
					}
				}
			}
		}
	}
	return false
}

// directive splits a line of sshd_config into its keyword, in lower case, and
// its arguments: `Key value`, `Key=value`, `Key "a value"`, `Key 'a value'`,
// `Key a\\ value`.
func directive(line string) (key string, args []string) {
	line = strings.TrimSpace(line)
	i := strings.IndexAny(line, " \t=")
	if i < 0 {
		return strings.ToLower(line), nil
	}
	key = strings.ToLower(line[:i])
	rest := strings.TrimPrefix(strings.TrimLeft(line[i:], " \t"), "=")
	var word strings.Builder
	var quote rune
	escaped, any := false, false
	for _, r := range rest + " " {
		switch {
		case escaped:
			if r != '"' && r != '\'' && r != '\\' && (r != ' ' || quote != 0) {
				word.WriteRune('\\') // not an escape
			}
			word.WriteRune(r)
			escaped = false
		case r == '\\':
			escaped, any = true, true
		case quote == 0 && (r == '"' || r == '\''):
			quote, any = r, true
		case quote != 0 && r == quote:
			quote = 0
		case quote == 0 && (r == ' ' || r == '\t'):
			if any {
				args = append(args, word.String())
			}
			word.Reset()
			any = false
		default:
			word.WriteRune(r)
			any = true
		}
	}
	return key, args
}

func sshd() (string, error) {
	if p := os.Getenv("REFLOP_SSHD"); p != "" {
		return p, nil // tests and unusual sshd setups
	}
	if p, err := exec.LookPath("sshd"); err == nil {
		return p, nil
	}
	const usual = "/usr/sbin/sshd" // not in every user's PATH
	if _, err := os.Stat(usual); err != nil {
		return "", errors.New("sshd is not installed")
	}
	return usual, nil
}

// envFindings reads the output of `sshd -T`.
func envFindings(settings string) []string {
	var out []string
	for line := range strings.Lines(settings) {
		k, v, _ := strings.Cut(strings.TrimSpace(line), " ")
		switch strings.ToLower(k) {
		case "acceptenv":
			for _, name := range strings.Fields(v) {
				if !safe(name) {
					out = append(out, "AcceptEnv "+name)
				}
			}
		case "permituserenvironment":
			if v != "no" && slices.ContainsFunc(strings.Split(v, ","), func(p string) bool { return !safe(p) }) {
				out = append(out, "PermitUserEnvironment "+v)
			}
		}
	}
	return out
}

// safe reports whether every variable the AcceptEnv pattern name covers is
// in safeEnv: the name itself, or a narrower LC_ pattern.
func safe(name string) bool {
	for _, s := range safeEnv {
		if ok, _ := path.Match(s, name); ok && (s == name || strings.HasSuffix(s, "*")) {
			return true
		}
	}
	return false
}
