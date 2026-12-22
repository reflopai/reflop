// SPDX-License-Identifier: Apache-2.0

// Package sshpipe manages SSH pipe mode (PLAN.md §4.4, §15.4): the Guest's
// key goes into authorized_keys with restrict and a forced command, so SSH
// is a pipe that can only run `reflopd serve --stdio`, never a shell.
package sshpipe

import (
	"bufio"
	"bytes"
	"crypto/ed25519"
	"encoding/base64"
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/reflopai/reflop/server/reflopd/internal/config"
	"github.com/reflopai/reflop/server/reflopd/internal/paths"
)

// Marker tags reflop-managed lines.
const Marker = "reflop-identity="

// ParseEd25519 parses "ssh-ed25519 AAAA… [comment]".
func ParseEd25519(line string) (ed25519.PublicKey, string, error) {
	f := strings.Fields(strings.TrimSpace(line))
	if len(f) < 2 || f[0] != "ssh-ed25519" {
		return nil, "", errors.New("expected an ssh-ed25519 public key (from `reflop key --ssh`)")
	}
	raw, err := base64.StdEncoding.DecodeString(f[1])
	if err != nil {
		return nil, "", errors.New("bad base64 in the public key")
	}
	readStr := func(b []byte) ([]byte, []byte, error) {
		if len(b) < 4 {
			return nil, nil, errors.New("truncated key")
		}
		n := binary.BigEndian.Uint32(b)
		if uint32(len(b)-4) < n {
			return nil, nil, errors.New("truncated key")
		}
		return b[4 : 4+n], b[4+n:], nil
	}
	typ, rest, err := readStr(raw)
	if err != nil || string(typ) != "ssh-ed25519" {
		return nil, "", errors.New("not an ed25519 key")
	}
	pub, rest, err := readStr(rest)
	if err != nil || len(pub) != ed25519.PublicKeySize || len(rest) != 0 {
		return nil, "", errors.New("malformed ed25519 key")
	}
	comment := ""
	if len(f) > 2 {
		comment = strings.Join(f[2:], " ")
	}
	return ed25519.PublicKey(pub), comment, nil
}

// AuthorizedKeysLine builds the exact restricted line. sshd runs the forced
// command through the Owner's shell, so the reflopd path, REFLOP_HOME and
// the run directory are shell-quoted (SEC_SWEEP I1), then escaped for
// authorized_keys. sshd's session does not have reflopd's environment, so
// the command carries what decides where the daemon's sockets are: the
// Level 1 switch and the run directory of the layout l (ADR-092).
func AuthorizedKeysLine(reflopd, identityID, key string, l paths.Layout) (string, error) {
	f := strings.Fields(key)
	if len(f) < 2 {
		return "", errors.New("malformed public key")
	}
	env := ""
	if h := os.Getenv("REFLOP_HOME"); h != "" {
		q, err := shellQuote(h)
		if err != nil {
			return "", fmt.Errorf("REFLOP_HOME: %w", err)
		}
		env = "REFLOP_HOME=" + q + " "
	} else if l.System {
		env = "REFLOP_SYSTEM=1 "
	}
	exe, err := shellQuote(reflopd)
	if err != nil {
		return "", fmt.Errorf("reflopd path: %w", err)
	}
	if strings.Trim(identityID, "0123456789abcdef") != "" {
		return "", errors.New("identity id must be hex")
	}
	cmd := fmt.Sprintf("%s%s serve --stdio --identity %s", env, exe, identityID)
	if l.Run != "" {
		run, err := shellQuote(l.Run)
		if err != nil {
			return "", fmt.Errorf("run directory: %w", err)
		}
		cmd += " --run-dir " + run
	}
	return fmt.Sprintf(`restrict,command="%s" %s %s %s%s`, strings.ReplaceAll(cmd, `"`, `\"`), f[0], f[1], Marker, identityID), nil
}

// shellQuote quotes s for sh unless it is made only of safe characters.
// Inside single quotes nothing is special, and an embedded single quote is
// written as close-quote, backslash-quote, reopen-quote. sshd unescapes
// only \" in command="", so the result survives both layers.
func shellQuote(s string) (string, error) {
	if s == "" || strings.ContainsAny(s, "\x00\n\r") {
		return "", errors.New("empty, or contains a NUL or newline")
	}
	safe := true
	for _, c := range s {
		if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || strings.ContainsRune("_@%+=:,./-", c)) {
			safe = false
			break
		}
	}
	if safe {
		return s, nil
	}
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'", nil
}

// AuthorizedKeysPath is the Owner's (or the reflop user's) authorized_keys.
func AuthorizedKeysPath() (string, error) {
	if p := os.Getenv("REFLOP_AUTHORIZED_KEYS"); p != "" {
		return p, nil // tests and unusual sshd setups
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(home, ".ssh", "authorized_keys"), nil
}

// target is the file to rewrite for path, and the mode to give it: a
// symlinked authorized_keys (a dotfiles setup) is rewritten where it points,
// as sshd reads it, and keeps its link; an existing file keeps its mode.
func target(path string) (string, os.FileMode, error) {
	real, err := filepath.EvalSymlinks(path)
	if errors.Is(err, os.ErrNotExist) {
		if _, lerr := os.Lstat(path); lerr == nil {
			return "", 0, fmt.Errorf("%s is a symlink to a file that does not exist; create it or remove the link", path)
		}
		return path, 0o600, nil
	}
	if err != nil {
		return "", 0, err
	}
	st, err := os.Stat(real)
	if err != nil {
		return "", 0, err
	}
	if !st.Mode().IsRegular() {
		return "", 0, fmt.Errorf("%s is not a regular file", real)
	}
	return real, st.Mode().Perm(), nil
}

// Append adds a line atomically, keeping the file's mode (and a symlink).
func Append(path, line string) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	path, mode, err := target(path)
	if err != nil {
		return err
	}
	old, err := os.ReadFile(path)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	if bytes.Contains(old, []byte(line)) {
		return nil
	}
	if len(old) > 0 && !bytes.HasSuffix(old, []byte("\n")) {
		old = append(old, '\n')
	}
	return config.WriteFileAtomic(path, append(old, []byte(line+"\n")...), mode)
}

// RemoveIdentity deletes the managed lines for an identity, keeping the
// file's mode (and a symlink).
func RemoveIdentity(path, identityID string) (int, error) {
	path, mode, err := target(path)
	if err != nil {
		return 0, err
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return 0, err
	}
	var keep []string
	n := 0
	for _, l := range strings.Split(strings.TrimRight(string(b), "\n"), "\n") {
		if strings.Contains(l, Marker+identityID) {
			n++
			continue
		}
		keep = append(keep, l)
	}
	if n == 0 {
		return 0, nil
	}
	return n, config.WriteFileAtomic(path, []byte(strings.Join(keep, "\n")+"\n"), mode)
}

// Finding is a doctor result.
type Finding struct {
	Line     int
	Critical bool
	Msg      string
}

// Scan reports reflop-managed keys missing restrict or command=.
func Scan(path string) ([]Finding, error) {
	f, err := os.Open(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, err
	}
	defer f.Close()
	var out []Finding
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64<<10), 1<<20)
	i := 0
	for sc.Scan() {
		i++
		l := strings.TrimSpace(sc.Text())
		if !strings.Contains(l, Marker) {
			continue
		}
		opts := ""
		if !strings.HasPrefix(l, "ssh-") {
			opts = optionsField(l)
		}
		if !hasOpt(opts, "restrict") {
			out = append(out, Finding{i, true, "reflop key without `restrict`: this key can open a shell"})
		}
		if !strings.Contains(opts, `command="`) || !strings.Contains(opts, "serve --stdio --identity") {
			out = append(out, Finding{i, true, "reflop key without the forced command: this key can run anything"})
		}
	}
	return out, sc.Err()
}

// Managed counts the keys reflopd added to path.
func Managed(path string) (int, error) {
	managed, _, err := keyLines(path)
	return len(managed), err
}

// Unmanaged returns the line numbers of the other keys in path.
func Unmanaged(path string) ([]int, error) {
	_, other, err := keyLines(path)
	return other, err
}

func keyLines(path string) (managed, other []int, err error) {
	b, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil, nil
	}
	if err != nil {
		return nil, nil, err
	}
	for i, l := range strings.Split(string(b), "\n") {
		switch l = strings.TrimSpace(l); {
		case l == "" || l[0] == '#':
		case strings.Contains(l, Marker):
			managed = append(managed, i+1)
		default:
			other = append(other, i+1)
		}
	}
	return managed, other, nil
}

// optionsField returns the options of an authorized_keys line: everything
// before the first space that is outside double quotes.
func optionsField(l string) string {
	inQ := false
	for i := 0; i < len(l); i++ {
		switch l[i] {
		case '\\':
			i++
		case '"':
			inQ = !inQ
		case ' ', '\t':
			if !inQ {
				return l[:i]
			}
		}
	}
	return l
}

func hasOpt(opts, name string) bool {
	inQ, start := false, 0
	for i := 0; i <= len(opts); i++ {
		if i < len(opts) && opts[i] == '"' {
			inQ = !inQ
		}
		if i == len(opts) || (opts[i] == ',' && !inQ) {
			if opts[start:i] == name {
				return true
			}
			start = i + 1
		}
	}
	return false
}
