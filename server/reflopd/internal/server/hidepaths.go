// SPDX-License-Identifier: Apache-2.0

package server

import (
	"os"
	"regexp"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

// hidePaths replaces reflopd's directories and the Owner's home directory in
// a message for a Guest: they hold the Owner's account name. The log and the
// audit records keep them (ADR-196).
//
// Text in quotes is mostly the Guest's own: a tensor name, a snapshot key. It
// is not compared with the directories, or a Guest could guess one, send it,
// and see whether it comes back replaced. An absolute path in quotes is hidden
// whatever it is.
func (s *Server) hidePaths(msg string) string {
	if !strings.Contains(msg, "/") {
		return msg
	}
	// A directory with a quote in its name first, in the whole message: the
	// loop below would split it. In the Guest's text a quote is escaped, so
	// it never matches there.
	msg = s.hideDirs(msg, true)
	var b strings.Builder
	plain := 0
	for i := 0; i < len(msg); i++ {
		if msg[i] != '"' {
			continue
		}
		q, err := strconv.QuotedPrefix(msg[i:])
		if err != nil {
			continue // a lone quote
		}
		b.WriteString(s.hideDirs(msg[plain:i], false))
		plain = i + len(q)
		i = plain - 1
		if absPath.MatchString(q) {
			q = `"<path>"`
		}
		b.WriteString(q)
	}
	return b.String() + s.hideDirs(msg[plain:], false)
}

// absPath matches a "/" that starts a path: not the one in "block1/conv".
var absPath = regexp.MustCompile(`(^|[^0-9A-Za-z_.-])/`)

// hideDirs replaces the directories that have a quote in their name, or the
// others.
func (s *Server) hideDirs(msg string, quoted bool) string {
	home, _ := os.UserHomeDir()
	l := s.layout
	// The home directory last: the others may be inside it.
	for _, d := range [][2]string{{l.Scratch, "<scratch>"}, {l.Run, "<run>"}, {l.Runtime, "<runtime>"},
		{l.State, "<state>"}, {l.Config, "<config>"}, {home, "~"}} {
		if len(d[0]) > 1 && strings.Contains(d[0], `"`) == quoted {
			msg = replaceDir(msg, d[0], d[1])
		}
	}
	return msg
}

// replaceDir replaces dir where it is a whole path or the start of one:
// /x/run is not part of /x/runtime.
func replaceDir(msg, dir, with string) string {
	var b strings.Builder
	for {
		i := strings.Index(msg, dir)
		if i < 0 {
			return b.String() + msg
		}
		b.WriteString(msg[:i])
		msg = msg[i+len(dir):]
		if r, _ := utf8.DecodeRuneInString(msg); msg != "" && (unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_' || r == '-') {
			b.WriteString(dir)
		} else {
			b.WriteString(with)
		}
	}
}
