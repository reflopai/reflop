// SPDX-License-Identifier: Apache-2.0

package server

import (
	"os"
	"strings"
	"unicode"
	"unicode/utf8"
)

// hidePaths replaces reflopd's directories and the Owner's home directory in
// a message for a Guest: they hold the Owner's account name. The log and the
// audit records keep them (ADR-196).
func (s *Server) hidePaths(msg string) string {
	if !strings.Contains(msg, "/") {
		return msg
	}
	home, _ := os.UserHomeDir()
	l := s.layout
	// The home directory last: the others may be inside it.
	for _, d := range [][2]string{{l.Scratch, "<scratch>"}, {l.Run, "<run>"}, {l.Runtime, "<runtime>"},
		{l.State, "<state>"}, {l.Config, "<config>"}, {home, "~"}} {
		if len(d[0]) > 1 {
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
