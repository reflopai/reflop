// SPDX-License-Identifier: Apache-2.0

package server

import (
	"fmt"
	"regexp"
	"strconv"
)

// MinClientVersion is the oldest Guest client this reflopd serves: the Python
// package and libreflop share release numbers. Clients decode every server
// message strictly and refuse a field they do not know, so a change that sends
// an older client a new field must raise this version in the same change
// (ADR-174, GH#356). 0.8.6 added DeviceInfo fields 7-22 to AuthResult
// (ADR-156); a 0.8.5 or older client fails on them with "server message has
// unknown fields".
const MinClientVersion = "0.8.6"

// clientVersionRe reads the release part of a client's version: "0.8.2",
// "0.9.1rc1" or "0.9.0.dev3+gabc" (Python, PEP 440) and "0.9.0" (libreflop).
var clientVersionRe = regexp.MustCompile(`^v?(\d{1,6})\.(\d{1,6})\.(\d{1,6})`)

func parseRelease(s string) ([3]int, bool) {
	m := clientVersionRe.FindStringSubmatch(s)
	if m == nil {
		return [3]int{}, false
	}
	var v [3]int
	for i := range v {
		v[i], _ = strconv.Atoi(m[i+1])
	}
	return v, true
}

func releaseLess(a, b [3]int) bool {
	for i := range a {
		if a[i] != b[i] {
			return a[i] < b[i]
		}
	}
	return false
}

// clientUpdateMessage returns the message for a Guest client older than
// MinClientVersion, or "" to serve it. The version is what the client says in
// Hello: informational and unauthenticated, so this only spares an old client
// a confusing failure later; it is not an access control. Only reflop's own
// clients are checked; any other kind, or a version that does not parse, is
// served as before. A pre-release counts as its release (0.8.6rc1 is 0.8.6).
func clientUpdateMessage(kind, version string) string {
	v, ok := parseRelease(version)
	if !ok {
		return ""
	}
	min, _ := parseRelease(MinClientVersion)
	if !releaseLess(v, min) {
		return ""
	}
	have := fmt.Sprintf("%d.%d.%d", v[0], v[1], v[2])
	switch kind {
	case "python":
		return fmt.Sprintf("this reflop client (%s) is too old for this server, which needs %s or newer. "+
			"Update it with `reflop update` or `pip install -U reflop`, then try again.", have, MinClientVersion)
	case "c":
		return fmt.Sprintf("this libreflop (%s) is too old for this server, which needs %s or newer. "+
			"Update libreflop to %s or newer, then try again.", have, MinClientVersion, MinClientVersion)
	}
	return ""
}
