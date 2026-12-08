// SPDX-License-Identifier: Apache-2.0

// Package download holds the redirect rule for reflopd's downloads
// (releases for `reflopd update`, compute runtimes).
package download

import (
	"fmt"
	"net"
	"net/http"
	"net/url"
)

// Secure reports whether a download may go to u: https, or plain http to
// this machine (a local test mirror).
func Secure(u *url.URL) bool {
	switch u.Scheme {
	case "https":
		return u.Host != ""
	case "http":
		h := u.Hostname()
		ip := net.ParseIP(h)
		return h == "localhost" || (ip != nil && ip.IsLoopback())
	}
	return false
}

// CheckRedirect is an http.Client CheckRedirect that refuses a redirect to
// plain http (or any other scheme), so a redirect cannot move a download
// off TLS. Integrity does not depend on it: releases are signed and
// runtimes hash-pinned. It also stops after 10 redirects, as Go's default
// does.
func CheckRedirect(req *http.Request, via []*http.Request) error {
	if len(via) >= 10 {
		return fmt.Errorf("stopped after %d redirects", len(via))
	}
	if !Secure(req.URL) {
		return fmt.Errorf("refusing a redirect from %s to %s: downloads use https only", via[len(via)-1].URL.Redacted(), req.URL.Redacted())
	}
	return nil
}
