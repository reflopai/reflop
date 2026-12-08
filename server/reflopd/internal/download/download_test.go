// SPDX-License-Identifier: Apache-2.0

package download

import (
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
)

func TestSecure(t *testing.T) {
	for raw, want := range map[string]bool{
		"https://github.com/x": true, "http://127.0.0.1:8080/x": true, "http://localhost/x": true,
		"http://[::1]/x": true, "http://github.com/x": false, "ftp://github.com/x": false,
		"http://127.0.0.1.evil.example/x": false, "https:///x": false,
	} {
		u, err := url.Parse(raw)
		if err != nil {
			t.Fatal(err)
		}
		if got := Secure(u); got != want {
			t.Errorf("Secure(%s) = %v, want %v", raw, got, want)
		}
	}
}

// A server that redirects a download to plain http on another host is
// refused before any request goes there (BUGS #74).
func TestCheckRedirectRefusesPlainHTTP(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/to-http":
			http.Redirect(w, r, "http://mirror.invalid/file", http.StatusFound)
		case "/to-local":
			http.Redirect(w, r, "/file", http.StatusFound)
		case "/file":
			w.Write([]byte("ok"))
		}
	}))
	defer srv.Close()
	c := &http.Client{CheckRedirect: CheckRedirect}
	if _, err := c.Get(srv.URL + "/to-http"); err == nil || !strings.Contains(err.Error(), "https only") {
		t.Fatalf("redirect to plain http followed (err %v)", err)
	}
	resp, err := c.Get(srv.URL + "/to-local") // loopback http, as a local test mirror
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
}
