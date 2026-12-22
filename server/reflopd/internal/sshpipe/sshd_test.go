// SPDX-License-Identifier: Apache-2.0

package sshpipe

import (
	"os"
	"os/user"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestEnvFindings(t *testing.T) {
	for in, want := range map[string][]string{
		"acceptenv LANG\nacceptenv LC_*\npermituserenvironment no\n": nil,
		"acceptenv LC_ALL COLORTERM NO_COLOR\n":                      nil,
		"acceptenv *\n":                                              {"AcceptEnv *"},
		"acceptenv L*\n":                                             {"AcceptEnv L*"},
		"acceptenv LANG LD_PRELOAD XDG_*\n":                          {"AcceptEnv LD_PRELOAD", "AcceptEnv XDG_*"},
		"permituserenvironment yes\n":                                {"PermitUserEnvironment yes"},
		"permituserenvironment LANG,REFLOP\n":                        {"PermitUserEnvironment LANG,REFLOP"},
		"AcceptEnv BASH_ENV\n":                                       {"AcceptEnv BASH_ENV"},
	} {
		if got := envFindings(in); !slices.Equal(got, want) {
			t.Errorf("%q: %q, want %q", in, got, want)
		}
	}
}

// The real sshd, asked without root and with a configuration of our own.
func TestSSHDEnvironmentAsksSSHD(t *testing.T) {
	real, err := sshd()
	if err != nil {
		t.Skip(err)
	}
	me, err := user.Current()
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	cfg := filepath.Join(dir, "sshd_config")
	fake := filepath.Join(dir, "sshd")
	conf := "AcceptEnv LANG\nMatch User " + me.Username + "\n  AcceptEnv ZDOTDIR\n"
	if err := os.WriteFile(cfg, []byte(conf), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(fake, []byte("#!/bin/sh\nexec '"+real+"' -f '"+cfg+"' \"$@\"\n"), 0o700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("REFLOP_SSHD", fake)
	got, err := SSHDEnvironment(me.Username)
	if err != nil {
		if strings.Contains(err.Error(), "privilege separation") {
			t.Skip(err) // no /run/sshd: sshd has never run here
		}
		t.Fatal(err)
	}
	if !slices.Contains(got, "AcceptEnv ZDOTDIR") {
		t.Fatalf("findings %q", got)
	}
}
