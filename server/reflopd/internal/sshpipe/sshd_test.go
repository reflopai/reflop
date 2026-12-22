// SPDX-License-Identifier: Apache-2.0

package sshpipe

import (
	"fmt"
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
		"permituserenvironment LANG,LC_*\n":                          nil,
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
	conf := "AcceptEnv LANG\nMatch User " + me.Username + "\n  AcceptEnv ZDOTDIR\n" +
		"Match LocalPort 2222\n  AcceptEnv OTHER\nMatch LocalAddress 10.0.0.1\n  AcceptEnv OTHER\n" // sshd wants to know both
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

// A rule for some addresses is not in the answer for this machine, so it has
// to be reported as not checked.
func TestAddressRules(t *testing.T) {
	old := sshdConfig
	t.Cleanup(func() { sshdConfig = old })
	dir := t.TempDir()
	sshdConfig = filepath.Join(dir, "sshd_config")
	write := func(p, s string) {
		if err := os.WriteFile(p, []byte(s), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	// Fifteen files, each including the next; sshd follows 16.
	if err := os.MkdirAll(filepath.Join(dir, "deep"), 0o700); err != nil {
		t.Fatal(err)
	}
	for i := 1; i <= 15; i++ {
		s := fmt.Sprintf("Include deep/%d.conf\n", i+1)
		if i == 15 {
			s = "Match Address 10.0.0.1\n"
		}
		write(filepath.Join(dir, "deep", fmt.Sprintf("%d.conf", i)), s)
	}
	for conf, want := range map[string]bool{
		"AcceptEnv LANG\nMatch User alice\n  AcceptEnv X\n":          false,
		"# Match Address 10.0.0.0/8\nListenAddress 10.0.0.1\n":       false,
		"Match User alice Address 10.0.0.0/8\n AcceptEnv BASH_ENV\n": true,
		"match localport=2222\n":                                     true,
		"Match Host \"*.lan\"\n":                                     true,
		"Include more.d/*.conf\n":                                    true,
		"Include \"none.d/*.conf\"\n":                                false,
		"Include=more.d/*.conf\n":                                    true,
		"include = \"with space/a.conf\"\n":                          true,
		"Include 'with space/a.conf'\n":                              true,
		"Include with\\ space/a.conf\n":                              true,
		"Include \"it's/a.conf\" more.d/a.conf\n":                    true,
		"Include deep/1.conf\n":                                      true,
		"Include none.d/x \"with space/a.conf\"\n":                   true,
		"Include sshd_config\n":                                      false, // itself, for ever
	} {
		if err := os.MkdirAll(filepath.Join(dir, "more.d"), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.MkdirAll(filepath.Join(dir, "with space"), 0o700); err != nil {
			t.Fatal(err)
		}
		write(filepath.Join(dir, "more.d", "a.conf"), "Match LocalAddress 10.0.0.1\n")
		write(filepath.Join(dir, "with space", "a.conf"), "Match Address 10.0.0.1\n")
		write(sshdConfig, conf)
		if got := AddressRules(); got != want {
			t.Errorf("%q: %v", conf, got)
		}
	}
	os.Remove(sshdConfig)
	if AddressRules() {
		t.Error("no configuration, but rules in it")
	}
}
