// SPDX-License-Identifier: Apache-2.0

package main

import (
	"os/user"
	"strings"
	"testing"
)

func TestSystemRefusesRootWithoutTheReflopUser(t *testing.T) {
	missing := func(string) (*user.User, error) { return nil, user.UnknownUserError("reflop") }
	found := func(string) (*user.User, error) { return &user.User{Uid: "990", Gid: "990"}, nil }

	if _, err := systemUser([]string{"serve"}, 0, missing); err == nil || !strings.Contains(err.Error(), "install --system") {
		t.Fatalf("root without a reflop user went on: %v", err)
	}
	if u, err := systemUser([]string{"serve"}, 0, found); err != nil || u == nil || u.Uid != "990" {
		t.Fatalf("root with a reflop user: %v %v", u, err)
	}
	for _, args := range [][]string{{"install"}, {"uninstall", "--purge"}, {"update"}} {
		if u, err := systemUser(args, 0, missing); err != nil || u != nil {
			t.Fatalf("%v must run as root in this process: %v %v", args, u, err)
		}
	}
	if u, err := systemUser([]string{"status"}, 1000, missing); err != nil || u != nil {
		t.Fatalf("a non-root caller: %v %v", u, err)
	}
}
