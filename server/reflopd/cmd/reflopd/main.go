// SPDX-License-Identifier: Apache-2.0

// Command reflopd is the reFLOP server daemon.
package main

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"os/user"
	"strconv"
	"syscall"

	"github.com/reflopai/reflop/server/reflopd/internal/cli"
	"github.com/reflopai/reflop/server/reflopd/internal/sandbox"
)

func main() {
	if len(os.Args) > 1 {
		switch os.Args[1] {
		case sandbox.HelperArg:
			sandbox.RunHelper() // never returns
			return
		case "__userns-probe":
			os.Exit(0)
		}
	}
	args := os.Args[1:]
	// `--system` targets the level 1 install: run as the reflop user with
	// REFLOP_SYSTEM=1 so files keep the service's ownership.
	if len(args) > 0 && args[0] == "--system" {
		args = args[1:]
		os.Setenv("REFLOP_SYSTEM", "1")
		u, err := systemUser(args, os.Geteuid(), user.Lookup)
		if err != nil {
			fmt.Fprintf(os.Stderr, "reflopd: %v\n", err)
			os.Exit(cli.ExitError)
		}
		if u != nil {
			uid, _ := strconv.Atoi(u.Uid)
			gid, _ := strconv.Atoi(u.Gid)
			exe, _ := os.Executable()
			c := exec.Command(exe, args...)
			c.Env = append(os.Environ(), "REFLOP_SYSTEM=1", "HOME=/var/lib/reflop")
			c.Stdin, c.Stdout, c.Stderr = os.Stdin, os.Stdout, os.Stderr
			c.SysProcAttr = &syscall.SysProcAttr{Credential: &syscall.Credential{Uid: uint32(uid), Gid: uint32(gid)}}
			if err := c.Run(); err != nil {
				if ee, ok := err.(*exec.ExitError); ok {
					os.Exit(ee.ExitCode())
				}
				os.Exit(1)
			}
			os.Exit(0)
		}
	}
	os.Exit(cli.Main(args, os.Stdout, os.Stderr))
}

// systemUser returns the account a `--system` command must run as: the
// reflop user when root runs anything but install, uninstall or update
// (which replaces the root-owned service binary), nil when
// the command runs in this process. Root without a reflop user is refused;
// going on would run the daemon as root and leave root-owned files in the
// service's directories.
func systemUser(args []string, euid int, lookup func(string) (*user.User, error)) (*user.User, error) {
	if euid != 0 || len(args) > 0 && (args[0] == "install" || args[0] == "uninstall" || args[0] == "update") {
		return nil, nil
	}
	u, err := lookup("reflop")
	if err != nil {
		return nil, errors.New("the reflop system user does not exist: run `sudo reflopd install --system` first")
	}
	return u, nil
}
