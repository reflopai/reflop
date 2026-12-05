// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"bufio"
	"net"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"
)

// `reflopd up --foreground` re-executed os.Args, so the systemd scope and the
// daemon sandbox each ran all of `up` again: three detections, three
// self-tests, and on a first run three invites. The re-exec must be `serve`
// with the same settings.
func TestServeArgvIsServeWithTheSameFlags(t *testing.T) {
	for _, f := range []serveFlags{
		{},
		{listen: []string{"100.64.0.1:7460", "[::1]:7460"}, weak: true, noSandbox: true},
		{listen: []string{"127.0.0.1:7460"}, foreground: true},
		{gpus: []string{"0", "2"}, variant: "cu132"},
	} {
		argv := serveArgv(f)
		if len(argv) < 2 || argv[1] != "serve" {
			t.Fatalf("%+v: argv %q is not `reflopd serve`", f, argv)
		}
		cmd := serveCmd()
		if err := cmd.ParseFlags(argv[2:]); err != nil {
			t.Fatalf("%q: %v", argv, err)
		}
		listen, _ := cmd.Flags().GetStringSlice("listen")
		gpus, _ := cmd.Flags().GetStringSlice("gpu")
		variant, _ := cmd.Flags().GetString("variant")
		weak, _ := cmd.Flags().GetBool("accept-weak-isolation")
		noSandbox, _ := cmd.Flags().GetBool("no-self-sandbox")
		if len(f.listen) == 0 {
			f.listen = []string{}
		}
		if !reflect.DeepEqual(listen, f.listen) || weak != f.weak || noSandbox != f.noSandbox {
			t.Fatalf("%q parsed to listen=%q weak=%v no-self-sandbox=%v, want %+v", argv, listen, weak, noSandbox, f)
		}
		if !slices.Equal(gpus, f.gpus) || variant != f.variant {
			t.Fatalf("%q lost GPU selections or the runtime variant", argv)
		}
	}
}

// fakeBridge listens on dir/bridge.sock and reports the first line a client
// sends.
func fakeBridge(t *testing.T, dir string) <-chan string {
	t.Helper()
	ln, err := net.Listen("unix", filepath.Join(dir, "bridge.sock"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { ln.Close() })
	got := make(chan string, 1)
	go func() {
		c, err := ln.Accept()
		if err != nil {
			return
		}
		defer c.Close()
		line, _ := bufio.NewReader(c).ReadString('\n')
		got <- line
	}()
	return got
}

// SSH pipe mode reaches the daemon through the run directory invite wrote
// into the forced command, even when sshd's session resolves another one.
func TestStdioUsesTheRecordedRunDir(t *testing.T) {
	t.Setenv("REFLOP_HOME", t.TempDir())
	t.Setenv("SSH_ORIGINAL_COMMAND", "reflop-stdio")
	run, err := os.MkdirTemp("", "rf")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.RemoveAll(run) })
	got := fakeBridge(t, run)
	id := "09eff0b86efa2d80abf75f7dff02589f"
	var out, errb strings.Builder
	if code := Main([]string{"serve", "--stdio", "--identity", id, "--run-dir", run}, &out, &errb); code != 0 {
		t.Fatalf("exit %d: %s", code, errb.String())
	}
	select {
	case line := <-got:
		if line != "reflop-bridge 1 "+id+"\n" {
			t.Fatalf("bridge got %q", line)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the bridge was never reached")
	}
	if code := Main([]string{"serve", "--stdio", "--identity", id, "--run-dir", "rel/run"}, &out, &errb); code != ExitUsage {
		t.Fatalf("a relative --run-dir: exit %d", code)
	}
	if code := Main([]string{"serve", "--run-dir", run}, &out, &errb); code != ExitUsage {
		t.Fatalf("--run-dir without --stdio: exit %d", code)
	}
}

func TestStdioRunDirFallsBackWhenTheRecordedOneIsStale(t *testing.T) {
	mk := func() string {
		d, err := os.MkdirTemp("", "rf")
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { os.RemoveAll(d) })
		return d
	}
	recorded, resolved := mk(), mk()
	if got, _ := stdioRunDir("", resolved); got != resolved {
		t.Fatalf("no recorded dir: %q", got)
	}
	if got, _ := stdioRunDir(recorded, resolved); got != recorded {
		t.Fatalf("neither has a socket: %q, want the recorded one", got)
	}
	fakeBridge(t, resolved)
	if got, _ := stdioRunDir(recorded, resolved); got != resolved {
		t.Fatalf("only the resolved dir has a socket: %q", got)
	}
	fakeBridge(t, recorded)
	if got, _ := stdioRunDir(recorded, resolved); got != recorded {
		t.Fatalf("both have a socket: %q, want the recorded one", got)
	}
	if _, err := stdioRunDir(recorded+"/../x", resolved); err == nil {
		t.Fatal("an unclean path accepted")
	}
}
