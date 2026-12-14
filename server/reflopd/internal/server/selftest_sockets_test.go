// SPDX-License-Identifier: Apache-2.0

package server

import (
	"fmt"
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"golang.org/x/sys/unix"
)

// GH#241: `reflopd selftest --security` failed "only the two inherited
// sockets are open" under gVisor without saying which socket it found. It
// now describes each extra one from /proc; these are real sockets of this
// test process.
func TestDescribeSocketNamesEachKind(t *testing.T) {
	inode := func(fd int) string {
		socks, err := openSockets("/proc/self")
		if err != nil {
			t.Fatal(err)
		}
		for _, s := range socks {
			if s.FD == fd {
				return s.Inode
			}
		}
		t.Fatalf("fd %d is not listed as a socket", fd)
		return ""
	}
	fdOf := func(c interface{ File() (*os.File, error) }) int {
		f, err := c.File()
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { f.Close() })
		return int(f.Fd())
	}
	cases := map[int]string{}

	pair, err := unix.Socketpair(unix.AF_UNIX, unix.SOCK_STREAM|unix.SOCK_CLOEXEC, 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { unix.Close(pair[0]); unix.Close(pair[1]) })
	cases[pair[0]] = "unix stream, connected, no bound path"

	path := filepath.Join(t.TempDir(), "s.sock")
	ln, err := net.Listen("unix", path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { ln.Close() })
	cases[fdOf(ln.(*net.UnixListener))] = "unix stream, listening, path " + path
	// The client end of a connection to a path: the case GH#241 saw.
	client, err := net.Dial("unix", path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { client.Close() })
	cases[fdOf(client.(*net.UnixConn))] = "unix stream, connected, no bound path"

	// A path with a run of spaces comes back exactly.
	spaced := filepath.Join(t.TempDir(), "a  b.sock")
	sl, err := net.Listen("unix", spaced)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { sl.Close() })
	cases[fdOf(sl.(*net.UnixListener))] = "unix stream, listening, path " + spaced

	abstract := fmt.Sprintf("@reflop-test-%d", os.Getpid())
	dg, err := net.ListenUnixgram("unixgram", &net.UnixAddr{Name: abstract, Net: "unixgram"})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dg.Close() })
	cases[fdOf(dg)] = "unix datagram, unconnected, path " + abstract

	tl, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { tl.Close() })
	cases[fdOf(tl.(*net.TCPListener))] = fmt.Sprintf("tcp 127.0.0.1:%d -> 0.0.0.0:0, listening", tl.Addr().(*net.TCPAddr).Port)

	nl, err := unix.Socket(unix.AF_NETLINK, unix.SOCK_RAW|unix.SOCK_CLOEXEC, unix.NETLINK_ROUTE)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { unix.Close(nl) })
	if err := unix.Bind(nl, &unix.SockaddrNetlink{Family: unix.AF_NETLINK}); err != nil {
		t.Fatal(err)
	}
	cases[nl] = "netlink route"

	for fd, want := range cases {
		if got := describeSocket("/proc/self", inode(fd)); got != want {
			t.Errorf("fd %d: got %q, want %q", fd, got, want)
		}
	}
	if got := describeSocket("/proc/self", "1"); !strings.HasPrefix(got, "a socket not listed in") {
		t.Errorf("an unknown inode: got %q", got)
	}
}

func TestExtraSocketsSkipsTheInheritedPair(t *testing.T) {
	socks := []workerSocket{{FD: 3, Inode: "1"}, {FD: 4, Inode: "2"}, {FD: 9, Inode: "77"}}
	dir := t.TempDir()
	if err := os.Mkdir(filepath.Join(dir, "net"), 0o755); err != nil {
		t.Fatal(err)
	}
	// /proc/net/unix as Linux prints it: a client socket that
	// connected to a path has no path of its own.
	unixTable := "Num       RefCount Protocol Flags    Type St Inode Path\n" +
		"0000000000000000: 00000003 00000000 00000000 0001 03    77\n"
	if err := os.WriteFile(filepath.Join(dir, "net", "unix"), []byte(unixTable), 0o644); err != nil {
		t.Fatal(err)
	}
	got := extraSockets(dir, socks)
	if want := []string{"fd 9: unix stream, connected, no bound path"}; strings.Join(got, "|") != strings.Join(want, "|") {
		t.Fatalf("got %q, want %q", got, want)
	}
}

func TestSocketPathsArePrintable(t *testing.T) {
	// What gVisor printed on Modal (GH#241): an abstract name padded with
	// a NUL. A worker could also name a socket with terminal escapes.
	dir := t.TempDir()
	if err := os.Mkdir(filepath.Join(dir, "net"), 0o755); err != nil {
		t.Fatal(err)
	}
	unixTable := "Num       RefCount Protocol Flags    Type St Inode Path\n" +
		"0000000000000000: 00000002 00000000 00010000 0005 01    18 @cuda-uvmfd-5-119\x00\n" +
		"0000000000000000: 00000002 00000000 00000000 0001 01    19 /tmp/\x1b[2Jx\n" +
		// A row that a newline in another socket's abstract name added.
		"0000000000000000: 00000002 00000000 00000000 \x1b[31m 01    20\n"
	if err := os.WriteFile(filepath.Join(dir, "net", "unix"), []byte(unixTable), 0o644); err != nil {
		t.Fatal(err)
	}
	for inode, want := range map[string]string{
		"18": "unix seqpacket, listening, path @cuda-uvmfd-5-119",
		"19": `unix stream, unconnected, path /tmp/\x1b[2Jx`,
		"20": `unix type \x1b[31m, unconnected, no bound path`,
	} {
		if got := describeSocket(dir, inode); got != want {
			t.Errorf("inode %s: got %q, want %q", inode, got, want)
		}
	}
}

func TestOpenSocketsFailsClosed(t *testing.T) {
	// An fd directory that cannot be read is an error, not "no sockets",
	// which would pass the check.
	if _, err := openSockets(filepath.Join(t.TempDir(), "no-such-pid")); err == nil {
		t.Fatal("a missing fd directory listed no sockets instead of failing")
	}
}

func TestInetAddrDecodesProcNet(t *testing.T) {
	for in, want := range map[string]string{
		"0100007F:1D24":                         "127.0.0.1:7460",
		"00000000:0000":                         "0.0.0.0:0",
		"00000000000000000000000001000000:0035": "[::1]:53",
		"zz:1":                                  "zz:1",
	} {
		if got := inetAddr(in); got != want {
			t.Errorf("inetAddr(%q) = %q, want %q", in, got, want)
		}
	}
}
