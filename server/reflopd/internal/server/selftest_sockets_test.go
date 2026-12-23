// SPDX-License-Identifier: Apache-2.0

package server

import (
	"fmt"
	"net"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"golang.org/x/sys/unix"

	"github.com/reflopai/reflop/server/reflopd/internal/sandbox"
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
	got := extraSockets(dir, socks, 119, true)
	if want := []workerSocket{{FD: 9, Inode: "77"}}; !slices.Equal(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
}

// fakeFDs makes fds that are plain files, which have no protocol name: what
// gVisor answers for a socket.
func fakeFDs(t *testing.T, procDir string, fds ...int) {
	t.Helper()
	if err := os.MkdirAll(filepath.Join(procDir, "fd"), 0o755); err != nil {
		t.Fatal(err)
	}
	for _, fd := range fds {
		if err := os.WriteFile(filepath.Join(procDir, "fd", fmt.Sprint(fd)), nil, 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

// GH#382: the CUDA driver (595.71.05) opens one listening socket in every GPU
// worker before the seccomp filter is installed. The self-test accepts that
// socket and nothing that only resembles it.
func TestExtraSocketsAcceptsOnlyTheDriversListener(t *testing.T) {
	const pid = 655915
	const good = "00010000 0005 01 70 @cuda-uvmfd--1-655915@"
	for name, c := range map[string]struct {
		rows  []string
		cpu   bool
		extra bool
	}{
		"Linux, Landlock hides the pid namespace": {rows: []string{good}},
		"Linux, with the pid namespace's inode":   {rows: []string{"00010000 0005 01 70 @cuda-uvmfd-4026531836-655915@"}},
		"gVisor":                                  {rows: []string{"00010000 0005 01 70 @cuda-uvmfd-5-655915\x00"}},

		"a CPU worker":          {rows: []string{good}, cpu: true, extra: true},
		"another pid":           {rows: []string{"00010000 0005 01 70 @cuda-uvmfd--1-655916@"}, extra: true},
		"a pid with more ahead": {rows: []string{"00010000 0005 01 70 @cuda-uvmfd--1-1655915@"}, extra: true},
		"a pid with more after": {rows: []string{"00010000 0005 01 70 @cuda-uvmfd--1-6559150@"}, extra: true},
		"a stream socket":       {rows: []string{"00010000 0001 01 70 @cuda-uvmfd--1-655915@"}, extra: true},
		"not listening":         {rows: []string{"00000000 0005 01 70 @cuda-uvmfd--1-655915@"}, extra: true},
		"connected":             {rows: []string{"00000000 0005 03 70 @cuda-uvmfd--1-655915@"}, extra: true},
		"another name":          {rows: []string{"00010000 0005 01 70 @cuda-other--1-655915@"}, extra: true},
		"a name with a prefix":  {rows: []string{"00010000 0005 01 70 @x@cuda-uvmfd--1-655915@"}, extra: true},
		"a file, not abstract":  {rows: []string{"00010000 0005 01 70 cuda-uvmfd--1-655915@"}, extra: true},
		"no end of the name":    {rows: []string{"00010000 0005 01 70 @cuda-uvmfd--1-655915"}, extra: true},
		"two ends of the name":  {rows: []string{"00010000 0005 01 70 @cuda-uvmfd--1-655915@@"}, extra: true},
		"no namespace":          {rows: []string{"00010000 0005 01 70 @cuda-uvmfd--655915@"}, extra: true},
		"a namespace of words":  {rows: []string{"00010000 0005 01 70 @cuda-uvmfd-1 2-655915@"}, extra: true},
		"another negative":      {rows: []string{"00010000 0005 01 70 @cuda-uvmfd--2-655915@"}, extra: true},
		"no name":               {rows: []string{"00010000 0005 01 70"}, extra: true},
		"not a Unix socket":     {extra: true},
		// A newline in an abstract name adds a row of its own.
		"a forged second row": {rows: []string{"00010000 0001 01 70 @x", good}, extra: true},
	} {
		dir := t.TempDir()
		if err := os.Mkdir(filepath.Join(dir, "net"), 0o755); err != nil {
			t.Fatal(err)
		}
		table := "Num       RefCount Protocol Flags    Type St Inode Path\n"
		for _, r := range c.rows {
			table += "0000000000000000: 00000002 00000000 " + r + "\n"
		}
		if err := os.WriteFile(filepath.Join(dir, "net", "unix"), []byte(table), 0o644); err != nil {
			t.Fatal(err)
		}
		fakeFDs(t, dir, 18)
		socks := []workerSocket{{FD: sandbox.FDControl, Inode: "1"}, {FD: sandbox.FDPass, Inode: "2"}, {FD: 18, Inode: "70"}}
		if got := extraSockets(dir, socks, pid, !c.cpu); (len(got) > 0) != c.extra {
			t.Errorf("%s: extra sockets %v, want extra: %v", name, got, c.extra)
		}
	}
}

// A forged row cannot make another kind of socket the driver's.
func TestForgedRowDoesNotExcuseATCPSocket(t *testing.T) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	f, err := l.(*net.TCPListener).File()
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	dir := t.TempDir()
	for _, d := range []string{"net", "fd"} {
		if err := os.Mkdir(filepath.Join(dir, d), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	table := "Num       RefCount Protocol Flags    Type St Inode Path\n" +
		"0000000000000000: 00000002 00000000 00010000 0005 01 70 @cuda-uvmfd--1-119@\n"
	if err := os.WriteFile(filepath.Join(dir, "net", "unix"), []byte(table), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(fmt.Sprintf("/proc/self/fd/%d", f.Fd()), filepath.Join(dir, "fd", "18")); err != nil {
		t.Fatal(err)
	}
	socks := []workerSocket{{FD: 18, Inode: "70"}}
	if got := extraSockets(dir, socks, 119, true); !slices.Equal(got, socks) {
		t.Fatalf("a TCP socket with a forged row passes: %v", got)
	}
}

func TestExtraSocketsAcceptsOneDriverListener(t *testing.T) {
	dir := t.TempDir()
	if err := os.Mkdir(filepath.Join(dir, "net"), 0o755); err != nil {
		t.Fatal(err)
	}
	fakeFDs(t, dir, 18, 19)
	table := "Num       RefCount Protocol Flags    Type St Inode Path\n" +
		"0000000000000000: 00000002 00000000 00010000 0005 01 70 @cuda-uvmfd--1-119@\n" +
		"0000000000000000: 00000002 00000000 00010000 0005 01 71 @cuda-uvmfd-5-119@\n"
	if err := os.WriteFile(filepath.Join(dir, "net", "unix"), []byte(table), 0o644); err != nil {
		t.Fatal(err)
	}
	got := extraSockets(dir, []workerSocket{{FD: 18, Inode: "70"}, {FD: 19, Inode: "71"}}, 119, true)
	if want := []workerSocket{{FD: 19, Inode: "71"}}; !slices.Equal(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
}

// The kernel's own spelling of the driver's name, from a real socket.
func TestDriverListenerAsLinuxPrintsIt(t *testing.T) {
	low, err := unix.Socket(unix.AF_UNIX, unix.SOCK_SEQPACKET|unix.SOCK_CLOEXEC, 0)
	if err != nil {
		t.Fatal(err)
	}
	// Not under 3 or 4, which it could get here: those are the inherited sockets' and always pass.
	fd, err := unix.FcntlInt(uintptr(low), unix.F_DUPFD_CLOEXEC, 18)
	unix.Close(low)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { unix.Close(fd) })
	if err := unix.Bind(fd, &unix.SockaddrUnix{Name: fmt.Sprintf("@cuda-uvmfd--1-%d\x00", os.Getpid())}); err != nil {
		t.Fatal(err)
	}
	if err := unix.Listen(fd, 1); err != nil {
		t.Fatal(err)
	}
	all, err := openSockets("/proc/self")
	if err != nil {
		t.Fatal(err)
	}
	i := slices.IndexFunc(all, func(s workerSocket) bool { return s.FD == fd })
	if i < 0 {
		t.Fatalf("fd %d is not listed as a socket", fd)
	}
	if got := extraSockets("/proc/self", all[i:i+1], os.Getpid(), true); len(got) != 0 {
		t.Errorf("the driver's listener is reported: %s", describeSocket("/proc/self", got[0].Inode))
	}
	if got := extraSockets("/proc/self", all[i:i+1], os.Getpid()+1, true); len(got) != 1 {
		t.Error("a listener named after another pid is accepted")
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
