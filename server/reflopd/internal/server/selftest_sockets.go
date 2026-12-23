// SPDX-License-Identifier: Apache-2.0

package server

import (
	"encoding/hex"
	"errors"
	"fmt"
	"io/fs"
	"net"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

	"golang.org/x/sys/unix"

	"github.com/reflopai/reflop/server/reflopd/internal/sandbox"
)

// workerSocket is one open socket of a worker: its fd and the inode in the
// fd's link (socket:[inode]).
type workerSocket struct {
	FD    int
	Inode string
}

// openSockets lists the sockets among procDir/fd, ordered by fd. An fd
// directory or link it cannot read is an error, so the caller fails closed
// instead of counting no sockets; an fd closed during the scan is skipped.
func openSockets(procDir string) ([]workerSocket, error) {
	entries, err := os.ReadDir(filepath.Join(procDir, "fd"))
	if err != nil {
		return nil, err
	}
	var out []workerSocket
	for _, e := range entries {
		fd, err := strconv.Atoi(e.Name())
		if err != nil {
			continue
		}
		l, err := os.Readlink(filepath.Join(procDir, "fd", e.Name()))
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			return nil, err
		}
		if inode, ok := strings.CutPrefix(l, "socket:["); ok {
			out = append(out, workerSocket{FD: fd, Inode: strings.TrimSuffix(inode, "]")})
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].FD < out[j].FD })
	return out, nil
}

// extraSockets returns every socket but the worker's control and fd-pass
// socketpairs, and but one listener of the CUDA driver in a GPU worker (pid is
// the worker's, gpu whether it has one). A second such listener is extra.
func extraSockets(procDir string, socks []workerSocket, pid int, gpu bool) []workerSocket {
	var out []workerSocket
	driver := false
	for _, s := range socks {
		if s.FD == sandbox.FDControl || s.FD == sandbox.FDPass {
			continue
		}
		if gpu && !driver && isUnix(procDir, s.FD) && isDriverListener(unixRows(procDir, s.Inode), pid) {
			driver = true
			continue
		}
		out = append(out, s)
	}
	return out
}

// isUnix reports whether an fd is a Unix socket and not a stream, as the kernel
// itself names it. A row of /proc/net/unix does not prove that: it goes by
// inode, and any process of the network namespace can forge one for, say, a TCP
// socket with a newline in a name. gVisor does not name sockets.
func isUnix(procDir string, fd int) bool {
	var b [32]byte
	n, err := unix.Getxattr(filepath.Join(procDir, "fd", strconv.Itoa(fd)), "system.sockprotoname", b[:])
	if err != nil {
		return errors.Is(err, unix.ENOTSUP) || errors.Is(err, unix.ENODATA)
	}
	return strings.TrimRight(string(b[:n]), "\x00") == "UNIX"
}

// isDriverListener reports whether a socket's /proc/net/unix rows are those of
// the listener the CUDA driver opens in cuInit, before the seccomp filter is
// installed (GH#382, driver 595; also under gVisor, GH#241): a listening
// seqpacket socket with the abstract name
//
//	cuda-uvmfd-<inode of the pid namespace, or -1>-<pid>\0
//
// The driver writes -1 when Landlock keeps it from reading /proc/self/ns/pid.
// Workers have no pid namespace of their own, so the pid is the one reflopd
// knows. No other worker can connect to it: it is in the worker's own network
// namespace, or, without one, seccomp denies connect and Landlock (ABI 6)
// scopes abstract sockets. Two rows for one inode mean that a name with a
// newline forged one of them, so they are refused.
func isDriverListener(rows []unixSocket, pid int) bool {
	if len(rows) != 1 {
		return false
	}
	u := rows[0]
	if u.Flags != unixAccepting || u.Type != unixSeqpacket {
		return false
	}
	name, ok := strings.CutPrefix(u.Path, "@cuda-uvmfd-")
	if !ok {
		return false
	}
	// Linux prints the NUL that ends the name as '@', gVisor as it is.
	end := "-" + strconv.Itoa(pid)
	ns, ok := strings.CutSuffix(name, end+"@")
	if !ok {
		if ns, ok = strings.CutSuffix(name, end+"\x00"); !ok {
			return false
		}
	}
	if ns == "-1" {
		return true
	}
	return ns != "" && strings.Trim(ns, "0123456789") == ""
}

// unixSocket is one row of /proc/net/unix, its fields as printed there.
type unixSocket struct {
	Flags, Type, State, Path string
}

// unixRows returns the rows of procDir/net/unix with this inode.
func unixRows(procDir, inode string) []unixSocket {
	b, err := os.ReadFile(filepath.Join(procDir, "net", "unix"))
	if err != nil {
		return nil
	}
	var out []unixSocket
	// Num RefCount Protocol Flags Type St Inode [Path]
	for _, l := range strings.Split(string(b), "\n")[1:] {
		if f, path, ok := unixRow(l); ok && f[6] == inode {
			out = append(out, unixSocket{Flags: f[3], Type: f[4], State: f[5], Path: path})
		}
	}
	return out
}

// describeSocket says what a socket is from the tables in procDir/net, which
// list the sockets of the process's network namespace: family, type, state,
// and a bound path or the addresses (GH#241). It only reads /proc. A Unix
// socket that connected without binding shows no path here; its peer is not
// in these tables. The whole line is made printable: the worker names its
// sockets, and a newline in an abstract name can add a row of its own to
// /proc/net/unix, so any field may hold bytes the worker chose.
func describeSocket(procDir, inode string) string {
	return printable(socketDescription(procDir, inode))
}

func socketDescription(procDir, inode string) string {
	read := func(name string) [][]string {
		b, err := os.ReadFile(filepath.Join(procDir, "net", name))
		if err != nil {
			return nil
		}
		lines := strings.Split(strings.TrimSpace(string(b)), "\n")
		rows := make([][]string, 0, len(lines))
		for _, l := range lines[1:] {
			rows = append(rows, strings.Fields(l))
		}
		return rows
	}
	if rows := unixRows(procDir, inode); len(rows) > 0 {
		u := rows[0]
		d := "unix " + unixType(u.Type) + ", " + unixState(u.Flags, u.State)
		if u.Path != "" {
			return d + ", path " + u.Path
		}
		return d + ", no bound path"
	}
	// sl local_address rem_address st tx:rx tr:when retrnsmt uid timeout inode
	for _, name := range []string{"tcp", "tcp6", "udp", "udp6", "raw", "raw6"} {
		for _, f := range read(name) {
			if len(f) >= 10 && f[9] == inode {
				d := fmt.Sprintf("%s %s -> %s", name, inetAddr(f[1]), inetAddr(f[2]))
				if strings.HasPrefix(name, "tcp") {
					return d + ", " + tcpState(f[3])
				}
				return d
			}
		}
	}
	// sk Eth Pid Groups Rmem Wmem Dump Locks Drops Inode
	for _, f := range read("netlink") {
		if len(f) >= 10 && f[len(f)-1] == inode {
			return "netlink " + netlinkProtocol(f[1])
		}
	}
	// sk RefCnt Type Proto Iface R Rmem User Inode
	for _, f := range read("packet") {
		if len(f) >= 9 && f[len(f)-1] == inode {
			return "packet socket"
		}
	}
	return "a socket not listed in " + filepath.Join(procDir, "net")
}

// unixRow splits a /proc/net/unix row into its seven fixed columns and the
// path, which is the rest of the line after one separating space, kept
// exactly: a path may contain runs of spaces.
func unixRow(line string) (fields [7]string, path string, ok bool) {
	rest := line
	for i := range fields {
		rest = strings.TrimLeft(rest, " ")
		end := strings.IndexByte(rest, ' ')
		if end < 0 {
			end = len(rest)
		}
		if end == 0 {
			return fields, "", false
		}
		fields[i], rest = rest[:end], rest[end:]
	}
	return fields, strings.TrimPrefix(rest, " "), true
}

// printable makes a socket description safe to print. gVisor pads an
// abstract name, which ends the line, with NUL bytes (@cuda-uvmfd-5-119\x00):
// they are dropped. Any other byte that is not printable, such as a
// terminal escape, is shown as \xNN. Linux itself prints a NUL inside a
// name as '@'.
func printable(p string) string {
	p = strings.TrimRight(p, "\x00")
	var b strings.Builder
	for i := 0; i < len(p); {
		r, size := utf8.DecodeRuneInString(p[i:])
		if r == utf8.RuneError && size <= 1 || !unicode.IsPrint(r) {
			fmt.Fprintf(&b, "\\x%02x", p[i])
			i++
			continue
		}
		b.WriteRune(r)
		i += size
	}
	return b.String()
}

const (
	unixAccepting = "00010000" // Flags: __SO_ACCEPTCON
	unixSeqpacket = "0005"     // Type: SOCK_SEQPACKET
)

func unixType(t string) string {
	switch t {
	case "0001":
		return "stream"
	case "0002":
		return "datagram"
	case unixSeqpacket:
		return "seqpacket"
	}
	return "type " + t
}

func unixState(flags, st string) string {
	if flags == unixAccepting {
		return "listening"
	}
	switch st {
	case "01":
		return "unconnected"
	case "02":
		return "connecting"
	case "03":
		return "connected"
	case "04":
		return "disconnecting"
	}
	return "state " + st
}

func tcpState(st string) string {
	names := map[string]string{
		"01": "established", "02": "syn-sent", "03": "syn-received", "04": "fin-wait-1",
		"05": "fin-wait-2", "06": "time-wait", "07": "closed", "08": "close-wait",
		"09": "last-ack", "0A": "listening", "0B": "closing",
	}
	if n, ok := names[st]; ok {
		return n
	}
	return "state " + st
}

func netlinkProtocol(p string) string {
	names := map[string]string{
		"0": "route", "4": "sock_diag", "9": "audit", "15": "kobject_uevent", "16": "generic",
	}
	if n, ok := names[p]; ok {
		return n
	}
	return "protocol " + p
}

// inetAddr decodes /proc/net/{tcp,udp,raw}[6] addresses: the IP as 32-bit
// words in host (little-endian) order, then the port in hex.
func inetAddr(s string) string {
	ipHex, portHex, ok := strings.Cut(s, ":")
	raw, err := hex.DecodeString(ipHex)
	port, perr := strconv.ParseUint(portHex, 16, 16)
	if !ok || err != nil || perr != nil || (len(raw) != 4 && len(raw) != 16) {
		return s
	}
	ip := make(net.IP, len(raw))
	for w := 0; w < len(raw); w += 4 {
		for i := 0; i < 4; i++ {
			ip[w+i] = raw[w+3-i]
		}
	}
	return net.JoinHostPort(ip.String(), strconv.FormatUint(port, 10))
}
