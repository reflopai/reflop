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

// extraSockets describes every socket but the worker's control and fd-pass
// socketpairs, one line each ("fd 7: unix stream, connected, ...").
func extraSockets(procDir string, socks []workerSocket) []string {
	var out []string
	for _, s := range socks {
		if s.FD == sandbox.FDControl || s.FD == sandbox.FDPass {
			continue
		}
		out = append(out, fmt.Sprintf("fd %d: %s", s.FD, describeSocket(procDir, s.Inode)))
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
	// Num RefCount Protocol Flags Type St Inode [Path]
	if b, err := os.ReadFile(filepath.Join(procDir, "net", "unix")); err == nil {
		for _, l := range strings.Split(string(b), "\n")[1:] {
			f, path, ok := unixRow(l)
			if !ok || f[6] != inode {
				continue
			}
			d := "unix " + unixType(f[4]) + ", " + unixState(f[3], f[5])
			if path != "" {
				return d + ", path " + path
			}
			return d + ", no bound path"
		}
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

func unixType(t string) string {
	switch t {
	case "0001":
		return "stream"
	case "0002":
		return "datagram"
	case "0005":
		return "seqpacket"
	}
	return "type " + t
}

func unixState(flags, st string) string {
	if flags == "00010000" { // __SO_ACCEPTCON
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
