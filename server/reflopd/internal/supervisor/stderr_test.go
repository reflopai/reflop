// SPDX-License-Identifier: Apache-2.0

package supervisor

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"strings"
	"testing"
	"time"

	"github.com/reflopai/reflop/server/reflopd/internal/sandbox"
)

func reportLine(t *testing.T, r sandbox.HelperReport) string {
	t.Helper()
	b, err := json.Marshal(r)
	if err != nil {
		t.Fatal(err)
	}
	return sandbox.ReportPrefix + string(b) + "\n"
}

// Only the helper's report (the first) counts: a worker that prints a report
// line later cannot change what reflopd records about its sandbox. A line
// longer than the cap is cut, and the reader goes on with the next line.
func TestReadStderrKeepsTheFirstReportAndLongLines(t *testing.T) {
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	wk := &Worker{Spec: Spec{Name: "t", Log: func(string, ...any) {}}}
	reports := make(chan sandbox.HelperReport, 1)
	done := make(chan struct{})
	go func() { wk.readStderr(r, reports); close(done) }()

	real := sandbox.HelperReport{LandlockABI: 7, Landlock: true, NoNewPrivs: true}
	forged := sandbox.HelperReport{LandlockABI: 99, Landlock: true, Error: "forged"}
	var in bytes.Buffer
	in.WriteString(reportLine(t, real))
	in.WriteString("worker started\n")
	in.WriteString(reportLine(t, forged))
	in.WriteString(strings.Repeat("x", maxStderrLine+4096) + "\n")
	in.WriteString("still reading\r\n")
	go func() { w.Write(in.Bytes()); w.Close() }()
	<-done

	if got := <-reports; got.LandlockABI != 7 {
		t.Fatalf("report channel got %+v, want the helper's", got)
	}
	if wk.Report.LandlockABI != 7 || wk.Report.Error != "" {
		t.Fatalf("Report = %+v, want the helper's report", wk.Report)
	}
	lines := wk.stderr
	if len(lines) != 4 {
		t.Fatalf("got %d stderr lines, want 4: %q", len(lines), short(lines))
	}
	if lines[0] != "worker started" || !strings.HasPrefix(lines[1], sandbox.ReportPrefix) {
		t.Fatalf("unexpected lines %q", short(lines))
	}
	if !strings.HasSuffix(lines[2], " [line cut]") || len(lines[2]) != maxStderrLine+len(" [line cut]") {
		t.Fatalf("long line: length %d, want %d with a cut marker", len(lines[2]), maxStderrLine+len(" [line cut]"))
	}
	if lines[3] != "still reading" {
		t.Fatalf("line after the long one = %q", lines[3])
	}
}

func short(lines []string) []string {
	out := make([]string, len(lines))
	for i, l := range lines {
		if len(l) > 60 {
			l = l[:60] + "..."
		}
		out[i] = l
	}
	return out
}

// The worker directory reaches the worker's sys.path byte for byte, even
// with bytes that Go's %q would escape differently from Python.
func TestBootCodeKeepsTheWorkerDirExact(t *testing.T) {
	py, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("no python3")
	}
	dir := "/tmp/r\xffe\"f\\l\noép\x01"
	code := strings.SplitN(bootCode(dir), "; from reflop_worker", 2)[0] +
		"; sys.stdout.buffer.write(os.fsencode(sys.path[0]))"
	cmd := exec.Command(py, "-I", "-B", "-c", code)
	cmd.Env = []string{"LC_ALL=C"}
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("python: %v", err)
	}
	if string(out) != dir {
		t.Fatalf("sys.path[0] = %q, want %q", out, dir)
	}
}

// reflopd keeps at most maxStderrTail bytes of a worker's stderr and logs at
// most stderrLogLines lines per window, however much the worker writes.
func TestReadStderrBounds(t *testing.T) {
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	// One window: the clock stands still.
	t0 := time.Now()
	stderrNow = func() time.Time { return t0 }
	defer func() { stderrNow = time.Now }()
	var logged int
	var summary string
	wk := &Worker{Spec: Spec{Name: "t", Log: func(f string, a ...any) {
		logged++
		if strings.Contains(f, "not logged") {
			summary = fmt.Sprintf(f, a...)
		}
	}}}
	done := make(chan struct{})
	go func() { wk.readStderr(r, make(chan sandbox.HelperReport, 1)); close(done) }()
	line := strings.Repeat("y", maxStderrLine+100) + "\n"
	go func() {
		for i := 0; i < 2000; i++ {
			w.Write([]byte(line))
		}
		w.Close()
	}()
	<-done
	n := 0
	for _, l := range wk.stderr {
		if len(l) > maxStderrLine+len(" [line cut]") {
			t.Fatalf("a kept line has %d bytes", len(l))
		}
		n += len(l)
	}
	if n > maxStderrTail || len(wk.stderr) == 0 {
		t.Fatalf("kept %d bytes in %d lines", n, len(wk.stderr))
	}
	// stderrLogLines lines, then one count of the rest when stderr ends.
	if logged != stderrLogLines+1 || !strings.Contains(summary, fmt.Sprint(2000-stderrLogLines)) {
		t.Fatalf("logged %d lines; summary %q", logged, summary)
	}
}

// Empty lines cost their newline: a flood of them cannot grow the tail.
func TestKeepTailEmptyLines(t *testing.T) {
	var lines []string
	for i := 0; i < 1_000_000; i++ {
		lines = keepTail(append(lines, ""), maxStderrTail)
	}
	if len(lines) > maxStderrTailLines {
		t.Fatalf("kept %d empty lines", len(lines))
	}
}
