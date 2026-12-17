// SPDX-License-Identifier: Apache-2.0

// Package gpu detects NVIDIA GPUs and the driver without loading CUDA in
// reflopd (reflopd never touches the GPU, PLAN.md §9.1). It reads
// /proc/driver/nvidia and, when present, asks nvidia-smi. Detection runs
// only at Owner-triggered times (startup, doctor, runtime install), never
// in response to a Guest request. The one exception is Telemetry, for
// Guests the Owner allowed gpu-info (ADR-167): the server runs it at most
// once a second per GPU, whatever the number of Guests.
package gpu

import (
	"bufio"
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// GPU is one detected device.
type GPU struct {
	Index       int    `json:"index"`
	UUID        string `json:"uuid"`
	Name        string `json:"name"`
	MemoryMiB   uint64 `json:"memory_mib"`
	CCMajor     int    `json:"cc_major"` // 0 if unknown
	CCMinor     int    `json:"cc_minor"`
	BusID       string `json:"bus_id,omitempty"`
	DeviceMinor int    `json:"device_minor"` // /dev/nvidia<N>; -1 if unknown
}

// Info is the detection result.
type Info struct {
	Driver      string `json:"driver"` // e.g. "595.71.05"; "" if none
	DriverMajor int    `json:"driver_major"`
	DriverMinor int    `json:"driver_minor"`
	Open        bool   `json:"open_kernel_module"`
	WSL         bool   `json:"wsl"`
	GPUs        []GPU  `json:"gpus"`
	Notes       []string
}

var driverRe = regexp.MustCompile(`(\d+)\.(\d+)(?:\.(\d+))?`)

var uuidRe = regexp.MustCompile(`^gpu-[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$`)

// UUID returns the canonical hardware identifier, or empty if unavailable.
func (g GPU) StableUUID() string {
	id := strings.ToLower(g.UUID)
	if uuidRe.MatchString(id) {
		return id
	}
	return ""
}

// Find resolves a physical index or full hardware UUID.
func Find(devices []GPU, selector string) (GPU, error) {
	index, err := strconv.Atoi(selector)
	id := strings.ToLower(selector)
	for _, g := range devices {
		if (err == nil && index == g.Index) || (id != "" && id == g.StableUUID()) {
			return g, nil
		}
	}
	return GPU{}, fmt.Errorf("no GPU matches %q (see `reflopd gpu list`)", selector)
}

// Select applies the startup flags, or the configured physical indexes. A
// configured index that matches no GPU is an error, as a bad flag is:
// ignoring it would serve fewer GPUs, or only the CPU.
func Select(info Info, selectors []string, configured []int) (Info, error) {
	if len(selectors) == 0 && len(configured) == 0 {
		return info, nil
	}
	want := make(map[int]bool)
	if len(selectors) == 0 {
		for _, index := range configured {
			if _, err := Find(info.GPUs, strconv.Itoa(index)); err != nil {
				return Info{}, fmt.Errorf("[devices] cuda: no GPU has index %d (see `reflopd gpu list`)", index)
			}
			want[index] = true
		}
	}
	if len(selectors) != 0 {
		clear(want)
		for _, selector := range selectors {
			g, err := Find(info.GPUs, selector)
			if err != nil {
				return Info{}, err
			}
			want[g.Index] = true
		}
	}
	var selected []GPU
	for _, g := range info.GPUs {
		if want[g.Index] {
			selected = append(selected, g)
		}
	}
	info.GPUs = selected
	return info, nil
}

// Detect inspects the machine.
func Detect() Info {
	var inf Info
	if b, err := os.ReadFile("/proc/driver/nvidia/version"); err == nil {
		s := string(b)
		inf.Open = strings.Contains(s, "Open Kernel Module")
		if m := driverRe.FindStringSubmatch(firstLine(s)); m != nil {
			inf.Driver = strings.Trim(m[0], ".")
		}
	}
	if _, err := os.Stat("/dev/dxg"); err == nil {
		inf.WSL = true
	}
	smi := findSMI(inf.WSL)
	if smi != "" {
		inf.GPUs, inf.Driver = querySMI(smi, inf.Driver, &inf.Notes)
	}
	if len(inf.GPUs) == 0 {
		inf.GPUs = fromProc()
	}
	if m := driverRe.FindStringSubmatch(inf.Driver); m != nil {
		inf.DriverMajor, _ = strconv.Atoi(m[1])
		inf.DriverMinor, _ = strconv.Atoi(m[2])
	}
	if inf.Driver == "" && len(inf.GPUs) == 0 {
		inf.Notes = append(inf.Notes, "no NVIDIA driver found; only the CPU device will be served")
	}
	return inf
}

func firstLine(s string) string { l, _, _ := strings.Cut(s, "\n"); return l }

// smiPath finds nvidia-smi as Detect does, including WSL's
// /usr/lib/wsl/lib, which a daemon's PATH often lacks.
func smiPath() string {
	_, err := os.Stat("/dev/dxg")
	return findSMI(err == nil)
}

func findSMI(wsl bool) string {
	cands := []string{"/usr/bin/nvidia-smi", "/usr/local/bin/nvidia-smi", "/bin/nvidia-smi"}
	if wsl {
		cands = append([]string{"/usr/lib/wsl/lib/nvidia-smi"}, cands...)
	}
	for _, c := range cands {
		if st, err := os.Stat(c); err == nil && st.Mode().IsRegular() {
			return c
		}
	}
	if p, err := exec.LookPath("nvidia-smi"); err == nil {
		return p
	}
	return ""
}

func querySMI(smi, driver string, notes *[]string) ([]GPU, string) {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, smi,
		"--query-gpu=index,uuid,name,memory.total,compute_cap,driver_version,pci.bus_id",
		"--format=csv,noheader,nounits").Output()
	if err != nil {
		*notes = append(*notes, "nvidia-smi failed: "+err.Error())
		return nil, driver
	}
	var gs []GPU
	sc := bufio.NewScanner(strings.NewReader(string(out)))
	for sc.Scan() {
		f := strings.Split(sc.Text(), ",")
		if len(f) < 7 {
			continue
		}
		for i := range f {
			f[i] = strings.TrimSpace(f[i])
		}
		g := GPU{UUID: f[1], Name: f[2], BusID: f[6], DeviceMinor: -1}
		g.Index, _ = strconv.Atoi(f[0])
		g.MemoryMiB, _ = strconv.ParseUint(f[3], 10, 64)
		if a, b, ok := strings.Cut(f[4], "."); ok {
			g.CCMajor, _ = strconv.Atoi(a)
			g.CCMinor, _ = strconv.Atoi(b)
		}
		if driver == "" {
			driver = f[5]
		}
		g.DeviceMinor = minorForBus(g.BusID)
		gs = append(gs, g)
	}
	return gs, driver
}

// MemoryUse asks nvidia-smi how much of g's memory is in use, in MiB. Like
// Detect, it runs only at Owner-triggered times (the self-test).
func MemoryUse(g GPU) (usedMiB, totalMiB uint64, ok bool) {
	smi := smiPath()
	if smi == "" {
		return 0, 0, false
	}
	id := g.UUID
	if id == "" {
		id = strconv.Itoa(g.Index)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, smi, "--id="+id, "--query-gpu=memory.used,memory.total",
		"--format=csv,noheader,nounits").Output()
	if err != nil {
		return 0, 0, false
	}
	return parseMemoryUse(string(out))
}

// Sample is one nvidia-smi reading of a GPU's whole-device telemetry, in
// NVML's units. A nil field is one the GPU does not report.
type Sample struct {
	MemoryUsedBytes   *uint64
	MemoryUtilization *uint32 // percent
	Utilization       *uint32 // percent
	TemperatureC      *uint32
	SMClockMHz        *uint32
	PowerMW           *uint64
}

// telemetryQuery is the nvidia-smi --query-gpu list Telemetry reads, in
// the order of parseTelemetry.
const telemetryQuery = "memory.used,utilization.memory,utilization.gpu,temperature.gpu,clocks.sm,power.draw"

// Telemetry asks nvidia-smi for g's telemetry (ADR-167).
func Telemetry(g GPU) (Sample, bool) {
	smi := smiPath()
	if smi == "" {
		return Sample{}, false
	}
	id := g.UUID
	if id == "" {
		id = strconv.Itoa(g.Index)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, smi, "--id="+id, "--query-gpu="+telemetryQuery,
		"--format=csv,noheader,nounits").Output()
	if err != nil {
		return Sample{}, false
	}
	return parseTelemetry(string(out))
}

// parseTelemetry reads one line of telemetryQuery's values. "[N/A]" and
// other text leave a field nil; power.draw is watts with two decimals.
func parseTelemetry(s string) (Sample, bool) {
	f := strings.Split(firstLine(strings.TrimSpace(s)), ",")
	if len(f) != 6 {
		return Sample{}, false
	}
	for i := range f {
		f[i] = strings.TrimSpace(f[i])
	}
	u32 := func(v string) *uint32 {
		n, err := strconv.ParseUint(v, 10, 32)
		if err != nil {
			return nil
		}
		x := uint32(n)
		return &x
	}
	var out Sample
	if mib, err := strconv.ParseUint(f[0], 10, 64); err == nil && mib < 1<<40 {
		b := mib << 20
		out.MemoryUsedBytes = &b
	}
	out.MemoryUtilization, out.Utilization = u32(f[1]), u32(f[2])
	out.TemperatureC, out.SMClockMHz = u32(f[3]), u32(f[4])
	if w, err := strconv.ParseFloat(f[5], 64); err == nil && w >= 0 && w < 1e9 {
		mw := uint64(w*1000 + 0.5)
		out.PowerMW = &mw
	}
	return out, true
}

// ProcessMemory returns the GPU memory, in bytes, that each compute process
// uses on any GPU (nvidia-smi --query-compute-apps), or ok=false.
func ProcessMemory() (map[int]uint64, bool) {
	smi := smiPath()
	if smi == "" {
		return nil, false
	}
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, smi, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits").Output()
	if err != nil {
		return nil, false
	}
	return parseProcessMemory(string(out)), true
}

func parseProcessMemory(s string) map[int]uint64 {
	m := map[int]uint64{}
	for _, ln := range strings.Split(s, "\n") {
		a, b, ok := strings.Cut(ln, ",")
		if !ok {
			continue
		}
		pid, err1 := strconv.Atoi(strings.TrimSpace(a))
		mib, err2 := strconv.ParseUint(strings.TrimSpace(b), 10, 64)
		if err1 == nil && err2 == nil {
			m[pid] += mib << 20
		}
	}
	return m
}

func parseMemoryUse(s string) (used, total uint64, ok bool) {
	u, t, found := strings.Cut(firstLine(strings.TrimSpace(s)), ",")
	if !found {
		return 0, 0, false
	}
	var e1, e2 error
	used, e1 = strconv.ParseUint(strings.TrimSpace(u), 10, 64)
	total, e2 = strconv.ParseUint(strings.TrimSpace(t), 10, 64)
	return used, total, e1 == nil && e2 == nil && total > 0
}

// minorForBus maps a PCI bus id to the /dev/nvidiaN minor number using
// /proc/driver/nvidia/gpus/<bus>/information.
func minorForBus(bus string) int { return minorIn("/proc/driver/nvidia/gpus", bus) }

func minorIn(dir, bus string) int {
	want, ok := pciAddr(bus)
	if !ok {
		return -1
	}
	ents, _ := os.ReadDir(dir)
	for _, e := range ents {
		if got, ok := pciAddr(e.Name()); !ok || got != want {
			continue
		}
		return readMinor(filepath.Join(dir, e.Name(), "information"))
	}
	return -1
}

// pciAddr parses [domain:]bus:device.function in hex. nvidia-smi writes an
// 8-digit domain (00000000:01:00.0) and /proc a 4-digit one (0000:01:00.0),
// so they are compared as numbers, the domain included.
func pciAddr(s string) ([4]uint64, bool) {
	parts := strings.Split(strings.TrimSpace(s), ":")
	if len(parts) == 2 {
		parts = append([]string{"0"}, parts...)
	}
	if len(parts) != 3 {
		return [4]uint64{}, false
	}
	dev, fn, ok := strings.Cut(parts[2], ".")
	if !ok {
		return [4]uint64{}, false
	}
	var a [4]uint64
	for i, f := range []struct {
		s    string
		bits int
	}{{parts[0], 32}, {parts[1], 8}, {dev, 8}, {fn, 8}} {
		v, err := strconv.ParseUint(f.s, 16, f.bits)
		if err != nil || f.s == "" {
			return [4]uint64{}, false
		}
		a[i] = v
	}
	return a, true
}

func readMinor(path string) int {
	b, err := os.ReadFile(path)
	if err != nil {
		return -1
	}
	for _, l := range strings.Split(string(b), "\n") {
		k, v, ok := strings.Cut(l, ":")
		if ok && strings.TrimSpace(k) == "Device Minor" {
			n, err := strconv.Atoi(strings.TrimSpace(v))
			if err == nil {
				return n
			}
		}
	}
	return -1
}

func fromProc() []GPU {
	ents, _ := os.ReadDir("/proc/driver/nvidia/gpus")
	var gs []GPU
	for i, e := range ents {
		p := filepath.Join("/proc/driver/nvidia/gpus", e.Name(), "information")
		b, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		g := GPU{Index: i, BusID: e.Name(), DeviceMinor: readMinor(p)}
		for _, l := range strings.Split(string(b), "\n") {
			k, v, ok := strings.Cut(l, ":")
			if !ok {
				continue
			}
			switch strings.TrimSpace(k) {
			case "Model":
				g.Name = strings.TrimSpace(v)
			case "GPU UUID":
				g.UUID = strings.TrimSpace(v)
			}
		}
		gs = append(gs, g)
	}
	return gs
}

// DeviceNodes lists the /dev nodes a worker needs for the given GPUs.
func DeviceNodes(gs []GPU, wsl bool) []string {
	if wsl {
		return []string{"/dev/dxg"}
	}
	nodes := []string{"/dev/nvidiactl", "/dev/nvidia-uvm"}
	for _, g := range gs {
		if g.DeviceMinor >= 0 {
			nodes = append(nodes, "/dev/nvidia"+strconv.Itoa(g.DeviceMinor))
		}
	}
	return nodes
}
