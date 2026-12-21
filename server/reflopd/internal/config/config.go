// SPDX-License-Identifier: Apache-2.0

// Package config holds reflopd settings. No file is required: Defaults()
// is a complete, safe configuration. An optional reflopd.toml overrides
// values; `reflopd rails set` and `reflopd quota set` persist their changes
// in the state directory (settings.json), which overrides both.
package config

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/BurntSushi/toml"
	"golang.org/x/sys/unix"

	"github.com/reflopai/reflop/pkg/opset"
)

// DefaultPort is reflopd's TCP port.
const DefaultPort = 7460

// Bytes is a byte count that accepts "20GiB"-style strings in TOML/JSON.
type Bytes uint64

var bytesRe = regexp.MustCompile(`^\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGTP]I?B?|B)?\s*$`) // matched upper-cased

// ParseBytes parses "4GiB", "512 MiB", "1000000", "2TB".
func ParseBytes(s string) (Bytes, error) {
	m := bytesRe.FindStringSubmatch(strings.ToUpper(strings.TrimSpace(s)))
	if m == nil {
		return 0, fmt.Errorf("invalid size %q (examples: 4GiB, 512MiB, 1000000)", s)
	}
	f, err := strconv.ParseFloat(m[1], 64)
	if err != nil {
		return 0, err
	}
	unit := strings.TrimSuffix(strings.TrimSuffix(m[2], "B"), "I")
	mult := map[string]float64{"": 1, "K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40, "P": 1 << 50}[unit]
	if strings.Contains(m[2], "B") && !strings.Contains(m[2], "I") && unit != "" {
		mult = map[string]float64{"K": 1e3, "M": 1e6, "G": 1e9, "T": 1e12, "P": 1e15}[unit]
	}
	v := f * mult
	if v < 0 || v > 1<<63 {
		return 0, fmt.Errorf("size %q out of range", s)
	}
	return Bytes(v), nil
}

func (b Bytes) String() string {
	units := []string{"B", "KiB", "MiB", "GiB", "TiB", "PiB"}
	v := float64(b)
	i := 0
	for v >= 1024 && i < len(units)-1 {
		v /= 1024
		i++
	}
	if i == 0 {
		return fmt.Sprintf("%d B", uint64(b))
	}
	s := strconv.FormatFloat(v, 'f', 2, 64)
	s = strings.TrimRight(strings.TrimRight(s, "0"), ".")
	return s + " " + units[i]
}

func (b *Bytes) UnmarshalText(t []byte) error {
	v, err := ParseBytes(string(t))
	*b = v
	return err
}

func (b Bytes) MarshalText() ([]byte, error) { return []byte(strconv.FormatUint(uint64(b), 10)), nil }

// Duration accepts Go duration strings.
type Duration time.Duration

func (d *Duration) UnmarshalText(t []byte) error {
	v, err := time.ParseDuration(string(t))
	*d = Duration(v)
	return err
}

func (d Duration) MarshalText() ([]byte, error) { return []byte(time.Duration(d).String()), nil }

// Rails are always-on limits that keep the machine alive (PLAN.md §9.6).
type Rails struct {
	DiskFreeFloorPercent uint32 `toml:"disk_free_floor_percent" json:"disk_free_floor_percent"`
	DiskFreeFloorBytes   Bytes  `toml:"disk_free_floor_bytes" json:"disk_free_floor_bytes"`
	HostRAMFloorBytes    Bytes  `toml:"host_ram_floor_bytes" json:"host_ram_floor_bytes"`
	MaxPIDs              uint32 `toml:"max_pids" json:"max_pids"`
}

// Limits are protocol sanity limits (robustness, not usage limits).
type Limits struct {
	MaxFrameBytes        Bytes  `toml:"max_frame_bytes" json:"max_frame_bytes"`
	MaxNodes             uint32 `toml:"max_nodes" json:"max_nodes"`
	MaxGraphInputs       uint32 `toml:"max_graph_inputs" json:"max_graph_inputs"`
	MaxDims              uint32 `toml:"max_dims" json:"max_dims"`
	MaxTensorNumel       uint64 `toml:"max_tensor_numel" json:"max_tensor_numel"`
	MaxInlineTensorBytes Bytes  `toml:"max_inline_tensor_bytes" json:"max_inline_tensor_bytes"`
	MaxConstantBytes     Bytes  `toml:"max_constant_bytes" json:"max_constant_bytes"`
	MaxFetchBytes        Bytes  `toml:"max_fetch_bytes" json:"max_fetch_bytes"`
	MaxListLength        uint32 `toml:"max_list_length" json:"max_list_length"`
	UploadChunkBytes     Bytes  `toml:"upload_chunk_bytes" json:"upload_chunk_bytes"`
	MaxManifestBytes     Bytes  `toml:"max_manifest_bytes" json:"max_manifest_bytes"`
	MaxGraphsPerSession  uint32 `toml:"max_graphs_per_session" json:"max_graphs_per_session"`
	MaxHandlesPerSession uint32 `toml:"max_handles_per_session" json:"max_handles_per_session"`
	MaxConnections       uint32 `toml:"max_connections" json:"max_connections"`
	// MaxConnectionsPerIdentity caps one Guest's authenticated connections,
	// so no Guest can hold every max_connections slot (ADR-182).
	MaxConnectionsPerIdentity uint32 `toml:"max_connections_per_identity" json:"max_connections_per_identity"`
}

// Quota is an optional per-identity fairness limit. Zero means unset, so
// an explicit 0 is rejected wherever a value is given (SEC_SWEEP L5): 0
// would read as "nothing allowed" but act as "no limit".
type Quota struct {
	DeviceMemoryBytes Bytes  `toml:"device_memory" json:"device_memory,omitempty"`
	MaxSessions       uint32 `toml:"max_sessions" json:"max_sessions,omitempty"`
	ExecuteWallMS     uint64 `toml:"execute_wall_ms" json:"execute_wall_ms,omitempty"`
	ExecuteFLOPs      uint64 `toml:"execute_flops" json:"execute_flops,omitempty"`
	StorageBytes      Bytes  `toml:"storage" json:"storage,omitempty"`
	UploadBytesPerSec Bytes  `toml:"upload_bandwidth" json:"upload_bandwidth,omitempty"`
}

// IsZero reports whether no quota is set.
func (q Quota) IsZero() bool { return q == Quota{} }

// Numerics are server numeric defaults; clients may request changes within
// this allowlist.
type Numerics struct {
	TF32Matmul     bool `toml:"tf32_matmul" json:"tf32_matmul"`
	TF32CuDNN      bool `toml:"tf32_cudnn" json:"tf32_cudnn"`
	Deterministic  bool `toml:"deterministic" json:"deterministic"`
	CuDNNBenchmark bool `toml:"cudnn_benchmark" json:"cudnn_benchmark"`
}

// Config is the complete reflopd configuration.
type Config struct {
	Listen    []string `toml:"listen"`    // host:port; default 127.0.0.1:7460
	Advertise []string `toml:"advertise"` // addresses written into invites
	Rails     Rails    `toml:"rails"`
	Limits    Limits   `toml:"limits"`
	Numerics  Numerics `toml:"numerics"`
	Session   struct {
		TTL Duration `toml:"ttl"`
	} `toml:"session"`
	Audit struct {
		RetentionDays int `toml:"retention_days"`
	} `toml:"audit"`
	Sandbox struct {
		// AcceptWeakIsolation serves Guests even when Landlock or seccomp
		// is unavailable (ADR-082).
		AcceptWeakIsolation bool `toml:"accept_weak_isolation"`
		// TryUserNamespaces adds user+network namespaces when the kernel
		// allows unprivileged ones (not on Ubuntu 24.04 defaults).
		TryUserNamespaces bool `toml:"try_user_namespaces"`
	} `toml:"sandbox"`
	Devices struct {
		CUDA []int `toml:"cuda"` // physical ordinals to expose; empty = all
		CPU  bool  `toml:"cpu"`
	} `toml:"devices"`
	Ops struct {
		Disabled     []string        `toml:"disabled"`
		Capabilities map[string]bool `toml:"capabilities"` // Tier 2 toggles
	} `toml:"ops"`
	Yield struct {
		Auto     bool     `toml:"auto"`
		Interval Duration `toml:"interval"`
		// Suspend moves Guest workers' GPU memory to host RAM while
		// auto-yield pauses them (ADR-030). Off by default.
		Suspend bool `toml:"suspend"`
	} `toml:"yield"`
	Checkpoints Checkpoints      `toml:"checkpoints"`
	Quotas      map[string]Quota `toml:"quotas"`
	// Allow lists, per identity name, what the Owner lets that Guest use
	// beyond the default (`reflopd allow`, ADR-167). Keys as in Quotas.
	Allow map[string][]string `toml:"allow"`
}

// Allowance is a group of PyTorch calls under `reflop run` that a Guest may
// use only when the Owner allows it (ADR-167): they show the whole GPU or
// hold it beyond the Guest's own work. Off for every Guest by default.
type Allowance struct {
	Name    string
	Summary string // one line for `reflopd allow`
}

// Allowances are the names `reflopd allow` accepts, in the order shown.
var Allowances = []Allowance{
	{"gpu-info", "whole-GPU free memory and NVML telemetry (utilization, temperature, power, clock): shows the Owner's and other Guests' use of the GPU"},
	{"sleep", "torch.cuda._sleep: a kernel that keeps the GPU busy for as many cycles as the Guest asks"},
	{"tuning", "TunableOp (torch.cuda.tunable): tunes the Guest's GEMMs on the GPU, as long as the Guest's tuning limits allow"},
}

// KnownAllowance reports whether name is an allowance.
func KnownAllowance(name string) bool {
	for _, a := range Allowances {
		if a.Name == name {
			return true
		}
	}
	return false
}

// Allowed reports whether identity name may use allowance a.
func (c Config) Allowed(name, a string) bool {
	for _, x := range c.Allow[name] {
		if x == a {
			return true
		}
	}
	return false
}

// Checkpoints is the Owner's switch for Guest checkpoints (ADR-029). They
// are off by default: every checkpoint writes the Guest's whole state to
// this machine's disk, which wears SSDs, and doubles that state's GPU memory
// while it is copied.
type Checkpoints struct {
	Enabled bool `toml:"enabled" json:"enabled"`
	// Interval is how often a session's checkpoint is written to disk, and,
	// with RAM checkpoints off, the shortest time between two checkpoints
	// and the default a Guest gets. Never below MinCheckpointInterval.
	Interval Duration `toml:"interval" json:"interval"`
	// RAM keeps each session's newest checkpoint in this machine's RAM
	// between disk writes (ADR-061). Unset means on. reflopd writes the RAM
	// copy to disk every Interval, when the session's worker ends, and when
	// reflopd stops, and drops it first when the RAM rail needs the memory.
	RAM *bool `toml:"ram,omitempty" json:"ram,omitempty"`
	// RAMInterval is the shortest time between two checkpoints of a session
	// with RAM checkpoints on, and the default a Guest gets.
	RAMInterval Duration `toml:"ram_interval,omitempty" json:"ram_interval,omitempty"`
}

// RAMOn reports whether checkpoints are kept in RAM between disk writes.
func (c Checkpoints) RAMOn() bool { return c.RAM == nil || *c.RAM }

// RAMEvery is the RAM interval, the default when unset.
func (c Checkpoints) RAMEvery() time.Duration {
	if c.RAMInterval == 0 {
		return DefaultRAMCheckpointInterval
	}
	return time.Duration(c.RAMInterval)
}

// GuestInterval is the shortest time between two checkpoints of a session.
func (c Checkpoints) GuestInterval() time.Duration {
	if c.RAMOn() {
		return min(c.RAMEvery(), time.Duration(c.Interval))
	}
	return time.Duration(c.Interval)
}

// Checkpoint interval bounds. The floor is a hard limit: no setting, flag or
// Guest request goes below it (each checkpoint can write as much as the
// GPU's memory).
const (
	MinCheckpointInterval     = 5 * time.Minute
	DefaultCheckpointInterval = 10 * time.Minute
	MaxCheckpointInterval     = 24 * time.Hour
	// RAM checkpoints (ADR-061) write no disk; each still doubles the
	// state's GPU memory for a moment while it is copied.
	MinRAMCheckpointInterval     = 30 * time.Second
	DefaultRAMCheckpointInterval = time.Minute
)

// Rail minimums: no configuration can go below these, so the rails are
// never off (SEC_SWEEP L5). Going below DefaultRails needs
// `reflopd rails set --force`.
const (
	MinDiskFreeFloorPercent = 1
	MinDiskFreeFloorBytes   = 1 << 30
	MinHostRAMFloorBytes    = 512 << 20
	MinMaxPIDs              = 64
)

// DefaultRails are the user-confirmed defaults: keep max(10%, 20 GiB) of
// the store filesystem free and 4 GiB of host RAM free.
func DefaultRails() Rails {
	return Rails{
		DiskFreeFloorPercent: 10,
		DiskFreeFloorBytes:   20 << 30,
		HostRAMFloorBytes:    4 << 30,
		MaxPIDs:              4096,
	}
}

// Defaults returns the built-in configuration.
func Defaults() Config {
	var c Config
	c.Listen = []string{fmt.Sprintf("127.0.0.1:%d", DefaultPort)}
	c.Rails = DefaultRails()
	c.Limits = Limits{
		MaxFrameBytes:        64 << 20,
		MaxNodes:             1_000_000,
		MaxGraphInputs:       65_536,
		MaxDims:              16,
		MaxTensorNumel:       1 << 40,
		MaxInlineTensorBytes: 1 << 20,
		MaxConstantBytes:     64 << 10,
		MaxFetchBytes:        16 << 30,
		MaxListLength:        65_536,
		UploadChunkBytes:     4 << 20,
		MaxManifestBytes:     1 << 20,
		MaxGraphsPerSession:  65_536,
		MaxHandlesPerSession: 1 << 22,
		MaxConnections:       256,

		MaxConnectionsPerIdentity: 32,
	}
	c.Numerics = Numerics{TF32Matmul: false, TF32CuDNN: true}
	c.Session.TTL = Duration(30 * time.Minute)
	c.Audit.RetentionDays = 30
	c.Sandbox.TryUserNamespaces = true
	c.Devices.CPU = true
	c.Ops.Capabilities = map[string]bool{
		"linalg": true, "complex": true, "fp8": true, "ctc": true, "cdist_backward": true,
		"rnn_fused": true, // ADR-067; _cudnn_rnn itself is BANNED (ADR-051)
		// ADR-071: reflop.sdpa may run the flash and efficient CUDA kernels on
		// worker-built inputs; their direct ops stay BANNED (ADR-051).
		"fused_attention": true,
		// ADR-076: the worker may replay a captured program as a CUDA graph
		// it records from the validated plan; every check still runs.
		"cuda_graphs": true,
		// ADR-077: reflop.lstm/gru run a whole recurrent layer as one node,
		// in a fixed worker loop over existing kernels.
		"rnn_sequence": true,
	}
	c.Yield.Interval = Duration(2 * time.Second)
	c.Checkpoints.Interval = Duration(DefaultCheckpointInterval)
	c.Quotas = map[string]Quota{}
	return c
}

// Settings are values changed at runtime by Owner commands.
type Settings struct {
	Rails  *Rails           `json:"rails,omitempty"`
	Quotas map[string]Quota `json:"quotas,omitempty"`
	// Allow replaces reflopd.toml's whole [allow] entry for a name; an
	// empty list takes everything away.
	Allow        map[string][]string `json:"allow,omitempty"`
	Yield        *bool               `json:"yield_auto,omitempty"`
	YieldSuspend *bool               `json:"yield_suspend,omitempty"`
	Checkpoints  *Checkpoints        `json:"checkpoints,omitempty"`
}

// LoadFile reads the optional config file over Defaults(), without
// settings.json. Commands that change a setting start from it, so a value
// set only in reflopd.toml is kept (GH#275).
func LoadFile(configFile string) (Config, error) {
	c := Defaults()
	if b, err := os.ReadFile(configFile); err == nil {
		md, err := toml.Decode(string(b), &c)
		if err != nil {
			return c, fmt.Errorf("%s: %w", configFile, err)
		}
		if und := md.Undecoded(); len(und) > 0 {
			return c, fmt.Errorf("%s: unknown keys: %v", configFile, und)
		}
		if err := checkQuotaZeros(md, c.Quotas); err != nil {
			return c, fmt.Errorf("%s: %w", configFile, err)
		}
		// Here too: settings.json may replace the entry, hiding a typo.
		if err := checkAllow(c.Allow); err != nil {
			return c, fmt.Errorf("%s: %w", configFile, err)
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return c, err
	}
	return c, nil
}

// Load reads the optional config file and settings file over Defaults().
func Load(configFile, settingsFile string) (Config, error) {
	c, err := LoadFile(configFile)
	if err != nil {
		return c, err
	}
	s, err := LoadSettings(settingsFile)
	if err != nil {
		return c, err
	}
	if s.Rails != nil {
		c.Rails = *s.Rails
	}
	for k, v := range s.Quotas {
		if c.Quotas == nil {
			c.Quotas = map[string]Quota{}
		}
		c.Quotas[k] = v
	}
	for k, v := range s.Allow {
		if c.Allow == nil {
			c.Allow = map[string][]string{}
		}
		c.Allow[k] = v
	}
	if s.Yield != nil {
		c.Yield.Auto = *s.Yield
	}
	if s.YieldSuspend != nil {
		c.Yield.Suspend = *s.YieldSuspend
	}
	if s.Checkpoints != nil {
		c.Checkpoints = *s.Checkpoints
	}
	return c, c.Validate()
}

// The largest counts a quota may set; `reflopd quota set` and Validate use
// the same bounds. An execute_wall_ms above about 9.2e12 overflows the
// watchdog's time.Duration, which then kills every execute at once.
const (
	MaxQuotaSessions      = 1 << 16
	MaxQuotaExecuteWallMS = 1 << 40
	MaxQuotaExecuteFLOPs  = 1 << 62
)

// quotaFields are the TOML keys of Quota.
var quotaFields = []string{"device_memory", "max_sessions", "execute_wall_ms", "execute_flops", "storage", "upload_bandwidth"}

// checkQuotaZeros rejects quota keys written as 0: 0 means unset, so
// `device_memory = 0` would silently allow everything (SEC_SWEEP L5).
func checkQuotaZeros(md toml.MetaData, qs map[string]Quota) error {
	for name, q := range qs {
		vals := map[string]uint64{"device_memory": uint64(q.DeviceMemoryBytes), "max_sessions": uint64(q.MaxSessions),
			"execute_wall_ms": q.ExecuteWallMS, "execute_flops": q.ExecuteFLOPs, "storage": uint64(q.StorageBytes),
			"upload_bandwidth": uint64(q.UploadBytesPerSec)}
		for _, f := range quotaFields {
			if md.IsDefined("quotas", name, f) && vals[f] == 0 {
				return fmt.Errorf("quotas.%s.%s = 0 would mean no limit; remove the line for no limit", name, f)
			}
		}
	}
	return nil
}

// Validate rejects nonsensical values. Every rail and limit has a range,
// and none can be 0, so no setting silently turns a protection off
// (SEC_SWEEP L5).
// checkAllow refuses an allowance reflopd does not know (fail closed).
func checkAllow(allow map[string][]string) error {
	for name, list := range allow {
		for _, a := range list {
			if !KnownAllowance(a) {
				return fmt.Errorf("allow.%s: unknown allowance %q", name, a)
			}
		}
	}
	return nil
}

// protocolCapabilities are the capabilities a worker reports that are
// protocol features, not Tier 2 switches. [ops.capabilities] takes them too:
// false hides one from Guests without refusing it on the worker (ADR-171).
// tests/security/conformance/test_capability_names.py keeps the list in step
// with the worker.
var protocolCapabilities = []string{
	"guarded_capture", "sdpa_flash", "session_allocator", "session_events", "session_generators",
	"session_green_contexts", "session_memory", "session_profiler", "session_runtime", "session_tuning",
	"timed_execute",
}

// efficientDtypes are the dtypes PyTorch's efficient attention kernel takes,
// the suffixes of the worker's sdpa_efficient_<dtype> capabilities.
var efficientDtypes = []string{"float16", "bfloat16", "float32"}

// knownCapability says whether [ops.capabilities] takes the key: a Tier 2
// switch or a protocol capability.
func knownCapability(k string) bool {
	if dt, ok := strings.CutPrefix(k, "sdpa_efficient_"); ok {
		return slices.Contains(efficientDtypes, dt)
	}
	return slices.Contains(KnownCapabilities(), k) || slices.Contains(protocolCapabilities, k)
}

// KnownCapabilities are the Tier 2 switches [ops.capabilities] takes: the
// keys of the default config.
func KnownCapabilities() []string {
	var out []string
	for c := range Defaults().Ops.Capabilities {
		out = append(out, c)
	}
	slices.Sort(out)
	return out
}

// checkOps refuses an [ops] name reflopd does not know, as checkAllow does for
// allowances: a misspelt entry would load and turn nothing off (GH#364).
func checkOps(disabled []string, caps map[string]bool) error {
	for _, n := range disabled {
		if _, ok := opset.ByName(n); ok {
			continue
		}
		msg := fmt.Sprintf("ops.disabled: unknown operator %q", n)
		if _, ok := opset.ByName(n + ".default"); ok {
			msg += fmt.Sprintf(" (names carry their overload: %q)", n+".default")
		} else if m := closest(n, opNames()); m != "" {
			msg += fmt.Sprintf(" (did you mean %q?)", m)
		}
		return errors.New(msg)
	}
	known := KnownCapabilities()
	keys := make([]string, 0, len(caps))
	for k := range caps {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	for _, k := range keys {
		if knownCapability(k) {
			continue
		}
		msg := fmt.Sprintf("ops.capabilities: unknown capability %q", k)
		cands := append(slices.Clone(known), protocolCapabilities...)
		for _, dt := range efficientDtypes {
			cands = append(cands, "sdpa_efficient_"+dt)
		}
		if m := closest(k, cands); m != "" {
			msg += fmt.Sprintf(" (did you mean %q?)", m)
		}
		return errors.New(msg + "; known: " + strings.Join(known, ", "))
	}
	return nil
}

func opNames() []string {
	all := opset.All()
	out := make([]string, len(all))
	for i, o := range all {
		out[i] = o.Name
	}
	return out
}

// closest returns the candidate nearest to s by edit distance, if it is near
// enough to be a likely typo (a quarter of s's length, at least 1).
func closest(s string, candidates []string) string {
	best, bestD := "", max(1, len(s)/4)+1
	for _, c := range candidates {
		if d := editDistance(s, c, bestD); d < bestD {
			best, bestD = c, d
		}
	}
	return best
}

// editDistance is the Levenshtein distance of a and b, or limit when it is
// at least limit.
func editDistance(a, b string, limit int) int {
	if d := len(a) - len(b); d >= limit || -d >= limit {
		return limit
	}
	prev := make([]int, len(b)+1)
	cur := make([]int, len(b)+1)
	for j := range prev {
		prev[j] = j
	}
	for i := 1; i <= len(a); i++ {
		cur[0] = i
		low := cur[0]
		for j := 1; j <= len(b); j++ {
			cost := 1
			if a[i-1] == b[j-1] {
				cost = 0
			}
			cur[j] = min(prev[j]+1, cur[j-1]+1, prev[j-1]+cost)
			low = min(low, cur[j])
		}
		if low >= limit {
			return limit
		}
		prev, cur = cur, prev
	}
	return min(prev[len(b)], limit)
}

func (c Config) Validate() error {
	if err := checkAllow(c.Allow); err != nil {
		return err
	}
	if err := checkOps(c.Ops.Disabled, c.Ops.Capabilities); err != nil {
		return err
	}
	r := c.Rails
	if r.DiskFreeFloorPercent < MinDiskFreeFloorPercent || r.DiskFreeFloorPercent > 90 {
		return fmt.Errorf("rails.disk_free_floor_percent must be %d..90", MinDiskFreeFloorPercent)
	}
	if r.DiskFreeFloorBytes < MinDiskFreeFloorBytes {
		return fmt.Errorf("rails.disk_free_floor_bytes must be at least %s", Bytes(MinDiskFreeFloorBytes))
	}
	if r.HostRAMFloorBytes < MinHostRAMFloorBytes {
		return fmt.Errorf("rails.host_ram_floor_bytes must be at least %s", Bytes(MinHostRAMFloorBytes))
	}
	if r.MaxPIDs < MinMaxPIDs || r.MaxPIDs > 1<<22 {
		return fmt.Errorf("rails.max_pids must be %d..%d", MinMaxPIDs, 1<<22)
	}
	l := c.Limits
	if l.MaxFrameBytes < 1<<20 || l.MaxFrameBytes > 1<<30 {
		return errors.New("limits.max_frame_bytes must be between 1 MiB and 1 GiB")
	}
	half := uint64(l.MaxFrameBytes / 2)
	for _, x := range []struct {
		name     string
		v        uint64
		min, max uint64
	}{
		{"upload_chunk_bytes", uint64(l.UploadChunkBytes), 4 << 10, half},
		{"max_inline_tensor_bytes", uint64(l.MaxInlineTensorBytes), 1, half},
		{"max_constant_bytes", uint64(l.MaxConstantBytes), 1, half},
		{"max_manifest_bytes", uint64(l.MaxManifestBytes), 4 << 10, half},
		{"max_fetch_bytes", uint64(l.MaxFetchBytes), 1 << 20, 1 << 40},
		{"max_nodes", uint64(l.MaxNodes), 1, 100_000_000},
		{"max_graph_inputs", uint64(l.MaxGraphInputs), 1, 1 << 20},
		{"max_dims", uint64(l.MaxDims), 1, 64},
		{"max_tensor_numel", l.MaxTensorNumel, 1, 1 << 48},
		{"max_list_length", uint64(l.MaxListLength), 1, 1 << 24},
		{"max_graphs_per_session", uint64(l.MaxGraphsPerSession), 1, 1 << 24},
		{"max_handles_per_session", uint64(l.MaxHandlesPerSession), 1, 1 << 26},
		{"max_connections", uint64(l.MaxConnections), 1, 65_536},
		{"max_connections_per_identity", uint64(l.MaxConnectionsPerIdentity), 1, 65_536},
	} {
		if x.v < x.min || x.v > x.max {
			return fmt.Errorf("limits.%s must be %d..%d (got %d)", x.name, x.min, x.max, x.v)
		}
	}
	if err := c.Checkpoints.Validate(); err != nil {
		return err
	}
	if c.Audit.RetentionDays < 1 || c.Audit.RetentionDays > 3650 {
		return errors.New("audit.retention_days must be 1..3650")
	}
	for name, q := range c.Quotas {
		for _, x := range []struct {
			key    string
			v, max uint64
		}{
			{"max_sessions", uint64(q.MaxSessions), MaxQuotaSessions},
			{"execute_wall_ms", q.ExecuteWallMS, MaxQuotaExecuteWallMS},
			{"execute_flops", q.ExecuteFLOPs, MaxQuotaExecuteFLOPs},
		} {
			if x.v > x.max {
				return fmt.Errorf("quotas.%s.%s must be at most %d (got %d)", name, x.key, x.max, x.v)
			}
		}
	}
	// 0 or less would expire every detached session at the next check,
	// losing state the Guest could have resumed.
	if c.Session.TTL <= 0 {
		return fmt.Errorf("session.ttl must be positive (got %s)", time.Duration(c.Session.TTL))
	}
	if c.Yield.Interval <= 0 {
		return fmt.Errorf("yield.interval must be positive (got %s)", time.Duration(c.Yield.Interval))
	}
	return nil
}

// BelowDefaults lists the rails set below DefaultRails (allowed, but
// `reflopd rails set` asks for --force).
func (r Rails) BelowDefaults() []string {
	return r.LoweredBelowDefaults(DefaultRails())
}

// LoweredBelowDefaults lists the rails below DefaultRails that are also
// lower than in was: what a change to was newly lowers below a default.
func (r Rails) LoweredBelowDefaults(was Rails) []string {
	d := DefaultRails()
	var out []string
	if r.DiskFreeFloorPercent < d.DiskFreeFloorPercent && r.DiskFreeFloorPercent < was.DiskFreeFloorPercent {
		out = append(out, fmt.Sprintf("disk percent %d%% < default %d%%", r.DiskFreeFloorPercent, d.DiskFreeFloorPercent))
	}
	if r.DiskFreeFloorBytes < d.DiskFreeFloorBytes && r.DiskFreeFloorBytes < was.DiskFreeFloorBytes {
		out = append(out, fmt.Sprintf("disk floor %s < default %s", r.DiskFreeFloorBytes, d.DiskFreeFloorBytes))
	}
	if r.HostRAMFloorBytes < d.HostRAMFloorBytes && r.HostRAMFloorBytes < was.HostRAMFloorBytes {
		out = append(out, fmt.Sprintf("RAM floor %s < default %s", r.HostRAMFloorBytes, d.HostRAMFloorBytes))
	}
	if r.MaxPIDs < d.MaxPIDs && r.MaxPIDs < was.MaxPIDs {
		out = append(out, fmt.Sprintf("max pids %d < default %d", r.MaxPIDs, d.MaxPIDs))
	}
	return out
}

// LoadSettings reads settings.json (missing file = empty settings).
func LoadSettings(path string) (Settings, error) {
	var s Settings
	b, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return s, nil
	}
	if err != nil {
		return s, err
	}
	dec := json.NewDecoder(strings.NewReader(string(b)))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&s); err != nil {
		return s, fmt.Errorf("%s: %w", path, err)
	}
	return s, nil
}

// UpdateSettings reads settings.json, applies fn and writes the result,
// holding an exclusive lock on settings.json.lock throughout, so Owner
// commands that run at the same time (a script setting several quotas,
// `users delete` during `quota set`) never drop each other's change. When
// fn returns an error nothing is written.
func UpdateSettings(path string, fn func(*Settings) error) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	lock, err := os.OpenFile(path+".lock", os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return err
	}
	defer lock.Close()
	for {
		err = unix.Flock(int(lock.Fd()), unix.LOCK_EX)
		if !errors.Is(err, unix.EINTR) {
			break
		}
	}
	if err != nil {
		return fmt.Errorf("locking %s: %w", path, err)
	}
	s, err := LoadSettings(path)
	if err != nil {
		return err
	}
	if err := fn(&s); err != nil {
		return err
	}
	return SaveSettings(path, s)
}

// SaveSettings writes settings.json atomically with mode 0600. Owner
// commands use UpdateSettings, which also serializes them.
func SaveSettings(path string, s Settings) error {
	b, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		return err
	}
	return WriteFileAtomic(path, append(b, '\n'), 0o600)
}

// WriteFileAtomic writes via a temp file and rename, durably: the data is
// synced before the rename and the directory after it, so after a power loss
// the file is either the old one or the new one. That matters for
// identities.json: a `reflopd revoke` that printed success must not come
// back undone.
func WriteFileAtomic(path string, data []byte, mode os.FileMode) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	f, err := os.CreateTemp(dir, "."+filepath.Base(path)+".tmp-*")
	if err != nil {
		return err
	}
	tmp := f.Name()
	defer os.Remove(tmp)
	if _, err := f.Write(data); err != nil {
		f.Close()
		return err
	}
	if err := f.Chmod(mode); err != nil {
		f.Close()
		return err
	}
	if err := f.Sync(); err != nil {
		f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmp, path); err != nil {
		return err
	}
	return SyncDir(dir)
}

// SyncDir makes a rename or a new file in dir durable. Filesystems that
// cannot sync a directory (EINVAL) need no sync for that.
func SyncDir(dir string) error {
	d, err := os.Open(dir)
	if err != nil {
		return err
	}
	defer d.Close()
	if err := d.Sync(); err != nil && !errors.Is(err, unix.EINVAL) {
		return fmt.Errorf("syncing %s: %w", dir, err)
	}
	return nil
}

// Validate enforces the checkpoint interval's hard floor (ADR-029).
func (c Checkpoints) Validate() error {
	iv := time.Duration(c.Interval)
	if iv < MinCheckpointInterval {
		return fmt.Errorf("checkpoints.interval must be at least %s (got %s): each checkpoint can write as much as "+
			"the GPU's memory to disk", MinCheckpointInterval, iv)
	}
	if iv > MaxCheckpointInterval {
		return fmt.Errorf("checkpoints.interval must be at most %s", MaxCheckpointInterval)
	}
	if c.RAMInterval != 0 {
		r := time.Duration(c.RAMInterval)
		if r < MinRAMCheckpointInterval {
			return fmt.Errorf("checkpoints.ram_interval must be at least %s (got %s): each checkpoint doubles the "+
				"Guest state's GPU memory while it is copied", MinRAMCheckpointInterval, r)
		}
		if r > iv {
			return fmt.Errorf("checkpoints.ram_interval (%s) must not be longer than checkpoints.interval (%s)", r, iv)
		}
	}
	return nil
}
