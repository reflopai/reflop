// SPDX-License-Identifier: Apache-2.0

package config

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/reflopai/reflop/pkg/opset"
)

func TestParseBytes(t *testing.T) {
	for in, want := range map[string]Bytes{
		"4GiB": 4 << 30, "4gib": 4 << 30, "512 MiB": 512 << 20, "20GB": 20e9, "1000000": 1e6, "4G": 4 << 30, "1.5KiB": 1536,
	} {
		got, err := ParseBytes(in)
		if err != nil || got != want {
			t.Errorf("ParseBytes(%q) = %d, %v; want %d", in, got, err, want)
		}
	}
	for _, bad := range []string{"", "GiB", "-1", "4 XB", "1e3"} {
		if _, err := ParseBytes(bad); err == nil {
			t.Errorf("ParseBytes(%q) accepted", bad)
		}
	}
}

func TestDefaultsValidate(t *testing.T) {
	if err := Defaults().Validate(); err != nil {
		t.Fatal(err)
	}
}

// SEC_SWEEP L5: no value turns a rail or limit off.
func TestZeroNeverDisablesProtection(t *testing.T) {
	mut := map[string]func(*Config){
		"disk percent 0":    func(c *Config) { c.Rails.DiskFreeFloorPercent = 0 },
		"disk bytes 0":      func(c *Config) { c.Rails.DiskFreeFloorBytes = 0 },
		"ram 0":             func(c *Config) { c.Rails.HostRAMFloorBytes = 0 },
		"ram below minimum": func(c *Config) { c.Rails.HostRAMFloorBytes = MinHostRAMFloorBytes - 1 },
		"pids 0":            func(c *Config) { c.Rails.MaxPIDs = 0 },
		"max_nodes 0":       func(c *Config) { c.Limits.MaxNodes = 0 },
		"max_connections 0": func(c *Config) { c.Limits.MaxConnections = 0 },
		"max_fetch 0":       func(c *Config) { c.Limits.MaxFetchBytes = 0 },
		"max_handles 0":     func(c *Config) { c.Limits.MaxHandlesPerSession = 0 },
		"max_graphs 0":      func(c *Config) { c.Limits.MaxGraphsPerSession = 0 },
		"manifest 0":        func(c *Config) { c.Limits.MaxManifestBytes = 0 },
		"numel 0":           func(c *Config) { c.Limits.MaxTensorNumel = 0 },
		"list 0":            func(c *Config) { c.Limits.MaxListLength = 0 },
		"inputs 0":          func(c *Config) { c.Limits.MaxGraphInputs = 0 },
		"inline 0":          func(c *Config) { c.Limits.MaxInlineTensorBytes = 0 },
		"constant 0":        func(c *Config) { c.Limits.MaxConstantBytes = 0 },
		"retention 0":       func(c *Config) { c.Audit.RetentionDays = 0 },
		"retention < 0":     func(c *Config) { c.Audit.RetentionDays = -1 },
	}
	for name, f := range mut {
		c := Defaults()
		f(&c)
		if err := c.Validate(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	r := DefaultRails()
	r.HostRAMFloorBytes = MinHostRAMFloorBytes
	if len(r.BelowDefaults()) != 1 {
		t.Errorf("BelowDefaults = %v", r.BelowDefaults())
	}
}

// SEC_SWEEP L5: `device_memory = 0` in reflopd.toml would have meant
// "unlimited"; it is rejected, and omitting the key still means no limit.
func TestQuotaZeroInTOMLRejected(t *testing.T) {
	dir := t.TempDir()
	cfg := filepath.Join(dir, "reflopd.toml")
	os.WriteFile(cfg, []byte("[quotas.alice]\ndevice_memory = \"0\"\nmax_sessions = 1\n"), 0o600)
	if _, err := Load(cfg, filepath.Join(dir, "settings.json")); err == nil || !strings.Contains(err.Error(), "device_memory") {
		t.Fatalf("got %v", err)
	}
	os.WriteFile(cfg, []byte("[quotas.alice]\ndevice_memory = \"6GiB\"\n"), 0o600)
	c, err := Load(cfg, filepath.Join(dir, "settings.json"))
	if err != nil || c.Quotas["alice"].DeviceMemoryBytes != 6<<30 || c.Quotas["alice"].MaxSessions != 0 {
		t.Fatalf("got %+v, %v", c.Quotas, err)
	}
}

// The checkpoint interval has a hard floor no setting can go below (ADR-029).
func TestCheckpointIntervalFloor(t *testing.T) {
	d := Defaults()
	if d.Checkpoints.Enabled || time.Duration(d.Checkpoints.Interval) != 10*time.Minute {
		t.Fatalf("defaults: %+v (want off, 10m)", d.Checkpoints)
	}
	for _, iv := range []time.Duration{0, time.Minute, 5*time.Minute - time.Second, 25 * time.Hour} {
		c := Checkpoints{Enabled: true, Interval: Duration(iv)}
		if c.Validate() == nil {
			t.Errorf("interval %s accepted", iv)
		}
	}
	for _, iv := range []time.Duration{5 * time.Minute, 10 * time.Minute, 24 * time.Hour} {
		if err := (Checkpoints{Interval: Duration(iv)}).Validate(); err != nil {
			t.Errorf("interval %s: %v", iv, err)
		}
	}
	// The floor holds for the config file and the settings file alike.
	dir := t.TempDir()
	cf := filepath.Join(dir, "reflopd.toml")
	os.WriteFile(cf, []byte("[checkpoints]\nenabled = true\ninterval = \"1m\"\n"), 0o600)
	if _, err := Load(cf, filepath.Join(dir, "settings.json")); err == nil {
		t.Fatal("config file with a 1m checkpoint interval loaded")
	}
	os.WriteFile(filepath.Join(dir, "settings.json"), []byte(`{"checkpoints":{"enabled":true,"interval":"2m"}}`), 0o600)
	if _, err := Load(filepath.Join(dir, "none.toml"), filepath.Join(dir, "settings.json")); err == nil {
		t.Fatal("settings with a 2m checkpoint interval loaded")
	}
}

// RAM checkpoints (ADR-061) are on unless the Owner turns them off, every
// minute by default, never under 30 s and never less often than the disk.
func TestRAMCheckpointSettings(t *testing.T) {
	d := Defaults().Checkpoints
	if !d.RAMOn() || d.RAMEvery() != time.Minute || d.GuestInterval() != time.Minute {
		t.Fatalf("defaults: on=%v every=%s guest=%s", d.RAMOn(), d.RAMEvery(), d.GuestInterval())
	}
	off := false
	if c := (Checkpoints{Interval: Duration(10 * time.Minute), RAM: &off}); c.RAMOn() || c.GuestInterval() != 10*time.Minute {
		t.Fatalf("off: %+v", c)
	}
	for _, r := range []time.Duration{time.Second, 29 * time.Second, 11 * time.Minute} {
		if (Checkpoints{Interval: Duration(10 * time.Minute), RAMInterval: Duration(r)}).Validate() == nil {
			t.Errorf("ram_interval %s accepted", r)
		}
	}
	for _, r := range []time.Duration{30 * time.Second, 2 * time.Minute, 10 * time.Minute} {
		if err := (Checkpoints{Interval: Duration(10 * time.Minute), RAMInterval: Duration(r)}).Validate(); err != nil {
			t.Errorf("ram_interval %s: %v", r, err)
		}
	}
	// A settings file written before RAM checkpoints existed turns them on.
	dir := t.TempDir()
	sf := filepath.Join(dir, "settings.json")
	os.WriteFile(sf, []byte(`{"checkpoints":{"enabled":true,"interval":"10m0s"}}`), 0o600)
	c, err := Load(filepath.Join(dir, "none.toml"), sf)
	if err != nil {
		t.Fatal(err)
	}
	if !c.Checkpoints.Enabled || !c.Checkpoints.RAMOn() || c.Checkpoints.GuestInterval() != time.Minute {
		t.Fatalf("old settings: %+v", c.Checkpoints)
	}
	cf := filepath.Join(dir, "reflopd.toml")
	os.WriteFile(cf, []byte("[checkpoints]\nenabled = true\nram = false\n"), 0o600)
	if c, err = Load(cf, filepath.Join(dir, "none.json")); err != nil || c.Checkpoints.RAMOn() {
		t.Fatalf("ram = false in the config file: %+v (%v)", c.Checkpoints, err)
	}
	os.WriteFile(cf, []byte("[checkpoints]\nenabled = true\nram_interval = \"10s\"\n"), 0o600)
	if _, err = Load(cf, filepath.Join(dir, "none.json")); err == nil {
		t.Fatal("a 10s ram_interval loaded")
	}
}

// Every Tier 2 group is on by default (O11, ADR-067), and an Owner's
// [ops.capabilities] table turns off only the groups it names.
func TestCapabilityToggles(t *testing.T) {
	all := []string{"linalg", "complex", "fp8", "rnn_fused", "ctc", "cdist_backward", "fused_attention", "cuda_graphs", "rnn_sequence"}
	for _, k := range all {
		if on, ok := Defaults().Ops.Capabilities[k]; !ok || !on {
			t.Errorf("%s is not on by default", k)
		}
	}
	dir := t.TempDir()
	file := filepath.Join(dir, "reflopd.toml")
	if err := os.WriteFile(file, []byte("[ops]\ncapabilities = { rnn_fused = false }\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	c, err := Load(file, filepath.Join(dir, "settings.json"))
	if err != nil {
		t.Fatal(err)
	}
	for _, k := range all {
		if want := k != "rnn_fused"; c.Ops.Capabilities[k] != want {
			t.Errorf("%s = %v after turning rnn_fused off, want %v", k, c.Ops.Capabilities[k], want)
		}
	}
}

// A hand-edited reflopd.toml is held to the bounds `reflopd quota set`
// applies: an execute_wall_ms past about 9.2e12 overflowed the watchdog's
// time.Duration, which then killed every execute of that Guest at once. A
// session TTL or yield interval of 0 or less is refused too.
func TestConfigFileValuesAreRangeChecked(t *testing.T) {
	dir := t.TempDir()
	cfg := filepath.Join(dir, "reflopd.toml")
	settings := filepath.Join(dir, "settings.json")
	for body, want := range map[string]string{
		"[quotas.alice]\nexecute_wall_ms = 10000000000000\n":    "execute_wall_ms",
		"[quotas.alice]\nexecute_flops = 9223372036854775807\n": "execute_flops",
		"[quotas.alice]\nmax_sessions = 70000\n":                "max_sessions",
		"[session]\nttl = \"0s\"\n":                             "session.ttl",
		"[session]\nttl = \"-5m\"\n":                            "session.ttl",
		"[yield]\ninterval = \"0s\"\n":                          "yield.interval",
	} {
		if err := os.WriteFile(cfg, []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := Load(cfg, settings); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%q: got %v, want an error about %s", body, err, want)
		}
	}
	ok := fmt.Sprintf("[quotas.alice]\nexecute_wall_ms = %d\nexecute_flops = %d\nmax_sessions = %d\n[session]\nttl = \"10s\"\n",
		MaxQuotaExecuteWallMS, MaxQuotaExecuteFLOPs, MaxQuotaSessions)
	if err := os.WriteFile(cfg, []byte(ok), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(cfg, settings); err != nil {
		t.Fatalf("the largest values were refused: %v", err)
	}
}

// Owner commands that update settings.json at the same time keep every
// change (each one used to read, change and rename the file unlocked).
func TestUpdateSettingsKeepsConcurrentChanges(t *testing.T) {
	path := filepath.Join(t.TempDir(), "settings.json")
	const n = 32
	var wg sync.WaitGroup
	errs := make(chan error, n)
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			errs <- UpdateSettings(path, func(s *Settings) error {
				if s.Quotas == nil {
					s.Quotas = map[string]Quota{}
				}
				s.Quotas[fmt.Sprintf("guest%d", i)] = Quota{MaxSessions: uint32(i + 1)}
				time.Sleep(time.Millisecond) // widen the window a lost update needs
				return nil
			})
		}(i)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		if err != nil {
			t.Fatal(err)
		}
	}
	s, err := LoadSettings(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(s.Quotas) != n {
		t.Fatalf("%d of %d quotas survived", len(s.Quotas), n)
	}
	// An error from the change writes nothing.
	if err := UpdateSettings(path, func(s *Settings) error {
		s.Quotas = nil
		return errors.New("refused")
	}); err == nil {
		t.Fatal("the change's error was dropped")
	}
	if s, _ := LoadSettings(path); len(s.Quotas) != n {
		t.Fatal("a refused change was written")
	}
}

// ADR-167: settings.json's allowances replace reflopd.toml's for a name,
// and an unknown one is refused.
func TestAllowances(t *testing.T) {
	dir := t.TempDir()
	cf, sf := filepath.Join(dir, "reflopd.toml"), filepath.Join(dir, "settings.json")
	if err := os.WriteFile(cf, []byte("[allow]\nalice = [\"gpu-info\", \"sleep\"]\nbob = [\"sleep\"]\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := UpdateSettings(sf, func(s *Settings) error {
		s.Allow = map[string][]string{"alice": {}}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	c, err := Load(cf, sf)
	if err != nil {
		t.Fatal(err)
	}
	if c.Allowed("alice", "gpu-info") || !c.Allowed("bob", "sleep") || c.Allowed("bob", "gpu-info") {
		t.Fatalf("%v", c.Allow)
	}
	if err := os.WriteFile(cf, []byte("[allow]\nalice = [\"root\"]\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(cf, sf); err == nil || !strings.Contains(err.Error(), `unknown allowance "root"`) {
		t.Fatalf("unknown allowance: %v", err)
	}
}

// GH#364: a misspelt [ops] name loaded and turned nothing off.
func TestOpsNamesMustBeKnown(t *testing.T) {
	dir := t.TempDir()
	cf, sf := filepath.Join(dir, "reflopd.toml"), filepath.Join(dir, "settings.json")
	for _, c := range []struct{ toml, want string }{
		{"disabled = [\"aten._scaled_mm.default\"]\ncapabilities = { fp8 = false, cuda_graphs = false }", ""},
		// Protocol capabilities may be hidden (ADR-171).
		{"capabilities = { session_generators = false, sdpa_efficient_bfloat16 = false }", ""},
		{"capabilities = { session_generator = false }", `did you mean "session_generators"?`},
		{"capabilities = { sdpa_efficient_bfloat61 = false }", `unknown capability "sdpa_efficient_bfloat61" (did you mean "sdpa_efficient_bfloat16"?)`},
		{"disabled = [\"aten.no_such_op.default\"]", `unknown operator "aten.no_such_op.default"`},
		{"disabled = [\"aten.mm\"]", `names carry their overload: "aten.mm.default"`},
		{"disabled = [\"aten.mm.defualt\"]", `did you mean "aten.mm.default"?`},
		{"capabilities = { fused_atention = false }", `unknown capability "fused_atention" (did you mean "fused_attention"?)`},
		{"capabilities = { gpu = false }", `unknown capability "gpu"; known: cdist_backward, complex, ctc, cuda_graphs,`},
	} {
		if err := os.WriteFile(cf, []byte("[ops]\n"+c.toml+"\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		_, err := Load(cf, sf)
		switch {
		case c.want == "" && err != nil:
			t.Errorf("%s: %v", c.toml, err)
		case c.want != "" && (err == nil || !strings.Contains(err.Error(), c.want)):
			t.Errorf("%s: got %v, want %q", c.toml, err, c.want)
		}
	}
}

func TestKnownCapabilitiesCoverTheOpset(t *testing.T) {
	known := KnownCapabilities()
	for _, o := range opset.All() {
		if o.Capability != "" && !slices.Contains(known, o.Capability) {
			t.Errorf("%s: capability %q is not a [ops.capabilities] key", o.Name, o.Capability)
		}
	}
}
