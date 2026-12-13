// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/reflopai/reflop/server/reflopd/internal/runtime"
)

// prune keeps the runtime that REFLOP_RUNTIME_VARIANT and the installed
// service's --variant pick, and does not remove every runtime unless told
// to (GH#276).
func TestRuntimePruneKeepsRuntimesInUse(t *testing.T) {
	l, run := ownerHome(t)
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	t.Setenv("REFLOP_RUNTIME_VARIANT", "cpu")
	lock, err := runtime.Load()
	if err != nil {
		t.Fatal(err)
	}
	arch, err := runtime.Arch()
	if err != nil {
		t.Fatal(err)
	}
	id := func(v string) string { return lock.ID(v, arch) }
	install := func(variant string) {
		t.Helper()
		dir := filepath.Join(l.Runtime, id(variant))
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		b, _ := json.Marshal(runtime.Marker{ID: id(variant), Variant: variant})
		if err := os.WriteFile(filepath.Join(dir, "READY.json"), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	installed := func(variant string) bool {
		_, ok := runtime.Find(l.Runtime, id(variant))
		return ok
	}
	for _, v := range []string{"cpu", "cu126", "cu132"} {
		install(v)
	}
	unit := filepath.Join(os.Getenv("XDG_CONFIG_HOME"), "systemd", "user", unitName)
	os.MkdirAll(filepath.Dir(unit), 0o755)
	if err := os.WriteFile(unit, []byte(userUnit([]string{"/opt/reflopd", "serve", "--variant=cu126"})), 0o644); err != nil {
		t.Fatal(err)
	}
	run(ExitOK, "runtime", "prune")
	if !installed("cpu") || !installed("cu126") || installed("cu132") {
		t.Fatalf("prune kept cpu=%v cu126=%v cu132=%v, want cpu and cu126",
			installed("cpu"), installed("cu126"), installed("cu132"))
	}

	os.Remove(unit)
	t.Setenv("REFLOP_RUNTIME_VARIANT", "cu132")
	mustContain(t, run(ExitUsage, "runtime", "prune"), "every installed runtime")
	if !installed("cpu") || !installed("cu126") {
		t.Fatal("a refused prune removed a runtime")
	}
	run(ExitOK, "runtime", "prune", "--force")
	if installed("cpu") || installed("cu126") {
		t.Fatal("prune --force kept a runtime")
	}
}
