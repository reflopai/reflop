// SPDX-License-Identifier: Apache-2.0

package sandbox

// MissingLayers lists the worker sandbox layers this kernel cannot apply.
// reflopd serves Guests only when the list is empty, unless the Owner
// accepts weak isolation (ADR-082): without Landlock a worker can read and
// write every file the Owner can, and without seccomp it can exec, fork,
// ptrace and open sockets.
func MissingLayers() []string { return missingLayers(LandlockABI(), SeccompAvailable()) }

func missingLayers(landlockABI int, seccomp bool) []string {
	var m []string
	if landlockABI <= 0 {
		m = append(m, "Landlock")
	}
	if !seccomp {
		m = append(m, "seccomp")
	}
	return m
}
