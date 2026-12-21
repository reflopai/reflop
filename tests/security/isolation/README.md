# Isolation probes

The sandbox isolation probes (invariant I5, [PLAN.md §17.5](../../../docs/PLAN.md))
live next to the code that embeds them, because `go:embed` cannot reach this
directory:

| File | What |
|---|---|
| `server/worker/testprobes/_probes.py` | the probes: each tries something the sandbox must block (sockets, reading the Owner's files, exec, fork, ptrace, mount, unshare, setuid, SIGIO owners, file leases, inode flags, `fallocate` past the size limit, …) |
| `server/bundle_probes.go` | embeds them, only with `-tags reflop_probes`; release builds never contain them |
| `server/reflopd/internal/server/isolation_test.go` | builds reflopd as `serve` does and starts one Guest worker per probe through `spawnWorker`, so the server's own choice of layers is tested; checks each probe was blocked. `TestIsolationProbesNeedTheSandbox` runs every probe with no sandbox and requires it to succeed there: a probe that file permissions or Yama already block proves nothing |
| `.github/workflows/isolation.yml` | runs them in CI (PRs touching reflopd, the worker or `go.mod`, pushes to `main`, nightly), with user namespaces on and off. The three CUDA probes run only on a host with a GPU |

Run them by hand:

```sh
make build
REFLOP_HOME=/tmp/rf ./bin/reflopd runtime install --variant cpu
REFLOP_TEST_HOME=/tmp/rf make test-isolation
```

`TestIsolationProbesNeedTheSandbox` really does what each probe tries, as
your user: it writes files with fresh names in your home and in the test
home's store and removes them, never overwrites a file that exists, and
skips a probe whose target (for example `~/.ssh/id_ed25519`) is missing.

`REFLOP_TEST_STRICT=1` turns every skip into a failure: no runtime, no
Landlock, no seccomp, a probe target that does not exist, or a user namespace
mode other than `REFLOP_TEST_USERNS` (`0` off, `1` on). CI always sets it.
