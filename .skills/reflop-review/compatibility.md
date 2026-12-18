# reFLOP compatibility guide

Adapted in structure from PyTorch's pr-review backward-compatibility
guidelines (see `SKILL.md`); the rules are reFLOP's. As there, the top-level
principle: **anything that changes user-visible behavior is potentially
breaking.** Find each such change and check that the PR handled it: kept the
old behavior, or changed it on purpose with docs, a CHANGELOG line and,
where needed, an ADR.

## Two sides that update separately

A Guest's `reflop` client (PyPI) and an Owner's `reflopd` (GitHub release)
update independently. Every client feature that needs the Owner must work, or
fail clearly, against an older reflopd, and a newer client must not confuse an
older one's server.

| Change | Requirement |
|---|---|
| New request kind or field the client sends | Gated by a capability string in the handshake (`caps.capabilities`); without it the client raises a `ReflopError` that names the reflopd version needed ("needs reflopd X.Y.Z or newer"), never a protocol error or a hang |
| New field the server sends | Raise reflopd's `MinClientVersion` (`server/reflopd/internal/server/clientversion.go`, ADR-174) to the first client release that decodes it, in the same PR: older clients are then told to update when they connect, instead of failing on the field. Old clients ignore it only if it is optional and the server does not rely on it being read; the client's strict decode rejects unknown fields, so check which direction the field travels |
| New error code | Old clients get a generic error: the message must still make sense |
| New op in `opset.yaml` | New id (ids are permanent), enabled per device in the handshake; the client checks `op_enabled` and falls back or raises |
| Changed op semantics | Not allowed under the same id: a new op |
| Removed or renamed capability | Breaking for every client that checks it |
| `.proto` change | `codegen/gen_proto.sh`, then `codegen/gen.py` (the worker's frame checks); field numbers never reused |

Three different errors, never mixed up (the W7 policy in `BUGS.md`): the
Owner has the feature but has not turned it on (name the setting); the
Owner's reflopd is too old (name the version); the call is not supported at
all (give a workaround, never suggest the Owner could turn it on).

## User-visible behavior

| Change | Impact | Action |
|---|---|---|
| A call that worked now raises | Breaking | Needs the user's decision (an ADR), CHANGELOG |
| A call that raised now works | Usually fine | It must match native PyTorch; docs and `TORCH_COMPATIBILITY.md` updated, and its row in `benchmark/live/torch_calls.py` moves to `pass` |
| Different results for the same program | Breaking unless it fixes wrong results | Say which in the CHANGELOG |
| A new round trip or wait in a call that did not wait | Performance break | Measured; the user's call if it costs anything |
| Changed exception type | Potentially breaking | `ReflopError` subclasses `RuntimeError`; keep `isinstance` checks that users rely on working (for example `AttributeError` for missing properties) |
| Changed default (flush size, timeouts, limits, `reflopd.toml`) | Potentially breaking | Documented, with the variable or setting that restores the old one |
| New environment variable | Fine | Documented where the related ones are |

## Public surface

Public means: the `reflop` package's `__all__`, the `reflop` and `reflopd`
CLIs (commands, flags, exit codes, output that scripts parse), `reflopd.toml`
and the Owner's settings files, the C API in `clib/`, the documented
`REFLOP_*` environment variables, and every behavior the Guest and Owner
guides describe. Under `reflop run`, the public surface is PyTorch's: a
patched `torch.*` function must keep its signature, its return type and its
behavior for inputs the shim does not handle.

## Install and update paths

A change to installs or updates must keep all of these working
(AGENTS.md §8): `uv add reflop` / `pip install reflop`; `install.sh` for the
Guest (active venv, `uv` tool, private venv) and with `--server`;
`reflop update` for each install kind (uv project, uv tool, plain venv; never
downgrades); `reflopd update` (replaces only its own binary after checking
the signature and the new binary's version). Tests: `tests/client/test_update.py`.

## Release artifacts

Wheel and sdist names follow PEP 440 (a pre-release `vX.Y.Z-rcN` builds
`reflop-X.Y.ZrcN-…`). `checksums.txt`, its signature and the three embedded
copies of the release key stay in sync (`TestReleaseKeysInSync`). The PyPI
upload is exactly the signed release's files.
