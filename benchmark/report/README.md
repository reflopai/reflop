# reFLOP benchmark reports

Each report compares one run of the [live suite](../README.md) with an earlier one. `data/` holds both runs'
JSON with private details removed (`python -m live.sanitize`), so `python -m live.report` regenerates every
table; section 2 of each report is the hand-written analysis.

| Report | reFLOP | Compared with | Setup |
|---|---|---|---|
| [2026-12-06-0.7.0-high-latency](2026-12-06-0.7.0-high-latency/README.md) | 0.7.0; **higher-latency run** | 0.6.0 (2026-12-02) | Owner RTX 5070 (Linux); Guest a MacBook (macOS, arm64) over Tailscale TLS, direct path from another network, 15.5 ms round trip (the others: about 4 ms over a LAN) |
| [2026-12-02-0.6.0](2026-12-02-0.6.0/README.md) | 0.6.0 (CUDA graphs, ADR-076; built from `v0.5.1-2-g0db7425`) | 0.4.5 (2026-11-28) | Owner RTX 5070 (Linux); Guest a MacBook (macOS, arm64) over Tailscale TLS, direct LAN path |
| [2026-11-29-fused-attention](2026-11-29-fused-attention/README.md) | `main` after PR #91 (fused attention, GH#74); b01 and b02 only | 0.4.5 (2026-11-28) | Owner RTX 5070 (Linux); Guest a MacBook (macOS, arm64) over Tailscale TLS, direct LAN path |
| [2026-11-28-0.4.5](2026-11-28-0.4.5/README.md) | 0.4.5 | 0.4.4 (2026-11-28) | Owner RTX 5070 (Linux); Guest a MacBook (macOS, arm64) over Tailscale TLS, direct LAN path |
| [2026-11-28-0.4.4](2026-11-28-0.4.4/README.md) | 0.4.4 | 0.4.1 (2026-11-28) | Owner RTX 5070 (Linux); Guest a MacBook (macOS, arm64) over Tailscale TLS, direct LAN path |
| [2026-11-28](2026-11-28/README.md) | 0.4.1 | 0.2.2 (2026-11-21) | Owner RTX 5070 (Linux); Guest a MacBook (macOS, arm64) over Tailscale TLS, direct LAN path |

The README's chart comes from the [per-latency study](../per-latency/README.md) (0.7.1, 7 December 2026); its other
performance numbers come from the newest full low-latency run (2026-12-02-0.6.0); the fused-attention
report covers b01 and b02 only.

Higher-latency runs are published on purpose, to show how reFLOP behaves when the round trip is longer. They are
marked as such in the table and at the top of the report, and the README never takes its numbers from them.
2026-12-06-0.7.0-high-latency ran with a 15.5 ms round trip to the GPU, about four times the LAN runs'. Its
comparison with 0.6.0 mixes release changes with the network; its section 2.3 shows how the round trip enters
each number.

[historical/](historical/README.md) keeps the 14 and 15 November 2026 reports of the harness the live suite
replaced. Their scripts are no longer in the tree; they are in git history before the live suite was added.
