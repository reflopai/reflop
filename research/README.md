# research/

Design studies for large architectural changes to reFLOP: changes to what the protocol can express, where work
runs, how the client and the server divide a training step, or how they talk. Each one would take weeks, touch
several components, and need new ADRs, and some would need a threat-model review.

Small, local optimizations (a faster code path, a cached value, a trimmed copy) do not belong here. A topic
belongs here when its answer could change reFLOP's shape: if it succeeds, the design documents
(`docs/PLAN.md`, `docs/DECISIONS.md`, `docs/THREAT_MODEL.md`) change with it.

## Topics

| Directory | Question | Status |
|---|---|---|
| [network-latency/](network-latency/PLAN.md) | How can a Guest keep most of native speed when the GPU is tens of milliseconds away? | Plan written; nothing built |

## How a topic is organized

```
research/<topic>/
  PLAN.md          the problem, measured; the candidate designs; how to evaluate them; what to decide
  <idea>/          one directory per idea that gets prototyped: NOTES.md, prototype code, results
  FINDINGS.md      what was learned, once there is something to report
```

- **Start from measurements.** A plan states the problem with numbers from this repository (the live suite in
  `benchmark/`, the studies in `benchmark/per-latency` and `benchmark/overhead-breakdown`), and each idea
  estimates what it would buy using the same model.
- **Prototypes stay here.** Code in `research/` is not shipped: it is not imported by `client/` or `server/` and
  CI only lints it. An idea that proves out moves into the product through the normal path: an ADR in
  `docs/DECISIONS.md`, a branch, tests, and the threat-model update if it needs one.
- **Record rejected ideas** in their `PLAN.md` or `FINDINGS.md`, with the reason and the date, so they are not
  proposed again without a new argument.

## Rules that still apply

Research does not suspend the project's rules (`docs/PLAN.md` §0 and §3, `docs/THREAT_MODEL.md`):

- The security invariants I1-I13 hold for every design here. A design that needs one weakened is written up
  as such, and goes no further until the user decides. Never assume it.
- Every idea lists its cost in security, correctness and complexity next to what it gains. Where that tradeoff
  is medium or large, the user decides before anything is built.
- Prototypes that run on the GPU follow the same care as benchmarks: check that the GPU is free, run against a
  throwaway reflopd, never against the Owner's live daemon.
