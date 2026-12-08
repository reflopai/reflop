# Content addressing beyond graphs: values with an identity

Graphs already have an identity: the server computes a SHA-256 over their canonical encoding (ADR-001), so equal
graphs are equal everywhere. What changes if every result, and every block of uploaded or hosted data, gets an
identity too?

Status: plan written 2026-12-05 against 0.6.1, moved here 2026-12-08; nothing built, nothing measured for it.
Recipe-addressed values: judged payoff high, effort medium, security review low (per identity). The Owner weight
store: payoff medium-high, effort medium, security review medium (I5, I6, I8). Upload deduplication within one
identity, the cheap first step, is a performance item, not part of this topic.

## 1. Recipe-addressed values

**What.** Give every result an id computed from how it was made:

```text
value_id = H(graph hash, ids of the inputs, seed, numerics settings, runtime version)
```

Computing this id needs no tensor bytes, so it is free. (Hashing the content of GPU tensors each step would cost
far more than it saves.) This is the input-addressed scheme build systems such as Nix use.

**What it buys.**

- **Idempotent submission.** A client that lost its connection resends the same program. The server sees the id
  of work it already did or is doing and attaches the client to it. Retries can never apply an optimizer step
  twice.
- **Memoization.** Re-running a notebook cell, evaluating the same checkpoint again, or recomputing
  frozen-backbone features for a LoRA run returns the stored handle.
- **Shared prefixes.** Ten sweep branches that start with the same preprocessing compute it once.
- **Receipts.** The Owner's daemon can sign (program id, input ids, output id, FLOPs). That is a reproducibility
  record, and the unit that quotes and a FLOP ledger (GH#163) and audited results (GH#166) work with.

**Security.** The memo table is per identity (I8). A shared table would let one Guest test whether another has
computed something. The table is bounded and counts against quota. Cached results of non-deterministic kernels
are "a valid result", not "the result a rerun would give"; strict numerics should say which one it promises.

## 2. Never send the same bytes twice

Three steps, cheapest first. Step 1 is a performance item; steps 2 and 3 change what a Guest can bind and are
this topic's.

1. Chunk-level deduplication of uploads within one identity (content-defined chunking). A new dataset version or
   a model with frozen layers sends only what changed.
2. **An Owner-curated weight store.** The Owner adds public safetensors files with an Owner command; Guests bind
   them by SHA-256. A Guest who fine-tunes a public 5 GB model uploads nothing.
3. **Server-side derivation.** A dataset variant (normalized, resized, tokenized on the client and augmented on
   the GPU) is a program over a resident dataset, not a new upload.

**Security.** Dedup must stay inside one identity; across identities, "this chunk exists already" tells a Guest
about another's data. The weight store is read-only, filled only by the Owner, validated as strictly as any
safetensors (I6). The worker still has no network (I5): the Owner fetches, not the worker, and never on a Guest's
request with a Guest-chosen URL.

**Limit.** Trained float weights do not deduplicate. This helps datasets and frozen bases, not checkpoints.

**Why it matters.** Uploads run at link speed (GH#108): reFLOP already matches plain ssh, so the only way to win
is to send fewer bytes. Large weights and datasets cross a home uplink.

## 3. Decision for the user

Should Owners be able to host public weights for their Guests (section 2, step 2)? Not decided.

## 4. Prior art to read

From memory. Verify each before quoting it, and check the license before reading code closely.

| Topic | Where to look | For |
|---|---|---|
| Input-addressed builds | Nix, Bazel remote caching | Section 1 |
| Content-defined chunking | rsync, restic, casync | Section 2, step 1 |
