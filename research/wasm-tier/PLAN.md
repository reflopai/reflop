# A WebAssembly tier inside programs

Could a sandboxed WebAssembly tier run the non-tensor parts of a training or generation loop (tokenizers,
decoders, environment steps) on the server, so a bounded program never has to return to the client?

Status: plan written 2026-12-05 against 0.6.1, moved here 2026-12-08; nothing built. Research, judged effort high
and security review high. It needs bounded programs ([`research/network-latency`](../network-latency/PLAN.md) R1
and R2) and the user's decision before anything else.

## 1. The idea

PLAN §13.2 keeps a WebAssembly sandbox as an M8 research option for non-tensor code, labeled as a different
security tier. Inside a bounded program it would remove the last reasons to return to the client: tokenizers,
decoders, environment steps. Autoregressive generation that stops on a decoded string, reinforcement learning
with an environment written in ordinary code, and data pipelines that tokenize on the fly would all run next to
the GPU.

## 2. What it changes

The security argument changes from "no code" to "code in a sandbox". Every other topic in `research/` keeps I1
(the server never runs client-supplied code); this one is the exception and is written up as one.
[`research/network-latency`](../network-latency/PLAN.md) section 4 excludes running the Guest's Python on the
Owner in any form; a WASM tier is the narrower, explicitly separate version of that question, limited to
non-tensor code. It stays off by default and Owner-enabled, as the plan already says.

What a design would have to settle:

- How WASM code exchanges values with the tensor program: only through fixed, typed, size-bounded buffers, never
  device memory.
- Bounds on fuel (instructions), memory and wall time per call, checked the way FLOP and memory bounds are
  checked for tensor code.
- Which runtime, its own attack surface and its update cadence, and that the worker still has no network (I5).
- How the Owner sees and limits it in `reflopd status` and the rails.

## 3. Decision for the user

Should reFLOP ever run Guest-supplied code on the Owner, even in a WASM sandbox that is off by default? This
changes what reFLOP is, so it is the user's decision alone. Until then the topic stays a placeholder.
