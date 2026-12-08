# SPDX-License-Identifier: Apache-2.0
"""Autoregressive sampling: Hugging Face model.generate (unmodified) on a small randomly initialised GPT-2, and the
two hand-written samplers people copy: nanoGPT's generate() (no stop condition) and the same with an EOS check per
token. The unit is one generated token (min_new_tokens keeps every run at full length)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .common import gpt

NEW = 24


def _hf(batch, mask=False, **gen):
    def run(dev, tr):
        import transformers
        from transformers import GPT2Config, GPT2LMHeadModel

        transformers.logging.set_verbosity_error()
        cfg = GPT2Config(vocab_size=96, n_positions=64, n_embd=64, n_layer=2, n_head=4, eos_token_id=95,
                         pad_token_id=0)
        model = GPT2LMHeadModel(cfg).to(dev).eval()
        g = torch.Generator().manual_seed(0)
        ids = torch.randint(1, 95, (batch, 8), generator=g).to(dev)
        # use_cache=False: with the KV cache, generate failed on reflop when the census ran (DynamicCache
        # concatenates onto an empty tensor along dim=-2, which the server's cat validation rejected until
        # GH PR #156; see ../FINDINGS.md). Kept so the counts stay comparable. The cache changes the work per
        # token, not where generate reads values.
        kw = dict(max_new_tokens=NEW, min_new_tokens=NEW, pad_token_id=0, eos_token_id=95, use_cache=False)
        kw.update(gen)
        if mask:
            kw["attention_mask"] = torch.ones_like(ids)
        model.generate(ids, **kw)  # warm-up
        import reflop
        reflop.synchronize()
        tr.begin()
        model.generate(ids, **kw)
        tr.tick(NEW)
        return "token"
    return run


def _hand(eos_check: bool):
    def run(dev, tr):
        model = gpt(dev, T=64).eval()
        idx = torch.randint(1, 95, (1, 8), generator=torch.Generator().manual_seed(0)).to(dev)

        @torch.no_grad()
        def generate(idx):
            for _ in range(NEW):
                logits = model(idx[:, -64:])[:, -1, :]
                v, _ = torch.topk(logits, 20)
                logits[logits < v[:, [-1]]] = -float("inf")
                nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
                idx = torch.cat((idx, nxt), dim=1)
                if eos_check and (nxt == 95).all():
                    break
                tr.tick()
            return idx

        generate(idx)
        import reflop
        reflop.synchronize()
        tr.begin()
        out = generate(idx)
        tr.stop()
        out.tolist()
        return "token"
    return run


VARIANTS = {
    "hf_greedy": _hf(1, do_sample=False),
    "hf_sample_topk_topp": _hf(1, do_sample=True, top_k=50, top_p=0.9),
    "hf_greedy_batch4": _hf(4, do_sample=False),
    "hf_greedy_attention_mask": _hf(1, mask=True, do_sample=False),
    "hand_nanogpt": _hand(False),
    "hand_eos_check": _hand(True),
}
VARIANTS["hf_greedy"].__doc__ = "model.generate, greedy, batch 1"
VARIANTS["hf_sample_topk_topp"].__doc__ = "model.generate, do_sample with top_k=50, top_p=0.9"
VARIANTS["hf_greedy_batch4"].__doc__ = "model.generate, greedy, batch 4"
VARIANTS["hf_greedy_attention_mask"].__doc__ = "model.generate, greedy, with the tokenizer's attention_mask"
VARIANTS["hand_nanogpt"].__doc__ = "nanoGPT-style generate(): top-k, multinomial, no stop condition"
VARIANTS["hand_eos_check"].__doc__ = "the same with `if (next == eos).all(): break` per token"
