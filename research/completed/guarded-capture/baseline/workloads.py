# SPDX-License-Identifier: Apache-2.0
"""The baseline's workloads: training steps people write, each as `make(dev, n) -> (step, batches)`.

`step(*args)` is one training step (what a Guest would wrap in reflop.capture); `batches` is a list of n argument
tuples, already on the client (CPU), made from a fixed seed. The runner moves them to the device per call, as a data
loader would, so the step sees fresh argument tensors each call.

Models are small, randomly initialised versions of the real architectures (the library code that reads values is
the same at any size). Sequence lengths for the padded variants come from a fixed log-normal distribution (median
~180 tokens, clipped to [16, 512]), a stand-in for instruction-tuning data; no dataset is downloaded.
"""

from __future__ import annotations

import math
import random

import torch
from torch import nn

VOCAB = 256
MAX_LEN = 128  # tokens; the length distribution below is scaled to it (512 -> 128) to keep CPU runs short


def _lengths(n: int, batch: int, seed: int = 0) -> list[list[int]]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        row = []
        for _ in range(batch):
            x = rng.lognormvariate(math.log(180), 0.6)
            row.append(max(4, min(MAX_LEN, round(x * MAX_LEN / 512))))
        out.append(row)
    return out


def _qwen(dev, *, lora=False, grad_ckpt=True, use_cache=False):
    import transformers
    from transformers import Qwen2Config, Qwen2ForCausalLM

    transformers.logging.set_verbosity_error()
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2 * MAX_LEN,
                      attn_implementation="sdpa", tie_word_embeddings=True)
    m = Qwen2ForCausalLM(cfg)
    m.config.use_cache = use_cache
    if grad_ckpt:
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if lora:
        from peft import LoraConfig, get_peft_model

        m = get_peft_model(m, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, task_type="CAUSAL_LM",
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    m.train()
    return m.to(dev)


def _opt(params, dev):
    return torch.optim.AdamW(params, lr=torch.tensor(1e-4, device=dev), capturable=True)


def _lm_step(m, opt):
    def step(batch):
        opt.zero_grad(set_to_none=True)
        loss = m(**batch).loss
        loss.backward()
        opt.step()
        return loss.detach()
    return step


def _padded(n, batch, pad_to, seed=0):
    """Right-padded batches with an attention mask and -100 labels on padding. pad_to: 'max' pads every batch to
    MAX_LEN, 'longest' to the batch's longest row (dynamic padding), an int pads up to its next multiple."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for lens in _lengths(n, batch, seed):
        longest = max(lens)
        if pad_to == "max":
            L = MAX_LEN
        elif pad_to == "longest":
            L = longest
        else:
            L = min(MAX_LEN, -(-longest // pad_to) * pad_to)
        ids = torch.randint(1, VOCAB, (batch, L), generator=g)
        mask = torch.zeros(batch, L, dtype=torch.long)
        for i, k in enumerate(lens):
            mask[i, :k] = 1
        ids = ids * mask
        labels = ids.masked_fill(mask == 0, -100)
        out.append(({"input_ids": ids, "attention_mask": mask, "labels": labels},))
    return out


def _fixed(n, batch, L=MAX_LEN, mask=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        ids = torch.randint(0, VOCAB, (batch, L), generator=g)
        b = {"input_ids": ids, "labels": ids}
        if mask:
            b["attention_mask"] = torch.ones_like(ids)
        out.append((b,))
    return out


def _packed(n, batch, seed=0):
    """Several sequences per row, position ids restarting at each (DataCollatorWithFlattening's output)."""
    g = torch.Generator().manual_seed(seed)
    rows = _lengths(n * 4, batch, seed)
    out = []
    for k in range(n):
        ids = torch.randint(0, VOCAB, (batch, MAX_LEN), generator=g)
        pos = torch.zeros(batch, MAX_LEN, dtype=torch.long)
        for i in range(batch):
            j, r = 0, 0
            while j < MAX_LEN:
                ln = min(rows[(k * 4 + r) % len(rows)][i] // 2 + 4, MAX_LEN - j)
                pos[i, j:j + ln] = torch.arange(ln)
                j += ln
                r += 1
        out.append(({"input_ids": ids, "labels": ids, "position_ids": pos},))
    return out


def llm(variant):
    def make(dev, n):
        lora = variant.endswith("_lora")
        v = variant.removesuffix("_lora")
        m = _qwen(dev, lora=lora)
        opt = _opt([p for p in m.parameters() if p.requires_grad], dev)
        batch = 4
        data = {
            "nomask": lambda: _fixed(n, batch),
            "mask_full": lambda: _fixed(n, batch, mask=True),
            "pad_max": lambda: _padded(n, batch, "max"),
            "pad_longest": lambda: _padded(n, batch, "longest"),
            "pad_bucket32": lambda: _padded(n, batch, 32),
            "packed": lambda: _packed(n, batch),
        }[v]()
        return _lm_step(m, opt), data
    return make


def llm_cache(dev, n):
    """use_cache left on (the model's default; no gradient checkpointing): transformers skips the packed check."""
    m = _qwen(dev, grad_ckpt=False, use_cache=True)
    opt = _opt(list(m.parameters()), dev)
    return _lm_step(m, opt), _fixed(n, 4)


def gradscaler(fused: bool, tensor_lr: bool = True):
    """float16 autocast with GradScaler; Adam foreach (reads found_inf every step) or fused (does not). The
    capture guide asks for a tensor learning rate; tensor_lr=False passes a float, as a schedule-free loop can."""
    def make(dev, n):
        torch.manual_seed(0)
        m = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 10)).to(dev)
        lr = torch.tensor(1e-3, device=dev) if tensor_lr else 1e-3
        opt = torch.optim.Adam(m.parameters(), lr=lr, capturable=not fused, fused=fused or None)
        scaler = torch.amp.GradScaler(dev.type, init_scale=2.0 ** 16, growth_interval=50)

        def step(x, y):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, dtype=torch.float16):
                loss = nn.functional.cross_entropy(m(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            return loss.detach()

        g = torch.Generator().manual_seed(0)
        data = [(torch.randn(32, 64, generator=g), torch.randint(0, 10, (32,), generator=g)) for _ in range(n)]
        return step, data
    return make


def bool_mask(dev, n):
    """A loss over the masked positions only (logits[mask]): the client learns the count every step."""
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 10)).to(dev)
    opt = _opt(list(m.parameters()), dev)

    def step(x, y, mask):
        opt.zero_grad(set_to_none=True)
        out = m(x)
        loss = nn.functional.cross_entropy(out[mask], y[mask])
        loss.backward()
        opt.step()
        return loss.detach()

    g = torch.Generator().manual_seed(0)
    data = [(torch.randn(4, 16, 32, generator=g), torch.randint(0, 10, (4, 16), generator=g),
             torch.rand(4, 16, generator=g) > 0.3) for _ in range(n)]
    return step, data


def multiscale(dev, n):
    """A small CNN trained at a random resolution per batch (multi-scale training), three sizes."""
    torch.manual_seed(0)
    m = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, padding=1, stride=2),
                      nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 10)).to(dev)
    opt = _opt(list(m.parameters()), dev)

    def step(x, y):
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(m(x), y)
        loss.backward()
        opt.step()
        return loss.detach()

    rng = random.Random(0)
    g = torch.Generator().manual_seed(0)
    data = []
    for _ in range(n):
        s = rng.choice((24, 32, 40))
        data.append((torch.randn(8, 3, s, s, generator=g), torch.randint(0, 10, (8,), generator=g)))
    return step, data


def mlp(dev, n):
    """Control: a fixed-shape step that reflop.capture replays today."""
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10)).to(dev)
    opt = _opt(list(m.parameters()), dev)

    def step(x, y):
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(m(x), y)
        loss.backward()
        opt.step()
        return loss.detach()

    g = torch.Generator().manual_seed(0)
    return step, [(torch.randn(32, 64, generator=g), torch.randint(0, 10, (32,), generator=g)) for _ in range(n)]


WORKLOADS = {
    "mlp": mlp,
    "llm_cache": llm_cache,
    "llm_nomask": llm("nomask"),
    "llm_nomask_lora": llm("nomask_lora"),
    "llm_mask_full": llm("mask_full"),
    "llm_pad_max": llm("pad_max"),
    "llm_pad_longest": llm("pad_longest"),
    "llm_pad_bucket32": llm("pad_bucket32"),
    "llm_packed": llm("packed"),
    "amp_foreach": gradscaler(False),
    "amp_fused": gradscaler(True),
    "amp_fused_floatlr": gradscaler(True, tensor_lr=False),
    "bool_mask": bool_mask,
    "multiscale": multiscale,
}
