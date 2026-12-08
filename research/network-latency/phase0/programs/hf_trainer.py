# SPDX-License-Identifier: Apache-2.0
"""Hugging Face transformers.Trainer, unmodified, training a small GPT-2 (randomly initialised, 2 layers) on a
reFLOP device. Trainer has no option for a custom device, so its device is redirected: TrainingArguments.device
and accelerate's Accelerator.device return the reFLOP device (use_cpu=True keeps accelerate on its single-process
path), and torch.accelerator.empty_cache is stubbed out. Everything inside Trainer's loop is the library's own code. A TrainerCallback counts optimizer steps."""

from __future__ import annotations

import torch

STEPS = 40
WARMUP = 4


def _run(mask=False, **overrides):
    def run(dev, tr):
        import accelerate
        import transformers
        from torch.utils.data import Dataset
        from transformers import GPT2Config, GPT2LMHeadModel, Trainer, TrainerCallback, TrainingArguments

        transformers.logging.set_verbosity_error()
        TrainingArguments.device = property(lambda self: (self._setup_devices, dev)[1])  # sets up accelerate state
        TrainingArguments.n_gpu = property(lambda self: 1)
        accelerate.Accelerator.device = property(lambda self: dev)
        # accelerate's free_memory() calls torch.accelerator.empty_cache(), which raised on a reflop device
        # until GH PR #156 (see ../FINDINGS.md); it frees nothing that matters here.
        torch.accelerator.empty_cache = lambda: None

        class Tokens(Dataset):
            def __init__(self):
                g = torch.Generator().manual_seed(0)
                self.x = torch.randint(0, 96, (8 * (STEPS + WARMUP + 2), 32), generator=g)

            def __len__(self):
                return len(self.x)

            def __getitem__(self, i):
                item = {"input_ids": self.x[i], "labels": self.x[i]}
                if mask:  # what a tokenizer returns by default
                    item["attention_mask"] = torch.ones_like(self.x[i])
                return item

        class Count(TrainerCallback):
            def on_step_end(self, args, state, control, **kw):
                if state.global_step == WARMUP:
                    import reflop
                    reflop.synchronize()
                    tr.begin()
                elif state.global_step > WARMUP:
                    tr.tick()
                    if state.global_step == STEPS + WARMUP:
                        tr.stop()

        cfg = GPT2Config(vocab_size=96, n_positions=32, n_embd=64, n_layer=2, n_head=4)
        model = GPT2LMHeadModel(cfg).to(dev)
        import tempfile

        args = dict(output_dir=tempfile.mkdtemp(prefix="reflop-census-"), use_cpu=True, per_device_train_batch_size=8,
                    max_steps=STEPS + WARMUP, logging_steps=10, save_strategy="no", report_to=[],
                    dataloader_num_workers=0, disable_tqdm=True, seed=0, eval_strategy="no")
        args.update(overrides)
        trainer = Trainer(model=model, args=TrainingArguments(**args), train_dataset=Tokens(), callbacks=[Count()])
        trainer.train()
        return "step"
    return run


VARIANTS = {
    "defaults": _run(),
    "nan_filter_off": _run(logging_nan_inf_filter=False),
    "no_clip": _run(max_grad_norm=0.0),
    "grad_accum4": _run(gradient_accumulation_steps=4),
    "bf16": _run(bf16=True),
    "attention_mask": _run(mask=True),
    "attention_mask_nan_filter_off": _run(mask=True, logging_nan_inf_filter=False),
}
VARIANTS["defaults"].__doc__ = "TrainingArguments defaults (logging_steps=10, max_grad_norm=1.0, AdamW)"
VARIANTS["nan_filter_off"].__doc__ = "logging_nan_inf_filter=False"
VARIANTS["no_clip"].__doc__ = "max_grad_norm=0 (no clipping)"
VARIANTS["grad_accum4"].__doc__ = "gradient_accumulation_steps=4"
VARIANTS["bf16"].__doc__ = "bf16=True"
VARIANTS["attention_mask"].__doc__ = "defaults, batches with an attention_mask (as a tokenizer returns them)"
VARIANTS["attention_mask_nan_filter_off"].__doc__ = "attention_mask, logging_nan_inf_filter=False"
