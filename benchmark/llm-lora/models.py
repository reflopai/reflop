# SPDX-License-Identifier: Apache-2.0
"""The models run.py fine-tunes: key -> (Hugging Face id, {method: train.py arguments that differ from run.py's}).

bf16 weights. Full fine-tuning of Qwen2.5-0.5B runs at batch 2. On a 12 GB GPU it fits natively (7.8 GB reserved at
batch 4, 7.0 GB at batch 2). It ran out of memory on reFLOP at both on 2026-12-10; since buffer donation (ADR-120)
reFLOP peaks at 7.8 and 9.3 GB (see README.md, Results).
"""

MODELS = {
    "qwen2.5-0.5b": ("Qwen/Qwen2.5-0.5B", {"full": ["--batch", "2"], "lora": []}),
    "qwen2.5-1.5b": ("Qwen/Qwen2.5-1.5B", {"lora": []}),
    "qwen2.5-3b": ("Qwen/Qwen2.5-3B", {"lora": []}),
    "smollm3-3b": ("HuggingFaceTB/SmolLM3-3B", {"lora": []}),
    "qwen3-4b": ("Qwen/Qwen3-4B", {"lora": []}),
}

# What fits a 12 GB GPU at batch 4 x 512 (2026-12-10): Qwen2.5-3B LoRA ran out of memory natively, so the 3B models
# and Qwen3-4B need a smaller --batch or a larger GPU; run them with --models.
DEFAULT = ["qwen2.5-0.5b", "qwen2.5-1.5b"]
