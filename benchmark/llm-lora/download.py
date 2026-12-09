# SPDX-License-Identifier: Apache-2.0
"""Download the models' weights and configs into the Hugging Face cache (about 24 GB for all five).

    benchmark/.venv/bin/python benchmark/llm-lora/download.py                 # all
    benchmark/.venv/bin/python benchmark/llm-lora/download.py qwen2.5-0.5b    # some

Only *.json and *.safetensors: the runs use synthetic token ids, so no tokenizer. A gated model would need its
license accepted on huggingface.co and `benchmark/.venv/bin/hf auth login` first.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from huggingface_hub import snapshot_download  # noqa: E402
from huggingface_hub.errors import GatedRepoError  # noqa: E402
from models import MODELS  # noqa: E402


def main() -> None:
    keys = sys.argv[1:] or list(MODELS)
    failed = []
    for key in keys:
        repo = MODELS[key][0]
        t = time.time()
        try:
            path = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors"])
        except GatedRepoError:
            print(f"{key}: {repo} is gated: accept its license on huggingface.co, then `hf auth login`")
            failed.append(key)
            continue
        size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
        print(f"{key}: {size / 1e9:.2f} GB in {time.time() - t:.0f} s ({path})", flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
