"""Base models the DPO pipeline can train, by short name.

Gemma is the main model; Qwen is the second family for replication. Gemma keeps
the original paths (checkpoints/dpo, results/dpo_train) so earlier runs still resolve.
"""

from pathlib import Path

MODELS = {
    "gemma": "google/gemma-2-2b-it",
    "qwen": "Qwen/Qwen2.5-1.5B-Instruct",
}


def suffix(name: str) -> str:
    return "" if name == "gemma" else f"-{name}"


def ckpt_dir(name: str) -> Path:
    return Path(f"checkpoints/dpo{suffix(name)}")
