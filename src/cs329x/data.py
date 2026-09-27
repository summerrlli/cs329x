"""Shared loaders for the processed PRISM DPO splits."""

import pandas as pd

from cs329x.locale_markers import has_region_cue

DPO_DIR = "data/processed/dpo"


def cue_free_requests(n: int | None = None, seed: int = 0) -> list[str]:
    """First-turn prompts from held-out raters (both countries) with no locale marker.

    Held-out raters never appear in DPO training, so these prompts are unseen by
    every tuned model. Returns all of them when n is None, else a seeded sample.
    """
    df = pd.concat(
        pd.read_json(f"{DPO_DIR}/heldout-{r}.jsonl", lines=True) for r in ("US", "UK")
    )
    first = df[df["turn"] == 0].drop_duplicates("conversation_id")
    texts = first["prompt"].map(lambda m: m[-1]["content"].strip()).drop_duplicates()
    texts = texts[texts.str.len().between(20, 300) & ~texts.map(has_region_cue)]
    if n is None:
        return texts.tolist()
    return texts.sample(n=min(n, len(texts)), random_state=seed).tolist()
