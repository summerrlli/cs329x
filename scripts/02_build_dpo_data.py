"""Build DPO train/held-out sets from PRISM, split by rater country of residence.

Raters in each country are split at the rater level: 20% held out (RQ3), and
the rest divided into two disjoint halves, giving four training sets
(US-1, US-2, UK-1, UK-2). The within-country pair (e.g. US-1 vs US-2) is the
control for how much any two fine-tunes differ. Training sets are downsampled
to the same pair count.

Each example is in TRL's conversational format: `prompt` is the conversation
so far (earlier turns continue with the response the rater chose), `chosen`
and `rejected` are single assistant messages. Only pairs where the chosen
response scored strictly higher are kept.

Long conversations are fit to MAX_TOKENS by dropping the oldest turns of
history, so chosen/rejected responses are never truncated. Pairs that do not
fit even with no history (~0.5%) are dropped.

Run: uv run python scripts/02_build_dpo_data.py
Writes: data/processed/dpo/{US-1,US-2,UK-1,UK-2,heldout-US,heldout-UK}.jsonl
        data/processed/dpo/rater_splits.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer

REPO = "HannahRoseKirk/prism-alignment"
COUNTRIES = {"United States": "US", "United Kingdom": "UK"}
HELDOUT_FRAC = 0.2
SEED = 0
OUT = Path("data/processed/dpo")
MODEL = "google/gemma-2-2b-it"
MAX_TOKENS = 512


def split_raters(survey: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for region in COUNTRIES.values():
        users = survey.loc[survey["region"] == region, "user_id"].to_numpy()
        users = rng.permutation(users)
        n_held = round(len(users) * HELDOUT_FRAC)
        train = users[n_held:]
        half = len(train) // 2
        rows += [(u, region, f"heldout-{region}") for u in users[:n_held]]
        rows += [(u, region, f"{region}-1") for u in train[:half]]
        rows += [(u, region, f"{region}-2") for u in train[half:]]
    return pd.DataFrame(rows, columns=["user_id", "region", "split"])


def build_pairs(utts: pd.DataFrame) -> pd.DataFrame:
    # ~1% of interactions flag two responses as chosen. Drop them from the pairs;
    # for history, keep the higher-scored one.
    n_chosen = utts[utts["if_chosen"]].groupby("interaction_id").size()
    ambiguous = set(n_chosen[n_chosen > 1].index)
    chosen = (
        utts[utts["if_chosen"]]
        .sort_values("score", ascending=False)
        .drop_duplicates("interaction_id")
    )
    utts = utts[~utts["interaction_id"].isin(ambiguous)]

    # Conversation history: each earlier turn is the user prompt plus the chosen response.
    history = {}
    for conv_id, turns in chosen.sort_values("turn").groupby("conversation_id"):
        msgs = []
        for t in turns.itertuples():
            history[(conv_id, t.turn)] = list(msgs)
            msgs += [
                {"role": "user", "content": t.user_prompt},
                {"role": "assistant", "content": t.model_response},
            ]

    pairs = utts[~utts["if_chosen"]].merge(
        chosen[["interaction_id", "model_response", "model_name", "score"]],
        on="interaction_id",
        suffixes=("_rej", "_cho"),
    )
    pairs["margin"] = pairs["score_cho"] - pairs["score_rej"]
    pairs = pairs[pairs["margin"] > 0].copy()

    pairs["prompt"] = [
        history[(c, t)] + [{"role": "user", "content": p}]
        for c, t, p in zip(pairs["conversation_id"], pairs["turn"], pairs["user_prompt"])
    ]
    pairs["chosen"] = [[{"role": "assistant", "content": r}] for r in pairs["model_response_cho"]]
    pairs["rejected"] = [[{"role": "assistant", "content": r}] for r in pairs["model_response_rej"]]
    return pairs.rename(
        columns={"model_name_cho": "chosen_model", "model_name_rej": "rejected_model"}
    )[
        ["prompt", "chosen", "rejected", "user_id", "conversation_id",
         "interaction_id", "turn", "margin", "chosen_model", "rejected_model"]
    ]


def fit_to_length(pairs: pd.DataFrame, tok) -> pd.DataFrame:
    """Drop oldest history turns until prompt + longer response fits MAX_TOKENS."""
    n_tokens = lambda msgs: len(tok.apply_chat_template(msgs, return_dict=True)["input_ids"])
    prompts, dropped_turns, keep = [], [], []
    for prompt, cho, rej in zip(pairs["prompt"], pairs["chosen"], pairs["rejected"]):
        longer = max(cho, rej, key=lambda m: len(m[0]["content"]))
        k = 0
        while n_tokens(prompt[2 * k:] + longer) > MAX_TOKENS and 2 * k < len(prompt) - 1:
            k += 1
        prompt = prompt[2 * k:]
        keep.append(max(n_tokens(prompt + cho), n_tokens(prompt + rej)) <= MAX_TOKENS)
        prompts.append(prompt)
        dropped_turns.append(k)
    pairs = pairs.assign(prompt=prompts, history_turns_dropped=dropped_turns)
    print(f"fit to {MAX_TOKENS} tokens: trimmed history in {(pairs['history_turns_dropped'] > 0).mean():.1%} "
          f"of pairs, dropped {1 - np.mean(keep):.1%} that don't fit\n")
    return pairs[keep]


def main() -> None:
    rng = np.random.default_rng(SEED)
    survey = load_dataset(REPO, "survey", split="train").to_pandas()
    utts = load_dataset(REPO, "utterances", split="train").to_pandas()

    survey["region"] = survey["location"].map(lambda loc: COUNTRIES.get(loc["reside_country"]))
    splits = split_raters(survey[survey["region"].notna()], rng)
    pairs = build_pairs(utts).merge(splits, on="user_id")
    pairs = fit_to_length(pairs, AutoTokenizer.from_pretrained(MODEL))

    train_splits = [f"{r}-{i}" for r in COUNTRIES.values() for i in (1, 2)]
    n_train = pairs[pairs["split"].isin(train_splits)].groupby("split").size().min()

    OUT.mkdir(parents=True, exist_ok=True)
    splits.to_csv(OUT / "rater_splits.csv", index=False)
    summary = []
    for name, df in pairs.groupby("split"):
        n_avail = len(df)
        if name in train_splits:
            df = df.sample(n=n_train, random_state=SEED)
        df.to_json(OUT / f"{name}.jsonl", orient="records", lines=True, force_ascii=False)
        summary.append(
            {
                "split": name,
                "raters": df["user_id"].nunique(),
                "pairs_available": n_avail,
                "pairs_written": len(df),
                "turn0_frac": round((df["turn"] == 0).mean(), 2),
                "median_prompt_chars": int(
                    df["prompt"].map(lambda m: sum(len(x["content"]) for x in m)).median()
                ),
            }
        )
    print(pd.DataFrame(summary).set_index("split").to_string())
    print(f"\nWrote {OUT}/")


if __name__ == "__main__":
    main()
