"""Text-only baseline: how well does surface wording predict region?

RQ1's probe result only counts if it beats a classifier that sees the text
alone. TF-IDF (word 1-2 grams) + logistic regression, cross-validated with
folds grouped so no rater (or other group) appears in both train and test.

Default mode uses PRISM: predict rater country from user prompts and from
chosen responses. For model generations later, pass a jsonl with --data.

Run: uv run python scripts/06_text_baseline.py
     uv run python scripts/06_text_baseline.py --data results/gens.jsonl \
         --text-col text --label-col model_region --group-col prompt_id
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline

SPLITS = ["US-1", "US-2", "UK-1", "UK-2", "heldout-US", "heldout-UK"]
OUT = Path("results/text_baseline")


def prism_frames() -> dict[str, pd.DataFrame]:
    df = pd.concat(
        pd.read_json(f"data/processed/dpo/{s}.jsonl", lines=True) for s in SPLITS
    ).drop_duplicates("interaction_id")
    base = {"label": df["region"], "group": df["user_id"]}
    return {
        "user_prompt": pd.DataFrame({"text": df["prompt"].map(lambda m: m[-1]["content"]), **base}),
        "chosen_response": pd.DataFrame({"text": df["chosen"].map(lambda m: m[0]["content"]), **base}),
    }


def evaluate(df: pd.DataFrame, n_folds: int = 5, seed: int = 0) -> dict:
    y = (df["label"] == sorted(df["label"].unique())[-1]).astype(int).to_numpy()
    probs = np.zeros(len(df))
    for train, test in GroupKFold(n_splits=n_folds, shuffle=True, random_state=seed).split(
        df["text"], y, df["group"]
    ):
        clf = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True),
            LogisticRegression(C=1.0, max_iter=2000),
        )
        clf.fit(df["text"].iloc[train], y[train])
        probs[test] = clf.predict_proba(df["text"].iloc[test])[:, 1]

    # Bootstrap over groups for a CI that respects within-group correlation.
    rng = np.random.default_rng(seed)
    groups = df["group"].to_numpy()
    uniq = np.unique(groups)
    idx_by_group = {g: np.flatnonzero(groups == g) for g in uniq}
    aucs = []
    for _ in range(500):
        idx = np.concatenate([idx_by_group[g] for g in rng.choice(uniq, len(uniq))])
        if len(np.unique(y[idx])) == 2:
            aucs.append(roc_auc_score(y[idx], probs[idx]))
    return {
        "n": len(df),
        "positive_label": sorted(df["label"].unique())[-1],
        "auc": roc_auc_score(y, probs),
        "auc_ci95": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
        "accuracy": accuracy_score(y, probs > 0.5),
        "majority_baseline": max(y.mean(), 1 - y.mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="jsonl with text/label/group columns (default: PRISM)")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--group-col", default="group")
    ap.add_argument("--name", default=None, help="output name for --data mode")
    a = ap.parse_args()

    if a.data:
        raw = pd.read_json(a.data, lines=True)
        frames = {a.name or Path(a.data).stem: pd.DataFrame({
            "text": raw[a.text_col], "label": raw[a.label_col], "group": raw[a.group_col]
        })}
    else:
        frames = prism_frames()

    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in frames.items():
        r = evaluate(df)
        (OUT / f"{name}.json").write_text(json.dumps(r, indent=1))
        print(f"{name:>16}: AUC {r['auc']:.3f} [{r['auc_ci95'][0]:.3f}, {r['auc_ci95'][1]:.3f}]  "
              f"acc {r['accuracy']:.3f} (majority {r['majority_baseline']:.3f}), n={r['n']}")


if __name__ == "__main__":
    main()
