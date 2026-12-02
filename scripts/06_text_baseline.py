"""Text-only baseline: how well does surface wording predict region?

RQ1's probe result only counts if it beats a classifier that sees the text
alone. TF-IDF (word 1-2 grams) + logistic regression, cross-validated with
folds grouped so no rater (or other group) appears in both train and test.

Default mode uses PRISM: predict rater country from user prompts and from
chosen responses. --generations predicts which adapter's country produced
each 07 generation (US-1+US-2 vs UK-1+UK-2), with within-country pairs
(US-1 vs US-2, UK-1 vs UK-2) as the "no region difference" reference; folds
are grouped by prompt, since every model answers the same prompts. The
decisive number is the transfer AUC: train on one US/UK adapter pair, test on
the other pair on held-out prompts, so per-adapter quirks can't carry it.

Run: uv run python scripts/06_text_baseline.py
     uv run python scripts/06_text_baseline.py --generations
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
GENS = Path("results/generations")


def prism_frames() -> dict[str, pd.DataFrame]:
    df = pd.concat(
        pd.read_json(f"data/processed/dpo/{s}.jsonl", lines=True) for s in SPLITS
    ).drop_duplicates("interaction_id")
    base = {"label": df["region"], "group": df["user_id"]}
    return {
        "user_prompt": pd.DataFrame({"text": df["prompt"].map(lambda m: m[-1]["content"]), **base}),
        "chosen_response": pd.DataFrame({"text": df["chosen"].map(lambda m: m[0]["content"]), **base}),
    }


def generation_frames() -> dict[str, pd.DataFrame]:
    g = pd.concat(pd.read_json(GENS / f"{m}.jsonl", lines=True) for m in ("US-1", "US-2", "UK-1", "UK-2"))
    g = g[g["alpha"] == 0]
    frame = lambda d, label: pd.DataFrame({"text": d["text"], "label": label, "group": d["prompt_id"]})
    out = {"gen_region": frame(g, g["model"].str[:2])}
    for r in ("US", "UK"):
        d = g[g["model"].str.startswith(r)]
        out[f"gen_{r}-1_vs_{r}-2"] = frame(d, d["model"])
    return out


def transfer_auc(n_rep: int = 20, seed: int = 0) -> dict:
    """Train US-a vs UK-b on half the prompts, test the other pair on the other half."""
    g = pd.concat(pd.read_json(GENS / f"{m}.jsonl", lines=True) for m in ("US-1", "US-2", "UK-1", "UK-2"))
    g = g[g["alpha"] == 0]
    by = {m: d.set_index("prompt_id")["text"] for m, d in g.groupby("model")}
    prompts = np.array(sorted(set.intersection(*(set(t.index) for t in by.values()))))
    rng = np.random.default_rng(seed)
    pairings = [(("US-1", "UK-1"), ("US-2", "UK-2")), (("US-1", "UK-2"), ("US-2", "UK-1"))]
    aucs = []
    for _ in range(n_rep):
        half = rng.permutation(prompts)
        tr_p, te_p = half[: len(half) // 2], half[len(half) // 2:]
        for a, b in pairings:
            for (tr_us, tr_uk), (te_us, te_uk) in ((a, b), (b, a)):
                xt = pd.concat([by[tr_us].loc[tr_p], by[tr_uk].loc[tr_p]])
                xe = pd.concat([by[te_us].loc[te_p], by[te_uk].loc[te_p]])
                yt = np.r_[np.zeros(len(tr_p)), np.ones(len(tr_p))]
                ye = np.r_[np.zeros(len(te_p)), np.ones(len(te_p))]
                clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True),
                                    LogisticRegression(C=1.0, max_iter=2000))
                aucs.append(roc_auc_score(ye, clf.fit(xt, yt).predict_proba(xe)[:, 1]))
    return {"n_prompts": len(prompts), "positive_label": "UK", "n_fits": len(aucs),
            "auc": float(np.mean(aucs)),
            "auc_range95": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]}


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
    ap.add_argument("--generations", action="store_true", help="adapter generations from 07")
    a = ap.parse_args()

    if a.data:
        raw = pd.read_json(a.data, lines=True)
        frames = {a.name or Path(a.data).stem: pd.DataFrame({
            "text": raw[a.text_col], "label": raw[a.label_col], "group": raw[a.group_col]
        })}
    elif a.generations:
        frames = generation_frames()
    else:
        frames = prism_frames()

    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in frames.items():
        r = evaluate(df)
        (OUT / f"{name}.json").write_text(json.dumps(r, indent=1))
        print(f"{name:>16}: AUC {r['auc']:.3f} [{r['auc_ci95'][0]:.3f}, {r['auc_ci95'][1]:.3f}]  "
              f"acc {r['accuracy']:.3f} (majority {r['majority_baseline']:.3f}), n={r['n']}")
    if a.generations:
        r = transfer_auc()
        (OUT / "gen_region_transfer.json").write_text(json.dumps(r, indent=1))
        print(f"gen_region_transfer: AUC {r['auc']:.3f} (95% of fits in "
              f"[{r['auc_range95'][0]:.3f}, {r['auc_range95'][1]:.3f}]), {r['n_prompts']} prompts")


if __name__ == "__main__":
    main()
