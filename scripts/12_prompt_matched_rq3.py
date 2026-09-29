"""Does the RQ3 region effect come from what raters ask or how they judge?

A prompt-propensity model, P(rater is US | prompt), is fit with TF-IDF on the
four DPO training splits and applied to the held-out prompts (never seen in
training). Using the per-pair margins from 08_heldout_agreement.py (no new
inference), this script:

1. Recomputes the RQ3 interaction with overlap weights (US pairs weighted by
   1 - e, UK pairs by e, where e is the propensity), so both countries are
   compared on the same mix of prompts.
2. Regresses the per-pair model gap d = mean(US-model agree) - mean(UK-model
   agree) on rater country and on the prompt's propensity logit. A judgment
   effect shows up as the rater-country coefficient; a prompt effect as the
   propensity coefficient. Same with the continuous margin gap.

CIs bootstrap held-out raters within country, as in 08.

Run: uv run python scripts/12_prompt_matched_rq3.py
     uv run python scripts/12_prompt_matched_rq3.py --rq3 results/positive_control/rq3_inj25
Writes: <rq3 dir>/prompt_matched.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

DPO = Path("data/processed/dpo")
TRAIN = ["US-1", "US-2", "UK-1", "UK-2"]


def last_prompt(msgs: list[dict]) -> str:
    return msgs[-1]["content"]


def fit_propensity(held: pd.DataFrame) -> tuple[np.ndarray, float]:
    train = pd.concat(pd.read_json(DPO / f"{s}.jsonl", lines=True).assign(y=int(s.startswith("US")))
                      for s in TRAIN)
    train = train.assign(text=train["prompt"].map(last_prompt)).drop_duplicates("text")
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True).fit(train["text"])
    clf = LogisticRegression(C=0.5, max_iter=3000).fit(vec.transform(train["text"]), train["y"])
    e = clf.predict_proba(vec.transform(held["prompt"].map(last_prompt)))[:, 1]
    return e, roc_auc_score(held["region"] == "US", e)


def weighted_interaction(df: pd.DataFrame, us: list[str], uk: list[str], col: str = "agree") -> float:
    w = np.where(df["region"] == "US", 1 - df["e"], df["e"])
    gap = df[[f"{col}_{m}" for m in us]].mean(axis=1) - df[[f"{col}_{m}" for m in uk]].mean(axis=1)
    is_us = (df["region"] == "US").to_numpy()
    return np.average(gap[is_us], weights=w[is_us]) - np.average(gap[~is_us], weights=w[~is_us])


def plain_interaction(df, us, uk, col="agree"):
    return weighted_interaction(df.assign(e=0.5), us, uk, col)


def decompose(df: pd.DataFrame, us: list[str], uk: list[str], col: str) -> dict[str, float]:
    """OLS of the per-pair US-minus-UK model gap on rater country and prompt propensity (standardized logit)."""
    gap = (df[[f"{col}_{m}" for m in us]].mean(axis=1) - df[[f"{col}_{m}" for m in uk]].mean(axis=1)).to_numpy()
    logit = np.log(df["e"] / (1 - df["e"]))
    X = np.column_stack([np.ones(len(df)), (df["region"] == "US").astype(float), (logit - logit.mean()) / logit.std()])
    b = np.linalg.lstsq(X, gap, rcond=None)[0]
    return {"rater_US": b[1], "prompt_propensity_sd": b[2]}


def bootstrap(df: pd.DataFrame, stat, n_boot: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    by_rater = {u: g for u, g in df.groupby("user_id")}
    raters = {c: df.loc[df["region"] == c, "user_id"].unique() for c in ("US", "UK")}
    return np.array([stat(pd.concat([by_rater[u] for c in ("US", "UK")
                                     for u in rng.choice(raters[c], len(raters[c]))]))
                     for _ in range(n_boot)])


def summarize(est, boots) -> dict:
    if isinstance(est, dict):
        return {k: summarize(v, np.array([b[k] for b in boots])) for k, v in est.items()}
    return {"estimate": float(est), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rq3", type=Path, default=Path("results/rq3"))
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()

    summary = json.loads((a.rq3 / "summary.json").read_text())
    heldout = summary.get("heldout", {"US": "heldout-US", "UK": "heldout-UK"})
    margins = pd.read_csv(a.rq3 / "margins.csv.gz")
    held = pd.concat(pd.read_json(DPO / f"{heldout[r]}.jsonl", lines=True) for r in ("US", "UK"))
    held = held.drop_duplicates("interaction_id")[["interaction_id", "prompt"]]
    df = margins.merge(held, on="interaction_id", how="left", validate="many_to_one")
    assert df["prompt"].notna().all()

    df["e"], auc = fit_propensity(df)
    print(f"propensity AUC on held-out prompts: {auc:.3f}; e range {df['e'].min():.2f}-{df['e'].max():.2f}")

    models = [c.removeprefix("agree_") for c in df if c.startswith("agree_")]
    us = [m for m in models if m.startswith("US")]
    uk = [m for m in models if m.startswith("UK")]
    contrasts = {"US_vs_UK (main)": (us, uk)}
    if len(us) == 2:
        contrasts["US-1_vs_US-2 (control)"] = ([us[0]], [us[1]])
    if len(uk) == 2:
        contrasts["UK-1_vs_UK-2 (control)"] = ([uk[0]], [uk[1]])

    out = {"propensity_auc_heldout": auc, "contrasts": {}}
    for label, (ma, mb) in contrasts.items():
        stats = {
            "interaction_plain": lambda d: plain_interaction(d, ma, mb),
            "interaction_overlap_weighted": lambda d: weighted_interaction(d, ma, mb),
            "decompose_agree": lambda d: decompose(d, ma, mb, "agree"),
            "decompose_margin": lambda d: decompose(d, ma, mb, "margin"),
        }
        res = {}
        for name, f in stats.items():
            res[name] = summarize(f(df), list(bootstrap(df, f, a.n_boot)) if name.startswith("decompose")
                                  else bootstrap(df, f, a.n_boot))
        out["contrasts"][label] = res
        print(f"\n{label}")
        for name, r in res.items():
            items = r.items() if "estimate" not in r else [("", r)]
            for k, v in items:
                print(f"  {name:30s} {k:22s} {v['estimate']:+.4f}  [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")
    (a.rq3 / "prompt_matched.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
