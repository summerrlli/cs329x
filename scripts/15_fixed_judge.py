"""Causal test for the US/UK question-ending gap: same judge, different prompts.

14_feature_probe.py found that UK adapters prefer question-ending replies more
than US adapters do, though US and UK raters don't differ on that feature. If
the gap comes from the prompts (and the candidate responses they elicit) rather
than from the raters' judgments, it should survive replacing every judgment
with one fixed, prompt-blind judge.

The judge is a logistic model on chosen-minus-rejected style features
(cs329x.style), fit on the pooled US and UK training pairs. It sees neither the
prompt nor the rater's country. US-1 and UK-1 are relabeled by sampling each
pair's chosen side from the judge (seeded), giving US-1-fj and UK-1-fj with the
original prompts and responses but country-independent judgments.

Build mode writes the relabeled splits and the judge. Analyze mode (after
run_fixed_judge.sh) reads held-out margins and compares P(prefers more X) for
US-1-fj vs UK-1-fj with the original US-1 vs UK-1, per style feature.

Run: uv run python scripts/15_fixed_judge.py
     bash scripts/run_fixed_judge.sh
     uv run python scripts/15_fixed_judge.py --analyze
Writes: data/processed/dpo/{US-1,UK-1}-fj.jsonl
        results/fixed_judge/{judge.csv,relabel.csv,features.csv}
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from cs329x.style import STYLE_FEATURES

DPO = Path("data/processed/dpo")
OUT = Path("results/fixed_judge")
FEATURE = "ends_with_question"

_spec = importlib.util.spec_from_file_location("probe", "scripts/14_feature_probe.py")
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)

load = lambda name: pd.read_json(DPO / f"{name}.jsonl", lines=True)


def fit_judge(train: pd.DataFrame) -> tuple[LogisticRegression, pd.Series]:
    """Symmetric logistic judge: P(A preferred) = sigmoid(w . (f_A - f_B) / scale)."""
    D = probe.feature_diff(train)[STYLE_FEATURES]
    sd = D.std().replace(0, 1)
    X = (D / sd).to_numpy()
    # Each pair appears in both orders, so the judge has no position bias and needs no intercept.
    clf = LogisticRegression(fit_intercept=False, C=1.0, max_iter=2000)
    clf.fit(np.r_[X, -X], np.r_[np.ones(len(X)), np.zeros(len(X))])
    return clf, sd


def relabel(df: pd.DataFrame, clf, sd: pd.Series, rng: np.random.Generator) -> tuple[pd.DataFrame, np.ndarray]:
    X = (probe.feature_diff(df)[STYLE_FEATURES] / sd).to_numpy()
    keep = rng.random(len(df)) < clf.predict_proba(X)[:, 1]  # keep the rater's chosen side
    out = df.assign(
        chosen=[c if k else r for c, r, k in zip(df["chosen"], df["rejected"], keep)],
        rejected=[r if k else c for c, r, k in zip(df["chosen"], df["rejected"], keep)],
    )
    return out, keep


def pref_more(df: pd.DataFrame, f: str) -> float:
    d = probe.feature_diff(df)[f].to_numpy()
    return float((d[d != 0] > 0).mean())


def build(seed: int) -> None:
    splits = {s: load(s) for s in probe.REGION}
    clf, sd = fit_judge(pd.concat(splits.values(), ignore_index=True))
    held = pd.concat([load("heldout-US"), load("heldout-UK")], ignore_index=True)
    Xh = (probe.feature_diff(held)[STYLE_FEATURES] / sd).to_numpy()
    judge = pd.DataFrame({"feature": STYLE_FEATURES, "weight_per_sd": clf.coef_[0]})
    acc = float((clf.predict_proba(Xh)[:, 1] > 0.5).mean())
    print(f"judge agreement with held-out raters: {acc:.3f}\n{judge.round(3).to_string(index=False)}")

    OUT.mkdir(parents=True, exist_ok=True)
    judge.assign(heldout_agreement=acc).to_csv(OUT / "judge.csv", index=False)
    rows = []
    for i, s in enumerate(["US-1", "UK-1"]):
        new, keep = relabel(splits[s], clf, sd, np.random.default_rng(seed + i))
        new.to_json(DPO / f"{s}-fj.jsonl", orient="records", lines=True, force_ascii=False)
        rows.append({"split": s, "kept_rater_choice": keep.mean(),
                     f"raters_prefer_more_{FEATURE}": pref_more(splits[s], FEATURE),
                     f"judge_prefers_more_{FEATURE}": pref_more(new, FEATURE)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "relabel.csv", index=False)
    print("\n" + df.round(3).to_string(index=False))


def analyze() -> None:
    m, held = probe.load_run(OUT / "rq3")
    m0, held0 = probe.load_run(Path("results/rq3"))
    assert (m["interaction_id"].to_numpy() == m0["interaction_id"].to_numpy()).all()
    D = probe.feature_diff(held)
    users = m["user_id"].to_numpy()
    margins = {k: m[f"margin_{k}"].to_numpy() for k in ("US-1-fj", "UK-1-fj")}
    margins |= {k: m0[f"margin_{k}"].to_numpy() for k in probe.REGION}
    rows = []
    for f in STYLE_FEATURES:
        d = D[f].to_numpy()
        ok = d != 0
        if ok.sum() < 200:
            continue
        P = {k: probe.prefers_more(v, d) for k, v in margins.items()}
        mean = lambda k, s: P[k][s][ok[s]].mean()
        gap = lambda a, b: (lambda s: mean(a, s) - mean(b, s))
        all_ = np.arange(len(d))
        row = {"feature": f, "pairs": int(ok.sum()), **{k: mean(k, all_) for k in P}}
        for name, a, b in [("fj_US_minus_UK", "US-1-fj", "UK-1-fj"), ("orig_US1_minus_UK1", "US-1", "UK-1"),
                           ("orig_US2_minus_UK2", "US-2", "UK-2")]:
            row[name] = gap(a, b)(all_)
            row[f"{name}_lo"], row[f"{name}_hi"] = probe.rater_boot(users, gap(a, b))
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "features.csv", index=False)
    print(df.round(3).to_string(index=False))
    (OUT / "summary.json").write_text(json.dumps(df.set_index("feature").loc[FEATURE].to_dict(), indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    analyze() if a.analyze else build(a.seed)


if __name__ == "__main__":
    main()
