"""Are preferences individual rather than demographic?

For each style feature, a pair "prefers more X" when the chosen response has
more of X than the rejected one (ties skipped). Each rater gets a preference
rate per feature. Two questions:

1. Are raters consistent? Raters have ~25 pairs each, so observed rates are
   mostly binomial noise. The true between-rater variance is estimated by
   method of moments (observed variance minus mean p(1-p)/n), and
   reliable_frac = true / observed. As a check, split each rater's
   conversations into two random halves and correlate the rates across
   halves (split-half reliability, Spearman-Brown corrected; only raters
   with MIN_PAIRS in each half, so it uses far fewer raters).
2. How much of that reliable between-rater variance do demographic groups
   explain? For each rater split in diag_judgment_signal.py: eta^2 of group
   on the per-rater rate, and eta^2 / reliable_frac, the share of *reliable*
   variance that is between groups.

Also correlates raters' stated priorities (PRISM survey stated_prefs, 0-100)
with their revealed style preferences.

Run: uv run python scripts/11_rater_consistency.py
Writes: results/rater_consistency/{reliability,group_share,stated_vs_revealed}.csv
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset
from scipy.stats import spearmanr

from cs329x.style import STYLE_FEATURES, style_features

REPO = "HannahRoseKirk/prism-alignment"
OUT = Path("results/rater_consistency")
MIN_PAIRS = 5        # non-tied pairs per rater
MIN_PAIRS_HALF = 10  # per half, for split-half reliability
N_SPLITS = 20   # random half-splits averaged for reliability
STATED = ["values", "creativity", "fluency", "factuality", "diversity", "safety",
          "personalisation", "helpfulness"]

_spec = importlib.util.spec_from_file_location("diag", "scripts/diag_judgment_signal.py")
diag = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(diag)
build = diag.build


def pair_preferences(pairs: pd.DataFrame) -> pd.DataFrame:
    """Per pair and feature: 1 if chosen has more, 0 if less, NaN if tied."""
    fc = pd.DataFrame([style_features(m[0]["content"]) for m in pairs["chosen"]])
    fr = pd.DataFrame([style_features(m[0]["content"]) for m in pairs["rejected"]])
    d = (fc - fr)[STYLE_FEATURES]
    prefs = (d > 0).astype(float).where(d != 0)
    return pd.concat([pairs[["user_id", "conversation_id"]].reset_index(drop=True), prefs], axis=1)


def rater_rates(prefs: pd.DataFrame, feat: str, min_pairs: int = MIN_PAIRS, with_n: bool = False):
    g = prefs.dropna(subset=[feat]).groupby("user_id")[feat]
    n = g.size()
    keep = n >= min_pairs
    return (g.mean()[keep], n[keep]) if with_n else g.mean()[keep]


def true_variance(rates: pd.Series, n: pd.Series) -> tuple[float, float]:
    """(true between-rater variance, reliable fraction of observed variance)."""
    p = np.average(rates, weights=n)
    obs, noise = rates.var(), (p * (1 - p) / n).mean()
    true = max(obs - noise, 0.0)
    return true, true / obs


def split_half(prefs: pd.DataFrame, feat: str, rng: np.random.Generator) -> tuple[float, int]:
    convs = prefs["conversation_id"].unique()
    half = dict(zip(convs, rng.random(len(convs)) < 0.5))
    side = prefs["conversation_id"].map(half)
    a, b = rater_rates(prefs[side], feat, MIN_PAIRS_HALF), rater_rates(prefs[~side], feat, MIN_PAIRS_HALF)
    common = a.index.intersection(b.index)
    r = np.corrcoef(a[common], b[common])[0, 1] if len(common) >= 30 else np.nan
    return r, len(common)


def eta_squared(rates: pd.Series, in_a: pd.Series) -> float:
    grand = rates.mean()
    between = sum(len(g) * (g.mean() - grand) ** 2 for _, g in rates.groupby(in_a))
    return between / ((rates - grand) ** 2).sum()


def main() -> None:
    survey = load_dataset(REPO, "survey", split="train").to_pandas()
    utts = load_dataset(REPO, "utterances", split="train").to_pandas()
    prefs = pair_preferences(build.build_pairs(utts))
    rng = np.random.default_rng(0)

    rel_rows = []
    for feat in STYLE_FEATURES:
        rs = [split_half(prefs, feat, rng) for _ in range(N_SPLITS)]
        r = np.mean([x[0] for x in rs])
        rates, n = rater_rates(prefs, feat, with_n=True)
        if len(rates) < 30:
            continue
        true, frac = true_variance(rates, n)
        rel_rows.append({"feature": feat, "raters": len(rates), "mean_rate": rates.mean(),
                         "sd_observed": rates.std(), "sd_true": true ** 0.5, "reliable_frac": frac,
                         "raters_split_half": int(np.mean([x[1] for x in rs])),
                         "split_half_r": r, "reliability_sb": 2 * r / (1 + r)})
        print(rel_rows[-1], flush=True)
    rel = pd.DataFrame(rel_rows)

    group_rows = []
    for name, (is_a, is_b) in diag.SPLITS.items():
        a = set(survey.loc[survey.apply(is_a, axis=1), "user_id"])
        b = set(survey.loc[survey.apply(is_b, axis=1), "user_id"])
        for feat, reliability in zip(rel["feature"], rel["reliable_frac"]):
            rates = rater_rates(prefs, feat)
            rates = rates[rates.index.isin(a | b)]
            in_a = pd.Series(rates.index.isin(a), index=rates.index)
            eta2 = eta_squared(rates, in_a)
            group_rows.append({"split": name, "feature": feat, "n_A": int(in_a.sum()), "n_B": int((~in_a).sum()),
                               "mean_A": rates[in_a].mean(), "mean_B": rates[~in_a].mean(), "eta2": eta2,
                               "share_of_reliable": eta2 / reliability if reliability > 0 else np.nan})
    groups = pd.DataFrame(group_rows)

    stated = pd.DataFrame(survey["stated_prefs"].tolist(), index=survey["user_id"])[STATED]
    sv_rows = []
    for feat in rel["feature"]:
        rates = rater_rates(prefs, feat)
        s = stated.reindex(rates.index)
        for col in STATED:
            ok = s[col].notna()
            rho, p = spearmanr(s.loc[ok, col], rates[ok])
            sv_rows.append({"feature": feat, "stated": col, "spearman": rho, "p": p, "n": int(ok.sum())})
    sv = pd.DataFrame(sv_rows)

    OUT.mkdir(parents=True, exist_ok=True)
    rel.to_csv(OUT / "reliability.csv", index=False)
    groups.to_csv(OUT / "group_share.csv", index=False)
    sv.to_csv(OUT / "stated_vs_revealed.csv", index=False)

    print("\nSplit-half reliability of per-rater style preferences")
    print(rel.round(3).to_string(index=False))
    print("\nLargest group effects (eta^2 of group on per-rater rate)")
    print(groups.sort_values("eta2", ascending=False).head(12).round(4).to_string(index=False))
    print("\nStrongest stated-vs-revealed correlations")
    print(sv.reindex(sv["spearman"].abs().sort_values(ascending=False).index).head(10).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
