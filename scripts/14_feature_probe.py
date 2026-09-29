"""Targeted judgment probes: which response features does each model's implicit reward prefer?

For a held-out pair where the two responses differ on a style feature, a model
"prefers more X" when its DPO margin (from 08_heldout_agreement.py) favors the
response with more X. This reads the judgment each model learned directly,
feature by feature, which is far more sensitive than overall agreement (RQ3).
No new inference: everything comes from saved margins.

1. Positive control: P(model prefers the clearly shorter response) for the
   region adapters and each injected US-1-inj* adapter (dose-response).
2. Region adapters: for every style feature, the US-minus-UK difference in
   P(prefers more X), against the within-country differences.
3. Raters: the same feature preference in the raw PRISM choices (training and
   held-out pairs), US vs UK. A model difference with no rater difference must
   come from something other than judgments on that feature, e.g. prompts.

4. For a feature where the region adapters differ (default ends_with_question),
   candidate channels: the model gap split by PRISM conversation type and turn,
   the raters' preference in the same splits, and whether the PRISM chatbots
   that use the feature are preferred more by one country.

CIs bootstrap held-out raters (1, 2) or raters (3).

Run: uv run python scripts/14_feature_probe.py
Writes: results/feature_probe/{shorter_dose,region_features,rater_features}.csv
        results/feature_probe/mechanism_{context,chatbots}.csv
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cs329x.style import STYLE_FEATURES, style_features

DPO = Path("data/processed/dpo")
OUT = Path("results/feature_probe")
REGION = ["US-1", "US-2", "UK-1", "UK-2"]
MIN_RATIO = 1.25  # "clearly shorter", as in 10_inject_control.py
N_BOOT = 1000


def load_run(run: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(margins, held-out pairs) in matching row order."""
    h = json.loads((run / "summary.json").read_text()).get("heldout", {"US": "heldout-US", "UK": "heldout-UK"})
    held = pd.concat(pd.read_json(DPO / f"{h[r]}.jsonl", lines=True) for r in ("US", "UK")).reset_index(drop=True)
    m = pd.read_csv(run / "margins.csv.gz")
    assert len(m) == len(held) and (m["interaction_id"].to_numpy() == held["interaction_id"].to_numpy()).all()
    return m, held


def feature_diff(pairs: pd.DataFrame) -> pd.DataFrame:
    """chosen minus rejected, per style feature."""
    fc = pd.DataFrame([style_features(x[0]["content"]) for x in pairs["chosen"]])
    fr = pd.DataFrame([style_features(x[0]["content"]) for x in pairs["rejected"]])
    return fc - fr


def rater_boot(users: np.ndarray, stat, n_boot: int = N_BOOT, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    uniq = np.unique(users)
    idx = {u: np.flatnonzero(users == u) for u in uniq}
    vals = [stat(np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))])) for _ in range(n_boot)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def prefers_more(margin: np.ndarray, d: np.ndarray) -> np.ndarray:
    """1 where the model's margin favors the response with more of the feature (d = chosen - rejected)."""
    return np.where(d > 0, margin > 0, margin < 0).astype(float)


def shorter_dose() -> pd.DataFrame:
    runs = [(Path("results/rq3"), REGION)] + [
        (p, [p.name.replace("rq3_", "US-1-")]) for p in sorted(Path("results/positive_control").glob("rq3_inj*"))
    ]
    rows = []
    for run, models in runs:
        m, held = load_run(run)
        wc = feature_diff(held)["n_words"].to_numpy()  # chosen - rejected words
        wcc = held["chosen"].map(lambda x: style_features(x[0]["content"])["n_words"]).to_numpy()
        wcr = wcc - wc
        lo, hi = np.minimum(wcc, wcr), np.maximum(wcc, wcr)
        eligible = (lo > 0) & (hi >= MIN_RATIO * lo)
        for mod in models:
            mg = m[f"margin_{mod}"].to_numpy()
            short = prefers_more(mg, -wc)  # more of "-words" = shorter
            keep = eligible & (mg != 0)
            users = m["user_id"].to_numpy()
            stat = lambda s: short[s][keep[s]].mean()
            rows.append({"model": mod, "pairs": int(keep.sum()), "p_prefers_shorter": short[keep].mean(),
                         **dict(zip(["lo", "hi"], rater_boot(users, stat)))})
    return pd.DataFrame(rows)


def region_features() -> pd.DataFrame:
    m, held = load_run(Path("results/rq3"))
    D = feature_diff(held)
    users = m["user_id"].to_numpy()
    rows = []
    for f in STYLE_FEATURES:
        d = D[f].to_numpy()
        ok = d != 0
        if ok.sum() < 200:
            continue
        P = {mod: prefers_more(m[f"margin_{mod}"].to_numpy(), d) for mod in REGION}
        mean = lambda mod, s: P[mod][s][ok[s]].mean()
        between = lambda s: (mean("US-1", s) + mean("US-2", s) - mean("UK-1", s) - mean("UK-2", s)) / 2
        all_ = np.arange(len(d))
        rows.append({
            "feature": f, "pairs": int(ok.sum()), **{mod: mean(mod, all_) for mod in REGION},
            "between": between(all_), **dict(zip(["lo", "hi"], rater_boot(users, between))),
            # /sqrt(2): same noise scale as a difference of two-model means
            "within_US": (mean("US-1", all_) - mean("US-2", all_)) / np.sqrt(2),
            "within_UK": (mean("UK-1", all_) - mean("UK-2", all_)) / np.sqrt(2),
        })
    return pd.DataFrame(rows)


def rater_features() -> pd.DataFrame:
    splits = REGION + ["heldout-US", "heldout-UK"]
    pairs = pd.concat(pd.read_json(DPO / f"{s}.jsonl", lines=True).assign(split=s) for s in splits).reset_index(drop=True)
    pairs["region"] = pairs["split"].str.extract(r"(US|UK)", expand=False)
    D = feature_diff(pairs)
    users = pairs["user_id"].to_numpy()
    is_us = (pairs["region"] == "US").to_numpy()
    rows = []
    for f in STYLE_FEATURES:
        d = D[f].to_numpy()
        ok = d != 0
        if ok.sum() < 200:
            continue
        pref = (d > 0).astype(float)
        stat = lambda s: pref[s][ok[s] & is_us[s]].mean() - pref[s][ok[s] & ~is_us[s]].mean()
        all_ = np.arange(len(d))
        rows.append({"feature": f, "pairs": int(ok.sum()), "US": pref[ok & is_us].mean(),
                     "UK": pref[ok & ~is_us].mean(), "US_minus_UK": stat(all_),
                     **dict(zip(["lo", "hi"], rater_boot(users, stat)))})
    return pd.DataFrame(rows)


def mechanism(feature: str = "ends_with_question") -> tuple[pd.DataFrame, pd.DataFrame]:
    from datasets import load_dataset

    utts = load_dataset("HannahRoseKirk/prism-alignment", "utterances", split="train").to_pandas()
    ctype = utts.drop_duplicates("conversation_id").set_index("conversation_id")["conversation_type"]

    m, held = load_run(Path("results/rq3"))
    d = feature_diff(held)[feature].to_numpy()
    ok = d != 0
    P = {mod: prefers_more(m[f"margin_{mod}"].to_numpy(), d) for mod in REGION}
    heldf = held.assign(ctype=held["conversation_id"].map(ctype), later_turn=held["turn"] > 0,
                        US_models=(P["US-1"] + P["US-2"]) / 2, UK_models=(P["UK-1"] + P["UK-2"]) / 2)[ok]
    train = pd.concat([pd.read_json(DPO / f"{s}.jsonl", lines=True).assign(region=s[:2]) for s in REGION],
                      ignore_index=True)
    dt = feature_diff(train)[feature].to_numpy()
    trainf = train.assign(ctype=train["conversation_id"].map(ctype), later_turn=train["turn"] > 0,
                          pref=(dt > 0).astype(float))[dt != 0]
    rows = []
    for col in ("ctype", "later_turn"):
        for level, g in heldf.groupby(col):
            t = trainf[trainf[col] == level]
            rows.append({"split_by": col, "level": level, "heldout_pairs": len(g),
                         "US_models": g["US_models"].mean(), "UK_models": g["UK_models"].mean(),
                         "model_gap": g["US_models"].mean() - g["UK_models"].mean(),
                         "train_raters_US": t.loc[t["region"] == "US", "pref"].mean(),
                         "train_raters_UK": t.loc[t["region"] == "UK", "pref"].mean(),
                         "train_pairs": len(t)})
    context = pd.DataFrame(rows)

    side = lambda col, win: pd.DataFrame({"region": train["region"], "model": train[f"{col}_model"],
                                          "has": train[col].map(lambda x: style_features(x[0]["content"])[feature]),
                                          "win": win})
    long = pd.concat([side("chosen", 1), side("rejected", 0)])
    wins = long.groupby(["model", "region"])["win"].agg(["mean", "size"]).unstack()
    bots = pd.DataFrame({"feature_rate": long.groupby("model")["has"].mean(),
                         "win_US": wins[("mean", "US")], "win_UK": wins[("mean", "UK")],
                         "n": wins[("size", "US")] + wins[("size", "UK")]})
    bots = bots[bots["n"] >= 200].assign(UK_minus_US_win=lambda b: b["win_UK"] - b["win_US"])
    return context, bots.sort_values("feature_rate", ascending=False)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in [("shorter_dose", shorter_dose), ("region_features", region_features),
                     ("rater_features", rater_features)]:
        df = fn()
        df.to_csv(OUT / f"{name}.csv", index=False)
        print(f"\n{name}\n{df.round(3).to_string(index=False)}", flush=True)
    context, bots = mechanism()
    context.to_csv(OUT / "mechanism_context.csv", index=False)
    bots.to_csv(OUT / "mechanism_chatbots.csv")
    rho = bots["feature_rate"].corr(bots["UK_minus_US_win"], method="spearman")
    print(f"\nmechanism: context\n{context.round(3).to_string(index=False)}")
    print(f"\nmechanism: chatbots (Spearman feature rate vs UK-US win diff = {rho:.2f})\n{bots.round(3).to_string()}")


if __name__ == "__main__":
    main()
