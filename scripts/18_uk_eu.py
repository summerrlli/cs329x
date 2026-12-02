"""A culturally more distant contrast: UK vs continental Europe (by residence).

US vs UK are two close Anglophone countries, so their null says little about
distant groups. Continental Europe (residence in Europe, excluding the UK and
Ireland; 237 raters in 15 countries, mostly fluent non-native English speakers)
is the only distant group in PRISM with enough pairs for the same design.

Build mode, following 02_build_dpo_data.py:
- EU raters: 20% held out (heldout-EU), the rest split into two disjoint halves.
- UK side reuses 02's UK rater split (same held-out raters, heldout-UK); its two
  halves are downsampled to EU's training size as UKm-1 and UKm-2, so all four
  training sets have the same pair count and nothing existing is overwritten.

Analyze mode reads held-out margins (08 --regions UK EU) and reports, per style
feature, the UK-minus-EU difference in P(model prefers more X) for each rater
half, against the within-group differences (UKm-1 vs UKm-2, EU-1 vs EU-2).

Run: uv run python scripts/18_uk_eu.py
     bash scripts/run_uk_eu.sh
     uv run python scripts/18_uk_eu.py --analyze
Writes: data/processed/dpo/{EU-1,EU-2,UKm-1,UKm-2,heldout-EU}.jsonl, rater_splits_eu.csv
        results/uk_eu/{splits.csv,features.csv}
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from cs329x.style import STYLE_FEATURES


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


build = _load("build", "scripts/02_build_dpo_data.py")
probe = _load("probe", "scripts/14_feature_probe.py")

DPO = Path("data/processed/dpo")
OUT = Path("results/uk_eu")
TRAIN = ["UKm-1", "UKm-2", "EU-1", "EU-2"]
CONTRASTS = [("UKm-1", "EU-1"), ("UKm-2", "EU-2"), ("UKm-1", "UKm-2"), ("EU-1", "EU-2")]


def is_eu(loc: dict) -> bool:
    return loc["reside_region"] == "Europe" and loc["reside_country"] not in {"United Kingdom", "Ireland"}


def build_data() -> None:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    rng = np.random.default_rng(build.SEED)
    survey = load_dataset(build.REPO, "survey", split="train").to_pandas()
    utts = load_dataset(build.REPO, "utterances", split="train").to_pandas()

    users = rng.permutation(survey.loc[survey["location"].map(is_eu), "user_id"].to_numpy())
    n_held = round(len(users) * build.HELDOUT_FRAC)
    train = users[n_held:]
    half = len(train) // 2
    splits = pd.DataFrame([(u, "EU", "heldout-EU") for u in users[:n_held]]
                          + [(u, "EU", "EU-1") for u in train[:half]]
                          + [(u, "EU", "EU-2") for u in train[half:]], columns=["user_id", "region", "split"])

    pairs = build.build_pairs(utts).merge(splits, on="user_id")
    pairs = build.fit_to_length(pairs, AutoTokenizer.from_pretrained(build.MODEL))
    data = {name: df for name, df in pairs.groupby("split")}
    data["UKm-1"] = pd.read_json(DPO / "UK-1.jsonl", lines=True)
    data["UKm-2"] = pd.read_json(DPO / "UK-2.jsonl", lines=True)
    n_train = min(len(data[s]) for s in TRAIN)

    splits.to_csv(DPO / "rater_splits_eu.csv", index=False)
    rows = []
    for name in TRAIN + ["heldout-EU"]:
        df = data[name]
        n_avail = len(df)
        if name in TRAIN:
            df = df.sample(n=n_train, random_state=build.SEED)
        df.to_json(DPO / f"{name}.jsonl", orient="records", lines=True, force_ascii=False)
        rows.append({"split": name, "raters": df["user_id"].nunique(), "pairs_available": n_avail,
                     "pairs_written": len(df), "turn0_frac": round((df["turn"] == 0).mean(), 2)})
    OUT.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "splits.csv", index=False)
    print(summary.to_string(index=False))


def analyze() -> None:
    run = OUT / "rq3"
    held = pd.concat(pd.read_json(DPO / f"heldout-{r}.jsonl", lines=True) for r in ("UK", "EU")).reset_index(drop=True)
    m = pd.read_csv(run / "margins.csv.gz")
    assert len(m) == len(held) and (m["interaction_id"].to_numpy() == held["interaction_id"].to_numpy()).all()
    D = probe.feature_diff(held)
    users = m["user_id"].to_numpy()
    rows = []
    for f in STYLE_FEATURES:
        d = D[f].to_numpy()
        ok = d != 0
        if ok.sum() < 200:
            continue
        P = {s: probe.prefers_more(m[f"margin_{s}"].to_numpy(), d) for s in TRAIN}
        mean = lambda s, idx: P[s][idx][ok[idx]].mean()
        all_ = np.arange(len(d))
        row = {"feature": f, "pairs": int(ok.sum()), **{s: mean(s, all_) for s in TRAIN}}
        for a, b in CONTRASTS:
            stat = lambda idx, a=a, b=b: mean(a, idx) - mean(b, idx)
            row[f"{a}_minus_{b}"] = stat(all_)
            row[f"{a}_minus_{b}_lo"], row[f"{a}_minus_{b}_hi"] = probe.rater_boot(users, stat)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "features.csv", index=False)
    pd.set_option("display.width", 250)
    show = df[["feature"] + TRAIN].round(3)
    for a, b in CONTRASTS:
        c = f"{a}_minus_{b}"
        show[c] = df[c].round(3).astype(str) + " [" + df[f"{c}_lo"].round(3).astype(str) + ", " \
            + df[f"{c}_hi"].round(3).astype(str) + "]"
    print(show.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    analyze() if a.analyze else build_data()


if __name__ == "__main__":
    main()
