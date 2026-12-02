"""Second model family: do the Gemma findings replicate on Qwen2.5-1.5B-Instruct?

Same splits, DPO settings and held-out pairs as Gemma (04 --model qwen, 08 --model
qwen). Compares, side by side:
1. RQ3: the own-country agreement interaction (from each run's summary.json).
2. Feature probe (as in 14_feature_probe.py): per style feature, the US-minus-UK
   difference in P(model prefers more X), pairing adapters trained on the same
   rater half (US-1 vs UK-1, and US-2 vs UK-2 once trained). The Gemma finding to
   replicate is ends_with_question: UK adapters prefer question endings more.
   Within-country differences (US-1 vs US-2, UK-1 vs UK-2) are the noise reference
   when all four Qwen adapters exist.
3. Seed noise, if the seed-1 Qwen adapters exist (results/qwen/rq3_seeds): the same
   rater half retrained with a new seed (US-1 vs US-1-s1, UK-1 vs UK-1-s1), and the
   US/UK gap between the seed-1 adapters. The rater bootstrap ignores training noise,
   so these are the yardstick for whether a US/UK difference is real.

Run: uv run python scripts/17_second_model.py
Writes: results/qwen/{features.csv,rq3_compare.csv}
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cs329x.style import STYLE_FEATURES

_spec = importlib.util.spec_from_file_location("probe", "scripts/14_feature_probe.py")
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)

RUNS = {"gemma": [Path("results/rq3")], "qwen": [Path("results/qwen/rq3"), Path("results/qwen/rq3_seeds")]}
CONTRASTS = [("US-1", "UK-1"), ("US-2", "UK-2"), ("US-1-s1", "UK-1-s1"),
             ("US-1", "US-2"), ("UK-1", "UK-2"), ("US-1", "US-1-s1"), ("UK-1", "UK-1-s1")]
OUT = Path("results/qwen")


def features(model: str, runs: list[Path]) -> pd.DataFrame:
    m, held = probe.load_run(runs[0])
    for run in runs[1:]:
        if (run / "margins.csv.gz").exists():
            extra, _ = probe.load_run(run)
            assert (extra["interaction_id"].to_numpy() == m["interaction_id"].to_numpy()).all()
            m = m.join(extra[[c for c in extra if c.startswith("margin_") and c not in m]])
    D = probe.feature_diff(held)
    users = m["user_id"].to_numpy()
    have = [c.removeprefix("margin_") for c in m if c.startswith("margin_") and c != "margin"]
    contrasts = [(f"{a}_minus_{b}", a, b) for a, b in CONTRASTS if a in have and b in have]
    rows = []
    for f in STYLE_FEATURES:
        d = D[f].to_numpy()
        ok = d != 0
        if ok.sum() < 200:
            continue
        P = {s: probe.prefers_more(m[f"margin_{s}"].to_numpy(), d) for s in have}
        mean = lambda s, idx: P[s][idx][ok[idx]].mean()
        all_ = np.arange(len(d))
        row = {"model": model, "feature": f, "pairs": int(ok.sum()), **{s: mean(s, all_) for s in have}}
        for name, a, b in contrasts:
            stat = lambda idx, a=a, b=b: mean(a, idx) - mean(b, idx)
            row[name] = stat(all_)
            row[f"{name}_lo"], row[f"{name}_hi"] = probe.rater_boot(users, stat)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    feats = pd.concat([features(k, r) for k, r in RUNS.items() if (r[0] / "margins.csv.gz").exists()])
    feats.to_csv(OUT / "features.csv", index=False)
    rq3 = pd.DataFrame([{"model": k, "run": r.name, "contrast": c, "estimate": v["estimate"],
                         "lo": v["ci95"][0], "hi": v["ci95"][1]}
                        for k, runs in RUNS.items() for r in runs if (r / "summary.json").exists()
                        for c, v in json.loads((r / "summary.json").read_text())["interaction"].items()])
    rq3.to_csv(OUT / "rq3_compare.csv", index=False)

    pd.set_option("display.width", 250)
    print(f"RQ3 own-country interaction\n{rq3.round(4).to_string(index=False)}\n")
    cols = [f"{a}_minus_{b}" for a, b in CONTRASTS if f"{a}_minus_{b}" in feats]
    for c in cols:
        lo, hi = feats[f"{c}_lo"], feats[f"{c}_hi"]
        feats[c] = feats[c].round(3).astype(str) + " [" + lo.round(3).astype(str) + ", " + hi.round(3).astype(str) + "]"
    print(feats.pivot(index="feature", columns="model", values=cols).to_string())


if __name__ == "__main__":
    main()
