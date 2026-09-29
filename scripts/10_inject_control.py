"""Positive control: inject a known judgment difference into the US raters.

The main results are null (RQ3 finds no own-country advantage). To tell "no
effect" from "the pipeline can't see one", we make a synthetic group whose
judgments provably differ: in US pairs whose responses differ clearly in
length, the rater's choice is overridden to "prefer the shorter response"
with probability p. The same rule is applied to the US held-out raters, so
RQ3 run on US-1-inj{p} against the untouched UK-1/UK-2 measures how large an
injected judgment difference has to be before the pipeline detects it.

Also reports the judgment-diagnostic AUC (diag_judgment_signal.py) for the
injected US-1 vs UK-1, which calibrates the 0.50-0.51 AUCs of the real splits.

Run: uv run python scripts/10_inject_control.py
     uv run python scripts/10_inject_control.py --doses 10 25 50
Writes: data/processed/dpo/{US-1,heldout-US}-inj{pct}.jsonl
        results/positive_control/injection.csv
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from cs329x.style import style_features

DPO = Path("data/processed/dpo")
OUT = Path("results/positive_control")
MIN_RATIO = 1.25  # longer response must have at least this many times the words

_spec = importlib.util.spec_from_file_location("diag", "scripts/diag_judgment_signal.py")
diag = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(diag)


def words(msgs: list[dict]) -> int:
    return style_features(msgs[0]["content"])["n_words"]


def length_info(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(eligible, chosen_is_shorter) per pair."""
    wc, wr = df["chosen"].map(words).to_numpy(), df["rejected"].map(words).to_numpy()
    lo, hi = np.minimum(wc, wr), np.maximum(wc, wr)
    eligible = (lo > 0) & (hi >= MIN_RATIO * lo)
    return eligible, wc < wr


def inject(df: pd.DataFrame, p: float, rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    """Swap chosen/rejected with prob p where the rater chose the clearly longer response."""
    eligible, shorter = length_info(df)
    flip = eligible & ~shorter & (rng.random(len(df)) < p)
    out = df.assign(
        chosen=[r if f else c for c, r, f in zip(df["chosen"], df["rejected"], flip)],
        rejected=[c if f else r for c, r, f in zip(df["chosen"], df["rejected"], flip)],
    )
    stats = {
        "eligible_frac": eligible.mean(),
        "p_shorter_before": shorter[eligible].mean(),
        "p_shorter_after": (shorter | flip)[eligible].mean(),
        "flipped_frac": flip.mean(),
    }
    return out, stats


def judgment_auc(a: pd.DataFrame, b: pd.DataFrame) -> float:
    df = pd.concat([a.assign(y=1), b.assign(y=0)]).reset_index(drop=True)
    c = df["chosen"].map(lambda m: m[0]["content"])
    r = df["rejected"].map(lambda m: m[0]["content"])
    return diag.grouped_auc(c, r, df["y"].to_numpy(), df["user_id"].to_numpy(),
                            lambda tr: pd.concat([c.iloc[tr], r.iloc[tr]]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--doses", nargs="+", type=int, default=[10, 25, 50], help="percent")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    load = lambda name: pd.read_json(DPO / f"{name}.jsonl", lines=True)
    us1, held_us, uk1 = load("US-1"), load("heldout-US"), load("UK-1")

    el, sh = length_info(uk1)
    rows = [{"dose": "UK-1 (reference)", "split": "UK-1", "eligible_frac": el.mean(),
             "p_shorter_before": sh[el].mean(), "p_shorter_after": sh[el].mean(),
             "flipped_frac": 0.0, "judgment_auc_vs_UK-1": np.nan}]
    rows.append({"dose": 0, "split": "US-1", **inject(us1, 0.0, np.random.default_rng(0))[1],
                 "judgment_auc_vs_UK-1": judgment_auc(us1, uk1)})
    print(rows[-1], flush=True)

    for pct in a.doses:
        rng = np.random.default_rng(a.seed + pct)
        train, st = inject(us1, pct / 100, rng)
        held, st_h = inject(held_us, pct / 100, rng)
        train.to_json(DPO / f"US-1-inj{pct}.jsonl", orient="records", lines=True, force_ascii=False)
        held.to_json(DPO / f"heldout-US-inj{pct}.jsonl", orient="records", lines=True, force_ascii=False)
        rows.append({"dose": pct, "split": "US-1", **st, "judgment_auc_vs_UK-1": judgment_auc(train, uk1)})
        rows.append({"dose": pct, "split": "heldout-US", **st_h, "judgment_auc_vs_UK-1": np.nan})
        print(rows[-2], flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "injection.csv", index=False)
    print("\n" + df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
