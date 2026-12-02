"""RQ3 intervals that count trained adapters as units, not just held-out raters.

08's CI resamples held-out raters, so it treats each trained adapter as fixed. But
two adapters trained on different rater halves (or seeds) of the same group differ,
and with two adapters per group that training noise can matter as much as rater
sampling. Here:

- Each adapter m gets g_m = agree_A - agree_B (agreement with held-out group-A raters
  minus group-B raters). The interaction is mean g over group-A rater halves minus
  mean g over group-B rater halves (adapters retrained on the same half with another
  seed are averaged into that half first).
- Training variance s2 is pooled across all runs from the spread of g between rater
  halves of the same group (one degree of freedom per two-half group).
- Total variance = s2 * (1/nA + 1/nB) + rater-bootstrap variance of the interaction,
  and the interval uses a t quantile on the pooled degrees of freedom. Differences of g
  between halves also contain a little held-out sampling noise, so this is conservative.

The positive-control doses (one injected adapter vs UK-1 and UK-2) use the same pooled s2.

Run: uv run python scripts/19_adapter_ci.py
Writes: results/adapter_ci/{adapters.csv,intervals.csv}
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUT = Path("results/adapter_ci")
N_BOOT = 2000

# name: (margin runs, (group A, group B), {group: [rater halves, each a list of adapters]})
RUNS = {
    "Gemma US vs UK": (["results/rq3"], ("US", "UK"),
                       {"US": [["US-1"], ["US-2"]], "UK": [["UK-1"], ["UK-2"]]}),
    "Qwen US vs UK": (["results/qwen/rq3", "results/qwen/rq3_seeds"], ("US", "UK"),
                      {"US": [["US-1", "US-1-s1"], ["US-2"]], "UK": [["UK-1", "UK-1-s1"], ["UK-2"]]}),
    "Gemma UK vs continental Europe": (["results/uk_eu/rq3"], ("UK", "EU"),
                                       {"UK": [["UKm-1"], ["UKm-2"]], "EU": [["EU-1"], ["EU-2"]]}),
}
CONTROLS = {f"Positive control, {d}% dose": ([f"results/positive_control/rq3_inj{d}"], ("US", "UK"),
                                              {"US": [[f"US-1-inj{d}"]], "UK": [["UK-1"], ["UK-2"]]})
            for d in (10, 25, 50)}


def load(runs: list[str]) -> pd.DataFrame:
    m = pd.read_csv(f"{runs[0]}/margins.csv.gz")
    for r in runs[1:]:
        extra = pd.read_csv(f"{r}/margins.csv.gz")
        assert (extra["interaction_id"].to_numpy() == m["interaction_id"].to_numpy()).all()
        m = m.join(extra[[c for c in extra if c.startswith("agree_") and c not in m]])
    return m


def rater_sums(m: pd.DataFrame, adapters: list[str]) -> dict:
    """Per held-out rater: pair count and summed agreement per adapter, by rater group."""
    g = m.groupby(["region", "user_id"])
    n = g.size()
    s = g[[f"agree_{a}" for a in adapters]].sum()
    return {r: (n.loc[r].to_numpy(), s.loc[r].to_numpy()) for r in n.index.unique("region")}


def interaction_fn(halves: dict, groups: tuple, adapters: list[str]):
    idx = {a: i for i, a in enumerate(adapters)}
    A, B = groups

    def stat(agree_A: np.ndarray, agree_B: np.ndarray) -> float:
        g = agree_A - agree_B  # per adapter
        mean_g = lambda grp: np.mean([np.mean([g[idx[a]] for a in half]) for half in halves[grp]])
        return mean_g(A) - mean_g(B)

    return stat


def analyze(name: str, runs: list[str], groups: tuple, halves: dict, rng) -> tuple[dict, list[dict]]:
    adapters = [a for grp in groups for half in halves[grp] for a in half]
    m = load(runs)
    sums = rater_sums(m, adapters)
    A, B = groups
    agree = lambda r, w=None: (sums[r][1] * (1 if w is None else w[:, None])).sum(0) / (
        sums[r][0] * (1 if w is None else w)).sum()
    stat = interaction_fn(halves, groups, adapters)
    est = stat(agree(A), agree(B))
    boot = []
    for _ in range(N_BOOT):
        w = {r: np.bincount(rng.integers(0, len(sums[r][0]), len(sums[r][0])), minlength=len(sums[r][0]))
             for r in groups}
        boot.append(stat(agree(A, w[A]), agree(B, w[B])))
    gA, gB = agree(A), agree(B)
    rows = [{"run": name, "group": grp, "half": h, "adapter": a, "g": gA[adapters.index(a)] - gB[adapters.index(a)]}
            for grp in groups for h, half in enumerate(halves[grp], 1) for a in half]
    res = {"run": name, "estimate": est, "boot_var": float(np.var(boot)),
           "rater_ci_lo": float(np.percentile(boot, 2.5)), "rater_ci_hi": float(np.percentile(boot, 97.5)),
           "n_halves_A": len(halves[A]), "n_halves_B": len(halves[B])}
    return res, rows


def main() -> None:
    rng = np.random.default_rng(0)
    results, rows = [], []
    for name, (runs, groups, halves) in (RUNS | CONTROLS).items():
        res, r = analyze(name, runs, groups, halves, rng)
        results.append(res)
        rows += r
    adapters = pd.DataFrame(rows)

    # Pooled training variance of g across rater halves of the same group (main runs only).
    half_g = adapters[adapters["run"].isin(RUNS)].groupby(["run", "group", "half"])["g"].mean().reset_index()
    by_group = half_g.groupby(["run", "group"])["g"]
    ss, df = float((by_group.var(ddof=1) * (by_group.count() - 1)).sum()), int((by_group.count() - 1).sum())
    s2 = ss / df
    t = stats.t.ppf(0.975, df)
    print(f"training SD of g between rater halves: {np.sqrt(s2):.4f} (pooled over {df} df)")

    df_res = pd.DataFrame(results).set_index("run").loc[list(RUNS) + list(CONTROLS)].reset_index()
    df_res["train_var"] = s2 * (1 / df_res["n_halves_A"] + 1 / df_res["n_halves_B"])
    se = np.sqrt(df_res["train_var"] + df_res["boot_var"])
    df_res["se"] = se
    df_res["ci_lo"], df_res["ci_hi"] = df_res["estimate"] - t * se, df_res["estimate"] + t * se
    df_res["share_of_var_from_training"] = df_res["train_var"] / se**2
    df_res["t_df"] = df

    OUT.mkdir(parents=True, exist_ok=True)
    adapters.to_csv(OUT / "adapters.csv", index=False)
    df_res.to_csv(OUT / "intervals.csv", index=False)
    pd.set_option("display.width", 250)
    print(adapters.round(4).to_string(index=False))
    print(df_res[["run", "estimate", "rater_ci_lo", "rater_ci_hi", "ci_lo", "ci_hi",
                  "share_of_var_from_training"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
