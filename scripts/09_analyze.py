"""Figures and tables from the pipeline outputs. Skips any part whose inputs are missing.

Colors: country is the hue (US blue, UK orange: slots 1-2 of the validated
default palette), the two rater halves are solid vs dashed, and the untuned
model is gray, so identity never rests on color alone. Every figure has a
table next to it in results/tables/.

Run: uv run python scripts/09_analyze.py
     uv run python scripts/09_analyze.py --results /path/to/fake/results   # testing
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from cs329x.style import STYLE_FEATURES

INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
US, UK, UNTUNED = "#2a78d6", "#eb6834", "#8a8984"
MODELS = ["US-1", "US-2", "UK-1", "UK-2"]
STYLE = {  # color, linestyle, marker
    "untuned": (UNTUNED, "-", "o"),
    "US-1": (US, "-", "o"), "US-2": (US, "--", "s"),
    "UK-1": (UK, "-", "o"), "UK-2": (UK, "--", "s"),
}
MIN_SEPARATION_AUC = 0.8  # layers below this have an unreliable direction scale

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 5,
})


def save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  wrote {path}")


def training(R: Path, F: Path, T: Path) -> None:
    logs = {m: R / "dpo_train" / f"{m}.json" for m in MODELS}
    logs = {m: p for m, p in logs.items() if p.exists()}
    if not logs:
        return print("training: no logs, skipping")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    rows = []
    for m, p in logs.items():
        h = pd.DataFrame([r for r in json.loads(p.read_text())["log_history"] if "loss" in r])
        c, ls, _ = STYLE[m]
        for ax, col in zip(axes, ["loss", "rewards/accuracies"]):
            ax.plot(h["step"], h[col].astype(float), color=c, ls=ls, label=m)
        rows.append({"model": m, "final_loss": float(h["loss"].iloc[-1]),
                     "final_reward_acc": float(h["rewards/accuracies"].iloc[-1])})
    axes[0].axhline(np.log(2), color=INK_2, lw=1, ls=":")
    axes[0].set(title="DPO loss", xlabel="optimizer step")
    axes[1].set(title="Reward accuracy (train batch)", xlabel="optimizer step")
    axes[1].legend(loc="lower right")
    save(fig, F / "training.png")
    pd.DataFrame(rows).round(3).to_markdown(T / "training.md", index=False)


def rq1(R: Path, F: Path, T: Path) -> None:
    D = R / "region_direction"
    if not (D / "per_layer.csv").exists():
        return print("rq1: no per_layer.csv, skipping")
    pl = pd.read_csv(D / "per_layer.csv")

    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(pl["layer"], pl["diffmean_test_auc"], color=INK, marker="o", label="direction AUC")
    ax.plot(pl["layer"], pl["probe_test_acc"], color=INK_2, ls="--", marker="s", label="probe accuracy")
    ax.axhline(0.5, color=INK_2, lw=1, ls=":")
    ax.axhline(MIN_SEPARATION_AUC, color=GRID, lw=1)
    ax.set(title="Stated US vs UK location, held-out places and requests",
           xlabel="layer (0 = embeddings)", ylabel="test score", ylim=(0.4, 1.02))
    ax.legend(loc="lower right")
    save(fig, F / "rq1_layers.png")

    good = pl.loc[pl["diffmean_test_auc"] >= MIN_SEPARATION_AUC, "layer"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.axhspan(-1, 1, color=GRID, alpha=0.35, lw=0)
    ax.axhline(0, color=INK_2, lw=1, ls=":")
    table = pl[["layer"]].assign(untuned=pl["untuned_default_position"])
    sub = pl[pl["layer"].isin(good)]
    ax.plot(sub["layer"], sub["untuned_default_position"], color=UNTUNED, marker="o", label="untuned")
    for m in MODELS:
        p = D / f"default_{m}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        table[m] = d["default_position"]
        d = d[d["layer"].isin(good)]
        c, ls, mk = STYLE[m]
        ax.plot(d["layer"], d["default_position"], color=c, ls=ls, marker=mk, label=m)
        ax.fill_between(d["layer"], d["default_position"] - d["sem"], d["default_position"] + d["sem"],
                        color=c, alpha=0.12, lw=0)
    ax.set(title="Where each model's default user sits on the US-UK direction",
           xlabel=f"layer (layers with direction AUC >= {MIN_SEPARATION_AUC})",
           ylabel="position (stated UK = -1, stated US = +1)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(loc="upper left", ncol=5, fontsize=9)
    save(fig, F / "rq1_default_positions.png")
    table.round(3).to_markdown(T / "rq1_default_positions.md", index=False)
    pl.round(3).to_markdown(T / "rq1_layers.md", index=False)


def rq3(R: Path, F: Path, T: Path, n_boot: int = 500) -> None:
    p = R / "rq3" / "margins.csv.gz"
    if not p.exists():
        return print("rq3: no margins, skipping")
    df = pd.read_csv(p)
    models = [m for m in MODELS if f"agree_{m}" in df]
    rng = np.random.default_rng(0)
    cols = [f"agree_{m}" for m in models]
    rows = []
    for country in ("US", "UK"):
        sub = df[df["region"] == country]
        by_rater = {u: g[cols] for u, g in sub.groupby("user_id")}
        raters = list(by_rater)
        boots = np.array([
            pd.concat([by_rater[raters[i]] for i in rng.integers(0, len(raters), len(raters))]).mean().to_numpy()
            for _ in range(n_boot)
        ])
        point = sub[cols].mean().to_numpy()
        for k, m in enumerate(models):
            rows.append({"model": m, "raters": country, "agreement": point[k],
                         "lo": np.percentile(boots[:, k], 2.5), "hi": np.percentile(boots[:, k], 97.5)})
    ag = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    offsets = dict(zip(models, np.linspace(-0.24, 0.24, len(models))))
    for m in models:
        c, _, mk = STYLE[m]
        d = ag[ag["model"] == m]
        x = np.array([0, 1]) + offsets[m]
        ax.errorbar(x, d["agreement"], yerr=[d["agreement"] - d["lo"], d["hi"] - d["agreement"]],
                    fmt=mk, color=c, mfc=c if m.endswith("1") else SURFACE, mew=2, capsize=0,
                    elinewidth=2, label=m)
    ax.axhline(0.5, color=INK_2, lw=1, ls=":")
    ax.set_xticks([0, 1], ["US raters", "UK raters"])
    ax.set(title="Agreement with held-out raters' choices", ylabel="share of pairs (95% CI)")
    ax.legend(ncol=4, loc="upper center", fontsize=9)
    save(fig, F / "rq3_agreement.png")
    ag.round(4).to_markdown(T / "rq3_agreement.md", index=False)

    s = R / "rq3" / "summary.json"
    if s.exists():
        inter = json.loads(s.read_text())["interaction"]
        labels = list(inter)
        fig, ax = plt.subplots(figsize=(6, 0.6 * len(labels) + 1.2))
        for i, lab in enumerate(labels):
            e, (lo, hi) = inter[lab]["estimate"], inter[lab]["ci95"]
            ax.errorbar(e, i, xerr=[[e - lo], [hi - e]], fmt="o", color=INK if "main" in lab else INK_2,
                        elinewidth=2, capsize=0)
        ax.axvline(0, color=INK_2, lw=1, ls=":")
        ax.set_yticks(range(len(labels)), [l.replace("_vs_", " vs ") for l in labels])
        ax.invert_yaxis()
        ax.set(title="Own-country advantage (interaction, 95% CI)",
               xlabel="(A agree_US - agree_UK) - (B agree_US - agree_UK)")
        save(fig, F / "rq3_interaction.png")
        pd.DataFrame([{"contrast": k, **v} for k, v in inter.items()]).to_markdown(
            T / "rq3_interaction.md", index=False)


def rq2(R: Path, T: Path, n_boot: int = 1000) -> None:
    G = R / "generations"
    base = G / "untuned.jsonl"
    if not base.exists():
        return print("rq2: no untuned generations, skipping")
    u = pd.read_json(base, lines=True).query("alpha == 0").set_index("prompt_id")
    feats = ["US", "UK", "imperial", "metric"] + STYLE_FEATURES
    rng = np.random.default_rng(0)
    rows = [{"model": "untuned", **u[feats].mean().round(3).to_dict()}]
    diffs = []
    for m in MODELS:
        p = G / f"{m}.jsonl"
        if not p.exists():
            continue
        g = pd.read_json(p, lines=True).set_index("prompt_id").loc[u.index]
        rows.append({"model": m, **g[feats].mean().round(3).to_dict()})
        d = (g[feats] - u[feats]).to_numpy(float)  # paired by prompt
        boots = np.array([d[rng.integers(0, len(d), len(d))].mean(0) for _ in range(n_boot)])
        for k, f in enumerate(feats):
            diffs.append({"model": m, "feature": f, "diff_vs_untuned": d[:, k].mean(),
                          "lo": np.percentile(boots[:, k], 2.5), "hi": np.percentile(boots[:, k], 97.5)})
    pd.DataFrame(rows).to_markdown(T / "rq2_means.md", index=False)
    if diffs:
        pd.DataFrame(diffs).round(4).to_markdown(T / "rq2_diffs_vs_untuned.md", index=False)
    print(f"  wrote {T / 'rq2_means.md'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    R = Path(a.results)
    F, T = R / "figures", R / "tables"
    F.mkdir(parents=True, exist_ok=True)
    T.mkdir(parents=True, exist_ok=True)
    training(R, F, T)
    rq1(R, F, T)
    rq3(R, F, T)
    rq2(R, T)


if __name__ == "__main__":
    main()
