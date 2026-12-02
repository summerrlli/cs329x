"""Diagnostic: which rater splits differ in *how they judge*, not just what they ask?

For each binary split of PRISM raters, predict the rater's group from the
TF-IDF difference (chosen - rejected) with rater-grouped CV. AUC near 0.5
means the two groups' judgments look the same in text, so group-specific DPO
models can only differ through their prompts. The prompt-only AUC is shown
for reference (what the groups ask about).

Run: uv run python scripts/diag_judgment_signal.py
Writes: results/diag_judgment_signal.csv
"""

import importlib.util

import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

REPO = "HannahRoseKirk/prism-alignment"

_spec = importlib.util.spec_from_file_location("build", "scripts/02_build_dpo_data.py")
build = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build)

DEGREE = {"University Bachelors Degree", "Graduate / Professional degree"}
NO_DEGREE = {"Completed Secondary School", "Vocational", "Some University but no degree",
             "Some Secondary", "Completed Primary School", "Some Primary"}
NON_ANGLO = {"Europe", "Latin America and the Caribbean", "Africa", "Asia", "Middle East"}

SPLITS = {  # name: (group-A test, group-B test) on the survey row
    "country: US vs UK (residence)": (
        lambda r: r["location"]["reside_country"] == "United States",
        lambda r: r["location"]["reside_country"] == "United Kingdom"),
    "age: 18-34 vs 45+": (
        lambda r: r["age"] in {"18-24 years old", "25-34 years old"},
        lambda r: r["age"] in {"45-54 years old", "55-64 years old", "65+ years old"}),
    "gender: male vs female": (lambda r: r["gender"] == "Male", lambda r: r["gender"] == "Female"),
    "religion: Christian vs none": (
        lambda r: r["religion"]["simplified"] == "Christian",
        lambda r: r["religion"]["simplified"] == "No Affiliation"),
    "English: native vs not": (
        lambda r: r["english_proficiency"] == "Native speaker",
        lambda r: r["english_proficiency"] in {"Fluent", "Advanced", "Intermediate", "Basic"}),
    "education: degree vs none": (
        lambda r: r["education"] in DEGREE, lambda r: r["education"] in NO_DEGREE),
    "region: US+UK vs non-Anglo": (
        lambda r: r["location"]["special_region"] in {"US", "UK"},
        lambda r: r["location"]["special_region"] in NON_ANGLO),
    "region: UK vs continental Europe (residence)": (
        lambda r: r["location"]["reside_country"] == "United Kingdom",
        lambda r: r["location"]["reside_region"] == "Europe"
        and r["location"]["reside_country"] not in {"United Kingdom", "Ireland"}),
}


def grouped_auc(texts_a, texts_b, y, groups, fit_texts) -> float:
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5, shuffle=True, random_state=0).split(y, y, groups):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, sublinear_tf=True).fit(fit_texts(tr))
        X = vec.transform(texts_a) - vec.transform(texts_b) if texts_b is not None else vec.transform(texts_a)
        clf = LogisticRegression(C=0.5, max_iter=3000).fit(X[tr], y[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, p)


def main() -> None:
    survey = load_dataset(REPO, "survey", split="train").to_pandas()
    utts = load_dataset(REPO, "utterances", split="train").to_pandas()
    pairs = build.build_pairs(utts)
    cho = pairs["chosen"].map(lambda m: m[0]["content"])
    rej = pairs["rejected"].map(lambda m: m[0]["content"])
    prm = pairs["prompt"].map(lambda m: m[-1]["content"])

    rows = []
    for name, (is_a, is_b) in SPLITS.items():
        a = set(survey.loc[survey.apply(is_a, axis=1), "user_id"])
        b = set(survey.loc[survey.apply(is_b, axis=1), "user_id"])
        m = pairs["user_id"].isin(a | b).to_numpy()
        y = pairs.loc[m, "user_id"].isin(a).astype(int).to_numpy()
        g = pairs.loc[m, "user_id"].to_numpy()
        c, r, pr = cho[m].reset_index(drop=True), rej[m].reset_index(drop=True), prm[m].reset_index(drop=True)
        judged = grouped_auc(c, r, y, g, lambda tr: pd.concat([c.iloc[tr], r.iloc[tr]]))
        asked = grouped_auc(pr, None, y, g, lambda tr: pr.iloc[tr])
        rows.append({"split": name, "raters_A": len(a), "raters_B": len(b), "pairs": int(m.sum()),
                     "auc_judgment": round(judged, 3), "auc_prompt": round(asked, 3)})
        print(rows[-1], flush=True)

    df = pd.DataFrame(rows).sort_values("auc_judgment", ascending=False)
    df.to_csv("results/diag_judgment_signal.csv", index=False)
    print("\n" + df.to_string(index=False))


if __name__ == "__main__":
    main()
