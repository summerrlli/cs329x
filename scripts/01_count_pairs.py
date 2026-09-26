"""Count PRISM preference pairs per rater country of residence (US vs UK).

Note: location.special_region tracks birth country (338 US / 292 UK raters),
not residence (386 / 340), so we split on location.reside_country.

A pair is (chosen, rejected) within one interaction: one user turn where the
rater scored 2+ candidate responses and picked one. Every non-chosen candidate
yields one pair with the chosen response.

Run: uv run python scripts/01_count_pairs.py
"""

import pandas as pd
from datasets import load_dataset

REPO = "HannahRoseKirk/prism-alignment"
COUNTRIES = {"United States": "US", "United Kingdom": "UK"}
REGIONS = list(COUNTRIES.values())


def main() -> None:
    survey = load_dataset(REPO, "survey", split="train").to_pandas()
    utts = load_dataset(REPO, "utterances", split="train").to_pandas()

    survey["region"] = survey["location"].map(
        lambda loc: COUNTRIES.get(loc["reside_country"])
    )
    survey["special_region"] = survey["location"].map(lambda loc: loc["special_region"])
    print("Residence split vs special_region:")
    print(pd.crosstab(survey["region"], survey["special_region"]).T.to_string(), "\n")

    raters = survey[survey["region"].isin(REGIONS)][
        ["user_id", "region", "included_in_US_REP", "included_in_UK_REP"]
    ]
    utts = utts.merge(raters, on="user_id")

    chosen = utts[utts["if_chosen"]][["interaction_id", "score"]].rename(
        columns={"score": "chosen_score"}
    )
    rejected = utts[~utts["if_chosen"]]
    pairs = rejected.merge(chosen, on="interaction_id")
    pairs["margin"] = pairs["chosen_score"] - pairs["score"]

    rows = []
    for region in REGIONS:
        p = pairs[pairs["region"] == region]
        rows.append(
            {
                "region": region,
                "raters": (raters["region"] == region).sum(),
                "raters_with_pairs": p["user_id"].nunique(),
                "conversations": p["conversation_id"].nunique(),
                "interactions": p["interaction_id"].nunique(),
                "pairs": len(p),
                "pairs_margin>0": (p["margin"] > 0).sum(),
                "pairs_margin>=10": (p["margin"] >= 10).sum(),
                "pairs_turn0": (p["turn"] == 0).sum(),
                "pairs_per_rater_median": p.groupby("user_id").size().median(),
            }
        )
    print("Preference pairs by region:")
    print(pd.DataFrame(rows).set_index("region").T.to_string(), "\n")

    # How the special_region split relates to PRISM's census-representative samples.
    print("Rater overlap with PRISM's representative samples:")
    print(
        raters.groupby("region")[["included_in_US_REP", "included_in_UK_REP"]]
        .sum()
        .to_string()
    )


if __name__ == "__main__":
    main()
