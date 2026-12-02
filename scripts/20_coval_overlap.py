"""Count CoVal coverage for matched US/UK preference experiments.

Run from the repository root with `uv run --no-project python scripts/20_coval_overlap.py ANNOTATORS COMPARISONS`.
The output is aggregate JSON. Input files are public CoVal release files and remain local.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import random
import re
from statistics import median

COUNTRIES = ("United States", "United Kingdom")
CANDIDATES = tuple("ABCD")
PAIR_KEYS = tuple(combinations(CANDIDATES, 2))
ENDPOINTS = ("personal", "world")


def jsonl(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def strict_pairs(ranking):
    ranking = re.sub(r"\s", "", ranking)
    if not re.fullmatch(r"[A-D](?:[>=][A-D]){3}", ranking):
        raise ValueError("Unexpected ranking format")
    if sorted(re.findall("[A-D]", ranking)) != list(CANDIDATES):
        raise ValueError("Ranking does not include four distinct candidates")
    position = {c: i for i, group in enumerate(ranking.split(">")) for c in group.split("=")}
    return [pair for pair in PAIR_KEYS if position[pair[0]] != position[pair[1]]]


def coverage(annotations):
    matched = [ratings for ratings in annotations.values() if all(ratings[c] for c in COUNTRIES)]
    return {
        "matched": len(matched),
        "at_least_k_raters_per_country": {
            k: sum(all(len(ratings[c]) >= k for c in COUNTRIES) for ratings in matched)
            for k in (2, 3, 5)
        },
        "unique_raters": {
            c: len(set().union(*(ratings[c] for ratings in matched))) for c in COUNTRIES
        },
    }


def summarize_draws(values):
    return dict(min=min(values), median=median(values), max=max(values))


def split_coverage(annotations, raters_by_country, seed, draws):
    rng = random.Random(seed)
    matched = [(key, votes) for key, votes in sorted(annotations.items())
               if all(votes[c] for c in COUNTRIES)]
    prompts = sorted({key[0] for key in annotations})
    rater_only, new_prompt = defaultdict(list), defaultdict(list)
    stable_prompts = defaultdict(set)
    for _ in range(draws):
        held = {c: set(rng.sample(raters_by_country[c], round(0.2 * len(raters_by_country[c]))))
                for c in COUNTRIES}
        held_prompts = set(rng.sample(prompts, round(0.2 * len(prompts))))
        for threshold in (1, 2):
            stable = [key for key, votes in matched
                      if all(len(votes[c] & held[c]) >= threshold
                             and len(votes[c] - held[c]) >= threshold for c in COUNTRIES)]
            stable_prompts[threshold].update(key[0] for key in stable)
            unseen = [key for key, votes in matched if key[0] in held_prompts
                      and all(len(votes[c] & held[c]) >= threshold for c in COUNTRIES)]
            rater_only[threshold].append((len(stable), len({key[0] for key in stable})))
            new_prompt[threshold].append((len(unseen), len({key[0] for key in unseen})))

    def summaries(results):
        return {k: {
            "pairs": summarize_draws([p for p, _ in values]),
            "prompts": summarize_draws([p for _, p in values]),
        } for k, values in results.items()}

    return {
        "rater_only_holdout_matched_in_both_train_and_test": summaries(rater_only),
        "rater_and_prompt_holdout_matched_test": summaries(new_prompt),
        "distinct_rater_only_matched_prompts_across_draws": {
            k: len(prompts) for k, prompts in stable_prompts.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotators", type=Path, help="CoVal annotators.jsonl")
    parser.add_argument("comparisons", type=Path, help="CoVal comparisons.jsonl")
    parser.add_argument("--seed", type=int, default=329)
    parser.add_argument("--draws", type=int, default=30)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")

    countries = {a["annotator_id"]: a["demographics"]["country_of_residence"]
                 for a in jsonl(args.annotators)}
    raters_by_country = {c: sorted(r for r, country in countries.items() if country == c)
                        for c in COUNTRIES}
    all_prompt_votes = {e: defaultdict(lambda: defaultdict(set)) for e in ENDPOINTS}
    all_pair_votes = {e: defaultdict(lambda: defaultdict(set)) for e in ENDPOINTS}
    endpoint_coverage = {e: Counter() for e in ENDPOINTS}
    raw_coverage = Counter()
    release_ranking_counts = Counter()
    prompt_count = 0

    for row in jsonl(args.comparisons):
        prompt_count += 1
        prompt = row["prompt_id"]
        if tuple(sorted(r["response_index"] for r in row["responses"])) != CANDIDATES:
            raise ValueError("Expected four candidates per CoVal prompt")
        for assessment in row["metadata"]["assessments"]:
            rater = assessment["annotator_id"]
            for endpoint in ENDPOINTS:
                if assessment["ranking_blocks"][endpoint]:
                    release_ranking_counts[endpoint] += 1
            country = countries.get(rater)
            if country not in COUNTRIES:
                continue
            raw_coverage[country] += 1
            for endpoint in ENDPOINTS:
                votes = assessment["ranking_blocks"][endpoint]
                if not votes:
                    continue
                if len(votes) != 1:
                    raise ValueError(f"Multiple {endpoint} rankings for one assessment")
                endpoint_coverage[endpoint][country] += 1
                pairs = strict_pairs(votes[0]["ranking"])
                if pairs:
                    all_prompt_votes[endpoint][prompt][country].add(rater)
                    for left, right in pairs:
                        all_pair_votes[endpoint][(prompt, left, right)][country].add(rater)

    report = {
        "sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (args.annotators, args.comparisons)
        },
        "prompts_in_release": prompt_count,
        "raters_by_country": {c: len(raters_by_country[c]) for c in COUNTRIES},
        "assessment_rows_by_country": dict(raw_coverage),
        "nonempty_ranking_blocks_in_release": dict(release_ranking_counts),
        "coverage_draws": {"seed": args.seed, "draws": args.draws, "holdout_fraction": 0.2},
        "endpoints": {},
    }
    for endpoint in ENDPOINTS:
        report["endpoints"][endpoint] = {
            "assessment_rows_with_ranking": dict(endpoint_coverage[endpoint]),
            "prompts": coverage(all_prompt_votes[endpoint]),
            "strict_pairs": coverage(all_pair_votes[endpoint]),
            "split_coverage": split_coverage(
                all_pair_votes[endpoint], raters_by_country, args.seed, args.draws
            ),
        }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
