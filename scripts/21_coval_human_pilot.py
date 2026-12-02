"""Run the frozen rater-held-out CoVal personal-ranking pilot. Emits aggregate JSON."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np

COUNTRIES = ("United States", "United Kingdom")
CANDIDATES = tuple("ABCD")
PILOT_EFFECT = 0.01
FOLDS = 5
DRAWS = 2000


def jsonl(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def read_votes(annotators_path, comparisons_path):
    raters = [(a["annotator_id"], a["demographics"]["country_of_residence"])
              for a in jsonl(annotators_path)]
    if len({rater for rater, _ in raters}) != len(raters):
        raise ValueError("Duplicate CoVal annotator")
    assignment = {}
    strata = []
    for country_index, country in enumerate(COUNTRIES):
        ids = sorted((r for r, c in raters if c == country),
                     key=lambda r: (sha256(f"329:{r}".encode()).digest(), r))
        for i, rater in enumerate(ids):
            fold = i % FOLDS
            assignment[rater] = (len(strata), country_index, fold)
            strata.append(country_index * FOLDS + fold)

    prompts = {}
    items = {}
    item_prompt = []
    data = []
    prompt_raters = defaultdict(set)
    repeated_assessments = 0
    for row in jsonl(comparisons_path):
        prompt_id = row["prompt_id"]
        if prompt_id in prompts:
            raise ValueError("Duplicate prompt ID")
        prompt_index = prompts.setdefault(prompt_id, len(prompts))
        if tuple(sorted(r["response_index"] for r in row["responses"])) != CANDIDATES:
            raise ValueError("Expected exactly four candidates")
        assessments = row["metadata"]["assessments"]
        counts = Counter(assessment["annotator_id"] for assessment in assessments)
        repeated_assessments += sum(count > 1 for rater, count in counts.items() if rater in assignment)
        for assessment in assessments:
            rater_id = assessment["annotator_id"]
            if rater_id not in assignment or counts[rater_id] > 1:
                continue
            ranks = assessment["ranking_blocks"]["personal"]
            if not ranks:
                continue
            if len(ranks) != 1:
                raise ValueError("Expected one personal ranking")
            ranking = re.sub(r"\s", "", ranks[0]["ranking"])
            if (not re.fullmatch(r"[A-D](?:[>=][A-D]){3}", ranking)
                    or sorted(re.findall("[A-D]", ranking)) != list(CANDIDATES)):
                raise ValueError("Invalid personal ranking")
            position = {c: i for i, group in enumerate(ranking.split(">")) for c in group.split("=")}
            rater, country, fold = assignment[rater_id]
            for a, b in combinations(CANDIDATES, 2):
                if position[a] == position[b]:
                    continue
                key = (prompt_index, a, b)
                if key not in items:
                    items[key] = len(items)
                    item_prompt.append(prompt_index)
                data.append((items[key] * 2 + country, rater, fold, int(position[a] < position[b])))
                prompt_raters[prompt_id].add(rater)
    anchor_id = min(prompt_raters, key=lambda p: (-len(prompt_raters[p]), p))
    return (np.asarray(data, dtype=np.int64), np.asarray(item_prompt), np.asarray(strata),
            prompts[anchor_id], len(prompt_raters[anchor_id]), repeated_assessments)


def balanced_pair_weights(pair_prompts, exclude_prompt=None):
    keep = pair_prompts != exclude_prompt if exclude_prompt is not None else np.ones(len(pair_prompts), dtype=bool)
    if not np.any(keep):
        raise ValueError("No eligible prompts remain")
    _, groups, counts = np.unique(pair_prompts[keep], return_inverse=True, return_counts=True)
    weights = np.zeros(len(pair_prompts))
    weights[keep] = 1 / (len(counts) * counts[groups])
    return weights


@dataclass
class Fold:
    train: np.ndarray
    test: np.ndarray
    pairs: np.ndarray
    pair_weights: np.ndarray

    @classmethod
    def build(cls, votes, fold_number, item_prompt, anchor_prompt):
        train, test = votes[votes[:, 2] != fold_number], votes[votes[:, 2] == fold_number]
        cells = 2 * len(item_prompt)
        common = (np.bincount(train[:, 0], minlength=cells) > 0) & (
            np.bincount(test[:, 0], minlength=cells) > 0
        )
        pairs = np.flatnonzero(common.reshape(-1, 2).all(axis=1))
        test = test[np.isin(test[:, 0] // 2, pairs)]
        pair_prompts = item_prompt[pairs]
        weights = np.stack([balanced_pair_weights(pair_prompts),
                            balanced_pair_weights(pair_prompts, anchor_prompt)])
        return cls(train, test, pairs, weights)

    def score(self, weights, cell_count):
        train_cell, train_rater, _, train_y = self.train.T
        mass = np.bincount(train_cell, weights=weights[train_rater], minlength=cell_count)
        wins = np.bincount(train_cell, weights=weights[train_rater] * train_y, minlength=cell_count)
        own = (wins + 0.5) / (mass + 1)
        pooled = own.reshape(-1, 2).mean(axis=1)

        test_cell, test_rater, _, test_y = self.test.T
        own_p, pooled_p = own[test_cell], pooled[test_cell // 2]
        own_correct = np.where(test_y, own_p, 1 - own_p)
        pooled_correct = np.where(test_y, pooled_p, 1 - pooled_p)
        own_loss, pooled_loss = -np.log(own_correct), -np.log(pooled_correct)
        comparison = [own_loss, pooled_loss, pooled_loss - own_loss,
                      (pooled_p - test_y) ** 2 - (own_p - test_y) ** 2]

        test_mass = np.bincount(test_cell, weights=weights[test_rater], minlength=cell_count)
        pair_cells = np.column_stack([self.pairs * 2, self.pairs * 2 + 1])
        pair_scores = np.stack([
            np.bincount(test_cell, weights=weights[test_rater] * v, minlength=cell_count)[pair_cells]
            / test_mass[pair_cells] for v in comparison
        ], axis=-1)
        return np.einsum("vp,pcm->vcm", self.pair_weights, pair_scores)


def uncertainty(folds, strata, cell_count):
    rng = np.random.default_rng(32901)
    size_by_stratum = np.bincount(strata, minlength=len(COUNTRIES) * FOLDS)
    if np.any(size_by_stratum == 0):
        raise ValueError("Each country needs a rater in every fold")
    results = []
    for _ in range(DRAWS):
        weights = rng.exponential(size=len(strata))
        sums = np.bincount(strata, weights=weights, minlength=len(size_by_stratum))
        weights *= (size_by_stratum / sums)[strata]
        score = np.mean([fold.score(weights, cell_count) for fold in folds], axis=0)
        results.append(score[:, :, 2:].mean(axis=1))
    return np.quantile(results, [0.025, 0.975], axis=0).transpose(1, 2, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotators", type=Path)
    parser.add_argument("comparisons", type=Path)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parent.parent
    audit = json.loads((repo / "results/coval/coverage.json").read_text())
    for path, key in ((args.annotators, "coval-annotators.jsonl"),
                      (args.comparisons, "coval-comparisons.jsonl")):
        if sha256(path.read_bytes()).hexdigest() != audit["sha256"][key]:
            raise ValueError(f"Unexpected release file: {key}")

    votes, item_prompt, strata, anchor, anchor_raters, repeated = read_votes(
        args.annotators, args.comparisons
    )
    folds = [Fold.build(votes, i, item_prompt, anchor) for i in range(FOLDS)]
    cell_count = 2 * len(item_prompt)
    scores = np.stack([fold.score(np.ones(len(strata)), cell_count) for fold in folds])
    intervals = uncertainty(folds, strata, cell_count)
    results = {}
    for i, label in enumerate(("all_matched", "exclude_most_rated_prompt")):
        fold_cover = []
        for j, fold in enumerate(folds, start=1):
            pairs = fold.pairs[fold.pair_weights[i] > 0]
            test = fold.test[np.isin(fold.test[:, 0] // 2, pairs)]
            fold_cover.append({
                "fold": j,
                "prompts": len(np.unique(item_prompt[pairs])),
                "pairs": len(pairs),
                "test_raters": {c: len(np.unique(test[test[:, 0] % 2 == ci, 1]))
                                for ci, c in enumerate(COUNTRIES)},
                "test_votes": int(len(test)),
                "log_loss_improvement": float(scores[j - 1, i, :, 2].mean()),
            })
        means = scores[:, i].mean(axis=0)
        metrics = ("own_log_loss", "pooled_log_loss", "log_loss_improvement", "brier_improvement")
        included = [fold.pairs[fold.pair_weights[i] > 0] for fold in folds]
        unique_pairs = np.unique(np.concatenate(included))
        results[label] = {
            "combined": dict(zip(metrics, means.mean(axis=0).tolist())),
            "by_country": {c: dict(zip(metrics, means[ci].tolist())) for ci, c in enumerate(COUNTRIES)},
            "paired_95_percent_interval_log_loss_improvement": intervals[i, 0].tolist(),
            "paired_95_percent_interval_brier_improvement": intervals[i, 1].tolist(),
            "distinct_pairs_across_folds": len(unique_pairs),
            "distinct_prompts_across_folds": len(np.unique(item_prompt[unique_pairs])),
            "folds": fold_cover,
        }

    gate = all(r["combined"]["log_loss_improvement"] >= PILOT_EFFECT and
               r["paired_95_percent_interval_log_loss_improvement"][0] > 0 for r in results.values())
    print(json.dumps({
        "endpoint": "personal",
        "bootstrap_draws": DRAWS,
        "most_rated_prompt_strict_raters": anchor_raters,
        "excluded_repeated_prompt_rater_groups": repeated,
        "minimum_improvement_nats": PILOT_EFFECT,
        "advance_to_matched_dpo": gate,
        "results": results,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
