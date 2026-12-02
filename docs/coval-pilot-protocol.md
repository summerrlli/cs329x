# CoVal US–UK personal-ranking feasibility pilot

This exploratory protocol was written after the overlap audit and before inspecting vote directions or running the predictive analysis. It uses the pinned CoVal files at revision `eec757bc2949be0be096283dba32e0f3330cecef`. The script verifies the two file hashes recorded in the coverage audit.

## Design and endpoint

- Use prompts with four fixed candidate answers and the personal-ranking task only. From each valid ranking, retain each strict pairwise vote. Tied pairs contribute no directional vote. Reject malformed rankings and duplicate prompt–rater assessments.
- Assign each rater to one of five folds within country by SHA-256 ordering of `329:<pseudonymous ID>`, then round robin. Fit on four folds and evaluate on the fifth. A candidate pair enters a fold only if both countries have at least one strict vote in fitting and test. Use identical test votes for the country-specific and pooled predictors. Items may appear across folds, so the target is generalization to new raters on shared items.
- Estimate each country's probability for the first candidate in alphabetical order from its fitting votes with a fixed Beta(0.5, 0.5) prior. The pooled predictor averages the two fitted probabilities with equal country weight. Neither the prior nor inclusion rules use held-out vote directions.
- Primary endpoint is pooled minus country-specific held-out log loss in nats. A positive value favors country-specific votes. Average over votes within a country and pair, then pairs within prompts, then prompts. Give the two countries and the five folds equal weight. Also report per-country effects, fold effects and Brier-score improvement.
- Repeat the analysis with the prompt with the most combined US and UK strict personal raters excluded. Choose it by rater counts only and break any tie lexically by prompt ID. Keep its identifier private.

## Uncertainty and decision

Use 2,000 paired rater-multiplier bootstrap draws (seed 32901). In each draw, give each rater a positive exponential weight, normalized to mean one within their country and fold. Use the same rater weight for all their pairs and refit the predictors in each draw with the original support held fixed. Report the 2.5th and 97.5th percentiles. This is exploratory uncertainty over raters on fixed observed prompts and splits. It does not assess generalization to new prompts or performance of a future DPO adapter.

The initial run stopped at a duplicate prompt–rater assessment before calculating any scores. The pre-score resolution was to drop every assessment in any repeated prompt–rater group, including repeats elsewhere in the task blocks. A count based solely on prompt and rater IDs identified 44 such groups in the two countries.

Advance to matched DPO only if both the full and leave-one-prompt-out primary estimates improve log loss by at least **0.01 nats per vote** and both paired intervals lie strictly above zero. The threshold is a pragmatic pilot decision rule, not a general minimum detectable effect or a claim of equivalence. Report all outcomes regardless of the decision. The audit, script and report publish aggregate results only.
