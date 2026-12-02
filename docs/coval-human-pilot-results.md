# CoVal held-out-rater pilot

On shared answer pairs from CoVal, pooling U.S. and U.K. personal rankings predicted held-out raters better than fitting separate probabilities for each country. The pooled predictor had lower log loss in all five folds and for both countries on average. Removing the most-rated prompt gave the same result. The pilot missed the threshold set in the [protocol](coval-pilot-protocol.md), so the matched DPO run did not start.

| Test set | Prompts | Answer pairs | Country-specific log loss | Pooled log loss | Gain from using country, with 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| All eligible matches | 69 | 331 | 0.5199 | 0.4821 | −0.0377 [−0.0625, −0.0357] |
| Excluding the most-rated prompt | 68 | 325 | 0.5118 | 0.4720 | −0.0398 [−0.0657, −0.0376] |

Losses are in nats per vote. The gain is pooled loss minus country-specific loss, so positive values favor country-specific prediction. Prompt and pair counts are distinct across folds. The minimum to advance was +0.01 nats per vote in both analyses, with both interval lower bounds above zero.

The [coverage audit](../results/coval/coverage.json) also checked a stricter support condition. This pilot allowed a minimum of one strict vote per country in both fitting and test, which made more pairs eligible at the cost of noisier country estimates. Outside the most-rated prompt, each held-out fold had 4–8 U.K. raters and 6–13 U.S. raters contributing to eligible pairs. Each country-and-item estimate can therefore be sparse. The bootstrap intervals describe rater sensitivity on the observed pairs and splits. The design provides evidence about prediction on this item bank with these predictors. It leaves open whether more ratings, different prompts, or stronger partial pooling would reveal reproducible U.S.–U.K. differences.

## Reproduce

Use the [pinned CoVal release](https://huggingface.co/datasets/openai/coval/tree/eec757bc2949be0be096283dba32e0f3330cecef), Python and NumPy. The script checks both input hashes against the audit and emits [aggregate results](../results/coval/human-pilot.json), including per-country and fold diagnostics.

```sh
uv run --no-project --with numpy python scripts/21_coval_human_pilot.py \
  data/raw/coval/annotators.jsonl data/raw/coval/comparisons.jsonl
```
