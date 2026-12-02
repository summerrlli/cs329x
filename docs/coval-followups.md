# CS329X CoVal follow-up — research briefing

## Reliability notes

- **Overall confidence: high** that CoVal supports an exact-text comparison and that personal-ranking support is sparse after splitting by rater. These counts come from the released files at revision `eec757bc2949be0be096283dba32e0f3330cecef`. The audit script records both file hashes. [1][2]
- **Weakest claim:** whether matching will reveal a reproducible US–UK preference difference. The audit counted coverage and excluded ties. It did not estimate the direction or size of a preference difference.
- **Possible bias:** CoVal recruits an English-reading online sample and uses value-sensitive, authored prompts. The resulting comparisons concern those raters and items. [1][3]
- **Open gap:** the precision achievable after accounting for both rater and prompt variation. This depends on the observed rating pattern and the smallest effect worth interpreting. [9]

## Bottom line

Start with a **human-only CoVal test on identical US–UK items**. Ask whether training raters from each country predict new raters from that same country better than a country-balanced pooled estimate. That establishes whether the proposed model experiment has a measurable target. The exact-text design is possible now, but the decision to train should depend on how much of the signal survives independent rater holdout and the removal of the most-rated prompt. Use personal rankings for the original question. The larger set of rankings about what is best for the world supports a distinct follow-up question. [1][3][7][9]

## Key findings

1. **CoVal fixes the comparison items.** A released prompt has four fixed candidate answers. An assessment links the ranking to a pseudonymous annotator whose reported country of residence is available in a separate file. The US and UK cohorts include 362 and 76 raters, respectively. Match by prompt and exact candidate pair. The four-way rankings yield up to six strict comparisons per assessment, with dependence among those comparisons. [1][3]
2. **Full-data overlap overstates replication after holdout.** The released comparison file has 4,901 nonempty personal ranking blocks and 18,384 world ranking blocks, despite the card listing 18,384 for both. The project's aggregate audit found 180 prompts and 1,005 strict answer pairs with personal judgments from both countries. Across 30 illustrative 20% rater holdouts, the median was 76 pairs across 17 prompts with at least one strict vote per country in both training and test. Requiring two distinct raters per country in both partitions left six pairs, all from a single prompt, in every split. The world task had 4,207 shared pairs before holdout and a median of 445 at the one-vote floor. These are coverage counts. [1][2]
3. **The distinctive model experiment changes only who supplied the labels.** CoVal already tests whether rubrics track preferences from a new rater pool. Community Alignment broadens multilingual preference collection and studies representative alignment. Causal DPO addresses confounding through adjustment in the objective. The proposed contribution is a fixed-text, equal-weight test of whether rater-group labels change own-group agreement for otherwise comparable DPO adapters. Country of residence remains observational. [3][11][13]

## Where the evidence disagrees

The dataset card's headline personal-ranking count and the released data differ. Use the nonempty ranking blocks from the pinned release for this design. The personal question best matches the original PRISM study, and the world question gives far more overlap. Their instructions differ, so any comparison between them needs two labeled endpoints. OpenAI describes a separate validation cohort with 297 newly recruited participants across 31 countries, but the public release listing does not show a separate validation file and US–UK coverage there remains unverified. [1][2][3]

## What all three perspectives agree on

Fix candidate text and item weights, split by rater before expanding rankings, and assess whether the human labels themselves carry a repeatable difference. Report participants and prompts alongside pair counts. Multiple pairs from the same prompt and votes from repeated raters affect precision. Treat transfer to new raters on fixed items and transfer to new prompts as different claims. [1][3][9][10]

## The non-obvious connection

PERMIT and RESTRICT used identical examples with opposite labels by construction. CoVal can hold the text fixed too, with real judgments supplying the label differences. The first question is therefore whether the human label differences repeat across independent people. If they do, a model experiment can ask whether DPO transfers that signal. If a few prompts dominate, another model or another optimization seed cannot supply independent evidence about human preferences on a broader set of items. [1][8][9]

## Recommended run order

1. **Run a coverage and human-prediction pilot before DPO.** Freeze rater folds, the exact-match policy, the tie rule, and the smallest improvement worth pursuing. Fit smoothed US, UK, and equally pooled vote probabilities on the fitting raters. Compare predictions of holdout votes on identical pairs using paired log loss or Brier score. Weight prompts equally, then pairs within prompt equally. Report both cohort-level results, rater-clustered uncertainty on the fixed bank, and a sensitivity that removes the most-rated prompt. Keep model selection and item filtering away from holdout vote directions. [1][3][7][9]
2. **Train matched DPO only if the human pilot resolves a useful signal.** Use US, UK, and equally pooled LoRA adapters with the same base, reference, pair weights, and training budget. Weight the two pair orientations by each cohort's empirical vote split. Use paired seeds and, where coverage permits, independent training-rater splits and a size-matched same-country control. Score all adapters against both held-out cohorts and report the four agreement cells, each own-adapter gain over pooled, and the original unhalved own-group interaction. Report rater uncertainty conditional on the trained fits and training variation across fits. Treat generalization to new prompts as exploratory unless coverage supports it. [8][9][10]
3. **If personal coverage is too thin, collect more ratings on one common bank.** Give both cohorts the identical prompt and answers, randomize display order, and recruit across both raters and prompts using precision simulations based on the observed rating pattern. If recruitment is out of scope, run a separately labeled societal-ranking analysis on CoVal. Community Alignment is a possible alternate-country replication, with no UK cohort in its release and exact text overlap to verify across languages. [1][5][9][11]

## Frontier question

On the same answer pairs, do country-specific human rankings predict new people better than pooled rankings, and does training on those labels carry that advantage through to the adapters? [1][7][8]

[1]: https://huggingface.co/datasets/openai/coval
[2]: https://huggingface.co/datasets/openai/coval/tree/eec757bc2949be0be096283dba32e0f3330cecef
[3]: https://openai.com/safety-alignment/coval/
[5]: https://huggingface.co/datasets/facebook/community-alignment-dataset
[7]: https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf
[8]: https://arxiv.org/abs/2305.18290
[9]: https://pubmed.ncbi.nlm.nih.gov/25111580/
[10]: https://arxiv.org/abs/0712.1111
[11]: https://openreview.net/pdf/030cd482122f67824bd5f1516adbd56833589e00.pdf
[13]: https://aclanthology.org/2026.findings-eacl.58/
