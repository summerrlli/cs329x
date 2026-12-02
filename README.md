# CS329X: Whose Preferences Did the Model Learn?

This project tests whether preference-tuned language models agree more often with held-out raters from the group whose feedback they trained on. The PRISM comparisons did not establish a clear own-group advantage. A planted shorter-answer preference and an authored PERMIT/RESTRICT experiment tested what the setup could detect when the desired rule was known.

- [Final report](reports/final/CS329X-final-report.pdf) and [LaTeX source](reports/final/paper/manuscript.tex)
- [Final presentation](slides/CS329X-final-presentation.pdf)
- [Main interval and length-control tables](results/final)
- [STORM briefing on the CoVal follow-up](docs/coval-followups.md)
- [CoVal matched-coverage audit](results/coval/coverage.json)
- [CoVal held-out-rater pilot results](docs/coval-human-pilot-results.md) and [protocol](docs/coval-pilot-protocol.md)

## Reproduce the CoVal coverage audit

Download `annotators.jsonl` and `comparisons.jsonl` from the [pinned public CoVal release](https://huggingface.co/datasets/openai/coval/tree/eec757bc2949be0be096283dba32e0f3330cecef). Store them under the ignored `data/raw/coval` directory. From the repository root, run:

```sh
uv run --no-project python scripts/20_coval_overlap.py \
  data/raw/coval/annotators.jsonl data/raw/coval/comparisons.jsonl
```

The audit emits aggregate counts, SHA-256 input hashes, and rater-holdout coverage. It does not train models or estimate a US–UK preference effect.
