#!/bin/bash
# UK vs continental Europe on Gemma: train UKm-1, EU-1, UKm-2, EU-2 (data from 18_uk_eu.py),
# get held-out margins (08 --regions UK EU), and analyze. About 2.4 h of DPO per split plus
# 30 min of margins on an idle MPS machine. GPU steps run under gpu-run.
#
# Run from the repo root: bash scripts/run_uk_eu.sh

cd "$(dirname "$0")/.."
mkdir -p results/logs
export PYTHONUNBUFFERED=1

step() {  # step <log name> <command...>
  local name=$1; shift
  echo "[uk-eu] $name started $(date)"
  if "$@" > "results/logs/$name.log" 2>&1; then
    echo "[uk-eu] $name done $(date)"
  else
    echo "[uk-eu] $name FAILED (see results/logs/$name.log)"; exit 1
  fi
}

for s in UKm-1 EU-1 UKm-2 EU-2; do  # interleaved so a partial run has both groups
  step "04_train_$s" gpu-run uv run python scripts/04_train_dpo.py --splits "$s"
done
step 08_rq3_uk_eu gpu-run uv run python scripts/08_heldout_agreement.py --regions UK EU \
  --adapters UKm-1=checkpoints/dpo/UKm-1/final UKm-2=checkpoints/dpo/UKm-2/final \
    EU-1=checkpoints/dpo/EU-1/final EU-2=checkpoints/dpo/EU-2/final \
  --out results/uk_eu/rq3
step 18_analyze_uk_eu uv run python scripts/18_uk_eu.py --analyze
echo "[uk-eu] all done $(date)"
