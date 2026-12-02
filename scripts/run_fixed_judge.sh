#!/bin/bash
# Causal test for the question-ending gap: train US-1-fj and UK-1-fj (same prompts as
# US-1/UK-1, judgments from one fixed prompt-blind judge), get held-out margins, analyze.
# About 3.2 h of DPO per split + 40 min of margins on an idle MPS machine.
# Needs data from scripts/15_fixed_judge.py. GPU steps run under gpu-run, the machine-wide lock.
#
# Run from the repo root: bash scripts/run_fixed_judge.sh

cd "$(dirname "$0")/.."
mkdir -p results/logs
export PYTHONUNBUFFERED=1

step() {  # step <log name> <command...>
  local name=$1; shift
  echo "[fixed-judge] $name started $(date)"
  if "$@" > "results/logs/$name.log" 2>&1; then
    echo "[fixed-judge] $name done $(date)"
  else
    echo "[fixed-judge] $name FAILED (see results/logs/$name.log)"; exit 1
  fi
}

for s in US-1-fj UK-1-fj; do
  step "04_train_$s" gpu-run uv run python scripts/04_train_dpo.py --splits "$s"
done
step 08_rq3_fj gpu-run uv run python scripts/08_heldout_agreement.py \
  --adapters US-1-fj=checkpoints/dpo/US-1-fj/final UK-1-fj=checkpoints/dpo/UK-1-fj/final \
  --out results/fixed_judge/rq3
step 15_analyze_fj uv run python scripts/15_fixed_judge.py --analyze
echo "[fixed-judge] all done $(date)"
