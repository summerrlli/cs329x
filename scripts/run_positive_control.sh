#!/bin/bash
# Positive control: train US-1 with an injected "prefer shorter" judgment at each dose,
# then run RQ3 against the untouched UK models with the same injection in the US held-out
# raters. About 1.5 h of DPO + 40 min of RQ3 per dose on an idle MPS machine.
# Needs data from scripts/10_inject_control.py and the UK-1/UK-2 adapters.
# GPU steps run under gpu-run (~/.local/bin), the machine-wide lock shared with other projects.
#
# Run from the repo root: bash scripts/run_positive_control.sh [doses...]   (default: 10 25 50)

cd "$(dirname "$0")/.."
mkdir -p results/logs
export PYTHONUNBUFFERED=1
DOSES=${*:-"10 25 50"}

step() {  # step <log name> <command...>
  local name=$1; shift
  echo "[control] $name started $(date)"
  if "$@" > "results/logs/$name.log" 2>&1; then
    echo "[control] $name done $(date)"
  else
    echo "[control] $name FAILED (see results/logs/$name.log)"
  fi
}

for d in $DOSES; do
  step "04_train_inj$d" gpu-run uv run python scripts/04_train_dpo.py --splits "US-1-inj$d"
  step "08_rq3_inj$d" gpu-run uv run python scripts/08_heldout_agreement.py \
    --adapters "US-1-inj$d=checkpoints/dpo/US-1-inj$d/final" \
      UK-1=checkpoints/dpo/UK-1/final UK-2=checkpoints/dpo/UK-2/final \
    --heldout "US=heldout-US-inj$d" --out "results/positive_control/rq3_inj$d"
done
echo "[control] all done $(date)"
