#!/bin/bash
# Second model family: Qwen2.5-1.5B-Instruct with the Gemma pipeline's splits and DPO settings.
# Trains US-1 and UK-1 first and analyzes them (early answer), then US-2 and UK-2 and the
# full four-adapter analysis. GPU steps run under gpu-run, the machine-wide lock.
#
# Run from the repo root: bash scripts/run_qwen.sh

cd "$(dirname "$0")/.."
mkdir -p results/logs
export PYTHONUNBUFFERED=1

step() {  # step <log name> <command...>
  local name=$1; shift
  echo "[qwen] $name started $(date)"
  if "$@" > "results/logs/$name.log" 2>&1; then
    echo "[qwen] $name done $(date)"
  else
    echo "[qwen] $name FAILED (see results/logs/$name.log)"; exit 1
  fi
}

for half in "US-1 UK-1" "US-2 UK-2"; do
  for s in $half; do
    step "04_train_qwen_$s" gpu-run uv run python scripts/04_train_dpo.py --model qwen --max-length 576 --splits "$s"
  done
  step "08_rq3_qwen" gpu-run uv run python scripts/08_heldout_agreement.py --model qwen --out results/qwen/rq3
  step "17_second_model" uv run python scripts/17_second_model.py
done
echo "[qwen] all done $(date)"
