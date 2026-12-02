#!/bin/bash
# Seed noise on Qwen: retrain US-1 and UK-1 with seed 1 (US-1-s1, UK-1-s1), get their held-out
# margins, and compare with the seed-0 adapters (17_second_model.py). About 1 h per split plus
# 15 min of margins on an idle MPS machine. GPU steps run under gpu-run.
#
# Run from the repo root: bash scripts/run_qwen_seeds.sh

cd "$(dirname "$0")/.."
mkdir -p results/logs
export PYTHONUNBUFFERED=1

step() {  # step <log name> <command...>
  local name=$1; shift
  echo "[qwen-seeds] $name started $(date)"
  if "$@" > "results/logs/$name.log" 2>&1; then
    echo "[qwen-seeds] $name done $(date)"
  else
    echo "[qwen-seeds] $name FAILED (see results/logs/$name.log)"; exit 1
  fi
}

for s in US-1 UK-1; do
  step "04_train_qwen_$s-s1" gpu-run uv run python scripts/04_train_dpo.py --model qwen --max-length 576 --seed 1 --splits "$s"
done
step 08_rq3_qwen_seeds gpu-run uv run python scripts/08_heldout_agreement.py --model qwen \
  --adapters US-1-s1=checkpoints/dpo-qwen/US-1-s1/final UK-1-s1=checkpoints/dpo-qwen/UK-1-s1/final \
  --out results/qwen/rq3_seeds
step 17_second_model_seeds uv run python scripts/17_second_model.py
echo "[qwen-seeds] all done $(date)"
