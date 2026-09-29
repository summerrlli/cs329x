#!/bin/bash
# Everything that runs once the four DPO adapters exist (about 4.5 h on MPS), then figures:
#   RQ1 direction + adapter projections, RQ3 held-out agreement, unsteered generations.
# Steering sweeps are left out on purpose: pick the layer from per_layer.csv first.
# Each step logs to results/logs/ and a failure does not stop later steps.
# GPU steps run under gpu-run (~/.local/bin), the machine-wide lock shared with other projects.
#
# Run from the repo root: bash scripts/run_post_dpo.sh

cd "$(dirname "$0")/.."
mkdir -p results/logs
export PYTHONUNBUFFERED=1
SPLITS="US-1 UK-1 US-2 UK-2"

step() {  # step <log name> <command...>
  local name=$1; shift
  echo "[post] $name started $(date)"
  if "$@" > "results/logs/$name.log" 2>&1; then
    echo "[post] $name done $(date)"
  else
    echo "[post] $name FAILED (see results/logs/$name.log)"
  fi
}

for s in $SPLITS; do
  [ -f "checkpoints/dpo/$s/final/adapter_config.json" ] || echo "[post] warning: no adapter for $s"
done

step 05_direction gpu-run uv run python scripts/05_region_direction.py
for s in $SPLITS; do
  [ -f "checkpoints/dpo/$s/final/adapter_config.json" ] && \
    step "05_project_$s" gpu-run uv run python scripts/05_region_direction.py --adapter "checkpoints/dpo/$s/final"
done
step 08_rq3 gpu-run uv run python scripts/08_heldout_agreement.py
step 07_gen_untuned gpu-run uv run python scripts/07_generate.py
for s in $SPLITS; do
  [ -f "checkpoints/dpo/$s/final/adapter_config.json" ] && \
    step "07_gen_$s" gpu-run uv run python scripts/07_generate.py --adapter "checkpoints/dpo/$s/final"
done
step 09_analyze uv run python scripts/09_analyze.py
echo "[post] all done $(date)"
