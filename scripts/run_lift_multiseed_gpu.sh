#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Persistent Python environment: independent of terminal startup.
unset PYTHONPATH PYTHONHOME MUJOCO_GL
export VIRTUAL_ENV=/home/renku/work/.venv39
export PATH="$VIRTUAL_ENV/bin:/home/renku/work/.local/bin:$PATH"
export WANDB_MODE=disabled
hash -r

DEVICE=cuda:0
export DEVICE

echo "=== LIFT MULTI-SEED GPU REPLICATION ==="
date -Is
echo "Repository: $ROOT"

python - <<'PY'
import sys
import numpy
import torch

assert sys.version_info[:2] == (3, 9)
assert torch.cuda.is_available()

print("Python:", sys.version.split()[0])
print("NumPy:", numpy.__version__)
print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))
PY

# Verify new training seeds and dataset availability.
for SEED in 44 45; do
  BASE="$ROOT/experiments/lift_demo_ablation_gpu_seed${SEED}"

  test -f "$BASE/experiment_settings.txt" || {
    echo "Missing settings for seed $SEED" >&2
    exit 1
  }

  for K in 1 2 3 4 5; do
    DATA="$BASE/k${K}/data"

    test -f "$DATA/.complete" || {
      echo "Missing completed dataset: $DATA" >&2
      exit 1
    }
  done
done

# Sequential execution avoids competing GPU/CPU workloads.
for SEED in 44 45; do
  export SEED

  echo
  echo "========================================"
  echo "SEED $SEED — BC AND POSTBC"
  echo "========================================"
  date -Is

  bash scripts/run_lift_demo_ablation.sh

  echo
  echo "========================================"
  echo "SEED $SEED — SIGMA-BC"
  echo "========================================"
  date -Is

  bash scripts/run_lift_sigma_bc_ablation.sh --full

  echo "=== SEED $SEED COMPLETE ==="
  date -Is
done

echo
echo "ALL LIFT SEED-44/45 EXPERIMENTS FINISHED"
date -Is
