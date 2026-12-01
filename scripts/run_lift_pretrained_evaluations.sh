#!/usr/bin/env bash
# STATUS: diagnostic. Evaluates the seed-43 pretrained Lift policies separately (showed that they match CP0).
# Execute from repository root; resumable, and never overwrites existing output.
set -euo pipefail
BASE='experiments/lift_demo_ablation_seed43'
for K in 1 2 3 4 5; do
  for METHOD in bc postbc; do
    CKPT="$BASE/k${K}/pretraining/$METHOD/${METHOD}_checkpoint.pt"
    EV="$BASE/pretrained_evaluation/k${K}/$METHOD"
    CSV="$EV/evaluation_50episodes.csv"
    if [[ -f "$EV/.complete" ]]; then
      python - "$CSV" <<'PY'
import pandas as pd,sys
p=sys.argv[1]
d=pd.read_csv(p)
assert len(d)==50 and 'success' in d, f'Incomplete existing evaluation: {p}'
assert set(d['seed'].tolist())==set(range(42,92)), f'Seed mismatch: {p}'
print(f'SKIP validated {p}',flush=True)
PY
      continue
    fi
    if [[ -e "$EV" ]]; then
      echo "ERROR: Existing incomplete evaluation directory; inspect before resuming: $EV" >&2
      exit 1
    fi
    test -f "$CKPT" || { echo "Missing checkpoint: $CKPT" >&2; exit 1; }
    echo "START k=$K $METHOD pretrained evaluation" 
    python scripts/evaluate_lift_pretrained.py \
      --method "$METHOD" --checkpoint "$CKPT" \
      --episodes 50 --seed 42 --output-dir "$EV"
    echo "DONE k=$K $METHOD"
  done
done
echo 'SUCCESS: all 10 pretrained evaluations complete'
