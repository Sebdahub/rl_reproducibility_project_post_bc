#!/usr/bin/env bash
set -euo pipefail

OUTPUT_DIR="outputs/postbc/ensemble_residual"
mkdir -p "$OUTPUT_DIR"

for member in $(seq 0 99); do
    ID=$(printf '%03d' "$member")
    CHECKPOINT="$OUTPUT_DIR/member_${ID}.pt"

    if [ -f "$CHECKPOINT" ]; then
        echo "Skipping member $ID (checkpoint exists)"
        continue
    fi

    echo "===== Training residual member $ID / 099 ====="

    python scripts/train_postbc_ensemble.py \
        --member "$member" \
        --epochs 3000 \
        --batch-size 256 \
        > "$OUTPUT_DIR/member_${ID}.log" 2>&1

    echo "Finished member $ID"
done

echo "All ensemble members completed!"
