set -e
OUT=outputs/ensemble_3layer_seed45
RUN=outputs/square_30demos_seed45_15M
for group in "0 1 2 3 4" "5 6 7 8 9"; do
  for i in $group; do
    python scripts/train_postbc_ensemble_deterministic.py --dataset-path $RUN/data/train.npz --member $i \
      --epochs 3000 --batch-size 256 --seed 45 --threads 8 --device cuda:0 --obs-dim 23 --action-dim 7 \
      --hidden-dim 1024 --layout diffusion --output-dir $OUT/ensemble --bootstrap-dir $OUT/bootstrap \
      > $OUT/logs/member_$i.log 2>&1 &
  done
  wait
done
echo "ensemble done $(date -u)"
python scripts/measure_ensemble_spread.py --run-dir $RUN --output $OUT/spread_4layer.json > $OUT/spread_4layer.txt
python scripts/measure_ensemble_spread.py --run-dir $RUN --ensemble-dir $OUT/ensemble --output $OUT/spread_3layer.json > $OUT/spread_3layer.txt
echo "ALL DONE $(date -u)"
