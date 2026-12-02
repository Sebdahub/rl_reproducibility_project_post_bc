#!/usr/bin/env bash

export WANDB_MODE="${WANDB_MODE:-disabled}"
# Seed-43 Lift ablation: k=1..5 demos, matched BC vs 10-member deterministic POSTBC.
# Run from repository root. Never overwrite old seed-42/43 experiment outputs.
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
SEED="${SEED:-43}"
DEVICE="${DEVICE:-cpu}"

# Preserve the original CPU seed-43 path.
# Isolate all GPU experiments from historical CPU results.
if [[ "$DEVICE" == "cpu" ]]; then
    BASE="$ROOT/experiments/lift_demo_ablation_seed${SEED}"
else
    BASE="$ROOT/experiments/lift_demo_ablation_gpu_seed${SEED}"
fi
DEMO_SEED=42; MEMBERS=10; UPDATES=21000; EVAL_N=50
# Up to 21k epochs: at k=1 there may be just 1 optimizer update/epoch.
EPOCH_CAP=21000
RAW_SOURCE="$ROOT/data/lift/mh/low_dim_v15.hdf5"
REF_STATS="$ROOT/data/dppo/robomimic/lift/normalization.npz"
fail(){ echo "ERROR: $*" >&2; exit 1; }
log(){ echo "[$(date '+%F %T')] $*"; }
for f in scripts/{select_robomimic_demos,convert_robomimic_to_dppo,train_dppo_bc_matched,train_postbc_ensemble_deterministic,train_dppo_postbc_deterministic_matched,evaluate_dppo_finetuned_safe}.py \
  external/dppo/script/run.py external/dppo/cfg/robomimic/finetune/lift/ft_ppo_diffusion_mlp.yaml \
  configs/lift/env_meta_v15.json "$RAW_SOURCE" "$REF_STATS"; do
  [[ -f "$f" ]] || fail "Required file missing: $f"
done
export PYTHONPATH="$ROOT/scripts:$ROOT/external/dppo${PYTHONPATH:+:$PYTHONPATH}"
# Standalone preflight that never creates experiment output.
if [[ "${1:-}" == '--preflight-only' ]]; then
  python - "$ROOT" <<'PY'
import shutil,sys
from pathlib import Path
p=Path(sys.argv[1]); print('Free GiB:',round(shutil.disk_usage(p).free/1024**3,2))
assert shutil.disk_usage(p).free > 3*1024**3, 'Insufficient disk space'
PY
  bash -n "$0"
  echo 'Preflight passed; no experiments started.'
  exit 0
fi
PREPARE_ONLY=false
if [[ "${1:-}" == '--prepare-only' ]]; then PREPARE_ONLY=true; shift; fi
[[ $# -eq 0 ]] || fail 'Usage: bash scripts/run_lift_demo_ablation.sh [--preflight-only|--prepare-only]'
mkdir -p "$BASE/logs"
CONFIG="$BASE/experiment_settings.txt"
SETTINGS=$(printf 'seed=%s\ndemo_seed=%s\nmembers=%s\nupdates=%s\neval=%s\n' "$SEED" "$DEMO_SEED" "$MEMBERS" "$UPDATES" "$EVAL_N")
if [[ "$DEVICE" != "cpu" ]]; then
  SETTINGS+=$'\n'"device=$DEVICE"
fi
if [[ -f "$CONFIG" ]]; then
  [[ "$(cat "$CONFIG")" == "$SETTINGS" ]] || fail 'Existing experiment uses different settings'
else
  [[ -z "$(find "$BASE" -mindepth 1 -maxdepth 1 ! -name logs -print -quit)" ]] || fail 'Unrecognized existing experiment directory'
  printf '%s\n' "$SETTINGS" > "$CONFIG"
fi
export WANDB_DIR="$BASE/logs"
exec > >(tee -a "$BASE/logs/pipeline.log") 2>&1
log 'Ablation pipeline started'
# Draw five trajectories once and use nested prefixes for k=1..5.
mkdir -p "$BASE/data"
POOL="$BASE/data/selected_five.hdf5"
if [[ ! -e "$POOL" ]]; then
  python scripts/select_robomimic_demos.py --input "$RAW_SOURCE" --output "$POOL" --num-demos 5 --seed "$DEMO_SEED"
fi
python - "$POOL" <<'PY'
import h5py,sys
with h5py.File(sys.argv[1]) as f:
    assert 'data' in f and len(f['data']) == 5, 'Expected five trajectories'
PY

# Fail rather than silently resume a partially written training checkpoint.
verify_training(){
  python - "$1" "$UPDATES" <<'PY'
import torch,sys
c=torch.load(sys.argv[1],map_location='cpu',weights_only=True)
assert c.get('optimizer_updates')==int(sys.argv[2]), (sys.argv[1],c.get('optimizer_updates'))
assert isinstance(c.get('ema'),dict)
PY
}
export_ema(){
  python - "$1" "$2" <<'PY'
from pathlib import Path
import sys,torch
src,dst=map(Path,sys.argv[1:]); c=torch.load(src,map_location='cpu',weights_only=True)
assert isinstance(c.get('ema'),dict)
if dst.exists():
  old=torch.load(dst,map_location='cpu',weights_only=True)
  assert old.keys()=={'ema'} and c['ema'].keys()==old['ema'].keys()
  assert all(torch.equal(v,old['ema'][k]) for k,v in c['ema'].items()), 'Existing EMA differs'
else:
  with dst.open('xb') as f: torch.save({'ema':c['ema']},f)
PY
}
for K in 1 2 3 4 5; do
  W="$BASE/k${K}"
  mkdir -p "$W"/{data,pretraining/{bc,ensemble,bootstrap,postbc},initialization,finetuning,evaluation,logs}
  H5="$W/data/selected.hdf5"; NPZ="$W/data/train.npz"; STATS="$W/data/normalization.npz"
  log "===== k=$K demonstrations ====="
  if [[ ! -f "$W/data/.complete" ]]; then
    [[ ! -e "$H5" && ! -e "$NPZ" && ! -e "$STATS" ]] || fail "Partial dataset at $W/data"
    python - "$POOL" "$H5" "$K" <<'PY'
import h5py,sys
src,dst,k=sys.argv[1],sys.argv[2],int(sys.argv[3])
with h5py.File(src,'r') as f, h5py.File(dst,'x') as g:
    for name,value in f.attrs.items(): g.attrs[name]=value
    data=g.create_group('data')
    for name,value in f['data'].attrs.items(): data.attrs[name]=value
    keys=sorted(f['data'],key=lambda s:int(s.split('_')[-1]))
    assert len(keys)==5
    for i,name in enumerate(keys[:k]):
        f.copy(f['data'][name],data,name=f'demo_{i}')
    data.attrs['total']=sum(len(data[f'demo_{i}/actions']) for i in range(k))
print(f'Nested subset created: k={k}')
PY
    python scripts/convert_robomimic_to_dppo.py --source "$H5" --output "$NPZ" --stats "$STATS" --reference-stats "$REF_STATS" --num-demos "$K"
    python - "$NPZ" "$K" <<'PY'
import sys,numpy as np
with np.load(sys.argv[1]) as a:
  assert len(a['traj_lengths'])==int(sys.argv[2])
  assert sum(a['traj_lengths'])==len(a['states'])==len(a['actions'])
PY
    [[ -f "$STATS" ]] || fail "Missing normalization for k=$K"
    touch "$W/data/.complete"
  fi
  if "$PREPARE_ONLY"; then
    log "Dataset preparation passed for k=$K; skipping model training"
    continue
  fi
  BC="$W/pretraining/bc"
  if [[ ! -f "$BC/.complete" ]]; then
    [[ ! -e "$BC/bc_checkpoint.pt" && ! -e "$BC/training_history.json" ]] || fail "Partial BC at k=$K"
    log "Pretraining BC k=$K"
    python scripts/train_dppo_bc_matched.py --dataset-path "$NPZ" --epochs "$EPOCH_CAP" --max-updates "$UPDATES" --batch-size 64 --denoising-steps 100 --seed "$SEED" --threads 2 --device "$DEVICE" --output-dir "$BC"
    verify_training "$BC/bc_checkpoint.pt"
    [[ -f "$BC/training_history.json" ]] || fail 'BC training history missing'
    touch "$BC/.complete"
  else verify_training "$BC/bc_checkpoint.pt"; fi
  ENS="$W/pretraining/ensemble"; BOOT="$W/pretraining/bootstrap"
  for I in $(seq 0 $((MEMBERS-1))); do
    ID=$(printf '%03d' "$I"); C="$ENS/member_${ID}.pt"; H="$ENS/member_${ID}_history.json"; B="$BOOT/member_${ID}.npz"
    if [[ -f "$ENS/member_${ID}.complete" ]]; then
      [[ -f "$C" && -f "$H" && -f "$B" ]] || fail "Broken completed member $ID"
      continue
    fi
    [[ ! -e "$C" && ! -e "$H" ]] || fail "Partial member $ID; inspect manually"
    if [[ -e "$B" ]]; then mv "$B" "$B.interrupted.$(date +%s).$$"; fi
    log "Ensemble k=$K member=$ID"
    python scripts/train_postbc_ensemble_deterministic.py --dataset-path "$NPZ" --member "$I" --epochs 3000 --batch-size 256 --seed "$SEED" --threads 2 --device "$DEVICE" --output-dir "$ENS" --bootstrap-dir "$BOOT"
    [[ -f "$C" && -f "$H" && -f "$B" ]] || fail "Incomplete member $ID"
    touch "$ENS/member_${ID}.complete"
  done
  POST="$W/pretraining/postbc"
  if [[ ! -f "$POST/.complete" ]]; then
    [[ ! -e "$POST/postbc_checkpoint.pt" && ! -e "$POST/training_history.json" ]] || fail "Partial POSTBC at k=$K"
    log "Pretraining POSTBC k=$K"
    python scripts/train_dppo_postbc_deterministic_matched.py --dataset-path "$NPZ" --ensemble-dir "$ENS" --ensemble-size "$MEMBERS" --alpha 0.5 --epochs "$EPOCH_CAP" --max-updates "$UPDATES" --batch-size 64 --denoising-steps 100 --seed "$SEED" --threads 2 --device "$DEVICE" --output-dir "$POST"
    verify_training "$POST/postbc_checkpoint.pt"
    [[ -f "$POST/training_history.json" ]] || fail 'POSTBC history missing'
    touch "$POST/.complete"
  else verify_training "$POST/postbc_checkpoint.pt"; fi
  export_ema "$BC/bc_checkpoint.pt" "$W/initialization/bc.pt"
  export_ema "$POST/postbc_checkpoint.pt" "$W/initialization/postbc.pt"
  for METHOD in bc postbc; do
    FT="$W/finetuning/$METHOD"; PRE="$W/initialization/$METHOD.pt"
    if [[ ! -f "$FT/.complete" ]]; then
      [[ ! -e "$FT" ]] || fail "Partial fine-tuning directory: $FT"
      log "DPPO k=$K method=$METHOD"
      # Always use the same DPPO settings as the controlled seed-43 run.
      args=(--config-path "$ROOT/external/dppo/cfg/robomimic/finetune/lift"
        --config-name ft_ppo_diffusion_mlp
        device="$DEVICE" seed="$SEED" env.n_envs=20 denoising_steps=100 ft_denoising_steps=10
        base_policy_path="$PRE" robomimic_env_cfg_path="$ROOT/configs/lift/env_meta_v15.json"
        normalization_path="$STATS" logdir="$FT"
        wandb.entity="${WANDB_ENTITY:-martin-soldani-the-university-of-sydney}"
        wandb.project="${WANDB_PROJECT:-postbc-robomimic-lift}"
        wandb.run="demo_k${K}_${METHOD}_seed${SEED}_ensemble${MEMBERS}"
        train.n_train_itr=100 train.n_critic_warmup_itr=2 train.n_steps=300
        train.batch_size=6000 train.update_epochs=10
        train.actor_lr_scheduler.first_cycle_steps=100
        train.critic_lr_scheduler.first_cycle_steps=100
        train.save_model_freq=25 train.val_freq=100000 +train.force_train=true)
      (cd external/dppo && python script/run.py "${args[@]}" --cfg job --resolve) > "$W/logs/dppo_${METHOD}_resolved.yaml"
      (cd external/dppo && python script/run.py "${args[@]}")
      for CP in 0 25 50 75 99; do
        [[ -f "$FT/checkpoint/state_${CP}.pt" ]] || fail "Missing checkpoint $CP for k=$K $METHOD"
      done
      touch "$FT/.complete"
    fi
    for CP in 0 25 50 75 99; do
      EV="$W/evaluation/$METHOD/state_${CP}"
      if [[ -f "$EV/.complete" ]]; then
        [[ -f "$EV/evaluation_50episodes.csv" ]] || fail "Completed eval missing results: $EV"
        continue
      fi
      [[ ! -e "$EV" ]] || fail "Partial evaluation: $EV"
      log "Evaluation k=$K method=$METHOD state=$CP (50 episodes)"
      python scripts/evaluate_dppo_finetuned_safe.py --method "$METHOD" --checkpoint "$FT/checkpoint/state_${CP}.pt" --episodes "$EVAL_N" --seed 42 --output-dir "$EV"
      python - "$EV/evaluation_50episodes.csv" "$EVAL_N" <<'PY'
import pandas as pd,sys
p,n=sys.argv[1],int(sys.argv[2]); d=pd.read_csv(p)
assert len(d)==n and 'success' in d, p
PY
      touch "$EV/.complete"
    done
  done
  log "COMPLETED k=$K"
done
if "$PREPARE_ONLY"; then
  log 'SUCCESS: nested demonstration datasets prepared for k=1..5; no training started'
else
  log 'SUCCESS: all k=1..5 experiments completed'
fi
