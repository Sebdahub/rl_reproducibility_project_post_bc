#!/usr/bin/env bash

export WANDB_MODE="${WANDB_MODE:-disabled}"
# Sigma-BC Lift ablation, read-only reuse of seed43 k=1..5 data.
# Usage: bash scripts/run_lift_sigma_bc_ablation.sh --preflight
#        bash scripts/run_lift_sigma_bc_ablation.sh --smoke --k 2
#        bash scripts/run_lift_sigma_bc_ablation.sh --full [--k 1|2|3|4|5]
# Smoke and full runs use entirely distinct output directories. Never overwrite incomplete work.
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
SIGMA=0.1; SEED="${SEED:-43}"; EVAL_SEED=42
METHOD=sigma_bc
DEVICE="${DEVICE:-cpu}"
MODE="${1:-}"; [[ $# -gt 0 ]] && shift || true
K_ONLY=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --k) [[ $# -ge 2 ]] || { echo 'Missing k' >&2; exit 1; }; K_ONLY="$2"; shift 2;;
    *) echo "Unrecognized argument: $1" >&2; exit 1;;
  esac
done
fail(){ echo "ERROR: $*" >&2; exit 1; }
log(){ printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }
case "$MODE" in
  --preflight) [[ -z "$K_ONLY" ]] || fail 'No --k with --preflight'; K_LIST=(1 2 3 4 5);;
  --smoke) K_ONLY="${K_ONLY:-2}"; K_LIST=("$K_ONLY");;
  --full) if [[ -n "$K_ONLY" ]]; then K_LIST=("$K_ONLY"); else K_LIST=(1 2 3 4 5); fi;;
  *) fail 'Usage: --preflight | --smoke [--k 1..5] | --full [--k 1..5]' ;;
esac
for K in "${K_LIST[@]}"; do [[ "$K" =~ ^[1-5]$ ]] || fail "Invalid k=$K"; done
for f in scripts/train_dppo_sigma_bc_matched.py scripts/evaluate_dppo_finetuned_safe.py external/dppo/script/run.py external/dppo/cfg/robomimic/finetune/lift/ft_ppo_diffusion_mlp.yaml configs/lift/env_meta_v15.json; do
  [[ -f "$f" ]] || fail "Missing $f"
done
export PYTHONPATH="$ROOT/scripts:$ROOT/external/dppo${PYTHONPATH:+:$PYTHONPATH}"
# Ensure the exact source datasets are already complete: never regenerate or modify them here.
for K in "${K_LIST[@]}"; do
  SRC="$ROOT/experiments/lift_demo_ablation_seed43/k${K}/data"
  [[ -f "$SRC/.complete" && -s "$SRC/train.npz" && -s "$SRC/normalization.npz" ]] || fail "Incomplete reference data for k=$K at $SRC"
done
if [[ "$MODE" == --preflight ]]; then
  bash -n "$0"
  python -m py_compile scripts/train_dppo_sigma_bc_matched.py scripts/evaluate_dppo_finetuned_safe.py
  python scripts/train_dppo_sigma_bc_matched.py --help >/dev/null
  python scripts/evaluate_dppo_finetuned_safe.py --help >/dev/null
  python - "${K_LIST[@]}" <<'PY'
import sys,numpy as np
from pathlib import Path
for k in map(int,sys.argv[1:]):
    p=Path(f'experiments/lift_demo_ablation_seed43/k{k}/data')
    with np.load(p/'train.npz') as d:
        assert d['states'].shape[1]==19 and d['actions'].shape[1]==7
        assert len(d['traj_lengths'])==k
        print(f'k={k}: states={d["states"].shape}, actions={d["actions"].shape}')
    with np.load(p/'normalization.npz') as s:
        assert s['obs_min'].shape==(19,) and s['action_min'].shape==(7,)
PY
  echo 'Preflight passed; no training or evaluation started.'
  exit 0
fi
if [[ "$MODE" == --smoke ]]; then
  # Small but real: train for four updates, load EMA, run 3 DPPO iterations and evaluate 2 episodes.
  UPDATES=4; EPOCH_CAP=20; ENVS=2; ITERS=3; NSTEPS=30; BATCH=60; PPO_EPOCHS=1
  EPISODES=2; SAVE_FREQ=1; WARMUP_ITERS=1; CYCLE=100
  export WANDB_MODE=disabled
  RUN_ROOT="$ROOT/experiments/lift_sigma_bc_smoke_${DEVICE//:/_}_seed${SEED}_sigma0p1"
else
  UPDATES=21000; EPOCH_CAP=21000; ENVS=20; ITERS=100; NSTEPS=300; BATCH=6000; PPO_EPOCHS=10
  EPISODES=50; SAVE_FREQ=25; WARMUP_ITERS=2; CYCLE=100
  if [[ "$DEVICE" == "cpu" ]]; then
    RUN_ROOT="$ROOT/experiments/lift_sigma_bc_seed${SEED}_sigma0p1"
  else
    RUN_ROOT="$ROOT/experiments/lift_sigma_bc_gpu_seed${SEED}_sigma0p1"
  fi
fi
verify_ckpt(){
  python - "$1" "$UPDATES" "$SIGMA" <<'PY'
import sys, torch
c=torch.load(sys.argv[1],map_location='cpu',weights_only=True)
assert c['optimizer_updates']==int(sys.argv[2]), c['optimizer_updates']
assert abs(c['sigma']-float(sys.argv[3]))<1e-12
assert isinstance(c['ema'],dict)
print('Verified training checkpoint:',sys.argv[1])
PY
}
for K in "${K_LIST[@]}"; do
  W="$RUN_ROOT/k${K}"
  DATA="$ROOT/experiments/lift_demo_ablation_seed43/k${K}/data/train.npz"
  STATS="$ROOT/experiments/lift_demo_ablation_seed43/k${K}/data/normalization.npz"
  PRETRAIN="$W/pretraining/sigma_bc"; CKPT="$PRETRAIN/sigma_bc_checkpoint.pt"
  PRE="$W/initialization/sigma_bc.pt"; FT="$W/finetuning/sigma_bc"
  SETTINGS=$(printf 'mode=%s\nk=%s\nseed=%s\nsigma=%s\nupdates=%s\nenvs=%s\niters=%s\nsteps_per_itr=%s\nbatch=%s\nppo_epochs=%s\neval_episodes=%s\nsource=%s\nstats=%s\n' "$MODE" "$K" "$SEED" "$SIGMA" "$UPDATES" "$ENVS" "$ITERS" "$NSTEPS" "$BATCH" "$PPO_EPOCHS" "$EPISODES" "$DATA" "$STATS")
  if [[ "$DEVICE" != "cpu" ]]; then
    SETTINGS+=$'\n'"device=$DEVICE"
  fi
  if [[ -e "$W" && ! -f "$W/experiment_settings.txt" ]]; then fail "Unknown existing directory $W"; fi
  mkdir -p "$W"
  if [[ -f "$W/experiment_settings.txt" ]]; then
    [[ "$(cat "$W/experiment_settings.txt")" == "$SETTINGS" ]] || fail "Settings mismatch $W"
  else printf '%s\n' "$SETTINGS" > "$W/experiment_settings.txt"; fi
  mkdir -p "$W/logs" "$W/initialization"
  log "===== $MODE k=$K ====="
  if [[ -f "$PRETRAIN/.complete" ]]; then
    [[ -f "$CKPT" ]] || fail "Missing completed pretrained checkpoint $CKPT"
    verify_ckpt "$CKPT"
  else
    [[ ! -e "$PRETRAIN" ]] || fail "Partial pretrained directory $PRETRAIN; inspect manually"
    log "Sigma-BC pretraining k=$K, $UPDATES optimizer updates"
    python scripts/train_dppo_sigma_bc_matched.py \
      --dataset-path "$DATA" --epochs "$EPOCH_CAP" --max-updates "$UPDATES" \
      --batch-size 64 --denoising-steps 100 --threads 2 --seed "$SEED" \
      --sigma "$SIGMA" --device "$DEVICE" --output-dir "$PRETRAIN" 2>&1 | tee "$W/logs/pretraining.log"
    verify_ckpt "$CKPT"
    [[ -s "$PRETRAIN/training_history.json" ]] || fail 'Missing training history'
    touch "$PRETRAIN/.complete"
  fi
  # Verify/export actual EMA tensors, rather than assume an existing file is correct.
  python - "$CKPT" "$PRE" <<'PY'
import sys,torch
from pathlib import Path
src,dst=map(Path,sys.argv[1:]); original=torch.load(src,map_location='cpu',weights_only=True)['ema']
if dst.exists():
    exported=torch.load(dst,map_location='cpu',weights_only=True)
    assert exported.keys()=={'ema'}
    assert exported['ema'].keys()==original.keys()
    assert all(torch.equal(v,exported['ema'][k]) for k,v in original.items())
else:
    with dst.open('xb') as f: torch.save({'ema':original},f)
print('EMA verified:',dst)
PY
  if [[ -f "$FT/.complete" ]]; then
    log "DPPO k=$K already complete"
  else
    [[ ! -e "$FT" ]] || fail "Partial DPPO directory $FT; inspect manually (never delete automatically)"
    log "DPPO k=$K: $ITERS iterations, $ENVS envs, $NSTEPS decisions/iteration"
    args=(--config-path "$ROOT/external/dppo/cfg/robomimic/finetune/lift"
      --config-name ft_ppo_diffusion_mlp
      device="$DEVICE" seed="$SEED" env.n_envs="$ENVS" denoising_steps=100 ft_denoising_steps=10
      base_policy_path="$PRE" robomimic_env_cfg_path="$ROOT/configs/lift/env_meta_v15.json"
      normalization_path="$STATS" logdir="$FT"
      wandb.entity="${WANDB_ENTITY:-martin-soldani-the-university-of-sydney}"
      wandb.project="${WANDB_PROJECT:-postbc-robomimic-lift}"
      wandb.run="demo_k${K}_sigma_bc_seed${SEED}_sigma0p1"
      train.n_train_itr="$ITERS" train.n_critic_warmup_itr="$WARMUP_ITERS" train.n_steps="$NSTEPS"
      train.batch_size="$BATCH" train.update_epochs="$PPO_EPOCHS"
      train.actor_lr_scheduler.first_cycle_steps="$CYCLE"
      train.critic_lr_scheduler.first_cycle_steps="$CYCLE"
      train.save_model_freq="$SAVE_FREQ" train.val_freq=100000 +train.force_train=true)
    (cd external/dppo && python script/run.py "${args[@]}" --cfg job --resolve) > "$W/logs/dppo_resolved.yaml"
    (cd external/dppo && python script/run.py "${args[@]}") 2>&1 | tee "$W/logs/dppo.log"
    if [[ "$MODE" == --smoke ]]; then CP_LIST=(2); else CP_LIST=(0 25 50 75 99); fi
    for CP in "${CP_LIST[@]}"; do
      [[ -s "$FT/checkpoint/state_${CP}.pt" ]] || fail "Expected DPPO checkpoint state_$CP missing in $FT"
    done
    touch "$FT/.complete"
  fi
  if [[ "$MODE" == --smoke ]]; then CP_LIST=(2); else CP_LIST=(0 25 50 75 99); fi
  for CP in "${CP_LIST[@]}"; do
    EV="$W/evaluation/sigma_bc/state_${CP}"
    if [[ -f "$EV/.complete" ]]; then
      [[ -s "$EV/evaluation_${EPISODES}episodes.csv" ]] || fail "Missing evaluation CSV: $EV"
      continue
    fi
    [[ ! -e "$EV" ]] || fail "Partial evaluation directory $EV; inspect manually"
    log "Evaluating DPPO checkpoint k=$K state=$CP ($EPISODES episodes)"
    python scripts/evaluate_dppo_finetuned_safe.py --method sigma_bc \
      --checkpoint "$FT/checkpoint/state_${CP}.pt" \
      --episodes "$EPISODES" --seed "$EVAL_SEED" --output-dir "$EV" 2>&1 | tee "$W/logs/eval_state_${CP}.log"
    python - "$EV/evaluation_${EPISODES}episodes.csv" "$EPISODES" <<'PY'
import sys,pandas as pd
p,n=sys.argv[1],int(sys.argv[2]); a=pd.read_csv(p)
assert len(a)==n and 'success' in a.columns,(p,a.columns.tolist())
print('Validated',p,len(a),'episodes')
PY
    touch "$EV/.complete"
  done
  log "SUCCESS: $MODE k=$K"
done
log "SUCCESS: $MODE, completed k: ${K_LIST[*]}"
