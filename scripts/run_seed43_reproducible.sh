#!/usr/bin/env bash
# STATUS: historical (October 2026). Earlier 5-demo, 100-member seed-43 comparison; not used for the final results
# (results/lift/historical/). The final Lift runs use run_lift_multiseed_gpu.sh.
# Controlled BC vs deterministic POSTBC, seed 43. Never deletes/overwrites existing outputs.
set -euo pipefail
ROOT="$(pwd -P)"
BASE="$ROOT/reproduction_seed43_clean"
SEED=43
cd "$ROOT"

fail() { echo "ERROR: $*" >&2; exit 1; }
[[ -f scripts/train_dppo_bc_matched.py && -f scripts/train_dppo_postbc_deterministic_matched.py ]] || fail "Run from repository root"
[[ -f scripts/train_postbc_ensemble_deterministic.py && -f scripts/evaluate_dppo_finetuned_safe.py ]] || fail "Missing scripts"
[[ -f external/dppo/script/run.py && -f external/dppo/cfg/robomimic/finetune/lift/ft_ppo_diffusion_mlp.yaml ]] || fail "Missing DPPO files"
[[ -f data/dppo/robomimic/lift/train.npz && -f data/dppo/robomimic/lift/normalization.npz && -f configs/lift/env_meta_v15.json ]] || fail "Missing data or env metadata"
[[ -f outputs/rl_initialization/bc_pretrained.pt && -f outputs/rl_initialization/postbc_deterministic_100x3000_pretrained.pt ]] || fail "Missing seed-42 checkpoint format references"

# Never adopt a directory created by a different run.
if [[ -e "$BASE" && ! -f "$BASE/.controlled_seed43_v1" ]]; then
  fail "$BASE already exists and is not marked as this experiment. Do not overwrite it."
fi
mkdir -p "$BASE"/{logs,code,pretraining/{bc,ensemble,bootstrap,postbc},rl_initialization,finetuning,evaluation}
[[ -f "$BASE/.controlled_seed43_v1" ]] || ( set -C; printf 'controlled_seed43_v1\n' > "$BASE/.controlled_seed43_v1" )
exec > >(tee -a "$BASE/logs/pipeline.log") 2>&1
mkdir -p "$BASE/logs/wandb"
export WANDB_DIR="$BASE/logs/wandb"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONPATH="$ROOT/scripts:$ROOT/external/dppo${PYTHONPATH:+:$PYTHONPATH}"

python - "$ROOT" "$BASE" <<'PY'
import shutil, sys, torch
from pathlib import Path
root, base = map(Path, sys.argv[1:])
for name in ('bc_pretrained.pt', 'postbc_deterministic_100x3000_pretrained.pt'):
    p = root/'outputs/rl_initialization'/name
    ck = torch.load(p, map_location='cpu', weights_only=True)
    assert isinstance(ck, dict) and isinstance(ck.get('ema'), dict), f'Unexpected checkpoint: {p}'
free = shutil.disk_usage(base).free / 1024**3
print(f'Preflight: {free:.2f} GiB free', flush=True)
if free < 5: raise SystemExit('Need at least 5 GiB free at launch')
PY
command -v wandb >/dev/null || fail "wandb CLI missing; install/authenticate before starting"
wandb status || fail "W&B CLI status failed; authenticate before starting"

# Use the committed, verified matched trainer directly.
MATCHED="$ROOT/scripts/train_dppo_postbc_deterministic_matched.py"
[[ -f "$MATCHED" ]] || fail "Missing matched POSTBC trainer"
python -m py_compile "$MATCHED"

git rev-parse HEAD > "$BASE/logs/git_commit.txt"
git status --short > "$BASE/logs/git_status.txt"

# Strict stage marker: skip only if BOTH the expected output and completion marker exist.
# Partial outputs are never overwritten automatically.
stage() {
  local label="$1" expected="$2" marker="$3"; shift 3
  if [[ -f "$marker" ]]; then
    [[ -f "$expected" ]] || fail "$label marked done but expected output missing: $expected"
    echo "SKIP $label"; return
  fi
  [[ ! -e "$expected" ]] || fail "$label has an unmarked checkpoint; inspect it manually: $expected"
  echo "START $label"
  "$@"
  [[ -f "$expected" ]] || fail "$label finished without expected output: $expected"
  ( set -C; printf 'complete\n' > "$marker" )
  echo "DONE $label"
}

BC="$BASE/pretraining/bc"
ENS="$BASE/pretraining/ensemble"
BOOT="$BASE/pretraining/bootstrap"
POST="$BASE/pretraining/postbc"
INIT="$BASE/rl_initialization"
FT="$BASE/finetuning"
EVAL="$BASE/evaluation"

stage "BC pretraining" "$BC/bc_checkpoint.pt" "$BC/.done" \
  python scripts/train_dppo_bc_matched.py \
  --seed "$SEED" --epochs 3000 --max-updates 21000 --batch-size 64 \
  --denoising-steps 100 --threads 2 --output-dir reproduction_seed43_clean/pretraining/bc
[[ -f "$BC/training_history.json" ]] || fail "BC history missing"

for member in $(seq 0 99); do
  id=$(printf '%03d' "$member")
  ck="$ENS/member_${id}.pt"
  hist="$ENS/member_${id}_history.json"
  mark="$ENS/member_${id}.done"
  bootstrap="$BOOT/member_${id}.npz"
  if [[ -f "$mark" ]]; then
    [[ -f "$ck" && -f "$hist" && -f "$bootstrap" ]] || fail "Incomplete marked ensemble member $id"
    continue
  fi
  [[ ! -e "$ck" && ! -e "$hist" ]] || fail "Unmarked partial ensemble output for member $id; inspect manually"
  if [[ -f "$bootstrap" ]]; then
    # The trainer refuses an existing bootstrap; preserve it and regenerate
    # deterministically using the same seed and member index.
    archive="$BOOT/member_${id}.npz.interrupted.$(date +%s%N)"
    mv -n "$bootstrap" "$archive"
    [[ ! -e "$bootstrap" ]] || fail "Could not archive interrupted bootstrap $id"
    echo "Archived interrupted bootstrap: $archive"
  fi
  echo "START ensemble member $id"
  python scripts/train_postbc_ensemble_deterministic.py \
    --member "$member" --seed "$SEED" --epochs 3000 --batch-size 256 \
    --threads 2 --output-dir reproduction_seed43_clean/pretraining/ensemble \
    --bootstrap-dir reproduction_seed43_clean/pretraining/bootstrap
  [[ -f "$ck" && -f "$hist" && -f "$bootstrap" ]] || fail "Incomplete member $id"
  ( set -C; printf 'complete\n' > "$mark" )
done

stage "Matched deterministic POSTBC diffusion pretraining" \
  "$POST/postbc_checkpoint.pt" "$POST/.done" \
  python "$MATCHED" \
  --seed "$SEED" --epochs 3000 --max-updates 21000 --batch-size 64 \
  --denoising-steps 100 --threads 2 --ensemble-size 100 --alpha 0.5 \
  --ensemble-dir reproduction_seed43_clean/pretraining/ensemble \
  --output-dir reproduction_seed43_clean/pretraining/postbc
[[ -f "$POST/training_history.json" ]] || fail "POSTBC history missing"

export_ema() {
  python - "$1" "$2" "$3" <<'PY'
import sys, torch
from pathlib import Path
src, dst, ref = map(Path, sys.argv[1:])
ck = torch.load(src, map_location='cpu', weights_only=True)
template = torch.load(ref, map_location='cpu', weights_only=True)
ema = ck['ema']
ref_ema = template['ema']
assert set(ema) == set(ref_ema), 'EMA key mismatch'
assert all(ema[k].shape == ref_ema[k].shape for k in ema), 'EMA shape mismatch'
if dst.exists():
    existing = torch.load(dst, map_location='cpu', weights_only=True)
    assert set(existing['ema']) == set(ema), 'Existing export format mismatch'
    assert all(torch.equal(existing['ema'][k], ema[k]) for k in ema), 'Existing export differs; refusing overwrite'
    print('SKIP verified EMA export:', dst)
else:
    with dst.open('xb') as f: torch.save({'ema': ema}, f)
    print('EXPORTED:', dst)
PY
}
export_ema "$BC/bc_checkpoint.pt" "$INIT/bc_pretrained.pt" "$ROOT/outputs/rl_initialization/bc_pretrained.pt"
export_ema "$POST/postbc_checkpoint.pt" "$INIT/postbc_pretrained.pt" "$ROOT/outputs/rl_initialization/postbc_deterministic_100x3000_pretrained.pt"

train_dppo() {
  local method="$1" pretrained="$2" output="$FT/$1"
  local final="$output/checkpoint/state_99.pt"
  local done="$output/.done"
  if [[ -f "$done" ]]; then
    [[ -f "$final" ]] || fail "DPPO $method marked done but checkpoint missing"
    echo "SKIP DPPO $method"; return
  fi
  [[ ! -e "$output" ]] || fail "Partial DPPO directory exists: $output; refusing overwrite"
  # Validate ALL overrides and interpolation before launching the costly run.
  (
    cd "$ROOT/external/dppo"
    export DPPO_LOG_DIR="$BASE" DPPO_DATA_DIR="$ROOT/data/dppo"
    args=(
      --config-path "$ROOT/external/dppo/cfg/robomimic/finetune/lift"
      --config-name ft_ppo_diffusion_mlp
      device=cpu seed=43 env.n_envs=20 denoising_steps=100 ft_denoising_steps=10
      base_policy_path="$pretrained"
      robomimic_env_cfg_path="$ROOT/configs/lift/env_meta_v15.json"
      normalization_path="$ROOT/data/dppo/robomimic/lift/normalization.npz"
      logdir="$output"
      wandb.entity=martin-soldani-the-university-of-sydney
      wandb.project=postbc-robomimic-lift
      wandb.run="seed43_${method}_controlled_dppo"
      train.n_train_itr=100 train.n_critic_warmup_itr=2 train.n_steps=300
      train.batch_size=6000 train.update_epochs=10 train.gamma=0.999
      train.gae_lambda=0.95 train.actor_lr=0.0001 train.critic_lr=0.001
      train.target_kl=1 train.reward_scale_running=true train.reward_scale_const=1.0
      train.actor_lr_scheduler.first_cycle_steps=100
      train.critic_lr_scheduler.first_cycle_steps=100
      train.save_model_freq=25 train.val_freq=100000 +train.force_train=true
    )
    python script/run.py "${args[@]}" --cfg job --resolve > "$BASE/logs/dppo_${method}_resolved.yaml"
    echo "START DPPO $method"
    python script/run.py "${args[@]}"
  )
  [[ -f "$final" ]] || fail "DPPO $method missing state_99.pt"
  for i in 0 25 50 75 99; do
    [[ -f "$output/checkpoint/state_${i}.pt" ]] || fail "DPPO $method missing state_${i}.pt"
  done
  ( set -C; printf 'complete\n' > "$done" )
}
train_dppo bc "$INIT/bc_pretrained.pt"
train_dppo postbc_deterministic "$INIT/postbc_pretrained.pt"

for method in bc postbc_deterministic; do
  for step in 0 25 50 75 99; do
    output="$EVAL/$method/state_${step}"
    result="$output/evaluation_200episodes.csv"
    checkpoint="$FT/$method/checkpoint/state_${step}.pt"
    if [[ -f "$output/.done" ]]; then
      [[ -f "$result" ]] || fail "Evaluation marked done but CSV missing: $result"
      echo "SKIP evaluation $method $step"; continue
    fi
    [[ ! -e "$output" ]] || fail "Partial evaluation exists: $output; refusing overwrite"
    echo "EVALUATE $method state_$step"
    eval_method=postbc; [[ "$method" == bc ]] && eval_method=bc
    python scripts/evaluate_dppo_finetuned_safe.py \
      --method "$eval_method" --checkpoint "$checkpoint" \
      --episodes 200 --seed 42 --output-dir "$output"
    [[ -f "$result" && -f "$output/evaluation_metadata.json" ]] || fail "Incomplete evaluation $method $step"
    ( set -C; printf 'complete\n' > "$output/.done" )
  done
done

echo "SUCCESS: Controlled seed-43 experiment complete: $BASE"
