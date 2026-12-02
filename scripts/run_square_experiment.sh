#!/usr/bin/env bash
# Square experiment (paper setting, one training seed per call): pretraining + DPPO fine-tuning with DPPO's built-in
# evaluation.
#
#   data      30 Square MH demos (seed 42), normalization from these demos (configs/square/demo_selection_30_seed42.json)
#   ensemble  10 deterministic members, 3000 epochs, batch 256, hidden 1024 (4 layers, as in Lift)
#   bc        diffusion policy, 3000 epochs, batch 256, 20 denoising steps (DENOISING), DPPO Square actor architecture
#   postbc    same as bc, actions perturbed with ensemble covariance, alpha = 1 (ALPHA; paper Table 10, Square)
#   sigma_bc  same as bc, actions perturbed with fixed Gaussian noise, sigma = 0.05 (paper Table 10, Square)
#   dppo      per method: DPPO Square config, 50 envs x 400 decisions per iteration (DPPO default; x 4 actions =
#             80k environment steps). Every 10th iteration (0, 10, ...) is a deterministic evaluation round with
#             200 episodes and no training, i.e. one evaluation every 0.72M training steps.
#             N_ITR=211 (default): 22 evaluations, 189 training iterations = 15.12M environment steps.
#             N_ITR=421 (long run): 43 evaluations, 378 training iterations = 30.24M environment steps.
#
# Usage (repository root, after scripts/setup_renku.sh):
#   bash scripts/run_square_experiment.sh                 # run / resume everything (seed 42, 15M steps)
#   DEVICE=cuda:0 SEED=43 bash scripts/run_square_experiment.sh            # another seed (own run directory)
#   DEVICE=cuda:0 N_ITR=421 bash scripts/run_square_experiment.sh          # long run (30M steps)
#   DEVICE=cuda:0 SEED=45 METHODS=bc DENOISING=100 N_ITR=151 bash scripts/run_square_experiment.sh
#                                                     # paper's 100 denoising steps (DPPO still fine-tunes the last 10)
#   DEVICE=cuda:0 SEED=45 METHODS=postbc DENOISING=100 ALPHA=0.25 N_ITR=151 \
#     ENSEMBLE_FROM=outputs/square_30demos_seed45_15M bash scripts/run_square_experiment.sh
#                                                     # smaller POSTBC noise, reusing an existing ensemble
#   bash scripts/run_square_experiment.sh --preflight-only
#   DEVICE=cuda:0 bash scripts/run_square_experiment.sh   # neural networks on the GPU (simulation stays on CPU)
# Settings can be overridden with environment variables (see "Settings" below), e.g. for a small end-to-end test:
#   BASE=outputs/square_smoketest EPOCHS=2 MEMBERS=2 N_ITR=3 N_STEPS=100 VAL_FREQ=2 SAVE_FREQ=1 \
#     bash scripts/run_square_experiment.sh
# A run directory is tied to its settings (BASE/experiment_settings.txt): other settings need another BASE.
# The default BASE is outputs/square_30demos_seed<SEED>[_td<DENOISING>][_a<ALPHA>]_<steps>M (_td only if DENOISING is
# not 20, _a only if ALPHA is not 1.0), so each seed, length, denoising and alpha setting gets its own directory.
# ENSEMBLE_FROM=<run directory> copies that run's finished ensemble (members + bootstrap samples) instead of training
# a new one; the training data of both runs must be identical (checked). The ensemble does not depend on
# DENOISING or ALPHA, so this isolates their effect.
# Do not git pull/checkout while a run is in progress: later steps would run the new code.
#
# Safe to rerun: finished steps are marked with .complete files and skipped; finished results are never
# overwritten. An interrupted DPPO run cannot be resumed (DPPO saves no optimizer state): the script stops and
# asks you to move the partial run directory away.
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# --- Settings -------------------------------------------------------------------------------------------------
SEED="${SEED:-42}"                  # training seed (pretraining and DPPO)
DEMO_SEED=42; NUM_DEMOS=30          # fixed: must match configs/square/demo_selection_30_seed42.json
METHODS="${METHODS:-bc postbc sigma_bc}"   # DPPO runs one method after the other, in this order
DEVICE="${DEVICE:-cpu}"             # cpu, cuda or cuda:N: pretraining and DPPO networks (simulation is always CPU)
MEMBERS="${MEMBERS:-10}"
EPOCHS="${EPOCHS:-3000}"            # pretraining epochs (ensemble members and diffusion policies)
BATCH=256
MAX_UPDATES=99000                   # = 3000 epochs x 33 updates; sets the learning-rate schedule length
DENOISING="${DENOISING:-20}"        # DPPO Square default; paper Table 10 / Lift: 100. DPPO fine-tunes the last 10
FT_DENOISING=10                     # DPPO default ft_denoising_steps
ALPHA="${ALPHA:-1.0}"              # POSTBC posterior noise weight (paper Table 10, Square: 1)
ENSEMBLE_FROM="${ENSEMBLE_FROM:-}"  # optional: run directory whose finished ensemble is reused
SIGMA=0.05
THREADS="${THREADS:-8}"             # torch threads per process (8 was fastest in the speed test)
ENS_PARALLEL="${ENS_PARALLEL:-2}"   # ensemble members trained at the same time
N_ENVS="${N_ENVS:-50}"             # DPPO default; ~28 GiB RAM incl. file cache (GPU speed test, Nov 2026)
N_STEPS="${N_STEPS:-400}"          # decisions per environment per iteration (DPPO default)
N_ITR="${N_ITR:-211}"              # 211 = 15.12M training steps (seed runs), 421 = 30.24M (long run)
VAL_FREQ="${VAL_FREQ:-10}"          # every VAL_FREQ-th iteration is an evaluation round (no training)
SAVE_FREQ="${SAVE_FREQ:-10}"
# W&B is off unless WANDB_ENTITY and WANDB_PROJECT are set.
WANDB_ENTITY="${WANDB_ENTITY:-}"; WANDB_PROJECT="${WANDB_PROJECT:-}"
# Training environment steps: iterations that are not evaluation rounds x environments x decisions x 4 actions.
TRAIN_ITR=$(( N_ITR - (N_ITR + VAL_FREQ - 1) / VAL_FREQ ))
TRAIN_STEPS=$(( TRAIN_ITR * N_ENVS * N_STEPS * 4 ))
TD_TAG=""; [[ "$DENOISING" == 20 ]] || TD_TAG="_td$DENOISING"
A_TAG=""; [[ "$ALPHA" == 1.0 ]] || A_TAG="_a$ALPHA"
BASE="${BASE:-outputs/square_30demos_seed${SEED}${TD_TAG}${A_TAG}_$(( TRAIN_STEPS / 1000000 ))M}"; [[ "$BASE" = /* ]] || BASE="$ROOT/$BASE"

# Network architecture = DPPO's Square fine-tuning actor (cfg/robomimic/finetune/square/ft_ppo_diffusion_mlp.yaml).
DIFFUSION_ARCH=(--obs-dim 23 --action-dim 7 --time-dim 32 --mlp-dims 1024 1024 1024 --cond-mlp-dims 512 64)
ENSEMBLE_ARCH=(--obs-dim 23 --action-dim 7 --hidden-dim 1024)

RAW="$ROOT/data/square/mh/low_dim_v15.hdf5"
SELECTION="$ROOT/configs/square/demo_selection_30_seed42.json"
ENV_META="$ROOT/configs/square/env_meta_v15.json"
DPPO_CFG_DIR="$ROOT/external/dppo/cfg/robomimic/finetune/square"

fail() { echo "ERROR: $*" >&2; exit 1; }
log() { echo "[$(date '+%F %T')] $*"; }

for f in scripts/{select_robomimic_demos,convert_robomimic_to_dppo,train_dppo_bc_matched,train_postbc_ensemble_deterministic,train_dppo_postbc_deterministic_matched,train_dppo_sigma_bc_matched,summarize_dppo_eval}.py \
  external/dppo/script/run.py "$DPPO_CFG_DIR/ft_ppo_diffusion_mlp.yaml" "$RAW" "$SELECTION" "$ENV_META"; do
  [[ -f "$f" ]] || fail "Required file missing: $f (run scripts/setup_renku.sh first?)"
done
[[ "$DENOISING" =~ ^[0-9]+$ && "$DENOISING" -ge "$FT_DENOISING" ]] || fail "DENOISING must be an integer >= $FT_DENOISING"
[[ "$ALPHA" =~ ^[0-9]+(\.[0-9]+)?$ ]] || fail "ALPHA must be a non-negative number, e.g. 0.25"
if [[ -n "$ENSEMBLE_FROM" ]]; then
  [[ "$ENSEMBLE_FROM" = /* ]] || ENSEMBLE_FROM="$ROOT/$ENSEMBLE_FROM"
  [[ -f "$ENSEMBLE_FROM/data/train.npz" && -d "$ENSEMBLE_FROM/pretraining/ensemble" ]] \
    || fail "ENSEMBLE_FROM=$ENSEMBLE_FROM has no data/train.npz or pretraining/ensemble"
fi
for m in $METHODS; do [[ "$m" == bc || "$m" == postbc || "$m" == sigma_bc ]] || fail "Unknown method '$m' (supported: bc postbc sigma_bc)"; done

export PYTHONPATH="$ROOT/scripts:$ROOT/external/dppo${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" PYTHONUNBUFFERED=1
export DPPO_LOG_DIR="$BASE/dppo_log" DPPO_DATA_DIR="$BASE/dppo_data"   # only referenced by unused config defaults

# Fail before any work if the requested device is not usable; the line is also written to the pipeline log.
HARDWARE="$(python - "$DEVICE" <<'PY'
import os, sys, torch
from device_utils import resolve_device
device = resolve_device(sys.argv[1])
gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "none"
print(f"device={device} torch={torch.__version__} cuda={torch.version.cuda} gpu={gpu} cpus={os.cpu_count()}")
PY
)" || fail "Device check failed for DEVICE=$DEVICE"

if [[ "${1:-}" == --preflight-only ]]; then
  python -c "import shutil; free = shutil.disk_usage('$ROOT').free / 1024**3; print(f'Free disk: {free:.1f} GiB'); assert free > 5, 'less than 5 GiB free'"
  bash -n "$0"
  echo "Preflight passed: files present, syntax OK, $HARDWARE. Run directory would be: $BASE"
  exit 0
fi
[[ $# -eq 0 ]] || fail "Usage: bash scripts/run_square_experiment.sh [--preflight-only]"

# --- Run directory and settings record ---------------------------------------------------------------------------
mkdir -p "$BASE/logs"
SETTINGS="$(printf '%s\n' "seed=$SEED" "demo_seed=$DEMO_SEED" "num_demos=$NUM_DEMOS" "members=$MEMBERS" \
  "epochs=$EPOCHS" "batch=$BATCH" "max_updates=$MAX_UPDATES" "denoising_steps=$DENOISING" "alpha=$ALPHA" "sigma=$SIGMA" "device=$DEVICE" \
  "n_envs=$N_ENVS" "n_steps=$N_STEPS" "n_itr=$N_ITR" "val_freq=$VAL_FREQ" "save_freq=$SAVE_FREQ" \
  "diffusion_arch=${DIFFUSION_ARCH[*]}" "ensemble_arch=${ENSEMBLE_ARCH[*]}")"
if [[ -f "$BASE/experiment_settings.txt" ]]; then
  [[ "$(cat "$BASE/experiment_settings.txt")" == "$SETTINGS" ]] \
    || fail "$BASE was started with different settings (see experiment_settings.txt); use another BASE."
else
  [[ -z "$(find "$BASE" -mindepth 1 -maxdepth 1 ! -name logs -print -quit)" ]] || fail "Unrecognized content in $BASE"
  printf '%s\n' "$SETTINGS" > "$BASE/experiment_settings.txt"
  { git -C "$ROOT" rev-parse HEAD; git -C "$ROOT" status --porcelain --untracked-files=no; } > "$BASE/git_commit.txt"
fi
exec > >(tee -a "$BASE/logs/pipeline.log") 2>&1
log "Square pipeline started (code $(git -C "$ROOT" rev-parse --short HEAD), run directory $BASE)"
log "Hardware: $HARDWARE"
log "Seed $SEED, methods [$METHODS], DPPO: $N_ITR iterations ($TRAIN_ITR training) x $N_ENVS envs x $N_STEPS steps = $TRAIN_STEPS training environment steps per method"

# --- 1. Data -----------------------------------------------------------------------------------------------------
DATA="$BASE/data"; NPZ="$DATA/train.npz"; STATS="$DATA/normalization.npz"
if [[ ! -f "$DATA/.complete" ]]; then
  [[ ! -e "$DATA" ]] || fail "Partial data directory $DATA; move it away and rerun."
  mkdir -p "$DATA"
  log "Selecting $NUM_DEMOS demos (seed $DEMO_SEED) and converting them"
  python scripts/select_robomimic_demos.py --input "$RAW" --output "$DATA/selected.hdf5" --num-demos "$NUM_DEMOS" --seed "$DEMO_SEED"
  python scripts/convert_robomimic_to_dppo.py --source "$DATA/selected.hdf5" --output "$NPZ" --stats "$STATS" \
    --num-demos "$NUM_DEMOS" --obs-dim 23 --action-dim 7
  python - "$DATA/selected.json" "$SELECTION" "$NPZ" <<'PY'
import json, sys
import numpy as np
made, recorded = (json.load(open(p)) for p in sys.argv[1:3])
assert made["selected_demos"] == recorded["selected_demos"], "selected demos differ from the recorded selection"
assert made["total_transitions"] == recorded["total_transitions"], "transition count differs from the record"
with np.load(sys.argv[3]) as d:
    assert len(d["traj_lengths"]) == len(recorded["selected_demos"]) and d["traj_lengths"].sum() == len(d["states"])
print("Data matches", sys.argv[2])
PY
  touch "$DATA/.complete"
fi

# Optimizer updates a finished pretraining run must report: min(MAX_UPDATES, EPOCHS x updates per epoch).
EXPECTED_UPDATES="$(python - "$NPZ" "$BATCH" "$EPOCHS" "$MAX_UPDATES" <<'PY'
import math, sys
import numpy as np
with np.load(sys.argv[1]) as d:
    samples = int((d["traj_lengths"] - 4 + 1).sum())   # horizon 4, as in the trainers' StitchedSequenceDataset
batch, epochs, max_updates = map(int, sys.argv[2:])
print(min(max_updates, epochs * math.ceil(samples / batch)))
PY
)"

verify_pretraining() {  # checkpoint, history
  python - "$1" "$2" "$EXPECTED_UPDATES" <<'PY'
import json, sys, torch
ckpt = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
assert ckpt.get("optimizer_updates") == int(sys.argv[3]), (sys.argv[1], ckpt.get("optimizer_updates"), sys.argv[3])
assert isinstance(ckpt.get("ema"), dict)
json.load(open(sys.argv[2]))
PY
}

# --- 2. Ensemble ---------------------------------------------------------------------------------------------------
ENS="$BASE/pretraining/ensemble"; BOOT="$BASE/pretraining/bootstrap"
mkdir -p "$ENS" "$BOOT" "$BASE/logs/ensemble"
if [[ "$METHODS" == *postbc* && -n "$ENSEMBLE_FROM" ]]; then
  # Reuse a finished ensemble: identical training data, all members complete; existing files are never overwritten.
  python - "$ENSEMBLE_FROM/data/train.npz" "$NPZ" <<'PY' || fail "Training data of ENSEMBLE_FROM differs from this run"
import sys
import numpy as np
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
assert sorted(a.files) == sorted(b.files) and all(np.array_equal(a[k], b[k]) for k in a.files)
PY
  for i in $(seq 0 $((MEMBERS - 1))); do
    id="$(printf '%03d' "$i")"
    [[ -f "$ENS/member_$id.complete" ]] && continue
    src="$ENSEMBLE_FROM/pretraining"
    for f in "$src/ensemble/member_$id.pt" "$src/ensemble/member_${id}_history.json" "$src/ensemble/member_$id.complete" \
      "$src/bootstrap/member_$id.npz"; do [[ -f "$f" ]] || fail "ENSEMBLE_FROM is missing $f"; done
    [[ ! -e "$ENS/member_$id.pt" && ! -e "$BOOT/member_$id.npz" ]] || fail "Partial ensemble member $id in $ENS"
    cp "$src/ensemble/member_$id.pt" "$src/ensemble/member_${id}_history.json" "$ENS/"
    cp "$src/bootstrap/member_$id.npz" "$BOOT/"
    touch "$ENS/member_$id.complete"
  done
  log "Ensemble copied from $ENSEMBLE_FROM (training data identical)"
fi
if [[ "$METHODS" == *postbc* ]]; then
  train_member() {
    local i="$1" id; id="$(printf '%03d' "$1")"
    python scripts/train_postbc_ensemble_deterministic.py --dataset-path "$NPZ" --member "$i" --epochs "$EPOCHS" \
      --batch-size "$BATCH" --seed "$SEED" --threads "$THREADS" --device "$DEVICE" "${ENSEMBLE_ARCH[@]}" \
      --output-dir "$ENS" --bootstrap-dir "$BOOT" > "$BASE/logs/ensemble/member_$id.log" 2>&1
    [[ -f "$ENS/member_$id.pt" && -f "$ENS/member_${id}_history.json" && -f "$BOOT/member_$id.npz" ]]
    touch "$ENS/member_$id.complete"
  }
  todo=()
  for i in $(seq 0 $((MEMBERS - 1))); do
    id="$(printf '%03d' "$i")"
    [[ -f "$ENS/member_$id.complete" ]] && continue
    [[ ! -e "$ENS/member_$id.pt" && ! -e "$ENS/member_${id}_history.json" ]] \
      || fail "Partial ensemble member $id in $ENS; inspect it manually."
    # A bootstrap sample without a trained member means an interrupted run; keep it, but out of the way.
    [[ ! -e "$BOOT/member_$id.npz" ]] || mv "$BOOT/member_$id.npz" "$BOOT/member_$id.npz.interrupted.$(date +%s)"
    todo+=("$i")
  done
  # Train in groups of ENS_PARALLEL members and wait for each group explicitly.
  for ((g = 0; g < ${#todo[@]}; g += ENS_PARALLEL)); do
    pids=()
    for i in "${todo[@]:g:ENS_PARALLEL}"; do
      log "Ensemble member $(printf '%03d' "$i") started (log: logs/ensemble/member_$(printf '%03d' "$i").log)"
      train_member "$i" &
      pids+=("$!")
    done
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    (( status == 0 )) || fail "An ensemble member failed (see $BASE/logs/ensemble/)"
  done
  log "Ensemble complete ($MEMBERS members)"
fi

# --- 3. Diffusion policies ------------------------------------------------------------------------------------------
pretrain() {  # method
  local method="$1" out="$BASE/pretraining/$1" ckpt
  ckpt="$out/${method}_checkpoint.pt"
  if [[ -f "$out/.complete" ]]; then verify_pretraining "$ckpt" "$out/training_history.json"; return; fi
  [[ ! -e "$ckpt" && ! -e "$out/training_history.json" ]] || fail "Partial $method pretraining in $out; inspect it manually."
  log "Pretraining $method ($EPOCHS epochs)"
  local common=(--dataset-path "$NPZ" --epochs "$EPOCHS" --max-updates "$MAX_UPDATES" --batch-size "$BATCH"
    --denoising-steps "$DENOISING" --seed "$SEED" --threads "$THREADS" --device "$DEVICE" --output-dir "$out"
    "${DIFFUSION_ARCH[@]}")
  case "$method" in
    bc) python scripts/train_dppo_bc_matched.py "${common[@]}" > "$BASE/logs/pretrain_bc.log" 2>&1 ;;
    postbc) python scripts/train_dppo_postbc_deterministic_matched.py "${common[@]}" --ensemble-dir "$ENS" \
        --ensemble-size "$MEMBERS" --alpha "$ALPHA" > "$BASE/logs/pretrain_postbc.log" 2>&1 ;;
    # The sigma-BC trainer stops with an error unless it reaches exactly --max-updates, so it gets the number of
    # updates the epochs allow. In the real run this equals MAX_UPDATES (3000 x 33 = 99000); it only differs in
    # short tests with few EPOCHS.
    sigma_bc) python scripts/train_dppo_sigma_bc_matched.py "${common[@]}" --max-updates "$EXPECTED_UPDATES" \
        --sigma "$SIGMA" > "$BASE/logs/pretrain_sigma_bc.log" 2>&1 ;;
  esac || fail "$method pretraining failed (see $BASE/logs/pretrain_$method.log)"
  verify_pretraining "$ckpt" "$out/training_history.json"
  touch "$out/.complete"
  log "Pretraining $method complete"
}

# EMA weights for DPPO, checked against DPPO's Square actor. DPPO loads them with strict=False, so a missing or
# misnamed layer would otherwise stay randomly initialized without any error.
export_initialization() {  # method
  local src="$BASE/pretraining/$1/$1_checkpoint.pt" dst="$BASE/initialization/$1.pt"
  mkdir -p "$BASE/initialization"
  python - "$src" "$dst" <<'PY'
import sys
from pathlib import Path
import torch
from model.diffusion.mlp_diffusion import DiffusionMLP
src, dst = map(Path, sys.argv[1:])
ema = torch.load(src, map_location="cpu", weights_only=True)["ema"]
actor = DiffusionMLP(time_dim=32, mlp_dims=[1024, 1024, 1024], cond_mlp_dims=[512, 64], residual_style=True,
                     cond_dim=23, horizon_steps=4, action_dim=7).state_dict()
assert all(k.startswith("network.") for k in ema), "unexpected keys outside network.*"
ours = {k[len("network."):]: v for k, v in ema.items()}
assert ours.keys() == actor.keys(), sorted(set(ours) ^ set(actor))
assert all(ours[k].shape == actor[k].shape for k in actor), "shape mismatch with DPPO's Square actor"
if dst.exists():
    old = torch.load(dst, map_location="cpu", weights_only=True)["ema"]
    assert old.keys() == ema.keys() and all(torch.equal(old[k], ema[k]) for k in ema), f"{dst} differs from {src}"
else:
    with dst.open("xb") as f:
        torch.save({"ema": ema}, f)
print(f"Initialization OK: {dst} ({len(ours)} tensors match DPPO's Square actor)")
PY
}

for m in $METHODS; do pretrain "$m"; export_initialization "$m"; done

# --- 4. DPPO fine-tuning with built-in evaluation -----------------------------------------------------------------
LAST_ITR=$((N_ITR - 1))
for m in $METHODS; do
  FT="$BASE/finetuning/$m"
  if [[ -f "$FT/.complete" ]]; then log "DPPO $m already complete"; continue; fi
  [[ ! -e "$FT" ]] || fail "Partial DPPO run in $FT (DPPO cannot resume). Move it away, e.g. mv $FT $FT.interrupted, and rerun."
  args=(--config-path "$DPPO_CFG_DIR" --config-name ft_ppo_diffusion_mlp
    device="$DEVICE" seed="$SEED" denoising_steps="$DENOISING" ft_denoising_steps="$FT_DENOISING"
    base_policy_path="$BASE/initialization/$m.pt" robomimic_env_cfg_path="$ENV_META" normalization_path="$STATS"
    logdir="$FT" env.n_envs="$N_ENVS" train.n_steps="$N_STEPS" train.n_train_itr="$N_ITR"
    train.val_freq="$VAL_FREQ" train.save_model_freq="$SAVE_FREQ")
  if [[ -n "$WANDB_ENTITY" && -n "$WANDB_PROJECT" ]]; then
    args+=(wandb.entity="$WANDB_ENTITY" wandb.project="$WANDB_PROJECT" wandb.run="square_${m}_seed${SEED}")
    export WANDB_DIR="$BASE/logs"
  else
    args+=(wandb=null)
  fi
  (cd external/dppo && python script/run.py "${args[@]}" --cfg job --resolve) > "$BASE/logs/dppo_${m}_resolved.yaml"
  log "DPPO $m started: $N_ITR iterations (log: logs/dppo_$m.log)"
  (cd external/dppo && python script/run.py "${args[@]}") > "$BASE/logs/dppo_$m.log" 2>&1 \
    || fail "DPPO $m failed (see $BASE/logs/dppo_$m.log)"
  [[ -f "$FT/checkpoint/state_$LAST_ITR.pt" && -f "$FT/result.pkl" ]] || fail "DPPO $m finished without final checkpoint/results"
  # The summary lives inside the run directory (it moves with the run); results/ holds a copy of the latest one.
  python scripts/summarize_dppo_eval.py "$FT/result.pkl" "$FT/eval_summary.csv"
  mkdir -p "$BASE/results" && cp -f "$FT/eval_summary.csv" "$BASE/results/${m}_eval.csv"
  touch "$FT/.complete"
  log "DPPO $m complete"
done

log "SUCCESS: methods [$METHODS] complete. Evaluation curves: $BASE/results/"
