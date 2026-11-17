#!/usr/bin/env bash
# Measure DPPO fine-tuning throughput (environment steps per hour) on Square, before planning real runs.
#
# Usage (from the repository root, after scripts/setup_renku.sh):
#   bash scripts/square_dppo_speedtest.sh
# Settings can be changed with environment variables, e.g.:
#   N_ENVS=8 DENOISING_STEPS=100 bash scripts/square_dppo_speedtest.sh
#   DEVICE=cuda:0 N_ENVS=50 THREADS=8 bash scripts/square_dppo_speedtest.sh   # networks on the GPU
#
# Uses DPPO's own pretrained Square checkpoint and normalization file (DPPO downloads both on the first run).
# Policy quality barely matters for speed; failed episodes run to the 400-step limit, which is the slow case.
# The policy is NOT one of ours, and the results are not experiment results: this only measures time.
set -euo pipefail

N_ENVS="${N_ENVS:-16}"                    # parallel simulations (DPPO default 50; Lift used 20)
DENOISING_STEPS="${DENOISING_STEPS:-20}"  # DPPO's Square checkpoint was trained with 20; our Lift policies used 100
N_ITR="${N_ITR:-4}"                       # PPO iterations; each = N_STEPS x N_ENVS x 4 environment steps
N_STEPS="${N_STEPS:-400}"                 # DPPO Square default
THREADS="${THREADS:-2}"                   # torch threads in the main process (Lift runs used 2)
DEVICE="${DEVICE:-cpu}"                   # cpu or cuda:N for the networks; simulation always runs on CPU

ROOT="$(pwd)"
[[ -f "$ROOT/scripts/setup_renku.sh" && -d "$ROOT/external/dppo" ]] \
  || { echo "ERROR: run from the repository root after scripts/setup_renku.sh" >&2; exit 1; }

OUT="$ROOT/outputs/square_speedtest"
RUN="${DEVICE//:/}_envs${N_ENVS}_td${DENOISING_STEPS}_steps${N_STEPS}_threads${THREADS}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT/logs"

echo "Run: $RUN  (log: outputs/square_speedtest/logs/$RUN.log)"
# cpu.max = "<quota> <period>": the session may use quota/period CPUs ("max" = no limit). nproc counts the
# cores the machine shows, which can be more than the session's share.
read -r cpu_quota cpu_period < /sys/fs/cgroup/cpu.max
if [[ "$cpu_quota" == max ]]; then cpu_share="no limit"; else cpu_share="$(( cpu_quota / cpu_period ))"; fi
echo "Cores visible: $(nproc)  CPU share of this session: $cpu_share  memory limit: $(( $(cat /sys/fs/cgroup/memory.max) / 1024 / 1024 )) MiB"

export DPPO_LOG_DIR="$OUT/dppo_log"     # DPPO's pretrained checkpoint is downloaded below this folder
export DPPO_DATA_DIR="$OUT/dppo_data"   # DPPO's normalization file is downloaded below this folder
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" PYTHONUNBUFFERED=1
# DPPO's packages (agent/, model/, env/, ...) are imported from its root folder (as in the Lift launchers).
export PYTHONPATH="$ROOT/external/dppo${PYTHONPATH:+:$PYTHONPATH}"

cd "$ROOT/external/dppo"
python script/run.py \
  --config-path "$ROOT/external/dppo/cfg/robomimic/finetune/square" \
  --config-name ft_ppo_diffusion_mlp \
  device="$DEVICE" seed=42 wandb=null \
  env.n_envs="$N_ENVS" denoising_steps="$DENOISING_STEPS" \
  robomimic_env_cfg_path="$ROOT/configs/square/env_meta_v15.json" \
  logdir="$OUT/runs/$RUN" \
  train.n_train_itr="$N_ITR" train.n_steps="$N_STEPS" \
  train.val_freq=100000 +train.force_train=true \
  2>&1 | tee "$OUT/logs/$RUN.log"

python "$ROOT/scripts/summarize_dppo_speedtest.py" "$OUT/logs/$RUN.log" "$N_ENVS" "$N_STEPS"
