#!/usr/bin/env bash
# Measure DPPO fine-tuning throughput (environment steps per hour) on Square, before planning real runs.
#
# Usage (from the repository root, after scripts/setup_renku.sh):
#   bash scripts/square_dppo_speedtest.sh
# Settings can be changed with environment variables, e.g.:
#   N_ENVS=8 DENOISING_STEPS=100 bash scripts/square_dppo_speedtest.sh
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

ROOT="$(pwd)"
[[ -f "$ROOT/scripts/setup_renku.sh" && -d "$ROOT/external/dppo" ]] \
  || { echo "ERROR: run from the repository root after scripts/setup_renku.sh" >&2; exit 1; }

OUT="$ROOT/outputs/square_speedtest"
RUN="envs${N_ENVS}_td${DENOISING_STEPS}_steps${N_STEPS}_$(date +%Y%m%d_%H%M%S)"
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
  device=cpu seed=42 wandb=null \
  env.n_envs="$N_ENVS" denoising_steps="$DENOISING_STEPS" \
  robomimic_env_cfg_path="$ROOT/configs/square/env_meta_v15.json" \
  logdir="$OUT/runs/$RUN" \
  train.n_train_itr="$N_ITR" train.n_steps="$N_STEPS" \
  train.val_freq=100000 +train.force_train=true \
  2>&1 | tee "$OUT/logs/$RUN.log"

# DPPO logs one line per iteration: "<itr>: step <total env steps> | ... | t:<seconds for this iteration>".
python - "$OUT/logs/$RUN.log" "$N_ENVS" "$N_STEPS" <<'EOF'
import re, sys
log, n_envs, n_steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rows = [(int(m[1]), float(m[2])) for m in re.finditer(r"step\s+(\d+) \|.*?\| t:\s*([\d.]+)", open(log).read())]
if not rows:
    sys.exit("No iteration lines found in the log; the run probably failed (see the log).")
per_itr = n_envs * n_steps * 4
print(f"\nIterations: {len(rows)}, environment steps per iteration: {per_itr}")
for i, (step, t) in enumerate(rows):
    print(f"  iteration {i}: {t:7.1f} s  -> {per_itr / t * 3600:12,.0f} env steps/hour")
later = rows[1:] or rows   # the first iteration includes start-up time
rate = per_itr * len(later) / sum(t for _, t in later) * 3600
print(f"Throughput (excluding iteration 0 if possible): {rate:,.0f} env steps/hour")
print(f"  -> 1M steps: {1e6 / rate:.1f} h, 10M steps: {1e7 / rate:.1f} h, 16M steps: {1.6e7 / rate:.1f} h")
EOF
