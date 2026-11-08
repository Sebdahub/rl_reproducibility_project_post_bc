"""Summarize a DPPO fine-tuning log: time per iteration, split into simulation (rollout) and network training.

Usage: python scripts/summarize_dppo_speedtest.py <log file> <n_envs> <n_steps> [act_steps=4]

Reads DPPO's timestamped log lines:
  "... Number of finetuned parameters ..."   -> start of iteration 0
  "... approx_kl: ..."                       -> PPO update in progress (first one = rollout finished)
  "... <itr>: step <total> | ... | t:<sec>"  -> end of iteration
Rollout = start of iteration -> first approx_kl line. Update = first approx_kl line -> end of iteration.
(The first approx_kl line is printed after the first minibatch, so ~1 minibatch of update time counts as rollout.)
"""
import re
import sys
from datetime import datetime

log_path, n_envs, n_steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
act_steps = int(sys.argv[4]) if len(sys.argv) > 4 else 4
per_itr = n_envs * n_steps * act_steps

STAMP = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3})\]")
iterations, start, first_update = [], None, None
for line in open(log_path):
    m = STAMP.match(line)
    if not m:
        continue
    t = datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S,%f")
    if "Number of finetuned parameters" in line:
        start = t
    elif "approx_kl:" in line and first_update is None:
        first_update = t
    else:
        end = re.search(r"\d+: step\s+(\d+) \|.*\| t:\s*([\d.]+)", line)
        if end and start is not None:
            rollout = (first_update - start).total_seconds() if first_update else float("nan")
            update = (t - first_update).total_seconds() if first_update else float("nan")
            iterations.append((float(end[2]), rollout, update))
            start, first_update = t, None

if not iterations:
    sys.exit("No completed iterations found in the log; the run probably failed (see the log).")

print(f"\nIterations: {len(iterations)}, environment steps per iteration: {per_itr}")
for i, (total, rollout, update) in enumerate(iterations):
    print(f"  iteration {i}: {total:6.1f} s (simulation {rollout:6.1f} s, training {update:6.1f} s)"
          f"  -> {per_itr / total * 3600:10,.0f} env steps/hour")
later = iterations[1:] or iterations  # iteration 0 includes start-up time
rate = per_itr * len(later) / sum(total for total, _, _ in later) * 3600
sim_rate = per_itr * len(later) / sum(rollout for _, rollout, _ in later) * 3600
print(f"Throughput (excluding iteration 0 if possible): {rate:,.0f} env steps/hour")
print(f"  -> 1M steps: {1e6 / rate:.1f} h, 10M steps: {1e7 / rate:.1f} h, 16M steps: {1.6e7 / rate:.1f} h")
print(f"Simulation alone (if training took no time): {sim_rate:,.0f} env steps/hour")
