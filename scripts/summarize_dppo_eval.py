"""Extract DPPO's built-in evaluation rounds from result.pkl into a CSV learning curve.

Usage: python scripts/summarize_dppo_eval.py <run dir>/result.pkl <output.csv>

DPPO stores one entry per iteration. Evaluation rounds (every val_freq-th iteration, deterministic sampling, no
training) carry "eval_success_rate"; "step" is the number of training environment steps taken before that round.
"""
import csv
import pickle
import sys
from pathlib import Path

result_path, output_path = Path(sys.argv[1]), Path(sys.argv[2])
with result_path.open("rb") as f:
    rows = pickle.load(f)

evals = [
    {
        "itr": r["itr"],
        "env_steps": r["step"],
        "success_rate": float(r["eval_success_rate"]),
        "avg_episode_reward": float(r["eval_episode_reward"]),
        "avg_best_reward": float(r["eval_best_reward"]),
    }
    for r in rows
    if "eval_success_rate" in r
]
if not evals:
    sys.exit(f"No evaluation rounds found in {result_path}")

if output_path.exists():
    sys.exit(f"Refusing to overwrite {output_path}")
output_path.parent.mkdir(parents=True, exist_ok=True)
with output_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(evals[0]))
    writer.writeheader()
    writer.writerows(evals)

for e in evals:
    print(f"itr {e['itr']:4d} | env steps {e['env_steps']:>10,} | success {e['success_rate']:.3f}")
print(f"Saved {len(evals)} evaluation rounds to {output_path}")
