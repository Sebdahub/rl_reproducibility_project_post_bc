import argparse
import csv
from pathlib import Path

import wandb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["bc", "postbc"], required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--project", default="postbc-robomimic-lift")
    parser.add_argument("--entity", default="martin-soldani-the-university-of-sydney")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # PPO checkpoint iteration -> cumulative environment transitions.
    # 20 environments * 300 decisions * 4 action steps = 24,000.
    checkpoints = [0, 25, 50, 75, 99]
    steps_per_iteration = 20 * 300 * 4

    run = wandb.init(
        project=args.project,
        entity=args.entity,
        name=f"{args.method}-ppo-20envs-overnight-seed{args.seed}",
        job_type="finetuning-evaluation",
        config={
            "method": args.method,
            "seed": args.seed,
            "n_envs": 20,
            "rollout_decisions": 300,
            "action_chunk_size": 4,
            "ppo_iterations": 100,
            "ppo_update_epochs": 10,
            "denoising_steps": 100,
            "ft_denoising_steps": 10,
            "experiment_type": "overnight_pilot",
        },
    )

    wandb.define_metric("eval/env_steps")
    wandb.define_metric("eval/success_percent", step_metric="eval/env_steps")
    wandb.define_metric("eval/mean_reward", step_metric="eval/env_steps")

    for iteration in checkpoints:
        csv_path = args.results_dir / f"evaluation_state_{iteration}.csv"

        if not csv_path.exists():
            raise FileNotFoundError(f"Missing evaluation: {csv_path}")

        with csv_path.open(newline="") as f:
            rows = list(csv.DictReader(f))

        if not rows:
            raise ValueError(f"No evaluation episodes in {csv_path}")

        successes = sum(int(float(row["success"])) for row in rows)
        success_percent = 100.0 * successes / len(rows)
        mean_reward = sum(float(row["total_reward"]) for row in rows) / len(rows)

        env_steps = (iteration + 1) * steps_per_iteration

        wandb.log({
            "eval/env_steps": env_steps,
            "eval/success_percent": success_percent,
            "eval/mean_reward": mean_reward,
        })

        print(
            f"Iteration {iteration:3d} | "
            f"Steps {env_steps:>8,d} | "
            f"Success {success_percent:5.1f}% | "
            f"Mean reward {mean_reward:.2f}"
        )

    print(f"\nW&B run: {run.url}")
    wandb.finish()


if __name__ == "__main__":
    main()
