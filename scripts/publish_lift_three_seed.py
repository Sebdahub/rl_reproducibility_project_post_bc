from pathlib import Path
from collections import defaultdict
import csv
import os
import statistics as stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys

ROOT = Path(__file__).resolve().parent.parent / "results" / "lift" / "three_seed"
DEST = ROOT / "wandb_publication"
DEST.mkdir(parents=True, exist_ok=True)

PROJECT = "postbc-robomimic-lift"
ENTITY = "martin-soldani-the-university-of-sydney"
NAME = "all_43_44_45_ablations_ckpt0_25_50_75_99"

SEEDS = (43, 44, 45)
METHODS = ("bc", "postbc", "sigma_bc")
CKPTS = (0, 25, 50, 75, 99)
KS = range(1, 6)

def read_csv(filename):
    with (ROOT / filename).open(newline="") as f:
        return list(csv.DictReader(f))

def write_csv(filename, rows):
    if not rows:
        raise ValueError(f"No rows for {filename}")
    path = DEST / filename
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path

def auc(values):
    return sum(
        (CKPTS[i+1] - CKPTS[i]) *
        (values[i] + values[i+1]) / 2
        for i in range(len(CKPTS)-1)
    ) / (CKPTS[-1] - CKPTS[0])

def save_plot(filename):
    plt.tight_layout()
    plt.savefig(DEST / filename, dpi=200)
    plt.close()

def plot_style():
    plt.grid(alpha=0.25)
    plt.ylim(0, 105)
    plt.yticks(range(0, 101, 10))

episodes = read_csv("all_episode_results.csv")
raw = read_csv("checkpoint_summary_by_seed.csv")

assert len(episodes) == 11250, len(episodes)
assert len(raw) == 225, len(raw)

records = {}
for r in raw:
    key = (
        int(r["training_seed"]),
        int(r["num_demos"]),
        r["method"],
        int(r["checkpoint"])
    )
    if key in records:
        raise ValueError(f"Duplicate checkpoint: {key}")
    records[key] = {
        "success": 100 * float(r["success_rate"]),
        "reward": float(r["mean_reward"]),
    }

expected = {
    (seed, k, method, t)
    for seed in SEEDS for k in KS
    for method in METHODS for t in CKPTS
}
assert set(records) == expected, "Checkpoint coverage mismatch"

def metric(seed, k, method, t, name="success"):
    return records[(seed, k, method, t)][name]

def aggregate(k, method, t, name="success"):
    values = [metric(s, k, method, t, name) for s in SEEDS]
    return stats.mean(values), stats.stdev(values)

# -------------------------------------------------------
# Filterable tables
# -------------------------------------------------------

checkpoint_rows = []
auc_rows = []
mean_rows = []

for seed in SEEDS:
    for k in KS:
        for method in METHODS:
            rates = []
            for t in CKPTS:
                success = metric(seed, k, method, t)
                reward = metric(seed, k, method, t, "reward")
                rates.append(success)
                checkpoint_rows.append({
                    "training_seed": seed,
                    "num_demos": k,
                    "method": method,
                    "checkpoint": t,
                    "success_percent": success,
                    "mean_reward": reward,
                })

            auc_rows.append({
                "training_seed": seed,
                "num_demos": k,
                "method": method,
                "auc_percent": auc(rates),
                "pretrained_success_percent": rates[0],
                "final_success_percent": rates[-1],
                "improvement_pp": rates[-1] - rates[0],
            })

for k in KS:
    for method in METHODS:
        for t in CKPTS:
            mean, sd = aggregate(k, method, t)
            reward_mean, reward_sd = aggregate(
                k, method, t, "reward"
            )
            mean_rows.append({
                "num_demos": k,
                "method": method,
                "checkpoint": t,
                "n_training_seeds": 3,
                "mean_success_percent": mean,
                "sd_success_pp": sd,
                "mean_reward": reward_mean,
                "sd_mean_reward": reward_sd,
            })

write_csv("checkpoint_by_seed.csv", checkpoint_rows)
write_csv("auc_by_seed.csv", auc_rows)
write_csv("checkpoint_mean_sd.csv", mean_rows)

# -------------------------------------------------------
# 1. Mean learning curves: five plots
# -------------------------------------------------------

for k in KS:
    plt.figure(figsize=(9, 5.5))

    for method in METHODS:
        means = []
        sds = []

        for t in CKPTS:
            m, sd = aggregate(k, method, t)
            means.append(m)
            sds.append(sd)

        line, = plt.plot(
            CKPTS, means, marker="o",
            linewidth=2, label=method.upper()
        )

        plt.fill_between(
            CKPTS,
            [max(0, m-s) for m, s in zip(means, sds)],
            [min(100, m+s) for m, s in zip(means, sds)],
            color=line.get_color(),
            alpha=0.15
        )

    plt.title(f"Lift | k={k} | Three-seed mean ± SD")
    plt.xlabel("DPPO checkpoint")
    plt.ylabel("Success rate (%)")
    plt.xticks(CKPTS)
    plt.legend()
    plot_style()
    save_plot(f"mean_sd_k{k}.png")

# -------------------------------------------------------
# 2. Individual seed trajectories: five plots
# -------------------------------------------------------

for k in KS:
    fig, axes = plt.subplots(
        1, 3, figsize=(15, 4.5), sharey=True
    )

    for ax, seed in zip(axes, SEEDS):
        for method in METHODS:
            rates = [
                metric(seed, k, method, t)
                for t in CKPTS
            ]
            ax.plot(
                CKPTS, rates,
                marker="o", linewidth=2,
                label=method.upper()
            )

        ax.set_title(f"Seed {seed}")
        ax.set_xlabel("DPPO checkpoint")
        ax.set_xticks(CKPTS)
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.25)

    axes[0].set_ylabel("Success rate (%)")
    axes[-1].legend(loc="lower right")
    fig.suptitle(f"Lift | k={k} | Individual seeds")
    save_plot(f"individual_seeds_k{k}.png")

# -------------------------------------------------------
# 3. Cross-demonstration comparisons: four plots
# -------------------------------------------------------

def cross_k_plot(filename, title, value_fn, ylabel):
    plt.figure(figsize=(9, 5.5))

    for method in METHODS:
        values = [value_fn(k, method) for k in KS]
        plt.plot(
            list(KS), values,
            marker="o", linewidth=2,
            label=method.upper()
        )

    plt.title(title)
    plt.xlabel("Number of demonstrations (k)")
    plt.ylabel(ylabel)
    plt.xticks(list(KS))
    plt.grid(alpha=0.25)
    plt.legend()
    save_plot(filename)

cross_k_plot(
    "pretrained_t0.png",
    "Lift | Initial policy success (t=0)",
    lambda k, m: aggregate(k, m, 0)[0],
    "Success rate (%)"
)

cross_k_plot(
    "final_t99.png",
    "Lift | Final policy success (t=99)",
    lambda k, m: aggregate(k, m, 99)[0],
    "Success rate (%)"
)

def mean_auc(k, method):
    return stats.mean(
        auc([metric(seed, k, method, t) for t in CKPTS])
        for seed in SEEDS
    )

cross_k_plot(
    "learning_auc.png",
    "Lift | Normalized learning-curve AUC",
    mean_auc,
    "Normalized AUC (%)"
)

cross_k_plot(
    "improvement_t0_t99.png",
    "Lift | Fine-tuning improvement",
    lambda k, m: aggregate(k, m, 99)[0]
                 - aggregate(k, m, 0)[0],
    "Success-rate improvement (percentage points)"
)

# -------------------------------------------------------
# 4. Verify files before uploading
# -------------------------------------------------------

pngs = sorted(DEST.glob("*.png"))
assert len(pngs) == 14, len(pngs)

# Generate all local tables and figures by default.
# Uploading to W&B requires an explicit --upload flag.
# Authentication uses WANDB_API_KEY or an existing `wandb login`.
if "--upload" not in sys.argv:
    print(f"Generated local publication outputs in {DEST}")
    print("No W&B upload performed. Use --upload to publish a new run.")
    sys.exit(0)

import wandb

run = wandb.init(
    entity=ENTITY,
    project=PROJECT,
    name=NAME,
    group="lift_multiseed_ablations",
    job_type="analysis",
    tags=[
        "lift", "multiseed",
        "seed43", "seed44", "seed45",
        "bc", "postbc", "sigma_bc",
        "checkpoint_analysis",
    ],
    config={
        "training_seeds": list(SEEDS),
        "methods": list(METHODS),
        "demonstration_counts": list(KS),
        "checkpoints": list(CKPTS),
        "episodes_per_evaluation": 50,
        "n_evaluations": 225,
        "n_episodes": 11250,
        "auc_method": "normalized_trapezoidal",
        "uncertainty": "sample SD across training seeds",
    },
)

try:
    # Filterable tables.
    def upload_table(name, rows):
        columns = list(rows[0])
        table = wandb.Table(
            columns=columns,
            data=[[r[c] for c in columns] for r in rows]
        )
        wandb.log({f"tables/{name}": table})

    upload_table("checkpoint_by_seed", checkpoint_rows)
    upload_table("auc_by_seed", auc_rows)
    upload_table("checkpoint_mean_sd", mean_rows)

    # All episode-level observations, also filterable.
    episode_columns = [
        "training_seed", "num_demos", "method",
        "checkpoint", "episode", "seed",
        "success", "total_reward", "first_success_step"
    ]
    episode_data = []
    for r in episodes:
        episode_data.append([
            int(r["training_seed"]),
            int(r["num_demos"]),
            r["method"],
            int(r["checkpoint"]),
            int(r["episode"]),
            int(r["seed"]),
            int(r["success"]),
            float(r["total_reward"]),
            int(r["first_success_step"])
            if r["first_success_step"] not in ("", "None", "nan")
            else None,
        ])

    wandb.log({
        "tables/all_evaluation_episodes": wandb.Table(
            columns=episode_columns,
            data=episode_data,
        )
    })

    # Organized plots in the W&B workspace.
    for path in pngs:
        if path.name.startswith("mean_sd_"):
            category = "plots/mean_learning_curves"
        elif path.name.startswith("individual_seeds_"):
            category = "plots/individual_seeds"
        else:
            category = "plots/cross_k_comparisons"

        wandb.log({
            f"{category}/{path.stem}": wandb.Image(str(path))
        })

    # Summary metrics for W&B run filtering.
    for k in KS:
        for method in METHODS:
            prefix = f"k{k}/{method}"
            run.summary[f"{prefix}/t0_success"] = aggregate(
                k, method, 0
            )[0]
            run.summary[f"{prefix}/t99_success"] = aggregate(
                k, method, 99
            )[0]
            run.summary[f"{prefix}/auc"] = mean_auc(k, method)

    # Versioned results artifact.
    artifact = wandb.Artifact(
        name=NAME,
        type="analysis",
        description=(
            "Robomimic Lift three-seed checkpoint analysis "
            "for BC, POSTBC and sigma-BC."
        ),
        metadata={
            "training_seeds": list(SEEDS),
            "evaluation_count": 225,
            "episode_count": 11250,
            "plot_count": len(pngs),
        },
    )

    for path in sorted(DEST.iterdir()):
        if path.suffix in (".csv", ".png"):
            artifact.add_file(str(path))

    artifact.add_file(
        str(ROOT / "all_episode_results.csv"),
        name="all_episode_results.csv"
    )

    run.log_artifact(artifact, aliases=["latest"])
    artifact.wait()

    print("\n===== W&B PUBLICATION COMPLETE =====")
    print("Run:", run.url)
    print("Run name:", NAME)
    print("Plots:", len(pngs))
    print("Checkpoint rows:", len(checkpoint_rows))
    print("AUC rows:", len(auc_rows))
    print("Episode rows:", len(episode_data))
    print("Artifact:", artifact.name)

finally:
    wandb.finish()
