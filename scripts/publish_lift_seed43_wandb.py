#!/usr/bin/env python3
# STATUS: historical. Seed-43 W&B upload, superseded by publish_lift_three_seed.py.
"""Publish completed Lift seed-43 evaluation results to W&B."""

from pathlib import Path
import os
import numpy as np
import pandas as pd
import wandb

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"

ENTITY = "martin-soldani-the-university-of-sydney"
PROJECT = "postbc-robomimic-lift"

METHODS = ("bc", "postbc", "sigma_bc")
CHECKPOINTS = (0, 25, 50, 75, 99)
EPISODES = 50

rows = []
source_files = []

for k in range(1, 6):
    for method in METHODS:
        run_root = (
            EXPERIMENTS / "lift_sigma_bc_gpu_seed43_sigma0p1"
            if method == "sigma_bc"
            else EXPERIMENTS / "lift_demo_ablation_seed43"
        )

        for cp in CHECKPOINTS:
            ev = run_root / f"k{k}/evaluation/{method}/state_{cp}"
            csv = ev / "evaluation_50episodes.csv"

            if not (ev / ".complete").exists():
                raise RuntimeError(f"Incomplete evaluation: {ev}")

            df = pd.read_csv(csv)
            assert len(df) == EPISODES, csv
            assert {"success", "seed", "episode"}.issubset(df.columns), csv
            assert df["seed"].tolist() == list(range(42, 92)), csv

            success = pd.to_numeric(df["success"], errors="raise")
            assert success.isin([0, 1]).all(), csv

            rows.append({
                "k": k,
                "method": method,
                "checkpoint": cp,
                "env_steps": (cp + 1) * 24000,
                "success_pct": 100.0 * success.mean(),
                "successful_episodes": int(success.sum()),
                "episodes": len(df),
            })
            source_files.append((csv, k, method, cp))

result = pd.DataFrame(rows)
assert len(result) == 75

# Compute trapezoidal normalized AUC across the five DPPO checkpoints.
auc = {}
for (k, method), group in result.groupby(["k", "method"]):
    group = group.sort_values("env_steps")
    x = group["env_steps"].to_numpy()
    y = group["success_pct"].to_numpy()
    auc[(k, method)] = float(np.trapz(y, x) / (x[-1] - x[0]))

print("=== FINAL SUCCESS (%) ===")
print(result[result.checkpoint == 99].pivot(
    index="k", columns="method", values="success_pct"
).to_string())

print("\n=== NORMALIZED CHECKPOINT AUC (%) ===")
for k in range(1, 6):
    print(f"k={k}: " + ", ".join(
        f"{method}={auc[(k, method)]:.2f}"
        for method in METHODS
    ))

# Never silently upload to offline mode.
os.environ["WANDB_MODE"] = "online"

run = wandb.init(
    entity=ENTITY,
    project=PROJECT,
    name="lift-seed43-bc-postbc-sigmabc-comparison",
    job_type="analysis",
    tags=["lift", "seed43", "bc", "postbc", "sigma-bc", "gpu"],
    config={
        "task": "Robomimic Lift",
        "training_seed": 43,
        "demonstration_selection_seed": 42,
        "evaluation_seed_start": 42,
        "evaluation_seed_end": 91,
        "sigma_bc_sigma": 0.1,
        "postbc_alpha": 0.5,
        "postbc_ensemble_size": 10,
        "pretraining_updates": 21000,
        "dppo_iterations": 100,
        "dppo_environments": 20,
        "evaluation_episodes_per_checkpoint": 50,
        "hardware_note": (
            "Historical BC/POSTBC DPPO on CPU; sigma-BC DPPO on GPU. "
            "Sigma-BC k=1 pretraining checkpoint reused from CPU."
        ),
    },
)

run.define_metric("env_steps")
run.define_metric("lift/*", step_metric="env_steps")

# One step per checkpoint, all 15 curves logged together.
for cp in CHECKPOINTS:
    subset = result[result.checkpoint == cp]
    payload = {"env_steps": (cp + 1) * 24000}

    for row in subset.itertuples():
        payload[f"lift/k{row.k}/{row.method}_success_pct"] = row.success_pct

    run.log(payload)

# Record summary metrics for easy comparison.
for k in range(1, 6):
    for method in METHODS:
        subset = result[
            (result.k == k) & (result.method == method)
        ]
        run.summary[f"k{k}/{method}/final_success_pct"] = float(
            subset[subset.checkpoint == 99]["success_pct"].iloc[0]
        )
        run.summary[f"k{k}/{method}/normalized_auc_pct"] = auc[(k, method)]

# W&B Table for all 75 evaluation points.
run.log({
    "evaluation_summary": wandb.Table(dataframe=result)
})

# Preserve original per-episode results as a W&B Artifact.
artifact = wandb.Artifact(
    "lift-seed43-three-method-evaluations",
    type="evaluation",
    description=(
        "Original per-episode evaluation CSVs for BC, "
        "deterministic POSTBC and sigma-BC, k=1..5, seed 43."
    ),
)

for csv, k, method, cp in source_files:
    artifact.add_file(
        str(csv),
        name=f"k{k}/{method}/state_{cp}/evaluation_50episodes.csv"
    )

run.log_artifact(artifact)
url = run.url
run.finish()

print("\nUPLOAD COMPLETED")
print("W&B run:", url)
