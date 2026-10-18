import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import robomimic.utils.obs_utils as ObsUtils
import robomimic.utils.env_utils as EnvUtils

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/analysis/lift_initial_coverage"
OUT.mkdir(parents=True, exist_ok=True)

paths = {
    "BC": ROOT / "results/pretraining/lift/bc/evaluation_200episodes.csv",
    "PostBC": ROOT / "results/pretraining/lift/postbc_full_100x3000/evaluation_200episodes.csv",
}

keys = [
    "robot0_eef_pos",
    "robot0_eef_quat",
    "robot0_gripper_qpos",
    "object",
]
ObsUtils.initialize_obs_modality_mapping_from_dict({"low_dim": keys})

with open(ROOT / "configs/lift/env_meta_v15.json") as f:
    metadata = json.load(f)

env = EnvUtils.create_env_from_metadata(
    env_meta=metadata,
    render=False,
    render_offscreen=False,
    use_image_obs=False,
)

# Original expert demonstrations
expert_cubes = []
expert_relative = []

with h5py.File(ROOT / "data/lift/mh/lift_5_demos.hdf5", "r") as f:
    for name in ["demo_26", "demo_129", "demo_131", "demo_195", "demo_229"]:
        obs = f["data"][name]["obs"]
        cube = np.asarray(obs["object"][0, :3])
        eef = np.asarray(obs["robot0_eef_pos"][0])

        expert_cubes.append(cube)
        expert_relative.append(cube - eef)

expert_cubes = np.asarray(expert_cubes)
expert_relative = np.asarray(expert_relative)

# Existing evaluation outcomes
results = {}
for policy, path in paths.items():
    df = pd.read_csv(path)
    assert df["seed"].is_unique
    results[policy] = df.set_index("seed")

seeds = sorted(set(results["BC"].index) & set(results["PostBC"].index))
assert len(seeds) == 200, f"Expected 200 shared seeds, got {len(seeds)}"

rows = []

for seed in seeds:
    np.random.seed(int(seed))
    obs = env.reset()

    cube = np.asarray(obs["object"][:3])
    eef = np.asarray(obs["robot0_eef_pos"])
    relative = cube - eef

    cube_distances = np.linalg.norm(expert_cubes - cube, axis=1)
    relative_distances = np.linalg.norm(expert_relative - relative, axis=1)

    rows.append({
        "seed": seed,
        "cube_x": cube[0],
        "cube_y": cube[1],
        "cube_z": cube[2],
        "eef_x": eef[0],
        "eef_y": eef[1],
        "eef_z": eef[2],
        "cube_distance_cm": 100 * cube_distances.min(),
        "relative_distance_cm": 100 * relative_distances.min(),
        "bc_success": int(results["BC"].loc[seed, "success"]),
        "postbc_success": int(results["PostBC"].loc[seed, "success"]),
    })

df = pd.DataFrame(rows)
df.to_csv(OUT / "initial_state_coverage_200seeds.csv", index=False)

print("\nOverall success rates:")
print(df[["bc_success", "postbc_success"]].mean())

print("\nSeeds 42 and 44:")
print(df[df.seed.isin([42, 44])][[
    "seed", "cube_distance_cm", "relative_distance_cm",
    "bc_success", "postbc_success"
]].to_string(index=False))

# Equal-count distance bins, so each bin contains 50 seeds.
for distance_col, title, filename in [
    ("cube_distance_cm", "Initial cube distance", "success_vs_cube_distance.png"),
    ("relative_distance_cm", "Initial cube-to-EE distance", "success_vs_relative_distance.png"),
]:
    ranked = df.sort_values(distance_col).copy()
    ranked["bin"] = np.repeat(np.arange(4), 50)

    grouped = ranked.groupby("bin").agg(
        mean_distance=(distance_col, "mean"),
        bc_success=("bc_success", "mean"),
        postbc_success=("postbc_success", "mean"),
    )

    print(f"\n{title} (50 seeds per bin):")
    print(grouped.round(3).to_string())

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        grouped.mean_distance,
        100 * grouped.bc_success,
        marker="o",
        label="BC",
    )
    ax.plot(
        grouped.mean_distance,
        100 * grouped.postbc_success,
        marker="s",
        label="PostBC",
    )

    ax.set_xlabel("Mean nearest-expert distance (cm)")
    ax.set_ylabel("Success rate (%)")
    ax.set_title(f"{title} vs success rate")
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=180)
    plt.close(fig)

# Visualize the actual starting cube locations.
fig, ax = plt.subplots(figsize=(7, 6))

for policy, col, marker in [
    ("BC", "bc_success", "o"),
    ("PostBC", "postbc_success", "x"),
]:
    failed = df[df[col] == 0]
    ax.scatter(
        failed.cube_x,
        failed.cube_y,
        alpha=0.4,
        marker=marker,
        label=f"{policy} failures",
    )

ax.scatter(
    expert_cubes[:, 0],
    expert_cubes[:, 1],
    marker="*",
    s=220,
    color="black",
    label="Expert starts",
    zorder=5,
)

ax.set_xlabel("Initial cube X (m)")
ax.set_ylabel("Initial cube Y (m)")
ax.set_title("Initial cube positions and policy failures")
ax.legend()
ax.grid(alpha=0.25)
ax.set_aspect("equal", adjustable="box")

fig.tight_layout()
fig.savefig(OUT / "initial_cube_positions.png", dpi=180)
plt.close(fig)

print(f"\nSaved analysis to: {OUT}")
