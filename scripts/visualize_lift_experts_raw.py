import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
data = np.load(ROOT / "data/dppo/robomimic/lift/train.npz")

normalization = np.load(
    ROOT / "data/dppo/robomimic/lift/normalization.npz"
)
states_normalized = data["states"]
states = (
    (states_normalized + 1) / 2
    * (normalization["obs_max"] - normalization["obs_min"])
    + normalization["obs_min"]
)
lengths = data["traj_lengths"]

# Observations in train.npz are stored in the original state space.
eef = states[:, 0:3]
cube = states[:, 9:12]
relative = states[:, 16:19]

output_dir = ROOT / "results/visualizations/lift"
output_dir.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(1, 3, figsize=(17, 5))

start = 0
for i, length in enumerate(lengths):
    end = start + length
    eef_traj = eef[start:end]
    cube_traj = cube[start:end]

    label = f"Expert {i+1} ({length} steps)"

    axes[0].plot(
        eef_traj[:, 0], eef_traj[:, 1],
        label=label, linewidth=1.5
    )
    axes[0].scatter(
        cube_traj[0, 0], cube_traj[0, 1],
        marker="s", s=90
    )

    axes[1].plot(
        np.arange(length),
        np.linalg.norm(eef_traj - cube_traj, axis=1),
        label=label
    )

    axes[2].plot(
        cube_traj[:, 0], cube_traj[:, 1],
        label=label, linewidth=1.5
    )
    axes[2].scatter(
        cube_traj[0, 0], cube_traj[0, 1],
        marker="o", s=40
    )

    print(
        f"Expert {i+1}: "
        f"initial cube xyz={np.round(cube_traj[0], 4)}, "
        f"initial EE xyz={np.round(eef_traj[0], 4)}, "
        f"min EE-cube distance="
        f"{np.linalg.norm(eef_traj-cube_traj, axis=1).min():.4f}"
    )

    start = end

axes[0].set_title("End-effector XY trajectories")
axes[0].set_xlabel("X (m)")
axes[0].set_ylabel("Y (m)")
axes[0].axis("equal")
axes[0].legend(fontsize=8)

axes[1].set_title("End-effector to cube distance")
axes[1].set_xlabel("Timestep")
axes[1].set_ylabel("Distance (m)")
axes[1].legend(fontsize=8)

axes[2].set_title("Cube XY trajectories")
axes[2].set_xlabel("X (m)")
axes[2].set_ylabel("Y (m)")
axes[2].axis("equal")
axes[2].legend(fontsize=8)

for ax in axes:
    ax.grid(alpha=0.3)

fig.tight_layout()

output_path = output_dir / "five_expert_trajectories_raw.png"

if output_path.exists():
    raise FileExistsError(f"Refusing to overwrite {output_path}")

fig.savefig(output_path, dpi=180)
print(f"Saved visualization: {output_path}")
