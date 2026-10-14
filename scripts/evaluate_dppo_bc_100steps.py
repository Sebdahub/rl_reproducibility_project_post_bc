import json
import sys
from pathlib import Path

import numpy as np
import torch
import robomimic.utils.obs_utils as ObsUtils
import robomimic.utils.env_utils as EnvUtils

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external/dppo"))

from env.gym_utils.wrapper.robomimic_lowdim import RobomimicLowdimWrapper
from model.diffusion.mlp_diffusion import DiffusionMLP
from model.diffusion.diffusion_eval import DiffusionEval

torch.manual_seed(42)
np.random.seed(42)

keys = [
    "robot0_eef_pos",
    "robot0_eef_quat",
    "robot0_gripper_qpos",
    "object",
]

ObsUtils.initialize_obs_modality_mapping_from_dict({"low_dim": keys})

with open(ROOT / "configs/lift/env_meta_v15.json") as f:
    metadata = json.load(f)

raw_env = EnvUtils.create_env_from_metadata(
    env_meta=metadata,
    render=False,
    render_offscreen=False,
    use_image_obs=False,
)

env = RobomimicLowdimWrapper(
    raw_env,
    normalization_path=str(
        ROOT / "data/dppo/robomimic/lift/normalization.npz"
    ),
    low_dim_keys=keys,
)

network = DiffusionMLP(
    time_dim=16,
    mlp_dims=[512, 512, 512],
    residual_style=True,
    cond_dim=19,
    horizon_steps=4,
    action_dim=7,
)

model = DiffusionEval(
    network=network,
    network_path=str(ROOT / "outputs/dppo_bc/lift_100steps/bc_ema_eval.pt"),
    ft_denoising_steps=0,
    horizon_steps=4,
    obs_dim=19,
    action_dim=7,
    denoising_steps=100,
    device="cpu",
    predict_epsilon=True,
    denoised_clip_value=1.0,
)
model.eval()

import csv

results = []
output_path = ROOT / "outputs/dppo_bc/lift_100steps/evaluation_10episodes.csv"

for episode in range(10):
    seed = 42 + episode
    torch.manual_seed(seed)
    np.random.seed(seed)

    obs = env.reset(options={"seed": seed})
    success = False
    total_reward = 0.0
    first_success_step = None

    for step in range(0, 300, 4):
        state = torch.tensor(
            obs["state"], dtype=torch.float32
        ).reshape(1, 1, 19)

        with torch.no_grad():
            actions = model(
                cond={"state": state},
                deterministic=True,
            ).trajectories[0].cpu().numpy()

        for action_index, action in enumerate(actions):
            obs, reward, done, info = env.step(action)
            total_reward += float(reward)

            if reward >= 1:
                success = True
                if first_success_step is None:
                    first_success_step = step + action_index + 1

    results.append({
        "episode": episode + 1,
        "seed": seed,
        "success": int(success),
        "total_reward": total_reward,
        "first_success_step": first_success_step,
    })

    print(
        f"Episode {episode + 1:2d}/10 | "
        f"Seed: {seed} | "
        f"Success: {success} | "
        f"Reward: {total_reward:.1f}",
        flush=True,
    )

with open(output_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

success_rate = np.mean([r["success"] for r in results])
mean_reward = np.mean([r["total_reward"] for r in results])

print("\nEvaluation complete!")
print(f"Success rate: {success_rate:.1%}")
print(f"Mean reward: {mean_reward:.2f}")
print("Results saved to:", output_path)