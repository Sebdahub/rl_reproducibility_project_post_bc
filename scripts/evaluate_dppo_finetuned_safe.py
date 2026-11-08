import argparse
import csv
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

parser = argparse.ArgumentParser()
# Only recorded in evaluation_metadata.json; it does not change how the checkpoint is evaluated.
parser.add_argument("--method", choices=["bc", "sigma_bc", "postbc"], required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--episodes", type=int, default=1)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--output-dir", required=True)
args = parser.parse_args()

torch.set_num_threads(2)
torch.manual_seed(args.seed)
np.random.seed(args.seed)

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
    network_path=str(ROOT / args.checkpoint),
    ft_denoising_steps=10,
    horizon_steps=4,
    obs_dim=19,
    action_dim=7,
    denoising_steps=100,
    device="cpu",
    predict_epsilon=True,
    denoised_clip_value=1.0,
)

assert hasattr(model, "actor_ft"), "Fine-tuned actor not loaded"

model.eval()

results = []
output_dir = Path(args.output_dir).resolve()

if output_dir.exists():
    raise SystemExit(f"Refusing to overwrite existing directory: {output_dir}")

output_dir.mkdir(parents=True, exist_ok=False)

output_path = output_dir / f"evaluation_{args.episodes}episodes.csv"

for episode in range(args.episodes):
    seed = args.seed + episode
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

            if bool(env.env.is_success()["task"]):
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
        f"Episode {episode + 1:2d}/{args.episodes} | "
        f"Seed: {seed} | "
        f"Success: {success} | "
        f"Reward: {total_reward:.1f}",
        flush=True,
    )

metadata = {
    "method": args.method,
    "episodes": args.episodes,
    "seed_start": args.seed,
    "seed_end": args.seed + args.episodes - 1,
    "max_episode_steps": 300,
    "success_measure": "robomimic_is_success_task_ever",
    # Earlier versions wrote a fixed, wrong path here for --method bc (the evaluated checkpoint was always
    # args.checkpoint); success results were not affected.
    "checkpoint": args.checkpoint,
}

(output_dir / "evaluation_metadata.json").write_text(
    json.dumps(metadata, indent=2)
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