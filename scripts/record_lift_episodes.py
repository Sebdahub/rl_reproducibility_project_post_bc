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
parser.add_argument("--method", choices=["bc", "postbc"], required=True)
parser.add_argument("--postbc-checkpoint", default="outputs/postbc/lift_prototype_3000/postbc_checkpoint.pt")
parser.add_argument("--episodes", type=int, default=10)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--camera", default="agentview")
parser.add_argument("--resolution", type=int, default=256)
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
    render_offscreen=True,
    use_image_obs=False,
)

env = RobomimicLowdimWrapper(
    raw_env,
    normalization_path=str(
        ROOT / "data/dppo/robomimic/lift/normalization.npz"
    ),
    low_dim_keys=keys,
    render_hw=(args.resolution, args.resolution),
    render_camera_name=args.camera,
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
# For PostBC, export EMA weights in the same format as the BC evaluator.
# The pretrained diffusion architecture is identical.
if args.method == "postbc":
    checkpoint = torch.load(
        ROOT / args.postbc_checkpoint,
        map_location="cpu",
        weights_only=True,
    )
    # model.load_state_dict(checkpoint["ema"], strict=False)
    # DiffusionModel saves the policy as "network.*",
    # whereas DiffusionEval expects it as "actor.*".
    # Keep the original network weights.
    ema_weights = dict(checkpoint["ema"])

    # DiffusionEval also has a separate actor module.
    # Initialize it with the same pretrained PostBC weights.
    ema_weights.update({
        key.replace("network.", "actor.", 1): value
        for key, value in checkpoint["ema"].items()
        if key.startswith("network.")
    })
    result = model.load_state_dict(ema_weights, strict=True)
    print("Missing keys:", result.missing_keys)
    print("Unexpected keys:", result.unexpected_keys)

    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(
            "PostBC EMA checkpoint did not load completely!"
        )

    print("PostBC EMA weights loaded successfully.")

model.eval()

results = []
experiment = (
    "bc" if args.method == "bc"
    else "postbc_full_100x3000"
)

output_dir = ROOT / "results/videos/lift" / experiment
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / (
    f"recordings_seed{args.seed}_{args.episodes}episodes.csv"
)

for episode in range(args.episodes):
    seed = args.seed + episode
    torch.manual_seed(seed)
    np.random.seed(seed)

    video_path = output_dir / f"seed_{seed}.mp4"

    if video_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing video: {video_path}"
        )

    obs = env.reset(options={
        "seed": seed,
        "video_path": str(video_path),
    })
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

    # Finalize the MP4 before moving to the next episode.
    if env.video_writer is not None:
        env.video_writer.close()
        env.video_writer = None

    results.append({
        "video": str(video_path.relative_to(ROOT)),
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
        f"Reward: {total_reward:.1f} | "
        f"Video: {video_path.name}",
        flush=True,
    )

metadata = {
    "method": args.method,
    "episodes": args.episodes,
    "seed_start": args.seed,
    "seed_end": args.seed + args.episodes - 1,
    "max_episode_steps": 300,
    "success_measure": "robomimic_is_success_task_ever",
    "checkpoint": (
        "outputs/dppo_bc/lift_100steps/bc_ema_eval.pt"
        if args.method == "bc"
        else args.postbc_checkpoint
    ),
}

(output_dir / f"recording_metadata_seed{args.seed}.json").write_text(
    json.dumps(metadata, indent=2)
)

if output_path.exists():
    raise FileExistsError(
        f"Refusing to overwrite existing results: {output_path}"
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