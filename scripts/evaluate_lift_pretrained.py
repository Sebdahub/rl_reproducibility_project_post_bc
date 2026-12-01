#!/usr/bin/env python3
# STATUS: diagnostic. Separate pretrained-policy evaluator, called by run_lift_pretrained_evaluations.sh.

# NOTE: Compatibility fix required in upstream DPPO
# --------------------------------------------------
# The pretrained evaluator uses DiffusionModel directly rather than
# DiffusionEval, which is used for fine-tuned policy evaluation.
#
# In external/dppo/model/diffusion/diffusion.py, DiffusionModel.forward()
# originally passed `deterministic=deterministic` to self.p_mean_var().
# However, p_mean_var() does not accept a `deterministic` argument,
# causing the following error during pretrained policy evaluation:
#
# TypeError: p_mean_var() got an unexpected keyword argument 'deterministic'
#
# FIX: Remove the line `deterministic=deterministic,` from the
# self.p_mean_var() call inside DiffusionModel.forward().
# Do NOT change the p_mean_var() function signature.
#
# This fixes the incompatible function call without changing the model
# architecture, pretrained weights, or diffusion sampling schedule.
# DDPM sampling remains stochastic and reproducible using fixed seeds.
#
# IMPORTANT: external/dppo/ is not tracked in our Git repository.
# Therefore, this fix must be reapplied when setting up a fresh
# upstream DPPO checkout, unless the upstream implementation is fixed.
#
# This fix was used for the 10 pretrained BC/POSTBC evaluations
# in the Lift demonstration-count ablation (k=1,...,5; seed=43).

"""Evaluate a trusted pretrained Lift BC/POSTBC EMA checkpoint; no training.

Matches scripts/evaluate_dppo_finetuned_safe.py environment, normalization,
rollout length, action chunking and episode seeds, but loads DiffusionModel
rather than fine-tuned DiffusionEval. Output is saved only to a new directory.
"""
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
sys.path.insert(0, str(ROOT / 'external' / 'dppo'))

from env.gym_utils.wrapper.robomimic_lowdim import RobomimicLowdimWrapper
from model.diffusion.mlp_diffusion import DiffusionMLP
from model.diffusion.diffusion import DiffusionModel


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--method', choices=('bc', 'postbc'), required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--episodes', type=int, default=50)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--threads', type=int, default=2)
    return p.parse_args()


def main():
    args = parse_args()
    if args.episodes < 1:
        raise ValueError('episodes must be positive')
    checkpoint = args.checkpoint.resolve()
    output_dir = args.output_dir.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if output_dir.exists():
        raise FileExistsError(f'Refusing to overwrite existing evaluation: {output_dir}')

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # These are trusted checkpoints produced by our own training scripts.
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if saved.get('optimizer_updates') != 21000:
        raise ValueError('Unexpected optimizer_updates in pretrained checkpoint')
    if 'ema' not in saved:
        raise ValueError('Pretrained checkpoint lacks EMA weights')
    cfg = saved.get('config', {})
    denoising_steps = int(cfg.get('denoising_steps', -1))
    if denoising_steps != 100:
        raise ValueError(f'Expected 100 denoising steps, found {denoising_steps}')

    network = DiffusionMLP(
        time_dim=16, mlp_dims=[512, 512, 512], residual_style=True,
        cond_dim=19, horizon_steps=4, action_dim=7,
    )
    model = DiffusionModel(
        network=network, horizon_steps=4, obs_dim=19, action_dim=7,
        denoising_steps=100, device='cpu', predict_epsilon=True,
        denoised_clip_value=1.0,
    )
    model.load_state_dict(saved['ema'], strict=True)
    model.eval()

    keys = ['robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos', 'object']
    ObsUtils.initialize_obs_modality_mapping_from_dict({'low_dim': keys})
    with (ROOT / 'configs/lift/env_meta_v15.json').open() as f:
        env_metadata = json.load(f)
    raw_env = EnvUtils.create_env_from_metadata(
        env_meta=env_metadata, render=False,
        render_offscreen=False, use_image_obs=False,
    )
    env = RobomimicLowdimWrapper(
        raw_env,
        normalization_path=str(ROOT / 'data/dppo/robomimic/lift/normalization.npz'),
        low_dim_keys=keys,
    )

    # Create the destination only after checkpoint and environment validation.
    output_dir.mkdir(parents=True, exist_ok=False)
    output_path = output_dir / f'evaluation_{args.episodes}episodes.csv'
    metadata = {
        'method': args.method,
        'checkpoint': str(checkpoint),
        'weight_source': 'ema',
        'policy_class': 'DiffusionModel',
        'optimizer_updates': saved['optimizer_updates'],
        'denoising_steps': denoising_steps,
        'episodes': args.episodes,
        'seed_start': args.seed,
        'seed_end': args.seed + args.episodes - 1,
        'max_episode_steps': 300,
        'action_chunk_size': 4,
        'success_measure': 'robomimic_is_success_task_ever',
        'normalization_path': str(ROOT / 'data/dppo/robomimic/lift/normalization.npz'),
    }
    (output_dir / 'evaluation_metadata.json').write_text(json.dumps(metadata, indent=2))

    fieldnames = ['episode', 'seed', 'success', 'total_reward', 'first_success_step']
    with output_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        successes = []
        rewards = []
        for ep in range(args.episodes):
            seed = args.seed + ep
            torch.manual_seed(seed)
            np.random.seed(seed)
            obs = env.reset(options={'seed': seed})
            success = False
            total_reward = 0.0
            first_success_step = None
            for step in range(0, 300, 4):
                state = torch.tensor(
                    obs['state'], dtype=torch.float32
                ).reshape(1, 1, 19)
                with torch.no_grad():
                    sample = model(cond={'state': state})
                actions = sample.trajectories[0].cpu().numpy()
                if actions.shape != (4, 7):
                    raise RuntimeError(f'Unexpected action chunk shape: {actions.shape}')
                for action_index, action in enumerate(actions):
                    obs, reward, done, info = env.step(action)
                    total_reward += float(reward)
                    if bool(env.env.is_success()['task']):
                        success = True
                        if first_success_step is None:
                            first_success_step = step + action_index + 1
            writer.writerow({
                'episode': ep + 1, 'seed': seed, 'success': int(success),
                'total_reward': total_reward,
                'first_success_step': first_success_step,
            })
            f.flush()
            successes.append(int(success))
            rewards.append(total_reward)
            print(
                f'Episode {ep+1}/{args.episodes} | Seed: {seed} | '
                f'Success: {success} | Reward: {total_reward:.1f}',
                flush=True,
            )

    print(f'Success rate: {np.mean(successes)*100:.1f}%', flush=True)
    print(f'Mean reward: {np.mean(rewards):.2f}', flush=True)
    print('Results saved to:', output_path, flush=True)
    # Marker only after all episodes and CSV have been saved successfully.
    (output_dir / '.complete').touch(exist_ok=False)


if __name__ == '__main__':
    main()
