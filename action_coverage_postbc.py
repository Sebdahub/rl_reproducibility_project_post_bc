#!/usr/bin/env python3
"""
Compare BC and POSTBC action coverage on held-out expert observations.

For each held-out observation, sample K action chunks from a pretrained diffusion
policy. Measure the distance from the expert action chunk to its nearest generated
chunk (lower = better expert-action coverage). Also measure generated-sample
diversity (higher = more diverse samples).

The held-out NPZ must be prepared in the same format and with the same action /
observation normalization as the dataset used to train the policies.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external" / "dppo"))

from agent.dataset.sequence import StitchedSequenceDataset
from model.diffusion.mlp_diffusion import DiffusionMLP
from model.diffusion.diffusion import DiffusionModel


def load_policy(checkpoint_path, device="cpu"):
    checkpoint_path = Path(checkpoint_path)
    saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = saved.get("config", {})
    obs_dim = int(cfg.get("obs_dim", 19))
    action_dim = int(cfg.get("action_dim", 7))
    horizon = 4
    denoising_steps = int(cfg.get("denoising_steps", 100))
    mlp_dims = cfg.get("mlp_dims", [512, 512, 512])
    time_dim = int(cfg.get("time_dim", 16))
    cond_mlp_dims = cfg.get("cond_mlp_dims", None)

    network = DiffusionMLP(
        action_dim=action_dim,
        horizon_steps=horizon,
        cond_dim=obs_dim,
        time_dim=time_dim,
        mlp_dims=mlp_dims,
        cond_mlp_dims=cond_mlp_dims,
        residual_style=True,
    )
    model = DiffusionModel(
        network=network,
        horizon_steps=horizon,
        obs_dim=obs_dim,
        action_dim=action_dim,
        denoising_steps=denoising_steps,
        predict_epsilon=True,
        denoised_clip_value=1.0,
        device=device,
    )
    weights = saved.get("ema", saved.get("model"))
    if weights is None:
        raise ValueError(f"{checkpoint_path} has neither 'ema' nor 'model' weights")
    model.load_state_dict(weights, strict=True)
    model.eval()
    return model, obs_dim, action_dim


def sample_chunks(model, state, n_samples, device):
    """Return (n_samples, horizon, action_dim) samples for one observation."""
    condition = {"state": state.reshape(1, 1, -1).to(device)}
    chunks = []
    with torch.no_grad():
        for _ in range(n_samples):
            result = model(cond=condition)
            chunk = result.trajectories[0].detach().cpu().numpy()
            chunks.append(chunk)
    return np.asarray(chunks)


def rms_distance(a, b):
    # RMS over time and action dimensions; comparable across chunk dimensions.
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--heldout-dataset", required=True,
                   help="Held-out expert NPZ, same format/normalization as training data")
    p.add_argument("--bc-checkpoint", required=True)
    p.add_argument("--postbc-checkpoint", required=True)
    p.add_argument("--output-dir", default="results/action_coverage/lift")
    p.add_argument("--n-observations", type=int, default=500)
    p.add_argument("--samples-per-observation", type=int, default=20)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()

    if args.n_observations < 1 or args.samples_per_observation < 2:
        p.error("n-observations must be >=1 and samples-per-observation >=2")

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cpu"

    dataset = StitchedSequenceDataset(
        dataset_path=str(Path(args.heldout_dataset).resolve()),
        horizon_steps=4,
        cond_steps=1,
        device=device,
    )
    if len(dataset) == 0:
        raise ValueError("Held-out dataset contains no sequences")

    # Dataset windows may overlap. Use a reproducible random subset of windows.
    rng = np.random.default_rng(args.seed)
    count = min(args.n_observations, len(dataset))
    indices = rng.choice(len(dataset), size=count, replace=False)

    bc, obs_dim, action_dim = load_policy(args.bc_checkpoint, device)
    postbc, post_obs_dim, post_action_dim = load_policy(args.postbc_checkpoint, device)
    if (obs_dim, action_dim) != (post_obs_dim, post_action_dim):
        raise ValueError("BC and POSTBC checkpoint dimensions do not match")

    # Estimate per-action scaling from held-out expert chunks. This avoids joints
    # with larger numerical ranges dominating the distance. Floor prevents division
    # by zero for nearly constant action dimensions.
    expert_chunks, states = [], []
    for idx in indices:
        item = dataset[int(idx)]
        states.append(item.conditions["state"].reshape(-1).cpu().numpy())
        expert_chunks.append(item.actions.cpu().numpy())
    expert_chunks = np.asarray(expert_chunks)
    states = np.asarray(states)

    if states.shape[1] != obs_dim or expert_chunks.shape[1:] != (4, action_dim):
        raise ValueError(
            f"Unexpected held-out shapes: states={states.shape}, "
            f"expert_chunks={expert_chunks.shape}; expected (*,{obs_dim}) and (*,4,{action_dim})"
        )

    action_scale = expert_chunks.reshape(-1, action_dim).std(axis=0)
    action_scale = np.maximum(action_scale, 1e-3)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = output_dir / "action_coverage_per_observation.csv"
    summary_path = output_dir / "action_coverage_summary.json"
    if detail_path.exists() or summary_path.exists():
        raise FileExistsError(f"Refusing to overwrite results in {output_dir}")

    rows = []
    method_metrics = {"bc": [], "postbc": []}

    for obs_i, (state_np, expert) in enumerate(zip(states, expert_chunks)):
        state = torch.as_tensor(state_np, dtype=torch.float32)
        expert_scaled = expert / action_scale[None, :]

        for method, policy in (("bc", bc), ("postbc", postbc)):
            generated = sample_chunks(
                policy, state, args.samples_per_observation, device
            )
            generated_scaled = generated / action_scale[None, None, :]

            distances = np.asarray([
                rms_distance(expert_scaled, sample)
                for sample in generated_scaled
            ])
            nearest = float(distances.min())

            # Pairwise sample diversity; excludes self-comparisons.
            pairwise = []
            for i in range(len(generated_scaled)):
                for j in range(i + 1, len(generated_scaled)):
                    pairwise.append(
                        rms_distance(generated_scaled[i], generated_scaled[j])
                    )
            diversity = float(np.mean(pairwise))

            method_metrics[method].append((nearest, diversity))
            rows.append({
                "observation_index": obs_i,
                "dataset_window_index": int(indices[obs_i]),
                "method": method,
                "nearest_expert_chunk_distance": nearest,
                "mean_sample_diversity": diversity,
                "mean_sample_to_expert_distance": float(distances.mean()),
            })

        if (obs_i + 1) % 25 == 0 or obs_i + 1 == count:
            print(f"Processed {obs_i + 1}/{count} held-out observations", flush=True)

    with detail_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "heldout_dataset": str(Path(args.heldout_dataset).resolve()),
        "bc_checkpoint": str(Path(args.bc_checkpoint).resolve()),
        "postbc_checkpoint": str(Path(args.postbc_checkpoint).resolve()),
        "n_observations": count,
        "samples_per_observation": args.samples_per_observation,
        "seed": args.seed,
        "distance_definition": "minimum RMS distance to expert action chunk after per-dimension standardization using held-out expert action standard deviations",
        "diversity_definition": "mean pairwise RMS distance among generated action chunks, in the same standardized action space",
        "methods": {},
    }
    for method, values in method_metrics.items():
        values = np.asarray(values)
        nearest, diversity = values[:, 0], values[:, 1]
        summary["methods"][method] = {
            "mean_nearest_expert_distance": float(nearest.mean()),
            "median_nearest_expert_distance": float(np.median(nearest)),
            "p90_nearest_expert_distance": float(np.quantile(nearest, 0.90)),
            "mean_generated_sample_diversity": float(diversity.mean()),
            "coverage_within_0_25": float(np.mean(nearest <= 0.25)),
            "coverage_within_0_50": float(np.mean(nearest <= 0.50)),
        }

    summary_path.write_text(json.dumps(summary, indent=2))
    print("\nAction coverage summary")
    for method, metrics in summary["methods"].items():
        print(
            f"{method.upper():5s} | nearest expert distance="
            f"{metrics['mean_nearest_expert_distance']:.4f} "
            f"(median {metrics['median_nearest_expert_distance']:.4f}) | "
            f"sample diversity={metrics['mean_generated_sample_diversity']:.4f} | "
            f"within 0.50={metrics['coverage_within_0_50']:.1%}"
        )
    print(f"\nSaved: {detail_path}")
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
