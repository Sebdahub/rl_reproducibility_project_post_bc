#!/usr/bin/env python3
"""Measure held-out expert-action coverage for pretrained BC and POSTBC policies.

For each held-out expert observation, draw K action chunks from each policy and
compute the nearest generated chunk's RMS distance to the expert chunk.  Actions
are compared directly in the DPPO-normalized action space (normally [-1, 1]);
this is the metric specified in the action-coverage section of README.md.

The held-out NPZ must be prepared with the SAME observation/action normalization
as the policy's training data, but must contain trajectories excluded from
pretraining and ensemble fitting.  The script cannot infer data leakage from an
NPZ alone: the user must enforce and record the split.

Run from any working directory; repository paths are resolved relative to this
file.  See --help and the action-coverage section in README.md.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]  # repository root (this file lives in scripts/)
DPPO_ROOT = ROOT / "external" / "dppo"
if not DPPO_ROOT.is_dir():
    raise FileNotFoundError(
        f"Could not find the pinned DPPO checkout at {DPPO_ROOT}. "
        "Run `bash scripts/setup_renku.sh` first."
    )
sys.path.insert(0, str(DPPO_ROOT))

from agent.dataset.sequence import StitchedSequenceDataset
from model.diffusion.mlp_diffusion import DiffusionMLP
from model.diffusion.diffusion import DiffusionModel

HORIZON_STEPS = 4
COND_STEPS = 1


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return a streaming SHA-256 digest without loading large files into RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_policy(checkpoint_path: Path, device: torch.device):
    """Rebuild the exact MLP diffusion architecture saved by this repository."""
    checkpoint_path = checkpoint_path.expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(saved, dict):
        raise ValueError(f"Unexpected checkpoint format: {checkpoint_path}")

    cfg = saved.get("config") or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"Checkpoint config is not a dictionary: {checkpoint_path}")

    # These defaults mirror train_dppo_bc_matched.py and
    # train_dppo_postbc_deterministic_matched.py.  Dimensions must be stored in
    # the checkpoint for non-Lift policies; fail rather than silently guessing.
    obs_dim = cfg.get("obs_dim")
    action_dim = cfg.get("action_dim")
    if obs_dim is None or action_dim is None:
        raise ValueError(
            f"{checkpoint_path} does not record obs_dim/action_dim in config. "
            "Only checkpoints produced by this repository's matched trainers "
            "are supported without manual metadata."
        )
    obs_dim, action_dim = int(obs_dim), int(action_dim)
    horizon = int(cfg.get("horizon_steps", HORIZON_STEPS))
    if horizon != HORIZON_STEPS:
        raise ValueError(
            f"Checkpoint horizon={horizon}; this repository's trainers and "
            f"coverage dataset currently use horizon={HORIZON_STEPS}."
        )

    weights = saved.get("ema")
    weight_source = "ema"
    if weights is None:
        weights = saved.get("model")
        weight_source = "model"
    if weights is None:
        raise ValueError(f"{checkpoint_path} contains neither 'ema' nor 'model' weights")

    network = DiffusionMLP(
        action_dim=action_dim,
        horizon_steps=horizon,
        cond_dim=obs_dim,
        time_dim=int(cfg.get("time_dim", 16)),
        mlp_dims=cfg.get("mlp_dims", [512, 512, 512]),
        cond_mlp_dims=cfg.get("cond_mlp_dims"),
        residual_style=True,
    )
    model = DiffusionModel(
        network=network,
        horizon_steps=horizon,
        obs_dim=obs_dim,
        action_dim=action_dim,
        denoising_steps=int(cfg.get("denoising_steps", 20)),
        predict_epsilon=True,
        denoised_clip_value=1.0,
        device=str(device),
    )
    model.load_state_dict(weights, strict=True)
    model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    metadata = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "weight_source": weight_source,
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "horizon_steps": horizon,
        "denoising_steps": int(cfg.get("denoising_steps", 20)),
        "config": cfg,
    }
    return model, metadata


def sample_chunks(model, state: torch.Tensor, n_samples: int, device: torch.device):
    """Return generated chunks shaped (n_samples, horizon, action_dim)."""
    # Vectorize the K independent draws into one policy forward pass. Diffusion
    # sampling draws independent noise for each batch member and is substantially
    # faster than issuing K separate Python/model calls.
    condition = {
        "state": state.reshape(1, COND_STEPS, -1)
        .expand(n_samples, COND_STEPS, -1)
        .to(device)
    }
    with torch.inference_mode():
        result = model(cond=condition)
        trajectories = result.trajectories
        chunks = trajectories.detach().to("cpu", dtype=torch.float32).numpy()
    if chunks.ndim != 3 or chunks.shape[0] != n_samples:
        raise RuntimeError(
            f"Diffusion sampler returned shape {chunks.shape}; expected "
            f"({n_samples}, {HORIZON_STEPS}, action_dim)."
        )
    return chunks


def l2_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Euclidean L2 distance between flattened action chunks."""
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64).ravel()
                                - np.asarray(b, dtype=np.float64).ravel(), ord=2))


def pairwise_diversity(samples: np.ndarray) -> float:
    """Mean pairwise RMS distance; returns zero for fewer than two samples."""
    n = len(samples)
    if n < 2:
        return 0.0
    distances = [
        l2_distance(samples[i], samples[j])
        for i in range(n)
        for j in range(i + 1, n)
    ]
    return float(np.mean(distances))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare held-out expert-action coverage of BC and POSTBC."
    )
    parser.add_argument("--heldout-dataset", required=True, type=Path,
                        help="Held-out DPPO-format NPZ, excluded from all policy fitting.")
    parser.add_argument("--bc-checkpoint", required=True, type=Path)
    parser.add_argument("--postbc-checkpoint", required=True, type=Path)
    parser.add_argument("--normalization-stats", type=Path, default=None,
                        help="Optional training normalization NPZ; its path and SHA-256 are recorded.")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("results/action_coverage/lift"))
    parser.add_argument("--n-observations", type=int, default=500)
    parser.add_argument("--samples-per-observation", type=int, default=20)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow replacing the two output files in output-dir.")
    args = parser.parse_args()

    if args.n_observations < 1:
        parser.error("--n-observations must be >= 1")
    if args.samples_per_observation < 2:
        parser.error("--samples-per-observation must be >= 2")
    if args.threads < 1:
        parser.error("--threads must be >= 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is not available")
    return args


def main():
    args = parse_args()
    heldout_path = args.heldout_dataset.expanduser().resolve()
    if not heldout_path.is_file():
        raise FileNotFoundError(f"Held-out dataset not found: {heldout_path}")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    seed_everything(args.seed)
    torch.set_num_threads(args.threads)

    output_dir = args.output_dir.expanduser()
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = output_dir / "action_coverage_per_observation.csv"
    summary_path = output_dir / "action_coverage_summary.json"
    if not args.overwrite and (detail_path.exists() or summary_path.exists()):
        raise FileExistsError(
            f"Refusing to overwrite existing results in {output_dir}. "
            "Choose a new --output-dir or pass --overwrite."
        )

    print(f"Device: {device}", flush=True)
    print(f"Loading held-out dataset: {heldout_path}", flush=True)
    dataset = StitchedSequenceDataset(
        dataset_path=str(heldout_path),
        horizon_steps=HORIZON_STEPS,
        cond_steps=COND_STEPS,
        device="cpu",
    )
    if len(dataset) == 0:
        raise ValueError("Held-out dataset contains no valid sequence windows.")

    bc, bc_meta = load_policy(args.bc_checkpoint, device)
    postbc, postbc_meta = load_policy(args.postbc_checkpoint, device)
    expected_dims = (bc_meta["obs_dim"], bc_meta["action_dim"])
    if expected_dims != (postbc_meta["obs_dim"], postbc_meta["action_dim"]):
        raise ValueError(
            "BC and POSTBC dimensions differ: "
            f"{expected_dims} vs "
            f"{(postbc_meta['obs_dim'], postbc_meta['action_dim'])}"
        )

    rng = np.random.default_rng(args.seed)
    count = min(args.n_observations, len(dataset))
    indices = rng.choice(len(dataset), size=count, replace=False)

    states, expert_chunks = [], []
    for index in indices:
        item = dataset[int(index)]
        state = item.conditions["state"].detach().cpu().numpy().reshape(-1)
        expert = item.actions.detach().cpu().numpy()
        states.append(state)
        expert_chunks.append(expert)
    states = np.asarray(states, dtype=np.float32)
    expert_chunks = np.asarray(expert_chunks, dtype=np.float32)

    obs_dim, action_dim = expected_dims
    expected_action_shape = (HORIZON_STEPS, action_dim)
    if states.shape != (count, obs_dim):
        raise ValueError(
            f"Unexpected state shape {states.shape}; expected {(count, obs_dim)}. "
            "Check task and observation normalization."
        )
    if expert_chunks.shape != (count, *expected_action_shape):
        raise ValueError(
            f"Unexpected expert action shape {expert_chunks.shape}; expected "
            f"{(count, *expected_action_shape)}. Check action horizon/dimensions."
        )
    if not np.isfinite(states).all() or not np.isfinite(expert_chunks).all():
        raise ValueError("Held-out dataset contains NaN or infinite values.")

    # The project scope defines distance in normalized action space. The
    # converter maps actions to [-1, 1], so do NOT re-standardize by held-out
    # standard deviations: that would define a different, split-dependent metric.
    rows: list[dict[str, Any]] = []
    per_method: dict[str, list[dict[str, float]]] = {"bc": [], "postbc": []}

    for obs_i, (state_np, expert) in enumerate(zip(states, expert_chunks)):
        state = torch.as_tensor(state_np, dtype=torch.float32)
        observation_seed = args.seed + 10_000 + obs_i
        observation_metrics = {}

        # Reset to the same sampling seed before each policy. This pairs the
        # diffusion initial-noise draws as far as the shared sampler permits.
        for method, policy in (("bc", bc), ("postbc", postbc)):
            seed_everything(observation_seed)
            generated = sample_chunks(
                policy, state, args.samples_per_observation, device
            )
            if generated.shape != (
                args.samples_per_observation, HORIZON_STEPS, action_dim
            ):
                raise RuntimeError(
                    f"{method} generated unexpected shape {generated.shape}"
                )
            if not np.isfinite(generated).all():
                raise RuntimeError(f"{method} generated NaN or infinite actions")

            distances = np.asarray(
                [l2_distance(expert, sample) for sample in generated],
                dtype=np.float64,
            )
            nearest = float(distances.min())
            diversity = pairwise_diversity(generated)
            metrics = {
                "nearest_expert_chunk_distance": nearest,
                "mean_sample_to_expert_distance": float(distances.mean()),
                "median_sample_to_expert_distance": float(np.median(distances)),
                "sample_diversity": diversity,
            }
            per_method[method].append(metrics)
            observation_metrics[method] = metrics

            rows.append({
                "observation_index": obs_i,
                "dataset_window_index": int(indices[obs_i]),
                "observation_seed": observation_seed,
                "method": method,
                **metrics,
            })

        if (obs_i + 1) % 25 == 0 or obs_i + 1 == count:
            print(f"Processed {obs_i + 1}/{count} observations", flush=True)

    with detail_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    normalization_meta = None
    if args.normalization_stats is not None:
        stats_path = args.normalization_stats.expanduser().resolve()
        if not stats_path.is_file():
            raise FileNotFoundError(f"Normalization stats not found: {stats_path}")
        normalization_meta = {
            "path": str(stats_path),
            "sha256": sha256_file(stats_path),
        }

    summary = {
        "metric": "held-out expert-action nearest-sample coverage",
        "heldout_dataset": str(heldout_path),
        "normalization_stats": normalization_meta,
        "heldout_dataset_sha256": sha256_file(heldout_path),
        "n_dataset_windows": len(dataset),
        "n_observations_evaluated": count,
        "dataset_window_indices": [int(i) for i in indices],
        "samples_per_observation": args.samples_per_observation,
        "seed": args.seed,
        "device": str(device),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "horizon_steps": HORIZON_STEPS,
        "action_space": "DPPO-normalized action space; distances computed directly without re-standardization",
        "distance_definition": (
            "For each held-out expert state, minimum RMS distance across K "
            "generated action chunks and the corresponding expert action chunk; "
            "L2 norm is taken after flattening the horizon and action dimensions."
        ),
        "diversity_definition": (
            "Mean pairwise L2 distance among the K generated action chunks, "
            "in the same normalized action space."
        ),
        "heldout_split_warning": (
            "Confirm that held-out trajectories are disjoint from all policy "
            "pretraining and ensemble-fitting trajectories. This is not inferable "
            "from the NPZ file."
        ),
        "policies": {"bc": bc_meta, "postbc": postbc_meta},
        "methods": {},
    }

    for method, records in per_method.items():
        nearest = np.asarray(
            [record["nearest_expert_chunk_distance"] for record in records]
        )
        diversity = np.asarray([record["sample_diversity"] for record in records])
        mean_distance = np.asarray(
            [record["mean_sample_to_expert_distance"] for record in records]
        )
        summary["methods"][method] = {
            "mean_nearest_expert_distance": float(nearest.mean()),
            "median_nearest_expert_distance": float(np.median(nearest)),
            "p90_nearest_expert_distance": float(np.quantile(nearest, 0.90)),
            "mean_sample_to_expert_distance": float(mean_distance.mean()),
            "mean_generated_sample_diversity": float(diversity.mean()),
        }

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nAction coverage summary (lower distance = closer to held-out expert actions)")
    for method, metrics in summary["methods"].items():
        print(
            f"{method.upper():5s} | nearest mean={metrics['mean_nearest_expert_distance']:.4f} "
            f"| median={metrics['median_nearest_expert_distance']:.4f} "
            f"| p90={metrics['p90_nearest_expert_distance']:.4f} "
            f"| diversity={metrics['mean_generated_sample_diversity']:.4f}"
        )
    print(f"\nPer-observation CSV: {detail_path}")
    print(f"Summary JSON:        {summary_path}")


if __name__ == "__main__":
    main()
