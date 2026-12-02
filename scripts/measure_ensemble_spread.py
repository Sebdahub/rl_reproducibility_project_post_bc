#!/usr/bin/env python3
"""Measure how much noise POSTBC actually adds: the spread of the deterministic ensemble.

POSTBC pretraining perturbs every demonstration action chunk with Gaussian noise whose covariance
is alpha^2 times the sample covariance of the ensemble members' predictions at that state
(scripts/train_dppo_postbc_deterministic_matched.py). sigma-BC adds N(0, sigma^2) to every
normalized action dimension instead. This script evaluates the trained ensemble on exactly the
training samples POSTBC perturbs and reports:

  1. noise size: per-sample RMS standard deviation over the 28 action-chunk dimensions
     (4 steps x 7 action dims, normalized action space), times alpha; compared with sigma-BC's sigma
  2. the same per action dimension (x, y, z, rotation x/y/z, gripper)
  3. why members disagree: spread grouped by how many members did NOT see the sample's trajectory
     in their bootstrap resample (out-of-bag), and the prediction error of in-bag vs out-of-bag
     members against the demonstrated action (how wrong a member is on demos it never saw)
  4. scale references: spread of the demonstrated actions themselves across the dataset

Nothing is trained or written except an optional JSON summary. Usage on RenkuLab (repo root):
    python scripts/measure_ensemble_spread.py --run-dir outputs/square_30demos_seed45_15M
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
ACTION_NAMES = ["x", "y", "z", "rot_x", "rot_y", "rot_z", "gripper"]


def percentiles(x: np.ndarray) -> dict:
    q = np.percentile(x, [10, 50, 90, 99])
    return {"mean": float(x.mean()), "p10": float(q[0]), "median": float(q[1]),
            "p90": float(q[2]), "p99": float(q[3])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="Square run directory with data/train.npz and pretraining/ensemble/")
    parser.add_argument("--ensemble-dir", type=Path, default=None,
                        help="ensemble folder with member_XXX.pt (default: RUN_DIR/pretraining/ensemble)")
    parser.add_argument("--members", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--sigma", type=float, default=0.05, help="sigma-BC noise std for comparison")
    parser.add_argument("--horizon-steps", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--dppo-dir", type=Path, default=ROOT / "external/dppo")
    parser.add_argument("--output", type=Path, default=None, help="optional JSON summary path")
    args = parser.parse_args()

    sys.path.insert(0, str(args.dppo_dir))
    sys.path.insert(0, str(ROOT / "scripts"))
    from agent.dataset.sequence import StitchedSequenceDataset  # noqa: E402
    from train_postbc_ensemble_deterministic import load_ensemble_member  # noqa: E402

    run = args.run_dir if args.run_dir.is_absolute() else ROOT / args.run_dir
    npz_path = run / "data/train.npz"
    ens_dir = run / "pretraining/ensemble"
    if args.ensemble_dir is not None:
        ens_dir = args.ensemble_dir if args.ensemble_dir.is_absolute() else ROOT / args.ensemble_dir

    # Same dataset object and order as POSTBC pretraining (horizon 4, one observation step).
    dataset = StitchedSequenceDataset(dataset_path=str(npz_path), horizon_steps=args.horizon_steps,
                                      cond_steps=1, device="cpu")
    lengths = np.load(npz_path)["traj_lengths"]
    boundaries = np.concatenate(([0], np.cumsum(lengths)))
    starts = np.array([s for s, _ in dataset.indices])
    traj_of_sample = np.searchsorted(boundaries, starts, side="right") - 1
    n_samples, n_traj = len(starts), len(lengths)

    members, in_bag = [], np.zeros((args.members, n_traj), dtype=bool)
    for i in range(args.members):
        path = ens_dir / f"member_{i:03d}.pt"
        net, _ = load_ensemble_member(path)
        net.eval()
        members.append(net)
        selected = torch.load(path, map_location="cpu", weights_only=True)["selected_trajectories"]
        in_bag[i, np.unique(selected)] = True

    # Predictions of every member on every training sample: (members, samples, horizon*action_dim)
    preds, targets = [], []
    with torch.no_grad():
        for b in range(0, n_samples, args.batch_size):
            items = [dataset[j] for j in range(b, min(b + args.batch_size, n_samples))]
            state = torch.stack([it.conditions["state"] for it in items])
            actions = torch.stack([it.actions for it in items])
            preds.append(torch.stack([net({"state": state}) for net in members]).numpy())
            targets.append(actions.reshape(len(items), -1).numpy())
    preds = np.concatenate(preds, axis=1)          # (M, S, D)
    targets = np.concatenate(targets, axis=0)      # (S, D)
    action_dim = targets.shape[1] // args.horizon_steps

    # POSTBC noise: covariance = alpha^2 * sample covariance (ddof=1) of member predictions.
    var = preds.var(axis=0, ddof=1)                # (S, D)
    noise_rms = args.alpha * np.sqrt(var.mean(axis=1))   # per sample, RMS std over D dims
    noise_std_by_action = args.alpha * np.sqrt(var.reshape(n_samples, args.horizon_steps, action_dim)
                                               .mean(axis=(0, 1)))
    demo_std_by_action = targets.reshape(n_samples, args.horizon_steps, action_dim).std(axis=(0, 1))

    # Bootstrap membership per sample.
    sample_in_bag = in_bag[:, traj_of_sample]      # (M, S)
    n_oob = (~sample_in_bag).sum(axis=0)           # members that never saw this trajectory
    err = np.sqrt(((preds - targets[None]) ** 2).mean(axis=2))   # (M, S) RMS error per member/sample
    err_in = err[sample_in_bag]
    err_out = err[~sample_in_bag]

    summary = {
        "run_dir": str(args.run_dir), "ensemble_dir": str(ens_dir), "members": args.members, "alpha": args.alpha, "sigma_bc": args.sigma,
        "samples": int(n_samples), "trajectories": int(n_traj),
        "trajectories_in_bag_per_member": in_bag.sum(axis=1).tolist(),
        "postbc_noise_rms": percentiles(noise_rms),
        "fraction_samples_noise_above_sigma": float((noise_rms > args.sigma).mean()),
        "postbc_noise_std_by_action_dim": dict(zip(ACTION_NAMES, noise_std_by_action.round(4).tolist())),
        "demo_action_std_by_action_dim": dict(zip(ACTION_NAMES, demo_std_by_action.round(4).tolist())),
        "noise_by_number_of_oob_members": {
            int(k): {"samples": int((n_oob == k).sum()), "median_noise_rms": float(np.median(noise_rms[n_oob == k]))}
            for k in np.unique(n_oob)
        },
        "member_error_rms_in_bag": percentiles(err_in),
        "member_error_rms_out_of_bag": percentiles(err_out),
        "ensemble_mean_error_rms": percentiles(np.sqrt(((preds.mean(0) - targets) ** 2).mean(axis=1))),
    }

    # ---- report
    nr = summary["postbc_noise_rms"]
    print(f"Ensemble: {ens_dir}")
    print(f"Run: {args.run_dir}  |  {n_samples} training samples from {n_traj} demos  |  {args.members} members")
    print(f"Distinct demos seen per member: {summary['trajectories_in_bag_per_member']}\n")
    print("1. POSTBC noise size (RMS std over the 28 chunk dims, normalized actions, x alpha)")
    print(f"   mean {nr['mean']:.4f} | p10 {nr['p10']:.4f} | median {nr['median']:.4f} | "
          f"p90 {nr['p90']:.4f} | p99 {nr['p99']:.4f}")
    print(f"   sigma-BC: {args.sigma:.4f} everywhere -> POSTBC median / sigma = {nr['median'] / args.sigma:.2f}; "
          f"samples with POSTBC noise > sigma: {100 * summary['fraction_samples_noise_above_sigma']:.1f}%\n")
    print("2. Per action dimension: POSTBC noise std (mean over samples) vs spread of demo actions")
    for name, n, d in zip(ACTION_NAMES, noise_std_by_action, demo_std_by_action):
        print(f"   {name:8s} noise {n:.4f}   demo actions std {d:.4f}   ratio {n / d if d > 0 else float('nan'):.3f}")
    print("\n3. Noise by number of members that did NOT see the sample's demo (out-of-bag)")
    for k, v in summary["noise_by_number_of_oob_members"].items():
        print(f"   {k:2d} out-of-bag: {v['samples']:5d} samples, median noise {v['median_noise_rms']:.4f}")
    ei, eo = summary["member_error_rms_in_bag"], summary["member_error_rms_out_of_bag"]
    print(f"\n   Member error vs demo action (RMS): in-bag median {ei['median']:.4f}, "
          f"out-of-bag median {eo['median']:.4f}")
    print(f"   Ensemble-mean error (RMS): median {summary['ensemble_mean_error_rms']['median']:.4f}")

    if args.output:
        args.output.write_text(json.dumps(summary, indent=2))
        print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
