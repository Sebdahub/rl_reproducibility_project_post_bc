"""Matched fixed-Gaussian-noise diffusion BC (sigma-BC) pretraining.

Paper's Robomimic DPPO baseline: sigma=0.1 (Lift), sigma=0.05 (Square).
Noise is added to normalized expert action *targets at every optimizer update*,
not to diffusion noise, observations, or actions during environment rollout.
The base architecture/optimizer/scheduler/EMA match train_dppo_bc_matched.py.
"""
import argparse
import json
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external" / "dppo"))
from agent.dataset.sequence import StitchedSequenceDataset
from model.diffusion.mlp_diffusion import DiffusionMLP
from model.diffusion.diffusion import DiffusionModel
from util.scheduler import CosineAnnealingWarmupRestarts
from device_utils import resolve_device, to_cpu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", default="data/dppo/robomimic/lift/train.npz")
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--max-updates", type=int, default=21000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--denoising-steps", type=int, default=20)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", type=str, default="cpu",
                        help="cpu (default, as in all earlier runs), cuda or cuda:N.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs/dppo_sigma_bc/lift")
    parser.add_argument("--sigma", type=float, default=0.1,
                        help="Gaussian std in normalized action units (Lift DPPO paper: 0.1)")
    parser.add_argument("--obs-dim", type=int, default=19)
    parser.add_argument("--action-dim", type=int, default=7)
    parser.add_argument("--time-dim", type=int, default=16)
    parser.add_argument("--mlp-dims", nargs="+", type=int, default=[512, 512, 512])
    parser.add_argument("--cond-mlp-dims", nargs="+", type=int, default=None)
    args = parser.parse_args()
    if not (np.isfinite(args.sigma) and args.sigma >= 0):
        parser.error("--sigma must be finite and nonnegative")
    if args.max_updates < 1 or args.epochs < 1 or args.batch_size < 1:
        parser.error("--max-updates, --epochs and --batch-size must be positive")
    # Refuse to overwrite a past run; protect checkpoint and histories.
    output_dir = ROOT / args.output_dir
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error(f"output directory is non-empty; refusing to overwrite: {output_dir}")
    dataset_path = ROOT / args.dataset_path
    if not dataset_path.is_file():
        parser.error(f"dataset missing: {dataset_path}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    dataset = StitchedSequenceDataset(
        dataset_path=str(dataset_path), horizon_steps=4, cond_steps=1, device=device
    )
    if len(dataset) == 0:
        raise ValueError("Empty dataset")
    sample = dataset[0]
    dims = (sample.conditions["state"].shape[-1], sample.actions.shape[-1])
    if dims != (args.obs_dim, args.action_dim):
        raise ValueError(f"Dataset obs/action dimensions {dims} != CLI {(args.obs_dim, args.action_dim)}")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

    network = DiffusionMLP(
        action_dim=args.action_dim,
        horizon_steps=4,
        cond_dim=args.obs_dim,
        time_dim=args.time_dim,
        mlp_dims=args.mlp_dims,
        cond_mlp_dims=args.cond_mlp_dims,
        residual_style=True,
    )
    model = DiffusionModel(
        network=network, horizon_steps=4, obs_dim=args.obs_dim,
        action_dim=args.action_dim, denoising_steps=args.denoising_steps,
        predict_epsilon=True, denoised_clip_value=1.0, device=device,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-6)
    scheduler = CosineAnnealingWarmupRestarts(
        optimizer, first_cycle_steps=args.max_updates, warmup_steps=min(700, args.max_updates - 1),
        max_lr=1e-4, min_lr=1e-5,
    )
    ema_model = deepcopy(model)
    ema_decay, ema_start_step, ema_update_freq = 0.995, 140, 10
    updates = 0
    history = []
    start = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"sigma-BC training: samples={len(dataset)}, sigma={args.sigma}, seed={args.seed}", flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_start = time.perf_counter()
        losses = []
        for batch in loader:
            optimizer.zero_grad()
            # Fixed independent Gaussian target perturbations in normalized action space.
            # Intentionally no clamp: clipping would no longer give Gaussian noise.
            noisy_actions = (batch.actions if args.sigma == 0 else
                             batch.actions + args.sigma * torch.randn_like(batch.actions))
            loss = model.loss(noisy_actions, batch.conditions)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite sigma-BC loss at update {updates}")
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            scheduler.step()
            if updates % ema_update_freq == 0:
                if updates < ema_start_step:
                    ema_model.load_state_dict(model.state_dict())
                else:
                    with torch.no_grad():
                        for ema_param, param in zip(ema_model.parameters(), model.parameters()):
                            ema_param.mul_(ema_decay).add_(param, alpha=1 - ema_decay)
            updates += 1
            if updates >= args.max_updates:
                break
        if not losses:
            raise RuntimeError("DataLoader yielded no batches")
        avg_loss = float(np.mean(losses))
        history.append({"epoch": epoch, "loss": avg_loss, "seconds": time.perf_counter() - epoch_start})
        print(f"Epoch {epoch}/{args.epochs} | updates={updates}/{args.max_updates} | loss={avg_loss:.5f}", flush=True)
        if updates >= args.max_updates:
            break
    if updates != args.max_updates:
        raise RuntimeError(f"Only {updates}/{args.max_updates} updates; increase --epochs")

    checkpoint = {
        "epoch": epoch, "optimizer_updates": updates,
        "model": model.state_dict(), "ema": ema_model.state_dict(),
        "config": vars(args), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "method": "sigma_bc", "sigma": args.sigma,
    }
    checkpoint_path = output_dir / "sigma_bc_checkpoint.pt"
    with checkpoint_path.open("xb") as f:
        torch.save(to_cpu(checkpoint), f)
    (output_dir / "training_history.json").write_text(json.dumps(history, indent=2))
    print(f"Saved {checkpoint_path} (updates={updates}, runtime={time.perf_counter()-start:.1f}s)")


if __name__ == "__main__":
    main()
