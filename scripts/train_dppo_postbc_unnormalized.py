"""CPU-compatible diffusion behavioral cloning training."""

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
from model.common.mlp_gaussian import Gaussian_MLP
from model.diffusion.mlp_diffusion import DiffusionMLP
from model.diffusion.diffusion import DiffusionModel
from util.scheduler import CosineAnnealingWarmupRestarts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--denoising-steps", type=int, default=20)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="outputs/postbc/lift_unnormalized_100x3000")
    parser.add_argument("--ensemble-dir", type=str,
                        default="outputs/postbc/ensemble_residual_500")
    parser.add_argument("--ensemble-size", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=0.5)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)

    dataset = StitchedSequenceDataset(
        dataset_path=str(ROOT / "data/dppo/robomimic/lift/train.npz"),
        horizon_steps=4,
        cond_steps=1,
        device="cpu",
    )

    # Load the pretrained Gaussian ensemble.
    ensemble = []
    for i in range(args.ensemble_size):
        network_i = Gaussian_MLP(
            action_dim=7,
            horizon_steps=4,
            cond_dim=19,
            mlp_dims=[512, 512, 512, 512],
            residual_style=True,
            fixed_std=None,
        )

        checkpoint = torch.load(
            ROOT / args.ensemble_dir / f"member_{i:03d}.pt",
            map_location="cpu",
            weights_only=True,
        )

        network_i.load_state_dict({
            key.removeprefix("network."): value
            for key, value in checkpoint["model"].items()
        })
        network_i.eval()
        for parameter in network_i.parameters():
            parameter.requires_grad_(False)

        ensemble.append(network_i)

    print(f"Loaded {len(ensemble)} posterior ensemble members", flush=True)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )

    network = DiffusionMLP(
        action_dim=7,
        horizon_steps=4,
        cond_dim=19,
        time_dim=16,
        mlp_dims=[512, 512, 512],
        residual_style=True,
    )

    model = DiffusionModel(
        network=network,
        horizon_steps=4,
        obs_dim=19,
        action_dim=7,
        denoising_steps=args.denoising_steps,
        predict_epsilon=True,
        denoised_clip_value=1.0,
        device="cpu",
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-6,
    )

    scheduler = CosineAnnealingWarmupRestarts(
        optimizer,
        first_cycle_steps=3000,
        warmup_steps=100,
        max_lr=1e-4,
        min_lr=1e-5,
    )

    # DPPO uses an exponential moving average of model weights.
    ema_model = deepcopy(model)
    ema_decay = 0.995
    ema_start_epoch = 20
    ema_update_freq = 10
    batch_count = 0

    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    history = []
    total_start = time.perf_counter()

    print(f"Training samples: {len(dataset)}", flush=True)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    print(f"Epochs: {args.epochs}", flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_start = time.perf_counter()
        losses = []

        for batch in loader:
            optimizer.zero_grad()

            # Ensemble predictions: (N, B, 28).
            with torch.no_grad():
                predictions = torch.stack(
                    [net(batch.conditions)[0] for net in ensemble],
                    dim=0,
                )

                centered = predictions - predictions.mean(
                    dim=0, keepdim=True
                )

                # Gaussian sample with ensemble sample covariance.
                weights = torch.randn(
                    args.ensemble_size,
                    predictions.shape[1],
                    device=predictions.device,
                    dtype=predictions.dtype,
                )

                # Literal unnormalized covariance sum from the paper.
                noise = torch.einsum(
                    "nbi,nb->bi", centered, weights
                )

                # Convert flat action chunks back to (B, 4, 7).
                noise = noise.reshape_as(batch.actions)
                perturbed_actions = batch.actions + args.alpha * noise

            loss = model.loss(perturbed_actions, batch.conditions)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")

            loss.backward()
            optimizer.step()
            losses.append(loss.item())

            if batch_count % ema_update_freq == 0:
                if epoch < ema_start_epoch:
                    ema_model.load_state_dict(model.state_dict())
                else:
                    with torch.no_grad():
                        for ema_param, param in zip(
                            ema_model.parameters(), model.parameters()
                        ):
                            ema_param.mul_(ema_decay).add_(
                                param, alpha=1 - ema_decay
                            )

            batch_count += 1

        
        epoch_seconds = time.perf_counter() - epoch_start
        mean_loss = float(np.mean(losses))

        history.append({
            "epoch": epoch,
            "loss": mean_loss,
            "seconds": epoch_seconds,
        })

        print(
            f"Epoch {epoch:4d}/{args.epochs} | "
            f"loss={mean_loss:.5f} | "
            f"time={epoch_seconds:.2f}s",
            flush=True,
        )
        
        scheduler.step()

    checkpoint = {
        "epoch": args.epochs,
        "model": model.state_dict(),
        "ema": ema_model.state_dict(),
        "config": vars(args),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
    }

    checkpoint_path = output_dir / "postbc_checkpoint.pt"
    torch.save(checkpoint, checkpoint_path)

    history_path = output_dir / "training_history.json"
    history_path.write_text(json.dumps(history, indent=2))

    total_seconds = time.perf_counter() - total_start
    avg_epoch = float(np.mean([x["seconds"] for x in history]))

    print("\nTraining complete!")
    print("Checkpoint:", checkpoint_path)
    print("History:", history_path)
    print(f"Total time: {total_seconds:.2f}s")
    print(f"Average epoch: {avg_epoch:.2f}s")
    print(f"Estimated 3000 epochs: {3000 * avg_epoch / 3600:.1f} hours")


if __name__ == "__main__":
    main()
