"""CPU-compatible diffusion POST behavioral cloning training."""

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
from train_postbc_ensemble_deterministic import load_ensemble_member
from model.diffusion.mlp_diffusion import DiffusionMLP
from model.diffusion.diffusion import DiffusionModel
from util.scheduler import CosineAnnealingWarmupRestarts
from device_utils import resolve_device, to_cpu


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-path",
        type=str,
        default="data/dppo/robomimic/lift/train.npz",
        help="Prepared demonstration dataset, relative to the repository or absolute.",
    )
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--max-updates", type=int, default=21000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--denoising-steps", type=int, default=20)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", type=str, default="cpu",
                        help="cpu (default, as in all earlier runs), cuda or cuda:N.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="outputs/postbc/lift_deterministic_50")
    parser.add_argument("--ensemble-dir", type=str,
                        default="outputs/postbc/ensemble_deterministic_3000")
    parser.add_argument("--ensemble-size", type=int, default=50)
    parser.add_argument("--alpha", type=float, default=0.5)
    # Task dimensions and network architecture: same arguments and Lift defaults as in
    # train_dppo_bc_matched.py, so BC and POSTBC policies are built identically.
    parser.add_argument("--obs-dim", type=int, default=19)
    parser.add_argument("--action-dim", type=int, default=7)
    parser.add_argument("--time-dim", type=int, default=16)
    parser.add_argument("--mlp-dims", type=int, nargs="+", default=[512, 512, 512])
    parser.add_argument("--cond-mlp-dims", type=int, nargs="+", default=None,
                        help="Observation encoder sizes, e.g. '512 64' for Square; omit for none (Lift).")
    parser.add_argument("--warmup-steps", type=int, default=700)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    device = resolve_device(args.device)

    dataset = StitchedSequenceDataset(
        dataset_path=str(ROOT / args.dataset_path),
        horizon_steps=4,
        cond_steps=1,
        device=device,
    )

    # Fail early if the dataset does not match the requested dimensions.
    sample = dataset[0]
    data_dims = (sample.conditions["state"].shape[-1], sample.actions.shape[-1])
    if data_dims != (args.obs_dim, args.action_dim):
        raise ValueError(
            f"Dataset has (obs_dim, action_dim)={data_dims}, but "
            f"--obs-dim={args.obs_dim}, --action-dim={args.action_dim} were given."
        )

    # Load the pretrained deterministic ensemble. Each member is rebuilt with the
    # architecture stored in its checkpoint (old checkpoints without it are Lift members).
    ensemble = []
    for i in range(args.ensemble_size):
        network_i, architecture = load_ensemble_member(
            ROOT / args.ensemble_dir / f"member_{i:03d}.pt"
        )
        member_dims = (architecture["obs_dim"], architecture["action_dim"])
        if member_dims != (args.obs_dim, args.action_dim):
            raise ValueError(
                f"Ensemble member {i} has (obs_dim, action_dim)={member_dims}, but "
                f"--obs-dim={args.obs_dim}, --action-dim={args.action_dim} were given."
            )

        network_i.to(device)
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
        action_dim=args.action_dim,
        horizon_steps=4,
        cond_dim=args.obs_dim,
        time_dim=args.time_dim,
        mlp_dims=args.mlp_dims,
        cond_mlp_dims=args.cond_mlp_dims,
        residual_style=True,
    )

    model = DiffusionModel(
        network=network,
        horizon_steps=4,
        obs_dim=args.obs_dim,
        action_dim=args.action_dim,
        denoising_steps=args.denoising_steps,
        predict_epsilon=True,
        denoised_clip_value=1.0,
        device=device,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-6,
    )

    scheduler = CosineAnnealingWarmupRestarts(
        optimizer,
        first_cycle_steps=args.max_updates,
        warmup_steps=args.warmup_steps,
        max_lr=1e-4,
        min_lr=1e-5,
    )

    # DPPO uses an exponential moving average of model weights.
    ema_model = deepcopy(model)
    ema_decay = 0.995
    ema_start_step = 140
    ema_update_freq = 10
    batch_count = 0

    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    for filename in ("postbc_checkpoint.pt", "training_history.json"):
        path = output_dir / filename
        if path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing result: {path}"
            )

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

            # Ensemble predictions: (N, B, action_dim * horizon_steps), e.g. (N, B, 28).
            with torch.no_grad():
                predictions = torch.stack(
                    [net(batch.conditions) for net in ensemble],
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

                noise = torch.einsum(
                    "nbi,nb->bi", centered, weights
                ) / (args.ensemble_size - 1) ** 0.5

                # Convert flat action chunks back to (B, 4, 7).
                noise = noise.reshape_as(batch.actions)
                perturbed_actions = batch.actions + args.alpha * noise

            loss = model.loss(perturbed_actions, batch.conditions)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")

            loss.backward()
            optimizer.step()
            losses.append(loss.item())

            scheduler.step()

            if batch_count % ema_update_freq == 0:
                if batch_count < ema_start_step:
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
            if batch_count >= args.max_updates:
                break

        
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
        
        if batch_count >= args.max_updates:
            break

    checkpoint = {
        "epoch": epoch,
        "optimizer_updates": batch_count,
        "model": model.state_dict(),
        "ema": ema_model.state_dict(),
        "config": vars(args),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
    }

    checkpoint_path = output_dir / "postbc_checkpoint.pt"
    torch.save(to_cpu(checkpoint), checkpoint_path)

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
