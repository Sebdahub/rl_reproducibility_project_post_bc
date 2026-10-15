
"""Train one bootstrapped Gaussian MLP for PostBC."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external/dppo"))

from agent.dataset.sequence import StitchedSequenceDataset
from model.common.mlp_gaussian import Gaussian_MLP
from model.common.gaussian import GaussianModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--member", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="outputs/postbc/ensemble_residual")
    args = parser.parse_args()

    torch.set_num_threads(2)
    torch.manual_seed(args.seed + args.member)
    np.random.seed(args.seed + args.member)

    source = np.load(ROOT / "data/dppo/robomimic/lift/train.npz")
    lengths = source["traj_lengths"]
    boundaries = np.concatenate(([0], np.cumsum(lengths)))

    rng = np.random.default_rng(args.seed + args.member)
    selected = rng.choice(len(lengths), size=5, replace=True)

    indices = np.concatenate([
        np.arange(boundaries[i], boundaries[i + 1])
        for i in selected
    ])

    bootstrap_dir = ROOT / "data/dppo/robomimic/lift/bootstrap"
    bootstrap_dir.mkdir(parents=True, exist_ok=True)
    bootstrap_path = bootstrap_dir / f"member_{args.member:03d}.npz"

    np.savez_compressed(
        bootstrap_path,
        states=source["states"][indices],
        actions=source["actions"][indices],
        rewards=source["rewards"][indices],
        terminals=source["terminals"][indices],
        traj_lengths=lengths[selected],
    )

    dataset = StitchedSequenceDataset(
        dataset_path=str(bootstrap_path),
        horizon_steps=4,
        cond_steps=1,
        device="cpu",
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )

    network = Gaussian_MLP(
        action_dim=7,
        horizon_steps=4,
        cond_dim=19,
        mlp_dims=[512, 512, 512, 512], # added 512 to handle residual ambiguity
        residual_style=True, # left true to match the diffusion policy as said in the paper
        fixed_std=None,
    )

    model = GaussianModel(
        network=network,
        horizon_steps=4,
        device="cpu",
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-6,
    )

    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []

        for batch in loader:
            optimizer.zero_grad()

            loss, _ = model.loss(
                true_action=batch.actions,
                cond=batch.conditions,
                ent_coef=0.0,
            )

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite ensemble loss")

            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        mean_loss = float(np.mean(losses))
        history.append(mean_loss)

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Member {args.member:03d} | "
                f"Epoch {epoch}/{args.epochs} | "
                f"Loss {mean_loss:.5f}",
                flush=True,
            )

    output_dir=ROOT/args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_dir / f"member_{args.member:03d}.pt"

    torch.save(
        {
            "model": model.state_dict(),
            "selected_trajectories": selected.tolist(),
            "epochs": args.epochs,
            "config": vars(args),
        },
        checkpoint_path,
    )

    history_path = output_dir / f"member_{args.member:03d}_history.json"
    history_path.write_text(json.dumps(history, indent=2))

    print("\nTraining complete!")
    print("Selected trajectories:", selected.tolist())
    print("Checkpoint:", checkpoint_path)
    print("Initial loss:", round(history[0], 5))
    print("Final loss:", round(history[-1], 5))


if __name__ == "__main__":
    main()
