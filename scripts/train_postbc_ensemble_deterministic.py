"""Train one bootstrapped deterministic MLP ensemble member for POSTBC.

Experimental implementation. Does not modify the Gaussian ensemble.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external/dppo"))

from agent.dataset.sequence import StitchedSequenceDataset
from model.common.mlp import MLP, ResidualMLP


class DeterministicEnsembleMLP(nn.Module):
    """Match the mean-prediction path of the existing Gaussian_MLP."""

    def __init__(self):
        super().__init__()

        self.mlp_base = ResidualMLP(
            [19, 512, 512, 512, 512],
            activation_type="Mish",
            out_activation_type="Mish",
        )
        self.mlp_mean = MLP(
            [512, 28],
            out_activation_type="Identity",
        )

    def forward(self, cond):
        batch_size = len(cond["state"])
        state = cond["state"].reshape(batch_size, -1)
        prediction = self.mlp_mean(self.mlp_base(state))
        return torch.tanh(prediction)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-path",
        type=str,
        default="data/dppo/robomimic/lift/train.npz",
        help="Prepared demonstration dataset, relative to the repository or absolute.",
    )
    parser.add_argument("--member", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/postbc/ensemble_deterministic",
    )
    parser.add_argument(
        "--bootstrap-dir",
        type=str,
        default="data/dppo/robomimic/lift/bootstrap_deterministic",
    )
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed + args.member)
    np.random.seed(args.seed + args.member)

    source = np.load(ROOT / args.dataset_path)
    lengths = source["traj_lengths"]
    if len(lengths) == 0:
        raise ValueError("The demonstration dataset contains no trajectories.")
    boundaries = np.concatenate(([0], np.cumsum(lengths)))

    # Draw as many trajectories as the source dataset contains, with replacement.
    rng = np.random.default_rng(args.seed + args.member)
    selected = rng.choice(len(lengths), size=len(lengths), replace=True)

    indices = np.concatenate([
        np.arange(boundaries[i], boundaries[i + 1])
        for i in selected
    ])

    bootstrap_dir = ROOT / args.bootstrap_dir
    bootstrap_dir.mkdir(parents=True, exist_ok=True)

    bootstrap_path = bootstrap_dir / f"member_{args.member:03d}.npz"

    if bootstrap_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing bootstrap: {bootstrap_path}"
        )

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

    network = DeterministicEnsembleMLP()

    optimizer = torch.optim.AdamW(
        network.parameters(),
        lr=1e-4,
        weight_decay=1e-6,
    )

    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_dir / f"member_{args.member:03d}.pt"
    history_path = output_dir / f"member_{args.member:03d}_history.json"

    for path in (checkpoint_path, history_path):
        if path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing result: {path}"
            )

    history = []

    for epoch in range(1, args.epochs + 1):
        network.train()
        losses = []

        for batch in loader:
            optimizer.zero_grad()

            predictions = network(batch.conditions)
            targets = batch.actions.reshape(predictions.shape)

            loss = torch.nn.functional.mse_loss(
                predictions,
                targets,
            )

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite ensemble loss")

            loss.backward()
            optimizer.step()

            losses.append(loss.item())

        mean_loss = float(np.mean(losses))
        history.append(mean_loss)

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"Member {args.member:03d} | "
                f"Epoch {epoch}/{args.epochs} | "
                f"MSE {mean_loss:.6f}",
                flush=True,
            )

    torch.save(
        {
            "model": network.state_dict(),
            "selected_trajectories": selected.tolist(),
            "epochs": args.epochs,
            "config": vars(args),
            "model_type": "deterministic_mlp",
        },
        checkpoint_path,
    )

    history_path.write_text(json.dumps(history, indent=2))

    print("\nTraining complete!")
    print("Selected trajectories:", selected.tolist())
    print("Checkpoint:", checkpoint_path)
    print("Initial MSE:", round(history[0], 6))
    print("Final MSE:", round(history[-1], 6))


if __name__ == "__main__":
    main()
