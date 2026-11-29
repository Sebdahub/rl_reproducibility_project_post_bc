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
from device_utils import resolve_device, to_cpu


# Lift values, used by all existing Lift experiments. Checkpoints written before the
# architecture was recorded (see "architecture" in the saved checkpoint) are Lift members.
LIFT_ARCHITECTURE = {"obs_dim": 19, "action_dim": 7, "horizon_steps": 4, "hidden_dim": 512}


# Network layouts (both use DPPO's ResidualMLP with Mish activations and a tanh output):
#   gaussian_mlp (default, all runs so far): mean path of DPPO's Gaussian_MLP = ResidualMLP body with four hidden
#       layers plus a separate output layer (in->H, residual block H->H->H, H->H, H->out). DPPO's ResidualMLP only
#       accepts an even number of hidden layers in this body, hence four instead of the paper's three.
#   diffusion: the layout of DPPO's diffusion policy MLP, i.e. the paper's "same architecture as the diffusion
#       policies" (App. D.1): ResidualMLP([in, H, H, H, out]) = in->H, residual block H->H->H, H->out.
LAYOUTS = ("gaussian_mlp", "diffusion")


class DeterministicEnsembleMLP(nn.Module):
    """Deterministic action-chunk predictor for one ensemble member (layout: see LAYOUTS)."""

    def __init__(self, obs_dim=19, action_dim=7, horizon_steps=4, hidden_dim=512, layout="gaussian_mlp"):
        super().__init__()
        if layout not in LAYOUTS:
            raise ValueError(f"Unknown layout {layout!r}; expected one of {LAYOUTS}")
        self.layout = layout

        if layout == "gaussian_mlp":
            self.mlp_base = ResidualMLP(
                [obs_dim, hidden_dim, hidden_dim, hidden_dim, hidden_dim],
                activation_type="Mish",
                out_activation_type="Mish",
            )
            self.mlp_mean = MLP(
                [hidden_dim, action_dim * horizon_steps],
                out_activation_type="Identity",
            )
        else:
            self.mlp = ResidualMLP(
                [obs_dim, hidden_dim, hidden_dim, hidden_dim, action_dim * horizon_steps],
                activation_type="Mish",
                out_activation_type="Identity",
            )

    def forward(self, cond):
        batch_size = len(cond["state"])
        state = cond["state"].reshape(batch_size, -1)
        if self.layout == "gaussian_mlp":
            prediction = self.mlp_mean(self.mlp_base(state))
        else:
            prediction = self.mlp(state)
        return torch.tanh(prediction)


def load_ensemble_member(path):
    """Rebuild a trained ensemble member with the architecture stored in its checkpoint."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("model_type") != "deterministic_mlp":
        raise ValueError(f"Checkpoint {path} is not a deterministic MLP")
    architecture = checkpoint.get("architecture", LIFT_ARCHITECTURE)
    network = DeterministicEnsembleMLP(**architecture)
    network.load_state_dict(checkpoint["model"])
    return network, architecture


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
    parser.add_argument("--device", type=str, default="cpu",
                        help="cpu (default, as in all earlier runs), cuda or cuda:N.")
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
    # Task dimensions and network width. Defaults are the Lift values. The paper uses the
    # same architecture and dimensions for the ensemble as for the diffusion policy
    # (App. D.1), i.e. --hidden-dim 1024 for Square.
    parser.add_argument("--obs-dim", type=int, default=19)
    parser.add_argument("--action-dim", type=int, default=7)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--layout", choices=LAYOUTS, default="gaussian_mlp",
                        help="Network layout (see LAYOUTS). Default = the 4-hidden-layer layout of all earlier runs.")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    torch.manual_seed(args.seed + args.member)
    np.random.seed(args.seed + args.member)

    source = np.load(ROOT / args.dataset_path)

    # Fail early (before writing any file) if the dataset does not match the requested dimensions.
    data_dims = (source["states"].shape[1], source["actions"].shape[1])
    if data_dims != (args.obs_dim, args.action_dim):
        raise ValueError(
            f"Dataset has (obs_dim, action_dim)={data_dims}, but "
            f"--obs-dim={args.obs_dim}, --action-dim={args.action_dim} were given."
        )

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
        device=device,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )

    architecture = {
        "obs_dim": args.obs_dim,
        "action_dim": args.action_dim,
        "horizon_steps": 4,
        "hidden_dim": args.hidden_dim,
    }
    if args.layout != "gaussian_mlp":  # earlier checkpoints have no "layout" entry (= gaussian_mlp)
        architecture["layout"] = args.layout
    network = DeterministicEnsembleMLP(**architecture).to(device)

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
            "model": to_cpu(network.state_dict()),
            "selected_trajectories": selected.tolist(),
            "epochs": args.epochs,
            "config": vars(args),
            "model_type": "deterministic_mlp",
            "architecture": architecture,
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
