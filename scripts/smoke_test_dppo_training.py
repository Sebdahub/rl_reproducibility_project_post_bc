"""One CPU optimizer step using DPPO's Lift diffusion policy."""

import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external" / "dppo"))

from agent.dataset.sequence import StitchedSequenceDataset
from model.diffusion.mlp_diffusion import DiffusionMLP
from model.diffusion.diffusion import DiffusionModel


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)

    # Load the five-demonstration Lift dataset.
    dataset = StitchedSequenceDataset(
        dataset_path=str(
            ROOT / "data/dppo/robomimic/lift/train.npz"
        ),
        horizon_steps=4,
        cond_steps=1,
        device="cpu",
    )

    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0,
    )

    batch = next(iter(loader))

    print("Training samples:", len(dataset))
    print("Action batch:", batch.actions.shape)
    print("Observation batch:", batch.conditions["state"].shape)

    assert batch.actions.shape == (8, 4, 7)
    assert batch.conditions["state"].shape == (8, 1, 19)

    # Original DPPO Lift diffusion MLP architecture.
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
        denoising_steps=20,
        predict_epsilon=True,
        denoised_clip_value=1.0,
        device="cpu",
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-6,
    )

    # Save one parameter tensor to verify it changes.
    parameter = next(model.parameters())
    before = parameter.detach().clone()

    # Forward pass: predict diffusion noise.
    model.train()
    loss = model.loss(
        batch.actions,
        batch.conditions,
    )

    print("Initial loss:", loss.item())
    assert torch.isfinite(loss), "Loss is not finite!"

    # Backward pass and optimizer update.
    optimizer.zero_grad()
    loss.backward()

    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0,
    )

    assert torch.isfinite(grad_norm), "Gradient is not finite!"

    optimizer.step()

    change = (parameter.detach() - before).abs().max().item()

    print("Gradient norm:", grad_norm.item())
    print("Maximum parameter change:", change)

    assert change > 0, "Optimizer did not update the model!"

    print("\nSUCCESS: DPPO diffusion policy trained for one step on CPU!")


if __name__ == "__main__":
    main()
