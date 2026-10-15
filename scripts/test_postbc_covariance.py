"""Test posterior covariance from 10 residual Gaussian ensemble members."""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external/dppo"))

from model.common.mlp_gaussian import Gaussian_MLP
from agent.dataset.sequence import StitchedSequenceDataset

torch.set_num_threads(2)

DEVICE = "cpu"
NUM_MEMBERS = 10

dataset = StitchedSequenceDataset(
    dataset_path=str(ROOT / "data/dppo/robomimic/lift/train.npz"),
    horizon_steps=4,
    cond_steps=1,
    device=DEVICE,
)

# Use a small batch of real demonstration states.
states = torch.stack([
    dataset[i].conditions["state"]
    for i in range(8)
])

predictions = []

for i in range(NUM_MEMBERS):
    network = Gaussian_MLP(
        action_dim=7,
        horizon_steps=4,
        cond_dim=19,
        mlp_dims=[512, 512, 512, 512],
        residual_style=True,
        fixed_std=None,
    )

    checkpoint = torch.load(
        ROOT / f"outputs/postbc/ensemble_residual_500/member_{i:03d}.pt",
        map_location=DEVICE,
        weights_only=True,
    )

    network.load_state_dict({
        key.removeprefix("network."): value
        for key, value in checkpoint["model"].items()
    })
    network.eval()

    with torch.no_grad():
        means, scales = network({"state": states})

    predictions.append(means)
    print(f"Loaded member {i:03d}")

# Shape: (10 ensemble members, 8 states, 28 action dimensions)
predictions = torch.stack(predictions, dim=0)

# Centre the predictions across ensemble members.
centred = predictions - predictions.mean(dim=0, keepdim=True)

# Compute covariance separately for each state.
# Shape: (8, 28, 28)
covariance = torch.einsum(
    "nbi,nbj->bij",
    centred,
    centred,
) / (NUM_MEMBERS - 1)

# Sample correlated Gaussian noise without requiring a
# positive-definite Cholesky decomposition.
# One independent Gaussian weight per member and state.
# Shape: (10, 8)
noise_weights = torch.randn(
    NUM_MEMBERS,
    states.shape[0],
    device=centred.device,
    dtype=centred.dtype,
)

# Shape: (8, 28)
posterior_noise = torch.einsum(
    "nbi,nb->bi",
    centred,
    noise_weights,
) / (NUM_MEMBERS - 1) ** 0.5

assert predictions.shape == (10, 8, 28)
assert covariance.shape == (8, 28, 28)
assert posterior_noise.shape == (8, 28)
assert torch.isfinite(covariance).all()
assert torch.isfinite(posterior_noise).all()

print("\nEnsemble predictions:", tuple(predictions.shape))
print("Posterior covariance:", tuple(covariance.shape))
print("Posterior noise:", tuple(posterior_noise.shape))
print("Average marginal variance:",
      covariance.diagonal(dim1=-2, dim2=-1).mean().item())
print("Maximum marginal variance:",
      covariance.diagonal(dim1=-2, dim2=-1).max().item())
print("Covariance symmetric:",
      torch.allclose(covariance, covariance.transpose(-1, -2)))
print("All values finite:",
      bool(torch.isfinite(covariance).all()))

print("\nPostBC covariance test passed!")
