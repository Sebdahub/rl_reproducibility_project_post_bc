# STATUS: diagnostic (October 2026). Checks that a converted DPPO dataset loads; not needed for the results.
import sys
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external" / "dppo"))

from agent.dataset.sequence import StitchedSequenceDataset

dataset_path = ROOT / "data/dppo/robomimic/lift/train.npz"

dataset = StitchedSequenceDataset(
    dataset_path=str(dataset_path),
    horizon_steps=4,
    cond_steps=1,
    device="cpu",
)

print("Dataset length:", len(dataset))

sample = dataset[0]
print("Sample type:", type(sample))
print("Sample:", sample)

loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=True,
)

batch = next(iter(loader))

print("\nBatch type:", type(batch))

if hasattr(batch, "_fields"):
    for field in batch._fields:
        value = getattr(batch, field)
        print(field, value.shape if hasattr(value, "shape") else type(value))
elif isinstance(batch, dict):
    for key, value in batch.items():
        print(key, value.shape if hasattr(value, "shape") else type(value))
else:
    print(batch)

with np.load(dataset_path) as data:
    print("\nOriginal trajectory lengths:", data["traj_lengths"])
    print("Total transitions:", data["traj_lengths"].sum())

print("\nSUCCESS: DPPO dataset loader works!")
