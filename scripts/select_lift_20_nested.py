import json
from pathlib import Path

import h5py
import numpy as np

source = Path("data/lift/mh/low_dim_v15.hdf5")
original = Path("data/lift/mh/lift_5_demos.hdf5")
output = Path("data/lift/mh/lift_20_demos_nested42.hdf5")
manifest = output.with_suffix(".json")

if output.exists() or manifest.exists():
    raise FileExistsError("Output or manifest already exists; refusing to overwrite.")

with h5py.File(source, "r") as src, h5py.File(original, "r") as base:
    original_ids = sorted(base["data"].keys(), key=lambda x: int(x.split("_")[-1]))
    assert len(original_ids) == 5

    available = sorted(
        set(src["data"].keys()) - set(original_ids),
        key=lambda x: int(x.split("_")[-1]),
    )

    rng = np.random.default_rng(42)
    additional = rng.choice(available, size=15, replace=False).tolist()
    selected = sorted(original_ids + additional, key=lambda x: int(x.split("_")[-1]))

    with h5py.File(output, "x") as dst:
        dst_data = dst.create_group("data")

        for key, value in src["data"].attrs.items():
            if key != "total":
                dst_data.attrs[key] = value

        total_steps = 0
        for demo_id in selected:
            src.copy(src["data"][demo_id], dst_data, name=demo_id)
            total_steps += len(src["data"][demo_id]["actions"])

        dst_data.attrs["total"] = total_steps
        dst.attrs["selection_seed"] = 42
        dst.attrs["selected_demos"] = json.dumps(selected)

        if "mask" in src:
            dst_mask = dst.create_group("mask")
            selected_set = set(selected)
            for name, dataset in src["mask"].items():
                values = [
                    value for value in dataset.asstr()[()]
                    if value in selected_set
                ]
                if values:
                    dst_mask.create_dataset(
                        name,
                        data=values,
                        dtype=h5py.string_dtype("utf-8"),
                    )

manifest.write_text(json.dumps({
    "source_dataset": str(source),
    "original_five": original_ids,
    "additional_fifteen": additional,
    "selected_demos": selected,
    "num_demos": 20,
    "seed": 42,
    "total_transitions": total_steps,
}, indent=2) + "\n")

print("Original five:", original_ids)
print("Additional fifteen:", additional)
print("Total demonstrations:", len(selected))
print("Total transitions:", total_steps)
print("Saved:", output)
print("Manifest:", manifest)
