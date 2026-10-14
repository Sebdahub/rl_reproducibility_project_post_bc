import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="data/lift/mh/low_dim_v15.hdf5",
    )
    parser.add_argument(
        "--output",
        default="data/lift/mh/lift_5_demos.hdf5",
    )
    parser.add_argument("--num-demos", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(input_path, "r") as src:
        demo_ids = sorted(
            src["data"].keys(),
            key=lambda x: int(x.split("_")[-1]),
        )

        if not 1 <= args.num_demos <= len(demo_ids):
            raise ValueError("Invalid number of demonstrations")

        rng = np.random.default_rng(args.seed)
        selected = rng.choice(
            demo_ids,
            size=args.num_demos,
            replace=False,
        ).tolist()

        selected.sort(key=lambda x: int(x.split("_")[-1]))

        with h5py.File(output_path, "w") as dst:
            dst_data = dst.create_group("data")

            for key, value in src["data"].attrs.items():
                if key != "total":
                    dst_data.attrs[key] = value

            total_steps = 0

            for demo_id in selected:
                src.copy(
                    src["data"][demo_id],
                    dst_data,
                    name=demo_id,
                )
                total_steps += len(src["data"][demo_id]["actions"])

            dst_data.attrs["total"] = total_steps

            # Preserve applicable train / validation masks.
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

            dst.attrs["selection_seed"] = args.seed
            dst.attrs["selected_demos"] = json.dumps(selected)

    manifest = {
        "source_dataset": str(input_path),
        "num_demos": args.num_demos,
        "seed": args.seed,
        "selected_demos": selected,
        "total_transitions": total_steps,
    }

    manifest_path = output_path.with_suffix(".json")
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n"
    )

    print("Selected demonstrations:", selected)
    print("Total transitions:", total_steps)
    print("Dataset saved to:", output_path)
    print("Manifest saved to:", manifest_path)


if __name__ == "__main__":
    main()
