import json
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np
import robomimic.utils.obs_utils as ObsUtils
import robomimic.utils.env_utils as EnvUtils

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "data/lift/mh/lift_5_demos.hdf5"
OUTPUT = ROOT / "results/videos/lift/experts"

KEYS = [
    "robot0_eef_pos",
    "robot0_eef_quat",
    "robot0_gripper_qpos",
    "object",
]

ObsUtils.initialize_obs_modality_mapping_from_dict({
    "low_dim": KEYS
})

with open(ROOT / "configs/lift/env_meta_v15.json") as f:
    metadata = json.load(f)

env = EnvUtils.create_env_from_metadata(
    env_meta=metadata,
    render=False,
    render_offscreen=True,
    use_image_obs=False,
)

OUTPUT.mkdir(parents=True, exist_ok=True)

# Match the order of the five trajectories in train.npz.
demo_names = [
    "demo_26",
    "demo_129",
    "demo_131",
    "demo_195",
    "demo_229",
]

with h5py.File(DATASET, "r") as f:
    for index, name in enumerate(demo_names, start=1):
        demo = f["data"][name]
        states = demo["states"]

        output_path = OUTPUT / f"expert_{index:02d}_{name}.mp4"

        if output_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite {output_path}"
            )

        print(
            f"Recording expert {index}/5: "
            f"{name}, {len(states)} frames",
            flush=True,
        )

        # Initialize the simulation before restoring saved states.
        env.reset()

        with imageio.get_writer(
            str(output_path),
            fps=20,
            codec="libx264",
        ) as writer:
            for state in states:
                env.reset_to({"states": state})

                frame = env.render(
                    mode="rgb_array",
                    height=256,
                    width=256,
                    camera_name="agentview",
                )

                writer.append_data(
                    np.asarray(frame, dtype=np.uint8)
                )

        print(f"Saved: {output_path}", flush=True)

print("\nAll five expert videos recorded successfully!")
