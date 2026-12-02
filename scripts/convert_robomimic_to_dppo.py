import argparse
import json
from pathlib import Path

import h5py
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument(
    "--source",
    type=Path,
    default=Path("data/lift/mh/lift_5_demos.hdf5"),
)
parser.add_argument(
    "--output",
    type=Path,
    default=Path("data/dppo/robomimic/lift/train.npz"),
)
parser.add_argument(
    "--stats",
    type=Path,
    default=Path("data/dppo/robomimic/lift/normalization.npz"),
)
parser.add_argument(
    "--reference-stats",
    type=Path,
    default=None,
    help="Use existing normalization statistics instead of recomputing them.",
)
parser.add_argument(
    "--num-demos",
    type=int,
    default=5,
)
# Expected dimensions after concatenating OBS_KEYS. Defaults are Lift (3 + 4 + 2 + 10 = 19);
# Square uses the same keys with a 14-dimensional "object" vector (3 + 4 + 2 + 14 = 23).
parser.add_argument("--obs-dim", type=int, default=19)
parser.add_argument("--action-dim", type=int, default=7)
args = parser.parse_args()

SOURCE = args.source
OUTPUT = args.output
STATS = args.stats

for destination in (OUTPUT, STATS):
    if destination.exists():
        parser.error(f"Refusing to overwrite existing file: {destination}")


OBS_KEYS = [
    "robot0_eef_pos",
    "robot0_eef_quat",
    "robot0_gripper_qpos",
    "object",
]

states = []
actions = []
rewards = []
lengths = []

with h5py.File(SOURCE, "r") as f:
    demos = sorted(
        f["data"].keys(),
        key=lambda x: int(x.split("_")[-1]),
    )

    assert len(demos) == args.num_demos, (
        f"Expected {args.num_demos} demos, found {len(demos)}"
    )

    for demo in demos:
        group = f["data"][demo]

        obs = np.concatenate(
            [group["obs"][key][:] for key in OBS_KEYS],
            axis=1,
        )
        act = group["actions"][:]
        rew = group["rewards"][:]

        assert obs.shape[1] == args.obs_dim, (
            f"{demo}: observation has {obs.shape[1]} dimensions, expected --obs-dim={args.obs_dim}"
        )
        assert act.shape[1] == args.action_dim, (
            f"{demo}: action has {act.shape[1]} dimensions, expected --action-dim={args.action_dim}"
        )
        assert len(obs) == len(act) == len(rew)

        states.append(obs)
        actions.append(act)
        rewards.append(rew)
        lengths.append(len(act))

raw_states = np.concatenate(states, axis=0)
raw_actions = np.concatenate(actions, axis=0)
rewards = np.concatenate(rewards, axis=0)

if args.reference_stats is not None:
    with np.load(args.reference_stats) as reference:
        obs_min = reference["obs_min"].copy()
        obs_max = reference["obs_max"].copy()
        action_min = reference["action_min"].copy()
        action_max = reference["action_max"].copy()
else:
    obs_min = raw_states.min(axis=0)
    obs_max = raw_states.max(axis=0)
    action_min = raw_actions.min(axis=0)
    action_max = raw_actions.max(axis=0)

# Match DPPO's min-max normalization.
states = (
    2 * (raw_states - obs_min) /
    (obs_max - obs_min + 1e-6) - 1
)
actions = (
    2 * (raw_actions - action_min) /
    (action_max - action_min + 1e-6) - 1
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    OUTPUT,
    states=states.astype(np.float32),
    actions=actions.astype(np.float32),
    rewards=rewards.astype(np.float32),
    terminals=np.zeros(len(states), dtype=bool),
    traj_lengths=np.array(lengths, dtype=np.int64),
)

np.savez_compressed(
    STATS,
    obs_min=obs_min,
    obs_max=obs_max,
    action_min=action_min,
    action_max=action_max,
)

print("Selected demos:", demos)
print("Trajectories:", len(lengths))
print("Transitions:", sum(lengths))
print("States shape:", states.shape)
print("Actions shape:", actions.shape)
print("Saved:", OUTPUT)
print("Normalization:", STATS)
