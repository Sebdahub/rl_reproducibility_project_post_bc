import json
from pathlib import Path

import h5py
import numpy as np

SOURCE = Path("data/lift/mh/lift_5_demos.hdf5")
OUTPUT = Path("data/dppo/robomimic/lift/train.npz")
STATS = Path("data/dppo/robomimic/lift/normalization.npz")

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

    assert len(demos) == 5, f"Expected 5 demos, found {len(demos)}"

    for demo in demos:
        group = f["data"][demo]

        obs = np.concatenate(
            [group["obs"][key][:] for key in OBS_KEYS],
            axis=1,
        )
        act = group["actions"][:]
        rew = group["rewards"][:]

        assert obs.shape[1] == 19
        assert act.shape[1] == 7
        assert len(obs) == len(act) == len(rew)

        states.append(obs)
        actions.append(act)
        rewards.append(rew)
        lengths.append(len(act))

raw_states = np.concatenate(states, axis=0)
raw_actions = np.concatenate(actions, axis=0)
rewards = np.concatenate(rewards, axis=0)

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
