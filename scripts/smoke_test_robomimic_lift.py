# STATUS: diagnostic (October 2026). Checks that Robomimic Lift loads and steps; not needed for the results.


import numpy as np

from robomimic.utils import obs_utils as ObsUtils
from robomimic.envs.env_robosuite import EnvRobosuite

# Initialize Robomimic's observation modalities
ObsUtils.initialize_obs_utils_with_obs_specs({
    "obs": {
        "low_dim": [
            "robot0_eef_pos",
            "robot0_eef_quat",
            "robot0_gripper_qpos",
            "object",
        ],
        "rgb": [],
    }
})

env = EnvRobosuite(
    env_name="Lift",
    robots="Panda",
    render=False,
    render_offscreen=False,
    use_image_obs=False,
    control_freq=20,
    horizon=400,
)


try:
    obs = env.reset()

    print("Robomimic Lift created successfully!")
    print("Observation keys:", list(obs.keys()))
    print("Action dimension:", env.action_dimension)

    for step in range(20):
        action = np.random.uniform(
            low=-1.0,
            high=1.0,
            size=env.action_dimension,
        )

        obs, reward, done, info = env.step(action)

        if step % 5 == 0:
            print(f"Step {step}: reward={reward}, done={done}")

        if done:
            break

    print("SUCCESS: Robomimic Lift simulation ran!")

finally:
    env.env.close()
