
import numpy as np
import robosuite as suite

# Create the Panda robot and Lift environment
env = suite.make(
    env_name="Lift",
    robots="Panda",
    has_renderer=False,
    has_offscreen_renderer=False,
    use_camera_obs=False,
    reward_shaping=False,
    control_freq=20,
    horizon=400,
)

try:
    obs = env.reset()

    print("Lift environment created successfully!")
    print("Action dimension:", env.action_dim)
    print("Observation keys:", list(obs.keys()))

    # Execute 100 random actions
    for step in range(100):
        action = np.random.uniform(
            -1.0, 1.0, size=env.action_dim
        )

        obs, reward, done, info = env.step(action)

        if step % 20 == 0:
            print(f"Step {step}: reward={reward}, done={done}")

        if done:
            print("Episode terminated early.")
            break

    print("SUCCESS: Lift simulation ran!")

finally:
    env.close()
