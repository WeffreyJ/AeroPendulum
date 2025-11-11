"""
Visualize trained SAC policy stabilizing aeropendulum upright in 3D.

This script loads the trained 'sac_upright' model and displays the
pendulum converging to and holding the upright position (theta_ref = 0)
from various initial conditions.
"""

import time
import numpy as np
from stable_baselines3 import SAC
from aeropendulum import AeroPendulumEnv


if __name__ == "__main__":
    print("=" * 60)
    print("Aeropendulum Upright Visualization")
    print("=" * 60)
    print("Loading trained model...")

    try:
        env = AeroPendulumEnv(render_mode="3d")
        env.theta_ref = 0.0  # upright

        model = SAC.load("models/sac_upright", env=env)
        print("Model loaded successfully!")
    except FileNotFoundError:
        print("Error: Model file 'models/sac_upright' not found.")
        print("Please train a model first:")
        print("  python train_upright.py --timesteps 200000")
        exit(1)
    except Exception as e:
        print(f"Error loading model: {e}")
        exit(1)

    print("\nRunning 3 episodes with 3D visualization...")
    print("Close the visualization window to stop.\n")

    for ep in range(3):
        print(f"Episode {ep + 1}/3")
        obs, info = env.reset()

        # Randomize initial state for visualization
        theta0 = env.np_random.uniform(
            low=-np.deg2rad(45), high=np.deg2rad(45)
        )
        theta_dot0 = env.np_random.uniform(low=-3.0, high=3.0)
        env.state = np.array([theta0, theta_dot0], dtype=np.float32)
        env.steps = 0
        env.t = 0.0

        # Clear trajectory trace
        env.trace_x = []
        env.trace_y = []
        env.trace_z = []

        obs = env._get_obs()
        done = False
        step = 0

        while not done and step < 500:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            env.render()

            done = terminated or truncated
            step += 1

            # Slow down to real-time
            time.sleep(env.dt)

        print(f"  Episode finished: {step} steps\n")

    env.close()
    print("=" * 60)
    print("Visualization complete!")
    print("=" * 60)

