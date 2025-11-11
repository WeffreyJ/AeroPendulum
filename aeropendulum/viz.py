"""
Visualization helpers for the aeropendulum environment.

This module provides utility functions for running and visualizing
the aeropendulum environment with different policies.
"""

import time
from typing import Optional, Callable
import numpy as np
from .env import AeroPendulumEnv


def run_manual_visualization(
    policy_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    episodes: int = 3,
    dt_sleep: bool = True,
    **env_kwargs
):
    """
    Run the AeroPendulumEnv with 3D rendering.

    If policy_fn is None: use random actions.
    Otherwise: policy_fn(obs) -> action.

    Args:
        policy_fn: Function that takes observation and returns action.
                   If None, uses random actions.
        episodes: Number of episodes to run. Default 3.
        dt_sleep: Whether to sleep dt seconds between steps for real-time feel.
                  Default True.
        **env_kwargs: Additional keyword arguments passed to AeroPendulumEnv.
    """
    # Create environment with 3D rendering
    env = AeroPendulumEnv(render_mode="3d", **env_kwargs)

    print(f"Running {episodes} episode(s) with 3D visualization...")
    if policy_fn is None:
        print("Using random policy")
    else:
        print("Using provided policy function")

    for episode in range(episodes):
        print(f"\nEpisode {episode + 1}/{episodes}")
        obs, info = env.reset()
        episode_reward = 0.0
        step_count = 0

        while True:
            # Get action
            if policy_fn is None:
                action = env.action_space.sample()
            else:
                action = policy_fn(obs)
                # Ensure action is in correct format
                if isinstance(action, np.ndarray):
                    if action.shape != (1,):
                        action = action.reshape(1,)
                else:
                    action = np.array([action])

            # Step environment
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            step_count += 1

            # Sleep for real-time feel if requested
            if dt_sleep:
                time.sleep(env.dt)

            # Check if episode is done
            if terminated or truncated:
                print(
                    f"  Episode ended: steps={step_count}, "
                    f"cumulative_reward={episode_reward:.2f}, "
                    f"terminated={terminated}, truncated={truncated}"
                )
                break

    print("\nVisualization complete!")
    env.close()

