"""
Train SAC agent to hold aeropendulum upright (theta_ref = 0).

This script trains a Soft Actor-Critic (SAC) agent to stabilize the
aeropendulum at the upright position (theta = 0) from a wide range of
initial conditions.
"""

import argparse
import os
import numpy as np
from stable_baselines3 import SAC
from aeropendulum import AeroPendulumEnv


def make_env(seed: int | None = None, random_ref: bool = False) -> AeroPendulumEnv:
    """
    Create environment with custom reset for wide initial conditions.

    Args:
        seed: Random seed for environment
        random_ref: If True, randomize theta_ref each episode (for general setpoint control)

    Returns:
        Configured AeroPendulumEnv instance
    """
    env = AeroPendulumEnv(render_mode=None)
    env.theta_ref = 0.0  # upright by default

    # Store original reset method
    original_reset = env.reset

    # Custom reset with wider initial condition distribution
    def custom_reset(seed_inner=None, options=None):
        obs, info = original_reset(seed=seed_inner, options=options)

        # Randomize reference angle if requested (for general setpoint control)
        if random_ref:
            env.theta_ref = env.np_random.uniform(
                low=-np.deg2rad(45), high=np.deg2rad(45)
            )

        # Wide initial condition distribution for training
        theta0 = env.np_random.uniform(
            low=-np.deg2rad(60), high=np.deg2rad(60)
        )
        theta_dot0 = env.np_random.uniform(low=-5.0, high=5.0)

        env.state = np.array([theta0, theta_dot0], dtype=np.float32)
        env.steps = 0
        env.t = 0.0  # Reset simulation time

        # Clear trajectory trace
        env.trace_x = []
        env.trace_y = []
        env.trace_z = []

        return env._get_obs(), info

    env.reset = custom_reset  # type: ignore

    if seed is not None:
        env.reset(seed=seed)

    return env


def main():
    parser = argparse.ArgumentParser(
        description="Train SAC to hold aeropendulum upright."
    )
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--random-ref",
        action="store_true",
        help="Randomize theta_ref each episode (for general setpoint control)",
    )

    args = parser.parse_args()

    os.makedirs("models", exist_ok=True)
    os.makedirs("tb_logs", exist_ok=True)

    print("=" * 60)
    print("Aeropendulum Upright Training")
    print("=" * 60)
    print(f"Training timesteps: {args.timesteps}")
    print(f"Random seed: {args.seed}")
    if args.random_ref:
        print("Mode: General setpoint control (random theta_ref per episode)")
    else:
        print("Mode: Upright control (theta_ref = 0)")
    print("=" * 60)

    env = make_env(seed=args.seed, random_ref=args.random_ref)

    model = SAC(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        batch_size=256,
        buffer_size=100_000,
        gamma=0.99,
        tau=0.005,
        train_freq=1,
        gradient_steps=1,
        tensorboard_log="./tb_logs/aeropendulum_upright",
        seed=args.seed,
    )

    print(f"\nTraining for {args.timesteps} timesteps...")
    model.learn(total_timesteps=args.timesteps)

    model_path = "models/sac_upright"
    model.save(model_path)
    print(f"\nModel saved to {model_path}")

    print("\nTraining done. Quick eval...")
    returns = []
    episode_lengths = []

    for ep in range(5):
        obs, info = env.reset()
        done = False
        ep_ret = 0.0
        steps = 0

        while not done and steps < 500:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_ret += reward
            done = terminated or truncated
            steps += 1

        returns.append(ep_ret)
        episode_lengths.append(steps)
        print(f"Episode {ep+1}: return={ep_ret:.1f}, steps={steps}")

    print(f"\nMean return over 5 episodes: {np.mean(returns):.1f} ± {np.std(returns):.1f}")
    print(f"Mean episode length: {np.mean(episode_lengths):.1f} ± {np.std(episode_lengths):.1f}")

    env.close()

    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)
    print(f"\nTo visualize the trained policy, run:")
    print(f"  python visualize_upright.py")


if __name__ == "__main__":
    main()

