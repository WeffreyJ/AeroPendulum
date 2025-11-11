"""
Training script for aeropendulum using Stable-Baselines3 SAC.

This script trains a Soft Actor-Critic (SAC) agent to control the aeropendulum.
The trained model is saved to models/aeropendulum_sac.
"""

import argparse
import os
import json
from pathlib import Path
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env
from gymnasium.wrappers import RecordEpisodeStatistics
from aeropendulum import AeroPendulumEnv


def create_env(render_mode=None, env_kwargs=None):
    """Create and optionally wrap the aeropendulum environment."""
    if env_kwargs is None:
        env_kwargs = {}
    env = AeroPendulumEnv(render_mode=render_mode, **env_kwargs)
    # Wrap with episode statistics recorder for monitoring
    env = RecordEpisodeStatistics(env)
    return env


def load_config(config_path):
    """Load configuration from JSON file."""
    with open(config_path, "r") as f:
        config = json.load(f)
    return config


def evaluate_model(model, env, n_episodes=5, deterministic=True):
    """
    Evaluate a trained model on the environment.

    Args:
        model: Trained SAC model
        env: Environment instance
        n_episodes: Number of episodes to evaluate
        deterministic: Whether to use deterministic policy

    Returns:
        Dictionary with mean reward and mean episode length
    """
    episode_rewards = []
    episode_lengths = []

    for episode in range(n_episodes):
        obs, info = env.reset()
        episode_reward = 0.0
        episode_length = 0

        while True:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            episode_length += 1

            if terminated or truncated:
                break

        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)

    return {
        "mean_reward": np.mean(episode_rewards),
        "std_reward": np.std(episode_rewards),
        "mean_length": np.mean(episode_lengths),
        "std_length": np.std(episode_lengths),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train SAC agent on aeropendulum environment"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to JSON config file (overrides CLI args)",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="Total number of training timesteps",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Random seed"
    )
    parser.add_argument(
        "--logdir",
        type=str,
        default=None,
        help="TensorBoard log directory",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Learning rate",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size",
    )
    parser.add_argument(
        "--buffer-size",
        type=int,
        default=None,
        help="Replay buffer size",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=None,
        help="Discount factor",
    )

    args = parser.parse_args()

    # Load config if provided
    config = None
    if args.config:
        print(f"Loading config from {args.config}...")
        config = load_config(args.config)

    # Use config values with CLI args as overrides
    if config:
        env_kwargs = config.get("env", {})
        # Convert None strings to actual None
        for key, value in env_kwargs.items():
            if value == "null" or value is None:
                env_kwargs[key] = None

        timesteps = args.timesteps or config.get("training", {}).get("timesteps", 200000)
        seed = args.seed if args.seed is not None else config.get("training", {}).get("seed", 0)
        logdir = args.logdir or config.get("training", {}).get("logdir", "./tb_logs/aeropendulum_sac")
        learning_rate = args.learning_rate or config.get("training", {}).get("learning_rate", 3e-4)
        batch_size = args.batch_size or config.get("training", {}).get("batch_size", 256)
        buffer_size = args.buffer_size or config.get("training", {}).get("buffer_size", 100000)
        gamma = args.gamma or config.get("training", {}).get("gamma", 0.99)

        # Update reward weights if in config
        reward_config = config.get("reward", {})
        if reward_config:
            env_kwargs["w_theta"] = reward_config.get("w_theta", 2.0)
            env_kwargs["w_theta_dot"] = reward_config.get("w_theta_dot", 0.1)
            env_kwargs["w_u"] = reward_config.get("w_u", 0.001)
    else:
        # Use CLI args or defaults
        env_kwargs = {}
        timesteps = args.timesteps or 200000
        seed = args.seed if args.seed is not None else 0
        logdir = args.logdir or "./tb_logs/aeropendulum_sac"
        learning_rate = args.learning_rate or 3e-4
        batch_size = args.batch_size or 256
        buffer_size = args.buffer_size or 100000
        gamma = args.gamma or 0.99

    # Create output directory for models
    os.makedirs("models", exist_ok=True)

    print("=" * 60)
    print("Aeropendulum SAC Training")
    print("=" * 60)
    print(f"Training timesteps: {timesteps}")
    print(f"Random seed: {seed}")
    print(f"TensorBoard logdir: {logdir}")
    print(f"Learning rate: {learning_rate}")
    print(f"Batch size: {batch_size}")
    print(f"Buffer size: {buffer_size}")
    print(f"Gamma: {gamma}")
    if config:
        print(f"Config file: {args.config}")
    print("=" * 60)

    # Create environment
    print("\nCreating environment...")
    env = create_env(render_mode=None, env_kwargs=env_kwargs)

    # Create SAC model
    print("Creating SAC model...")
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        batch_size=batch_size,
        buffer_size=buffer_size,
        gamma=gamma,
        tensorboard_log=logdir,
        verbose=1,
        seed=seed,
    )

    # Train the model
    print(f"\nTraining for {timesteps} timesteps...")
    model.learn(total_timesteps=timesteps)

    # Save the model
    model_path = "models/aeropendulum_sac"
    print(f"\nSaving model to {model_path}...")
    model.save(model_path)
    print("Model saved!")

    # Post-training evaluation
    print("\n" + "=" * 60)
    print("Post-training Evaluation")
    print("=" * 60)
    eval_env = create_env(render_mode=None)
    eval_results = evaluate_model(model, eval_env, n_episodes=5, deterministic=True)

    print(f"\nEvaluation Results (5 episodes, deterministic policy):")
    print(f"  Mean cumulative reward: {eval_results['mean_reward']:.2f} ± {eval_results['std_reward']:.2f}")
    print(f"  Mean episode length: {eval_results['mean_length']:.1f} ± {eval_results['std_length']:.1f}")

    eval_env.close()
    env.close()

    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)
    print(f"\nTo visualize the trained policy, run:")
    print(f"  python visualize.py")
    print(f"\nTo evaluate and plot results, run:")
    print(f"  python eval_policy.py")


if __name__ == "__main__":
    main()

