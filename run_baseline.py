"""
Run classical baseline controller (PD/PID) on aeropendulum environment.

This script evaluates a PD or PID controller and generates plots
comparable to the RL policy evaluation.
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from aeropendulum import AeroPendulumEnv
from classical_baselines import PDController, PIDController, reconstruct_theta_from_obs


def run_episode_with_controller(
    env, controller, episodes=1, seed=None
):
    """
    Run episode(s) with a classical controller.

    Args:
        env: AeroPendulumEnv instance
        controller: PDController or PIDController instance
        episodes: Number of episodes to run
        seed: Random seed

    Returns:
        List of episode data dictionaries
    """
    all_episodes = []

    for episode in range(episodes):
        controller.reset()
        obs, info = env.reset(seed=seed + episode if seed is not None else None)

        episode_data = {
            "t": [],
            "theta": [],
            "theta_deg": [],
            "theta_dot": [],
            "v": [],
            "reward": [],
            "theta_ref": [],
        }

        cumulative_reward = 0.0
        step = 0

        while True:
            # Reconstruct theta from observation
            theta = reconstruct_theta_from_obs(obs)
            theta_dot = obs[2]

            # Get current reference (may be time-varying)
            theta_ref = env._get_theta_ref()

            # Compute control voltage
            v = controller(theta, theta_dot, theta_ref, dt=env.dt)

            # Convert voltage to normalized action
            action = np.array([v / env.max_voltage])

            # Step environment
            obs, reward, terminated, truncated, info = env.step(action)

            # Record data
            t = step * env.dt
            episode_data["t"].append(t)
            episode_data["theta"].append(theta)
            episode_data["theta_deg"].append(np.degrees(theta))
            episode_data["theta_dot"].append(theta_dot)
            episode_data["v"].append(v)
            episode_data["reward"].append(reward)
            episode_data["theta_ref"].append(theta_ref)

            cumulative_reward += reward
            step += 1

            if terminated or truncated:
                break

        # Convert to numpy arrays
        for key in episode_data:
            episode_data[key] = np.array(episode_data[key])

        episode_data["cumulative_reward"] = cumulative_reward
        episode_data["episode_length"] = step

        all_episodes.append(episode_data)

    return all_episodes


def plot_episode(episode_data, save_path, controller_name=""):
    """
    Plot timeseries data for a single episode.

    Args:
        episode_data: Dictionary with timeseries arrays
        save_path: Path to save the figure
        controller_name: Name of controller for title
    """
    t = episode_data["t"]
    theta = episode_data["theta"]
    theta_ref = episode_data["theta_ref"]
    theta_dot = episode_data["theta_dot"]
    v = episode_data["v"]
    reward = episode_data["reward"]

    # Create figure with 4 subplots
    fig, axes = plt.subplots(4, 1, figsize=(10, 10))
    fig.suptitle(
        f"Aeropendulum Control - {controller_name}",
        fontsize=14,
    )

    # Plot 1: Angle
    axes[0].plot(t, theta, label="θ (rad)", linewidth=2)
    axes[0].plot(t, theta_ref, "r--", label="θ_ref", linewidth=2, alpha=0.7)
    axes[0].set_ylabel("Angle [rad]")
    axes[0].grid(True)
    axes[0].legend()
    axes[0].set_title("Pendulum Angle")

    # Plot 2: Angular rate
    axes[1].plot(t, theta_dot, label="θ̇ (rad/s)", linewidth=2, color="orange")
    axes[1].axhline(y=0, color="k", linestyle=":", alpha=0.5)
    axes[1].set_ylabel("Angular Rate [rad/s]")
    axes[1].grid(True)
    axes[1].legend()
    axes[1].set_title("Angular Velocity")

    # Plot 3: Voltage
    axes[2].plot(t, v, label="v (V)", linewidth=2, color="green")
    axes[2].axhline(y=0, color="k", linestyle=":", alpha=0.5)
    axes[2].set_ylabel("Voltage [V]")
    axes[2].set_xlabel("Time [s]")
    axes[2].grid(True)
    axes[2].legend()
    axes[2].set_title("Control Input (Voltage)")

    # Plot 4: Reward
    axes[3].plot(t, reward, label="Reward", linewidth=2, color="purple")
    axes[3].axhline(y=0, color="k", linestyle=":", alpha=0.5)
    axes[3].set_ylabel("Reward")
    axes[3].set_xlabel("Time [s]")
    axes[3].grid(True)
    axes[3].legend()
    axes[3].set_title("Instantaneous Reward")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved plot to {save_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Run classical baseline controller on aeropendulum"
    )
    parser.add_argument(
        "--controller",
        type=str,
        default="pd",
        choices=["pd", "pid"],
        help="Controller type: pd or pid (default: pd)",
    )
    parser.add_argument(
        "--kp",
        type=float,
        default=5.0,
        help="Proportional gain (default: 5.0)",
    )
    parser.add_argument(
        "--kd",
        type=float,
        default=2.0,
        help="Derivative gain (default: 2.0)",
    )
    parser.add_argument(
        "--ki",
        type=float,
        default=0.1,
        help="Integral gain for PID (default: 0.1)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=5,
        help="Number of episodes to run (default: 5)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed (default: None)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="regulation",
        choices=["regulation", "step_ref", "sine_ref"],
        help="Environment mode (default: regulation)",
    )

    args = parser.parse_args()

    # Create output directories
    os.makedirs("figures", exist_ok=True)

    print("=" * 60)
    print("Classical Baseline Controller Evaluation")
    print("=" * 60)
    print(f"Controller: {args.controller.upper()}")
    print(f"Kp: {args.kp}, Kd: {args.kd}")
    if args.controller == "pid":
        print(f"Ki: {args.ki}")
    print(f"Episodes: {args.episodes}")
    print(f"Mode: {args.mode}")
    print("=" * 60)

    # Create environment
    env = AeroPendulumEnv(render_mode=None, mode=args.mode)

    # Create controller
    if args.controller == "pd":
        controller = PDController(args.kp, args.kd, env.max_voltage)
        controller_name = f"PD (Kp={args.kp}, Kd={args.kd})"
    else:
        controller = PIDController(args.kp, args.ki, args.kd, env.max_voltage)
        controller_name = f"PID (Kp={args.kp}, Ki={args.ki}, Kd={args.kd})"

    # Run episodes
    print(f"\nRunning {args.episodes} episode(s)...")
    all_episodes = run_episode_with_controller(
        env, controller, episodes=args.episodes, seed=args.seed
    )

    # Print summary
    print("\n" + "=" * 60)
    print("Evaluation Summary")
    print("=" * 60)
    all_rewards = [ep["cumulative_reward"] for ep in all_episodes]
    all_lengths = [ep["episode_length"] for ep in all_episodes]
    print(f"  Mean cumulative reward: {np.mean(all_rewards):.2f} ± {np.std(all_rewards):.2f}")
    print(f"  Mean episode length: {np.mean(all_lengths):.1f} ± {np.std(all_lengths):.1f}")
    print(f"  Reward range: [{np.min(all_rewards):.2f}, {np.max(all_rewards):.2f}]")
    print(f"  Length range: [{np.min(all_lengths)}, {np.max(all_lengths)}]")

    # Plot each episode
    print("\nGenerating plots...")
    for i, episode_data in enumerate(all_episodes):
        plot_path = f"figures/baseline_{args.controller}_episode_{i}.png"
        plot_episode(episode_data, plot_path, controller_name=controller_name)

    env.close()

    print("\n" + "=" * 60)
    print("Evaluation complete!")
    print("=" * 60)
    print(f"\nPlots saved to figures/baseline_{args.controller}_episode_*.png")


if __name__ == "__main__":
    main()

