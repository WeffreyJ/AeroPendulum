"""
Evaluation script for trained aeropendulum policy.

This script loads a trained model, runs evaluation episodes, logs timeseries data,
and generates plots of the controller's behavior.
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import SAC
from aeropendulum import AeroPendulumEnv


def load_model(model_path="models/aeropendulum_sac"):
    """Load a trained SAC model."""
    print(f"Loading model from {model_path}...")
    env = AeroPendulumEnv(render_mode=None)
    model = SAC.load(model_path, env=env)
    return model, env


def run_episode(
    env, model=None, policy_type="trained", seed=None
):
    """
    Run a single episode and collect timeseries data.

    Args:
        env: Environment instance
        model: Trained model (required if policy_type="trained")
        policy_type: "trained", "random", or "zero"
        seed: Random seed for episode

    Returns:
        Dictionary with timeseries arrays: t, theta, theta_deg, theta_dot, v, reward
    """
    obs, info = env.reset(seed=seed)
    episode_data = {
        "t": [],
        "theta": [],
        "theta_deg": [],
        "theta_dot": [],
        "v": [],
        "reward": [],
    }

    cumulative_reward = 0.0
    step = 0

    while True:
        # Get action based on policy type
        if policy_type == "trained":
            if model is None:
                raise ValueError("Model required for trained policy")
            action, _ = model.predict(obs, deterministic=True)
        elif policy_type == "random":
            action = env.action_space.sample()
        elif policy_type == "zero":
            action = np.array([0.0])
        else:
            raise ValueError(f"Unknown policy_type: {policy_type}")

        # Step environment
        obs, reward, terminated, truncated, info = env.step(action)

        # Compute voltage from action
        v = float(action[0]) * env.max_voltage if isinstance(action, np.ndarray) else action * env.max_voltage

        # Get current state
        theta, theta_dot = env.state

        # Record data
        t = step * env.dt
        episode_data["t"].append(t)
        episode_data["theta"].append(theta)
        episode_data["theta_deg"].append(np.degrees(theta))
        episode_data["theta_dot"].append(theta_dot)
        episode_data["v"].append(v)
        episode_data["reward"].append(reward)

        cumulative_reward += reward
        step += 1

        if terminated or truncated:
            break

    # Convert to numpy arrays
    for key in episode_data:
        episode_data[key] = np.array(episode_data[key])

    episode_data["cumulative_reward"] = cumulative_reward
    episode_data["episode_length"] = step

    return episode_data


def plot_episode(episode_data, save_path, theta_ref=0.0, policy_label=""):
    """
    Plot timeseries data for a single episode.

    Args:
        episode_data: Dictionary with t, theta, theta_dot, v, reward arrays
        save_path: Path to save the figure
        theta_ref: Reference angle (rad)
        policy_label: Label for the policy (for legend)
    """
    t = episode_data["t"]
    theta = episode_data["theta"]
    theta_dot = episode_data["theta_dot"]
    v = episode_data["v"]
    reward = episode_data["reward"]

    # Create figure with 4 subplots
    fig, axes = plt.subplots(4, 1, figsize=(10, 10))
    fig.suptitle(f"Aeropendulum Control Performance{(' - ' + policy_label) if policy_label else ''}", fontsize=14)

    # Plot 1: Angle
    axes[0].plot(t, theta, label="θ (rad)", linewidth=2)
    axes[0].axhline(y=theta_ref, color="r", linestyle="--", label=f"θ_ref = {theta_ref:.2f} rad")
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


def plot_phase_portrait(episode_data, save_path, policy_label=""):
    """
    Plot phase portrait (theta_dot vs theta) for an episode.

    Args:
        episode_data: Dictionary with theta and theta_dot arrays
        save_path: Path to save the figure
        policy_label: Label for the policy
    """
    theta = episode_data["theta"]
    theta_dot = episode_data["theta_dot"]

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    ax.plot(theta, theta_dot, "b-", linewidth=1.5, alpha=0.7)
    ax.scatter(
        theta[0],
        theta_dot[0],
        color="green",
        s=100,
        marker="o",
        label="Start",
        zorder=5,
    )
    ax.scatter(
        theta[-1],
        theta_dot[-1],
        color="red",
        s=100,
        marker="s",
        label="End",
        zorder=5,
    )
    ax.set_xlabel("Angle θ [rad]")
    ax.set_ylabel("Angular Rate θ̇ [rad/s]")
    ax.set_title(f"Phase Portrait{(' - ' + policy_label) if policy_label else ''}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.axhline(y=0, color="k", linestyle=":", alpha=0.5)
    ax.axvline(x=0, color="k", linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved phase portrait to {save_path}")


def plot_energy(episode_data, env, save_path, policy_label=""):
    """
    Plot energy vs time for an episode.

    Energy = 0.5 * M * l² * theta_dot² + M * g * l * (1 - cos(theta))

    Args:
        episode_data: Dictionary with t, theta, theta_dot arrays
        env: Environment instance (for M, l, g)
        save_path: Path to save the figure
        policy_label: Label for the policy
    """
    t = episode_data["t"]
    theta = episode_data["theta"]
    theta_dot = episode_data["theta_dot"]

    # Compute energy
    kinetic = 0.5 * env.M * env.l**2 * theta_dot**2
    potential = env.M * env.g * env.l * (1 - np.cos(theta))
    total_energy = kinetic + potential

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.plot(t, total_energy, "b-", linewidth=2, label="Total Energy")
    ax.plot(t, kinetic, "r--", linewidth=1.5, alpha=0.7, label="Kinetic")
    ax.plot(t, potential, "g--", linewidth=1.5, alpha=0.7, label="Potential")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Energy [J]")
    ax.set_title(f"Energy vs Time{(' - ' + policy_label) if policy_label else ''}")
    ax.grid(True)
    ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved energy plot to {save_path}")


def plot_comparison(episode_data_dict, save_path, theta_ref=0.0):
    """
    Plot comparison of multiple policies on the same figure.

    Args:
        episode_data_dict: Dictionary mapping policy names to episode data
        save_path: Path to save the figure
        theta_ref: Reference angle (rad)
    """
    fig, axes = plt.subplots(4, 1, figsize=(12, 10))
    fig.suptitle("Aeropendulum Control: Policy Comparison", fontsize=14)

    colors = {"trained": "blue", "random": "red", "zero": "gray"}
    linestyles = {"trained": "-", "random": "--", "zero": ":"}

    # Plot 1: Angle
    for policy_name, data in episode_data_dict.items():
        axes[0].plot(
            data["t"],
            data["theta"],
            label=f"{policy_name.capitalize()} Policy",
            linewidth=2,
            color=colors.get(policy_name, "black"),
            linestyle=linestyles.get(policy_name, "-"),
        )
    axes[0].axhline(y=theta_ref, color="r", linestyle="--", alpha=0.7, label=f"θ_ref = {theta_ref:.2f} rad")
    axes[0].set_ylabel("Angle [rad]")
    axes[0].grid(True)
    axes[0].legend()
    axes[0].set_title("Pendulum Angle")

    # Plot 2: Angular rate
    for policy_name, data in episode_data_dict.items():
        axes[1].plot(
            data["t"],
            data["theta_dot"],
            label=f"{policy_name.capitalize()} Policy",
            linewidth=2,
            color=colors.get(policy_name, "black"),
            linestyle=linestyles.get(policy_name, "-"),
        )
    axes[1].axhline(y=0, color="k", linestyle=":", alpha=0.3)
    axes[1].set_ylabel("Angular Rate [rad/s]")
    axes[1].grid(True)
    axes[1].legend()
    axes[1].set_title("Angular Velocity")

    # Plot 3: Voltage
    for policy_name, data in episode_data_dict.items():
        axes[2].plot(
            data["t"],
            data["v"],
            label=f"{policy_name.capitalize()} Policy",
            linewidth=2,
            color=colors.get(policy_name, "black"),
            linestyle=linestyles.get(policy_name, "-"),
        )
    axes[2].axhline(y=0, color="k", linestyle=":", alpha=0.3)
    axes[2].set_ylabel("Voltage [V]")
    axes[2].set_xlabel("Time [s]")
    axes[2].grid(True)
    axes[2].legend()
    axes[2].set_title("Control Input (Voltage)")

    # Plot 4: Reward
    for policy_name, data in episode_data_dict.items():
        axes[3].plot(
            data["t"],
            data["reward"],
            label=f"{policy_name.capitalize()} Policy",
            linewidth=2,
            color=colors.get(policy_name, "black"),
            linestyle=linestyles.get(policy_name, "-"),
        )
    axes[3].axhline(y=0, color="k", linestyle=":", alpha=0.3)
    axes[3].set_ylabel("Reward")
    axes[3].set_xlabel("Time [s]")
    axes[3].grid(True)
    axes[3].legend()
    axes[3].set_title("Instantaneous Reward")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved comparison plot to {save_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate trained aeropendulum policy"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/aeropendulum_sac",
        help="Path to trained model (default: models/aeropendulum_sac)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=5,
        help="Number of evaluation episodes (default: 5)",
    )
    parser.add_argument(
        "--comparison",
        action="store_true",
        help="Run comparison mode (trained vs random vs zero policy)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for evaluation (default: None)",
    )
    parser.add_argument(
        "--phase-portrait",
        action="store_true",
        help="Generate phase portrait plots",
    )
    parser.add_argument(
        "--energy",
        action="store_true",
        help="Generate energy plots",
    )
    parser.add_argument(
        "--randomize-params",
        action="store_true",
        help="Enable parameter randomization for robust evaluation",
    )
    parser.add_argument(
        "--disturbance-mode",
        type=str,
        default="none",
        choices=["none", "impulse", "gust"],
        help="Disturbance mode for robust evaluation (default: none)",
    )

    args = parser.parse_args()

    # Create output directories
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    print("=" * 60)
    print("Aeropendulum Policy Evaluation")
    print("=" * 60)

    if args.comparison:
        # Comparison mode: run with different policies
        print("\nRunning comparison mode (trained vs random vs zero)...")
        env = AeroPendulumEnv(render_mode=None)
        model, _ = load_model(args.model_path)

        episode_data_dict = {}
        policies = ["trained", "random", "zero"]

        for policy_type in policies:
            print(f"\nRunning episode with {policy_type} policy...")
            if policy_type == "trained":
                data = run_episode(env, model, policy_type="trained", seed=args.seed)
            else:
                data = run_episode(env, None, policy_type=policy_type, seed=args.seed)
            episode_data_dict[policy_type] = data
            print(f"  Cumulative reward: {data['cumulative_reward']:.2f}")
            print(f"  Episode length: {data['episode_length']} steps")

        # Plot comparison
        comparison_path = "figures/policy_comparison.png"
        plot_comparison(episode_data_dict, comparison_path, theta_ref=env.theta_ref)

        env.close()

    else:
        # Standard evaluation mode (with optional robust evaluation)
        # Create environment with optional randomization/disturbances
        env_kwargs = {}
        if args.randomize_params:
            env_kwargs["randomize_params"] = True
            env_kwargs["param_noise_std"] = 0.1
        if args.disturbance_mode != "none":
            env_kwargs["disturbance_mode"] = args.disturbance_mode
            if args.disturbance_mode == "impulse":
                env_kwargs["impulse_times"] = [2.0, 5.0]  # Example impulse times
                env_kwargs["impulse_magnitude"] = 1.0

        env = AeroPendulumEnv(render_mode=None, **env_kwargs)
        model = SAC.load(args.model_path, env=env)

        if args.randomize_params or args.disturbance_mode != "none":
            print(f"\nRobust evaluation mode:")
            if args.randomize_params:
                print(f"  Parameter randomization: ENABLED")
            if args.disturbance_mode != "none":
                print(f"  Disturbance mode: {args.disturbance_mode}")

        print(f"\nRunning {args.episodes} evaluation episode(s)...")
        all_rewards = []
        all_lengths = []
        all_episodes = []

        for episode in range(args.episodes):
            print(f"\nEpisode {episode + 1}/{args.episodes}")
            seed = args.seed + episode if args.seed is not None else None
            episode_data = run_episode(
                env, model, policy_type="trained", seed=seed
            )

            all_rewards.append(episode_data["cumulative_reward"])
            all_lengths.append(episode_data["episode_length"])
            all_episodes.append(episode_data)

            print(f"  Cumulative reward: {episode_data['cumulative_reward']:.2f}")
            print(f"  Episode length: {episode_data['episode_length']} steps")

            # Save episode data
            episode_file = f"results/episode_{episode}.npz"
            np.savez(
                episode_file,
                t=episode_data["t"],
                theta=episode_data["theta"],
                theta_deg=episode_data["theta_deg"],
                theta_dot=episode_data["theta_dot"],
                v=episode_data["v"],
                reward=episode_data["reward"],
            )
            print(f"  Saved data to {episode_file}")

            # Plot episode
            plot_path = f"figures/episode_{episode}.png"
            plot_episode(episode_data, plot_path, theta_ref=env.theta_ref, policy_label="Trained Policy")

            # Plot phase portrait (if requested or for first episode)
            if args.phase_portrait or episode == 0:
                phase_path = f"figures/episode_{episode}_phase_portrait.png"
                plot_phase_portrait(episode_data, phase_path, policy_label="Trained Policy")

            # Plot energy (if requested or for first episode)
            if args.energy or episode == 0:
                energy_path = f"figures/episode_{episode}_energy.png"
                plot_energy(episode_data, env, energy_path, policy_label="Trained Policy")

        # Print summary statistics
        print("\n" + "=" * 60)
        print("Evaluation Summary")
        print("=" * 60)
        print(f"  Mean cumulative reward: {np.mean(all_rewards):.2f} ± {np.std(all_rewards):.2f}")
        print(f"  Mean episode length: {np.mean(all_lengths):.1f} ± {np.std(all_lengths):.1f}")
        print(f"  Reward range: [{np.min(all_rewards):.2f}, {np.max(all_rewards):.2f}]")
        print(f"  Length range: [{np.min(all_lengths)}, {np.max(all_lengths)}]")

        # Robust evaluation: count safety violations
        if args.randomize_params or args.disturbance_mode != "none":
            # Check how many episodes terminated due to safety limits
            # (This would require tracking terminated flag in run_episode)
            print(f"\nRobust Evaluation Metrics:")
            print(f"  Episodes completed: {len(all_episodes)}")
            # Note: Would need to track termination reasons for full robust eval

        env.close()

    print("\n" + "=" * 60)
    print("Evaluation complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()

