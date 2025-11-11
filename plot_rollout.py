"""
Plot timeseries, phase portrait, and energy from rollout NPZ file.

This script loads a .npz file from eval_rollout_log.py and generates
comprehensive plots: theta(t), theta_dot(t), voltage(t), reward(t),
energy(t), and phase portrait.
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from aeropendulum import AeroPendulumEnv


def main():
    parser = argparse.ArgumentParser(
        description="Plot rollout data from NPZ file"
    )
    parser.add_argument(
        "--file",
        type=str,
        default="results/upright_rollout_0.npz",
        help="Path to NPZ file (default: results/upright_rollout_0.npz)",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="figures",
        help="Directory to save plots (default: figures)",
    )

    args = parser.parse_args()

    if not os.path.exists(args.file):
        print(f"Error: File '{args.file}' not found.")
        print("Please run eval_rollout_log.py first to generate data.")
        return

    print(f"Loading data from {args.file}...")
    data = np.load(args.file)

    t = data["t"]
    theta = data["theta"]
    theta_deg = data["theta_deg"]
    theta_dot = data["theta_dot"]
    v = data["v"]
    reward = data["reward"]

    # Get physical parameters for energy calculation
    env = AeroPendulumEnv(render_mode=None)
    M, l, g = env.M, env.l, env.g
    env.close()

    # Compute energy
    E = 0.5 * M * (l**2) * theta_dot**2 + M * g * l * (1 - np.cos(theta))

    os.makedirs(args.save_dir, exist_ok=True)

    print(f"\nGenerating plots...")

    # 1. θ(t) vs time
    plt.figure(figsize=(10, 6))
    plt.plot(t, theta_deg, label="θ [deg]", linewidth=2)
    plt.axhline(0.0, color="k", linestyle="--", label="θ_ref = 0°", alpha=0.7)
    plt.xlabel("Time [s]")
    plt.ylabel("Angle [deg]")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.title("Pendulum Angle vs Time")
    plt.tight_layout()
    plt.savefig(f"{args.save_dir}/rollout_theta.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {args.save_dir}/rollout_theta.png")

    # 2. θ̇(t) vs time
    plt.figure(figsize=(10, 6))
    plt.plot(t, theta_dot, label="θ̇ [rad/s]", linewidth=2, color="orange")
    plt.axhline(0.0, color="k", linestyle=":", alpha=0.5)
    plt.xlabel("Time [s]")
    plt.ylabel("Angular Rate [rad/s]")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.title("Angular Rate vs Time")
    plt.tight_layout()
    plt.savefig(f"{args.save_dir}/rollout_theta_dot.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {args.save_dir}/rollout_theta_dot.png")

    # 3. v(t) vs time
    plt.figure(figsize=(10, 6))
    plt.plot(t, v, label="v [V]", linewidth=2, color="green")
    plt.axhline(0.0, color="k", linestyle=":", alpha=0.5)
    plt.xlabel("Time [s]")
    plt.ylabel("Voltage [V]")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.title("Control Input (Voltage) vs Time")
    plt.tight_layout()
    plt.savefig(f"{args.save_dir}/rollout_voltage.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {args.save_dir}/rollout_voltage.png")

    # 4. reward(t) vs time
    plt.figure(figsize=(10, 6))
    plt.plot(t, reward, label="Reward", linewidth=2, color="purple")
    plt.axhline(0.0, color="k", linestyle=":", alpha=0.5)
    plt.xlabel("Time [s]")
    plt.ylabel("Reward")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.title("Instantaneous Reward vs Time")
    plt.tight_layout()
    plt.savefig(f"{args.save_dir}/rollout_reward.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {args.save_dir}/rollout_reward.png")

    # 5. Energy vs time
    plt.figure(figsize=(10, 6))
    kinetic = 0.5 * M * (l**2) * theta_dot**2
    potential = M * g * l * (1 - np.cos(theta))
    plt.plot(t, E, label="Total Energy", linewidth=2, color="blue")
    plt.plot(t, kinetic, "--", label="Kinetic", linewidth=1.5, alpha=0.7, color="red")
    plt.plot(
        t, potential, "--", label="Potential", linewidth=1.5, alpha=0.7, color="green"
    )
    plt.xlabel("Time [s]")
    plt.ylabel("Energy [J]")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.title("Mechanical Energy vs Time")
    plt.tight_layout()
    plt.savefig(f"{args.save_dir}/rollout_energy.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {args.save_dir}/rollout_energy.png")

    # 6. Phase portrait
    plt.figure(figsize=(8, 8))
    plt.plot(theta, theta_dot, linewidth=1.5, alpha=0.7)
    plt.scatter(
        theta[0],
        theta_dot[0],
        color="green",
        s=100,
        marker="o",
        label="Start",
        zorder=5,
    )
    plt.scatter(
        theta[-1],
        theta_dot[-1],
        color="red",
        s=100,
        marker="s",
        label="End",
        zorder=5,
    )
    plt.xlabel("θ [rad]")
    plt.ylabel("θ̇ [rad/s]")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.axhline(0, color="k", linestyle=":", alpha=0.5)
    plt.axvline(0, color="k", linestyle=":", alpha=0.5)
    plt.title("Phase Portrait")
    plt.tight_layout()
    plt.savefig(
        f"{args.save_dir}/rollout_phase_portrait.png", dpi=150, bbox_inches="tight"
    )
    plt.close()
    print(f"  Saved: {args.save_dir}/rollout_phase_portrait.png")

    print("\n" + "=" * 60)
    print("Plotting complete!")
    print("=" * 60)
    print(f"\nAll plots saved to {args.save_dir}/")


if __name__ == "__main__":
    main()

