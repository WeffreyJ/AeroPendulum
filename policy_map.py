"""
Policy map visualization: plot control action as a function of state.

Creates a 2D heatmap or quiver plot showing what voltage the policy
would output for different (theta, theta_dot) states.
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import SAC
from aeropendulum import AeroPendulumEnv
import math


def create_policy_map(
    model,
    env,
    theta_range=(-1.5, 1.5),
    theta_dot_range=(-10.0, 10.0),
    n_points=50,
    plot_type="heatmap",
):
    """
    Create a policy map showing control action for different states.

    Args:
        model: Trained RL model
        env: Environment instance
        theta_range: (min, max) theta range in radians
        theta_dot_range: (min, max) theta_dot range in rad/s
        n_points: Number of grid points per dimension
        plot_type: "heatmap" or "quiver"

    Returns:
        Tuple of (theta_grid, theta_dot_grid, voltage_grid)
    """
    theta_min, theta_max = theta_range
    theta_dot_min, theta_dot_max = theta_dot_range

    # Create grid
    theta_vals = np.linspace(theta_min, theta_max, n_points)
    theta_dot_vals = np.linspace(theta_dot_min, theta_dot_max, n_points)
    theta_grid, theta_dot_grid = np.meshgrid(theta_vals, theta_dot_vals)

    # Initialize voltage grid
    voltage_grid = np.zeros_like(theta_grid)

    print(f"Evaluating policy on {n_points}x{n_points} grid...")
    for i in range(n_points):
        for j in range(n_points):
            theta = theta_vals[j]
            theta_dot = theta_dot_vals[i]

            # Build observation (using error-based obs)
            theta_err = env._angle_wrap(theta - env.theta_ref)
            obs = np.array(
                [math.sin(theta_err), math.cos(theta_err), theta_dot], dtype=np.float32
            )

            # Query policy
            action, _ = model.predict(obs, deterministic=True)
            if isinstance(action, np.ndarray):
                action = float(action[0])
            else:
                action = float(action)

            # Convert to voltage
            voltage = action * env.max_voltage
            voltage_grid[i, j] = voltage

    return theta_grid, theta_dot_grid, voltage_grid


def plot_policy_heatmap(theta_grid, theta_dot_grid, voltage_grid, save_path):
    """
    Plot policy map as a heatmap.

    Args:
        theta_grid: Grid of theta values
        theta_dot_grid: Grid of theta_dot values
        voltage_grid: Grid of voltage values
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))

    # Create heatmap
    im = ax.contourf(
        theta_grid,
        theta_dot_grid,
        voltage_grid,
        levels=20,
        cmap="RdYlBu_r",
        extend="both",
    )
    ax.contour(
        theta_grid,
        theta_dot_grid,
        voltage_grid,
        levels=20,
        colors="black",
        alpha=0.3,
        linewidths=0.5,
    )

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Voltage [V]", rotation=270, labelpad=20)

    # Add zero contour line
    ax.contour(
        theta_grid,
        theta_dot_grid,
        voltage_grid,
        levels=[0],
        colors="white",
        linewidths=2,
        linestyles="--",
    )

    ax.set_xlabel("Angle θ [rad]")
    ax.set_ylabel("Angular Rate θ̇ [rad/s]")
    ax.set_title("Policy Map: Control Voltage as Function of State")
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color="k", linestyle=":", alpha=0.5)
    ax.axvline(x=0, color="k", linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved heatmap to {save_path}")


def plot_policy_quiver(theta_grid, theta_dot_grid, voltage_grid, save_path, env, stride=5):
    """
    Plot policy map as a quiver plot (arrows showing control direction).

    Args:
        theta_grid: Grid of theta values
        theta_dot_grid: Grid of theta_dot values
        voltage_grid: Grid of voltage values
        save_path: Path to save figure
        stride: Subsampling stride for arrows
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))

    # Subsample for arrows
    theta_sub = theta_grid[::stride, ::stride]
    theta_dot_sub = theta_dot_grid[::stride, ::stride]
    voltage_sub = voltage_grid[::stride, ::stride]

    # Compute direction (voltage magnitude as arrow length)
    # For quiver, we show voltage magnitude in the direction of control
    # Positive voltage -> positive direction
    u = np.sign(voltage_sub) * np.minimum(
        np.abs(voltage_sub) / env.max_voltage, 1.0
    )  # Normalized direction
    v = np.zeros_like(u)  # No change in theta_dot direction

    # Create quiver plot
    ax.quiver(
        theta_sub,
        theta_dot_sub,
        u,
        v,
        np.abs(voltage_sub),
        cmap="RdYlBu_r",
        scale=20,
        width=0.003,
    )

    ax.set_xlabel("Angle θ [rad]")
    ax.set_ylabel("Angular Rate θ̇ [rad/s]")
    ax.set_title("Policy Map: Control Direction (Quiver)")
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color="k", linestyle=":", alpha=0.5)
    ax.axvline(x=0, color="k", linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved quiver plot to {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate policy map visualization")
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/best_upright/best_model",
        help="Path to trained model (default: models/best_upright/best_model)",
    )
    parser.add_argument(
        "--n-points",
        type=int,
        default=50,
        help="Number of grid points per dimension (default: 50)",
    )
    parser.add_argument(
        "--theta-range",
        type=float,
        nargs=2,
        default=[-1.5, 1.5],
        help="Theta range in radians (default: -1.5 1.5)",
    )
    parser.add_argument(
        "--theta-dot-range",
        type=float,
        nargs=2,
        default=[-10.0, 10.0],
        help="Theta_dot range in rad/s (default: -10.0 10.0)",
    )
    parser.add_argument(
        "--plot-type",
        type=str,
        default="heatmap",
        choices=["heatmap", "quiver", "both"],
        help="Plot type (default: heatmap)",
    )

    args = parser.parse_args()

    # Create output directory
    os.makedirs("figures", exist_ok=True)

    print("=" * 60)
    print("Policy Map Visualization")
    print("=" * 60)
    print(f"Loading model from {args.model_path}...")

    # Load model
    env = AeroPendulumEnv(render_mode=None)
    env.theta_ref = 0.0  # Upright reference
    model = SAC.load(args.model_path, env=env)

    print(f"Creating policy map with {args.n_points}x{args.n_points} grid...")
    print(f"Theta range: [{args.theta_range[0]}, {args.theta_range[1]}] rad")
    print(f"Theta_dot range: [{args.theta_dot_range[0]}, {args.theta_dot_range[1]}] rad/s")

    # Create policy map
    theta_grid, theta_dot_grid, voltage_grid = create_policy_map(
        model,
        env,
        theta_range=tuple(args.theta_range),
        theta_dot_range=tuple(args.theta_dot_range),
        n_points=args.n_points,
    )

    # Plot
    if args.plot_type in ["heatmap", "both"]:
        heatmap_path = "figures/policy_map_heatmap.png"
        plot_policy_heatmap(theta_grid, theta_dot_grid, voltage_grid, heatmap_path)

    if args.plot_type in ["quiver", "both"]:
        quiver_path = "figures/policy_map_quiver.png"
        plot_policy_quiver(theta_grid, theta_dot_grid, voltage_grid, quiver_path, env)

    env.close()

    print("\n" + "=" * 60)
    print("Policy map generation complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()

