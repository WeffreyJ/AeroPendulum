"""
Log a rollout episode to NPZ file for analysis.

This script loads a trained model, runs one or more episodes,
and saves timeseries data (theta, theta_dot, voltage, reward) to .npz files.
"""

import argparse
import os
import numpy as np
from stable_baselines3 import SAC
from aeropendulum import AeroPendulumEnv


def main():
    parser = argparse.ArgumentParser(
        description="Log rollout episode(s) to NPZ file"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/best_upright/best_model",
        help="Path to trained model (default: models/best_upright/best_model)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="Number of episodes to log (default: 1)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed (default: None)",
    )
    parser.add_argument(
        "--sensor-noise",
        action="store_true",
        help="Enable sensor noise (match training config)",
    )
    parser.add_argument(
        "--rate-limit",
        action="store_true",
        help="Enable rate limiting (match training config)",
    )
    parser.add_argument(
        "--param-rand",
        action="store_true",
        help="Enable parameter randomization (match training config)",
    )
    parser.add_argument(
        "--disturbance-mode",
        type=str,
        default="none",
        choices=["none", "impulse", "gust"],
        help="Disturbance mode (default: none)",
    )

    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)

    print("=" * 60)
    print("Rollout Logging")
    print("=" * 60)
    print(f"Loading model from {args.model_path}...")

    try:
        env = AeroPendulumEnv(render_mode=None)
        env.theta_ref = 0.0

        # Configure robustness features
        env.enable_sensor_noise = args.sensor_noise
        if args.sensor_noise:
            env.theta_quantization = np.deg2rad(0.1)
            env.theta_noise_std = np.deg2rad(0.05)
            env.theta_dot_noise_std = 0.05
            env.enable_sensor_filter = True
            env.sensor_alpha = 0.2

        env.enable_rate_limit = args.rate_limit
        if args.rate_limit:
            env.max_dv_per_step = 1.0

        env.enable_param_randomization = args.param_rand
        env.disturbance_mode = args.disturbance_mode

        model = SAC.load(args.model_path, env=env)
        print("Model loaded successfully!")
    except FileNotFoundError:
        print(f"Error: Model file '{args.model_path}' not found.")
        print("Please train a model first:")
        print("  python train_upright_viz.py --timesteps 300000")
        return
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    print(f"\nRunning {args.episodes} episode(s)...")

    for episode in range(args.episodes):
        print(f"\nEpisode {episode + 1}/{args.episodes}")
        obs, info = env.reset(seed=args.seed + episode if args.seed is not None else None)

        t_list = []
        th_list = []
        thd_list = []
        v_list = []
        r_list = []

        t = 0.0
        done = False
        step = 0

        while not done and step < 500:
            action, _ = model.predict(obs, deterministic=True)

            # Reconstruct voltage from action
            v = float(np.clip(action, -1.0, 1.0) * env.max_voltage)

            # Get current state
            theta, theta_dot = env.state

            # Record data
            t_list.append(t)
            th_list.append(theta)
            thd_list.append(theta_dot)
            v_list.append(v)

            # Step environment
            obs, reward, terminated, truncated, info = env.step(action)
            r_list.append(reward)

            done = terminated or truncated
            t += env.dt
            step += 1

        # Convert to numpy arrays
        t_arr = np.array(t_list)
        th_arr = np.array(th_list)
        thd_arr = np.array(thd_list)
        v_arr = np.array(v_list)
        r_arr = np.array(r_list)
        th_deg_arr = np.rad2deg(th_arr)

        # Save to NPZ
        output_file = f"results/upright_rollout_{episode}.npz"
        np.savez(
            output_file,
            t=t_arr,
            theta=th_arr,
            theta_deg=th_deg_arr,
            theta_dot=thd_arr,
            v=v_arr,
            reward=r_arr,
        )

        print(f"  Steps: {step}")
        print(f"  Cumulative reward: {np.sum(r_arr):.2f}")
        print(f"  Saved to: {output_file}")

    env.close()

    print("\n" + "=" * 60)
    print("Rollout logging complete!")
    print("=" * 60)
    print(f"\nTo plot the results, run:")
    print(f"  python plot_rollout.py --file {output_file}")


if __name__ == "__main__":
    main()

