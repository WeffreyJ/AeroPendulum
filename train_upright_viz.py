import argparse
import os
import time
from typing import Optional

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold
from stable_baselines3.common.monitor import Monitor

from aeropendulum import AeroPendulumEnv


def make_train_env(seed: Optional[int] = None) -> AeroPendulumEnv:
    """
    Create a training environment:
    - No rendering (for speed)
    - theta_ref = 0 (upright)
    - Wide initial conditions so policy learns to recover from many states
    """
    env = AeroPendulumEnv(render_mode=None)
    env.theta_ref = np.deg2rad(25.0)  # at an angle

    original_reset = env.reset

    def custom_reset(seed: Optional[int] = None, options=None):
        obs, info = original_reset(seed=seed, options=options)

        theta0 = env.np_random.uniform(low=-np.deg2rad(60), high=np.deg2rad(60))
        theta_dot0 = env.np_random.uniform(low=-5.0, high=5.0)
        env.state = np.array([theta0, theta_dot0], dtype=np.float32)
        env.steps = 0
        env.t = 0.0

        # Reset sensor filters and disturbance timer
        env._theta_meas_filt = 0.0
        env._theta_dot_meas_filt = 0.0
        env._disturbance_timer = 0.0

        return env._get_obs(), info

    env.reset = custom_reset  # type: ignore

    if seed is not None:
        env.reset(seed=seed)

    return env


def make_eval_env(render: bool = True) -> AeroPendulumEnv:
    """
    Create an evaluation environment:
    - With 3D rendering so we can visualize progress (if render=True)
    - Same theta_ref and dynamics as training
    """
    env = AeroPendulumEnv(render_mode="3d" if render else None)
    env.theta_ref = 0.0
    return env


def main():
    parser = argparse.ArgumentParser(
        description="Train SAC to hold aeropendulum upright, with visualization and best-model saving."
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=300_000,
        help="Max training timesteps.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed.",
    )
    parser.add_argument(
        "--eval-freq",
        type=int,
        default=20_000,
        help="How often (in timesteps) to run evaluation.",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=5,
        help="How many eval episodes per evaluation.",
    )
    parser.add_argument(
        "--goal-reward",
        type=float,
        default=-5.0,
        help=(
            "Reward threshold for 'good enough' performance. "
            "If mean eval reward over eval_episodes exceeds this, "
            "training will stop early and best model is saved."
        ),
    )
    parser.add_argument(
        "--no-render-eval",
        action="store_true",
        help="If set, do NOT render during evaluation (faster, but no visual).",
    )
    parser.add_argument(
        "--sensor-noise",
        action="store_true",
        help="Enable sensor noise + quantization + filter.",
    )
    parser.add_argument(
        "--rate-limit",
        action="store_true",
        help="Enable action/voltage rate limiting.",
    )
    parser.add_argument(
        "--param-rand",
        action="store_true",
        help="Enable parameter randomization.",
    )
    parser.add_argument(
        "--disturbance-mode",
        type=str,
        default="none",
        choices=["none", "impulse", "gust"],
        help="Disturbance mode: none, impulse, or gust (default: none).",
    )
    args = parser.parse_args()

    os.makedirs("models", exist_ok=True)
    os.makedirs("tb_logs", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    # === Create training env ===
    train_env = make_train_env(seed=args.seed)

    # === Configure robustness features for training env ===
    train_env.enable_sensor_noise = args.sensor_noise
    if args.sensor_noise:
        train_env.theta_quantization = np.deg2rad(0.1)
        train_env.theta_noise_std = np.deg2rad(0.05)
        train_env.theta_dot_noise_std = 0.05
        train_env.enable_sensor_filter = True
        train_env.sensor_alpha = 0.2

    train_env.enable_rate_limit = args.rate_limit
    if args.rate_limit:
        train_env.max_dv_per_step = 1.0  # V/step

    train_env.enable_param_randomization = args.param_rand
    train_env.disturbance_mode = args.disturbance_mode

    # === Create eval env ===
    eval_env = make_eval_env(render=not args.no_render_eval)

    # === Configure robustness features for eval env (match training) ===
    eval_env.enable_sensor_noise = train_env.enable_sensor_noise
    if train_env.enable_sensor_noise:
        eval_env.theta_quantization = train_env.theta_quantization
        eval_env.theta_noise_std = train_env.theta_noise_std
        eval_env.theta_dot_noise_std = train_env.theta_dot_noise_std
        eval_env.enable_sensor_filter = train_env.enable_sensor_filter
        eval_env.sensor_alpha = train_env.sensor_alpha

    eval_env.enable_rate_limit = train_env.enable_rate_limit
    eval_env.max_dv_per_step = train_env.max_dv_per_step

    eval_env.enable_param_randomization = train_env.enable_param_randomization
    eval_env.disturbance_mode = train_env.disturbance_mode

    # Wrap eval env with Monitor for clean statistics
    eval_env = Monitor(eval_env)

    # === Define stopping criterion based on reward threshold ===
    stop_callback = StopTrainingOnRewardThreshold(
        reward_threshold=args.goal_reward,
        verbose=1,
    )

    # === Eval callback: evaluates policy, saves best model, can stop via stop_callback ===
    eval_callback = EvalCallback(
        eval_env,
        callback_on_new_best=stop_callback,
        best_model_save_path="./models/best_upright/",
        log_path="./logs/upright_eval/",
        eval_freq=args.eval_freq,
        n_eval_episodes=args.eval_episodes,
        deterministic=True,
        render=not args.no_render_eval,  # if True, env.render() is called during eval
        verbose=1,
    )

    # === Build SAC model ===
    model = SAC(
        "MlpPolicy",
        train_env,
        verbose=1,
        learning_rate=3e-4,
        batch_size=256,
        buffer_size=100_000,
        gamma=0.99,
        tau=0.005,
        train_freq=1,
        gradient_steps=1,
        tensorboard_log="./tb_logs/aeropendulum_upright_viz",
        seed=args.seed,
    )

    # Print robustness configuration
    print("\n" + "=" * 60)
    print("Robustness Features Configuration")
    print("=" * 60)
    print(f"  Sensor noise: {train_env.enable_sensor_noise}")
    print(f"  Rate limiting: {train_env.enable_rate_limit}")
    print(f"  Parameter randomization: {train_env.enable_param_randomization}")
    print(f"  Disturbance mode: {train_env.disturbance_mode}")
    print("=" * 60 + "\n")

    print(f"Starting SAC training for up to {args.timesteps} timesteps...")
    model.learn(
        total_timesteps=args.timesteps,
        callback=eval_callback,
    )

    # Save final model (even if not best)
    final_path = "models/sac_upright_final"
    model.save(final_path)
    print(f"Final model saved to: {final_path}")

    # If a best model directory exists, summarize that
    best_model_dir = "./models/best_upright"
    best_model_path = os.path.join(best_model_dir, "best_model.zip")
    if os.path.exists(best_model_path):
        print(f"Best model found and saved at: {best_model_path}")
        print(
            "Training may have stopped early if the goal reward threshold "
            f"({args.goal_reward}) was reached."
        )
    else:
        print("No best model saved; training may not have surpassed the goal reward threshold yet.")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
