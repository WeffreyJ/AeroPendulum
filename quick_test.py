import argparse
import time

import numpy as np

from aeropendulum import AeroPendulumEnv

try:
    from stable_baselines3 import SAC

    SB3_AVAILABLE = True
except ImportError:
    SB3_AVAILABLE = False


def random_viz_episode(steps=300):
    """
    Run a single episode with random actions and 3D visualization.
    This is just to smoke-test the env and renderer.
    """
    env = AeroPendulumEnv(render_mode="3d")
    obs, info = env.reset()
    done = False
    step = 0

    print("Starting random 3D visualization rollout...")
    while not done and step < steps:
        # Random action in [-1, 1]
        action = env.action_space.sample()

        obs, reward, terminated, truncated, info = env.step(action)
        env.render()

        done = terminated or truncated
        step += 1

        # Slow down to something close to real time
        time.sleep(env.dt)

    env.close()
    print("Random viz episode finished.")


def tiny_train_and_rollout(timesteps=5000, rollout_episodes=3):
    """
    Do a tiny SAC training run, then roll out the trained policy (no render).
    This is just to check that training and env interaction work end-to-end.
    """
    if not SB3_AVAILABLE:
        print("stable-baselines3 is not installed. Run:")
        print("  pip install stable-baselines3")
        return

    from stable_baselines3 import SAC

    print("Creating environment for training...")
    env = AeroPendulumEnv(render_mode=None)

    print(f"Starting tiny SAC training for {timesteps} timesteps...")
    model = SAC(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        batch_size=256,
        buffer_size=50_000,
        gamma=0.99,
        train_freq=1,
        gradient_steps=1,
    )
    model.learn(total_timesteps=timesteps)

    print("Training done. Doing a few evaluation rollouts...")

    returns = []
    for ep in range(rollout_episodes):
        obs, info = env.reset()
        done = False
        ep_return = 0.0
        steps = 0
        while not done and steps < 500:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_return += reward
            steps += 1
            done = terminated or truncated

        returns.append(ep_return)
        print(f"Episode {ep+1}: return = {ep_return:.2f}, steps = {steps}")

    print(f"Mean return over {rollout_episodes} episodes: {np.mean(returns):.2f}")
    env.close()
    print("Tiny training + rollout test finished.")


def main():
    parser = argparse.ArgumentParser(description="Quick test for AeroPendulumEnv.")
    parser.add_argument(
        "--mode",
        choices=["viz", "train"],
        default="viz",
        help="viz = random 3D visualization, train = tiny SAC training + rollout",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=5000,
        help="Number of training timesteps for tiny training test.",
    )
    args = parser.parse_args()

    if args.mode == "viz":
        random_viz_episode()
    elif args.mode == "train":
        tiny_train_and_rollout(timesteps=args.timesteps)


if __name__ == "__main__":
    main()
