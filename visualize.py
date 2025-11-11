"""
Real-time 3D visualization script for trained aeropendulum policy.

This script loads a trained model and visualizes the aeropendulum in 3D
as the agent controls it.
"""

import argparse
import numpy as np
from stable_baselines3 import SAC
from aeropendulum import AeroPendulumEnv
from aeropendulum.viz import run_manual_visualization


def main():
    parser = argparse.ArgumentParser(
        description="Visualize trained aeropendulum policy in 3D"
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
        default=3,
        help="Number of episodes to visualize (default: 3)",
    )
    parser.add_argument(
        "--no-sleep",
        action="store_true",
        help="Don't sleep between steps (faster visualization)",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("Aeropendulum 3D Visualization")
    print("=" * 60)
    print(f"Loading model from {args.model_path}...")

    # Load trained model
    # Create a temporary environment for loading (SAC.load needs it to infer action/obs spaces)
    try:
        temp_env = AeroPendulumEnv(render_mode=None)
        model = SAC.load(args.model_path, env=temp_env)
        temp_env.close()
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        print("\nMake sure you have trained a model first:")
        print("  python train_sac.py --timesteps 200000")
        return

    # Define policy function that uses the trained model
    def policy_fn(obs: np.ndarray) -> np.ndarray:
        """
        Policy function that uses the trained model to predict actions.

        Args:
            obs: Observation array

        Returns:
            Action array
        """
        action, _ = model.predict(obs, deterministic=True)
        # Ensure action is in correct format
        if isinstance(action, np.ndarray):
            if action.shape != (1,):
                action = action.reshape(1,)
        else:
            action = np.array([action])
        return action

    print(f"\nRunning {args.episodes} episode(s) with 3D visualization...")
    print("Close the visualization window to stop.\n")

    # Run visualization
    run_manual_visualization(
        policy_fn=policy_fn,
        episodes=args.episodes,
        dt_sleep=not args.no_sleep,
    )

    print("\n" + "=" * 60)
    print("Visualization complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()

