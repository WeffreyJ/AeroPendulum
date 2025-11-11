"""
Test environment API compliance and basic functionality.

Verifies that the environment follows Gymnasium API correctly.
"""

import pytest
import numpy as np
from aeropendulum import AeroPendulumEnv


def test_reset_returns_correct_shapes():
    """Test that reset returns correct observation shape."""
    env = AeroPendulumEnv(render_mode=None)
    obs, info = env.reset(seed=42)

    assert isinstance(obs, np.ndarray), "Observation should be numpy array"
    assert obs.shape == (3,), f"Observation should have shape (3,), got {obs.shape}"
    assert obs.dtype == np.float32, "Observation should be float32"

    env.close()


def test_step_returns_correct_shapes():
    """Test that step returns correct shapes."""
    env = AeroPendulumEnv(render_mode=None)
    obs, info = env.reset(seed=42)

    action = env.action_space.sample()
    obs_new, reward, terminated, truncated, info = env.step(action)

    assert isinstance(obs_new, np.ndarray), "Observation should be numpy array"
    assert obs_new.shape == (3,), f"Observation should have shape (3,), got {obs_new.shape}"
    assert isinstance(reward, (float, np.floating)), "Reward should be float"
    assert isinstance(terminated, bool), "Terminated should be bool"
    assert isinstance(truncated, bool), "Truncated should be bool"
    assert isinstance(info, dict), "Info should be dict"

    env.close()


def test_action_space():
    """Test that action space is correct."""
    env = AeroPendulumEnv(render_mode=None)

    assert env.action_space.shape == (1,), "Action space should be 1D"
    assert env.action_space.low[0] == -1.0, "Action low should be -1.0"
    assert env.action_space.high[0] == 1.0, "Action high should be 1.0"

    env.close()


def test_observation_space():
    """Test that observation space is correct."""
    env = AeroPendulumEnv(render_mode=None)

    assert env.observation_space.shape == (3,), "Observation space should be 3D"
    assert env.observation_space.low[0] == -1.0, "First obs dim (sin) should be in [-1, 1]"
    assert env.observation_space.high[0] == 1.0, "First obs dim (sin) should be in [-1, 1]"

    env.close()


def test_episode_termination():
    """Test that episodes terminate correctly."""
    env = AeroPendulumEnv(render_mode=None, max_steps=10)
    obs, info = env.reset(seed=42)

    for step in range(15):  # More than max_steps
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            assert step < 15, "Episode should terminate before 15 steps"
            break

    assert truncated, "Episode should be truncated at max_steps"

    env.close()


def test_seed_reproducibility():
    """Test that seeding produces reproducible results."""
    env1 = AeroPendulumEnv(render_mode=None)
    env2 = AeroPendulumEnv(render_mode=None)

    obs1, _ = env1.reset(seed=42)
    obs2, _ = env2.reset(seed=42)

    # Initial observations should be the same
    np.testing.assert_array_almost_equal(obs1, obs2, decimal=5)

    # Step with same action should produce same result
    action = np.array([0.5])
    obs1_new, reward1, term1, trunc1, _ = env1.step(action)
    obs2_new, reward2, term2, trunc2, _ = env2.step(action)

    np.testing.assert_array_almost_equal(obs1_new, obs2_new, decimal=5)
    assert abs(reward1 - reward2) < 1e-5, "Rewards should match with same seed"

    env1.close()
    env2.close()


def test_mode_parameter():
    """Test that different modes work."""
    # Regulation mode (default)
    env_reg = AeroPendulumEnv(render_mode=None, mode="regulation")
    obs, _ = env_reg.reset()
    assert env_reg.mode == "regulation"
    env_reg.close()

    # Step reference mode
    env_step = AeroPendulumEnv(render_mode=None, mode="step_ref")
    obs, _ = env_step.reset()
    assert env_step.mode == "step_ref"
    env_step.close()

    # Sine reference mode
    env_sine = AeroPendulumEnv(render_mode=None, mode="sine_ref")
    obs, _ = env_sine.reset()
    assert env_sine.mode == "sine_ref"
    env_sine.close()

