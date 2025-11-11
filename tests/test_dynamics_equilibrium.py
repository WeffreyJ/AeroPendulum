"""
Test dynamics at equilibrium conditions.

Verifies that the dynamics behave correctly at equilibrium points.
"""

import pytest
import numpy as np
import math
from aeropendulum import AeroPendulumEnv


def test_equilibrium_with_balancing_voltage():
    """Test that at equilibrium, theta_ddot is near zero when voltage balances gravity."""
    env = AeroPendulumEnv(render_mode=None)

    # At small angle, approximate sin(theta) ≈ theta
    # For equilibrium: theta_ddot = 0
    # (K/(M*l)) * v - (g/l) * sin(theta) ≈ 0
    # v ≈ (g*M*l/K) * sin(theta)

    theta = 0.1  # Small angle
    theta_dot = 0.0
    # Compute voltage that should balance gravity
    v_balance = (env.g * env.M * env.l / env.K) * math.sin(theta)

    # Compute theta_ddot
    theta_ddot = env.continuous_dynamics(theta, theta_dot, v_balance)

    # Should be near zero (within numerical tolerance)
    assert abs(theta_ddot) < 0.1, f"theta_ddot should be near zero at equilibrium, got {theta_ddot}"

    env.close()


def test_dynamics_signs():
    """Test that dynamics have correct signs."""
    env = AeroPendulumEnv(render_mode=None)

    # Positive voltage should create positive acceleration (for small angles)
    theta = 0.0
    theta_dot = 0.0
    v_positive = 1.0
    theta_ddot_positive = env.continuous_dynamics(theta, theta_dot, v_positive)
    assert theta_ddot_positive > 0, "Positive voltage should create positive acceleration"

    # Negative voltage should create negative acceleration
    v_negative = -1.0
    theta_ddot_negative = env.continuous_dynamics(theta, theta_dot, v_negative)
    assert theta_ddot_negative < 0, "Negative voltage should create negative acceleration"

    # Damping should oppose motion
    theta = 0.0
    theta_dot_positive = 1.0
    v = 0.0
    theta_ddot = env.continuous_dynamics(theta, theta_dot_positive, v)
    assert theta_ddot < 0, "Damping should oppose positive velocity"

    env.close()


def test_gravity_effect():
    """Test that gravity pulls pendulum down."""
    env = AeroPendulumEnv(render_mode=None)

    # With no voltage and no velocity, gravity should create negative acceleration
    theta = 0.1  # Small positive angle
    theta_dot = 0.0
    v = 0.0
    theta_ddot = env.continuous_dynamics(theta, theta_dot, v)

    # Gravity term: -(g/l) * sin(theta) should be negative for positive theta
    assert theta_ddot < 0, "Gravity should pull pendulum down (negative acceleration)"

    env.close()

