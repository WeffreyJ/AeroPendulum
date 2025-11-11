"""
Classical control baselines for the aeropendulum.

Provides PD and PID controllers for comparison with RL policies.
"""

import numpy as np
import math
from typing import Optional


class PDController:
    """
    Proportional-Derivative (PD) controller for aeropendulum.

    Control law:
        v = Kp * (theta_ref - theta) - Kd * theta_dot

    where v is clipped to [-max_voltage, max_voltage].
    """

    def __init__(
        self, kp: float, kd: float, max_voltage: float, ki: Optional[float] = None
    ):
        """
        Initialize PD controller.

        Args:
            kp: Proportional gain
            kd: Derivative gain
            max_voltage: Maximum voltage output (V)
            ki: Optional integral gain (if provided, becomes PID)
        """
        self.kp = kp
        self.kd = kd
        self.ki = ki
        self.max_voltage = max_voltage
        self.integral_error = 0.0

    def reset(self):
        """Reset controller state (integral term)."""
        self.integral_error = 0.0

    def __call__(
        self, theta: float, theta_dot: float, theta_ref: float, dt: float = 0.02
    ) -> float:
        """
        Compute control voltage.

        Args:
            theta: Current angle (rad)
            theta_dot: Current angular velocity (rad/s)
            theta_ref: Reference angle (rad)
            dt: Time step (s), used for integral term if PID

        Returns:
            Control voltage (V) in [-max_voltage, max_voltage]
        """
        error = theta_ref - theta

        # Proportional term
        u_p = self.kp * error

        # Derivative term
        u_d = -self.kd * theta_dot

        # Integral term (if PID)
        u_i = 0.0
        if self.ki is not None:
            self.integral_error += error * dt
            # Anti-windup: clamp integral
            max_integral = self.max_voltage / (self.ki + 1e-6)
            self.integral_error = np.clip(
                self.integral_error, -max_integral, max_integral
            )
            u_i = self.ki * self.integral_error

        # Total control signal
        v = u_p + u_d + u_i

        # Clip to voltage limits
        v = np.clip(v, -self.max_voltage, self.max_voltage)

        return v


class PIDController(PDController):
    """
    Proportional-Integral-Derivative (PID) controller.

    Alias for PDController with ki parameter set.
    """

    def __init__(self, kp: float, ki: float, kd: float, max_voltage: float):
        """
        Initialize PID controller.

        Args:
            kp: Proportional gain
            ki: Integral gain
            kd: Derivative gain
            max_voltage: Maximum voltage output (V)
        """
        super().__init__(kp, kd, max_voltage, ki=ki)


def reconstruct_theta_from_obs(obs: np.ndarray) -> float:
    """
    Reconstruct theta from observation [sin(theta), cos(theta), theta_dot].

    Args:
        obs: Observation array

    Returns:
        Angle theta (rad) in [-π, π]
    """
    sin_theta = obs[0]
    cos_theta = obs[1]
    theta = math.atan2(sin_theta, cos_theta)
    return theta

