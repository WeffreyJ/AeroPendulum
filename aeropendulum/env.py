"""
Aeropendulum RL environment.

This module implements a Gymnasium environment for a nonlinear aeropendulum system.
The aeropendulum consists of a motor + propeller at the end of a rigid bar, pivoting
at the other end. The dynamics are governed by:

    theta_ddot = (K/(M*l)) * v - (c/(M*l²)) * theta_dot - (g/l) * sin(theta)

where:
    - theta: pendulum angle (rad)
    - theta_dot: angular velocity (rad/s)
    - v: motor voltage input (V)
    - M: lumped mass at end (kg)
    - l: pendulum arm length (m)
    - c: viscous damping coefficient (N·m·s)
    - K: thrust/torque coefficient mapping voltage to effective torque
    - g: gravitational acceleration (9.81 m/s²)
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Tuple, Dict, Any
import math


class AeroPendulumEnv(gym.Env):
    """
    Nonlinear aeropendulum environment with voltage control input.

    Uses Gymnasium API.

    Internal state: [theta, theta_dot]
    Observation: [sin(theta), cos(theta), theta_dot]
    Action: scalar in [-1,1], scaled to voltage [-max_voltage, max_voltage].
    """

    metadata = {"render_modes": ["human", "3d"], "render_fps": 60}

    def __init__(
        self,
        render_mode: Optional[str] = None,
        dt: float = 0.02,
        M: float = 0.2,
        l: float = 0.3,
        c: float = 0.05,
        K: float = 0.5,
        g: float = 9.81,
        max_voltage: float = 6.0,
        theta_ref: float = 0.0,
        max_theta: float = None,
        max_theta_dot: float = 20.0,
        max_steps: int = None,
        # New parameters for extended features
        mode: str = "regulation",  # "regulation", "step_ref", "sine_ref", "disturbance"
        difficulty_level: int = 1,  # 1-3, affects initial condition ranges
        randomize_params: bool = False,  # Domain randomization
        param_noise_std: float = 0.1,  # ±10% default
        disturbance_mode: str = "none",  # "none", "impulse", "gust"
        obs_noise_std_theta: float = 0.0,  # Observation noise for sin/cos theta
        obs_noise_std_theta_dot: float = 0.0,  # Observation noise for theta_dot
        max_dv_per_step: float = None,  # Action rate limit (V/step), None = no limit
        # Mode-specific parameters
        theta_ref_step: float = math.radians(10.0),  # For step_ref mode
        t_step: float = 2.0,  # Time for step change (s)
        sine_amplitude: float = math.radians(10.0),  # For sine_ref mode
        sine_frequency: float = 0.5,  # For sine_ref mode (rad/s)
        impulse_times: Optional[list] = None,  # For impulse disturbance
        impulse_magnitude: float = 1.0,  # For impulse disturbance (N·m)
        gust_strength: float = 0.5,  # For gust disturbance
        gust_cutoff: float = 1.0,  # Low-pass filter cutoff (Hz)
    ):
        """
        Initialize the aeropendulum environment.

        Args:
            render_mode: Rendering mode ("human", "3d", or None)
            dt: Time step (s). Default 0.02 (50 Hz)
            M: Lumped mass at end (kg). Default 0.2
            l: Pendulum arm length (m). Default 0.3
            c: Viscous damping coefficient (N·m·s). Default 0.05
            K: Thrust/torque coefficient. Default 0.5
            g: Gravitational acceleration (m/s²). Default 9.81
            max_voltage: Maximum voltage input (V). Default 6.0
            theta_ref: Reference angle for control (rad). Default 0.0 (used in regulation mode)
            max_theta: Maximum angle before termination (rad). Default 80° in radians
            max_theta_dot: Maximum angular rate before termination (rad/s). Default 20.0
            max_steps: Maximum steps per episode. Default 10s / dt
            mode: Task mode - "regulation" (constant ref), "step_ref" (step changes),
                  "sine_ref" (sinusoidal ref), "disturbance" (with disturbances)
            difficulty_level: 1-3, controls initial condition ranges (1=easy, 3=hard)
            randomize_params: If True, randomize M, l, c, K at each reset
            param_noise_std: Standard deviation for parameter randomization (fraction)
            disturbance_mode: "none", "impulse", or "gust"
            obs_noise_std_theta: Observation noise std for sin/cos theta
            obs_noise_std_theta_dot: Observation noise std for theta_dot
            max_dv_per_step: Maximum voltage change per step (V/step), None = unlimited
            theta_ref_step: Step reference angle for step_ref mode
            t_step: Time for step change in step_ref mode (s)
            sine_amplitude: Amplitude for sine_ref mode (rad)
            sine_frequency: Frequency for sine_ref mode (rad/s)
            impulse_times: List of times for impulse disturbances (s)
            impulse_magnitude: Magnitude of impulse disturbances (N·m)
            gust_strength: Strength of gust disturbances
            gust_cutoff: Low-pass filter cutoff for gust (Hz)
        """
        super().__init__()

        # Store nominal parameters (for randomization)
        self.M_nominal = M
        self.l_nominal = l
        self.c_nominal = c
        self.K_nominal = K
        self.g_nominal = g

        # Physical parameters (may be randomized)
        self.M = M
        self.l = l
        self.c = c
        self.K = K
        self.g = g
        self.max_voltage = max_voltage
        self.theta_ref = theta_ref  # Base reference (used in regulation mode)
        self.dt = dt

        # Task mode and curriculum
        self.mode = mode
        self.difficulty_level = difficulty_level

        # Parameter randomization (reorganized)
        self.enable_param_randomization = randomize_params
        self.param_noise_std = param_noise_std
        self.M_range = (0.9, 1.1)
        self.c_range = (0.5, 1.5)
        self.K_range = (0.7, 1.3)

        # Disturbance parameters (reorganized)
        self.disturbance_mode = disturbance_mode
        self.disturbance_torque = 0.0
        self._disturbance_timer = 0.0
        self.impulse_times = impulse_times if impulse_times is not None else []
        self.impulse_magnitude = impulse_magnitude
        self.gust_strength = gust_strength
        self.gust_cutoff = gust_cutoff
        self.gust_state = 0.0  # Internal state for gust filter

        # Sensor model (noise, quantization, filtering)
        self.enable_sensor_noise = False
        self.theta_quantization = None  # e.g. np.deg2rad(0.1) when enabled
        self.theta_noise_std = 0.0  # radians
        self.theta_dot_noise_std = 0.0  # rad/s
        self.enable_sensor_filter = False
        self.sensor_alpha = 0.1  # low-pass filter factor
        self._theta_meas_filt = 0.0
        self._theta_dot_meas_filt = 0.0

        # Legacy observation noise (for backward compatibility)
        self.obs_noise_std_theta = obs_noise_std_theta
        self.obs_noise_std_theta_dot = obs_noise_std_theta_dot

        # Action rate limiting and deadzone
        self.enable_rate_limit = False
        self.max_dv_per_step = max_dv_per_step if max_dv_per_step is not None else 1.0
        self.enable_deadzone = False
        self.voltage_deadzone = 0.3  # V
        self.prev_v = 0.0

        # Mode-specific parameters
        self.theta_ref_step = theta_ref_step
        self.t_step = t_step
        self.sine_amplitude = sine_amplitude
        self.sine_frequency = sine_frequency

        # Simulation time
        self.t = 0.0

        # Termination/truncation limits
        if max_theta is None:
            self.max_theta = math.radians(80.0)  # 80 degrees in radians
        else:
            self.max_theta = max_theta
        self.max_theta_dot = max_theta_dot
        if max_steps is None:
            self.max_steps = int(10.0 / dt)  # 10 seconds
        else:
            self.max_steps = max_steps

        # Reward weights
        self.w_theta = 2.0
        self.w_theta_dot = 0.1
        self.w_u = 0.001

        # Rendering
        self.render_mode = render_mode
        self.fig = None
        self.ax = None
        self.trace_x = []
        self.trace_y = []
        self.trace_z = []

        # State: [theta, theta_dot]
        self.state = None
        self.steps = 0
        self.t = 0.0  # Simulation time

        # Observation space: [sin(theta), cos(theta), theta_dot]
        # sin/cos are bounded [-1, 1], theta_dot is bounded by max_theta_dot
        self.observation_space = spaces.Box(
            low=np.array([-1.0, -1.0, -self.max_theta_dot], dtype=np.float32),
            high=np.array([1.0, 1.0, self.max_theta_dot], dtype=np.float32),
            dtype=np.float32,
        )

        # Action space: normalized voltage command [-1, 1]
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(1,), dtype=np.float32
        )

    def _angle_wrap(self, x: float) -> float:
        """
        Wrap angle x to [-pi, pi] for numerical stability and consistent errors.

        Args:
            x: Angle in radians

        Returns:
            Wrapped angle in [-pi, pi]
        """
        return (x + np.pi) % (2 * np.pi) - np.pi

    def _get_theta_ref(self) -> float:
        """
        Get the current reference angle based on mode and time.

        Returns:
            Current reference angle (rad)
        """
        if self.mode == "regulation":
            return self.theta_ref
        elif self.mode == "step_ref":
            # Step reference: 0 -> theta_ref_step at t_step
            if self.t < self.t_step:
                return 0.0
            else:
                return self.theta_ref_step
        elif self.mode == "sine_ref":
            # Sinusoidal reference
            return self.sine_amplitude * math.sin(self.sine_frequency * self.t)
        else:
            # Default to constant reference
            return self.theta_ref

    def _get_disturbance_torque(self) -> float:
        """
        Compute disturbance torque based on disturbance_mode.

        Returns:
            Disturbance torque (N·m)
        """
        if self.disturbance_mode == "none":
            return 0.0
        elif self.disturbance_mode == "impulse":
            # One impulse at t ~ 2s (or use impulse_times if provided)
            if len(self.impulse_times) > 0:
                for t_imp in self.impulse_times:
                    if abs(self._disturbance_timer - t_imp) < self.dt / 2:
                        return self.impulse_magnitude
            else:
                # Default: impulse at ~2s
                if 1.9 < self._disturbance_timer < 2.1:
                    return 0.05  # N·m
            return 0.0
        elif self.disturbance_mode == "gust":
            # Low-frequency random-ish torque
            return 0.02 * self.np_random.normal(0.0, 1.0)
        else:
            return 0.0

    def continuous_dynamics(
        self, theta: float, theta_dot: float, v: float
    ) -> float:
        """
        Compute angular acceleration theta_ddot for given state and voltage input.

        Uses:
            theta_ddot = (K / (M * l)) * v
                         - (c / (M * l**2)) * theta_dot
                         - (g / l) * sin(theta)
                         + tau_dist / (M * l**2)  [if disturbances enabled]

        Args:
            theta: Current angle (rad)
            theta_dot: Current angular velocity (rad/s)
            v: Voltage input (V)

        Returns:
            Angular acceleration theta_ddot (rad/s²)
        """
        # Base dynamics
        theta_ddot = (
            (self.K / (self.M * self.l)) * v
            - (self.c / (self.M * self.l**2)) * theta_dot
            - (self.g / self.l) * math.sin(theta)
        )

        # Add disturbance torque
        tau_dist = self._get_disturbance_torque()
        if tau_dist != 0.0:
            theta_ddot += tau_dist / (self.M * self.l**2)

        return theta_ddot

    def _get_obs(self) -> np.ndarray:
        """
        Return observation vector [sin(theta_err), cos(theta_err), theta_dot].

        Observation is based on angle error (theta - theta_ref) to enable
        setpoint control. We use sin/cos representation to avoid discontinuity at 2π.
        Supports sensor model: quantization, noise, and low-pass filtering.

        Note: When theta_ref = 0 (default), this is equivalent to the original
        observation [sin(theta), cos(theta), theta_dot], maintaining backward compatibility.

        Returns:
            Observation array of shape (3,)
        """
        theta, theta_dot = self.state

        # Compute angle error relative to reference
        theta_ref_t = self._get_theta_ref()
        theta_err = self._angle_wrap(theta - theta_ref_t)

        # Start with true values
        theta_meas = theta_err
        theta_dot_meas = theta_dot

        # Apply sensor model if enabled
        if (
            self.enable_sensor_noise
            or (self.theta_quantization is not None and self.theta_quantization > 0)
            or self.enable_sensor_filter
        ):
            # Quantization
            if self.theta_quantization is not None and self.theta_quantization > 0:
                theta_meas = (
                    np.round(theta_meas / self.theta_quantization)
                    * self.theta_quantization
                )

            # Add noise
            if self.enable_sensor_noise:
                theta_meas = theta_meas + self.np_random.normal(
                    0.0, self.theta_noise_std
                )
                theta_dot_meas = theta_dot_meas + self.np_random.normal(
                    0.0, self.theta_dot_noise_std
                )

            # Optional low-pass filtering
            if self.enable_sensor_filter:
                self._theta_meas_filt = (
                    self.sensor_alpha * theta_meas
                    + (1.0 - self.sensor_alpha) * self._theta_meas_filt
                )
                self._theta_dot_meas_filt = (
                    self.sensor_alpha * theta_dot_meas
                    + (1.0 - self.sensor_alpha) * self._theta_dot_meas_filt
                )
                theta_meas = self._theta_meas_filt
                theta_dot_meas = self._theta_dot_meas_filt

        # Legacy noise support (for backward compatibility)
        # Only apply if new sensor model is not enabled
        if not self.enable_sensor_noise:
            if self.obs_noise_std_theta > 0:
                # Apply legacy noise to sin/cos after encoding
                sin_theta_err = math.sin(theta_meas)
                cos_theta_err = math.cos(theta_meas)
                sin_theta_err += self.np_random.normal(0.0, self.obs_noise_std_theta)
                cos_theta_err += self.np_random.normal(0.0, self.obs_noise_std_theta)
                # Re-normalize
                norm = math.sqrt(sin_theta_err**2 + cos_theta_err**2)
                if norm > 0:
                    sin_theta_err /= norm
                    cos_theta_err /= norm
                return np.array(
                    [sin_theta_err, cos_theta_err, theta_dot_meas], dtype=np.float32
                )

            if self.obs_noise_std_theta_dot > 0:
                theta_dot_meas += self.np_random.normal(
                    0.0, self.obs_noise_std_theta_dot
                )

        # Encode angle error via sin/cos for continuity
        return np.array(
            [math.sin(theta_meas), math.cos(theta_meas), theta_dot_meas],
            dtype=np.float32,
        )

    def _get_reward(self, theta: float, theta_dot: float, v: float) -> float:
        """
        Compute reward as negative quadratic penalty.

        Penalizes:
        - Angle error from reference: w_theta * (theta - theta_ref(t))^2
        - Angular rate: w_theta_dot * theta_dot^2
        - Control effort: w_u * (v / max_voltage)^2

        Uses dynamic theta_ref based on current mode and time.
        Angle error is wrapped to [-pi, pi] for numerical stability.

        Args:
            theta: Current angle (rad)
            theta_dot: Current angular velocity (rad/s)
            v: Voltage input (V)

        Returns:
            Scalar reward (negative, to be maximized)
        """
        theta_ref_t = self._get_theta_ref()
        e_theta = self._angle_wrap(theta - theta_ref_t)
        cost = (
            self.w_theta * e_theta**2
            + self.w_theta_dot * theta_dot**2
            + self.w_u * (v / self.max_voltage) ** 2
        )
        return -cost

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset the environment to an initial state.

        Args:
            seed: Random seed for reproducibility
            options: Optional dictionary of reset options (can include difficulty_level)

        Returns:
            Tuple of (observation, info)
        """
        super().reset(seed=seed)

        # Update difficulty level if provided in options
        if options is not None and "difficulty_level" in options:
            self.difficulty_level = options["difficulty_level"]

        # Parameter randomization: sample new parameters if enabled
        if self.enable_param_randomization:
            self.M = self.M_nominal * self.np_random.uniform(*self.M_range)
            self.c = self.c_nominal * self.np_random.uniform(*self.c_range)
            self.K = self.K_nominal * self.np_random.uniform(*self.K_range)
            # Keep parameters positive
            self.M = max(0.01, self.M)
            self.c = max(0.0, self.c)
            self.K = max(0.01, self.K)
        else:
            # Reset to nominal values
            self.M = self.M_nominal
            self.c = self.c_nominal
            self.K = self.K_nominal

        # Sample initial state based on difficulty level
        if self.difficulty_level == 1:
            # Easy: small perturbations
            theta_range = 0.1
            theta_dot_range = 0.1
        elif self.difficulty_level == 2:
            # Medium: moderate range
            theta_range = 0.3
            theta_dot_range = 1.0
        else:  # difficulty_level == 3
            # Hard: large range up to near limits
            theta_range = 0.7 * self.max_theta
            theta_dot_range = 0.7 * self.max_theta_dot

        theta0 = self.np_random.uniform(-theta_range, theta_range)
        theta_dot0 = self.np_random.uniform(-theta_dot_range, theta_dot_range)

        self.state = np.array([theta0, theta_dot0], dtype=np.float32)
        self.steps = 0
        self.t = 0.0  # Reset simulation time
        self.prev_v = 0.0  # Reset previous voltage for rate limiting
        self.gust_state = 0.0  # Reset gust filter state
        self._disturbance_timer = 0.0  # Reset disturbance timer

        # Reset sensor filter states
        self._theta_meas_filt = 0.0
        self._theta_dot_meas_filt = 0.0

        # Clear trajectory trace for visualization
        self.trace_x = []
        self.trace_y = []
        self.trace_z = []

        # Setup render if needed
        if self.render_mode is not None:
            self._setup_render()

        obs = self._get_obs()
        info = {"difficulty_level": self.difficulty_level}

        return obs, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Step the environment forward one time step.

        Args:
            action: Normalized action in [-1, 1]

        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        # Clip action to valid range
        action = np.clip(action, -1.0, 1.0)
        if isinstance(action, np.ndarray):
            action = float(action[0]) if action.size > 0 else 0.0
        else:
            action = float(action)

        # Scale action to voltage
        v_raw = float(np.clip(action, -1.0, 1.0) * self.max_voltage)

        # Apply action rate limiting if enabled
        if self.enable_rate_limit:
            dv = np.clip(
                v_raw - self.prev_v,
                -self.max_dv_per_step,
                self.max_dv_per_step,
            )
            v = self.prev_v + dv
        else:
            v = v_raw

        # Apply deadzone if enabled
        if self.enable_deadzone:
            if abs(v) < self.voltage_deadzone:
                v = 0.0

        self.prev_v = v

        # Update disturbance timer
        self._disturbance_timer += self.dt

        # Unpack current state
        theta, theta_dot = self.state

        # Compute angular acceleration
        theta_ddot = self.continuous_dynamics(theta, theta_dot, v)

        # Integrate with explicit Euler
        theta_dot = theta_dot + self.dt * theta_ddot
        theta = theta + self.dt * theta_dot

        # Clip state to safe ranges for numerical stability
        # (Use 1.5x limits for clipping, but original limits for termination)
        theta = np.clip(theta, -1.5 * self.max_theta, 1.5 * self.max_theta)
        theta_dot = np.clip(
            theta_dot, -1.5 * self.max_theta_dot, 1.5 * self.max_theta_dot
        )

        # Update state
        self.state = np.array([theta, theta_dot], dtype=np.float32)
        self.steps += 1
        self.t += self.dt  # Update simulation time

        # Compute observation and reward
        obs = self._get_obs()
        reward = self._get_reward(theta, theta_dot, v)

        # Check termination conditions
        terminated = (
            abs(theta) > self.max_theta or abs(theta_dot) > self.max_theta_dot
        )

        # Check truncation (max steps)
        truncated = self.steps >= self.max_steps

        info = {}

        # Render if needed
        if self.render_mode in ["3d", "human"]:
            self._render_frame()

        return obs, reward, terminated, truncated, info

    def _setup_render(self):
        """
        Initialize or reset a 3D matplotlib figure/axes for the aeropendulum.

        Pivot at (0,0,0). Pendulum swings in X-Z plane.
        """
        import matplotlib.pyplot as plt

        # Enable interactive mode
        plt.ion()

        # Create figure and 3D axes if they don't exist
        if self.fig is None or self.ax is None:
            self.fig = plt.figure(figsize=(10, 8))
            self.ax = self.fig.add_subplot(111, projection="3d")

        # Clear axes for redraw
        self.ax.clear()

        # Set axis limits (slightly larger than pendulum length)
        L = 1.2 * self.l
        self.ax.set_xlim([-L, L])
        self.ax.set_ylim([-L, L])
        self.ax.set_zlim([-L, L])

        # Label axes
        self.ax.set_xlabel("X")
        self.ax.set_ylabel("Y")
        self.ax.set_zlabel("Z")
        self.ax.set_title("AeroPendulum 3D View")

        # Mark pivot point at origin
        self.ax.scatter([0], [0], [0], color="black", s=50, marker="o", label="Pivot")

    def _render_frame(self):
        """
        Draw one frame of the pendulum in 3D.

        Rod from (0,0,0) to (x,y,z), mass as a point, trajectory trace.
        """
        import matplotlib.pyplot as plt

        # Get current state
        theta, theta_dot = self.state

        # Compute 3D coordinates
        # Pendulum swings in X-Z plane (Y = 0)
        x = self.l * math.sin(theta)
        z = -self.l * math.cos(theta)  # Negative so pendulum hangs down
        y = 0.0

        # Append to trajectory trace
        self.trace_x.append(x)
        self.trace_y.append(y)
        self.trace_z.append(z)

        # Setup render (clears and sets up axes)
        self._setup_render()

        # Draw trajectory trace (if we have more than one point)
        if len(self.trace_x) > 1:
            self.ax.plot(
                self.trace_x,
                self.trace_y,
                self.trace_z,
                "b--",
                alpha=0.5,
                linewidth=1,
                label="Trajectory",
            )

        # Draw rod from pivot to mass
        self.ax.plot(
            [0, x], [0, y], [0, z], "k-", linewidth=3, label="Rod"
        )

        # Draw mass point
        self.ax.scatter(
            [x], [y], [z], color="red", s=100, marker="o", label="Mass"
        )

        # Update display
        plt.draw()
        plt.pause(0.001)

    def render(self):
        """Render the environment."""
        if self.render_mode is not None:
            self._render_frame()

    def close(self):
        """Close the environment and clean up resources."""
        if self.fig is not None:
            import matplotlib.pyplot as plt

            plt.ioff()
            plt.close(self.fig)
            self.fig = None
            self.ax = None


if __name__ == "__main__":
    # Validation test: run a short random action rollout
    print("Testing AeroPendulumEnv with random actions...")
    env = AeroPendulumEnv(render_mode=None)
    obs, info = env.reset(seed=42)
    print(f"Initial observation: {obs}")

    theta_values = []
    theta_dot_values = []

    for step in range(200):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        theta, theta_dot = env.state
        theta_values.append(theta)
        theta_dot_values.append(theta_dot)

        if terminated or truncated:
            print(f"Episode ended at step {step + 1}")
            break

    print(f"\nDynamics test results:")
    print(f"  Theta range: [{min(theta_values):.3f}, {max(theta_values):.3f}] rad")
    print(
        f"  Theta_dot range: [{min(theta_dot_values):.3f}, {max(theta_dot_values):.3f}] rad/s"
    )
    print("Environment test passed!")

    # Sanity check: angle error behavior
    print("\n" + "=" * 60)
    print("Sanity Check: Angle Error Behavior")
    print("=" * 60)
    env_test = AeroPendulumEnv(render_mode=None)
    env_test.theta_ref = math.radians(30)  # 30 degrees
    env_test.state = np.array([env_test.theta_ref, 0.0], dtype=np.float32)

    obs_at_ref = env_test._get_obs()
    reward_at_ref = env_test._get_reward(
        env_test.theta_ref, 0.0, 0.0
    )

    print(f"theta_ref = {math.degrees(env_test.theta_ref):.1f}°")
    print(f"state = [theta={math.degrees(env_test.theta_ref):.1f}°, theta_dot=0]")
    print(f"Observation: {obs_at_ref}")
    print(f"  sin(theta_err) ≈ {obs_at_ref[0]:.4f} (should be ≈ 0)")
    print(f"  cos(theta_err) ≈ {obs_at_ref[1]:.4f} (should be ≈ 1)")
    print(f"Reward at reference: {reward_at_ref:.4f} (should be high/least negative)")

    # Check that error is small
    theta_err = env_test._angle_wrap(env_test.theta_ref - env_test.theta_ref)
    assert abs(theta_err) < 1e-6, f"Angle error should be ~0, got {theta_err}"
    assert abs(obs_at_ref[0]) < 0.1, f"sin(theta_err) should be ~0, got {obs_at_ref[0]}"
    assert abs(obs_at_ref[1] - 1.0) < 0.1, f"cos(theta_err) should be ~1, got {obs_at_ref[1]}"

    print("✓ Angle error behavior check passed!")

    env.close()
    env_test.close()

