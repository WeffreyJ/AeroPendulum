# Aeropendulum RL Project

This project implements a reinforcement learning (RL) agent using **Soft Actor-Critic (SAC)** to control a nonlinear aeropendulum system. The aeropendulum consists of a motor and propeller mounted at the end of a rigid pendulum arm, with the goal of stabilizing the pendulum at a desired angle while minimizing oscillation and control effort.

## Project Overview

The control objective is to drive the aeropendulum to a reference angle (typically 0 radians, the vertical equilibrium) using voltage commands to the motor. The RL agent learns a control policy through trial and error, receiving rewards based on how well it maintains the desired angle, minimizes angular velocity, and uses control effort efficiently.

## Mathematical Model

The aeropendulum dynamics are modeled by the following nonlinear differential equation:

```
θ̈ + (c/(M·l²))·θ̇ + (g/l)·sin(θ) = (K/(M·l))·v
```

Rearranged to solve for angular acceleration:

```
θ̈ = (K/(M·l))·v - (c/(M·l²))·θ̇ - (g/l)·sin(θ)
```

### Parameters

- **θ** (theta): Pendulum angle (rad)
- **θ̇** (theta_dot): Angular velocity (rad/s)
- **v**: Motor voltage input (V), bounded to [-V_max, V_max]
- **M**: Lumped mass at the end of the pendulum (kg)
- **l**: Pendulum arm length (m)
- **c**: Viscous damping coefficient (N·m·s)
- **K**: Thrust/torque coefficient mapping voltage to effective torque
- **g**: Gravitational acceleration (9.81 m/s²)

### Default Physical Parameters

- M = 0.2 kg
- l = 0.3 m
- c = 0.05 N·m·s
- K = 0.5 (lumped units)
- max_voltage = 6.0 V

The model is a **reduced-order** representation that lumps the motor electrical dynamics into the coefficient K, making it suitable for control design while maintaining the essential nonlinear behavior of the system.

## RL Environment Design

### State vs Observation

- **Internal State**: `[θ, θ̇]` - The true physical state of the system
- **Observation**: `[sin(θ), cos(θ), θ̇]` - What the agent observes

We use sin/cos representation for the angle to avoid the discontinuity at 2π radians. This makes the observation space continuous and easier for neural networks to learn from.

### Action Space

The action is a continuous scalar in `[-1, 1]`, which is scaled to voltage:
```
v = action × max_voltage
```

### Reward Structure

The reward is a negative quadratic penalty that encourages:
1. **Angle tracking**: Minimize `(θ - θ_ref)²`
2. **Stability**: Minimize `θ̇²` (reduce oscillation)
3. **Efficiency**: Minimize `(v/max_voltage)²` (reduce control effort)

```
reward = -(w_θ·(θ - θ_ref)² + w_θ̇·θ̇² + w_u·(v/max_voltage)²)
```

Default weights:
- w_θ = 2.0
- w_θ̇ = 0.1
- w_u = 0.001

### Episode Termination

An episode terminates when:
- **Termination**: `|θ| > max_θ` OR `|θ̇| > max_θ̇` (system exceeds safe limits)
- **Truncation**: Maximum number of steps reached (default: 10 seconds at 50 Hz = 500 steps)

Default limits:
- max_θ = 80° (in radians)
- max_θ̇ = 20.0 rad/s

## Extended Environment Features

The environment supports several advanced features for more realistic and challenging training:

### Task Modes

The environment supports different control tasks via the `mode` parameter:

- **`regulation`** (default): Constant reference angle `theta_ref`
- **`step_ref`**: Step changes in reference (0 → `theta_ref_step` at `t_step`)
- **`sine_ref`**: Sinusoidal reference tracking: `theta_ref(t) = A·sin(ω·t)`
- **`disturbance`**: Can be combined with other modes to add disturbances

### Curriculum Learning

The `difficulty_level` parameter (1-3) controls initial condition ranges:
- **Level 1**: Small perturbations (`|θ₀| < 0.1`, `|θ̇₀| < 0.1`)
- **Level 2**: Moderate range (`|θ₀| < 0.3`, `|θ̇₀| < 1.0`)
- **Level 3**: Large range up to near safety limits

Set via `options={"difficulty_level": N}` in `reset()` for curriculum learning.

### Domain Randomization

Enable parameter randomization for improved robustness:
- `randomize_params=True`: Randomizes M, l, c, K at each reset (±10% by default)
- Parameters are fixed within an episode but vary across episodes
- Helps train policies that generalize to different physical configurations

### Disturbances

Add realistic disturbances via `disturbance_mode`:
- **`none`** (default): No disturbances
- **`impulse`**: Torque impulses at specified times
- **`gust`**: Low-pass filtered random torque (simulates wind gusts)

### Observation Noise

Add sensor noise for more realistic training:
- `obs_noise_std_theta`: Noise on sin/cos(theta) components
- `obs_noise_std_theta_dot`: Noise on angular rate measurement

### Action Rate Limiting

Limit voltage change rate for realistic actuator constraints:
- `max_dv_per_step`: Maximum voltage change per time step (V/step)
- Simulates motor dynamics and prevents unrealistic control jumps

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. **Create a virtual environment** (recommended):

```bash
python -m venv .venv
source .venv/bin/activate  # On Mac/Linux
# or
.venv\Scripts\activate  # On Windows
```

2. **Install dependencies**:

```bash
pip install -r requirements.txt
```

This will install:
- `numpy` - Numerical computations
- `matplotlib` - Plotting and visualization
- `gymnasium` - RL environment API
- `stable-baselines3` - RL algorithms (automatically installs PyTorch)

## Usage

### 1. Train Upright Control

Train a SAC agent to hold the aeropendulum upright (theta = 0) from a wide range of initial conditions:

```bash
python train_upright.py --timesteps 200000
```

This script:
- Trains the agent to stabilize at `theta_ref = 0` (upright)
- Uses wide initial conditions (theta ∈ [-60°, 60°], theta_dot ∈ [-5, 5] rad/s)
- Saves the model to `models/sac_upright`
- Performs a quick evaluation after training

**Options**:
- `--timesteps`: Total training timesteps (default: 200000)
- `--seed`: Random seed (default: 0)
- `--random-ref`: Randomize `theta_ref` each episode for general setpoint control

**Visualize the trained policy**:
```bash
python visualize_upright.py
```

This shows the pendulum converging to and holding upright in 3D visualization.

**Note on Setpoint Control**: The environment uses error-based observations (`theta - theta_ref`), making it ready for arbitrary target angles. To train a general setpoint controller that can stabilize at any angle, use:

```bash
python train_upright.py --timesteps 200000 --random-ref
```

This randomizes `theta_ref` each episode, training a policy that generalizes to different target angles. You can also change `theta_ref` at runtime:

```python
env = AeroPendulumEnv()
env.theta_ref = np.deg2rad(25)  # Hold at 25 degrees
```

### 2. Train General Agent (Original)

Train a SAC agent on the aeropendulum environment (original training script):

```bash
python train_sac.py --timesteps 200000
```

**Command-line options**:
- `--timesteps`: Total training timesteps (default: 200000)
- `--seed`: Random seed (default: 0)
- `--logdir`: TensorBoard log directory (default: `./tb_logs/aeropendulum_sac`)
- `--learning-rate`: Learning rate (default: 3e-4)
- `--batch-size`: Batch size (default: 256)
- `--buffer-size`: Replay buffer size (default: 100000)
- `--gamma`: Discount factor (default: 0.99)

The trained model will be saved to `models/aeropendulum_sac`.

**Monitor training** with TensorBoard:
```bash
tensorboard --logdir ./tb_logs/aeropendulum_sac
```

### 2. Evaluate the Trained Policy

Run evaluation episodes and generate plots:

```bash
python eval_policy.py --episodes 5
```

This will:
- Run 5 evaluation episodes with the trained policy
- Save timeseries data to `results/episode_*.npz`
- Generate plots in `figures/episode_*.png` showing:
  - Pendulum angle vs time
  - Angular velocity vs time
  - Control voltage vs time
  - Reward vs time

**Comparison mode** (compare trained vs random vs zero policy):
```bash
python eval_policy.py --comparison
```

This generates a comparison plot showing all three policies on the same figure.

### 3. Visualize in 3D

Watch the trained policy control the aeropendulum in real-time 3D visualization:

```bash
python visualize.py --episodes 3
```

This opens an interactive 3D matplotlib window showing:
- The pendulum rod and mass
- Real-time trajectory trace of the pendulum tip
- The agent's control actions

**Options**:
- `--episodes`: Number of episodes to visualize (default: 3)
- `--no-sleep`: Don't sleep between steps (faster visualization)
- `--model-path`: Path to trained model (default: `models/aeropendulum_sac`)

### 4. Classical Baseline Controller

Compare RL performance against a classical PD/PID controller:

```bash
python run_baseline.py --controller pd --kp 5.0 --kd 2.0 --episodes 5
```

**Options**:
- `--controller`: `pd` or `pid` (default: `pd`)
- `--kp`, `--kd`, `--ki`: Controller gains
- `--episodes`: Number of episodes (default: 5)
- `--mode`: Environment mode (default: `regulation`)

### 5. Advanced Evaluation & Visualization

Generate phase portraits, energy plots, and policy maps:

```bash
# Phase portrait and energy plots (automatically generated for first episode)
python eval_policy.py --episodes 5 --phase-portrait --energy

# Policy map (heatmap of control actions)
python policy_map.py --n-points 50 --plot-type heatmap
```

**Policy Map Options**:
- `--n-points`: Grid resolution (default: 50)
- `--theta-range`: Theta range in radians (default: -1.5 1.5)
- `--theta-dot-range`: Theta_dot range (default: -10.0 10.0)
- `--plot-type`: `heatmap`, `quiver`, or `both`

### 6. Robust Evaluation

Test policy robustness with parameter randomization and disturbances:

```bash
python eval_policy.py --episodes 10 --randomize-params --disturbance-mode gust
```

This evaluates the policy under varying conditions to assess robustness.

## Configuration Files

Use JSON configuration files to easily reproduce experiments:

```bash
python train_sac.py --config configs/base.json
```

The config file specifies environment parameters, reward weights, and training hyperparameters. CLI arguments override config values. See `configs/base.json` for an example.

## Project Structure

```
aeropendulum-rl/
├── aeropendulum/          # Main package
│   ├── __init__.py       # Package exports
│   ├── env.py            # Gymnasium environment + dynamics
│   └── viz.py            # Visualization helpers
├── train_sac.py          # Training script
├── eval_policy.py        # Evaluation and plotting script
├── visualize.py          # 3D visualization script
├── run_baseline.py       # Classical controller evaluation
├── policy_map.py         # Policy map visualization
├── classical_baselines.py # PD/PID controller implementations
├── requirements.txt      # Python dependencies
├── README.md             # This file
├── configs/              # Configuration files
│   └── base.json         # Example config
├── tests/                # Unit tests
│   ├── test_dynamics_equilibrium.py
│   └── test_env_api.py
├── models/               # Trained models (created during training)
├── tb_logs/              # TensorBoard logs (created during training)
├── results/              # Evaluation data (created during evaluation)
└── figures/              # Generated plots (created during evaluation)
```

### File Descriptions

- **`aeropendulum/env.py`**: Implements the `AeroPendulumEnv` class with:
  - Nonlinear dynamics integration
  - Observation/action space definitions
  - Reward function
  - 3D rendering capabilities
  - Extended features: modes, curriculum, randomization, disturbances, noise, rate limiting

- **`aeropendulum/viz.py`**: Helper functions for running visualizations with different policies

- **`train_sac.py`**: Main training script using Stable-Baselines3 SAC algorithm
  - Supports JSON config files via `--config`
  - Configurable environment and training hyperparameters

- **`eval_policy.py`**: Evaluation script that:
  - Loads trained models
  - Runs evaluation episodes
  - Logs timeseries data
  - Generates performance plots (timeseries, phase portraits, energy)
  - Supports robust evaluation with randomization/disturbances

- **`visualize.py`**: Standalone script for real-time 3D visualization using trained policies

- **`run_baseline.py`**: Evaluates classical PD/PID controllers for comparison

- **`policy_map.py`**: Generates policy heatmaps/quiver plots showing control actions across state space

- **`classical_baselines.py`**: PD and PID controller implementations

- **`train_upright.py`**: Trains SAC agent specifically for upright control with wide initial conditions

- **`visualize_upright.py`**: 3D visualization of trained upright control policy

- **`quick_test.py`**: Quick test script for environment validation

## Testing

Run unit tests to verify environment functionality:

```bash
pytest tests/
```

Tests verify:
- Dynamics correctness at equilibrium
- Environment API compliance (Gymnasium)
- Observation/action space shapes
- Episode termination logic
- Seed reproducibility
- Mode parameter functionality

## Extending the Project

Here are some ideas for extending and modifying the project:

### 1. Change Reference Angle or Use Tracking Modes

Use different task modes for varied control objectives:

```python
# Non-zero constant reference
env = AeroPendulumEnv(theta_ref=math.radians(30), mode="regulation")

# Step reference tracking
env = AeroPendulumEnv(mode="step_ref", theta_ref_step=math.radians(10), t_step=2.0)

# Sinusoidal reference tracking
env = AeroPendulumEnv(mode="sine_ref", sine_amplitude=math.radians(15), sine_frequency=0.5)
```

### 2. Use Built-in Disturbances

The environment already supports disturbances:

```python
# Impulse disturbances
env = AeroPendulumEnv(
    disturbance_mode="impulse",
    impulse_times=[2.0, 5.0],
    impulse_magnitude=1.0
)

# Gust disturbances (low-pass filtered noise)
env = AeroPendulumEnv(
    disturbance_mode="gust",
    gust_strength=0.5,
    gust_cutoff=1.0  # Hz
)
```

### 3. Compare Different RL Algorithms

Try different algorithms from Stable-Baselines3:
- **TD3** (Twin Delayed DDPG): Often more stable than DDPG
- **PPO** (Proximal Policy Optimization): On-policy algorithm
- **DDPG**: Deep Deterministic Policy Gradient

Example:
```python
from stable_baselines3 import TD3
model = TD3("MlpPolicy", env, ...)
```

### 4. More Realistic Motor Model

Incorporate electrical motor dynamics (e.g., first-order lag) instead of direct voltage-to-torque mapping:

```python
# Add motor state: current_voltage
# Update with: current_voltage += dt * (v - current_voltage) / tau_motor
# Use current_voltage in dynamics instead of v
```

### 5. Port to Other RL Libraries

The environment uses the standard Gymnasium API, so it can be used with:
- **Ray RLlib**
- **RLLib**
- **Tianshou**
- Custom implementations

### 6. Add State Estimation

If you want to simulate sensor noise, modify `_get_obs()` to add noise:

```python
def _get_obs(self):
    obs = np.array([sin(theta), cos(theta), theta_dot])
    noise = self.np_random.normal(0, 0.01, size=obs.shape)
    return obs + noise
```

## Troubleshooting

### Import Errors

If you get import errors, make sure you're in the project root directory and the virtual environment is activated.

### Model Not Found

If `visualize.py` or `eval_policy.py` can't find the model, make sure you've trained one first:
```bash
python train_sac.py --timesteps 200000
```

### Visualization Window Not Appearing

Make sure you have a display available (not running in headless mode). On Linux, you may need to set:
```bash
export DISPLAY=:0
```

### Training is Slow

- Reduce `--timesteps` for faster testing
- Use `--no-sleep` in visualization for faster rendering
- Consider using GPU-accelerated PyTorch (install CUDA version)

## Citation

If you use this code in your research, please cite:

```bibtex
@software{aeropendulum_rl,
  title = {Aeropendulum RL: Reinforcement Learning for Nonlinear Pendulum Control},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/yourusername/aeropendulum-rl}
}
```

## License

This project is provided as-is for educational and research purposes.

## Acknowledgments

- Built with [Gymnasium](https://gymnasium.farama.org/) and [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)
- Inspired by classical control problems in nonlinear dynamics

