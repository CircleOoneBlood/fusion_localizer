# Lateral Velocity ($v_y$) Estimation Design

## Overview
`fusion_localizer` optionally augments its default 5-state EKF (`[x, y, theta, gyro_bias, speed_scale]`) to a 7-state EKF that estimates rear-axle lateral velocity ($v_y$) and lateral accelerometer bias ($b_{a_y}$):

$$\mathbf{x} = [x,\; y,\; \theta,\; b_g,\; s,\; v_y,\; b_{a_y}]^T$$

This feature is gated behind `estimate_lateral_velocity: false` (default) in `LocalizerConfig` / `config/localizer.yaml`. When disabled, the filter executes the exact 5-state prediction and maintains unchanged indices (`0..4`).

---

## State & Reference Frames
| Index | Symbol | Meaning | Units |
|---|---|---|---|
| `0` | `X` | LiDAR (`laser`) X position in `map` | m |
| `1` | `Y` | LiDAR (`laser`) Y position in `map` | m |
| `2` | `THETA` | Heading in `map` | rad |
| `3` | `BIAS` | Gyro yaw-rate bias (`omega_meas - omega_true`) | rad/s |
| `4` | `SCALE` | Wheel speed scale (`v_true / v_wheel`) | - |
| `5` | `VY` | Rear-axle (`base_link`) lateral velocity (+left) | m/s |
| `6` | `AY_BIAS` | IMU lateral accel bias (`ay_meas - ay_true`) | m/s^2 |

- Appending `VY` and `AY_BIAS` at indices `5` and `6` preserves `0..4` across all existing consumers, logs, replay outputs, and tests.
- The LiDAR sits `lever_arm` metres ahead of `base_link`, so its total lateral velocity in the car frame is `vy_mid + omega * lever_arm`.
- `publish_vy_in_laser_frame` controls whether `Odometry.twist.twist.linear.y` outputs rear-axle slip $v_y$ (`false`, for bicycle-model controllers) or laser-frame lateral velocity $v_y + \omega \cdot \text{lever\_arm}$ (`true`, matching `child_frame_id: laser`).

---

## Motion Model (`fusion_localizer/ekf.py`)

### 1. With IMU Lateral Acceleration (`use_imu_accel=True` and `from_gyro=True`)
In the car's rotating body frame, specific lateral acceleration equals $\dot{v}_y + \omega v_x$, where $v_x = s \cdot v$ and $\omega = \omega_{\text{meas}} - b_g$:

$$a_y = (a_{y,\text{meas}} - b_{a_y}) - \omega v_x$$

$$v_{y,\text{new}} = \alpha v_y + a_y\,dt, \qquad v_{y,\text{mid}} = \frac{1}{2}(v_y + v_{y,\text{new}})$$

where $\alpha = \exp(-dt / \tau)$ if `lateral_decay > 0` else $1.0$ (default `lateral_decay = 0.0`, i.e., pure kinematics so sustained drifts do not bias $b_{a_y}$).

Linearized state couplings in `F`:
- `F[VY, VY] = alpha`
- `F[VY, BIAS] = forward * dt`
- `F[VY, SCALE] = -omega * v * dt`
- `F[VY, AY_BIAS] = -dt`
- `F[X, VY]`, `F[Y, VY]` and second-order `0.5 * dt**2` terms from `vy_mid` into `X, Y` for `BIAS`, `SCALE`, and `AY_BIAS`.

Input uncertainties (`speed`, `yaw_rate`, `accel_y`) map through `G @ Qu @ G.T`, plus random walks `bias_walk`, `scale_walk`, and `ay_bias_walk`.

### 2. Fallback Without IMU Acceleration (`use_imu_accel=False` or `from_gyro=False`)
When IMU lateral acceleration is disabled or timed out, $v_y$ decays exponentially toward zero with `lateral_fallback_decay` (default `0.25` s):

$$v_{y,\text{new}} = \alpha v_y, \qquad Q_{v_y, v_y} \mathrel{+}= \sigma_{\text{lateral}}^2 (1 - \alpha^2)$$

and pose corrections from LiDAR pull $v_y$ via `F[X, VY]` / `F[Y, VY]`.

---

## Scan Update (`fusion_localizer/scan_update.py`)
`scan_update` uses an **iterated EKF in whitened Cholesky coordinates** instead of `np.linalg.inv`:
1. Factor prior covariance $P_0 = L_0 L_0^T$ via `np.linalg.cholesky(0.5 * (prior_cov + prior_cov.T))`.
2. Parameterize $x - x_0 = L_0 z$, evaluate $J_L = J L_0$, and form $M = I + J_L^T W J_L$ (symmetric positive definite with eigenvalues $\ge 1$, regardless of scale spread across m, rad/s, and m/s^2).
3. Solve $M\,\Delta z = -(z + J_L^T W r)$ via Cholesky factors and recover posterior covariance $P = L_0 M^{-1} L_0^T$.

This avoids inverting ill-conditioned `prior_cov` directly and guarantees `cov` stays symmetric positive definite.

---

## How `gyro_bias` and `ay_bias` Are Observed
Neither bias is measured directly by a dedicated sensor. During `predict`, `F` creates off-diagonal cross-covariance in `cov` linking:
- `gyro_bias` $\leftrightarrow$ `theta` (heading drift between scans)
- `ay_bias` $\leftrightarrow$ `vy` $\leftrightarrow$ `(x, y)` (lateral drift relative to map walls)

When LiDAR scans correct pose against the static map, the prior coupling transfers part of the pose correction into `gyro_bias`, `speed_scale`, `vy`, and `ay_bias`.

---

## Configuration Summary
| Parameter | Default | Role |
|---|---|---|
| `estimate_lateral_velocity` | `false` | Enables 7-state model (`vy`, `ay_bias`) |
| `use_imu_accel` | `true` | Integrates `linear_acceleration.y` when available |
| `accel_scale` | `1.0` | Raw `linear_acceleration.y` to m/s^2 (negative flips sign) |
| `initial_ay_bias` | `0.0` | Initial lateral accel bias [m/s^2] |
| `initial_std_vy` | `0.2` | Initial $v_y$ std [m/s] |
| `initial_std_ay_bias` | `0.2` | Initial $b_{a_y}$ std [m/s^2] |
| `publish_vy_in_laser_frame` | `false` | `false` = rear axle $v_y$, `true` = laser frame |
| `motion.accel_y` | `0.3` | Lateral accel noise std [m/s^2] |
| `motion.ay_bias_walk` | `0.01` | Accel bias random walk [m/s^2 per sqrt(s)] |
| `motion.lateral_decay` | `0.0` | Optional decay with IMU accel [s] (`0` = disabled) |
| `motion.lateral_fallback_decay` | `0.25` | Decay time constant without IMU accel [s] |
