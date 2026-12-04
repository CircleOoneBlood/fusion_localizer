"""Five-state (or seven-state with lateral velocity) EKF for map localization.

5-state [x, y, theta, gyro_bias, speed_scale]
7-state [x, y, theta, gyro_bias, speed_scale, vy, ay_bias]
        x, y, theta : pose of the vehicle CoM in the map            [m, m, rad]
        gyro_bias   : added to the true yaw rate by the gyro         [rad/s]
        speed_scale : true speed / wheel speed                        [-]
        vy          : CoM lateral velocity (car frame, +left)         [m/s]
        ay_bias     : added to true lateral accel by the IMU          [m/s^2]
Inputs  v     : wheel speed (longitudinal car speed)                  [m/s]
        omega : measured yaw rate (gyro, or steering-based odometry)  [rad/s]
        ay    : optional measured lateral acceleration at CoM (IMU)   [m/s^2]

In 7-state mode, `vy` is the CoM lateral velocity directly, so CoM motion needs no
lever-arm correction. In 5-state mode (no `vy`), zero rear-axle slip gives the CoM a
kinematic lateral velocity of `omega * com_offset`.
"""
from dataclasses import dataclass

import numpy as np

X, Y, THETA, BIAS, SCALE = range(5)
VY, AY_BIAS = 5, 6
N_STATE = 5
N_STATE_VY = 7


def wrap_angle(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


@dataclass(frozen=True)
class MotionNoise:
    """Standard deviations per prediction step (one IMU or odometry sample)."""
    speed: float = 0.05                    # wheel speed error [m/s]
    speed_relative: float = 0.05           # ... plus this fraction of the speed
    yaw_rate: float = 0.02                 # gyro / yaw-rate input error [rad/s]
    lateral: float = 0.05                  # sideways slip velocity [m/s]
    bias_walk: float = 2e-4                # gyro bias random walk [rad/s per sqrt(s)]
    scale_walk: float = 2e-3               # speed scale random walk [1 per sqrt(s)]
    accel_y: float = 0.3                   # lateral accelerometer noise [m/s^2]
    ay_bias_walk: float = 1e-2             # lateral accel bias random walk [m/s^2 per sqrt(s)]
    lateral_decay: float = 0.0             # optional vy decay time constant with IMU accel [s] (0 = pure kinematics)
    lateral_fallback_decay: float = 0.25   # vy decay time constant without IMU accel [s]


def predict(state, cov, v, omega_measured, dt, com_offset, noise, from_gyro=True,
            ay_measured=None):
    """Propagate CoM state and covariance by one input sample of length dt.

    from_gyro=False: omega is the steering-based odometry estimate, which has no gyro
    bias, so the bias is neither applied nor coupled to the pose.
    """
    n = len(state)
    x, y, theta, bias, scale = state[:N_STATE]
    omega = omega_measured - bias if from_gyro else omega_measured
    mid = theta + 0.5 * omega * dt          # midpoint heading over the step
    c, s = np.cos(mid), np.sin(mid)
    forward = scale * v

    use_vy = n == N_STATE_VY
    use_accel = use_vy and from_gyro and ay_measured is not None
    # In 7-state mode vy is already at CoM; 5-state mode models Ackermann CoM swing.
    lever = 0.0 if use_vy else com_offset
    if use_vy:
        vy, ay_bias = state[VY], state[AY_BIAS]
        tau = noise.lateral_decay if use_accel else noise.lateral_fallback_decay
        alpha = float(np.exp(-dt / tau)) if tau > 0.0 else 1.0
        if use_accel:
            ay = (ay_measured - ay_bias) - omega * forward
            vy_new = alpha * vy + ay * dt
            vy_mid = 0.5 * (vy + vy_new)
        else:
            vy_new = alpha * vy
            vy_mid = 0.5 * (1.0 + alpha) * vy
    else:
        vy_mid = 0.0

    sideways = vy_mid + omega * lever

    new = state.copy()
    new[X] = x + (forward * c - sideways * s) * dt
    new[Y] = y + (forward * s + sideways * c) * dt
    new[THETA] = wrap_angle(theta + omega * dt)
    if use_vy:
        new[VY] = vy_new

    F = np.eye(n)
    F[X, THETA] = (-forward * s - sideways * c) * dt
    F[Y, THETA] = (forward * c - sideways * s) * dt
    if from_gyro:
        F[X, BIAS] = lever * s * dt
        F[Y, BIAS] = -lever * c * dt
        F[THETA, BIAS] = -dt
    F[X, SCALE] = v * c * dt
    F[Y, SCALE] = v * s * dt

    # input noise: speed, yaw rate and lateral input (slip or accel_y), mapped into state
    G = np.zeros((n, 3))
    G[X, 0], G[Y, 0] = scale * c * dt, scale * s * dt
    G[X, 1], G[Y, 1], G[THETA, 1] = -lever * s * dt, lever * c * dt, dt

    if use_vy:
        c_vy = 0.5 * (1.0 + alpha)
        F[X, VY] = -c_vy * s * dt
        F[Y, VY] = c_vy * c * dt
        F[VY, VY] = alpha
        if use_accel:
            F[VY, BIAS] = forward * dt
            F[VY, SCALE] = -omega * v * dt
            F[VY, AY_BIAS] = -dt
            F[X, BIAS] -= 0.5 * forward * s * dt * dt
            F[Y, BIAS] += 0.5 * forward * c * dt * dt
            F[X, SCALE] += 0.5 * omega * v * s * dt * dt
            F[Y, SCALE] -= 0.5 * omega * v * c * dt * dt
            F[X, AY_BIAS] = 0.5 * s * dt * dt
            F[Y, AY_BIAS] = -0.5 * c * dt * dt

            G[VY, 0] = -omega * scale * dt
            G[X, 0] += 0.5 * omega * scale * s * dt * dt
            G[Y, 0] -= 0.5 * omega * scale * c * dt * dt
            G[VY, 1] = -forward * dt
            G[X, 1] += 0.5 * forward * s * dt * dt
            G[Y, 1] -= 0.5 * forward * c * dt * dt
            G[VY, 2] = dt
            G[X, 2], G[Y, 2] = -0.5 * s * dt * dt, 0.5 * c * dt * dt
            lat_std = noise.accel_y
        else:
            lat_std = 0.0
    else:
        G[X, 2], G[Y, 2] = -s * dt, c * dt
        lat_std = noise.lateral

    speed_std = noise.speed + noise.speed_relative * abs(v)
    Qu = np.diag([speed_std ** 2, noise.yaw_rate ** 2, lat_std ** 2])
    Q = G @ Qu @ G.T
    Q[BIAS, BIAS] += noise.bias_walk ** 2 * dt
    Q[SCALE, SCALE] += noise.scale_walk ** 2 * dt
    if use_vy:
        if not use_accel:
            Q[VY, VY] += noise.lateral ** 2 * (1.0 - alpha ** 2)
        Q[AY_BIAS, AY_BIAS] += noise.ay_bias_walk ** 2 * dt
    next_cov = F @ cov @ F.T + Q
    return new, 0.5 * (next_cov + next_cov.T)
