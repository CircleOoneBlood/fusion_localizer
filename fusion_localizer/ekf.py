"""Five-state EKF: LiDAR pose in the map, gyro bias and wheel-speed scale.

State   [x, y, theta, gyro_bias, speed_scale]
        x, y, theta : pose of the LiDAR (laser frame) in the map  [m, m, rad]
        gyro_bias   : added to the true yaw rate by the gyro       [rad/s]
        speed_scale : true speed / wheel speed                      [-]
Inputs  v     : wheel speed of the rear axle (base_link)           [m/s]
        omega : measured yaw rate (gyro, or the steering-based odometry estimate)

The LiDAR sits `lever_arm` metres ahead of the rear axle, so when the car turns it also
moves sideways: v_lidar = (s*v, omega*lever_arm) in the car frame.
"""
from dataclasses import dataclass

import numpy as np

X, Y, THETA, BIAS, SCALE = range(5)
N_STATE = 5


def wrap_angle(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


@dataclass(frozen=True)
class MotionNoise:
    """Standard deviations per prediction step (one IMU or odometry sample)."""
    speed: float = 0.05          # wheel speed error [m/s]
    speed_relative: float = 0.05  # ... plus this fraction of the speed
    yaw_rate: float = 0.02       # gyro / yaw-rate input error [rad/s]
    lateral: float = 0.05        # sideways slip velocity [m/s]
    bias_walk: float = 2e-4      # gyro bias random walk [rad/s per sqrt(s)]
    scale_walk: float = 2e-3     # speed scale random walk [1 per sqrt(s)]


def predict(state, cov, v, omega_measured, dt, lever_arm, noise, from_gyro=True):
    """Propagate state and covariance by one input sample of length dt.

    from_gyro=False: omega is the steering-based odometry estimate, which has no gyro
    bias, so the bias is neither applied nor coupled to the pose.
    """
    x, y, theta, bias, scale = state
    omega = omega_measured - bias if from_gyro else omega_measured
    mid = theta + 0.5 * omega * dt          # midpoint heading over the step
    c, s = np.cos(mid), np.sin(mid)
    forward = scale * v
    sideways = omega * lever_arm

    new = state.copy()
    new[X] = x + (forward * c - sideways * s) * dt
    new[Y] = y + (forward * s + sideways * c) * dt
    new[THETA] = wrap_angle(theta + omega * dt)

    F = np.eye(N_STATE)
    F[X, THETA] = (-forward * s - sideways * c) * dt
    F[Y, THETA] = (forward * c - sideways * s) * dt
    if from_gyro:
        F[X, BIAS] = lever_arm * s * dt
        F[Y, BIAS] = -lever_arm * c * dt
        F[THETA, BIAS] = -dt
    F[X, SCALE] = v * c * dt
    F[Y, SCALE] = v * s * dt

    # input noise: speed, yaw rate and sideways slip, mapped into the state
    G = np.zeros((N_STATE, 3))
    G[X, 0], G[Y, 0] = scale * c * dt, scale * s * dt
    G[X, 1], G[Y, 1], G[THETA, 1] = -lever_arm * s * dt, lever_arm * c * dt, dt
    G[X, 2], G[Y, 2] = -s * dt, c * dt
    speed_std = noise.speed + noise.speed_relative * abs(v)
    Qu = np.diag([speed_std ** 2, noise.yaw_rate ** 2, noise.lateral ** 2])
    Q = G @ Qu @ G.T
    Q[BIAS, BIAS] += noise.bias_walk ** 2 * dt
    Q[SCALE, SCALE] += noise.scale_walk ** 2 * dt
    return new, F @ cov @ F.T + Q
