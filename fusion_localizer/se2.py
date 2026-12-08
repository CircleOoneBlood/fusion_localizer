"""Pure-NumPy SE(2) rigid-body pose and covariance helpers."""
import math

import numpy as np

from .ekf import wrap_angle


def pose_compose(a, b):
    """Compose two SE(2) poses T_a * T_b, wrapping the resulting heading."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    c = math.cos(a[2])
    s = math.sin(a[2])
    return np.array([
        a[0] + c * b[0] - s * b[1],
        a[1] + s * b[0] + c * b[1],
        float(wrap_angle(a[2] + b[2])),
    ], dtype=np.float64)


def pose_inverse(a):
    """Invert an SE(2) pose T_a^{-1}."""
    a = np.asarray(a, dtype=np.float64)
    c = math.cos(a[2])
    s = math.sin(a[2])
    return np.array([
        -(c * a[0] + s * a[1]),
        s * a[0] - c * a[1],
        float(wrap_angle(-a[2])),
    ], dtype=np.float64)


def pose_between(a, b):
    """Relative SE(2) pose T_a^{-1} * T_b expressing b in frame a."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    c = math.cos(a[2])
    s = math.sin(a[2])
    return np.array([
        c * dx + s * dy,
        -s * dx + c * dy,
        float(wrap_angle(b[2] - a[2])),
    ], dtype=np.float64)


def transform_pose_and_cov(T_ab, pose_b, cov_b):
    """Transform pose_b (3, or full EKF state) and cov_b by fixed rigid T_ab.

    Returns (pose_a[:3], cov_a) where cov_a preserves the shape of cov_b and
    rotates the xy covariance block (and xy cross-covariances) by R(theta_ab).
    """
    T_ab = np.asarray(T_ab, dtype=np.float64)
    pose_b = np.asarray(pose_b, dtype=np.float64)
    cov_b = np.asarray(cov_b, dtype=np.float64)
    pose_a = pose_compose(T_ab, pose_b[:3])

    c = math.cos(T_ab[2])
    s = math.sin(T_ab[2])
    n = cov_b.shape[0]
    J = np.eye(n, dtype=np.float64)
    J[0, 0], J[0, 1] = c, -s
    J[1, 0], J[1, 1] = s, c
    cov_a = J @ cov_b @ J.T
    cov_a = 0.5 * (cov_a + cov_a.T)
    return pose_a, cov_a
