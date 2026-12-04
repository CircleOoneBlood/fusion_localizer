"""Synthetic check: known trajectory in a fake room, noisy inputs, wrong start pose."""
import math

import numpy as np
import pytest

from fusion_localizer.distance_map import DistanceMap, truncated_distance
from fusion_localizer.ekf import AY_BIAS, BIAS, SCALE, VY
from fusion_localizer.localizer import Localizer, LocalizerConfig

RES = 0.05


def room():
    """10 m x 6 m room with a pillar and a notch, as an occupancy grid (row 0 = bottom)."""
    occ = np.zeros((int(6 / RES), int(10 / RES)), bool)
    occ[:2, :] = occ[-2:, :] = occ[:, :2] = occ[:, -2:] = True
    occ[50:70, 120:130] = True      # pillar
    occ[:30, 60:64] = True          # notch from the bottom wall
    return occ


def cast(occ, pose, angles, max_range=10.0):
    """Ideal LiDAR ranges by stepping along each beam."""
    x, y, th = pose
    steps = np.arange(0.0, max_range, RES / 2)
    ranges = np.zeros(len(angles))
    for i, a in enumerate(angles):
        px, py = x + steps * math.cos(th + a), y + steps * math.sin(th + a)
        c, r = (px / RES).astype(int), (py / RES).astype(int)
        inside = (c >= 0) & (r >= 0) & (c < occ.shape[1]) & (r < occ.shape[0])
        hit = np.flatnonzero(~inside | occ[np.clip(r, 0, occ.shape[0] - 1),
                                           np.clip(c, 0, occ.shape[1] - 1)])
        ranges[i] = steps[hit[0]] if len(hit) else 0.0
    return ranges


def test_converges_and_tracks():
    occ = room()
    dmap = DistanceMap(truncated_distance(occ, RES, 0.5), RES, np.zeros(2), 0.5)
    config = LocalizerConfig(initial_gyro_bias=0.0, lidar_offset=0.0, com_offset=0.0)
    loc = Localizer(dmap, config)
    rng = np.random.default_rng(0)
    angles = -2.356 + np.arange(811) * 0.0058172

    true = np.array([2.0, 3.0, 0.0])
    loc.initialize(0.0, 2.25, 2.85, 0.08)       # 0.29 m and 4.6 deg off
    v, bias, dt = 1.0, 0.01, 0.02
    errors = []
    for k in range(1, 300):                      # 6 s, curve
        t = k * dt
        omega = 0.35 * math.sin(0.5 * t)
        true = true + np.array([v * math.cos(true[2]) * dt, v * math.sin(true[2]) * dt, omega * dt])
        loc.on_wheel(t, v * 1.03 + rng.normal(0, 0.02), 0.0)       # 3 % speed error
        loc.on_gyro(t, (omega + bias + rng.normal(0, 0.002)) / config.gyro_scale)
        if k % 4 == 0:                                              # ~12 Hz scans
            ranges = cast(occ, true, angles) + rng.normal(0, 0.01, len(angles))
            loc.on_scan(t, ranges, angles[0], angles[1] - angles[0], 0.0)
        errors.append(np.hypot(*(loc.state[:2] - true[:2])))
    assert np.mean(errors[-100:]) < 0.05, np.mean(errors[-100:])
    assert abs(loc.state[3] - bias) < 0.01
    assert not loc.lost


@pytest.mark.parametrize('estimate_vy', [False, True])
def test_global_startup_search_is_independent_of_ekf_state_size(estimate_vy):
    occ = room()
    dmap = DistanceMap(truncated_distance(occ, RES, 0.5), RES, np.zeros(2), 0.5)
    dmap.free = ~occ
    loc = Localizer(dmap, LocalizerConfig(estimate_lateral_velocity=estimate_vy))
    angle_min, angle_step = -2.356, 0.0058172
    true = np.array([6.0, 3.5, 0.4])
    ranges = cast(occ, true, angle_min + np.arange(811) * angle_step)

    pose, fit, _ = loc.initialize_global(0.0, ranges, angle_min, angle_step)
    assert pose.shape == (3,)
    assert fit > 0.9
    # A symmetric room can admit several fits; this checks the startup path.
    loc.initialize(0.0, *pose)
    assert loc.state.shape == (7 if estimate_vy else 5,)
    assert loc.on_scan(0.0, ranges, angle_min, angle_step, 0.0).accepted


@pytest.mark.parametrize('estimate_vy', [False, True])
def test_pose_set_by_hand_is_matched_to_the_scan(estimate_vy):
    occ = room()
    dmap = DistanceMap(truncated_distance(occ, RES, 0.5), RES, np.zeros(2), 0.5)
    config = LocalizerConfig(lidar_offset=0.0, com_offset=0.0, estimate_lateral_velocity=estimate_vy)
    loc = Localizer(dmap, config)
    angles = -2.356 + np.arange(811) * 0.0058172
    true = np.array([6.0, 3.5, 0.4])
    ranges = cast(occ, true, angles) + np.random.default_rng(0).normal(0, 0.01, len(angles))

    # a click 0.9 m and 23 deg off: far outside what the update alone pulls back
    state, fit, found = loc.initialize_near(0.0, 6.7, 2.9, 0.0, ranges, angles[0], angles[1] - angles[0])
    assert found and fit > 0.9, fit
    assert np.hypot(*(state[:2] - true[:2])) < 0.1, state
    assert abs(state[2] - true[2]) < 0.05, state
    assert state.shape == (7 if estimate_vy else 5,)
    np.testing.assert_allclose(np.diag(loc.cov)[:3], np.square([0.1, 0.1, 0.05]))

    # Make sure a subsequent scan update works with the initialized state and covariance.
    result = loc.on_scan(0.0, ranges, angles[0], angles[1] - angles[0], 0.0)
    assert result.accepted
    assert result.cov.shape == (state.size, state.size)

    # With no valid returns, use the pose as given, preserving learned calibration.
    loc.state[BIAS:SCALE + 1] = [0.02, 1.06]
    if estimate_vy:
        loc.state[VY], loc.state[AY_BIAS] = 0.5, 0.12
        loc.cov[AY_BIAS, AY_BIAS] = 0.01
    empty = np.full(len(angles), 30.0)
    state, fit, found = loc.initialize_near(1.0, 2.0, 2.0, 1.0, empty, angles[0], angles[1] - angles[0])
    assert not found and fit == 0.0
    np.testing.assert_allclose(state[:VY], [2.0, 2.0, 1.0, 0.02, 1.06])
    np.testing.assert_allclose(np.diag(loc.cov)[:3],
                               np.square([config.initial_std_xy] * 2 + [config.initial_std_theta]))
    if estimate_vy:
        assert state[VY] == 0.0
        assert state[AY_BIAS] == 0.12
        assert loc.cov[AY_BIAS, AY_BIAS] == 0.01


@pytest.mark.parametrize('estimate_vy', [False, True])
def test_com_reference_frame_with_lidar_offset_and_lateral_velocity(estimate_vy):
    occ = room()
    dmap = DistanceMap(truncated_distance(occ, RES, 0.5), RES, np.zeros(2), 0.5)
    dmap.free = ~occ
    lidar_offset, com_offset = 0.10, 0.17
    config = LocalizerConfig(
        initial_gyro_bias=0.0,
        lidar_offset=lidar_offset,
        com_offset=com_offset,
        estimate_lateral_velocity=estimate_vy,
        accel_scale=1.0,
    )
    loc = Localizer(dmap, config)
    angles = -2.356 + np.arange(811) * 0.0058172
    rng = np.random.default_rng(1)

    # Constant-radius non-sliding turn inside the 10x6 room (x in [2.3, 4.7], y in [1.5, 3.9]):
    # CoM has lateral velocity vy_com = com_offset * omega, and measured centripetal
    # acceleration at CoM is omega * vx (so true ay - omega*vx == 0).
    vx, omega, dt = 1.2, 1.0, 0.02
    vy_com = com_offset * omega
    com_true = np.array([3.5, 1.5, 0.0])
    # Start slightly off so scan updates actively pull CoM to com_true.
    loc.initialize(0.0, com_true[0] + 0.15, com_true[1] - 0.10, com_true[2] + 0.05)
    if estimate_vy:
        loc.state[VY] = vy_com

    errors = []
    for k in range(1, 200):
        t = k * dt
        mid = com_true[2] + 0.5 * omega * dt
        com_true = com_true + np.array([
            (vx * math.cos(mid) - vy_com * math.sin(mid)) * dt,
            (vx * math.sin(mid) + vy_com * math.cos(mid)) * dt,
            omega * dt,
        ])
        loc.on_wheel(t, vx, omega)
        loc.on_gyro(t, omega / config.gyro_scale, raw_ay=omega * vx)
        if k % 4 == 0:
            laser_pose = np.array([
                com_true[0] + lidar_offset * math.cos(com_true[2]),
                com_true[1] + lidar_offset * math.sin(com_true[2]),
                com_true[2],
            ])
            ranges = cast(occ, laser_pose, angles) + rng.normal(0, 0.01, len(angles))
            result = loc.on_scan(t, ranges, angles[0], angles[1] - angles[0], 0.0)
            assert result.accepted
        errors.append(np.hypot(*(loc.state[:2] - com_true[:2])))

    assert np.mean(errors[-50:]) < 0.05
    assert abs(loc.lateral_speed() - vy_com) < 0.05

    # Verify global init returns CoM pose, not laser pose, when scan is cast from laser_pose.
    laser_pose = np.array([
        com_true[0] + lidar_offset * math.cos(com_true[2]),
        com_true[1] + lidar_offset * math.sin(com_true[2]),
        com_true[2],
    ])
    ranges = cast(occ, laser_pose, angles)
    found_com, fit, _ = loc.initialize_global(10.0, ranges, angles[0], angles[1] - angles[0])
    assert fit > 0.9
    assert np.hypot(*(found_com[:2] - com_true[:2])) < 0.15
