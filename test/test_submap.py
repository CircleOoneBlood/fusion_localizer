"""Unit tests for SE(2) rigid helpers and log-odds submap ray-casting."""
import math

import numpy as np

from fusion_localizer.se2 import (
    pose_between,
    pose_compose,
    pose_inverse,
    transform_pose_and_cov,
)
from fusion_localizer.submap import (
    RolloverContext,
    SubmapConfig,
    create_submap,
    default_rollover_policy,
    distance_rollover,
    exceeds_grid_radius,
    overlap_rollover,
    rebuild_distance_map,
    seed_overlap_submap,
    select_mapping_beams,
    stamp_scan,
)


def test_se2_group_identities():
    a = np.array([1.7, -2.3, 1.2])
    b = np.array([-0.8, 3.1, -2.5])
    np.testing.assert_allclose(pose_compose(a, pose_inverse(a)), np.zeros(3), atol=1e-12)
    np.testing.assert_allclose(pose_compose(pose_inverse(a), a), np.zeros(3), atol=1e-12)
    rel = pose_between(a, b)
    np.testing.assert_allclose(pose_compose(a, rel), b, atol=1e-12)


def test_transform_pose_and_cov_matches_finite_difference_jacobian():
    rng = np.random.default_rng(42)
    T_ab = np.array([1.4, -0.9, 0.73])
    pose_b = np.array([-0.5, 2.1, -0.4, 0.01, 1.03, 0.12, -0.3])
    A = rng.normal(size=(7, 7))
    cov_b = A @ A.T + 0.1 * np.eye(7)

    pose_a, cov_a = transform_pose_and_cov(T_ab, pose_b, cov_b)

    eps = 1e-6
    J_fd = np.eye(7)
    base = pose_compose(T_ab, pose_b[:3])
    for j in range(3):
        dp = np.zeros(3)
        dp[j] = eps
        plus = pose_compose(T_ab, pose_b[:3] + dp)
        minus = pose_compose(T_ab, pose_b[:3] - dp)
        diff = plus - minus
        diff[2] = ((diff[2] + math.pi) % (2.0 * math.pi)) - math.pi
        J_fd[:3, j] = diff / (2.0 * eps)

    expected_cov = J_fd @ cov_b @ J_fd.T
    expected_cov = 0.5 * (expected_cov + expected_cov.T)
    np.testing.assert_allclose(pose_a, base, atol=1e-12)
    np.testing.assert_allclose(cov_a, expected_cov, atol=1e-8)

    # Also test (3,) / (3, 3) call signature.
    pose3, cov3 = transform_pose_and_cov(T_ab, pose_b[:3], cov_b[:3, :3])
    np.testing.assert_allclose(pose3, base, atol=1e-12)
    np.testing.assert_allclose(cov3, expected_cov[:3, :3], atol=1e-8)


def _box_points_com(pose_S, lidar_offset, box_half_x=3.0, box_half_y=2.0, n_angles=360):
    """Exact intersections of rays from laser origin with an axis-aligned box in S."""
    lx = pose_S[0] + lidar_offset * math.cos(pose_S[2])
    ly = pose_S[1] + lidar_offset * math.sin(pose_S[2])
    angles = np.linspace(-math.pi, math.pi, n_angles, endpoint=False)
    world_angles = pose_S[2] + angles
    ranges = np.empty(n_angles, dtype=np.float64)
    for i, wa in enumerate(world_angles):
        ca, sa = math.cos(wa), math.sin(wa)
        ts = []
        if abs(ca) > 1e-9:
            for wx in (-box_half_x, box_half_x):
                t = (wx - lx) / ca
                if t > 0 and abs(ly + t * sa) <= box_half_y + 1e-9:
                    ts.append(t)
        if abs(sa) > 1e-9:
            for wy in (-box_half_y, box_half_y):
                t = (wy - ly) / sa
                if t > 0 and abs(lx + t * ca) <= box_half_x + 1e-9:
                    ts.append(t)
        ranges[i] = min(ts)
    pts_com = np.column_stack((
        ranges * np.cos(angles) + lidar_offset,
        ranges * np.sin(angles),
    ))
    return pts_com, angles, ranges


def test_stamp_scan_places_walls_and_clears_free_space_from_laser():
    cfg = SubmapConfig(resolution=0.05, submap_size_m=16.0)
    sub = create_submap(0, np.zeros(3), cfg)
    lidar_offset = 0.25  # deliberately large offset to distinguish laser vs com origin
    pose_S = np.array([0.4, -0.3, 0.2])
    pts_com, _, _ = _box_points_com(pose_S, lidar_offset)

    # Stamp twice so log_odds crosses occupied_thresh_log (2 * 0.85 > 0.62)
    # and free_thresh_log (2 * -0.40 = -0.80 -> stamp 4 times so 4 * -0.40 = -1.60 < -1.41).
    for _ in range(4):
        stamp_scan(sub, pose_S, pts_com, max_range=10.0, lidar_offset=lidar_offset, config=cfg)
    dm = rebuild_distance_map(sub, cfg, stamp=1.0)
    assert dm is not None
    assert dm._pyramid is None  # lazy: not built while active

    # Wall probes along all 4 sides of the 6m x 4m box.
    wall_probes = np.array([
        [3.0, 0.0], [-3.0, 0.0], [0.0, 2.0], [0.0, -2.0],
        [3.0, 1.5], [-3.0, -1.2], [2.1, 2.0], [-2.1, -2.0],
    ])
    dists = dm.lookup_distance(wall_probes)
    assert np.all(dists < cfg.resolution), dists

    # Free space check around laser origin.
    lx = pose_S[0] + lidar_offset * math.cos(pose_S[2])
    ly = pose_S[1] + lidar_offset * math.sin(pose_S[2])
    c = int(math.floor((lx - dm.origin[0]) / dm.resolution))
    r = int(math.floor((ly - dm.origin[1]) / dm.resolution))
    assert dm.free[r, c]

    # Single-beam check: rays clear from laser, not behind laser toward com.
    sub_single = create_submap(1, np.zeros(3), cfg)
    # Only +x beam from laser of length 2.0 m -> laser at (0.5, 0), com at (0.0, 0)
    pts_one = np.array([[2.5, 0.0]])  # com_x = 0.5 + 2.0 = 2.5
    stamp_scan(sub_single, np.array([0.0, 0.0, 0.0]), pts_one, max_range=10.0,
               lidar_offset=0.5, config=cfg)
    # Cell at x=0.1 (between com=0.0 and laser=0.5) must remain untouched (0.0 log-odds)
    c_behind = int(math.floor((0.1 - sub_single.origin[0]) / cfg.resolution))
    r_zero = int(math.floor((0.0 - sub_single.origin[1]) / cfg.resolution))
    assert sub_single.log_odds[r_zero, c_behind] == 0.0
    # Cell at x=1.2 (between laser=0.5 and hit=2.5) must be cleared (< 0)
    c_front = int(math.floor((1.2 - sub_single.origin[0]) / cfg.resolution))
    assert sub_single.log_odds[r_zero, c_front] < 0.0


def test_max_range_beams_clear_free_space_without_wall_hit():
    cfg = SubmapConfig(resolution=0.05, submap_size_m=24.0)
    sub = create_submap(0, np.zeros(3), cfg)
    angles = np.array([0.0, math.pi / 2])
    ranges = np.array([15.0, 3.0])  # first is clipped beyond max_range=10.0, second hits at 3.0
    _, sel_angles, clamped, is_hit = select_mapping_beams(
        ranges, angles[0], angles[1] - angles[0], beam_step=1, min_range=0.15, max_range=10.0,
    )
    assert np.array_equal(is_hit, [False, True])
    pts_com = np.column_stack((clamped * np.cos(sel_angles), clamped * np.sin(sel_angles)))
    for _ in range(4):
        stamp_scan(sub, np.zeros(3), pts_com, max_range=10.0, lidar_offset=0.0, config=cfg, is_hit=is_hit)
    dm = rebuild_distance_map(sub, cfg)
    # No wall at x=10.0 along angle 0
    assert dm.lookup_distance(np.array([[10.0, 0.0]]))[0] >= cfg.max_wall_distance - 1e-6
    # Wall at y=3.0 along angle pi/2
    assert dm.lookup_distance(np.array([[0.0, 3.0]]))[0] < cfg.resolution


def test_rollover_overlap_scans_match_previous_submap_walls():
    cfg = SubmapConfig(resolution=0.05, submap_size_m=20.0, overlap_scans=5)
    sub0 = create_submap(0, np.zeros(3), cfg)
    lidar_offset = 0.10
    poses = [np.array([0.5 * i, 0.2 * math.sin(i), 0.1 * i]) for i in range(6)]
    for p in poses:
        pts_com, _, _ = _box_points_com(p, lidar_offset, box_half_x=4.0, box_half_y=3.0)
        for _ in range(2):
            stamp_scan(sub0, p, pts_com, max_range=10.0, lidar_offset=lidar_offset, config=cfg, record=False)
        stamp_scan(sub0, p, pts_com, max_range=10.0, lidar_offset=lidar_offset, config=cfg, record=True)
    dm0 = rebuild_distance_map(sub0, cfg)

    new_anchor = np.array([2.5, 0.3, 0.5])
    sub1, rel = seed_overlap_submap(sub0, new_id=1, new_anchor=new_anchor,
                                    lidar_offset=lidar_offset, config=cfg, stamp=2.0)
    assert len(sub1.stamped_scans) == 5
    np.testing.assert_allclose(rel, new_anchor, atol=1e-12)

    # Probe world wall points from sub0 transformed into sub1's local frame.
    world_probes = np.array([[4.0, 0.0], [-4.0, 0.0], [0.0, 3.0], [0.0, -3.0]])
    d0 = dm0.lookup_distance(world_probes)
    assert np.all(d0 < cfg.resolution)

    inv_rel = pose_inverse(rel)
    c, s = math.cos(inv_rel[2]), math.sin(inv_rel[2])
    probes_s1 = np.column_stack((
        c * world_probes[:, 0] - s * world_probes[:, 1] + inv_rel[0],
        s * world_probes[:, 0] + c * world_probes[:, 1] + inv_rel[1],
    ))
    d1 = sub1.distance_map.lookup_distance(probes_s1)
    assert np.all(d1 < cfg.resolution), d1


def test_rollover_policies_and_grid_safety_guard():
    cfg = SubmapConfig(rollover_scans=10, rollover_distance=5.0, submap_size_m=36.0)
    sub = create_submap(0, np.zeros(3), cfg)
    ctx_ok = RolloverContext(sub, np.array([2.0, 0.0, 0.0]), np.zeros((10, 2)),
                             np.eye(5), 0.9, 1.0, cfg)
    assert not default_rollover_policy(ctx_ok)
    ctx_far = RolloverContext(sub, np.array([5.1, 0.0, 0.0]), np.zeros((10, 2)),
                              np.eye(5), 0.9, 1.0, cfg)
    assert default_rollover_policy(ctx_far)
    assert distance_rollover(1.5)(ctx_ok)
    assert not overlap_rollover(0.5)(ctx_ok)
    assert exceeds_grid_radius(np.array([8.5, 0.0, 0.0]), max_range=10.0, config=cfg)
