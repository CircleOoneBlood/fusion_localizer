"""Unit tests for GTSAM ISAM2 pose-graph backend and loop-closure verification."""
import math

import numpy as np

from fusion_localizer.loop_closure import LoopClosureConfig, LoopClosureDetector
from fusion_localizer.pose_graph import PoseGraphBackend, PoseGraphConfig
from fusion_localizer.scan_update import ScanUpdateConfig
from fusion_localizer.se2 import pose_between, pose_compose
from fusion_localizer.submap import SubmapConfig, create_submap, rebuild_distance_map, stamp_scan


def _square_loop_ground_truth():
    """10-node square loop where node 9 sits back near node 0 (5 m sides)."""
    return [
        np.array([0.0, 0.0, 0.0]),
        np.array([2.5, 0.0, 0.0]),
        np.array([5.0, 0.0, math.pi / 2]),
        np.array([5.0, 2.5, math.pi / 2]),
        np.array([5.0, 5.0, math.pi]),
        np.array([2.5, 5.0, math.pi]),
        np.array([0.0, 5.0, -math.pi / 2]),
        np.array([0.0, 2.5, -math.pi / 2]),
        np.array([0.0, 1.0, -math.pi / 2]),
        np.array([0.0, 0.0, 0.0]),
    ]


def _build_drifted_square_graph(drift_xy=0.8, drift_deg=10.0):
    truth = _square_loop_ground_truth()
    n = len(truth)
    step_dx = drift_xy / (n - 1)
    step_dth = math.radians(drift_deg) / (n - 1)

    pg = PoseGraphBackend(PoseGraphConfig())
    pg.add_prior(0, truth[0])
    for i in range(1, n):
        rel_true = pose_between(truth[i - 1], truth[i])
        rel_noisy = rel_true + np.array([step_dx, 0.3 * step_dx, step_dth])
        pg.add_submap_node(i - 1, i, rel_noisy)
    est_before = pg.optimize()
    return pg, truth, est_before


def test_pose_graph_closes_square_loop():
    pg, truth, est_before = _build_drifted_square_graph(drift_xy=0.8, drift_deg=10.0)
    err_before = np.hypot(*(est_before[9][:2] - truth[0][:2]))
    assert err_before > 0.5

    # Exact relative measurement from node 0 to node 9 closes the loop.
    rel_loop = pose_between(truth[0], truth[9])
    pg.add_loop_closure_factor(0, 9, rel_loop, sigmas=(0.02, 0.02, 0.01), cauchy_scale=3.0)
    est_after = pg.optimize()
    err_after = np.hypot(*(est_after[9][:2] - truth[0][:2]))
    assert err_after < 0.02, err_after

    polished = pg.batch_polish()
    err_polish = np.hypot(*(polished[9][:2] - truth[0][:2]))
    assert err_polish < 0.02, err_polish


def test_cauchy_robust_noise_resists_outlier_loop_closure():
    pg, truth, _ = _build_drifted_square_graph(drift_xy=0.05, drift_deg=1.0)
    # Add two consistent loop closures (0->9 and 1->8) and one gross 3.0 m outlier (0->5).
    pg.add_loop_closure_factor(0, 9, pose_between(truth[0], truth[9]), sigmas=(0.05, 0.05, 0.03), cauchy_scale=0.5)
    pg.add_loop_closure_factor(1, 8, pose_between(truth[1], truth[8]), sigmas=(0.05, 0.05, 0.03), cauchy_scale=0.5)
    pg.add_loop_closure_factor(0, 5, np.array([5.5, 8.0, math.pi]), sigmas=(0.08, 0.08, 0.04), cauchy_scale=0.5)
    est = pg.optimize()

    # Node 5 should remain near (2.5, 5.0), uncorrupted by the 3.0 m outlier.
    err_node5 = np.hypot(*(est[5][:2] - truth[5][:2]))
    assert err_node5 < 0.15, f'Outlier corrupted node 5 by {err_node5:.3f} m'


def _cast_rect_segments(pose, segments, angles):
    """Exact ray distances from `pose` (with 0 lidar offset) against 2D line segments."""
    x, y, th = pose
    ranges = np.full(len(angles), 12.0, dtype=np.float64)
    for i, a in enumerate(angles):
        dx, dy = math.cos(th + a), math.sin(th + a)
        best = 12.0
        for (x1, y1), (x2, y2) in segments:
            sx, sy = x2 - x1, y2 - y1
            denom = dx * sy - dy * sx
            if abs(denom) < 1e-9:
                continue
            rx, ry = x1 - x, y1 - y
            t = (rx * sy - ry * sx) / denom
            u = (rx * dy - ry * dx) / denom
            if t > 0.05 and 0.0 <= u <= 1.0:
                best = min(best, t)
        ranges[i] = best
    return ranges


def test_loop_closure_rejects_parallel_corridor_and_symmetric_hallway():
    cfg = SubmapConfig(resolution=0.05, submap_size_m=36.0)
    angles = np.linspace(-2.2, 2.2, 360)

    # 1) Long symmetric corridor (walls at y=-1.5 and y=0.0, extending x in [-15, 15] beyond max_range=10):
    # Multiple longitudinal shifts fit identically -> rejected by max_ambiguity_ratio.
    long_corridor_segs = [
        ((-15.0, -1.5), (15.0, -1.5)),
        ((-15.0, 0.0), (15.0, 0.0)),
    ]
    sub_corr = create_submap(0, np.array([0.0, -0.75, 0.0]), cfg)
    for px in (-2.0, -1.0, 0.0, 1.0, 2.0):
        pose_S = np.array([px, 0.0, 0.0])
        world_pose = pose_compose(sub_corr.anchor_pose, pose_S)
        r = _cast_rect_segments(world_pose, long_corridor_segs, angles)
        valid = r < 9.9
        pts = np.column_stack((r[valid] * np.cos(angles[valid]), r[valid] * np.sin(angles[valid])))
        for _ in range(3):
            stamp_scan(sub_corr, pose_S, pts, max_range=10.0, lidar_offset=0.0, config=cfg)
    rebuild_distance_map(sub_corr, cfg)

    detector = LoopClosureDetector(
        LoopClosureConfig(
            enabled=True,
            min_submap_gap=2,
            max_search_distance=10.0,
            min_inlier_ratio=0.65,
            max_through_wall_ratio=0.12,
            max_ambiguity_ratio=0.90,
            confirm_count=1,
        ),
        ScanUpdateConfig(beam_step=2),
        lidar_offset=0.0,
    )

    r_sym = _cast_rect_segments(np.array([0.5, -0.75, 0.0]), long_corridor_segs, angles)
    valid_sym = r_sym < 9.9
    pts_sym = np.column_stack((r_sym[valid_sym] * np.cos(angles[valid_sym]),
                               r_sym[valid_sym] * np.sin(angles[valid_sym])))
    match_sym = detector.detect(
        active_id=3,
        active_anchor=np.array([0.5, -0.75, 0.0]),
        pose_M_com=np.array([0.5, -0.75, 0.0]),
        points_com=pts_sym,
        frozen_submaps=[sub_corr],
        graph_estimates={0: sub_corr.anchor_pose, 3: np.array([0.5, -0.75, 0.0])},
        graph_covariances={0: np.diag([0.1, 0.1, 0.05]), 3: np.diag([2.0, 0.5, 0.1])},
        now_t=10.0,
    )
    assert match_sym is None

    # 2) Parallel lane with an opening/alcove on Lane B (y in [0.0, 1.5] + alcove y up to 3.0):
    # Matching Lane B's scan into Lane A's continuous wall shoots beams through Lane A's wall ->
    # rejected by max_through_wall_ratio.
    alcove_segs = [
        ((-6.0, -1.5), (6.0, -1.5)),
        ((-6.0, 0.0), (6.0, 0.0)),
        ((-6.0, 1.5), (-1.5, 1.5)),
        ((-1.5, 1.5), (-1.5, 3.0)),
        ((-1.5, 3.0), (1.5, 3.0)),
        ((1.5, 3.0), (1.5, 1.5)),
        ((1.5, 1.5), (6.0, 1.5)),
        ((-6.0, -1.5), (-6.0, 1.5)),
        ((6.0, -1.5), (6.0, 1.5)),
    ]
    sub_lane_a = create_submap(0, np.array([0.0, -0.75, 0.0]), cfg)
    lane_a_segs = [
        ((-6.0, -1.5), (6.0, -1.5)),
        ((-6.0, 0.0), (6.0, 0.0)),
        ((-6.0, -1.5), (-6.0, 0.0)),
        ((6.0, -1.5), (6.0, 0.0)),
    ]
    for px in (-2.0, -1.0, 0.0, 1.0, 2.0):
        pose_S = np.array([px, 0.0, 0.0])
        world_pose = pose_compose(sub_lane_a.anchor_pose, pose_S)
        r = _cast_rect_segments(world_pose, lane_a_segs, angles)
        valid = r < 9.9
        pts = np.column_stack((r[valid] * np.cos(angles[valid]), r[valid] * np.sin(angles[valid])))
        for _ in range(3):
            stamp_scan(sub_lane_a, pose_S, pts, max_range=10.0, lidar_offset=0.0, config=cfg)
    rebuild_distance_map(sub_lane_a, cfg)

    r_b = _cast_rect_segments(np.array([0.0, 0.75, 0.0]), alcove_segs, angles)
    valid_b = r_b < 9.9
    pts_b = np.column_stack((r_b[valid_b] * np.cos(angles[valid_b]),
                             r_b[valid_b] * np.sin(angles[valid_b])))
    match_lane = detector.detect(
        active_id=3,
        active_anchor=np.array([0.0, 0.75, 0.0]),
        pose_M_com=np.array([0.0, -0.5, 0.0]),
        points_com=pts_b,
        frozen_submaps=[sub_lane_a],
        graph_estimates={0: sub_lane_a.anchor_pose, 3: np.array([0.0, 0.75, 0.0])},
        graph_covariances={0: np.diag([0.1, 0.1, 0.05]), 3: np.diag([1.0, 2.0, 0.2])},
        now_t=12.0,
    )
    assert match_lane is None


def test_loop_closure_confirms_unique_asymmetric_room_after_two_hits():
    cfg = SubmapConfig(resolution=0.05, submap_size_m=20.0)
    angles = np.linspace(-2.2, 2.2, 360)
    # Asymmetric L-shaped room so pose is uniquely identifiable.
    room_segs = [
        ((-3.0, -2.0), (4.0, -2.0)),
        ((4.0, -2.0), (4.0, 1.0)),
        ((4.0, 1.0), (1.0, 1.0)),
        ((1.0, 1.0), (1.0, 3.0)),
        ((1.0, 3.0), (-3.0, 3.0)),
        ((-3.0, 3.0), (-3.0, -2.0)),
    ]
    sub0 = create_submap(0, np.zeros(3), cfg)
    for px, py, pth in [(0.0, 0.0, 0.0), (1.0, -0.5, 0.3), (-1.0, 0.5, -0.2)]:
        p = np.array([px, py, pth])
        r = _cast_rect_segments(p, room_segs, angles)
        valid = r < 9.9
        pts = np.column_stack((r[valid] * np.cos(angles[valid]), r[valid] * np.sin(angles[valid])))
        for _ in range(3):
            stamp_scan(sub0, p, pts, max_range=10.0, lidar_offset=0.0, config=cfg)
    rebuild_distance_map(sub0, cfg)

    detector = LoopClosureDetector(
        LoopClosureConfig(confirm_count=2, cooldown_seconds=1.0),
        ScanUpdateConfig(beam_step=2),
        lidar_offset=0.0,
    )

    true_pose = np.array([0.5, -0.3, 0.25])
    r = _cast_rect_segments(true_pose, room_segs, angles)
    valid = r < 9.9
    pts = np.column_stack((r[valid] * np.cos(angles[valid]), r[valid] * np.sin(angles[valid])))

    # Drift of ~0.6 m on the active anchor & pose estimate.
    drifted_anchor = np.array([0.6, 0.2, 0.1])
    drifted_pose = pose_compose(drifted_anchor, true_pose)

    # First hit: buffered, not yet confirmed.
    m1 = detector.detect(
        active_id=3,
        active_anchor=drifted_anchor,
        pose_M_com=drifted_pose,
        points_com=pts,
        frozen_submaps=[sub0],
        graph_estimates={0: np.zeros(3), 3: drifted_anchor},
        graph_covariances={0: np.diag([0.01, 0.01, 0.01]), 3: np.diag([0.8, 0.8, 0.2])},
        now_t=5.0,
    )
    assert m1 is None

    # Second hit: confirmed!
    m2 = detector.detect(
        active_id=3,
        active_anchor=drifted_anchor,
        pose_M_com=drifted_pose,
        points_com=pts,
        frozen_submaps=[sub0],
        graph_estimates={0: np.zeros(3), 3: drifted_anchor},
        graph_covariances={0: np.diag([0.01, 0.01, 0.01]), 3: np.diag([0.8, 0.8, 0.2])},
        now_t=5.5,
    )
    assert m2 is not None
    assert m2.old_id == 0 and m2.cur_id == 3
    assert m2.inlier_ratio >= 0.85
    # Verify rel_pose = T_{S0, S3}: composing S0 (0) with rel_pose and T_{S3, com} (=true_pose) recovers true_pose.
    # Since drifted_pose = drifted_anchor * true_pose, T_{S3, com} == true_pose, so S0 * rel_pose * true_pose == true_pose => rel_pose ~ 0!
    assert np.hypot(*(m2.rel_pose[:2])) < 0.05, m2.rel_pose
