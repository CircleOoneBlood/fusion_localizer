"""EKF-Submap + GTSAM SLAM orchestrator, typed backend protocol, and worker."""
from dataclasses import dataclass, replace
import math
from typing import Callable

import numpy as np

from .ekf import wrap_angle
from .localizer import Localizer, LocalizerConfig
from .loop_closure import LoopClosureConfig, LoopClosureDetector
from .map_export import GlobalOccupancyGrid, compose_occupancy_grid, export_nav2_map
from .pose_graph import PoseGraphBackend, PoseGraphConfig
from .scan_update import ScanUpdateResult, beam_selection, scan_update
from .search import hierarchical_search, ray_through_wall_ratio
from .se2 import pose_between, pose_compose, pose_inverse, transform_pose_and_cov
from .submap import (
    LocalSubmap,
    RolloverContext,
    RolloverPolicy,
    SubmapConfig,
    create_submap,
    default_rollover_policy,
    exceeds_grid_radius,
    rebuild_distance_map,
    seed_overlap_submap,
    select_mapping_beams,
    should_stamp_scan,
    stamp_scan,
)


@dataclass(frozen=True)
class InitGraphMsg:
    submap_id: int
    anchor: np.ndarray


@dataclass(frozen=True)
class SubmapRolloverMsg:
    frozen_submap: LocalSubmap
    prev_id: int
    cur_id: int
    rel_pose: np.ndarray
    rel_cov: np.ndarray


@dataclass(frozen=True)
class LoopCheckMsg:
    active_id: int
    active_anchor: np.ndarray
    pose_M_com: np.ndarray
    points_com: np.ndarray
    stamp: float
    active_snapshot: LocalSubmap | None = None


@dataclass(frozen=True)
class SaveMapMsg:
    out_prefix: str
    active_snapshot: LocalSubmap | None = None


BackendInboundMsg = InitGraphMsg | SubmapRolloverMsg | LoopCheckMsg | SaveMapMsg


@dataclass(frozen=True)
class GraphUpdateMsg:
    estimates: dict[int, np.ndarray]
    occupancy_grid: GlobalOccupancyGrid | None = None
    odom_edges: tuple[tuple[int, int], ...] = ()
    loop_edges: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class SaveMapResultMsg:
    success: bool
    yaml_path: str = ''
    error: str = ''


BackendOutboundMsg = GraphUpdateMsg | SaveMapResultMsg


def _snapshot_submap(submap: LocalSubmap) -> LocalSubmap:
    """Lightweight copy of a submap's observed state for cross-thread map composition/export."""
    return LocalSubmap(
        submap_id=submap.submap_id,
        anchor_pose=submap.anchor_pose.copy(),
        origin=submap.origin.copy(),
        resolution=submap.resolution,
        log_odds=submap.log_odds.copy(),
        observed_bbox=submap.observed_bbox,
        stamped_scans=list(submap.stamped_scans),
        distance_map=None,
        frozen=submap.frozen,
        last_dm_rebuild_time=submap.last_dm_rebuild_time,
    )


class SlamBackendWorker:
    """Single-owner backend executing GTSAM ISAM2, DistancePyramid build, and loop search."""

    def __init__(
        self,
        submap_config: SubmapConfig,
        graph_config: PoseGraphConfig,
        loop_config: LoopClosureConfig,
        loc_config: LocalizerConfig,
        loop_check_period: float = 0.5,
    ):
        self.submap_config = submap_config
        self.pose_graph = PoseGraphBackend(graph_config)
        self.loop_detector = LoopClosureDetector(
            loop_config, loc_config.scan, loc_config.search, loc_config.lidar_offset,
        )
        self.lidar_offset = loc_config.lidar_offset
        self.loop_check_period = float(loop_check_period)
        self.frozen_submaps: list[LocalSubmap] = []
        self.all_submaps: dict[int, LocalSubmap] = {}
        self._active_snapshot: LocalSubmap | None = None
        self._last_loop_check_t = -1e9
        self._last_map_compose_t = -1e9
        self.loop_closures = 0

    def _compose_if_due(self, stamp: float, estimates: dict[int, np.ndarray],
                        force: bool = False) -> GlobalOccupancyGrid | None:
        if not force and stamp - self._last_map_compose_t < self.submap_config.map_publish_period:
            return None
        self._last_map_compose_t = stamp
        submaps = list(self.all_submaps.values())
        if self._active_snapshot is not None and self._active_snapshot.submap_id not in self.all_submaps:
            submaps.append(self._active_snapshot)
        return compose_occupancy_grid(submaps, estimates, self.submap_config.resolution)

    def _graph_update(self, estimates: dict[int, np.ndarray], grid: GlobalOccupancyGrid | None) -> GraphUpdateMsg:
        return GraphUpdateMsg(
            estimates=estimates,
            occupancy_grid=grid,
            odom_edges=tuple(self.pose_graph.odom_edges),
            loop_edges=tuple(self.pose_graph.loop_edges),
        )

    def handle(self, msg: BackendInboundMsg, force_map: bool = False) -> BackendOutboundMsg | None:
        if isinstance(msg, InitGraphMsg):
            self.pose_graph.add_prior(msg.submap_id, msg.anchor)
            estimates = self.pose_graph.optimize()
            return self._graph_update(estimates, None)

        if isinstance(msg, SubmapRolloverMsg):
            frozen = msg.frozen_submap
            if frozen.distance_map is not None:
                _ = frozen.distance_map.pyramid
            self.frozen_submaps.append(frozen)
            self.all_submaps[frozen.submap_id] = frozen
            self.pose_graph.add_submap_node(msg.prev_id, msg.cur_id, msg.rel_pose, msg.rel_cov)
            estimates = self.pose_graph.optimize()
            grid = self._compose_if_due(frozen.last_dm_rebuild_time, estimates, force=force_map)
            return self._graph_update(estimates, grid)

        if isinstance(msg, LoopCheckMsg):
            if msg.active_snapshot is not None:
                self._active_snapshot = msg.active_snapshot
            estimates = self.pose_graph.estimates
            loop_triggered = False
            if msg.stamp - self._last_loop_check_t >= self.loop_check_period:
                self._last_loop_check_t = msg.stamp
                match = self.loop_detector.detect(
                    active_id=msg.active_id,
                    active_anchor=msg.active_anchor,
                    pose_M_com=msg.pose_M_com,
                    points_com=msg.points_com,
                    frozen_submaps=self.frozen_submaps,
                    graph_estimates=estimates,
                    graph_covariances=self.pose_graph.covariances,
                    now_t=msg.stamp,
                )
                if match is not None:
                    self.pose_graph.add_loop_closure_factor(match.old_id, match.cur_id, match.rel_pose)
                    estimates = self.pose_graph.optimize()
                    self.loop_closures += 1
                    loop_triggered = True
            grid = self._compose_if_due(msg.stamp, estimates, force=force_map or loop_triggered)
            if loop_triggered or grid is not None:
                return self._graph_update(estimates, grid)
            return None

        if isinstance(msg, SaveMapMsg):
            try:
                if msg.active_snapshot is not None:
                    self._active_snapshot = msg.active_snapshot
                polished = self.pose_graph.batch_polish()
                submaps = list(self.all_submaps.values())
                if self._active_snapshot is not None and self._active_snapshot.submap_id not in self.all_submaps:
                    submaps.append(self._active_snapshot)
                _, yaml_path = export_nav2_map(
                    submaps, polished, msg.out_prefix, self.submap_config, self.lidar_offset,
                )
                return SaveMapResultMsg(True, yaml_path=str(yaml_path))
            except Exception as exc:
                return SaveMapResultMsg(False, error=str(exc))

        return None


class SlamLocalizer:
    """High-rate EKF local odometry + scan-to-submap frontend coupled to GTSAM backend."""

    def __init__(
        self,
        config: LocalizerConfig = LocalizerConfig(),
        submap_config: SubmapConfig = SubmapConfig(),
        graph_config: PoseGraphConfig = PoseGraphConfig(),
        loop_config: LoopClosureConfig = LoopClosureConfig(),
        rollover_fn: RolloverPolicy | None = None,
        backend_sink: Callable[[BackendInboundMsg], None] | None = None,
        loop_check_period: float = 0.5,
    ):
        self.config = config
        self.slam_config = submap_config
        self.graph_config = graph_config
        self.loop_config = loop_config
        self._rollover_fn = rollover_fn or default_rollover_policy
        self._ekf = Localizer(None, config)

        self.active_submap: LocalSubmap | None = None
        self._prev_submap: LocalSubmap | None = None
        self.active_anchor = np.zeros(3, dtype=np.float64)
        self._submaps: dict[int, LocalSubmap] = {}
        self._graph_estimates: dict[int, np.ndarray] = {}
        self._last_snapshot_time = -1e9
        self._last_search_time = -1e9
        self._recover_attempts = 0
        self.latest_grid: GlobalOccupancyGrid | None = None
        self.odom_edges: tuple[tuple[int, int], ...] = ()
        self.loop_edges: tuple[tuple[int, int], ...] = ()

        if backend_sink is None:
            self.worker: SlamBackendWorker | None = SlamBackendWorker(
                submap_config, graph_config, loop_config, config,
                loop_check_period=loop_check_period,
            )
            self._backend_sink = self._inline_dispatch
        else:
            self.worker = None
            self._backend_sink = backend_sink

    # ------------------------------------------------------------------ Localizer contract
    @property
    def initialized(self) -> bool:
        return self._ekf.initialized

    @property
    def state(self) -> np.ndarray:
        return self._ekf.state

    @property
    def cov(self) -> np.ndarray:
        return self._ekf.cov

    @property
    def time(self) -> float:
        return self._ekf.time

    @property
    def lost(self) -> bool:
        return self._ekf.lost

    @property
    def rejected_in_a_row(self) -> int:
        return self._ekf.rejected_in_a_row

    @property
    def recoveries(self) -> int:
        return self._ekf.recoveries

    @property
    def last_points(self):
        return self._ekf.last_points

    @property
    def last_scan(self):
        return self._ekf.last_scan

    def yaw_rate(self) -> float:
        return self._ekf.yaw_rate()

    def forward_speed(self) -> float:
        return self._ekf.forward_speed()

    def lateral_speed(self) -> float:
        return self._ekf.lateral_speed()

    def on_gyro(self, t: float, raw_rate: float, raw_ay: float | None = None) -> None:
        self._ekf.on_gyro(t, raw_rate, raw_ay)

    def on_wheel(self, t: float, v: float, omega_odom: float) -> None:
        self._ekf.on_wheel(t, v, omega_odom)

    # ------------------------------------------------------------------ backend sync
    def _inline_dispatch(self, msg: BackendInboundMsg) -> None:
        reply = self.worker.handle(msg)
        if isinstance(reply, GraphUpdateMsg):
            self.apply_graph_estimates(
                reply.estimates,
                occupancy_grid=reply.occupancy_grid,
                odom_edges=reply.odom_edges,
                loop_edges=reply.loop_edges,
            )

    def apply_graph_estimates(
        self,
        estimates: dict[int, np.ndarray],
        occupancy_grid: GlobalOccupancyGrid | None = None,
        odom_edges: tuple[tuple[int, int], ...] = (),
        loop_edges: tuple[tuple[int, int], ...] = (),
    ) -> None:
        """Apply updated submap anchor poses from GTSAM rigidly onto EKF state history."""
        for sid, pose in estimates.items():
            self._graph_estimates[sid] = pose.copy()
            if sid in self._submaps:
                self._submaps[sid].anchor_pose = pose.copy()
        if occupancy_grid is not None:
            self.latest_grid = occupancy_grid
        if odom_edges:
            self.odom_edges = odom_edges
        if loop_edges:
            self.loop_edges = loop_edges

        if self.active_submap is None or not self.initialized:
            return
        cur_id = self.active_submap.submap_id
        if cur_id not in estimates:
            return
        new_anchor = estimates[cur_id]
        delta_T = pose_compose(new_anchor, pose_inverse(self.active_anchor))
        if math.hypot(float(delta_T[0]), float(delta_T[1])) > 1e-6 or abs(float(delta_T[2])) > 1e-6:
            self.active_anchor = new_anchor.copy()
            self.active_submap.anchor_pose = new_anchor.copy()
            for step in self._ekf.history:
                step.state[:3], step.cov = transform_pose_and_cov(delta_T, step.state, step.cov)

    def snapshot_active_submap(self) -> LocalSubmap | None:
        return None if self.active_submap is None else _snapshot_submap(self.active_submap)

    def all_submaps_snapshot(self) -> list[LocalSubmap]:
        return [_snapshot_submap(s) for s in self._submaps.values()]

    def graph_estimates(self) -> dict[int, np.ndarray]:
        return {k: v.copy() for k, v in self._graph_estimates.items()}

    # ------------------------------------------------------------------ scan processing
    def _initialize_from_first_scan(self, end_time, ranges, angle_min, angle_increment, time_increment):
        self._ekf.initialize(end_time, 0.0, 0.0, 0.0, std_xy=0.01, std_theta=0.01)
        sub0 = create_submap(0, np.zeros(3, dtype=np.float64), self.slam_config)
        dense_idx, dense_ang, dense_r, is_hit = select_mapping_beams(
            ranges, angle_min, angle_increment,
            self.slam_config.map_beam_step, self.config.scan.min_range, self.config.scan.max_range,
        )
        if len(dense_r):
            dense_pts = self._ekf._scan_points_in_com(dense_ang, dense_r)
            stamp_scan(
                sub0, np.zeros(3, dtype=np.float64), dense_pts,
                self.config.scan.max_range, self.config.lidar_offset,
                self.slam_config, is_hit=is_hit,
            )
            rebuild_distance_map(sub0, self.slam_config, stamp=end_time)

        self.active_submap = sub0
        self.active_anchor = np.zeros(3, dtype=np.float64)
        self._submaps[0] = sub0
        self._graph_estimates[0] = np.zeros(3, dtype=np.float64)
        self._last_snapshot_time = end_time
        self._backend_sink(InitGraphMsg(submap_id=0, anchor=np.zeros(3, dtype=np.float64)))

        _, angles, r = beam_selection(ranges, angle_min, angle_increment, self.config.scan)
        ekf_pts = self._ekf._scan_points_in_com(angles, r)
        res = ScanUpdateResult(
            self.state.copy(), self.cov.copy(), True, len(ekf_pts), 1.0, 0.0, 0,
        )
        self._ekf.last_points = ekf_pts
        self._ekf.last_scan = (end_time, res)
        return res

    def _scan_passes_submap_guard(self, result_S, step_cov_S, points_com, dmap) -> bool:
        if not result_S.accepted:
            return False
        c = self.config
        if c.search.use_ray_consistency:
            tw = ray_through_wall_ratio(
                result_S.state[:3], points_com, dmap, c.lidar_offset,
                c.search.ray_min_range, c.search.ray_clear_margin,
            )
            if tw > c.max_through_wall_ratio:
                return False
            std_xy = math.sqrt(max(float(step_cov_S[0, 0]), float(step_cov_S[1, 1]), 0.0))
            std_th = math.sqrt(max(float(step_cov_S[2, 2]), 0.0))
            if (std_xy > c.high_cov_search_std or std_th > c.high_cov_search_theta):
                if result_S.inlier_ratio < c.uncertain_min_inlier_ratio:
                    return False
        return True

    def _recover_in_submap(self, prior_S, cov_S, points_com, dmap, stamp):
        c = self.config
        self._last_search_time = stamp
        min_std_xy = (1.5 / c.search.sigma_scale) * (1.8 ** min(self._recover_attempts, 2))
        min_std_th = 0.35 * (1.8 ** min(self._recover_attempts, 2))
        cov3 = cov_S[:3, :3].copy()
        cov3[0, 0] = max(cov3[0, 0], min_std_xy ** 2)
        cov3[1, 1] = max(cov3[1, 1], min_std_xy ** 2)
        cov3[2, 2] = max(cov3[2, 2], min_std_th ** 2)
        res = hierarchical_search(
            prior_S[:3], cov3, points_com, dmap, c.scan, c.search, c.lidar_offset, global_mode=False,
        )
        if res is None or res.inlier_ratio < c.recover_min_inlier_ratio:
            self._recover_attempts += 1
            return None
        if c.search.use_ray_consistency and res.through_wall_ratio > c.max_through_wall_ratio:
            self._recover_attempts += 1
            return None
        guess = prior_S.copy()
        guess[:3] = res.pose
        cov_guess = cov_S.copy()
        cov_guess[:3, :] = cov_guess[:, :3] = 0.0
        cov_guess[:3, :3] = np.diag([0.1 ** 2, 0.1 ** 2, 0.05 ** 2])
        updated = scan_update(guess, cov_guess, points_com, dmap, c.scan)
        if not self._scan_passes_submap_guard(updated, cov_guess, points_com, dmap):
            self._recover_attempts += 1
            return None
        self._ekf.recoveries += 1
        self._recover_attempts = 0
        return updated

    def _evaluate_against_active(self, step, points_com):
        dmap = self.active_submap.distance_map
        if dmap is None:
            return ScanUpdateResult(step.state, step.cov, True, len(points_com), 1.0, 0.0, 0)

        T_Si_M = pose_inverse(self.active_anchor)
        prior_S = step.state.copy()
        prior_S[:3], cov_S = transform_pose_and_cov(T_Si_M, step.state, step.cov)

        result_S = scan_update(prior_S, cov_S, points_com, dmap, self.config.scan)
        if not self._scan_passes_submap_guard(result_S, cov_S, points_com, dmap):
            result_S = replace(result_S, state=prior_S, cov=cov_S, accepted=False)
            c = self.config
            std_xy = math.sqrt(max(float(cov_S[0, 0]), float(cov_S[1, 1]), 0.0))
            std_th = math.sqrt(max(float(cov_S[2, 2]), 0.0))
            uncertain = std_xy > c.high_cov_search_std or std_th > c.high_cov_search_theta
            need_recover = uncertain or (self._ekf.rejected_in_a_row + 1 >= c.recover_after)
            if need_recover and (step.t - self._last_search_time) >= c.search_cooldown:
                reloc_S = self._recover_in_submap(prior_S, cov_S, points_com, dmap, step.t)
                if reloc_S is not None:
                    result_S = reloc_S

        if result_S.accepted:
            state_M = result_S.state.copy()
            state_M[:3], cov_M = transform_pose_and_cov(self.active_anchor, result_S.state, result_S.cov)
            return replace(result_S, state=state_M, cov=cov_M)
        return replace(result_S, state=step.state, cov=step.cov, accepted=False)

    def _relative_odom_cov(self, rel_pose: np.ndarray, step_cov_M: np.ndarray) -> np.ndarray:
        T_Si_M = pose_inverse(self.active_anchor)
        _, cov_S = transform_pose_and_cov(T_Si_M, np.zeros(3), step_cov_M[:3, :3])
        dist = math.hypot(float(rel_pose[0]), float(rel_pose[1]))
        dth = abs(float(rel_pose[2]))
        g = self.graph_config
        sig_xy = max(g.min_odom_sigma_xy, g.odom_xy_sigma_per_m * dist)
        sig_th = max(g.min_odom_sigma_theta, g.odom_theta_sigma_per_rad * dth)
        rel_cov = cov_S + np.diag([sig_xy ** 2, sig_xy ** 2, sig_th ** 2])
        return 0.5 * (rel_cov + rel_cov.T)

    def _maybe_stamp_and_rollover(
        self, end_time, k, step, points_com, result_M,
        ranges, angle_min, angle_increment, time_increment,
    ):
        pose_S = pose_between(self.active_anchor, step.state[:3])
        if should_stamp_scan(self.active_submap, pose_S, self.slam_config):
            d_idx, d_ang, d_r, is_hit = select_mapping_beams(
                ranges, angle_min, angle_increment,
                self.slam_config.map_beam_step, self.config.scan.min_range, self.config.scan.max_range,
            )
            if len(d_r):
                d_times = end_time - (len(ranges) - 1 - d_idx) * time_increment
                dense_pts = self._ekf._deskewed_points(d_ang, d_r, d_times, k)
                stamp_scan(
                    self.active_submap, pose_S, dense_pts,
                    self.config.scan.max_range, self.config.lidar_offset,
                    self.slam_config, is_hit=is_hit,
                )
                if end_time - self.active_submap.last_dm_rebuild_time >= self.slam_config.distance_rebuild_interval:
                    rebuild_distance_map(self.active_submap, self.slam_config, stamp=end_time)

        ctx = RolloverContext(
            self.active_submap, pose_S, points_com, step.cov,
            result_M.inlier_ratio, end_time, self.slam_config,
        )
        if self._rollover_fn(ctx) or exceeds_grid_radius(pose_S, self.config.scan.max_range, self.slam_config):
            rebuild_distance_map(self.active_submap, self.slam_config, stamp=end_time)
            frozen = self.active_submap
            frozen.frozen = True
            prev_id = frozen.submap_id
            cur_id = prev_id + 1
            T_new = step.state[:3].copy()
            next_sub, rel_pose = seed_overlap_submap(
                frozen, cur_id, T_new, self.config.lidar_offset, self.slam_config, stamp=end_time,
            )
            rel_cov = self._relative_odom_cov(rel_pose, step.cov)
            self._prev_submap = frozen
            self.active_submap = next_sub
            self.active_anchor = T_new
            self._submaps[cur_id] = next_sub
            self._graph_estimates[cur_id] = T_new.copy()
            self._backend_sink(
                SubmapRolloverMsg(
                    frozen_submap=frozen,
                    prev_id=prev_id,
                    cur_id=cur_id,
                    rel_pose=rel_pose,
                    rel_cov=rel_cov,
                )
            )

    def on_scan(
        self,
        stamp: float,
        ranges,
        angle_min: float,
        angle_increment: float,
        time_increment: float,
    ) -> ScanUpdateResult | None:
        """Process one LiDAR scan: local EKF alignment, submap stamping, rollover, loop dispatch."""
        end_time = stamp - self.config.lidar_time_offset
        if not self.initialized:
            return self._initialize_from_first_scan(
                end_time, ranges, angle_min, angle_increment, time_increment,
            )

        k = self._ekf._step_nearest(end_time)
        if k is None:
            return None

        index, angles, r = beam_selection(ranges, angle_min, angle_increment, self.config.scan)
        beam_times = end_time - (len(ranges) - 1 - index) * time_increment
        points_com = self._ekf._deskewed_points(angles, r, beam_times, k)
        step = self._ekf.history[k]

        result_M = self._evaluate_against_active(step, points_com)
        if result_M.accepted:
            step.state, step.cov = result_M.state, result_M.cov
            self._ekf._repredict_after(k)
            self._ekf.rejected_in_a_row = 0
            self._recover_attempts = 0
            self._maybe_stamp_and_rollover(
                end_time, k, step, points_com, result_M,
                ranges, angle_min, angle_increment, time_increment,
            )
        else:
            self._ekf.rejected_in_a_row += 1

        self._ekf.last_scan = (step.t, result_M)
        self._ekf.last_points = points_com

        snapshot = None
        if end_time - self._last_snapshot_time >= self.slam_config.map_publish_period:
            self._last_snapshot_time = end_time
            snapshot = self.snapshot_active_submap()

        self._backend_sink(
            LoopCheckMsg(
                active_id=self.active_submap.submap_id,
                active_anchor=self.active_anchor.copy(),
                pose_M_com=step.state[:3].copy(),
                points_com=points_com,
                stamp=end_time,
                active_snapshot=snapshot,
            )
        )
        return result_M
