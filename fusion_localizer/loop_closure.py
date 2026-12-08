"""Loop-closure candidate selection, hierarchical scan-to-submap matching, and 2-hit gating."""
from dataclasses import dataclass
import math

import numpy as np

from .ekf import wrap_angle
from .scan_update import ScanUpdateConfig
from .se2 import pose_between, pose_compose, pose_inverse
from .search import SearchConfig, hierarchical_search
from .submap import LocalSubmap


@dataclass(frozen=True)
class LoopClosureConfig:
    """Parameters governing candidate gating, ambiguity rejection, and multi-hit confirmation."""
    enabled: bool = True
    min_submap_gap: int = 2
    max_search_distance: float = 10.0
    min_inlier_ratio: float = 0.65
    max_through_wall_ratio: float = 0.12
    max_ambiguity_ratio: float = 0.90
    confirm_count: int = 2
    confirm_dist_m: float = 0.4
    confirm_angle_rad: float = 0.2
    min_cov_xy: float = 1.0
    min_cov_theta: float = 0.35
    cooldown_seconds: float = 1.0


@dataclass(frozen=True)
class LoopClosureMatch:
    """Verified relative pose measurement T_{S_old, S_cur} between two submap anchors."""
    old_id: int
    cur_id: int
    rel_pose: np.ndarray
    inlier_ratio: float
    through_wall_ratio: float
    other_inlier_ratio: float


class LoopClosureDetector:
    """Matches current scan against frozen submaps with strict ambiguity and 2-hit gating."""

    def __init__(
        self,
        loop_cfg: LoopClosureConfig = LoopClosureConfig(),
        scan_cfg: ScanUpdateConfig = ScanUpdateConfig(),
        search_cfg: SearchConfig = SearchConfig(),
        lidar_offset: float = 0.10,
    ):
        self.loop_cfg = loop_cfg
        self.scan_cfg = scan_cfg
        self.search_cfg = search_cfg
        self.lidar_offset = float(lidar_offset)
        self._last_loop_time: dict[int, float] = {}
        self._pending_confirmations: dict[tuple[int, int], list[np.ndarray]] = {}

    def _search_cov3(
        self,
        active_id: int,
        old_id: int,
        graph_covariances: dict[int, np.ndarray],
    ) -> np.ndarray:
        cov_i = graph_covariances.get(active_id, np.zeros((3, 3), dtype=np.float64))
        cov_j = graph_covariances.get(old_id, np.zeros((3, 3), dtype=np.float64))
        cov3 = np.asarray(cov_i, dtype=np.float64) + np.asarray(cov_j, dtype=np.float64)
        cov3[0, 0] = max(cov3[0, 0], self.loop_cfg.min_cov_xy ** 2)
        cov3[1, 1] = max(cov3[1, 1], self.loop_cfg.min_cov_xy ** 2)
        cov3[2, 2] = max(cov3[2, 2], self.loop_cfg.min_cov_theta ** 2)
        return 0.5 * (cov3 + cov3.T)

    def _passes_gates(self, res) -> bool:
        lc = self.loop_cfg
        if res is None:
            return False
        if res.inlier_ratio < lc.min_inlier_ratio:
            return False
        if res.through_wall_ratio > lc.max_through_wall_ratio:
            return False
        if res.other_inlier_ratio >= lc.max_ambiguity_ratio * res.inlier_ratio:
            return False
        return True

    def _confirm(self, old_id: int, active_id: int, rel_pose: np.ndarray, now_t: float) -> bool:
        lc = self.loop_cfg
        key = (old_id, active_id)
        buf = self._pending_confirmations.get(key, [])
        if buf:
            prev = buf[-1]
            dist = math.hypot(float(rel_pose[0] - prev[0]), float(rel_pose[1] - prev[1]))
            dth = abs(float(wrap_angle(rel_pose[2] - prev[2])))
            if dist <= lc.confirm_dist_m and dth <= lc.confirm_angle_rad:
                buf.append(rel_pose)
            else:
                buf = [rel_pose]
        else:
            buf = [rel_pose]

        if len(buf) >= lc.confirm_count:
            self._pending_confirmations.pop(key, None)
            self._last_loop_time[old_id] = now_t
            return True
        self._pending_confirmations[key] = buf
        return False

    def detect(
        self,
        active_id: int,
        active_anchor: np.ndarray,
        pose_M_com: np.ndarray,
        points_com: np.ndarray,
        frozen_submaps: list[LocalSubmap],
        graph_estimates: dict[int, np.ndarray],
        graph_covariances: dict[int, np.ndarray],
        now_t: float,
    ) -> LoopClosureMatch | None:
        """Search eligible frozen submaps for a confirmed loop closure against `active_id`."""
        lc = self.loop_cfg
        if not lc.enabled or len(points_com) < 10:
            return None

        T_Si_com = pose_between(active_anchor, pose_M_com)
        best_match: LoopClosureMatch | None = None

        for submap in frozen_submaps:
            old_id = submap.submap_id
            if old_id > active_id - lc.min_submap_gap:
                continue
            if submap.distance_map is None:
                continue
            if now_t - self._last_loop_time.get(old_id, -1e9) < lc.cooldown_seconds:
                continue

            T_M_Sj = graph_estimates.get(old_id, submap.anchor_pose)
            if math.hypot(float(pose_M_com[0] - T_M_Sj[0]), float(pose_M_com[1] - T_M_Sj[1])) > lc.max_search_distance:
                continue

            center_Sj = pose_between(T_M_Sj, pose_M_com)
            cov3 = self._search_cov3(active_id, old_id, graph_covariances)
            res = hierarchical_search(
                center_Sj, cov3, points_com, submap.distance_map,
                self.scan_cfg, self.search_cfg, self.lidar_offset, global_mode=False,
            )
            if not self._passes_gates(res):
                continue

            rel_pose = pose_compose(res.pose, pose_inverse(T_Si_com))
            if self._confirm(old_id, active_id, rel_pose, now_t):
                cand = LoopClosureMatch(
                    old_id=old_id,
                    cur_id=active_id,
                    rel_pose=rel_pose,
                    inlier_ratio=res.inlier_ratio,
                    through_wall_ratio=res.through_wall_ratio,
                    other_inlier_ratio=res.other_inlier_ratio,
                )
                if best_match is None or cand.inlier_ratio > best_match.inlier_ratio:
                    best_match = cand

        return best_match
