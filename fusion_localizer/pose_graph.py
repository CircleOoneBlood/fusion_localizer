"""GTSAM ISAM2 pose-graph backend and Levenberg-Marquardt batch polish.

This is the only module in fusion_localizer that imports `gtsam`. All public
interfaces accept and return plain NumPy arrays.
"""
from dataclasses import dataclass
import math

import gtsam
from gtsam.symbol_shorthand import X
import numpy as np

from .ekf import wrap_angle
from .se2 import pose_compose


@dataclass(frozen=True)
class PoseGraphConfig:
    """Parameters for GTSAM ISAM2 optimization and factor noise models."""
    relinearize_threshold: float = 0.05
    relinearize_skip: int = 1
    odom_xy_sigma_per_m: float = 0.03
    odom_theta_sigma_per_rad: float = 0.02
    min_odom_sigma_xy: float = 0.03
    min_odom_sigma_theta: float = 0.015
    loop_sigma_xy: float = 0.08
    loop_sigma_theta: float = 0.04
    loop_cauchy_scale: float = 3.0


def pose_to_gtsam(pose: np.ndarray) -> gtsam.Pose2:
    """Convert a length-3 NumPy pose [x, y, theta] to gtsam.Pose2."""
    p = np.asarray(pose, dtype=np.float64)
    return gtsam.Pose2(float(p[0]), float(p[1]), float(p[2]))


def gtsam_to_pose(pose: gtsam.Pose2) -> np.ndarray:
    """Convert gtsam.Pose2 to a wrapped length-3 NumPy pose [x, y, theta]."""
    return np.array([pose.x(), pose.y(), float(wrap_angle(pose.theta()))], dtype=np.float64)


class PoseGraphBackend:
    """Incremental SE(2) submap pose-graph optimizer backed by GTSAM ISAM2."""

    def __init__(self, config: PoseGraphConfig = PoseGraphConfig()):
        self.config = config
        params = gtsam.ISAM2Params()
        params.setRelinearizeThreshold(config.relinearize_threshold)
        params.relinearizeSkip = config.relinearize_skip
        self._isam = gtsam.ISAM2(params)
        self._full_graph = gtsam.NonlinearFactorGraph()
        self._pending_graph = gtsam.NonlinearFactorGraph()
        self._pending_values = gtsam.Values()
        self._pending_has_loop = False
        self._node_ids: list[int] = []
        self._estimates: dict[int, np.ndarray] = {}
        self._covariances: dict[int, np.ndarray] = {}
        self._odom_edges: list[tuple[int, int]] = []
        self._loop_edges: list[tuple[int, int]] = []

    @property
    def estimates(self) -> dict[int, np.ndarray]:
        return {k: v.copy() for k, v in self._estimates.items()}

    @property
    def covariances(self) -> dict[int, np.ndarray]:
        return {k: v.copy() for k, v in self._covariances.items()}

    @property
    def odom_edges(self) -> list[tuple[int, int]]:
        return list(self._odom_edges)

    @property
    def loop_edges(self) -> list[tuple[int, int]]:
        return list(self._loop_edges)

    def add_prior(self, submap_id: int, pose: np.ndarray,
                  sigmas: tuple[float, float, float] = (1e-3, 1e-3, 1e-3)) -> None:
        """Fix gauge with a tight prior factor on the anchor of `submap_id`."""
        key = X(submap_id)
        g_pose = pose_to_gtsam(pose)
        noise = gtsam.noiseModel.Diagonal.Sigmas(np.asarray(sigmas, dtype=np.float64))
        self._pending_graph.add(gtsam.PriorFactorPose2(key, g_pose, noise))
        self._pending_values.insert(key, g_pose)
        if submap_id not in self._node_ids:
            self._node_ids.append(submap_id)

    def _odom_noise_model(self, rel_pose: np.ndarray, rel_cov: np.ndarray | None):
        c = self.config
        if rel_cov is not None:
            cov = np.asarray(rel_cov, dtype=np.float64)
            cov = 0.5 * (cov + cov.T)
            eigvals, eigvecs = np.linalg.eigh(cov)
            cov = (eigvecs * np.maximum(eigvals, 1e-12)) @ eigvecs.T
            min_vars = np.square([c.min_odom_sigma_xy, c.min_odom_sigma_xy, c.min_odom_sigma_theta])
            diag_boost = np.maximum(0.0, min_vars - np.diag(cov))
            cov = cov + np.diag(diag_boost)
            cov = 0.5 * (cov + cov.T)
            return gtsam.noiseModel.Gaussian.Covariance(cov)

        dist = math.hypot(float(rel_pose[0]), float(rel_pose[1]))
        dth = abs(float(rel_pose[2]))
        sig_xy = max(c.min_odom_sigma_xy, c.odom_xy_sigma_per_m * dist)
        sig_th = max(c.min_odom_sigma_theta, c.odom_theta_sigma_per_rad * dth)
        return gtsam.noiseModel.Diagonal.Sigmas(np.array([sig_xy, sig_xy, sig_th], dtype=np.float64))

    def add_submap_node(self, prev_id: int, cur_id: int, rel_pose: np.ndarray,
                        rel_cov: np.ndarray | None = None) -> None:
        """Insert a new submap anchor `cur_id` constrained by relative odometry from `prev_id`."""
        if prev_id in self._estimates:
            prev_pose = self._estimates[prev_id]
        else:
            prev_pose = gtsam_to_pose(self._pending_values.atPose2(X(prev_id)))
        init_pose = pose_compose(prev_pose, rel_pose)
        key_prev, key_cur = X(prev_id), X(cur_id)
        self._pending_values.insert(key_cur, pose_to_gtsam(init_pose))
        noise = self._odom_noise_model(rel_pose, rel_cov)
        self._pending_graph.add(gtsam.BetweenFactorPose2(key_prev, key_cur, pose_to_gtsam(rel_pose), noise))
        if cur_id not in self._node_ids:
            self._node_ids.append(cur_id)
        self._odom_edges.append((prev_id, cur_id))

    def add_loop_closure_factor(
        self,
        old_id: int,
        cur_id: int,
        rel_pose: np.ndarray,
        sigmas: tuple[float, float, float] | None = None,
        cauchy_scale: float | None = None,
    ) -> None:
        """Add an outlier-resistant Cauchy-weighted loop closure between `old_id` and `cur_id`."""
        c = self.config
        sig = sigmas if sigmas is not None else (c.loop_sigma_xy, c.loop_sigma_xy, c.loop_sigma_theta)
        scale = c.loop_cauchy_scale if cauchy_scale is None else cauchy_scale
        base = gtsam.noiseModel.Diagonal.Sigmas(np.asarray(sig, dtype=np.float64))
        robust = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Cauchy.Create(scale), base)
        self._pending_graph.add(
            gtsam.BetweenFactorPose2(X(old_id), X(cur_id), pose_to_gtsam(rel_pose), robust)
        )
        self._pending_has_loop = True
        self._loop_edges.append((old_id, cur_id))

    def optimize(self) -> dict[int, np.ndarray]:
        """Update ISAM2 with pending factors/values and refresh estimates and marginals."""
        if self._pending_graph.size() == 0 and self._pending_values.size() == 0:
            return self.estimates

        self._full_graph.push_back(self._pending_graph)
        self._isam.update(self._pending_graph, self._pending_values)
        if self._pending_has_loop:
            self._isam.update()

        self._pending_graph = gtsam.NonlinearFactorGraph()
        self._pending_values = gtsam.Values()
        self._pending_has_loop = False

        result = self._isam.calculateEstimate()
        for k in self._node_ids:
            key = X(k)
            self._estimates[k] = gtsam_to_pose(result.atPose2(key))
            self._covariances[k] = np.asarray(self._isam.marginalCovariance(key), dtype=np.float64)
        return self.estimates

    def batch_polish(self) -> dict[int, np.ndarray]:
        """Run Levenberg-Marquardt batch optimization over the full accumulated graph."""
        if not self._estimates:
            return {}
        current = self._isam.calculateEstimate()
        lm = gtsam.LevenbergMarquardtOptimizer(self._full_graph, current)
        polished = lm.optimize()
        for k in self._node_ids:
            self._estimates[k] = gtsam_to_pose(polished.atPose2(X(k)))
        return self.estimates
