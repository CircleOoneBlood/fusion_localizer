"""Rigid local log-odds submaps, ray-casting, and cropped DistanceMap updates."""
from dataclasses import dataclass, field
import math
from typing import Callable

import numpy as np

from .distance_map import DistanceMap, truncated_distance
from .ekf import wrap_angle
from .scan_update import to_map
from .se2 import pose_between, pose_compose, pose_inverse


@dataclass(frozen=True)
class SubmapConfig:
    """Parameters governing local submap grid sizing, log-odds updates, and rollover."""
    save_name: str = 'slam_map'
    resolution: float = 0.05
    submap_size_m: float = 36.0
    max_wall_distance: float = 0.5
    log_odds_hit: float = 0.85
    log_odds_miss: float = -0.40
    log_odds_min: float = -4.0
    log_odds_max: float = 4.0
    occupied_thresh_log: float = 0.62
    free_thresh_log: float = -1.41
    stamp_min_dist: float = 0.15
    stamp_min_angle: float = 0.14
    rollover_scans: int = 40
    rollover_distance: float = 6.0
    overlap_scans: int = 5
    map_beam_step: int = 2
    distance_rebuild_interval: float = 0.25
    map_publish_period: float = 1.0


@dataclass(frozen=True)
class StampedScan:
    """De-skewed scan stored in its submap's local frame for overlap & map export."""
    pose_S: np.ndarray
    points_com: np.ndarray
    max_range: float
    is_hit: np.ndarray | None = None
    is_overlap: bool = False


@dataclass
class LocalSubmap:
    """Rigid local occupancy submap anchored in map at `anchor_pose`."""
    submap_id: int
    anchor_pose: np.ndarray
    origin: np.ndarray
    resolution: float
    log_odds: np.ndarray
    observed_bbox: tuple[int, int, int, int] | None = None
    stamped_scans: list[StampedScan] = field(default_factory=list)
    distance_map: DistanceMap | None = None
    frozen: bool = False
    last_dm_rebuild_time: float = -1e9


@dataclass(frozen=True)
class RolloverContext:
    """Inputs passed to a pluggable submap rollover predicate."""
    submap: LocalSubmap
    pose_S: np.ndarray
    points_com: np.ndarray
    cov: np.ndarray
    inlier_ratio: float
    stamp: float
    config: SubmapConfig


RolloverPolicy = Callable[[RolloverContext], bool]


def default_rollover_policy(ctx: RolloverContext) -> bool:
    """Roll over when scan count or distance from the submap anchor reaches threshold."""
    dist = math.hypot(float(ctx.pose_S[0]), float(ctx.pose_S[1]))
    return (len(ctx.submap.stamped_scans) >= ctx.config.rollover_scans
            or dist >= ctx.config.rollover_distance)


def distance_rollover(max_dist: float) -> RolloverPolicy:
    """Create a rollover predicate triggered solely by distance from the submap anchor."""
    def _policy(ctx: RolloverContext) -> bool:
        return math.hypot(float(ctx.pose_S[0]), float(ctx.pose_S[1])) >= max_dist
    return _policy


def overlap_rollover(min_inlier_ratio: float, min_scans: int = 5) -> RolloverPolicy:
    """Create a rollover predicate triggered when active submap overlap drops below threshold."""
    def _policy(ctx: RolloverContext) -> bool:
        return (len(ctx.submap.stamped_scans) >= min_scans
                and ctx.inlier_ratio < min_inlier_ratio)
    return _policy


def exceeds_grid_radius(pose_S: np.ndarray, max_range: float, config: SubmapConfig) -> bool:
    """Hard safety limit preventing scans from clipping against the fixed submap grid boundary."""
    safe_radius = max(1.0, 0.5 * config.submap_size_m - max_range)
    return math.hypot(float(pose_S[0]), float(pose_S[1])) >= safe_radius


def create_submap(submap_id: int, anchor_pose: np.ndarray, config: SubmapConfig) -> LocalSubmap:
    """Allocate an empty zero-rotation log-odds submap centered at (0, 0) in S_k."""
    cells = int(round(config.submap_size_m / config.resolution))
    half_size = 0.5 * cells * config.resolution
    origin = np.array([-half_size, -half_size], dtype=np.float64)
    log_odds = np.zeros((cells, cells), dtype=np.float32)
    return LocalSubmap(
        submap_id=submap_id,
        anchor_pose=np.asarray(anchor_pose, dtype=np.float64).copy(),
        origin=origin,
        resolution=config.resolution,
        log_odds=log_odds,
    )


def select_mapping_beams(ranges, angle_min: float, angle_increment: float,
                         beam_step: int, min_range: float, max_range: float):
    """Select dense beams for mapping, keeping both wall hits and max-range free rays.

    Returns (index, angles, clamped_ranges, is_hit).
    """
    index = np.arange(0, len(ranges), max(1, int(beam_step)))
    r = np.asarray(ranges, dtype=np.float64)[index]
    is_hit_raw = np.isfinite(r) & (r > min_range) & (r < max_range - 0.05)
    is_free_max = (np.isinf(r) & (r > 0)) | (np.isfinite(r) & (r >= max_range - 0.05))
    keep = is_hit_raw | is_free_max
    index = index[keep]
    angles = angle_min + index * angle_increment
    clamped = np.minimum(r[keep], max_range)
    return index, angles, clamped, is_hit_raw[keep]


def _update_observed_bbox(submap: LocalSubmap, ri: np.ndarray, ci: np.ndarray) -> None:
    if len(ri) == 0:
        return
    r0, r1 = int(np.min(ri)), int(np.max(ri))
    c0, c1 = int(np.min(ci)), int(np.max(ci))
    if submap.observed_bbox is None:
        submap.observed_bbox = (r0, r1, c0, c1)
    else:
        pr0, pr1, pc0, pc1 = submap.observed_bbox
        submap.observed_bbox = (min(pr0, r0), max(pr1, r1), min(pc0, c0), max(pc1, c1))


def _ray_sample_indices(lx: float, ly: float, world: np.ndarray, r: np.ndarray,
                        is_hit: np.ndarray, origin: np.ndarray, res: float,
                        rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute unique in-bounds flat grid indices for interior free space and hit endpoints."""
    ux = (world[:, 0] - lx) / r
    uy = (world[:, 1] - ly) / r
    step = 0.5 * res
    s_vals = np.arange(0.0, float(np.max(r)) + 1e-9, step)
    free_limit = np.where(is_hit, r - 0.5 * res, r)
    active = s_vals[None, :] < free_limit[:, None]

    free_flat = np.empty(0, dtype=np.intp)
    if np.any(active):
        sx = (lx + ux[:, None] * s_vals[None, :])[active]
        sy = (ly + uy[:, None] * s_vals[None, :])[active]
        ci = np.floor((sx - origin[0]) / res).astype(np.intp)
        ri = np.floor((sy - origin[1]) / res).astype(np.intp)
        inb = (ci >= 0) & (ci < cols) & (ri >= 0) & (ri < rows)
        if np.any(inb):
            free_flat = np.unique(ri[inb] * cols + ci[inb])

    hit_flat = np.empty(0, dtype=np.intp)
    if np.any(is_hit):
        ci_h = np.floor((world[is_hit, 0] - origin[0]) / res).astype(np.intp)
        ri_h = np.floor((world[is_hit, 1] - origin[1]) / res).astype(np.intp)
        inb_h = (ci_h >= 0) & (ci_h < cols) & (ri_h >= 0) & (ri_h < rows)
        if np.any(inb_h):
            hit_flat = np.unique(ri_h[inb_h] * cols + ci_h[inb_h])

    if len(free_flat) and len(hit_flat):
        free_flat = np.setdiff1d(free_flat, hit_flat, assume_unique=True)
    return free_flat, hit_flat


def stamp_scan_into_grid(
    log_odds: np.ndarray,
    origin: np.ndarray,
    resolution: float,
    pose_S: np.ndarray,
    points_com: np.ndarray,
    max_range: float,
    lidar_offset: float,
    config: SubmapConfig,
    is_hit: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Ray-cast points_com from laser origin in frame S into a log-odds grid.

    Returns (touched_rows, touched_cols) for observed bounding-box tracking.
    """
    if len(points_com) == 0:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)

    lx = float(pose_S[0]) + lidar_offset * math.cos(float(pose_S[2]))
    ly = float(pose_S[1]) + lidar_offset * math.sin(float(pose_S[2]))
    world = to_map(pose_S, points_com)
    r = np.hypot(world[:, 0] - lx, world[:, 1] - ly)
    valid = r > 1e-6
    if not np.any(valid):
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)

    world = world[valid]
    r = r[valid]
    hit_mask = (r < (max_range - 0.05)) if is_hit is None else np.asarray(is_hit, dtype=bool)[valid]

    rows, cols = log_odds.shape
    free_flat, hit_flat = _ray_sample_indices(lx, ly, world, r, hit_mask, origin, resolution, rows, cols)
    grid_flat = log_odds.ravel()
    if len(free_flat):
        grid_flat[free_flat] -= abs(config.log_odds_miss)
    if len(hit_flat):
        grid_flat[hit_flat] += config.log_odds_hit

    touched = np.union1d(free_flat, hit_flat)
    if len(touched):
        grid_flat[touched] = np.clip(grid_flat[touched], config.log_odds_min, config.log_odds_max)
    return touched // cols, touched % cols


def stamp_scan(
    submap: LocalSubmap,
    pose_S: np.ndarray,
    points_com: np.ndarray,
    max_range: float,
    lidar_offset: float,
    config: SubmapConfig,
    is_hit: np.ndarray | None = None,
    record: bool = True,
    is_overlap: bool = False,
) -> None:
    """Stamp a scan into `submap`, updating observed_bbox and optionally appending StampedScan."""
    tri, tci = stamp_scan_into_grid(
        submap.log_odds, submap.origin, submap.resolution,
        pose_S, points_com, max_range, lidar_offset, config, is_hit=is_hit,
    )
    _update_observed_bbox(submap, tri, tci)
    if record and len(points_com):
        submap.stamped_scans.append(
            StampedScan(
                pose_S=np.asarray(pose_S, dtype=np.float64).copy(),
                points_com=np.asarray(points_com, dtype=np.float64).copy(),
                max_range=float(max_range),
                is_hit=None if is_hit is None else np.asarray(is_hit, dtype=bool).copy(),
                is_overlap=is_overlap,
            )
        )


def should_stamp_scan(submap: LocalSubmap, pose_S: np.ndarray, config: SubmapConfig) -> bool:
    """True when robot has moved/rotated enough since the last stamped scan in `submap`."""
    if not submap.stamped_scans:
        return True
    last = submap.stamped_scans[-1].pose_S
    dist = math.hypot(float(pose_S[0] - last[0]), float(pose_S[1] - last[1]))
    dth = abs(float(wrap_angle(pose_S[2] - last[2])))
    return dist >= config.stamp_min_dist or dth >= config.stamp_min_angle


def rebuild_distance_map(submap: LocalSubmap, config: SubmapConfig, stamp: float | None = None) -> DistanceMap | None:
    """Build or refresh a cropped DistanceMap around `submap.observed_bbox`.

    Does not build `.pyramid` eagerly so active submap updates stay fast.
    """
    if submap.observed_bbox is None:
        return None
    rows, cols = submap.log_odds.shape
    pad = int(math.ceil(config.max_wall_distance / submap.resolution)) + 2
    r_min, r_max, c_min, c_max = submap.observed_bbox
    r0 = max(0, r_min - pad)
    r1 = min(rows, r_max + pad + 1)
    c0 = max(0, c_min - pad)
    c1 = min(cols, c_max + pad + 1)

    crop = submap.log_odds[r0:r1, c0:c1]
    occupied = crop > config.occupied_thresh_log
    free = crop < config.free_thresh_log
    dist = truncated_distance(occupied, submap.resolution, config.max_wall_distance)
    crop_origin = submap.origin + np.array([c0 * submap.resolution, r0 * submap.resolution], dtype=np.float64)
    dm = DistanceMap(dist, submap.resolution, crop_origin, config.max_wall_distance)
    dm.free = free
    submap.distance_map = dm
    if stamp is not None:
        submap.last_dm_rebuild_time = float(stamp)
    return dm


def seed_overlap_submap(
    prev_submap: LocalSubmap,
    new_id: int,
    new_anchor: np.ndarray,
    lidar_offset: float,
    config: SubmapConfig,
    stamp: float = 0.0,
) -> tuple[LocalSubmap, np.ndarray]:
    """Create `S_{new_id}` at `new_anchor` and re-stamp the last `overlap_scans` from `prev_submap`."""
    rel_pose = pose_between(prev_submap.anchor_pose, new_anchor)
    inv_rel = pose_inverse(rel_pose)
    next_submap = create_submap(new_id, new_anchor, config)
    overlap = prev_submap.stamped_scans[-config.overlap_scans:] if config.overlap_scans > 0 else []
    for scan in overlap:
        pose_next = pose_compose(inv_rel, scan.pose_S)
        stamp_scan(
            next_submap, pose_next, scan.points_com,
            scan.max_range, lidar_offset, config,
            is_hit=scan.is_hit, record=True, is_overlap=True,
        )
    rebuild_distance_map(next_submap, config, stamp=stamp)
    return next_submap, rel_pose
