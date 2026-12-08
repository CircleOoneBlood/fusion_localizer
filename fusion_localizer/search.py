"""Hierarchical SE(2) relocalization search over a multi-resolution distance pyramid.

Implements vectorized level-by-level max-pooled pruning (Option 3) with optional
MAP Mahalanobis ellipsoid gating/prior and free-space ray-consistency checks (Option 4),
followed by continuous IEKF Gauss-Newton polishing of top distinct modes.
"""
from dataclasses import dataclass
import math

import numpy as np

from .ekf import THETA, X, Y, wrap_angle
from .scan_update import ScanUpdateConfig, residuals, scan_update


@dataclass(frozen=True)
class SearchConfig:
    """Configuration for hierarchical relocalization search and Option 4 ablation."""
    use_map_prior: bool = True            # Option 4: Mahalanobis ellipsoid gating + prior log-prob
    use_ray_consistency: bool = True      # Option 4: penalize beams crossing mapped walls
    min_radius: float = 1.5               # minimum local search radius [m]
    max_radius: float = 4.5               # maximum local search radius [m]
    min_angle: float = 0.6                # minimum local heading half-range [rad]
    sigma_scale: float = 3.0              # radius multiplier when Option 4 prior is off
    chi2_gate: float = 16.27              # chi-square(df=3, p=0.999) ellipsoid gate
    prior_weight: float = 0.05            # gentle MAP tie-breaker weight (avoids overpowering beams)
    ray_fractions: tuple = (0.35, 0.58, 0.78)
    ray_min_range: float = 0.6            # ignore beams shorter than this for ray checks [m]
    ray_clear_margin: float = 0.25        # stop interior ray check this far before hit [m]
    ray_penalty: float = 6.0              # log-likelihood penalty per through-wall beam
    keep_per_level: int = 160             # base max coarse cells carried into finer levels
    global_keep_l4: int = 600             # extra coarse budget on L4/L3 to avoid tie truncation
    global_keep_l3: int = 300
    top_k_modes: int = 6                  # distinct modes polished continuously with IEKF
    max_coarse_points: int = 64           # subsampled beams at fine/medium levels
    coarse_l4_points: int = 32            # subsampled beams at coarsest pyramid levels (>= 3)


@dataclass(frozen=True)
class SearchResult:
    pose: np.ndarray                      # best (x, y, theta)
    inlier_ratio: float
    through_wall_ratio: float
    other_inlier_ratio: float             # best distinct alternative pose's inlier ratio
    candidates: list                      # [(pose, inlier_ratio, through_wall_ratio, score)]


def _subsampled_points(points, max_points):
    if len(points) <= max_points:
        return points
    return points[::max(1, len(points) // max_points)]


def _coarse_free_mask(distance_map, level):
    """True at coarse cells containing at least one valid free cell."""
    res_fine = distance_map.resolution
    res_c = distance_map.pyramid.resolutions[level]
    stride = max(1, int(round(res_c / res_fine)))
    if distance_map.free is not None:
        ok = distance_map.free & (distance_map.distance >= 0.15)
    else:
        ok = distance_map.distance >= 0.15
    rows, cols = ok.shape
    pr = (-rows) % stride
    pc = (-cols) % stride
    if pr or pc:
        ok = np.pad(ok, ((0, pr), (0, pc)), constant_values=False)
    h, w = ok.shape
    return ok.reshape(h // stride, stride, w // stride, stride).any(axis=(1, 3))


def _search_bounds(cov3, search_cfg):
    if cov3 is None:
        return search_cfg.max_radius, math.pi
    if search_cfg.use_map_prior:
        scales = np.sqrt(np.maximum(np.diag(cov3), 0.0)) * math.sqrt(search_cfg.chi2_gate)
        rx = float(np.clip(max(scales[0], scales[1]), search_cfg.min_radius, search_cfg.max_radius))
        rth = float(np.clip(scales[2], search_cfg.min_angle, math.pi))
        return rx, rth
    eig_xy = np.linalg.eigvalsh(cov3[:2, :2]).max()
    radius = float(np.clip(search_cfg.sigma_scale * math.sqrt(max(eig_xy, 0.0)),
                           search_cfg.min_radius, search_cfg.max_radius))
    rth = float(np.clip(search_cfg.sigma_scale * math.sqrt(max(cov3[2, 2], 0.0)),
                        search_cfg.min_angle, math.pi))
    return radius, rth


def _inflated_inv_cov(cov3, half_w, half_dth):
    inflated = cov3.copy()
    inflated[0, 0] += half_w ** 2
    inflated[1, 1] += half_w ** 2
    inflated[2, 2] += half_dth ** 2
    return np.linalg.inv(0.5 * (inflated + inflated.T))


def _ellipsoid_mask(poses, center, inv_cov, gate):
    diff = poses - center[None, :]
    diff[:, 2] = wrap_angle(diff[:, 2])
    maha = np.einsum('ni,ij,nj->n', diff, inv_cov, diff)
    return maha <= gate, maha


def _initial_candidates(center, cov3, distance_map, level, dth, search_cfg, global_mode):
    pyramid = distance_map.pyramid
    w = pyramid.resolutions[level]
    free_mask = _coarse_free_mask(distance_map, level)
    ox, oy = pyramid.origin

    if global_mode:
        ri, ci = np.nonzero(free_mask)
        if not len(ri):
            return np.zeros((0, 3))
        xy = np.column_stack(((ci + 0.5) * w + ox, (ri + 0.5) * w + oy))
        angles = np.arange(-math.pi + 0.5 * dth, math.pi, dth)
        poses = np.empty((len(xy) * len(angles), 3), dtype=np.float64)
        poses[:, :2] = np.repeat(xy, len(angles), axis=0)
        poses[:, 2] = np.tile(angles, len(xy))
        return poses

    radius, angle_range = _search_bounds(cov3, search_cfg)
    c_min = max(0, int(math.floor((center[0] - radius - ox) / w)))
    c_max = min(free_mask.shape[1] - 1, int(math.floor((center[0] + radius - ox) / w)))
    r_min = max(0, int(math.floor((center[1] - radius - oy) / w)))
    r_max = min(free_mask.shape[0] - 1, int(math.floor((center[1] + radius - oy) / w)))
    if c_max < c_min or r_max < r_min:
        return np.zeros((0, 3))

    sub = free_mask[r_min:r_max + 1, c_min:c_max + 1]
    ri, ci = np.nonzero(sub)
    if not len(ri):
        return np.zeros((0, 3))
    xy = np.column_stack((((ci + c_min) + 0.5) * w + ox, ((ri + r_min) + 0.5) * w + oy))
    angles = (center[2] + np.arange(-angle_range, angle_range + 1e-9, dth)) if angle_range < math.pi - 1e-3 else np.arange(-math.pi + 0.5 * dth, math.pi, dth)
    angles = wrap_angle(angles)

    poses = np.empty((len(xy) * len(angles), 3), dtype=np.float64)
    poses[:, :2] = np.repeat(xy, len(angles), axis=0)
    poses[:, 2] = np.tile(angles, len(xy))

    if search_cfg.use_map_prior and cov3 is not None:
        inv_cov = _inflated_inv_cov(cov3, 0.5 * w, 0.5 * dth)
        inside, _ = _ellipsoid_mask(poses, center, inv_cov, search_cfg.chi2_gate)
        poses = poses[inside]
    return poses


def _interior_sample_points(points, lidar_offset, search_cfg):
    """Interior points along beams longer than ray_min_range, in CoM frame."""
    dx = points[:, 0] - lidar_offset
    dy = points[:, 1]
    ranges = np.hypot(dx, dy)
    keep = ranges > search_cfg.ray_min_range
    if not np.any(keep):
        return np.zeros((0, 2))
    dx, dy, r = dx[keep], dy[keep], ranges[keep]
    max_frac = np.clip((r - search_cfg.ray_clear_margin) / r, 0.0, 0.9)
    samples = []
    for frac in search_cfg.ray_fractions:
        f = np.minimum(frac, max_frac)
        valid = f > 0.15
        if np.any(valid):
            samples.append(np.column_stack((lidar_offset + f[valid] * dx[valid],
                                            f[valid] * dy[valid])))
    return np.vstack(samples) if samples else np.zeros((0, 2))


def _score_batch(poses, pts, interior_pts, pyramid, level, center, inv_cov,
                 scan_cfg, search_cfg, global_mode):
    c = np.cos(poses[:, 2])[:, None]
    s = np.sin(poses[:, 2])[:, None]
    wx = c * pts[None, :, 0] - s * pts[None, :, 1] + poses[:, 0:1]
    wy = s * pts[None, :, 0] + c * pts[None, :, 1] + poses[:, 1:2]
    world = np.stack((wx, wy), axis=-1).reshape(-1, 2)
    d = pyramid.lookup_min_distance(level, world).reshape(len(poses), len(pts))

    scale = scan_cfg.robust_scale
    variance = scan_cfg.sigma ** 2 * max(1.0, len(pts) / scan_cfg.effective_beams)
    weight = 0.5 * (scale ** 2) / variance
    max_term = math.log(1.0 + (pyramid.max_distance / scale) ** 2)
    wall_ll = weight * np.sum(max_term - np.log1p((d / scale) ** 2), axis=1)
    score = wall_ll

    if search_cfg.use_ray_consistency and len(interior_pts) and np.any(pyramid.solids[level]):
        ix = c * interior_pts[None, :, 0] - s * interior_pts[None, :, 1] + poses[:, 0:1]
        iy = s * interior_pts[None, :, 0] + c * interior_pts[None, :, 1] + poses[:, 1:2]
        iworld = np.stack((ix, iy), axis=-1).reshape(-1, 2)
        hits = pyramid.lookup_solid(level, iworld).reshape(len(poses), len(interior_pts))
        # Normalize per beam rather than per sample point.
        ray_hits = np.sum(hits, axis=1) / max(1, len(search_cfg.ray_fractions))
        score = score - search_cfg.ray_penalty * ray_hits

    if search_cfg.use_map_prior and not global_mode and inv_cov is not None:
        _, maha = _ellipsoid_mask(poses, center, inv_cov, search_cfg.chi2_gate)
        score = score - 0.5 * search_cfg.prior_weight * maha
    if level >= 2:
        # Break exact upper-bound ties using un-dilated fine wall proximity at cell center.
        tie_pts = pts[::2]
        wx_t = c * tie_pts[None, :, 0] - s * tie_pts[None, :, 1] + poses[:, 0:1]
        wy_t = s * tie_pts[None, :, 0] + c * tie_pts[None, :, 1] + poses[:, 1:2]
        d0 = pyramid.lookup_min_distance(0, np.stack((wx_t, wy_t), axis=-1).reshape(-1, 2))
        d0 = d0.reshape(len(poses), len(tie_pts))
        score = score + 1e-2 * np.mean(np.exp(-0.5 * (d0 / 0.25) ** 2), axis=1)
    return score


def _score_candidates(poses, pts, interior_pts, pyramid, level, center, inv_cov,
                      scan_cfg, search_cfg, global_mode, chunk=2048):
    if not len(poses):
        return np.zeros(0, dtype=np.float64)
    scores = np.empty(len(poses), dtype=np.float64)
    for start in range(0, len(poses), chunk):
        end = min(len(poses), start + chunk)
        scores[start:end] = _score_batch(
            poses[start:end], pts, interior_pts, pyramid, level,
            center, inv_cov, scan_cfg, search_cfg, global_mode)
    return scores


def _subdivide_cells(poses, child_w, child_dth):
    half_xy = 0.5 * child_w
    half_th = 0.5 * child_dth
    offsets = np.array([
        (dx, dy, dt)
        for dx in (-half_xy, half_xy)
        for dy in (-half_xy, half_xy)
        for dt in (-half_th, half_th)
    ], dtype=np.float64)
    children = poses[:, None, :] + offsets[None, :, :]
    flat = children.reshape(-1, 3)
    flat[:, 2] = wrap_angle(flat[:, 2])
    return flat


def _cluster_modes(poses, scores, max_modes, min_xy=0.45, min_th=0.30):
    order = np.argsort(-scores)
    picked = []
    for idx in order:
        cand = poses[idx]
        if all(np.hypot(cand[0] - p[0], cand[1] - p[1]) > min_xy
               or abs(wrap_angle(cand[2] - p[2])) > min_th for p in picked):
            picked.append(cand)
        if len(picked) >= max_modes:
            break
    return picked


def ray_through_wall_ratio(pose, points, distance_map, lidar_offset=0.10,
                           min_range=0.6, clear_margin=0.25):
    """Exact fine-grid check: fraction of long beams whose interior crosses an occupied wall."""
    dx = points[:, 0] - lidar_offset
    dy = points[:, 1]
    ranges = np.hypot(dx, dy)
    keep = ranges > min_range
    if not np.any(keep):
        return 0.0
    dx, dy, ranges = dx[keep], dy[keep], ranges[keep]
    ux, uy = dx / ranges, dy / ranges
    max_s = np.maximum(0.0, ranges - clear_margin)
    step = distance_map.resolution
    n_steps = int(math.ceil(float(np.max(max_s)) / step))
    if n_steps <= 0:
        return 0.0
    s_grid = np.arange(0.25, 0.25 + n_steps * step, step)
    s_grid = s_grid[s_grid < float(np.max(max_s))]
    if not len(s_grid):
        return 0.0
    active = s_grid[None, :] <= max_s[:, None]
    lx_local = lidar_offset + ux[:, None] * s_grid[None, :]
    ly_local = uy[:, None] * s_grid[None, :]
    c, s = math.cos(pose[2]), math.sin(pose[2])
    wx = c * lx_local - s * ly_local + pose[0]
    wy = s * lx_local + c * ly_local + pose[1]
    occ = distance_map.pyramid.lookup_solid(0, np.column_stack((wx.ravel(), wy.ravel())))
    occ = occ.reshape(len(dx), len(s_grid)) & active
    return float(np.mean(np.any(occ, axis=1)))


def _polish_candidate(pose, points, distance_map, scan_cfg, search_cfg,
                      center, cov3, global_mode, lidar_offset):
    polish_cov = np.diag([0.25 ** 2, 0.25 ** 2, 0.15 ** 2])
    prior = np.zeros(5, dtype=np.float64)
    prior[:3] = pose
    prior[4] = 1.0
    p_cov = np.eye(5, dtype=np.float64) * 0.01
    p_cov[:3, :3] = polish_cov
    res = scan_update(prior, p_cov, points, distance_map, scan_cfg)
    refined = res.state[:3].copy()

    # Evaluate exact residuals on all beams at the polished pose.
    r_full, _ = residuals(res.state, points, distance_map)
    inlier_ratio = float(np.mean(r_full < scan_cfg.inlier_distance))
    tw_ratio = (ray_through_wall_ratio(refined, points, distance_map, lidar_offset,
                                       search_cfg.ray_min_range, search_cfg.ray_clear_margin)
                if search_cfg.use_ray_consistency else 0.0)

    c_scale = scan_cfg.robust_scale
    variance = scan_cfg.sigma ** 2 * max(1.0, len(points) / scan_cfg.effective_beams)
    weight = 0.5 * (c_scale ** 2) / variance
    max_term = math.log(1.0 + (distance_map.max_distance / c_scale) ** 2)
    score = weight * float(np.sum(max_term - np.log1p((r_full / c_scale) ** 2)))
    if search_cfg.use_ray_consistency:
        n_long = max(1, int(np.sum(np.hypot(points[:, 0] - lidar_offset, points[:, 1]) > search_cfg.ray_min_range)))
        score -= search_cfg.ray_penalty * tw_ratio * n_long
    if search_cfg.use_map_prior and not global_mode and cov3 is not None and center is not None:
        diff = refined - center
        diff[2] = wrap_angle(diff[2])
        inv_cov = np.linalg.inv(0.5 * (cov3 + cov3.T))
        score -= 0.5 * search_cfg.prior_weight * float(diff @ inv_cov @ diff)
    elif global_mode and center is not None:
        # Gentle proximity tie-breaker when multiple global poses fit almost identically.
        diff = refined - center
        score -= 1e-3 * float(diff[0] ** 2 + diff[1] ** 2 + 4.0 * wrap_angle(diff[2]) ** 2)
    return refined, inlier_ratio, tw_ratio, score


def hierarchical_search(center, cov3, points, distance_map, scan_cfg=ScanUpdateConfig(),
                        search_cfg=SearchConfig(), lidar_offset=0.10, global_mode=False):
    """Find best SE(2) pose and distinct alternatives via coarse-to-fine max-pooled pruning."""
    if len(points) < 10:
        return None
    pyramid = distance_map.pyramid
    radius, _ = _search_bounds(cov3, search_cfg)
    max_level = len(pyramid.resolutions) - 1
    start_level = min(max_level, 4 if (global_mode or radius >= 2.0) else 3)
    w0 = pyramid.resolutions[start_level]
    dth = 0.1 * w0

    pts_l4 = _subsampled_points(points, search_cfg.coarse_l4_points)
    pts_coarse = _subsampled_points(points, search_cfg.max_coarse_points)
    interior_l4 = (_interior_sample_points(pts_l4, lidar_offset, search_cfg)
                   if search_cfg.use_ray_consistency else np.zeros((0, 2)))
    interior_coarse = (_interior_sample_points(pts_coarse, lidar_offset, search_cfg)
                       if search_cfg.use_ray_consistency else np.zeros((0, 2)))

    poses = _initial_candidates(center, cov3, distance_map, start_level, dth, search_cfg, global_mode)
    if not len(poses):
        return None

    for level in range(start_level, 0, -1):
        w = pyramid.resolutions[level]
        inv_cov = (_inflated_inv_cov(cov3, 0.5 * w, 0.5 * dth)
                   if (search_cfg.use_map_prior and not global_mode and cov3 is not None) else None)
        use_pts = pts_l4 if level >= 3 else pts_coarse
        use_int = interior_l4 if level >= 3 else interior_coarse
        scores = _score_candidates(
            poses, use_pts, use_int, pyramid, level,
            center, inv_cov, scan_cfg, search_cfg, global_mode)
        budget = search_cfg.keep_per_level
        if level >= 4:
            budget = max(budget, search_cfg.global_keep_l4 if global_mode else 240)
        elif level == 3:
            budget = max(budget, search_cfg.global_keep_l3 if global_mode else 200)
        k = min(budget, len(scores))
        top_idx = np.argpartition(-scores, k - 1)[:k]
        surviving = poses[top_idx]

        child_w = pyramid.resolutions[level - 1]
        dth *= 0.5
        poses = _subdivide_cells(surviving, child_w, dth)
        if search_cfg.use_map_prior and not global_mode and cov3 is not None:
            child_inv = _inflated_inv_cov(cov3, 0.5 * child_w, 0.5 * dth)
            inside, _ = _ellipsoid_mask(poses, center, child_inv, search_cfg.chi2_gate)
            if np.any(inside):
                poses = poses[inside]

    inv_cov0 = (_inflated_inv_cov(cov3, 0.5 * pyramid.resolutions[0], 0.5 * dth)
                if (search_cfg.use_map_prior and not global_mode and cov3 is not None) else None)
    fine_scores = _score_candidates(
        poses, pts_coarse, interior_coarse, pyramid, 0,
        center, inv_cov0, scan_cfg, search_cfg, global_mode)
    modes = _cluster_modes(poses, fine_scores, search_cfg.top_k_modes)
    if not modes:
        return None

    polished = [_polish_candidate(m, points, distance_map, scan_cfg, search_cfg,
                                  center, cov3, global_mode, lidar_offset)
                for m in modes]
    polished.sort(key=lambda item: -item[3])
    best_pose, best_inlier, best_tw, _ = polished[0]
    other = max((item[1] for item in polished[1:]
                 if np.hypot(*(item[0][:2] - best_pose[:2])) > 0.8
                 or abs(wrap_angle(item[0][2] - best_pose[2])) > 0.4),
                default=0.0)
    return SearchResult(best_pose, best_inlier, best_tw, other, polished)
