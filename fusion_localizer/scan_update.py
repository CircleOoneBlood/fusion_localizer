"""LiDAR measurement update: pull the predicted pose so the scan lies on the walls.

Each selected beam end point is moved into the map with the current pose estimate and
looked up in the distance map. Its distance to the nearest wall is the residual (zero
if the pose is right), and the distance gradient gives the Jacobian directly, so no
point-to-point association is needed.

The update is an iterated EKF, i.e. Gauss-Newton on
    (X - X0)^T P0^-1 (X - X0) + sum_i w_i r_i(X)^2 / sigma^2
with robust (Cauchy) weights w_i, so beams on unmapped obstacles or through phantom
walls get almost no say.
"""
from dataclasses import dataclass

import numpy as np

from .ekf import THETA, X, Y, wrap_angle


@dataclass(frozen=True)
class ScanUpdateConfig:
    beam_step: int = 5             # use every n-th beam
    min_range: float = 0.15        # [m]
    max_range: float = 10.0        # [m]
    sigma: float = 0.05            # per-beam range noise [m]
    effective_beams: float = 25.0  # beams are correlated: count at most this many as independent
    robust_scale: float = 0.10     # Cauchy kernel width [m]
    inlier_distance: float = 0.10  # beam counts as on a wall below this [m]
    min_inlier_ratio: float = 0.30 # below this the scan is not trusted
    max_iterations: int = 5
    converged_step: float = 1e-3   # stop iterating when the pose moves less [m or rad]


@dataclass
class ScanUpdateResult:
    state: np.ndarray
    cov: np.ndarray
    accepted: bool
    beams: int
    inlier_ratio: float
    median_residual: float
    iterations: int


def beam_selection(ranges, angle_min, angle_increment, config):
    """Indices, angles and ranges of the beams used in the update."""
    index = np.arange(0, len(ranges), config.beam_step)
    r = np.asarray(ranges, dtype=np.float64)[index]
    valid = np.isfinite(r) & (r > config.min_range) & (r < config.max_range)
    index = index[valid]
    return index, angle_min + index * angle_increment, r[valid]


def to_map(state, points):
    c, s = np.cos(state[THETA]), np.sin(state[THETA])
    return np.column_stack((c * points[:, 0] - s * points[:, 1] + state[X],
                            s * points[:, 0] + c * points[:, 1] + state[Y]))


def residuals(state, points, distance_map):
    """Wall distance of each point and its Jacobian with respect to the full state."""
    world = to_map(state, points)
    distance, gradient = distance_map.lookup(world)
    c, s = np.cos(state[THETA]), np.sin(state[THETA])
    d_dtheta = np.column_stack((-s * points[:, 0] - c * points[:, 1],
                                c * points[:, 0] - s * points[:, 1]))
    J = np.zeros((len(points), len(state)))
    J[:, X] = gradient[:, 0]
    J[:, Y] = gradient[:, 1]
    J[:, THETA] = np.sum(gradient * d_dtheta, axis=1)
    return distance, J


def state_difference(a, b):
    d = a - b
    d[THETA] = wrap_angle(d[THETA])
    return d


def search_nearby(center, points, distance_map, config, radius=1.0, xy_step=0.1,
                  angle_range=0.3, angle_step=0.05, prefer_center=False):
    """Pose near `center` that puts the most points on walls, and that share of points.

    Brute force over a grid of positions and headings for initialization or recovery.

    prefer_center: `center` is itself information (a pose set by hand). It counts as a
    Gaussian prior with a std of half the search range, in units of points: a pose at
    the edge of the range must put two more points on walls than one at the centre.
    Along a plain corridor every position fits equally well; this picks the nearest.
    """
    offsets = np.arange(-radius, radius + 1e-9, xy_step)
    dx, dy = np.meshgrid(offsets, offsets)
    away = 2.0 * (dx.ravel() ** 2 + dy.ravel() ** 2) / radius ** 2 if prefer_center and radius else 0.0
    best_score, best_count, best = -np.inf, 0, center
    for dth in np.arange(-angle_range, angle_range + 1e-9, angle_step):
        th = center[THETA] + dth
        c, s = np.cos(th), np.sin(th)
        rotated = np.column_stack((c * points[:, 0] - s * points[:, 1],
                                   s * points[:, 0] + c * points[:, 1]))
        # all positions at once: (positions, points, 2)
        world = (rotated[None, :, :] + center[None, None, :2]
                 + np.stack((dx.ravel(), dy.ravel()), axis=1)[:, None, :])
        distance = distance_map.lookup_distance(world.reshape(-1, 2))
        count = np.sum(distance.reshape(len(dx.ravel()), -1) < config.inlier_distance, axis=1)
        score = count - away - (2.0 * (dth / angle_range) ** 2 if prefer_center and angle_range else 0.0)
        i = int(np.argmax(score))
        if score[i] > best_score:
            best_score, best_count = score[i], count[i]
            best = center.copy()
            best[X] += dx.ravel()[i]
            best[Y] += dy.ravel()[i]
            best[THETA] = wrap_angle(th)
    return best, best_count / max(len(points), 1)


def search_from_hint(hint, points, distance_map, config, radius, angle_range, coarse_points=80):
    """Best-fitting pose around a rough pose set by hand, and its share of points on walls.

    A click is off by a few decimetres and many degrees, more than the gradient-based
    update can pull back: started from the click itself, the filter settled on a pose
    that fitted worse than one 0.5 m away. So the whole neighbourhood is searched on a
    coarse grid (0.1 m, 0.05 rad, a subset of the points), then around the best of it
    on a fine one (2.5 cm, 0.01 rad, all points).
    """
    subset = points[::max(1, len(points) // coarse_points)]
    coarse, _ = search_nearby(hint, subset, distance_map, config, radius=radius,
                              angle_range=angle_range, prefer_center=True)
    return search_nearby(coarse, points, distance_map, config, radius=min(0.1, radius),
                         xy_step=0.025, angle_range=min(0.05, angle_range), angle_step=0.01)


def search_global(points, distance_map, config, xy_step=0.2, angle_step=np.radians(5.0),
                  clearance=0.15, max_points=60, refine=8):
    """Where on the whole map does this scan fit? No prior needed (start-up).

    Coarse: every free position at least `clearance` from walls on an xy_step grid, every
    angle_step heading, scored by the share of (up to max_points) beams that land on a
    wall. Then the best `refine` candidates are refined with search_nearby.
    -> [(state, inlier ratio)] best first (state: x, y, heading).
    """
    if distance_map.free is None or len(points) < 10:
        return []
    res, (ox, oy) = distance_map.resolution, distance_map.origin
    dist = distance_map.distance
    k = max(int(round(xy_step / res)), 1)
    ok = distance_map.free & (dist >= clearance)
    r_i, c_i = np.nonzero(ok[::k, ::k])
    if not len(r_i):
        return []
    xy = np.column_stack((c_i * k + 0.5, r_i * k + 0.5)) * res + (ox, oy)
    pts = points[::max(1, len(points) // max_points)]
    rows, cols = dist.shape
    coarse = []
    for th in np.arange(-np.pi, np.pi, angle_step):
        c, s = np.cos(th), np.sin(th)
        rot = np.column_stack((c * pts[:, 0] - s * pts[:, 1], s * pts[:, 0] + c * pts[:, 1]))
        world = xy[:, None, :] + rot[None, :, :]
        ci = np.floor((world[..., 0] - ox) / res).astype(int)
        ri = np.floor((world[..., 1] - oy) / res).astype(int)
        inside = (ci >= 0) & (ri >= 0) & (ci < cols) & (ri < rows)
        d = np.where(inside, dist[np.clip(ri, 0, rows - 1), np.clip(ci, 0, cols - 1)], np.inf)
        score = np.sum(d < config.inlier_distance, axis=1)
        top = np.argpartition(-score, min(refine, len(score) - 1))[:refine]
        coarse += [(int(score[i]), xy[i, 0], xy[i, 1], th) for i in top]
    coarse.sort(key=lambda c: -c[0])
    picked = []                       # distinct candidates (0.5 m or 20 deg apart)
    for sc, x, y, th in coarse:
        if all(np.hypot(x - p[1], y - p[2]) > 0.5 or abs(wrap_angle(th - p[3])) > 0.35 for p in picked):
            picked.append((sc, x, y, th))
        if len(picked) >= refine:
            break
    out = []
    for _, x, y, th in picked:
        center = np.array([x, y, th])
        best, ratio = search_nearby(center, points, distance_map, config, radius=0.3, xy_step=0.05,
                                    angle_range=0.12, angle_step=0.02)
        out.append((best, ratio))
    out.sort(key=lambda o: -o[1])
    return out


def _solve_spd(lower, rhs):
    """Solve (lower @ lower.T) x = rhs for lower-triangular Cholesky factor."""
    return np.linalg.solve(lower.T, np.linalg.solve(lower, rhs))


def _whitened_system(state, points, distance_map, config, variance, L0, eye):
    """Evaluate residuals and build whitened Cholesky factor Lm, JL, weights w."""
    r, J = residuals(state, points, distance_map)
    w = 1.0 / (1.0 + (r / config.robust_scale) ** 2) / variance
    JL = J @ L0
    M = eye + JL.T @ (w[:, None] * JL)
    Lm = np.linalg.cholesky(0.5 * (M + M.T))
    return r, w, JL, Lm


def scan_update(prior, prior_cov, points, distance_map, config):
    """Iterated EKF update with LiDAR points (N, 2) given in the CoM reference frame."""
    if len(points) == 0:
        return ScanUpdateResult(prior, prior_cov, False, 0, 0.0, float('nan'), 0)
    variance = config.sigma ** 2 * max(1.0, len(points) / config.effective_beams)
    L0 = np.linalg.cholesky(0.5 * (prior_cov + prior_cov.T))
    eye = np.eye(len(prior))
    state = prior.copy()
    z = np.zeros(len(prior))
    for iteration in range(1, config.max_iterations + 1):
        r, w, JL, Lm = _whitened_system(state, points, distance_map, config, variance, L0, eye)
        dz = -_solve_spd(Lm, z + JL.T @ (w * r))
        step = L0 @ dz
        state = state + step
        state[THETA] = wrap_angle(state[THETA])
        z = np.linalg.solve(L0, state_difference(state, prior))
        if np.max(np.abs(step[:3])) < config.converged_step:
            break

    r, _, _, Lm = _whitened_system(state, points, distance_map, config, variance, L0, eye)
    cov = L0 @ _solve_spd(Lm, L0.T)
    inlier_ratio = float(np.mean(r < config.inlier_distance))
    accepted = inlier_ratio >= config.min_inlier_ratio
    return ScanUpdateResult(
        state if accepted else prior, 0.5 * (cov + cov.T) if accepted else prior_cov,
        accepted, len(points), inlier_ratio, float(np.median(r)), iteration)
