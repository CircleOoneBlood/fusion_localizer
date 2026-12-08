# EKF-Submap + GTSAM Pose-Graph SLAM — Architecture & Implementation Plan

## 1. Overview & Design Goals

This document specifies the architecture for upgrading `fusion_localizer` from static-map localization into a full **2D LiDAR-Inertial-Wheel SLAM system** (`ekf_submap_slam`) that builds Nav2-compatible maps (`.pgm` + `.yaml`) while preserving the existing 50 Hz pose/twist interface for downstream controllers and Foxglove.

### Core Architectural Decision
Keep `fusion_localizer`'s **5/7-state Iterated EKF** as the high-rate **local odometry and scan-to-submap frontend**, and introduce **GTSAM (`ISAM2`)** as the **global pose-graph backend** operating over rigid local submaps:

1. **Frontend (50 Hz predict / 15 Hz IEKF scan update):** Integrates `/sensors/imu/raw` + `/odom`, de-skews 50 ms `/scan` sweeps, estimates `gyro_bias`, `speed_scale` (and optionally `vy`, `ay_bias`), and matches scans against the **active local submap's** `DistanceMap`.
2. **Submap Builder:** Stamps accepted, sufficiently displaced scans via log-odds ray-casting into a rigid local submap grid anchored at a GTSAM `Pose2` keyframe `X(k)`. Freezes submaps periodically and seeds the next submap with overlap.
3. **Loop-Closure Detector:** Reuses `search.hierarchical_search` (`DistancePyramid` + `ray_through_wall_ratio`) against frozen submaps within GTSAM's marginal uncertainty radius, with strict multi-frame & ambiguity gating to reject false matches in symmetric corridors (`houston1`, `agh_hallway`).
4. **Backend (`gtsam.ISAM2`):** Maintains the `SE(2)` pose graph of submap anchors (`PriorFactorPose2` + consecutive odometry `BetweenFactorPose2` + Cauchy-robust loop-closure `BetweenFactorPose2`), propagates loop corrections back into the EKF state history, and renders `/map` (`nav_msgs/OccupancyGrid`) + `.pgm`/`.yaml` exports.

### Design Constraints (from `AGENTS.md`)
- **Host vs. Compute separation:** All submap math, ray-casting, GTSAM graph calls, and EKF logic live in ROS-free Python modules; `node.py` handles only ROS 2 I/O, timers, TF, and threading.
- **One abstraction level per function:** Top-level orchestrators (`SlamLocalizer.on_scan`, `LoopClosureWorker.step`) read as sequences of domain steps; low-level grid indexing and matrix transforms stay inside helpers.
- **Configuration:** All tunable car and SLAM parameters live in `config/localizer.yaml` (or `config/slam.yaml`) with matching ROS parameter declarations.

---

## 2. GTSAM vs. `fusion_localizer` Responsibility Matrix

| Capability | Provided By | Exact Symbols / Functions Used | Rate / Trigger |
|---|---|---|---|
| **50 Hz dead reckoning & bias/scale/`vy` tracking** | `fusion_localizer` (`ekf.py`, `localizer.py`) | `predict()`, `Localizer.on_gyro()`, `Localizer.on_wheel()` | 50 Hz (IMU / wheel samples) |
| **50 ms LiDAR sweep de-skewing** | `fusion_localizer` (`localizer.py`) | `Localizer._deskewed_points()`, `beam_selection()` | ~15 Hz (`/scan`) |
| **Local scan-to-submap IEKF alignment** | `fusion_localizer` (`scan_update.py`) | `scan_update()`, `DistanceMap.lookup()` (on active submap) | ~15 Hz (`/scan`) |
| **Submap local grid & distance transform** | New `submap.py` + `distance_map.py` | `truncated_distance()`, `DistanceMap`, `DistancePyramid` | On stamped keyscans (~2–5 Hz) |
| **Map origin / gauge fixing** | **GTSAM** | `gtsam.PriorFactorPose2(X(0), Pose2(0,0,0), noise)` | Once at initialization |
| **Submap anchor trajectory (`SE(2)`)** | **GTSAM** | `gtsam.symbol_shorthand.X`, `gtsam.Pose2`, `gtsam.Values` | On each submap rollover |
| **Relative odometry constraints** | **GTSAM** | `gtsam.BetweenFactorPose2`, `gtsam.noiseModel.Gaussian.Covariance` | On each submap rollover |
| **Loop-closure candidate search** | `fusion_localizer` (`search.py`) + **GTSAM** | `hierarchical_search()`, `ray_through_wall_ratio()`, `isam.marginalCovariance(X(i))` | Background (~1–2 Hz) |
| **Outlier-resistant loop-closure factor** | **GTSAM** | `gtsam.BetweenFactorPose2`, `gtsam.noiseModel.Robust.Create(Cauchy, base)` | On verified loop closure |
| **Incremental Bayes-Tree solve** | **GTSAM** | `gtsam.ISAM2.update()`, `isam.calculateEstimate()` | On rollover & loop closure |
| **Offline / save-time batch polish** | **GTSAM** | `gtsam.LevenbergMarquardtOptimizer.optimize()` | On map export (`save_map`) |
| **50 Hz `/fusion/pose/odom` & `map -> odom` TF** | `fusion_localizer` (`node.py`) | `publish_pose()`, `publish_map_to_odom()` | 50 Hz / 20 Hz |
| **Live `/map` & `.pgm`/`.yaml` export** | New `map_export.py` + `node.py` | Inverse-warp `/map` + ray-cast `.pgm`/`.yaml` writer | 0.5–1 Hz / on save service |

---

## 3. Coordinate Frames & Rigid Submap Algebra

### 3.1 Frame Definitions
- **`M` (`map`):** Global SLAM frame. Fixed by `PriorFactorPose2` on submap 0 at `(0, 0, 0)`.
- **`S_k` (Submap `k` local frame):** Rigid local frame anchored in `map` at `T_{M, S_k} = X(k) \in SE(2)`.
  - Inside `S_k`, the occupancy grid has an **unrotated** origin `origin_k = [-half_size, -half_size]` so it satisfies `DistanceMap`'s zero-rotation requirement (`origin[2] == 0` in `distance_map.py`).
  - **Why local frames matter:** When GTSAM adjusts `X(k)` during a loop closure, every cell and `DistanceMap` inside `S_k` moves rigidly with `X(k)`—no re-raycasting of frozen submaps is ever needed during optimization.
- **`com` (`child_frame_id`):** Vehicle Center of Mass (`0.17` m ahead of `base_link`). EKF `Localizer.state[:3]` stays in **`map`** (`T_{M, com}`) so 50 Hz output, `history`, and `map -> odom` TF remain continuous across submap transitions.
- **`laser` (`laser_frame`):** `lidar_offset` (`0.10` m) ahead of `com` along vehicle `+x`.
  - **Ray-casting origin rule:** Given `com` pose `(x, y, theta)` in `S_k`, the ray origin is `laser`:
    `(lx, ly) = (x + lidar_offset * cos(theta), y + lidar_offset * sin(theta))`, while the ray endpoints are `to_map((x, y, theta), points_com)`.

### 3.2 `SE(2)` Helper Primitives (`se2.py`)
Define small, pure helpers (usable across EKF frame conversions and GTSAM interop):
- `pose_to_gtsam(p) -> gtsam.Pose2`: converts length-3 array `(x, y, theta)` to `gtsam.Pose2`.
- `gtsam_to_pose(g) -> np.ndarray`: returns `np.array([g.x(), g.y(), wrap_angle(g.theta())], dtype=np.float64)`.
- `pose_compose(a, b) -> np.ndarray`: $T_a \cdot T_b$.
- `pose_inverse(a) -> np.ndarray`: $T_a^{-1}$.
- `pose_between(a, b) -> np.ndarray`: $T_a^{-1} \cdot T_b$.
- `transform_pose_and_cov(T_ab, pose_b, cov_b) -> (pose_a, cov_a)`:
  - `pose_a = pose_compose(T_ab, pose_b)`
  - Rotate the `xy` covariance block by $R(\theta_{ab})$:
    Let $J_{3\times 3} = \text{block\_diag}(R(\theta_{ab}), 1)$ (extended with $I$ for `[BIAS, SCALE, VY, AY_BIAS]` if full state). Then `cov_a = J @ cov_b @ J.T`, symmetrized `0.5 * (cov_a + cov_a.T)`.

### 3.3 Evaluating `scan_update()` in Submap Frame `S_k`
Because `Localizer.state` is in `map` (`T_{M, com}`) while the active submap `S_k.distance_map` is in `S_k`:
1. Transform prior into `S_k`:
   `T_S_M = pose_inverse(T_M_Sk)`
   `prior_S[:3], cov_S = transform_pose_and_cov(T_S_M, step.state, step.cov)` (preserving `step.state[3:]` unchanged).
2. Run existing `scan_update(prior_S, cov_S, points_com, S_k.distance_map, config.scan)` unchanged.
3. Map result back to `map`:
   `state_M[:3], cov_M = transform_pose_and_cov(T_M_Sk, res.state, res.cov)` (preserving `res.state[3:]`).

### 3.4 Applying GTSAM Loop-Closure Delta to `Localizer`
When `ISAM2` updates the active submap anchor from `T_M_Sk_old` to `T_M_Sk_new`:
1. Compute map-frame correction $\Delta T = T_{M, S_k}^{\text{new}} \cdot (T_{M, S_k}^{\text{old}})^{-1}$.
2. Update `active_anchor = T_M_Sk_new`.
3. For **every** `step` in `localizer.history` (under the state lock):
   `step.state[:3], step.cov = transform_pose_and_cov(delta_T, step.state, step.cov)`.
4. Non-pose EKF states (`BIAS`, `SCALE`, `VY`, `AY_BIAS`) and their cross-correlations remain intact (with `cov` rotated consistently via `J`).

---

## 4. Module-by-Module Specification

### Proposed File Layout (inside `fusion_localizer/` or new package)
```text
fusion_localizer/
├── config/localizer.yaml             # Add slam.* parameters (Section 7)
├── launch/localizer.launch.py        # Add mode:=localize|slam (disables map_server in slam)
├── fusion_localizer/
│   ├── se2.py                        # SE(2) rigid helpers & covariance rotation
│   ├── submap.py                     # Log-odds grid, ray-casting, Submap & SubmapManager
│   ├── pose_graph.py                 # GTSAM ISAM2 wrapper, BetweenFactor, LM polish
│   ├── loop_closure.py               # Candidate selection, hierarchical_search, 2-hit gating
│   ├── map_export.py                 # OccupancyGrid /map composer + PGM/YAML writer
│   ├── slam_localizer.py             # SlamLocalizer orchestrating EKF + Submap + PoseGraph
│   ├── node.py                       # Add SLAM mode, /map pub, save_map service, worker thread
│   └── replay.py                     # Add slam_replay offline bag evaluation
```

---

### 4.1 `submap.py` — Log-Odds Grid, Ray-Casting & Active `DistanceMap`

#### Constants & Config (`SubmapConfig`)
- `resolution: float = 0.05` [m/cell] (matches existing maps).
- `size_m: float = 36.0` [m] (`720 × 720` grid; centered at `(0, 0)` in `S_k`, so `origin = [-18.0, -18.0]`).
  - *Sizing rationale:* With `rollover_distance = 6.0` m and `max_range = 10.0` m, max reach from `S_k` origin is `16.0` m `< 18.0` m, guaranteeing zero out-of-bounds clipping without dynamic resizing (~`2.0` MB per submap in `float32`).
- `max_wall_distance: float = 0.5` [m] (matches `DistanceMap`).
- `log_odds_hit: float = 0.85` ($p \approx 0.70$)
- `log_odds_miss: float = -0.40` ($p \approx 0.40$)
- `log_odds_min: float = -4.0`, `log_odds_max: float = 4.0`
- `occupied_thresh_log: float = 0.62` ($p \approx 0.65$, matching Nav2 `occupied_thresh: 0.65`)
- `free_thresh_log: float = -1.41` ($p \approx 0.196$, matching Nav2 `free_thresh: 0.196`)
- `stamp_min_dist: float = 0.15` [m], `stamp_min_angle: float = 0.14` [rad (~8°)]
- `rollover_scans: int = 40`, `rollover_distance: float = 6.0` [m]
- `overlap_scans: int = 5` (recent scans carried into new submap so it starts populated)
- `distance_rebuild_min_interval: float = 0.25` [s] (avoid rebuilding `truncated_distance` more than ~4 Hz)

#### Pluggable Rollover Policy (`RolloverContext`, `RolloverPolicy`)
To allow experimenting with different submap-creation strategies (distance-only, scan-count, scan-overlap/feature drop, covariance growth, etc.) without modifying `SlamLocalizer`:
```python
@dataclass(frozen=True)
class RolloverContext:
    submap: LocalSubmap
    pose_S: np.ndarray        # (3,) current com pose in active submap S_i
    points_com: np.ndarray    # (N, 2) de-skewed scan points in com frame
    cov: np.ndarray           # current EKF covariance
    inlier_ratio: float       # fraction of beams matching S_i in scan_update
    stamp: float              # scan timestamp [s]
    config: SubmapConfig

RolloverPolicy = Callable[[RolloverContext], bool]
```
- **Default (`default_rollover_policy(ctx)`):** returns `len(ctx.submap.stamped_scans) >= ctx.config.rollover_scans or math.hypot(ctx.pose_S[0], ctx.pose_S[1]) >= ctx.config.rollover_distance`.
- **Example custom strategies:** `distance_rollover(max_dist)`, `overlap_rollover(min_inlier_ratio)` (roll over when features/walls from $S_i$ drop out of view), or feature/covariance-based predicates.
- **Grid safety guard:** Because each submap uses a fixed `size_m × size_m` grid, `stamp_scan_into_grid` clips any out-of-bounds cells safely, and `SlamLocalizer` can still enforce a hard max radius (`0.5 * size_m - max_range`) if a custom strategy never triggers in a long corridor.

#### `LocalSubmap` Data Structure
Fields:
- `submap_id: int` (`0, 1, 2, ...`)
- `anchor_pose: np.ndarray` (`(3,)` pose `T_{M, S_k}` in `map`)
- `log_odds: np.ndarray` (`(H, W)`, `float32`, initialized to `0.0`)
- `observed_bbox: tuple[int, int, int, int] | None` (`(r_min, r_max, c_min, c_max)` of touched cells for fast cropped `DistanceMap` updates)
- `stamped_scans: list[StampedScan]` (`(pose_in_Sk, points_com, laser_max_range)` — needed both for overlap carry-over and high-precision `.pgm` re-raycasting on export)
- `distance_map: DistanceMap | None`
- `frozen: bool`

#### Exact Ray-Casting Helper (`stamp_scan_into_grid`)
Given `pose_S` (`[x, y, theta]` in `S_k`), `points_com` (`(N, 2)` in `com` frame, using `beam_step = 1` or `2` for dense map building, separate from EKF's `beam_step = 5`), `max_range`:
1. Compute `laser` origin in `S_k`:
   `lx = pose_S[0] + lidar_offset * cos(pose_S[2])`
   `ly = pose_S[1] + lidar_offset * sin(pose_S[2])`
2. Transform `points_com` into `S_k`: `world = to_map(pose_S, points_com)`.
3. Compute ray range `r = hypot(world[:, 0] - lx, world[:, 1] - ly)` and classify:
   - `is_hit = r < (max_range - 0.05)` (beams clipped at `max_range` clear free space only).
4. **Vectorized DDA / Fixed-Step Ray Marching (or Bresenham):**
   - Step along each ray at `step = 0.5 * resolution` from `s = 0` to `r` (`u = (world - laser) / r[:, None]`).
   - Convert interior sample points (`s < r - 0.5 * resolution`) to `(ri, ci)` indices, take unique `(ri, ci)` per scan (so a single scan doesn't subtract `log_odds_miss` 2× from a cell where two rays cross near the origin!), and apply `log_odds[ri, ci] -= abs(log_odds_miss)`.
   - Convert hit endpoints (`world[is_hit]`) to unique `(ri_h, ci_h)` and apply `log_odds[ri_h, ci_h] += log_odds_hit` (and undo miss if the endpoint cell was also in the interior set).
   - Clip `log_odds` to `[log_odds_min, log_odds_max]` and update `observed_bbox`.

#### `rebuild_distance_map(submap, padding_cells)`
1. Extract cropped region `[r0:r1, c0:c1]` from `observed_bbox` expanded by `ceil(max_wall_distance / resolution) + 2`.
2. `occupied = crop > occupied_thresh_log`
3. `free = crop < free_thresh_log`
4. `dist = truncated_distance(occupied, resolution, max_wall_distance)` (reusing `distance_map.py`).
5. `crop_origin = origin + np.array([c0 * resolution, r0 * resolution])`
6. Construct `dm = DistanceMap(dist, resolution, crop_origin, max_wall_distance)` and set `dm.free = free`.
7. Assign `submap.distance_map = dm` (Wait: note `DistanceMap.pyramid` is lazy—do **not** compute `.pyramid` on active submaps while still editing; compute `.pyramid` once when the submap freezes!).

---

### 4.2 `pose_graph.py` — GTSAM `ISAM2` Wrapper

This module is the **only** file that imports `gtsam`. Everything outside passes/receives plain NumPy `(3,)` poses and `(3, 3)` covariances.

#### Class `PoseGraphBackend`
**Initialization (`__init__(self, config: PoseGraphConfig)`):**
1. Configure `gtsam.ISAM2Params()`:
   - `params = gtsam.ISAM2Params()`
   - `params.setRelinearizeThreshold(config.relinearize_threshold)` (default `0.05`)
   - `params.setRelinearizeSkip(config.relinearize_skip)` (default `1`)
2. Instantiate `self._isam = gtsam.ISAM2(params)`.
3. Keep `self._full_graph = gtsam.NonlinearFactorGraph()` (retained solely for optional final `LevenbergMarquardtOptimizer` polish on map export).
4. Keep `self._pending_graph = gtsam.NonlinearFactorGraph()` and `self._pending_values = gtsam.Values()`.
5. Keep `self._estimates: dict[int, np.ndarray] = {}` and `self._covariances: dict[int, np.ndarray] = {}`.

**Method `add_prior(submap_id: int, pose: np.ndarray, sigmas=(1e-3, 1e-3, 1e-3))`:**
- Called once for `submap_id = 0` at `(0, 0, 0)`:
  ```python
  key = X(submap_id)
  g_pose = pose_to_gtsam(pose)
  noise = gtsam.noiseModel.Diagonal.Sigmas(np.asarray(sigmas, dtype=np.float64))
  self._pending_graph.add(gtsam.PriorFactorPose2(key, g_pose, noise))
  self._pending_values.insert(key, g_pose)
  ```

**Method `add_submap_node(prev_id: int, cur_id: int, rel_pose: np.ndarray, rel_cov: np.ndarray | None, min_sigmas=(0.03, 0.03, 0.015))`:**
- Called when rolling over from frozen submap `prev_id` to new submap `cur_id`:
  - `init_pose = pose_compose(self._estimates[prev_id], rel_pose)`
  - Insert node `X(cur_id)` into `self._pending_values` with `pose_to_gtsam(init_pose)`.
  - Build noise model:
    - If `rel_cov` is provided, floor diagonal variances by `np.square(min_sigmas)` (keeping `0.5 * (cov + cov.T)` SPD) and use `gtsam.noiseModel.Gaussian.Covariance(cov)`.
    - Otherwise use `gtsam.noiseModel.Diagonal.Sigmas(...)` scaled by travel distance (`sig_xy = max(min_xy, odom_xy_per_m * dist)`).
  - Add `gtsam.BetweenFactorPose2(X(prev_id), X(cur_id), pose_to_gtsam(rel_pose), noise)` to `self._pending_graph`.

**Method `add_loop_closure_factor(old_id: int, cur_id: int, rel_pose: np.ndarray, sigmas=(0.08, 0.08, 0.04), cauchy_scale=1.0)`:**
- Called when `LoopClosureDetector` confirms a match between frozen `old_id` and active/recent `cur_id`:
  - Base noise: `base = gtsam.noiseModel.Diagonal.Sigmas(np.asarray(sigmas, dtype=np.float64))`
  - Robust wrapper (protects against false corridor matches):
    `robust = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.Cauchy.Create(cauchy_scale), base)`
  - Add `gtsam.BetweenFactorPose2(X(old_id), X(cur_id), pose_to_gtsam(rel_pose), robust)` to `self._pending_graph`.

**Method `optimize() -> dict[int, np.ndarray]`:**
1. If `self._pending_graph.size() == 0` and `self._pending_values.size() == 0`, return `self._estimates`.
2. Append `_pending_graph` factors into `_full_graph` (for offline LM polish).
3. Run `self._isam.update(self._pending_graph, self._pending_values)`.
   - If a loop-closure factor was included in this batch, perform one extra empty `self._isam.update()` so Bayes-Tree relinearization settles across the loop.
4. Clear `_pending_graph` and `_pending_values`.
5. Read `result = self._isam.calculateEstimate()`:
   - Update `self._estimates[k] = gtsam_to_pose(result.atPose2(X(k)))` for all keys `k`.
   - Update `self._covariances[k] = np.asarray(self._isam.marginalCovariance(X(k)), dtype=np.float64)` (cached for loop-closure radius queries).
6. Return a copy of `self._estimates`.

**Method `batch_polish() -> dict[int, np.ndarray]`:**
- Called only on `save_map` / shutdown:
  - `current = self._isam.calculateEstimate()`
  - `lm = gtsam.LevenbergMarquardtOptimizer(self._full_graph, current)`
  - `polished = lm.optimize()`
  - Return `{k: gtsam_to_pose(polished.atPose2(X(k))) for k in self._estimates}`.

---

### 4.3 `loop_closure.py` — Submap Loop Detection & Verification

Reuses `search.hierarchical_search` and `search.ray_through_wall_ratio` directly on frozen submaps.

#### Configuration (`LoopClosureConfig`)
- `enabled: bool = True`
- `min_submap_gap: int = 2` (never match `i` against `i` or `i - 1`)
- `max_search_distance: float = 10.0` [m] (center-to-center / pose-to-submap-anchor gate)
- `min_inlier_ratio: float = 0.65` (stricter than tracking's `0.30`)
- `max_through_wall_ratio: float = 0.12` (rejects wrong-lane matches in `houston1`)
- `max_ambiguity_ratio: float = 0.90` (require `other_inlier_ratio < max_ambiguity_ratio * inlier_ratio` to avoid false loops in symmetric hallways)
- `confirm_count: int = 2` (require 2 agreeing detections on `old_id` within `confirm_dist_m = 0.4` m and `confirm_angle_rad = 0.2` rad before emitting a GTSAM factor)
- `min_cov_xy: float = 1.0` [m], `min_cov_theta: float = 0.35` [rad] (search floor)
- `cooldown_seconds: float = 1.0` [s] (per old submap, prevents spamming redundant edges)

#### Step-by-Step Detection Function (`find_loop_closure(...)`)
Inputs: `active_id`, `active_anchor`, `pose_M_com`, `points_com`, `frozen_submaps`, `graph_estimates`, `graph_covariances`, `scan_cfg`, `search_cfg`, `lidar_offset`, `loop_cfg`, `now_t`:
1. Compute `T_Si_com = pose_between(active_anchor, pose_M_com)` (robot pose inside active submap `active_id`).
2. Iterate over `submap` in `frozen_submaps` where `submap.submap_id <= active_id - min_submap_gap`:
   - Skip if `now_t - last_loop_time[submap.submap_id] < cooldown_seconds`.
   - `T_M_Sj = graph_estimates[submap.submap_id]`
   - Quick distance check: `if hypot(pose_M_com[:2] - T_M_Sj[:2]) > max_search_distance: continue`.
   - Compute prior inside `S_j`:
     `center_Sj = pose_between(T_M_Sj, pose_M_com)`
   - Build search covariance `cov3`:
     `cov_i = graph_covariances.get(active_id, np.zeros((3, 3)))`
     `cov_j = graph_covariances.get(submap.submap_id, np.zeros((3, 3)))`
     `cov3 = cov_i + cov_j` (with diagonal floored by `[min_cov_xy**2, min_cov_xy**2, min_cov_theta**2]`).
   - Run `res = hierarchical_search(center_Sj, cov3, points_com, submap.distance_map, scan_cfg, search_cfg, lidar_offset, global_mode=False)`.
   - Apply verification gates:
     - `res is not None`
     - `res.inlier_ratio >= min_inlier_ratio`
     - `res.through_wall_ratio <= max_through_wall_ratio`
     - `res.other_inlier_ratio < max_ambiguity_ratio * res.inlier_ratio`
   - Compute implied submap-to-submap relative measurement `T_Sj_Si`:
     $$\text{rel\_pose} = T_{S_j, \text{com}} \cdot (T_{S_i, \text{com}})^{-1} = \text{pose\_compose}(\text{res.pose},\; \text{pose\_inverse}(T_{S_i, \text{com}}))$$
   - Pass `(submap.submap_id, rel_pose)` through the 2-hit confirmation buffer (`_pending_confirmations[old_id]`).
   - Once confirmed (`count >= confirm_count`), clear confirmation buffer for `old_id`, update `last_loop_time[old_id] = now_t`, and return `LoopClosureMatch(old_id, active_id, rel_pose, res.inlier_ratio)`.

---

### 4.4 `slam_localizer.py` — Top-Level Orchestrator (`SlamLocalizer`)

`SlamLocalizer` presents the **same public contract** as `Localizer` in `localizer.py` (`on_gyro`, `on_wheel`, `on_scan`, `state`, `cov`, `time`, `initialized`, `lost`, `forward_speed`, `lateral_speed`, `yaw_rate`, `last_points`) so `node.py` and `replay.py` interact with it cleanly. Its constructor accepts an optional pluggable rollover predicate and backend transport mode:
- `SlamLocalizer(config=..., rollover_fn: RolloverPolicy | None = None, backend_sink: Callable[[BackendMsg], None] | None = None)`
  - `rollover_fn` defaults to `default_rollover_policy` when `None`.
  - `backend_sink` receives typed outbound backend messages (`InitGraphMsg`, `SubmapRolloverMsg`, `LoopCheckMsg`) emitted by `on_scan`; if `None`, `SlamLocalizer` wires an inline synchronous `SlamBackendWorker` (used by `replay.py` and unit tests).

#### `on_scan(stamp, ranges, angle_min, angle_increment, time_increment)` Execution Flow
1. Adjust `end_time = stamp - config.lidar_time_offset`.
2. **First-scan SLAM initialization:**
   - If not `self.initialized`:
     - Initialize EKF at `(0.0, 0.0, 0.0)` with tight initial pose std `(0.01, 0.01, 0.01)` (preserving `initial_gyro_bias`, `initial_ay_bias`).
     - Create `submap_0` anchored at `(0, 0, 0)`, stamp all valid beams of scan 0 into `submap_0`, build `submap_0.distance_map`, and emit `InitGraphMsg(submap_id=0, anchor=(0, 0, 0))` to `backend_sink`.
     - Return initial accepted `ScanUpdateResult`.
3. **De-skewing:** Same as `Localizer.on_scan()` (`_step_nearest(end_time)`, `beam_selection`, `_deskewed_points`).
4. **Local IEKF Update against active submap `S_i`:**
   - Transform `step.state` and `step.cov` into `S_i` using `T_{M, S_i}^{-1}`.
   - Run `_evaluate_scan` against `S_i.distance_map` (note: local recovery searches `S_i` first, and if `S_i` has `< 10` scans, falls back to `S_{i-1}` if available).
   - Transform accepted `result.state[:3]` and `result.cov` back to `map` (`T_{M, S_i}`), write to `step`, call `_repredict_after(k)`.
5. **Submap Stamping:**
   - Compute `pose_S = pose_between(T_{M, S_i}, step.state[:3])`.
   - If displacement from last stamped pose in `S_i` exceeds `(stamp_min_dist, stamp_min_angle)`:
     - Select dense mapping beams (`beam_step = config.slam.map_beam_step`, default `2`) de-skewed at step `k`.
     - Stamp into `S_i.log_odds` and append `(pose_S, dense_points, max_range)` to `S_i.stamped_scans`.
     - If `now - last_dm_rebuild >= distance_rebuild_min_interval`: rebuild `S_i.distance_map`.
6. **Submap Rollover Check:**
   - Build `ctx = RolloverContext(S_i, pose_S, points_com, step.cov, result.inlier_ratio, end_time, config.slam)`.
   - If `self._rollover_fn(ctx)` (or hard grid-radius safety limit exceeded):
     - Mark `S_i.frozen = True` (defer `S_i.distance_map.pyramid` build to the backend worker so `on_scan` never stalls).
     - Anchor new submap `S_{i+1}` at current `T_new = step.state[:3]`.
     - Compute `rel_pose = pose_between(T_{M, S_i}, T_new)` and relative pose covariance `rel_cov` (floored by `min_odom_sigmas`).
     - Re-stamp the last `overlap_scans` from `S_i` into `S_{i+1}` (transforming their `pose_S` by `pose_inverse(rel_pose)`) and build `S_{i+1}.distance_map`.
     - Emit `SubmapRolloverMsg(frozen_submap=S_i, prev_id=i, cur_id=i+1, rel_pose=rel_pose, rel_cov=rel_cov)` to `backend_sink`.
7. **Loop-Closure Dispatch:**
   - Emit `LoopCheckMsg(active_id=i_cur, active_anchor=T_{M, S_cur}, pose_M_com=step.state[:3], points_com=points_com, stamp=end_time)` to `backend_sink`.
8. **Apply Inbound Backend Corrections (`apply_graph_estimates(estimates)`):**
   - When the backend returns updated `estimates` (synchronously right after `on_scan` in replay, or polled on the fast path in `node.py`), compute $\Delta T$ from `active_anchor` to `estimates[active_id]` and transform `active_anchor` and `localizer.history` (Section 3.4).

---

### 4.5 `map_export.py` — Live `/map` & `.pgm`/`.yaml` Baking

1. **`compose_occupancy_grid(submaps, optimized_poses, resolution)` (Fast Live `/map` for Foxglove):**
   - Compute global `(x_min, x_max, y_min, y_max)` across all submaps' `observed_bbox` corners transformed by `optimized_poses[k]`.
   - Allocate global `log_odds` (`float32`), initialize `0.0`.
   - For each submap `S_k`, inverse-warp global cell centers inside `S_k`'s transformed bbox via `T_{M, S_k}^{-1}` (`nearest` or `bilinear`), accumulate `log_odds`, and map to Nav2 `int8` `OccupancyGrid.data`:
     - `unknown` (zero / untouched): `-1`
     - `p = 1 / (1 + exp(-log_odds))` -> `int8(round(100 * p))` in `[0, 100]`.
2. **`export_nav2_map(submaps, polished_poses, out_prefix, resolution)` (High-Precision Map Export):**
   - Re-allocate a clean global `log_odds` grid over the polished trajectory bounds.
   - Replay every `StampedScan` in every submap `S_k` using `pose_M = pose_compose(polished_poses[k], scan.pose_S)` and `stamp_scan_into_grid(...)`.
   - Convert to Nav2 PGM (`P5` uint8, **row 0 at top**, `255` = free, `0` = occupied, `205` = unknown — matching `distance_map.py`'s `occupied = (255 - pixels)/255 > 0.65` and `free < 0.196`) and write `<name>.yaml` (`image`, `mode: trinary`, `resolution`, `origin: [x_min, y_min, 0.0]`, `negate: 0`, `occupied_thresh: 0.65`, `free_thresh: 0.196`).

---

## 5. Concurrency & Message-Based Worker Model (`node.py`)

To ensure GTSAM `ISAM2`, `DistancePyramid` construction, and `hierarchical_search` **never** stall the controller's 50 Hz `/fusion/pose/odom` stream—and to keep the worker transport-agnostic between a thread and a separate process—the frontend and backend communicate exclusively through typed, immutable messages over `inbox` / `outbox` queues (`SlamBackendWorker` owns `PoseGraphBackend`, `LoopClosureDetector`, and frozen submap caches exclusively, so GTSAM requires **no** locks):

### Message Protocol
- **Frontend $\to$ Backend (`inbox` queue, ordered FIFO):**
  - `InitGraphMsg(submap_id, anchor)`: calls `add_prior` + `optimize()`.
  - `SubmapRolloverMsg(frozen_submap, prev_id, cur_id, rel_pose, rel_cov)`: builds `frozen_submap.distance_map.pyramid`, registers it in the frozen list, calls `add_submap_node(...)` + `optimize()`, and emits `GraphUpdateMsg`.
  - `LoopCheckMsg(active_id, active_anchor, pose_M_com, points_com, stamp)`: runs `LoopClosureDetector` (at most ~1–2 Hz; stale queued `LoopCheckMsg`s may be coalesced to the latest scan if the worker is busy, while `InitGraphMsg` / `SubmapRolloverMsg` / `SaveMapMsg` are never dropped). On confirmation, calls `add_loop_closure_factor(...)` + `optimize()` and emits `GraphUpdateMsg`.
  - `SaveMapMsg(out_prefix)` (triggered by `/slam/save_map`): runs `batch_polish()` + `export_nav2_map(...)` and replies via `SaveMapResultMsg`.
- **Backend $\to$ Frontend (`outbox` queue):**
  - `GraphUpdateMsg(estimates, occupancy_grid | None)`: latest optimized submap poses `{k: pose_3}` and optional composed `/map` `OccupancyGrid` (built periodically at 0.5–1 Hz).

### Execution Modes
1. **Fast Path (Main `rclpy` Callback Executor in `node.py`):**
   - `on_imu` (50 Hz), `on_odom` (50 Hz), `on_scan` (~15 Hz), `publish_pose`, `publish_map_to_odom` (20 Hz).
   - Polls `outbox` (`get_nowait()`) inside `on_scan` / timer callbacks and calls `slam_localizer.apply_graph_estimates(msg.estimates)` (`< 0.1` ms) and caches `msg.occupancy_grid` for the `/map` publisher.
   - `distance_map` rebuilds on the active submap (~`2–4` ms over a cropped window at $\le 4$ Hz) stay local to `SlamLocalizer` (or can also be rate-limited).
2. **Slow Path (`_slam_worker` Background Worker):**
   - **Default (`threading.Thread`):** zero-copy sharing of frozen submaps (`~2` MB each), since NumPy array kernels release the GIL and submap-level `ISAM2` updates are small.
   - **Drop-in Process Swap (`multiprocessing.get_context("spawn").Process`):** if on-car profiling ever reveals GIL contention on `on_imu` / `on_odom`, the same message classes (`InitGraphMsg`, `SubmapRolloverMsg`, `LoopCheckMsg`, `GraphUpdateMsg`) can run over `multiprocessing.Queue` without changing `SlamLocalizer`, `PoseGraphBackend`, or `LoopClosureDetector`.
3. **Offline Replay Determinism (`slam_replay`):**
   - In offline replay (`replay.py`) and unit tests, `backend_sink` invokes `SlamBackendWorker.handle(msg)` synchronously inline after each `on_scan` and immediately applies `GraphUpdateMsg`, guaranteeing 100% bit-reproducible runs on recorded MCAP bags.

---

## 6. ROS 2 Interfaces & Launch Integration

### New / Updated Interfaces in `node.py` & `launch/localizer.launch.py`
- **Launch argument:** `mode:=localize` (default, existing `Localizer`) or `mode:=slam` (runs `SlamLocalizer`).
  - When `mode:=slam`, `launch/localizer.launch.py` automatically sets `map_server:=false` so `SlamLocalizer` owns `/map` instead of `nav2_map_server`.
- **Published Topics (in addition to existing `/fusion/pose/odom`, `/fusion/pose`, `/fusion/path`, `/fusion/scan_points`, `/tf` `map->odom`):**
  - `/map` (`nav_msgs/OccupancyGrid`, QoS `TransientLocal` durability so late-joining Foxglove/controllers receive the latest map).
  - `/slam/pose_graph` (`visualization_msgs/MarkerArray`, ~1 Hz): keyframe nodes (`X(0)..X(k)`), odometry edges (blue), and loop-closure edges (green) for live debugging in Foxglove.
- **Service:**
  - `/slam/save_map` (`std_srvs/Trigger` or custom path param): triggers `batch_polish()` + `export_nav2_map()` to `maps/<save_name>.{pgm,yaml}`.

---

## 7. Configuration Schema Additions (`config/localizer.yaml`)

```yaml
fusion_localizer:
  ros__parameters:
    mode: localize                    # 'localize' (static map) or 'slam' (EKF-submap + GTSAM)
    slam.save_name: slam_map
    slam.resolution: 0.05
    slam.submap_size_m: 36.0
    slam.rollover_scans: 40
    slam.rollover_distance: 6.0
    slam.overlap_scans: 5
    slam.map_beam_step: 2
    slam.stamp_min_dist: 0.15
    slam.stamp_min_angle: 0.14
    slam.distance_rebuild_interval: 0.25
    slam.map_publish_period: 1.0

    graph.relinearize_threshold: 0.05
    graph.relinearize_skip: 1
    graph.odom_xy_sigma_per_m: 0.03
    graph.odom_theta_sigma_per_rad: 0.02
    graph.min_odom_sigma_xy: 0.03
    graph.min_odom_sigma_theta: 0.015
    graph.loop_sigma_xy: 0.08
    graph.loop_sigma_theta: 0.04
    graph.loop_cauchy_scale: 1.0

    loop.enabled: true
    loop.min_submap_gap: 2
    loop.max_search_distance: 10.0
    loop.min_inlier_ratio: 0.65
    loop.max_through_wall_ratio: 0.12
    loop.max_ambiguity_ratio: 0.90
    loop.confirm_count: 2
    loop.cooldown_seconds: 1.0
```

---

## 8. Mechanical Implementation Order & Verification Plan

### Step 1 — `se2.py` & `submap.py` + Unit Tests
- Implement `se2.py` (`transform_pose_and_cov` tested against finite-difference Jacobians).
- Implement `submap.py` (`stamp_scan_into_grid`, `rebuild_distance_map`).
- **Tests (`test/test_submap.py`):**
  - Stamp synthetic box/corridor scans at known poses; assert walls appear at exact `(x, y)` in `DistanceMap` and free space clears along rays from `laser` (not `com`).
  - Verify submap rollover overlap scans match the previous submap's walls within `< 1` cell.

### Step 2 — `pose_graph.py` + `loop_closure.py` + Unit Tests
- Implement `PoseGraphBackend` wrapping `gtsam.ISAM2` + `LevenbergMarquardtOptimizer`.
- Implement `LoopClosureDetector` calling `search.hierarchical_search`.
- **Tests (`test/test_pose_graph.py`):**
  - Synthetic 10-node square loop with injected cumulative drift (`0.8` m, `10°`): verify `add_loop_closure_factor` + `optimize()` closes the loop to `< 0.02` m.
  - Inject a deliberate **bad** loop closure (`3.0` m outlier): verify Cauchy robust noise model prevents corrupting the loop.
  - Run `LoopClosureDetector` on two parallel corridor submaps mimicking `houston1`: verify `max_through_wall_ratio` and `max_ambiguity_ratio` reject wrong-lane matches.

### Step 3 — `slam_localizer.py` & `map_export.py` + Closed-Loop `sim.py` Multi-Lap Benchmark
- Add a multi-lap closed-loop benchmark in `sim.py` on `houston1`, `agh_hallway`, and `houston_open` (e.g. 2–3 laps with realistic `true_gyro_bias = 0.010`, `true_speed_scale = 1.03`, and `range_noise = 0.015`).
- Compare:
  1. Open-loop EKF local mapping (`loop.enabled = false`) vs. full GTSAM loop closure (`loop.enabled = true`).
  2. Exported `.pgm` + `.yaml` loaded back into `DistanceMap.from_yaml()` and evaluated against ground-truth map occupancy / wall alignment.

### Step 4 — `replay.py` (Real Bag Validation) & `node.py` (Live Car)
- Run `slam_replay` on existing MCAP bags recorded via `tools/record_manual.sh`. Verify zero wall doubling on multi-lap passes, bounded `on_scan` latency (`< 5` ms on fast path), and clean `gyro_bias` / `speed_scale` convergence.
- Launch `ros2 launch fusion_localizer localizer.launch.py mode:=slam` on the car / bag playback, verify `/map` and `/slam/pose_graph` in Foxglove, and test `/slam/save_map` round-trip by immediately launching `mode:=localize map:=<saved_name>`.
