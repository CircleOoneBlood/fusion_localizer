# Issue Diagnosis: Persistent EKF Error When Initial Pose Prior Is ~2 m Off

## User Report

> "I'm seeing that the initialization of the EKF is pretty poor. Like if it's a couple of meters incorrect with my prior for x,y , the error persists. I don't have any rosbags to prove this but I'm wondering if we can write a simulator to reproduce this issue"

## Environment & Inputs Used

No rosbags were available, so a closed-loop sensor simulator was added in
[`fusion_localizer/sim.py`](../../fusion_localizer/sim.py) using the repository's shipped
configuration and bundled nav2 maps:

- Car configuration: [`config/localizer.yaml`](../../config/localizer.yaml) (7-state EKF with
  `estimate_lateral_velocity: true`, `lidar_offset: 0.10`, `com_offset: 0.17`,
  `scan.max_range: 10.0`, `scan.effective_beams: 25.0`).
- Bundled maps:
  - [`maps/agh_hallway.yaml`](../../maps/agh_hallway.yaml) (`DEFAULT_MAP` in `launch/localizer.launch.py`)
  - [`maps/houston1.yaml`](../../maps/houston1.yaml)
  - [`maps/houston_open.yaml`](../../maps/houston_open.yaml)
- Simulated sensor streams: 50 Hz wheel odometry + IMU (gyro + lateral accel with bias and noise)
  and ~16.7 Hz swept 811-beam LiDAR scans (50 ms sweep, raycast from true CoM + `lidar_offset`).

## Initial Reproduction Commands & Outputs

### 1. CLI single-run diagnostics with plots

```bash
../../venv/bin/python -m fusion_localizer.sim --map maps/agh_hallway.yaml --mode near --error-x 2.0 --plot docs/issues/figures/agh_hallway_near_dx2.png
../../venv/bin/python -m fusion_localizer.sim --map maps/houston_open.yaml --mode near --error-x 2.0 --plot docs/issues/figures/houston_open_near_dx2.png
```

Observed output:

```text
map=agh_hallway mode=near prior_err=(+2.00, +0.00 m, +0.0 deg) search_found=False search_fit=0.37 init_err=2.00m final_err=2.31m mean_last2s=2.34m accepted=67% lost=False
map=houston_open mode=near prior_err=(+2.00, +0.00 m, +0.0 deg) search_found=False search_fit=0.48 init_err=2.00m final_err=3.17m mean_last2s=3.11m accepted=85% lost=True
```

### 2. Initial sweep across maps and initialization modes

Representative results with `config/localizer.yaml` across `near` (`/initialpose` with fresh scan),
`direct` (`Localizer.initialize`, e.g. no fresh scan or `init_from_topic`), `direct_wide`
(`initial_std_xy = 2.5 m`), and `global` (`initialize_global`):

| Map | Mode | Prior error `(dx, dy, dtheta)` | Search found / fit | Final XY error | Scans accepted | Lost |
|---|---|---:|---:|---:|---:|---|
| `agh_hallway` | `near` | `(+0.8, 0.0, 0°)` | `True` / `1.00` | `0.01 m` | `100%` | `False` |
| `agh_hallway` | `near` | `(+2.0, 0.0, 0°)` | `False` / `0.37` | `2.31 m` | `67%` | `False` |
| `agh_hallway` | `near` | `(-2.0, 0.0, 0°)` | `False` / `0.45` | `2.31 m` | `60%` | `False` |
| `agh_hallway` | `direct` | `(0.0, +2.0, 0°)` | `—` | `1.64 m` | `94%` | `False` |
| `agh_hallway` | `direct_wide` | `(+2.0, 0.0, 0°)` | `—` | `2.29 m` | `68%` | `False` |
| `agh_hallway` | `direct_wide` | `(0.0, +2.0, 0°)` | `—` | `1.64 m` | `94%` | `False` |
| `agh_hallway` | `global` | `(+2.0, 0.0, 0°)` | `True` / `1.00` | `0.01 m` | `100%` | `False` |
| `houston1` | `direct` | `(0.0, +2.0, 0°)` | `—` | `22.77 m` | `5%` | `True` |
| `houston_open` | `near` | `(+2.0, 0.0, 0°)` | `False` / `0.48` | `3.17 m` | `85%` | `True` |
| `houston_open` | `direct` | `(+1.5, +1.5, 0°)` | `—` | `4.15 m` | `0%` | `True` |

## Diagnostic Plots

### `agh_hallway` (`mode=near`, prior error `dx = +2.0 m`)

![agh_hallway near dx=2.0m](figures/agh_hallway_near_dx2.png)

### `houston_open` (`mode=near`, prior error `dx = +2.0 m`)

![houston_open near dx=2.0m](figures/houston_open_near_dx2.png)

## Root-Cause Analysis (Reproduced by Simulation)

1. **`init_search_radius = 1.5 m` is smaller than a 2 m prior error (`localizer.py:49`):**
   `initialize_near()` searches `[-1.5, +1.5]` m (`search_from_hint` in `scan_update.py:116-129`).
   When the prior is `2.0 m` off in `x`, the true pose lies outside the search box, so the search
   finds `< 50%` inliers (`0.37` in `agh_hallway`, `0.48` in `houston_open`) and falls back to
   `initialize()` at the raw wrong pose with `initial_std_xy = 0.3 m` (`localizer.py:157-161`).
2. **False-wall acceptance and covariance collapse lock the wrong pose (`scan_update.py:29, 201-221`):**
   As the car drives, once `>= 30%` (`min_inlier_ratio`) of beams happen to land within `0.10 m` of
   a parallel/wrong wall (seen at `t ≈ 5.3 s` in `agh_hallway` and `t ≈ 0.7 s` in `houston_open`),
   `scan_update()` **accepts** the scan and collapses `std_xy` down to `~0.02 m` (even reaching
   `~80%` apparent inliers on wrong walls while remaining `2–3 m` off). Once `P` collapses,
   `rejected_in_a_row` resets and `P0^-1` pins the EKF to the wrong trajectory (`lost=False` in
   `agh_hallway`).
3. **Recovery search is also too narrow (`recover_radius = 1.0 m`, `localizer.py:46`):**
   When scans *are* rejected (`t < 5.3 s` in `agh_hallway`, or `houston1` / `houston_open` `direct`
   cases), `_recover()` only searches `±1.0 m` around the wrong predicted pose, so it cannot reach
   a `2 m` offset even after `std_xy` grows to `> 3 m`.
4. **Widening `initial_std_xy` alone (`direct_wide`, `std_xy = 2.5 m`) does not fix it:**
   Because `DistanceMap` is truncated at `max_distance = 0.5 m` (`distance_map.py:94`) and unsigned,
   points `> 0.5 m` from walls have zero gradient, while points near wrong walls pull Gauss-Newton
   into the same false local minima (`final_err = 2.29 m` / `1.64 m` in `agh_hallway`).

## Proposed Fixes

### 1. Initialization Search & Fallback -> Unified Relocalization Search
- **Generalize `search_from_hint()` + `_recover()` into one covariance-driven search:**
  - Size the search box from current uncertainty (`radius = clip(3 * std_xy, 1.0, 4.0)` m,
    `angle_range = clip(3 * std_theta, 0.3, pi)`), using a 3-stage coarse-to-fine pyramid
    (`~0.35 m` top-`K` -> `~0.10 m` -> `0.025 m`) with smooth Cauchy/Gaussian scoring on coarse
    grids and relaxing `prefer_center` to a near-tie breaker.
  - Escalate automatically to `search_global()` (tie-broken by proximity to the prior) if the local
    window finds no fit `>= recover_min_inlier_ratio`.
- **Two triggers so crashes and kidnapping are covered too:**
  - *High pose covariance* (e.g. `std_xy > 0.35 m` at startup or after blind driving): run the
    unified search before letting local Gauss-Newton lock onto a bad minimum.
  - *Measurement surprise / repeated scan rejection* (when a crash or kidnap leaves `cov` falsely
    tiny at `~2 cm`): escalate the search radius across attempts (`1.0 m -> 2.5 m -> 4.0 m -> global`)
    instead of trusting the collapsed `cov`, and rate-limit searches (`~0.5–1.0 s`) so 15 Hz scan
    callbacks don't stall.
- **Avoid committing unverified priors:** If `/initialpose` arrives before a fresh scan is
  available, buffer the hint and run the unified search on the next scan; if no pose passes
  `recover_min_inlier_ratio`, remain uninitialized rather than starting `Localizer` at an
  unaligned pose.

#### Math Options for the Hierarchical Search
Evaluated options for searching $SE(2)$ inside a covariance-sized region or globally:
1. **Naive multi-resolution distance pyramid (heuristic):** Evaluate subsampled grids
   (`0.40 m -> 0.10 m -> 0.025 m`) with Cauchy/Gaussian kernel width scaled to grid step and
   top-`K` NMS between levels. Simple, but not an admissible upper bound (thin walls can fall
   between coarse samples).
2. **Max-pooled likelihood / min-pooled distance Branch-and-Bound (`heapq`):** Precompute a
   `2x2` max-pooled likelihood pyramid $L_\ell$ (admissible upper bound for any pose in a coarse
   cell) and search $SE(2)$ boxes via best-first `heapq`. Provably finds global optimum, though
   Python heap popping has per-box overhead.
3. **Vectorized level-by-level max-pooled pruning (NumPy B&B):** Same admissible max-pooled
   pyramid $L_\ell$, but subdivide and prune surviving cells in batched NumPy arrays level by
   level (`0.80 m -> 0.40 m -> 0.20 m -> 0.10 m -> 0.05 m`), then polish top-`K` modes with IEKF.
4. **MAP objective + anisotropic $P^{-1}$ gating + ray-consistency (recommended pairing with #3):**
   Score poses by $\sum \log p(z_i \mid X) - \tfrac{1}{2}(X-\hat{X})^T P^{-1}(X-\hat{X})$ inside
   the Mahalanobis ellipsoid $(X-\hat{X})^T P^{-1}(X-\hat{X}) \le \chi^2$, plus a ray-interior
   free-space check (min-pooled on coarse grids) to reject shifted through-wall alignments.
5. **2D FFT cross-correlation:** Fast full-map translation correlation per $\theta$, but heavier
   than batched pruning for local windows and awkward with anisotropic priors.

### 2. Scan Acceptance Gating & Covariance Collapse
- **Stricter gating and gentler covariance collapse when uncertain:** Require a higher `inlier_ratio`
  (and/or lower `median_residual` / ray-consistency) when pose `std_xy` is large or on the first
  scans after init, and avoid shrinking `P` down to `~2 cm` from marginal (`30–50%`) matches.

### 3. Stronger Scan Objective
- **Ray-consistency / free-space violation check:** Penalize candidate poses whose beams pass
  through mapped occupied walls before their measured range, eliminating false `~80%` wall-hit
  peaks on shifted/wrong-side poses.
- **Wider coarse `DistanceMap`:** Use a fast Euclidean distance transform (or multi-scale map) with
  larger `max_distance` (`~1.5–2.0 m`) for coarse alignment, paired with ray-consistency gating so
  beams across walls do not pull into wrong minima.

### 4. Multi-Hypothesis Startup (Corridor Symmetry)
- Maintain `M = 3–5` top candidate EKF hypotheses over the first few seconds after initialization
  and prune losers as driving past corners/doorways breaks hallway symmetry.

## Test Cases

### Minimal Set (Fast `pytest` Gate)

| ID | Scenario | Map | Setup / Perturbation | Expected Pass Criteria |
|---|---|---|---|---|
| **M1** | Near baseline | `agh_hallway` | `mode=near`, prior `(+0.8 m, 0, 0°)` | `final_err < 0.05 m`, `accepted >= 95%` |
| **M2** | Prior ~2–2.5 m off (`near`) | `agh_hallway`, `houston_open` | `mode=near`, priors `(+2.0 m, 0, 0°)` & `(+2.0 m, +1.5 m, +35°)` | `final_err < 0.10 m`, `!lost` |
| **M3** | False-wall trap (`direct`) | `agh_hallway` | `mode=direct`, prior `(0, +2.0 m, 0°)` | Escapes false wall; `final_err < 0.10 m` |
| **M4** | Delayed first scan | `agh_hallway` | Hint given `2.0 m` off before any scan; scan arrives at `t = 0.2 s` | Initializes from scan match; `final_err < 0.10 m` |
| **M5** | Mid-run kidnapping | `houston1` | Track `4 s`, then teleport truth `(+2.5 m, -1.5 m, +45°)` | Recovers within `2 s`; `final_err < 0.10 m` |
| **M6** | Empty / sparse scan | `agh_hallway` | `< 10` valid beams at init | Safe handling (no crash or false lock) |

### Full Set (Comprehensive Benchmark Suite)

| ID | Scenario | Scope / Sweep | Expected Pass Criteria |
|---|---|---|---|
| **F1** | Radius & yaw sweep | `agh_hallway`, `houston1`, `houston_open` × `{near, direct}` × offsets `0.8–3.5 m`, yaw `±25°, ±50°`, plus global-escalation `(6.0 m, 120°)` | High convergence rate across `<= 3.5 m` and recovery via global escalation at `6.0 m` |
| **F2** | Corridor axial symmetry | `agh_hallway` starting inside straight corridor `(1.84, 4.91)` through `y ≈ 16 m` bend with `2.0 m` axial & `1.0 m` lateral offsets | Does not permanently lock onto shifted corridor wall; converges `< 0.15 m` after bend |
| **F3** | Kidnap (stationary & moving) | `houston1`, `houston_open`: `2.5 m` local jump and `5.0 m / 120°` global jump, both while moving and while `v = 0` | Recovers `< 0.15 m` without waiting on `predict()` covariance growth |
| **F4** | Crash / wheel spinout | `4 s` clean tracking → `1.5 s` wheel spin (`v_wheel = 1.5 m/s`, `v_true = 0`) + yaw impulse → resume driving | Recovers pose `< 0.15 m`; `gyro_bias` & `speed_scale` remain bounded |
| **F5** | 5-state vs 7-state parity | Run M2, M3, M5 with `estimate_lateral_velocity ∈ {False, True}` | Both state models pass |
| **F6** | Unmapped clutter immunity | Normal tracking with `30%` closer obstacle beams injected into scans | Stays `< 0.10 m` error; `recoveries == 0` (no false relocalization) |
| **F7** | Search latency budget | Time coarse-to-fine search & lost-streak scan callbacks | Local search `< 50 ms`, global escalation `< 300 ms`, rate-limited when lost |

## Experiments

### Experiment 1: Does super-high initial covariance (`std_xy` up to `10.0 m`) alone allow the EKF to recover?

Tested `direct_wide` with `std_xy ∈ {0.3, 2.5, 10.0}` m, `std_theta ∈ {0.2, 0.5, 1.5}` rad, and
`DistanceMap` `max_distance ∈ {0.5, 3.0}` m on `agh_hallway` and `houston_open` (`config/localizer.yaml`):

```bash
../../venv/bin/python -c "
from fusion_localizer.sim import (load_world, load_car_config, generate_trajectory,
                                  simulate_sensors, run_simulation, SimConfig, DEFAULT_TRAJECTORIES)
cfg = load_car_config()
scfg = SimConfig()
for m in ['agh_hallway', 'houston_open']:
    for max_d in [0.5, 3.0]:
        w = load_world(f'maps/{m}.yaml', max_distance=max_d)
        tr = generate_trajectory(DEFAULT_TRAJECTORIES[m], scfg, cfg.com_offset, w)
        sens = simulate_sensors(w, tr, cfg, scfg)
        for std_xy, std_th in [(0.3, 0.2), (2.5, 0.5), (10.0, 1.5)]:
            for ex, ey in [(2.0, 0.0), (0.0, 2.0)]:
                r = run_simulation(w, cfg, scfg, init_mode='direct_wide',
                                   init_error=(ex, ey, 0.0),
                                   wide_std_xy=std_xy, wide_std_theta=std_th,
                                   truth=tr, sensors=sens)
                print(f'{m:12s} max_d={max_d} std=({std_xy:4.1f},{std_th:3.1f}) err=({ex:+.0f},{ey:+.0f}) -> '
                      f'final={r.final_error_xy:5.2f}m acc={r.accepted_rate*100:3.0f}% lost={r.lost}')
"
```

Observed results:

| Map | `max_distance` | `initial_std` `(xy, θ)` | Prior error | Final XY error | Accepted | Lost |
|---|---:|---|---:|---:|---:|---|
| `agh_hallway` | `0.5 m` | `(0.3 m, 0.2 rad)` | `(+2, 0)` | `2.31 m` | `67%` | `False` |
| `agh_hallway` | `0.5 m` | `(2.5 m, 0.5 rad)` | `(+2, 0)` | `2.29 m` | `68%` | `False` |
| `agh_hallway` | `0.5 m` | `(10.0 m, 1.5 rad)` | `(+2, 0)` | `2.27 m` | `69%` | `False` |
| `agh_hallway` | `0.5 m` | `(10.0 m, 1.5 rad)` | `(0, +2)` | `1.64 m` | `94%` | `False` |
| `agh_hallway` | `3.0 m` | `(10.0 m, 1.5 rad)` | `(+2, 0)` | `7.86 m` | `56%` | `False` |
| `agh_hallway` | `3.0 m` | `(10.0 m, 1.5 rad)` | `(0, +2)` | `2.09 m` | `94%` | `False` |
| `houston_open` | `0.5 m` | `(10.0 m, 1.5 rad)` | `(+2, 0)` | `1.85 m` | `90%` | `False` |
| `houston_open` | `0.5 m` | `(10.0 m, 1.5 rad)` | `(0, +2)` | `4.32 m` | `0%` | `True` |
| `houston_open` | `3.0 m` | `(10.0 m, 1.5 rad)` | `(+2, 0)` | `3.03 m` | `87%` | `True` |
| `houston_open` | `3.0 m` | `(10.0 m, 1.5 rad)` | `(0, +2)` | `0.02 m` | `100%` | `False` |

**Outcome:** High covariance alone (`10.0 m`, `1.5 rad`) does **not** fix the error. With `P0^-1 ≈ 0`,
`scan_update()` reduces to local Gauss-Newton on an unsigned, truncated distance field, which either
sits on zero-gradient plateaus (`> 0.5 m` from walls) or settles into wrong-wall local minima and
immediately collapses `std_xy` back to `~2 cm`. Even expanding `DistanceMap.max_distance` to `3.0 m`
only rescued open-room `houston_open (0, +2)` while worsening `agh_hallway (+2, 0)` to `7.86 m` due
to inverted gradients across thin interior walls.

### Experiment 2: Hierarchical Search Prototype (Option 3) & Option 4 Ablation

Implemented `DistancePyramid` (`fusion_localizer/distance_map.py`), `hierarchical_search`
(`fusion_localizer/search.py`), and unified uncertainty/surprise relocalization in
`Localizer` (`fusion_localizer/localizer.py`) and `LocalizerNode` (`fusion_localizer/node.py`),
with `SearchConfig.use_map_prior` and `SearchConfig.use_ray_consistency` toggles for ablation.

#### Ablation Matrix (Option 3 only vs. +MAP Prior vs. +Ray Consistency vs. Option 3+4)

Cases: `M1` (`agh_hallway near +0.8m`), `M2a` (`agh_hallway near +2.0m`), `M2b` (`agh_hallway near +2.0m, +1.5m, +35°`),
`M2c` (`houston_open near +2.0m`), `M3` (`agh_hallway direct +2.0m`), `M4` (`agh_hallway delayed_near +2.0m`),
`M5` (`houston1` mid-run kidnap), `F2` (`agh_hallway` straight corridor), `F4` (`houston1` crash/wheel spinout),
`F6` (`houston1` 30% closer clutter).

| Case | `opt3_only` | `opt3+prior` | `opt3+ray` | `opt3+4` (Full) |
|---|---:|---:|---:|---:|
| `M1` (`near +0.8m`) | `0.010 m` | `0.010 m` | `0.010 m` | **`0.010 m`** |
| `M2a` (`agh near +2.0m`) | `0.010 m` | `0.010 m` | `0.010 m` | **`0.010 m`** |
| `M2b` (`agh near +2.0,+1.5,35°`) | `0.010 m` | `0.010 m` | `0.010 m` | **`0.010 m`** |
| `M2c` (`houston_open near +2.0m`) | `0.016 m` | `0.016 m` | `0.016 m` | **`0.016 m`** |
| `M3` (`direct +2.0m`) | `0.010 m` | `0.010 m` | `0.010 m` | **`0.010 m`** |
| `M4` (`delayed_near +2.0m`) | `0.010 m` | `0.010 m` | `0.010 m` | **`0.010 m`** |
| `M5` (`houston1` kidnap) | `12.440 m` | `10.653 m` | `0.003 m` | **`0.003 m`** |
| `F2` (`agh` straight corridor) | `0.013 m` | `0.013 m` | `0.013 m` | **`0.013 m`** |
| `F4` (`houston1` crash spinout) | `0.037 m` (last2s `0.268 m`) | `0.037 m` (last2s `0.268 m`) | `0.001 m` (last2s `0.006 m`) | **`0.001 m`** (last2s **`0.006 m`**) |
| `F6` (`houston1` 30% clutter) | `0.027 m` (`rec=0`) | `0.027 m` (`rec=0`) | `0.027 m` (`rec=0`) | **`0.027 m`** (`rec=0`) |

Total wall-clock runtime across all 10 simulations: `10.7 s` (`opt3_only`), `9.3 s` (`opt3+prior`),
`12.3 s` (`opt3+ray`), `14.1 s` (`opt3+4`).

#### Diagnostic Plots

`agh_hallway` (`M2a`, `near` `dx = +2.0 m` with Option 3+4 — previously `2.31 m` error, now `0.010 m`):

![agh_hallway Option 3+4](figures/agh_hallway_opt3_4_near_dx2.png)

`houston1` mid-run kidnap (`M5`) ablation — `opt3_only` gets trapped in a through-wall false alignment (`12.440 m`), whereas `opt3+4` rejects the through-wall match, escalates to global search, and recovers to `0.003 m`:

![houston1 kidnap Option 3 only](figures/houston1_kidnap_opt3_only.png)

![houston1 kidnap Option 3+4](figures/houston1_kidnap_opt3_4.png)

**Outcome:** Option 3 alone resolves all `2 m` startup failures (`M1–M4`, `F2`) via the admissible
max-pooled pyramid, while Option 4's ray-consistency check is the decisive factor for mid-run
kidnapping (`M5`: `12.440 m -> 0.003 m`) and crash/spinout recovery (`F4`: `0.268 m -> 0.006 m`
last-2s mean) without triggering false recoveries under 30% clutter (`F6`).

### Experiment 3: Longitudinal Corridor Errors in `houston1`

Tested pure longitudinal prior errors (`d_long ∈ {-3.0, -2.0, +2.0, +3.0}` m along the corridor
heading) on the ~25 m diagonal corridor in `maps/houston1.yaml` in two regimes:
- `full_corridor`: starting near `(-6.5, -15.8)` (`th0 = 20.2°`), driving `17.0 s` to `(12.5, -1.0)`
- `mid_corridor`: starting deep inside the straight corridor at `(1.45, -11.3)` (`th0 = 45.0°`), driving `10.9 s` to `(12.5, -1.0)`

| Regime | Variant | Mode | `d_long = -3.0 m` | `d_long = -2.0 m` | `d_long = +2.0 m` | `d_long = +3.0 m` |
|---|---|---|---:|---:|---:|---:|
| `full_corridor` | `opt3_only` | `near` | `0.013 m` | `0.013 m` | `0.013 m` | `0.013 m` |
| `full_corridor` | `opt3+4` | `near` | `0.017 m` | `0.016 m` | `0.008 m` | `0.243 m` (`start=1.63m`) |
| `full_corridor` | `opt3+ray` | `near` | `0.012 m` | `0.012 m` | `0.012 m` | `0.012 m` |
| `full_corridor` | `opt3_only` | `direct` | `0.024 m` | `0.028 m` | **`6.092 m`** (`acc=100%`) | `0.024 m` |
| `full_corridor` | `opt3+4` | `direct` | `0.011 m` | `0.016 m` | `0.107 m` (`rec=3`) | `0.326 m` (`rec=4`) |
| `full_corridor` | `opt3+ray` | `direct` | `0.011 m` | `0.014 m` | `0.123 m` (`rec=3`) | `0.405 m` (`rec=4`) |
| `mid_corridor` | `opt3_only` | `near` | `0.006 m` | `0.006 m` | `0.006 m` | `0.006 m` |
| `mid_corridor` | `opt3+4` | `near` | `0.010 m` (`start=1.99m`) | `0.009 m` | `0.006 m` | `0.034 m` |
| `mid_corridor` | `opt3+ray` | `near` | `0.006 m` | `0.006 m` | `0.006 m` | `0.006 m` |
| `mid_corridor` | `opt3_only` | `direct` | **`5.478 m`** (`acc=100%`) | `0.006 m` | **`8.135 m`** (`acc=97%`) | `0.275 m` |
| `mid_corridor` | `opt3+4` | `direct` | `0.009 m` | `0.010 m` | `0.376 m` (`rec=3`) | `0.004 m` |
| `mid_corridor` | `opt3+ray` | `direct` | `0.009 m` | `0.010 m` | `0.448 m` (`rec=3`) | `0.004 m` |

#### Diagnostic Plots (`mid_corridor`, `d_long = +2.0 m`)

![houston1 mid_corridor Option 3 only direct](figures/houston1_mid_corridor_opt3_only_direct_p2.png)

![houston1 mid_corridor Option 3+4 direct](figures/houston1_mid_corridor_opt3_4_direct_p2.png)

![houston1 mid_corridor Option 3+ray near](figures/houston1_mid_corridor_opt3_ray_near_p2.png)

**Findings:**
1. **`near` mode with `opt3+ray` solved every longitudinal offset (`0.006–0.012 m`)**, even starting
   deep inside the straight corridor (`mid_corridor`), with `0` recoveries.
2. **Full-weight Option 4 MAP prior (`use_map_prior=True` with `init_prior_std_xy = 1.2 m`) over-penalized `±3.0 m` corridor shifts:**
   At `d_long = ±3.0 m`, `-0.5 * (3.0 / 1.2)^2 = -3.125` outweighed `2–3` edge beams in the straight
   corridor (`full_corridor +3.0 m`: `start = 1.63 m -> final 0.243 m`; `mid_corridor -3.0 m`: `start = 1.99 m`).
   Softening the prior penalty to a gentle tie-breaker (or disabling it during recovery) fixes this.
3. **`direct` mode in a straight corridor corrupts `speed_scale` before recovery:**
   In `mid_corridor direct +2.0 m`, `opt3_only` drifted to `8.135 m` (`97%` accepted). `opt3+4` caught
   the through-wall violation at `t ≈ 6.3–7.4 s` (even at `75%` apparent wall inliers) and snapped
   `4.8 m` error back to `0.0 m`, but because `_relocalize()` preserved a corrupted `speed_scale`
   with collapsed `cov[SCALE, SCALE]`, the EKF under-predicted speed afterward (`rec=3`, `final=0.376 m`).

### Experiment 4: Soft MAP Tie-Breaker + `speed_scale` Relocalization Reset + Reproducible Benchmark Module

Applied two refinements from Experiment 3:
1. Added `SearchConfig.prior_weight = 0.05` in `fusion_localizer/search.py` so the Mahalanobis prior
   acts as a tie-breaker rather than pulling `±3 m` corridor priors back toward wrong clicks.
2. On large relocalization jumps (`jump_xy > 0.5 m` or `jump_th > 0.25 rad`) in `Localizer._relocalize()`,
   reset `speed_scale = 1.0` and restore `initial_std_scale` / `initial_std_bias` covariance.
3. Moved all ablation and corridor tests into `fusion_localizer/benchmark.py` and `test/test_sim.py`.

Commands run:

```bash
../../venv/bin/python -m fusion_localizer.benchmark --suite corridor --plot-dir docs/issues/figures
../../venv/bin/python -m fusion_localizer.benchmark --suite ablation
../../venv/bin/python -m pytest -v
```

Observed results:
- **Corridor suite (`opt3+4`):** All `16/16` combinations (`full_corridor` and `mid_corridor` × `near` and `direct` × `{-3, -2, +2, +3} m`) converged to **`0.006–0.017 m`** final XY error (previously `0.376 m` on `mid_corridor direct +2m` and `0.243 m` on `full_corridor near +3m`).
- **Ablation suite (`opt3+4`):** All `10/10` cases (`M1–M5`, `F2`, `F4`, `F6`) passed at **`0.003–0.027 m`** (`opt3_only` still failed `M5` at `10.686 m` and `full_corridor direct +2/+3m` at `6.092 / 4.983 m`).
- **Regression suite:** `12 passed in 16.48s`.
