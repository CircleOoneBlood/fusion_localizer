# KLD-Sampling Multi-Hypothesis Particle Filter — Design & Implementation Plan

This document specifies the architecture, sensor/output contracts, mathematical design, and validation plan for implementing a **KLD-Sampling Augmented Particle Filter** in a separate repository as an alternate localizer for the F1TENTH stack.

It is designed to:
1. Drop cleanly into the existing car stack (`bringup`, Foxglove, hybrid MPPI, `ros2 bag` / `fusion_replay` benchmarks).
2. Preserve **multimodal pose hypotheses** in symmetric environments (e.g., `houston1`'s parallel divided corridor, `houston_open`'s periodic pillars, or `levine` corridor loops).
3. Expose explicit weighted pose hypotheses so an **information-aware controller** (e.g., belief-space MPPI) can reason over collision safety and active disambiguation.

---

## 1. System & Stack Context

### 1.1 Coordinate Frames & Vehicle Extrinsics
The car stack uses the following TF tree and body dimensions (values from `fusion_localizer/config/localizer.yaml`):

```text
map  ──(published by localizer, 20 Hz)──▶  odom  ──(wheel odom TF)──▶  base_link  ──▶  laser
                                                                           │
                                                                    (+0.17 m x)
                                                                           ▼
                                                                          com
```

| Parameter / Frame | Value / Name | Notes |
|---|---|---|
| Global frame (`frame_id`) | `map` | Defined by `<map>.yaml` (`origin: [x, y, 0]`, unrotated). |
| Odometry frame (`odom_frame`) | `odom` | Localizer publishes `map -> odom` so `map -> odom -> laser` matches the estimated laser pose. |
| Rear axle frame | `base_link` | Wheel odometry reference. |
| Center of Mass (`child_frame_id`) | `com` | `com_offset = 0.17` m ahead of `base_link` (`wb - front_length = 0.33 - 0.16`). |
| LiDAR frame (`laser_frame`) | `laser` | `lidar_offset = 0.10` m ahead of `com` (`0.27` m ahead of `base_link`). |

> **Compatibility note:** `fusion_localizer` outputs the **`com`** pose in `map`, whereas the legacy `particle_filter` outputs the **`laser`** pose on `/pf/pose/odom`. Either match `child_frame_id: com` (recommended if targeting `fusion_localizer` consumers) or convert by `±lidar_offset` along vehicle `+x` when comparing against `/pf/pose/odom`.

### 1.2 Inputs Available on the Car

| Input | Topic / Source | Rate | Message Type | Relevant Fields & Hardware Calibration |
|---|---|---|---|---|
| **Static Map** | `map_yaml` param (or `/map` topic) | Startup | Nav2 `.yaml` + `.pgm` (`P5`/`P2`) or `nav_msgs/OccupancyGrid` | Typically `0.050` m/cell, `occupied_thresh: 0.65`, `free_thresh: 0.196`, `negate: 0`, `origin[2] == 0`. |
| **2D LiDAR** | `/scan` (`scan_topic`) | ~15 Hz ($\ge 12$ Hz) | `sensor_msgs/LaserScan` | ~811 beams over ~`50` ms sweep. Use `angle_min`, `angle_increment`, `time_increment`, `header.stamp`. Valid range: `0.15`–`10.0` m. |
| **Wheel Odometry** | `/odom` (`odom_topic`) | ~50 Hz ($\ge 40$ Hz) | `nav_msgs/Odometry` | `twist.twist.linear.x` ($v$, m/s), `twist.twist.angular.z` ($\omega_{\text{odom}}$, steering-based fallback yaw rate). |
| **IMU** | `/sensors/imu/raw` (`imu_topic`) | ~50 Hz ($\ge 40$ Hz) | `sensor_msgs/Imu` | `angular_velocity.z` (raw VESC deg/s; `gyro_scale = pi/180`, `initial_gyro_bias = 0.0072` rad/s). Optional lateral accel on `imu_accel_axis` (`'x'` on this car, `accel_scale = 9.80665` for $g \to \text{m/s}^2$, `initial_ay_bias = 0.608` m/s²). |
| **Manual Init** | `/initialpose` | On click | `geometry_msgs/PoseWithCovarianceStamped` | From Foxglove. **Use local node clock `_now()` instead of `msg.header.stamp`** (laptop vs. car clock skew). Transform from `msg.header.frame_id` into `map` if not already in `map`. |
| **Bootstrap Topic** | `init_from_topic` (optional) | Once | `nav_msgs/Odometry` | E.g. `/pf/pose/odom` when benchmarking side-by-side; adjust by `-lidar_offset` if `child_frame_id == laser`. |
| **TF Lookup** | `tf2_ros.Buffer` | 20 Hz | TF | `odom -> laser` (needed only if `publish_tf: true`). |
| **Actuator Cmds** *(optional)* | `/drive` or `/ackermann_cmd` | ~40–50 Hz | `AckermannDriveStamped` | Recorded in bags; optionally usable for slip detection (comparing steering command vs. gyro yaw rate). |

### 1.3 Required & Extended Outputs

| Output | Topic / Channel | Rate | Type | Purpose |
|---|---|---|---|---|
| **Primary Odometry** | `/fusion/pose/odom` (configurable `output_topic`) | ~50 Hz | `nav_msgs/Odometry` | Drop-in controller input (`frame_id: map`, `child_frame_id: com`). Carries MAP-mode pose, 3×3 `(x, y, yaw)` covariance at `[0, 1, 5]`, and body twist (`linear.x`, `angular.z`, optional `linear.y`). |
| **TF Correction** | `/tf` (`map -> odom`) | 20 Hz | `geometry_msgs/TransformStamped` | Aligns `map -> odom -> laser` to the MAP-mode laser pose; stamp `odom_laser.header.stamp + 0.05` s. |
| **Multi-Hypothesis Belief** *(new)* | `/localizer/hypotheses` (e.g.) | 15–50 Hz | Custom msg or `PoseArray` + weights | Top $K$ spatial clusters $\{(w_k, \mu_k, \Sigma_k)\}_{k=1}^K$ for belief-space / information-aware MPPI. |
| **Foxglove Viz** | `/fusion/pose`, `/fusion/path`, `/fusion/scan_points`, `/localizer/particles` | 10–50 Hz | `PoseStamped`, `Path`, `PointCloud2`, `PoseArray` | Visual sanity check: projected scan points on walls, trailing path, and live particle cloud / modes. |

---

## 2. Software Architecture (New Repo Layout)

Keep a strict boundary between **pure vectorized compute** (NumPy or JAX, zero ROS imports) and the **ROS 2 host node**, so every component can be benchmarked offline on MCAP bags and synthetic worlds before running on the car:

```text
kld_localizer/
├── config/
│   └── kld_localizer.yaml          # Car calibration + KLD/AMCL tuning
├── launch/
│   └── kld_localizer.launch.py     # Node + optional nav2_map_server
├── kld_localizer/
│   ├── map_model.py                # PGM/YAML loader, truncated distance field, free-space mask
│   ├── motion_model.py             # 50 Hz dead-reckoning buffer, sweep de-skew, particle propagation
│   ├── sensor_model.py             # Vectorized endpoint likelihood + ray-through-wall penalty
│   ├── kld_resampler.py            # Spatial-hash KLD adaptive resampling + Augmented MCL injection
│   ├── mode_extractor.py           # Connected-component clustering over occupied hash bins -> top-K modes
│   ├── localizer.py                # Pure-Python orchestrator (on_gyro, on_wheel, on_scan, state access)
│   └── node.py                     # ROS 2 subscriptions, 50 Hz pose pub, 20 Hz TF, Foxglove viz
└── test/
    ├── test_kld_resampler.py
    ├── test_mode_extractor.py
    └── test_corridor_sim.py        # Multi-hypothesis tests on houston1 / houston_open
```

---

## 3. Core Algorithmic Design

### 3.1 Particle State & Bias Handling
Represent each particle $i \in \{1, \dots, N_t\}$ strictly in 3D pose space:
$$x_i = [x_i,\; y_i,\; \theta_i]^T \in SE(2) \quad (\text{CoM in } \texttt{map})$$

**Why 3D instead of 5D/7D particles:** Putting `gyro_bias` and `speed_scale` inside the particle vector balloons the dimension to 5D–7D and causes severe particle impoverishment during resampling. Instead:
- Apply calibrated `initial_gyro_bias` (`0.0072` rad/s) and `gyro_scale` (`pi/180`), plus optional static/slowly-updated scalar bias & speed-scale estimators (e.g., standing-still gyro median at startup or a small 2-state auxiliary tracker once unimodal).
- Account for Ackermann CoM swing in 3D kinematics: at CoM, lateral velocity in the body frame is $v_{\text{lat}} \approx \omega \cdot \text{com\_offset}$ (`0.17` m).

### 3.2 50 Hz Dead Reckoning, Scan De-Skewing & Motion Update
Because `/scan` arrives at 15 Hz while `/odom` and `/sensors/imu/raw` arrive at 50 Hz, **do not resample/update particles at 50 Hz**:

1. **50 Hz Buffer & Smooth Publication:**
   - Append `(t, v, omega, from_gyro)` samples to a short ring buffer (~`1.0` s), integrating a relative odometry pose $(\Delta x, \Delta y, \Delta \theta)$ since the last scan.
   - At every `/sensors/imu/raw` (or `/odom` when IMU has timed out past `imu_timeout = 0.2` s), publish `/fusion/pose/odom` by composing the current primary mode $\mu_1$ with the integrated delta since the last scan. This guarantees smooth **50 Hz** controller poses without running particle updates at 50 Hz.
2. **De-skewing the 50 ms LiDAR Sweep:**
   - Using the 50 Hz buffer, interpolate $(x, y, \text{unwrap}(\theta))$ at each selected beam's timestamp:
     $$t_{\text{beam}} = (t_{\text{stamp}} - \text{lidar\_time\_offset}) - (\text{num\_beams} - 1 - \text{idx}) \cdot \text{time\_increment}$$
   - Transform each beam endpoint into the `com` frame at the scan reference time $t_{\text{ref}}$ (identical to `_deskewed_points` in `fusion_localizer/localizer.py`).
3. **15 Hz Particle Motion Propagation:**
   - Integrate the buffered 50 Hz `(v, omega, dt)` increments between the previous scan time and $t_{\text{ref}}$ to obtain nominal step $(\Delta s_{\text{fwd}}, \Delta s_{\text{lat}}, \Delta \theta)$ (or propagate step-by-step in vectorized form if turning sharply).
   - Sample per-particle motion noise scaled by travel distance and rotation:
     - Longitudinal noise: $\sigma_{\text{fwd}} = \sigma_{v,0}\sqrt{\Delta t} + \sigma_{v,\text{rel}} |\Delta s_{\text{fwd}}|$
     - Lateral slip noise: $\sigma_{\text{lat}} = \sigma_{\text{lat},0}\sqrt{\Delta t} + \sigma_{\text{lat},\text{turn}} |\Delta \theta|$ (higher during hard turns)
     - Yaw noise: $\sigma_{\theta} = \sigma_{\omega}\sqrt{\Delta t} + \sigma_{\omega,\text{turn}} |\Delta \theta|$ (inflated when `from_gyro == False`, i.e., steering-odom fallback)
   - Reject/zero-weight particles that step outside the map or deep inside `occupied` cells (with a small grace threshold or soft penalty so wall-grazing particles aren't wiped out by 5 cm map noise).

### 3.3 LiDAR Observation Model (Distance Field + Ray Consistency)
Precompute once on startup from `<map>.yaml` / `<map>.pgm`:
- `free_mask`: boolean array (`occupancy < free_thresh`) with wall clearance (e.g. `dist >= 0.15` m) for global / reset sampling.
- `distance_field`: truncated Euclidean distance to nearest occupied cell, capped at `max_distance = 0.5` m (`0.05` m/cell).

On each scan:
1. **Beam selection:** Subsample beams (e.g., `beam_step = 8` or `10`, giving ~80–100 beams in `0.15 < r < 10.0` m).
2. **Endpoint Likelihood (Robust + Correlation-Adjusted):**
   For particle $i$ and selected beams $m = 1 \dots M$, transform the de-skewed `com`-frame scan points into `map`, look up wall distances $d_{i,m}$:
   - **Mixture / robust log-likelihood** (handles unmapped obstacles like other cars or people):
     $$\ell_{\text{hit}}(d) = \log\!\left( (1 - z_{\text{rand}}) \exp\!\left(-\frac{d^2}{2\sigma_{\text{hit}}^2}\right) + z_{\text{rand}} \right)$$
     (e.g., $\sigma_{\text{hit}} = 0.08$ m, $z_{\text{rand}} = 0.05$; or truncated Cauchy $-\log(1 + (d / s_r)^2)$).
   - **Beam-correlation damping:** Adjacent LiDAR beams are strongly correlated; summing 100 beams verbatim causes catastrophic overconfidence (single-particle collapse). Scale the log-likelihood sum by:
     $$\alpha_{\text{eff}} = \min\!\left(1.0,\; \frac{\text{effective\_beams}}{M}\right), \qquad \text{effective\_beams} \approx 20\text{–}30$$
3. **Ray-Through-Wall Consistency Penalty (Crucial for `houston1`):**
   An endpoint-only likelihood can give high score to a pose on the *wrong* side of a thin wall or inside the wrong parallel lane. For beams with $r_m > 0.6$ m, sample 3 interior points at ray fractions `(0.35, 0.58, 0.78)` up to $r_m - 0.25$ m. Count rays whose interior samples hit a mapped wall (`dist < 0.08` m) and subtract a log-likelihood penalty $\lambda_{\text{ray}} \cdot n_{\text{through\_wall}}$.
4. **Numerically stable weights:**
   Compute unnormalized log-weights $\log \tilde{w}_i = \alpha_{\text{eff}} \sum_m \ell_{\text{hit}}(d_{i,m}) - \lambda_{\text{ray}} n_{\text{tw}, i}$, track $\bar{w}_{\text{raw}}$ (for Augmented MCL), and normalize via log-sum-exp.

### 3.4 KLD-Sampling + Augmented MCL (Kidnap & Global Init)

#### A. When to Resample
Compute effective sample size $N_{\text{eff}} = \big(\sum_i w_i^2\big)^{-1}$. Only resample when:
- $N_{\text{eff}} < 0.5 \, N_t$ (avoids destroying diversity when stationary or moving smoothly in a corridor), **OR**
- Augmented MCL triggers random particle injection.

#### B. KLD-Adaptive Resampling (Sparse Hash Grid)
Discretize $(x, y, \theta)$ into coarse bins of size $(\Delta x, \Delta y, \Delta \theta) = (0.20\text{ m},\; 0.20\text{ m},\; 10^\circ)$:
- Hash key: `key = (floor(x / dx), floor(y / dy), floor(wrap(theta) / dth) % n_th)`.
- Draw particles from the normalized categorical distribution in **small batches** (e.g., batch size `32` using vectorized CDF search, checking new occupied bins after each batch—5–10× faster in Python/JAX than scalar per-particle loops):
  1. Add newly drawn bin keys to `occupied_bins`; let $k = |\text{occupied\_bins}|$.
  2. When $k \ge 2$, compute the Wilson-Hilferty KLD target:
     $$N_{\text{req}}(k) = \frac{k - 1}{2\varepsilon} \left( 1 - \frac{2}{9(k - 1)} + \sqrt{\frac{2}{9(k - 1)}} \, z_{1-\delta} \right)^3$$
     Typical settings: $\varepsilon = 0.03$, $z_{1-\delta} = 2.326$ ($99\%$ confidence), clamped to $[N_{\min}, N_{\max}] = [80,\; 8000]$.
  3. Stop once `len(new_particles) >= N_req(k)` (or `N_max`).

#### C. Augmented MCL + Scan-Guided Reset (Kidnap Recovery)
KLD alone cannot create particles in unexplored corridors if all weight collapsed onto a wrong mode.
- Maintain two exponential moving averages of the unnormalized average scan weight $w_{\text{avg}}$:
  $$w_{\text{slow}} \leftarrow w_{\text{slow}} + \alpha_{\text{slow}}(w_{\text{avg}} - w_{\text{slow}}), \qquad w_{\text{fast}} \leftarrow w_{\text{fast}} + \alpha_{\text{fast}}(w_{\text{avg}} - w_{\text{fast}})$$
  with $0 < \alpha_{\text{slow}} \ll \alpha_{\text{fast}}$ (e.g., $\alpha_{\text{slow}} = 0.01$, $\alpha_{\text{fast}} = 0.2$).
- Injection probability:
  $$p_{\text{inject}} = \max\!\left(0.0,\; 1.0 - \frac{w_{\text{fast}}}{w_{\text{slow}}}\right)$$
  capped at e.g. `0.25`.
- When injecting $N_{\text{inject}} = \lfloor p_{\text{inject}} N \rfloor$ particles:
  - Sample from `free_mask` (or better: **50% uniform `free_mask` + 50% coarse global scan matches** using a `0.25` m × `10°` pyramid lookup on the current scan).
  - Because injected particles occupy new coarse bins, $k$ rises immediately and KLD automatically expands $N_t$ until the true mode wins.

#### D. Startup Modes
- **`/initialpose` given:** Sample $N_{\text{init}}$ (e.g., `1500`) particles from $\mathcal{N}(\mu_{\text{hint}}, \Sigma_{\text{hint}})$ (using `msg.pose.covariance` floored to e.g. `0.5` m / `15°`).
- **No pose given (`auto_init: true`):** Sample $N_{\max}$ (`8000`) particles uniformly over `(free_mask, [-pi, pi))`. KLD shrinks down to ~`80–150` particles within 3–6 scans once disambiguated.

---

## 4. Multi-Hypothesis Mode Extraction (for MPPI & `Odometry`)

Do **not** average particles globally—in `houston1`, averaging particles in the upper and lower corridors puts the pose inside the dividing wall.

### 4.1 Connected-Component Clustering over Occupied Hash Bins
Because KLD already computes each particle's coarse bin `(ix, iy, itheta)`:
1. Aggregate total weight and weighted sum per occupied bin (wrapping $\theta$ via $(\cos\theta, \sin\theta)$).
2. Run BFS/DFS connected components over occupied bins using 26-neighborhood adjacency in $(x, y, \theta)$ (wrapping `itheta` modulo `n_th`).
3. For each cluster $k$:
   - Cluster weight $W_k = \sum_{i \in C_k} w_i$.
   - Mean pose $\mu_k = (\bar{x}_k, \bar{y}_k, \text{atan2}(\overline{\sin\theta}_k, \overline{\cos\theta}_k))$.
   - Local 3×3 covariance $\Sigma_k$ computed from particles in $C_k$ (with angle differences wrapped around $\bar{\theta}_k$).
4. Discard tiny noise clusters ($W_k < 0.02$), sort descending by $W_k$, keep top $K$ (e.g., $K = 6$), and renormalize weights across the top $K$ for the controller.

### 4.2 Publishing Primary Mode vs. Multi-Hypothesis Belief
- **Legacy `/fusion/pose/odom` (single pose):**
  Track the primary cluster $\mu_1$, applying **hysteresis** (`switch_margin = 0.10`): only switch to a competing cluster if $W_{\text{new}} > W_{\text{current}} + 0.10$ (or the previous cluster vanished). This prevents 15 Hz pose jumping when two hallway modes sit near 50/50.
- **Information-Aware MPPI (`/localizer/hypotheses`):**
  Publish all top $K$ modes $\{(W_k, \mu_k, \Sigma_k)\}$ so MPPI can:
  1. Roll out candidate controls from every mode $k$ and enforce expected/worst-case wall clearance $\sum_k W_k C_{\text{wall}}(\text{rollout}(\mu_k, U))$.
  2. Reward trajectories whose predicted LiDAR scans diverge across modes:
     $$J_{\text{info}}(U) = \sum_t \sum_{i < j} W_i W_j \,\|\hat{z}(\hat{x}_i(t)) - \hat{z}(\hat{x}_j(t))\|^2$$
     which naturally steers toward alcoves (`houston1`), corner junctions (`levine`), or non-collinear pillar views (`houston_open`) when uncertain, and vanishes automatically once $W_1 \to 1$.

---

## 5. Configuration Template (`config/kld_localizer.yaml`)

```yaml
kld_localizer:
  ros__parameters:
    # Frames & topics (drop-in compatible with fusion_localizer)
    output_topic: /fusion/pose/odom
    hypotheses_topic: /localizer/hypotheses
    frame_id: map
    child_frame_id: com
    odom_frame: odom
    laser_frame: laser
    scan_topic: /scan
    odom_topic: /odom
    imu_topic: /sensors/imu/raw
    use_imu: true
    publish_tf: true
    auto_init: true
    init_from_topic: ''

    # Car extrinsics & sensor calibration (match config/localizer.yaml)
    lidar_offset: 0.10
    com_offset: 0.17
    gyro_scale: 0.017453292519943295
    initial_gyro_bias: 0.0072
    imu_timeout: 0.2
    lidar_time_offset: 0.0

    # Motion noise
    motion.speed_std: 0.05
    motion.speed_rel: 0.08
    motion.yaw_std: 0.02
    motion.yaw_turn_rel: 0.05
    motion.lateral_std: 0.05
    motion.fallback_yaw_std: 0.20

    # Sensor model
    scan.beam_step: 8
    scan.min_range: 0.15
    scan.max_range: 10.0
    scan.max_wall_distance: 0.5
    scan.hit_sigma: 0.08
    scan.z_rand: 0.05
    scan.effective_beams: 25.0
    scan.ray_through_wall_penalty: 2.0

    # KLD & Augmented MCL
    kld.min_particles: 80
    kld.max_particles: 8000
    kld.bin_xy: 0.20
    kld.bin_theta_deg: 10.0
    kld.epsilon: 0.03
    kld.z_score: 2.326                # 99% confidence
    kld.neff_resample_ratio: 0.5
    amcl.alpha_slow: 0.01
    amcl.alpha_fast: 0.20
    amcl.max_inject_ratio: 0.25

    # Mode extraction
    modes.max_hypotheses: 6
    modes.min_weight: 0.02
    modes.switch_hysteresis: 0.10
```

---

## 6. Implementation & Verification Plan

### Phase 1 — Core Math & Unit Tests (Offline)
1. Implement `map_model.py` (`occupied_cells`, `free_cells`, `truncated_distance`, bilinear lookup) and verify against `fusion_localizer/distance_map.py`.
2. Implement `kld_resampler.py` and test:
   - Uniform particle cloud over `houston1` converges from `8000` down to `< 200` particles within ~5–10 scans.
   - Single-cluster unimodal cloud stays near `min_particles` (`80`).
   - Synthetic weight collapse triggers `amcl` particle injection and expands $N_t$ back up.
3. Implement `mode_extractor.py` and test:
   - Two equal clusters in parallel lanes of `houston1` return 2 distinct modes with `~0.5 / ~0.5` weights instead of a wall-centered mean.

### Phase 2 — Closed-Loop Map Benchmarks
Run against synthetic ground-truth trajectories (matching `fusion_localizer/sim.py` and `benchmark.py` scenarios):
1. **`houston1` global init & mid-corridor ambiguity:** Start uniformly across `houston1` (no prior) inside the divided corridor; verify both lane modes survive while in the symmetric segment and collapse cleanly to `< 0.10` m error at the junction.
2. **`houston1` kidnap test:** Teleport the car mid-run; verify `amcl` detects the likelihood drop and recovers within ~`1–2` s.
3. **`houston_open` periodic pillar aliasing:** Start with a 1-pillar-spacing error (`~3–4` m) or global init; verify multimodal pillar hypotheses remain alive until wall asymmetry resolves them.
4. **Compute budget check:** Measure per-scan (`on_scan`) latency at `N = 100`, `1000`, and `8000` particles (target `< 5` ms at steady-state `N <= 300`, `< 25` ms during global init burst on the car CPU or GPU/JAX).

### Phase 3 — Real Bag Replay Comparison
Using bags recorded with `fusion_localizer/tools/record_manual.sh` (`/scan`, `/odom`, `/sensors/imu/raw`, `/pf/pose/odom`):
- Compare **median wall distance**, **% of beams within 10 cm**, **heading jitter vs. gyro**, and **unexplained sideways slip** against both `fusion_localizer` and `/pf/pose/odom`.

### Phase 4 — ROS 2 Integration & Belief-Space MPPI
1. Wire `node.py` with `/fusion/pose/odom` (`com`), `map -> odom` TF, `/fusion/scan_points`, `/localizer/particles`, and `/localizer/hypotheses`.
2. Test on `bringup` with Foxglove first (stationary + hand-roll + low-speed drive) while inspecting `/fusion/scan_points` wall alignment and `/localizer/hypotheses` mode weights.
3. Connect `/localizer/hypotheses` to the information-aware MPPI controller and verify active disambiguation trajectories in `houston1` and `houston_open`.
