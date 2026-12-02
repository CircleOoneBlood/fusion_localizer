# Real-World EKFs: A Field Guide from `fusion_localizer`

A textbook Extended Kalman Filter (EKF) assumes instantaneous measurements, independent Gaussian noise, known landmark associations, Euclidean state vectors, and small linearizable errors. Real robots break every one of those assumptions.

This guide explains the practical techniques used in `fusion_localizer` to bridge that gap, along with intuitive explanations and external references.

| Textbook EKF Assumption | Real-World Reality | Technique Used Here |
|---|---|---|
| Scans are instantaneous snapshots | Spinning LiDAR sweeps over ~50 ms while moving | [Swept-scan motion de-skewing](fusion_localizer/localizer.py#L204-L218) |
| Measurements arrive in order with zero lag | Scans arrive after newer IMU/odom steps | [Rolling state buffer & replay](fusion_localizer/localizer.py#L136-L196) |
| One linearization step (`K = P H^T S^-1`) | Nonlinear rotation + 160+ beams per scan | [Information-form Iterated EKF (Gauss-Newton)](fusion_localizer/scan_update.py#L159-L184) |
| Clean Gaussian sensor noise | Unmapped obstacles (cones, people, legs) | [Cauchy IRLS robust weighting](fusion_localizer/scan_update.py#L168) |
| Independent measurements (`R` diagonal) | Adjacent LiDAR rays on one wall are correlated | [`effective_beams` variance scaling](fusion_localizer/scan_update.py#L163) |
| Closed-form `h(x)` to known landmarks | Only a 2D occupancy grid map exists | [Precomputed truncated distance field](fusion_localizer/distance_map.py#L64-L118) |
| Every state variable is directly observed | Gyro bias & wheel scale aren't seen by LiDAR | [Cross-covariance calibration in `P`](fusion_localizer/ekf.py#L54-L74) |
| State lives in flat $\mathbb{R}^n$ | Heading wraps at $\pm\pi$; curves bend over `dt` | [Midpoint (RK2) integration & angle wrapping](fusion_localizer/ekf.py#L44-L52) |
| Filter stays near the true state forever | Large drift leaves the map gradient basin | [Local grid-search recovery & surgical `P` reset](fusion_localizer/localizer.py#L162-L174) |

---

## 1. Swept Measurements & Motion De-skewing

### What is a "swept measurement"?
Unlike a global-shutter camera that captures every pixel at the exact same instant, a spinning 2D LiDAR fires beams sequentially as its mirror/turret rotates. On an F1TENTH car, a single scan of 811 beams takes roughly **50 ms** from the first beam to the last beam.

During those 50 ms, the car is translating and turning. At 4 m/s, the car moves **20 cm** between the first and last beam; during a sharp corner (e.g., 3 rad/s), it rotates **~8.6 degrees**. So beam 0 and beam 810 were physically measured from **different poses**—exactly like a **rolling-shutter** artifact in a smartphone camera where fast-moving vertical poles look slanted.

If you treat all 811 points as if they came from one rigid pose, straight walls look curved or sheared, and the scan won't cleanly match the flat walls on the map.

### How `fusion_localizer` fixes it
In [`on_scan()`](fusion_localizer/localizer.py#L144-L146) and [`_deskewed_points()`](fusion_localizer/localizer.py#L204-L218):
1. It computes each selected beam's individual capture timestamp relative to the end of the sweep:
   ```python
   beam_times = end_time - (len(ranges) - 1 - index) * time_increment
   ```
2. It interpolates the car's predicted pose `(x, y, heading)` from the recent trajectory history at every `beam_time` (using `np.unwrap` on heading so interpolation across $\pm\pi$ doesn't spin the wrong way).
3. It transforms each beam endpoint from where the laser was at `beam_time` into where the laser was at the single reference step `k` (`end_time`).

Now the scan behaves like an instantaneous rigid snapshot at time `t_k`.

**Intuition & Further Reading:**
- [KISS-ICP: In Defense of Point-to-Point ICP (Vizzo et al.)](https://arxiv.org/abs/2209.15397) — Section on *Point Cloud Deskewing / Motion Compensation* gives a very clear explanation of why swept LiDAR distortion breaks scan matching and how interpolating motion per point fixes it.

---

## 2. Out-of-Sequence Measurements (Delayed Sensors) & State Replay

### The problem
A textbook EKF only stores the latest `(state, cov)`. On a real robot, high-rate IMU/wheel samples (~50 Hz) keep arriving and pushing the filter forward while a LiDAR sweep is still finishing or waiting in a driver/ROS queue. By the time `on_scan()` runs with `end_time`, the filter's latest state is already in the future relative to the scan.

Applying an old measurement directly to the current pose compares where the car *was* 40 ms ago against walls around where the car *is now*—injecting systematic lag error proportional to speed.

### How `fusion_localizer` fixes it
[`Localizer`](fusion_localizer/localizer.py#L45-L196) keeps a **1.0-second rolling buffer** (`self.history`) of `Step` snapshots containing `(t, v, omega, from_gyro, dt, state, cov)`:
1. Find the historical step `k` nearest to `end_time` (`_step_nearest`).
2. Run `scan_update()` **in the past** on `history[k]`.
3. Replay all subsequent motion inputs (`k+1 ... end`) forward using [`_repredict_after(k)`](fusion_localizer/localizer.py#L193-L196).

**Why this is nice:** You get exact nonlinear EKF propagation for delayed measurements without deriving backward-time "retrodiction" math or maintaining a full factor-graph optimizer—at the minor cost of re-running a handful of cheap 5×5 `predict()` calls when a scan arrives.

---

## 3. Information-Form Iterated EKF (Gauss-Newton = MAP)

### Why textbook `K` breaks down here
A standard EKF computes the innovation covariance $S = H P_0 H^T + R$ and Kalman gain $K = P_0 H^T S^{-1}$.
- With ~160 LiDAR beams, $S$ is **160×160**, which is wasteful to build and invert when the state itself only has **5 variables**.
- Worse, a textbook EKF linearizes $h(x)$ **once** around the prior $X_0$. Because 2D rotation and map distance lookups are curved, one linear step under-rotates or overshoots when the pose error is 10–20 cm.

### The duality: EKF update as optimization
A single EKF update is algebraically identical to finding the Maximum A Posteriori (MAP) state $X$ that minimizes a weighted balance between staying near the prediction prior and fitting the measurements:

$$\min_X \; \underbrace{(X - X_0)^T P_0^{-1} (X - X_0)}_{\text{stay near predicted } X_0} + \underbrace{\sum_{i=1}^{N} w_i\, r_i(X)^2}_{\text{pull beams onto walls}}$$

Solving this nonlinear least-squares problem with **Gauss-Newton** (relinearizing `r` and `J` for up to 5 iterations) gives an **Iterated EKF (IEKF)**. Writing it in **information form** (using inverse covariance $P^{-1}$, called the *information matrix*) keeps the linear system **5×5** no matter how many beams you add:

```python
info = prior_info + J.T @ (w[:, None] * J)                  # 5x5 matrix
gradient = prior_info @ state_difference(state, prior) + J.T @ (w * r)
step = -np.linalg.solve(info, gradient)
```

Each beam's information $J_i^T w_i J_i$ simply **adds** into the 5×5 matrix `info`, and at convergence $P_{\text{post}} = \text{info}^{-1}$.

**Intuition & Further Reading:**
- [How a Kalman filter works, in pictures (Tim Babb)](https://www.bzarg.com/p/how-a-kalman-filter-works-in-pictures/) — Visual intuition for Gaussian priors, measurement likelihoods, and fusing uncertainties.
- [Kalman and Bayesian Filters in Python (Roger Labbe)](https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python) — Interactive Jupyter-notebook textbook covering intuition from Bayes filters up through EKFs.
- [Factor Graphs for Robot Perception (Dellaert & Kaess)](https://www.cc.gatech.edu/~dellaert/pubs/Dellaert17fnt.pdf) — Explains the deep equivalence between nonlinear least-squares (Gauss-Newton), information matrices, and probabilistic filtering.
- [State Estimation for Robotics (Timothy D. Barfoot)](https://www.cambridge.org/core/books/state-estimation-for-robotics/1A52588BF36CC12544FD098CE83307AB) — Derives the exact link between Gauss-Newton MAP optimization and the Iterated EKF.
- [StachnissLab Teaching / Robot Mapping (Cyrill Stachniss)](https://www.ipb.uni-bonn.de/teaching/) — Lecture slides & videos on EKFs and the Extended Information Filter (EIF).

---

## 4. Robust Loss & IRLS (Handling Unmapped Obstacles)

### Why $L_2$ fails with outliers
Standard least squares / Kalman updates assume Gaussian noise, so cost grows quadratically ($r^2$). If 140 beams hit mapped walls ($r \approx 2\text{ cm}$) and 20 beams hit an unmapped cardboard box or someone's ankles ($r \approx 40\text{ cm}$), each outlier exerts $(0.40 / 0.02)^2 = \mathbf{400\times}$ more pull than an inlier!

### Cauchy M-estimator via IRLS
Instead of squared error, [`scan_update()`](fusion_localizer/scan_update.py#L168) uses a **Cauchy (Lorentzian) robust loss**, whose derivative flattens out for large residuals. Using **Iteratively Reweighted Least Squares (IRLS)**, we don't need a special optimizer—we simply recompute per-beam weights at every Gauss-Newton iteration:

$$w_i = \frac{1}{1 + (r_i / c)^2} \cdot \frac{1}{\text{variance}}$$

- **Small error ($r_i \ll c$):** $w_i \approx 1/\text{variance}$ → behaves like a normal Gaussian EKF measurement.
- **Large error ($r_i \gg c$):** $w_i \to 0$ → the outlier beam is smoothly muted without discontinuous hard thresholds.

**Intuition & Further Reading:**
- [A General and Adaptive Robust Loss Function (Jonathan T. Barron)](https://arxiv.org/abs/1701.03077) — Great intuitive walkthrough of M-estimators, Cauchy/Lorentzian loss, and how robust losses down-weight outliers compared to $L_2$.

---

## 5. Defeating Covariance Collapse from Correlated Beams

Textbook EKFs assume measurement errors are independent across channels. With a 2D LiDAR, 5–10 neighboring beams hitting the same flat wall segment often have almost identical errors (e.g., from map discretization or wall reflectivity).

If you feed 160 correlated beams into `info = prior_info + J^T W J` pretending they are independent, `P` shrinks ~160× too fast per scan. After a few scans, `P` becomes microscopic and the EKF stops trusting new odometry/IMU data ("covariance collapse" / filter complacency).

[`scan_update()`](fusion_localizer/scan_update.py#L163) applies a simple empirical fix:

```python
variance = config.sigma ** 2 * max(1.0, len(points) / config.effective_beams)
```

This scales each beam's variance up so the whole scan contributes at most `effective_beams = 25` independent beams' worth of information. *(Even with this cap, [README.md](README.md#L76-L77) notes that the reported ~1 cm uncertainty is still somewhat optimistic because consecutive scans over time are also temporally correlated when the car is slow or stationary.)*

---

## 6. Precomputed Truncated Distance Fields (Likelihood Fields)

### Why not ray-casting or ICP?
- **Ray-casting** through an occupancy grid for 160 beams at every Gauss-Newton iteration is slow and non-differentiable at grid corners.
- **ICP** requires searching for nearest wall points on every iteration.

### How `DistanceMap` works
[`DistanceMap`](fusion_localizer/distance_map.py#L64-L118) precomputes the distance-to-nearest-wall grid and its finite-difference spatial gradients `(grad_x, grad_y)` **once** when loading the map. During tracking:
1. A beam endpoint in the laser frame is transformed into the map frame: $p_i(X) = R(\theta) q_i + [x, y]^T$.
2. `lookup()` bilinearly interpolates `distance` $r_i$ and `gradient` $\nabla d(p_i)$.
3. The chain rule gives the exact Jacobian $J_i = \nabla d(p_i) \cdot \frac{\partial p_i}{\partial X}$ in microseconds.

**Two crucial nuances:**
- **Truncation (`max_distance = 0.5 m`):** Any point > 0.5 m from a mapped wall gets `distance = 0.5` and `gradient = (0, 0)`. That automatically makes far-away unmapped obstacles harmless, *but* it means the EKF has zero gradient pull if the pose ever drifts more than 0.5 m away from walls.
- **Unsigned distance:** Because $d(p) \ge 0$ on both sides of a wall, the gradient flips sign sharply right across a thin wall's centerline.

**Intuition & Further Reading:**
- [StachnissLab Teaching / Robot Mapping](https://www.ipb.uni-bonn.de/teaching/) — Covers **Likelihood Field** range-finder models (originally from Thrun, Burgard, and Fox, *Probabilistic Robotics*, Ch. 6.4) and gradient-based scan matching.

---

## 7. Indirect Calibration via Cross-Covariance (`gyro_bias`, `speed_scale`)

Look at [`residuals()`](fusion_localizer/scan_update.py#L67-L70): columns 3 and 4 of `J` (`gyro_bias` and `speed_scale`) are **identically zero**. A static LiDAR scan cannot tell you whether your wheel encoder is 3% off or your gyro has a 0.4 deg/s bias.

Yet the filter still estimates both online because [`predict()`](fusion_localizer/ekf.py#L54-L74) propagates **off-diagonal cross-covariances** inside $P$:
- As the car drives forward, uncertainty in `speed_scale` smears covariance along the forward direction (`F[X, SCALE]`, `F[Y, SCALE]`), creating correlation between `(x, y)` and `speed_scale`.
- As time passes with `from_gyro=True`, uncertainty in `gyro_bias` creates correlation between `theta` (and lateral position via `lever_arm`) and `gyro_bias`.

When a LiDAR scan pins down `(x, y, theta)`, the prior precision $P_0^{-1}$ pulls `(gyro_bias, speed_scale)` along those off-diagonal correlations to explain *why* the car ended up ahead/behind or over/under-rotated.

**Intuition & Further Reading:**
- [Quaternion kinematics for the error-state Kalman filter (Joan Solà)](https://arxiv.org/abs/1711.02508) — Gives deep intuition for how IMU biases become observable through motion and cross-covariances even when measurements only observe pose.

---

## 8. Frame Choice, Midpoint Integration & Angle Manifold Hygiene

1. **Choosing the state frame ([ekf.py](fusion_localizer/ekf.py#L1-L12)):** Putting the `laser` frame (not rear-axle `base_link`) in the state keeps `scan_update.py` free of lever-arm transforms, while moving the lever arm (`0.27 m`) into `predict()`: rotating at yaw rate $\omega$ moves the LiDAR sideways at $\omega \cdot L$, alongside lateral tire-slip noise (`MotionNoise.lateral`).
2. **Midpoint (RK2) integration ([ekf.py:44](fusion_localizer/ekf.py#L44)):** Integrating `(x, y)` using `mid = theta + 0.5 * omega * dt` instead of `theta` avoids the systematic under-turning / curve-cutting error of Euler integration over curved trajectories.
3. **Angle wrapping (`SO(2)` manifold):** Angles live on a circle, not a line. Simply subtracting `state - prior` breaks near $\pm\pi$ (`3.13 - (-3.13) = 6.26` instead of `-0.023`). Using [`state_difference()`](fusion_localizer/scan_update.py#L74-L77) inside the Gauss-Newton gradient and `np.unwrap()` before interpolating headings keeps updates smooth across the $\pm\pi$ seam.

**Intuition & Further Reading:**
- [A micro Lie theory for state estimation in robotics (Joan Solà et al.)](https://arxiv.org/abs/1812.01537) — Explains why rotation states live on manifolds ($SO(2)/SO(3)$) rather than vector spaces, and why you need $\boxminus$ (`state_difference`) and $\boxplus$ (`wrap_angle(state + step)`) in filters and Gauss-Newton.

---

## 9. Graceful Degradation & Hybrid Recovery

Textbook filters rarely discuss what happens when a sensor dies or the filter diverges:
- **IMU dropout fallback ([localizer.py:129-135](fusion_localizer/localizer.py#L129-L135), [ekf.py:39-60](fusion_localizer/ekf.py#L39-L60)):** When IMU messages are older than `0.2 s`, `Localizer` switches to steering-based yaw rate (`from_gyro=False`), inflates `yaw_rate` process noise (`0.2 rad/s`), and **zeroes `F[:, BIAS]`** so sloppy steering estimates don't corrupt the learned gyro bias.
- **Escaping local minima ([`_recover`](fusion_localizer/localizer.py#L162-L174)):** Because the truncated `0.5 m` distance field cannot pull the car back from large drift, 3 rejected scans trigger a coarse local grid search (`search_nearby`). When a good pose is found, it **zeroes the pose covariance and pose-to-calibration cross-covariances** (`cov[:3, :] = cov[:, :3] = 0`) and resets pose uncertainty to `(10 cm, 10 cm, 0.05 rad)` while preserving the learned variances of `gyro_bias` and `speed_scale`—preventing a bad prior from dragging the recovered pose back into the ditch.
