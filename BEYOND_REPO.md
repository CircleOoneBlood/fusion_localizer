# Beyond `fusion_localizer`: Classical & ML Advances in State Estimation

[REAL_WORLD_EKFs.md](REAL_WORLD_EKFs.md) covers the practical upgrades already inside `fusion_localizer` (information-form IEKF, Cauchy IRLS, correlation downweighting, distance fields, cross-covariance calibration, state replay, and grid-search recovery).

This companion guide covers **what comes next**: both **purely classical** breakthroughs in Kalman filtering and **machine-learning / residual** hybrids analogous to residual models in MPC/MPPI.

| Method | Family | Core Problem It Solves | What Changes vs. `fusion_localizer` |
|---|---|---|---|
| **Error-State EKF (ESKF)** | Classical | Linearization errors & angle/3D singularities | Track nominal pose on manifold; filter only small tangent-space error $\delta x$ |
| **Invariant EKF (InEKF)** | Classical | State-dependent Jacobians & fake observability | Define error via Lie-group symmetry ($\bar{X}^{-1} X$) so error dynamics are autonomous |
| **FEJ / OC-EKF** | Classical | Filter becomes overconfident along unobservable directions | Freeze Jacobian evaluation points to preserve exact observability nullspace |
| **UKF / CKF / UKF-M** | Classical | Inaccurate 1st-order Taylor expansion; painful Jacobians | Propagate deterministic sigma points ($2n+1$) through exact nonlinear $f, h$ |
| **Joseph Form & Square-Root KF** | Classical | `P` losing symmetry or positive-definiteness | Algebraic PSD update / Cholesky ($S S^T$) or $UDU^T$ propagation via QR |
| **Covariance Intersection (CI)** | Classical | Unknown cross-correlations between fused sources | Convex combination of information matrices guarantees non-divergent $P$ |
| **IMM / Gaussian Sum / Adaptive KF** | Classical | Mode switching (grip vs. slip), symmetric maps, drifting noise | Parallel regime models, multi-hypothesis Gaussians, or $\chi^2$ $Q/R$ scaling |
| **Fixed-Lag Smoothers & iSAM2** | Classical | Locked-in past linearization errors; one-way replay | Jointly optimize a sliding window (Schur marginalization) or Bayes Tree |
| **Residual Process Models** | ML | Systematic unmodeled dynamics (e.g., high-$g$ tire slip) | Add $\Delta f_\theta(x, u)$ to `predict()` (direct cousin of residual MPC/MPPI) |
| **Learned Noise / Covariance (AI-IMU)** | ML | Constant `Q`/`R` fail during aggressive turns or bumps | Predict time-varying covariances $Q_k, R_k$ while keeping physics kinematics |
| **Learned Virtual Sensors (TLIO)** | ML | Messy raw sensors lack clean analytical `h(x)` | Regress pseudo-measurements $(\hat{z}, \hat{R})$ into a standard EKF update |
| **Differentiable Filters & KalmanNet** | ML | Hand-tuning $Q, R, K$ under correlated/non-Gaussian noise | Backprop through EKF steps or replace gain $K$ with a tiny RNN |

---

## Part I — Classical Advances Beyond `fusion_localizer`

### 1. Error-State EKF (ESKF / Indirect EKF)

#### The intuition
In a "direct" or "total-state" EKF (like `fusion_localizer`), the filter holds the full state $X = [x, y, \theta, \text{bias}, \text{scale}]^T$ inside its mean and covariance, linearizing around $X$ directly. That works cleanly in 2D (`SE(2)`), though you still have to remember `wrap_angle()` and `state_difference()`. In 3D (`SE(3)`), Euler angles hit gimbal lock and quaternions have 4 numbers for 3 degrees of freedom (making 4×4 quaternion covariances singular).

An **Error-State EKF** splits the state in two:
1. **Nominal state $\hat{X}$:** Integrated cleanly with exact nonlinear kinematics on the manifold (never added to linearly).
2. **Error state $\delta x$:** A tiny vector in the local tangent space ($\mathbb{R}^3$ for 2D pose error, $\mathbb{R}^6$ for 3D pose error) representing $X = \hat{X} \oplus \delta x$.

Because $\delta x$ is always centered around **zero** (and reset to zero after each measurement update injects it back into $\hat{X}$), second-order cross-terms in $\delta x$ are tiny, linearizations stay accurate, and rotations never suffer singularities.

**Intuition & Further Reading:**
- [Quaternion kinematics for the error-state Kalman filter (Joan Solà)](https://arxiv.org/abs/1711.02508) — The standard tutorial deriving ESKF from scratch and explaining why filtering the small error state beats filtering total states.

---

### 2. Invariant EKF (InEKF)

#### The problem it fixes
In a standard EKF, the error Jacobian $F$ depends on the *current estimated pose* $\hat{X}$ (for example, `F[X, THETA]` in [`ekf.py`](fusion_localizer/ekf.py#L55) depends on `mid`). If your initial heading estimate is off by 30°, `F` is evaluated at the wrong heading, coupling errors in the wrong directions. Worse, standard EKF SLAM/localization can accidentally inject spurious information into unobservable states (global position/yaw without a map), causing $P$ to shrink along directions the sensors never actually observed.

#### The intuition
If the robot's kinematics satisfy **group-affine** symmetry on a matrix Lie group (such as $SE(2)$, $SE(3)$, or $SE_2(3)$ for pose + velocity), defining the estimation error multiplicatively as a **left- or right-invariant error**:

$$\eta_L = \bar{X}^{-1} X \quad \text{or} \quad \eta_R = X \bar{X}^{-1}$$

causes the true state trajectory to **cancel out** of the linearized error dynamics! The resulting error Jacobian $A$ is **independent of the state estimate** (and even under nonlinear measurements, the filter respects the system's true observability). Practically, this gives provable local stability around *any* trajectory and dramatic robustness to bad initializations (e.g., starting 45° off in heading).

**Intuition & Further Reading:**
- [The Invariant Extended Kalman Filter as a Stable Observer (Barrau & Bonnabel)](https://arxiv.org/abs/1410.1465) — Introduces the theory and shows why invariant errors make EKF error dynamics autonomous.
- [Contact-Aided Invariant Extended Kalman Filtering for Legged Robot State Estimation (Hartley et al.)](https://arxiv.org/abs/1805.10410) — A very readable robotics application showing step-by-step how to put IMU + kinematic contact measurements into an InEKF.

---

### 3. First-Estimates Jacobian & Observability-Constrained EKF (FEJ / OC-EKF)

#### The problem it fixes
Suppose a robot has no global map (pure odometry or visual-inertial SLAM). Physically, global $(x, y, \text{yaw})$ is unobservable—shifting and rotating the whole trajectory leaves every relative measurement unchanged. Yet in a standard EKF, evaluating $F_k$ at the *updated* estimate $\hat{X}_{k|k}$ and $H_{k+1}$ at the *predicted* estimate $\hat{X}_{k+1|k}$ makes those two linearization points slightly inconsistent. That mismatch numerically breaks the nullspace of the observability matrix, so the EKF **hallucinates information about global yaw** and shrinks its yaw variance artificially.

#### The fix
- **First-Estimates Jacobian (FEJ-EKF):** Evaluate the Jacobians of a state/landmark at the **very first estimate** ever computed for it, rather than the latest updated value.
- **Observability-Constrained (OC-EKF):** Explicitly projects the Jacobians so the unobservable subspace matches the true nonlinear system's nullspace.

**Intuition & Further Reading:**
- [Observability-based Rules for Designing Consistent EKF SLAM Estimators (Huang, Mourikis, Roumeliotis)](https://people.csail.mit.edu/ganlu/research/ijrr10_huang.pdf) — Explains why standard EKFs become inconsistent via broken observability and derives the FEJ / OC-EKF fixes.

---

### 4. Sigma-Point Filters: UKF, CKF & UKF on Manifolds (UKF-M)

#### The intuition
An EKF approximates a nonlinear transformation by taking **one tangent line** at the mean (`F` and `H`). If a function curves sharply (e.g., turning rapidly over a large `dt`, or polar-to-Cartesian conversions), transforming a Gaussian through a tangent line misses the "banana-shaped" bending of the distribution.

**Sigma-point filters** (Unscented Kalman Filter / Cubature Kalman Filter) skip derivatives altogether:
1. Pick a small deterministic set of $2n + 1$ (UKF) or $2n$ (CKF) weighted sample points ("sigma points") capturing the mean and covariance $P$.
2. Pass every sigma point through the **exact nonlinear** `predict()` and `h(x)` functions.
3. Recompute the transformed mean and covariance from the resulting cloud of points.

**Pros vs. EKF:** Captures mean and covariance up to 2nd/3rd Taylor order with **zero analytical Jacobians** (great for non-differentiable physics or black-box simulators).

**Cons vs. `fusion_localizer`:** Costs $2n+1 = 11$ forward evaluations instead of 1, and in `scan_update.py` you'd lose the clean IRLS Cauchy weights inside Gauss-Newton unless combined with an iterated UKF. On Lie groups/manifolds, **UKF-M** defines sigma points in the tangent space and maps them onto the manifold via $\exp(\cdot)$.

**Intuition & Further Reading:**
- [Kalman and Bayesian Filters in Python (Roger Labbe)](https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python) — Chapters on the Unscented Kalman Filter give clear visual intuition for why transforming sigma points beats linearizing `F` and `H`.
- [A Code for Unscented Kalman Filtering on Manifolds (UKF-M) (Brossard, Barrau, Bonnabel)](https://arxiv.org/abs/2002.00878) and [github.com/CAOR-MINES-ParisTech/ukfm](https://github.com/CAOR-MINES-ParisTech/ukfm) — Extends UKF cleanly to $SO(3)$, $SE(3)$, and robotics benchmarks in Python.

---

### 5. Numerical Stability: Joseph Form & Square-Root ($S$ / $UDU^T$) Filters

#### The problem
In floating-point arithmetic, subtracting matrices in `P = (I - K H) P` (or inverting `prior_cov` and `info` repeatedly) can make `P` slightly asymmetric or even give a tiny negative eigenvalue—causing `sqrt(diag(P))` to return `NaN` or the filter to diverge. In [`scan_update.py`](fusion_localizer/scan_update.py#L183), notice the manual symmetrization `0.5 * (cov + cov.T)`.

#### Classical fixes
- **Joseph-form update:** Rewrite covariance update as:
  $$P = (I - K H) P (I - K H)^T + K R K^T$$
  This is a sum of two symmetric positive-semidefinite terms, so $P$ stays symmetric and PSD even with floating-point rounding or suboptimal gains $K$.
- **Square-root / $UDU^T$ filters:** Instead of storing $P$, store its Cholesky factor $S$ where $P = S S^T$ (or $P = U D U^T$ without square roots). Forming $P = F P F^T + Q$ **squares** the condition number of the matrix (bad when `bias` variance is $10^{-8}$ and `x` variance is $10^{1}$); square-root filters propagate $S$ directly using **QR decompositions**, halving the condition number in bits and guaranteeing $P = S S^T \succeq 0$.

**Intuition & Further Reading:**
- [State Estimation for Robotics (Timothy D. Barfoot)](https://www.cambridge.org/core/books/state-estimation-for-robotics/1A52588BF36CC12544FD098CE83307AB) — Covers Cholesky/square-root estimation and matrix numerical conditioning in state estimation.

---

### 6. Unknown Correlations: Covariance Intersection (CI)

#### The problem
`fusion_localizer` uses `effective_beams = 25.0` as an empirical scalar fix for correlated LiDAR beams. A deeper version of the same problem occurs whenever you fuse two estimates $(x_1, P_1)$ and $(x_2, P_2)$ whose errors are correlated in an **unknown** way (for example, two localizers sharing the same wheel odometry or map errors). Naive Kalman fusion assumes independence and becomes dangerously overconfident.

#### The intuition
If you plot the covariance ellipses of $P_1$ and $P_2$, any true joint covariance consistent with unknown cross-correlation must fit inside the intersection of the two ellipses. **Covariance Intersection** finds the tightest outer ellipse around that intersection using a convex combination in information space ($\omega \in [0, 1]$):

$$P_{\text{CI}}^{-1} = \omega P_1^{-1} + (1 - \omega) P_2^{-1}, \qquad P_{\text{CI}}^{-1} \hat{x}_{\text{CI}} = \omega P_1^{-1} \hat{x}_1 + (1 - \omega) P_2^{-1} \hat{x}_2$$

where $\omega$ is chosen to minimize $\det(P_{\text{CI}})$ or $\text{tr}(P_{\text{CI}})$. It is **provably consistent** (never underestimates uncertainty) no matter how correlated the two sources are.

**Intuition & Further Reading:**
- [A Non-divergent Estimation Algorithm in the Presence of Unknown Correlations (Julier & Uhlmann)](https://doi.org/10.1109/ACC.1997.609105) — Introduces Covariance Intersection with the geometric ellipse-intersection picture.

---

### 7. Multi-Model, Multi-Modal & Adaptive Classical Filters

- **Interacting Multiple Model (IMM) Filter:** Instead of one motion model with fixed `MotionNoise`, run 2–3 EKFs in parallel representing distinct physical regimes (e.g., *"high-grip cruising"* with low lateral slip noise vs. *"drifting / hard cornering"* with large lateral noise). At every step, score each model's likelihood using its measurement innovation $r_k$, update regime probabilities via a Markov transition matrix, and mix the states/covariances.
- **Gaussian Sum / Multi-Hypothesis Filters:** Maintain a small weighted mixture of $M$ Gaussian EKF hypotheses instead of one Gaussian. In symmetric hallways or identical track corners (where `search_global` in `fusion_localizer` warns *"Another pose fits almost as well"*), multiple hypotheses can survive simultaneously until a unique turn kills off the wrong modes.
- **Innovation-Based Adaptive Filtering:** Compute the empirical innovation covariance $\hat{C}_k = \frac{1}{W} \sum_{j=k-W+1}^{k} r_j r_j^T$ and compare it to the filter's predicted innovation covariance $S_k = H P H^T + R$. If $\hat{C}_k$ systematically exceeds $S_k$ (e.g., driving onto slippery epoxy or rough pavement), scale $Q$ or $R$ online to match reality.

---

### 8. Beyond Recursive Filtering: Fixed-Lag Smoothers, MSCKF & iSAM2

#### Where `fusion_localizer`'s replay stops short
When a delayed scan updates `history[k]` in [`localizer.py`](fusion_localizer/localizer.py#L151-L153), it updates step `k` and replays forward to `end`—but it never updates poses $k-1, k-2, \dots$ *behind* `k`, and once older steps fall off the 1-second buffer, their linearization errors are frozen forever.

#### Classical smoothing alternatives
- **Fixed-Lag Smoother / Sliding-Window Optimization:** Keep a window of the last $N$ poses + IMU preintegration factors + LiDAR factors in a sparse nonlinear least-squares solver (Gauss-Newton / Levenberg-Marquardt). Every scan refines *all* poses in the window jointly. When the oldest pose leaves the window, marginalize it out via the **Schur complement** so its information becomes a dense prior on the remaining window. *(In VIO, **MSCKF** uses a clever nullspace projection trick to marginalize landmark observations across a sliding pose window inside an EKF without storing landmarks in the state vector.)*
- **Incremental Factor Graphs (`iSAM2` / Bayes Trees):** Rather than re-solving a whole window or throwing away old states, maintain a **Bayes Tree** (a chordal graphical representation of the sparse QR factorization). When a new measurement arrives, `iSAM2` only updates and **fluidly re-linearizes** the specific variables whose estimates changed beyond a threshold—combining EKF speed with near-batch SLAM accuracy.

**Intuition & Further Reading:**
- [Factor Graphs for Robot Perception (Dellaert & Kaess)](https://www.cc.gatech.edu/~dellaert/pubs/Dellaert17fnt.pdf) — Best end-to-end intuitive resource on moving from Kalman filters to factor graphs, Schur-complement marginalization, and smoothing.
- [iSAM2: Incremental Smoothing and Mapping Using the Bayes Tree (Kaess et al.)](https://www.cc.gatech.edu/~dellaert/pub/Kaess12ijrr.pdf) — Explains fluid relinearization and why Bayes Trees beat fixed-linearization EKFs.

---

## Part II — ML & Residual Methods for State Estimation

Just as residual models in MPC/MPPI learn $\dot{x} = f_{\text{physics}}(x, u) + f_\theta(x, u)$ instead of throwing away rigid-body mechanics, modern learned state estimators keep the EKF/factor-graph backbone and inject learning into **four targeted places**.

### 9. Residual Process / Dynamics Models

#### The intuition (direct parallel to residual MPPI)
Keep the analytical kinematic model inside `predict()` and add a learned residual (MLP, Gaussian Process, or Neural ODE) trained to predict unmodeled velocity/acceleration errors:

$$x_{k+1} = f_{\text{kin}}(x_k, u_k) + \Delta f_\theta(x_k, u_k), \qquad F_k = \frac{\partial f_{\text{kin}}}{\partial x} + \frac{\partial (\Delta f_\theta)}{\partial x}$$

- **Tie-in to `fusion_localizer`:** Currently [`ekf.py`](fusion_localizer/ekf.py#L46-L70) assumes `sideways = omega * lever_arm` and treats all tire slip as zero-mean white noise (`MotionNoise.lateral = 0.05 m/s`). Under aggressive cornering, tire slip is systematic—a function of speed, yaw rate, and steering angle. A small residual model predicting lateral slip velocity $\Delta v_{\text{lat}}(v, \omega, \delta)$ directly lowers dead-reckoning drift between scans (and helps dramatically if IMU or LiDAR drops out).
- **Important caveat vs. MPPI:** MPPI only rolls out 1–2 seconds open-loop and resets at the next tick. An EKF integrates predictions and propagates $P$ over long horizons—if $\Delta f_\theta$ has a small bias or overfits a particular track surface, latent calibration states (`gyro_bias`, `speed_scale`) can absorb the model bias or diverge.

---

### 10. Learned Noise & Covariance Models (Residual *Uncertainty*)

#### The intuition
Often, **knowing when your physics model is wrong** is far more valuable in an EKF than tweaking the mean prediction itself.

In **AI-IMU Dead-Reckoning**, a classical Invariant EKF propagates the vehicle kinematics using rigid-body physics and pseudo-measurements (e.g., zero lateral and vertical velocity in the car frame). A compact convolutional neural network looks at raw IMU windows and outputs **dynamic covariance matrices** $R_k$ (or $Q_k$):
- On smooth straights, the network keeps lateral-velocity noise tiny (so the filter trusts zero-slip tightly).
- Over bumps or during high-$g$ drifts, the network automatically inflates the lateral-slip covariance so the filter stops trusting the no-slip constraint and relies on the gyro/accelerometer instead.

In `fusion_localizer`, this would mean replacing static [`MotionNoise`](fusion_localizer/ekf.py#L26-L33) and static `effective_beams` with state- and context-dependent covariances $Q(v, \omega)$ and $R(\text{scan})$.

**Intuition & Further Reading:**
- [AI-IMU Dead-Reckoning (Brossard, Barrau, Bonnabel)](https://arxiv.org/abs/1904.06064) and [github.com/mbrossar/ai-imu-dr](https://github.com/mbrossar/ai-imu-dr) — Combines a physics-based Invariant EKF with a learned covariance network, achieving ~1.1% drift on KITTI with IMU alone.

---

### 11. Learned Virtual Measurements + Uncertainty (Neural Measurement Networks)

#### The intuition
Sometimes raw sensors are too complex or noisy to write an analytical observation model $h(x)$ (for example, predicting 3D walking displacement from a pocket IMU, or vehicle body-slip velocity from wheel speeds, motor current, steering, and suspension vibration).

Instead of end-to-end pose regression (which drifts without bound), a neural network acts as a **calibrated pseudo-sensor** that outputs both a measurement mean $\hat{z}_k$ and its uncertainty $\hat{R}_k$ (e.g., via heteroscedastic Gaussian negative log-likelihood loss):

$$(\hat{z}_k, \hat{R}_k) = \text{NN}_\theta(\text{sensor window}_k)$$

An EKF then fuses $(\hat{z}_k, \hat{R}_k)$ via a completely standard measurement update. Because the network outputs its own uncertainty $\hat{R}_k$, the EKF automatically weights the learned measurement appropriately against physics and other sensors (like LiDAR).

**Intuition & Further Reading:**
- [TLIO: Tight Learned Inertial Odometry (Liu et al.)](https://arxiv.org/abs/2007.01867) — Classic example pairing a 3D displacement+covariance network with a tightly coupled stochastic-cloning EKF.

---

### 12. Differentiable Filters & Learned Kalman Gains

#### The intuition
Hand-tuning `MotionNoise`, `sigma`, and `effective_beams` in `config/localizer.yaml` is tedious and brittle. Two related ML approaches optimize the filter itself end-to-end against ground truth (e.g., motion capture or offline SLAM):

1. **Differentiable Filters (Backprop KF / Differentiable EKF):** Implement the EKF predict/update steps in PyTorch or JAX so gradients flow *through* the matrix solves, Jacobians, and covariances over an entire trajectory. You can then train process/measurement noise models (or residual dynamics) directly to minimize downstream pose error and NLL (negative log-likelihood) of the predicted covariance—so `P` learns to be genuinely calibrated, not optimistic.
2. **KalmanNet:** Keeps the EKF predict/update equations and known physics kinematics intact, but replaces the analytical Kalman gain computation $K_k = P H^T S^{-1}$ (which implicitly depends on unknown/non-Gaussian $Q, R$) with a compact recurrent neural network (GRU) fed by innovation differences and state deltas.

**Intuition & Further Reading:**
- [Backprop KF: Learning Discriminative Deterministic State Estimators (Haarnoja et al.)](https://arxiv.org/abs/1605.07148) — Early foundational paper showing how to backpropagate through Kalman filter steps to learn noise/measurement models end-to-end.
- [How to Train Your Differentiable Filter (Kloss, Martius, Bohg)](https://arxiv.org/abs/2012.14313) — Practical guide examining when differentiable EKF/UKF/PF training works, loss choices (MSE vs. NLL), and pitfalls.
- [KalmanNet: Neural Network Aided Kalman Filtering for Partially Known Dynamics (Revach et al.)](https://arxiv.org/abs/2107.10043) — Learns the Kalman gain directly via an RNN while preserving the physical state-space structure.

---

## Summary: What Would Actually Help an F1TENTH Localizer?

If you ask *"What is actually worth upgrading from `fusion_localizer`?"*:
1. **Highest ROI classical upgrades:**
   - **Joseph-form or square-root covariance updates** if numerical conditioning ever becomes an issue.
   - **Innovation-based $Q/R$ adaptation** (or an **IMM** with low-grip vs. high-grip regimes) for fast cornering.
   - **InEKF / ESKF** if moving from 2D (`SE(2)`) to full 3D (`SE(3)` banked tracks, ramps, pitch/roll).
2. **Highest ROI ML upgrades:**
   - **Differentiable EKF parameter/covariance tuning** (learning `MotionNoise` and `effective_beams` as functions of speed/yaw-rate by backpropagating through logged rosbags against a reference SLAM/mocap trajectory—**AI-IMU style**). Because LiDAR runs at 15 Hz, fixing *uncertainty calibration* and *tire-slip noise scaling* usually beats learning full residual pose dynamics unless you need long-horizon dead reckoning without LiDAR.
