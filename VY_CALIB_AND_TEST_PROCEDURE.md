# Lateral Velocity ($v_y$) Calibration & Test Procedure

## Prerequisites
- Ensure `fusion_localizer` is built/symlink-installed and `config/localizer.yaml` has `use_imu: true`.
- Start with `estimate_lateral_velocity: false` while recording calibration data so normal navigation is unaffected.
- Optional: import [foxglove/vy_calib_and_test.json](foxglove/vy_calib_and_test.json) in Foxglove (**Layouts -> Import from file...**) for preconfigured `map`-frame 3D view (`/initialpose` pose-estimate tool, `/fusion/scan_points`, `/fusion/path`), `/rosout` health logs, and tabs for **Steps 2–3 (IMU Calib)** and **Step 5 (Live $v_y$ Test)**.

---

## Step 1: Record a Calibration Bag (No Drifting Needed)
Use `tools/record_manual.sh` with `bringup` running and the particle filter initialized:

```bash
src/fusion_localizer/tools/record_manual.sh vy_calib
```

Perform three phases in the recorded run:
1. **Still phase (10 s)**: Leave the car flat and stationary.
2. **Drive / hand-roll phase**:
   - Drive or push the car forward through **gentle left and right turns** at ~0.5–2.0 m/s without slipping.
   - Optionally include a quick **leftward/rightward hand shove** on a smooth floor, then come to a full stop.
3. **Still phase (10 s)**: Leave the car stationary again.

---

## Step 2: Calibrate `accel_scale` (Units & Sign)
Like `gyro_scale`, `accel_scale` is hardware-specific (VESC IMU firmware units + mounting orientation) and must be verified once on the physical car.

1. **Check units (`m/s^2` vs `g`)**:
   Inspect `/sensors/imu/raw` while the car is sitting level and still:
   ```bash
   ros2 topic echo /sensors/imu/raw --once
   ```
   - `linear_acceleration.z` around `±9.81` $\rightarrow$ units are $\text{m/s}^2$ (`|accel_scale| = 1.0`).
   - `linear_acceleration.z` around `±1.0` $\rightarrow$ units are $g$'s (`|accel_scale| = 9.80665`).

2. **Check sign (`+y` must point LEFT in ROS FLU)**:
   - During a **left turn** ($\omega > 0, v_x > 0$) or a **leftward shove**, true lateral/centripetal acceleration in `base_link` (`+x` forward, `+y` left) is **positive**.
   - Compare the raw acceleration axes during left and right turns. Set `imu_accel_axis` to the raw axis that tracks lateral acceleration (default `y`). On the car in `20261202_184211_vy_calib`, raw `x` tracked signed lateral acceleration and raw `y` did not.
     - Positive in left turns $\rightarrow$ keep `accel_scale > 0` (`1.0` or `9.80665`).
     - Negative in left turns $\rightarrow$ negate `accel_scale` (`-1.0` or `-9.80665`).

---

## Step 3: Measure `initial_ay_bias` (Optional)
Even if left at `0.0`, the EKF learns `ay_bias` online within a few seconds. To get a cleaner start, compute the median of `accel_scale * linear_acceleration.<imu_accel_axis>` during the 10 s still phase and set `initial_ay_bias` in `config/localizer.yaml`.

---

## Step 4: Offline Replay Verification & Noise Tuning
Compare the 5-state baseline against the 7-state model on the recorded bag using `fusion_replay`:

```bash
# Baseline (5-state)
ros2 run fusion_localizer fusion_replay <run>/bag --map <map.yaml>

# 7-state with lateral velocity (save track to inspect column 6 = vy)
ros2 run fusion_localizer fusion_replay <run>/bag --map <map.yaml> \
  --lateral-velocity --imu-accel-axis <axis> --accel-scale <value> \
  --initial-ay-bias <bias> --save /tmp/vy_test.npz
```

Check the output:
- **`scan fit` & `within 10 cm`**: Should match or improve on the 5-state baseline.
- **`vy` (column 6 in `/tmp/vy_test.npz`)**:
  - During the still phase: near `0.0 m/s`.
  - During non-sliding slow turns: stays near `0.0 m/s` (confirms $-\omega v_x$ cancellation and `accel_scale` units/sign). If `vy` tracks $\pm 2\omega v_x$ during turns, flip `--accel-scale` sign; if off by ~10x, check $\text{m/s}^2$ vs $g$.
  - During a leftward shove: spikes positive immediately and decays back to `0` upon stopping.
- **`final ay bias`**: Settles near your still-phase median.

Tune `motion.*` in `config/localizer.yaml` if needed:
- **`vy` jitters during straight driving** (chassis/motor vibration): increase `motion.accel_y` (e.g. `0.3` $\rightarrow$ `0.6`–`1.0`).
- **`ay_bias` drifts noticeably during long corners** (chassis roll): decrease `motion.ay_bias_walk` (e.g. `0.01` $\rightarrow$ `0.002`–`0.005`).

---

## Step 5: Live Bench Tests Before High-Speed Driving
1. Set `estimate_lateral_velocity: true`, `imu_accel_axis: <axis>`, `accel_scale: <value>`, and `initial_ay_bias: <value>` in `config/localizer.yaml`. Rebuild `fusion_localizer` if the installed config is a copy.
2. Verify `publish_vy_in_laser_frame` matches your downstream controller (`false` = rear-axle `base_link` slip $v_y$; `true` = `laser` frame).
3. Start `bringup`, initialize pose in Foxglove, and monitor `/fusion/pose/odom` (`twist.twist.linear.y`) and node health logs:
   - **Standing still (2–3 s)**: `vy` settles near `0`.
   - **Hand shove left / right**: `twist.twist.linear.y` spikes `+` on leftward acceleration and `-` on rightward acceleration.
   - **Hand roll in a slow circle**: `twist.twist.linear.y` stays near `0` (verifies $-\omega v_x$ cancellation live).
   - **Rotate in place**: pivoting around the rear axle keeps `vy` near `0` (pivoting around the front/center swings the rear axle sideways, producing real nonzero rear-axle `vy`).

---

## Using `f1tenth_gym_ros` vs. Real Car
- **What you CAN test in `f1tenth_gym_ros`**:
  - End-to-end ROS 2 wiring (`estimate_lateral_velocity`, `twist.linear.y`, controller consumption).
  - High-speed cornering sideslip tracking against simulator ground-truth $v_y$ (assuming your sim setup publishes an `Imu` topic with `linear_acceleration.y` and `angular_velocity.z` on `imu_topic`, or testing `use_imu_accel: false` fallback if it does not).
- **What you CANNOT calibrate in `f1tenth_gym_ros`**:
  - `accel_scale` (VESC IMU units/mounting sign) and `initial_ay_bias`.
  - Real `motion.accel_y` (chassis/motor vibration) and `motion.ay_bias_walk` (suspension roll / floor tilt), since the simulator is planar and vibration-free.
