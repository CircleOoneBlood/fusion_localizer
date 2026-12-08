# Alternate (Markov) Localizer — Inputs & Outputs Reference

This document specifies the ROS 2 topics, TF frames, map files, configuration parameters, and offline interfaces available to an alternate localizer (such as a grid-based Markov localizer) designed to run alongside or drop into `fusion_localizer`'s role on the F1TENTH car.

---

## 1. Coordinate Frames & Extrinsics

| Frame | Role | Relationship / Notes |
|---|---|---|
| `map` | Global fixed frame (`frame_id`) | Origin and orientation defined by `<map>.yaml` (`origin: [x, y, yaw]`, `yaw == 0` assumed by [distance_map.py](../fusion_localizer/distance_map.py#L46-L48)). |
| `odom` | Continuous odometry frame (`odom_frame`) | Connected via `map -> odom` published by the localizer (like AMCL), completing `map -> odom -> base_link -> laser`. |
| `base_link` | Vehicle rear axle | `com` sits `com_offset` (`0.17` m in [localizer.yaml](../config/localizer.yaml#L25)) ahead of `base_link`. |
| `com` | Vehicle Center of Mass (`child_frame_id`) | Target pose & twist frame published by `fusion_localizer` on `/fusion/pose/odom`. |
| `laser` | 2D LiDAR optical frame (`laser_frame`) | Sits `lidar_offset` (`0.10` m in [localizer.yaml](../config/localizer.yaml#L24)) ahead of `com` (`0.27` m ahead of `base_link`). |

**Important drop-in detail:** `fusion_localizer` reports the **`com`** pose in `map`, whereas the existing `particle_filter` (`/pf/pose/odom`) reports the **`laser`** pose (`lidar_offset` ahead along vehicle `+x`). Downstream controllers (e.g., hybrid MPPI) and replay comparisons ([replay.py](../fusion_localizer/replay.py#L75-L76), [node.py](../fusion_localizer/node.py#L176-L177)) account for this via `child_frame_id` and `lidar_offset`.

---

## 2. Inputs

### 2.1 Static Map

A Markov localizer needs the static occupancy grid to define the state space (free cells) and the observation likelihood model (wall distance / ray casting).

- **File-based map (recommended for startup & offline replay):**
  - Passed via ROS parameter `map_yaml` (resolved by [localizer.launch.py](../launch/localizer.launch.py#L30-L39) from `fusion_localizer/maps/` or `particle_filter/maps/`).
  - Format: Nav2 `<name>.yaml` + `<name>.pgm` (`P5` binary or `P2` ASCII).
  - YAML fields ([distance_map.py](../fusion_localizer/distance_map.py#L38-L61)): `image`, `resolution` (e.g. `0.050` m/cell), `origin` (`[x, y, 0]`), `negate`, `occupied_thresh` (default `0.65`), `free_thresh` (default `0.196`).
- **Topic-based map (optional alternative):**
  - `/map` (`nav_msgs/OccupancyGrid`), published by `nav2_map_server` when launched with `map_server:=true`.

### 2.2 Motion / Prediction Inputs

Recorded rates and preflight thresholds in [record_manual.sh](../tools/record_manual.sh#L100-L105):

| Topic | Type | Typical Rate | Fields Used | Notes & Calibration |
|---|---|---|---|---|
| `/odom` (`odom_topic`) | `nav_msgs/Odometry` | ~50 Hz ($\ge 40$ Hz) | `header.stamp`, `twist.twist.linear.x` ($v$, m/s), `twist.twist.angular.z` ($\omega_{\text{odom}}$, rad/s) | Longitudinal wheel speed. $\omega_{\text{odom}}$ (steering-based) serves as yaw-rate fallback if IMU is disabled or timed out (`imu_timeout: 0.2` s). |
| `/sensors/imu/raw` (`imu_topic`) | `sensor_msgs/Imu` | ~50 Hz ($\ge 40$ Hz) | `header.stamp`, `angular_velocity.z`, `linear_acceleration.<imu_accel_axis>` | Optional (`use_imu`). Raw gyro `angular_velocity.z` is in deg/s on the VESC (`gyro_scale = pi/180`), with resting bias `initial_gyro_bias = 0.0072` rad/s. On the current car ([localizer.yaml](../config/localizer.yaml#L16-L18)), lateral accel is on axis `'x'` in $g$'s (`accel_scale = 9.80665`, `initial_ay_bias = 0.608` m/s²). |

**Additional motion-related topics available on the car (recorded in bags by [record_manual.sh](../tools/record_manual.sh#L80-L85), unused by `fusion_localizer`):**
- `/sensors/imu` (`sensor_msgs/Imu`) — filtered IMU stream (if published by hardware stack).
- `/sensors/core` — VESC telemetry.
- `/sensors/servo_position_command`, `/commands/servo/position`, `/commands/motor/speed` — low-level actuator commands.
- `/ackermann_cmd`, `/drive`, `/teleop`, `/joy` — high-level drive/steering commands (usable as control inputs $u_t$ in an Ackermann motion model).

### 2.3 Observation Input (LiDAR)

| Topic | Type | Typical Rate | Fields Used | Notes |
|---|---|---|---|---|
| `/scan` (`scan_topic`) | `sensor_msgs/LaserScan` | ~15 Hz ($\ge 12$ Hz) | `header.stamp`, `ranges`, `angle_min`, `angle_increment`, `time_increment` | ~811 beams, ~50 ms sweep. Per-beam timestamp is `end_time - (len(ranges) - 1 - i) * time_increment` where `end_time = stamp - lidar_time_offset` ([localizer.py](../fusion_localizer/localizer.py#L210-L221)). Valid range defaults: `0.15` m to `10.0` m. |

### 2.4 Initialization & Hint Inputs

| Topic / Mode | Type | QoS Depth | Semantics |
|---|---|---|---|
| `/initialpose` | `geometry_msgs/PoseWithCovarianceStamped` | 1 | Manual pose hint (e.g., Foxglove "Publish pose estimate"). In [node.py](../fusion_localizer/node.py#L127-L128), node clock (`_now()`) is used rather than `msg.header.stamp` due to laptop/car clock offset; transforms from `msg.header.frame_id` into `map` if needed. For Markov localization, this can seed a Gaussian prior over the belief grid (using `msg.pose.covariance` or a configured prior) instead of discarding global mass—or reset the grid around the hint. |
| `init_from_topic` (e.g., `/pf/pose/odom`, default `''` in YAML) | `nav_msgs/Odometry` | 1 | Optional: takes the first message on that topic to initialize, adjusting by `-lidar_offset` if `child_frame_id == laser_frame`. |
| Global auto-init (`auto_init: true`) | — | — | Naturally supported by Markov localization: initialize with a uniform prior over all free cells in `<map>.pgm` and let `/scan` updates concentrate probability mass. |

### 2.5 TF Inputs (Optional)

- `odom -> laser` via `tf2_ros.Buffer` ([node.py](../fusion_localizer/node.py#L287-L291)): required only if `publish_tf: true` to compute the `map -> odom` correction transform.
- `laser -> <frame>` via `tf2_ros.Buffer` ([node.py](../fusion_localizer/node.py#L165-L169)): used if `/initialpose` arrives in a non-`map` vehicle frame other than `com` or `laser`.

---

## 3. Outputs

### 3.1 Primary Localization Output (Controller Interface)

| Topic | Type | Rate | Semantics |
|---|---|---|---|
| `/fusion/pose/odom` (or configurable `output_topic`) | `nav_msgs/Odometry` | ~50 Hz (each prediction step) | Drop-in pose/twist stream for controllers (e.g., hybrid MPPI `odom_topic`). |

Required `nav_msgs/Odometry` fields ([node.py](../fusion_localizer/node.py#L257-L276)):
- `header.stamp`: timestamp of the current state estimate (car/sensor clock).
- `header.frame_id`: `'map'` (`frame_id`).
- `child_frame_id`: `'com'` (`child_frame_id`).
- `pose.pose.position.{x, y}` and `pose.pose.orientation.{z, w}`: 2D pose $(x, y, \theta)$ in `map`.
- `pose.covariance`: 6×6 row-major matrix with the 3×3 $(x, y, \text{yaw})$ covariance at indices `[0, 1, 5]`.
  - *Markov note:* With a discrete $(x, y, \theta)$ belief grid, $(x, y, \theta)$ and its covariance can be extracted either from the **weighted mean/covariance around the MAP mode** (to avoid averaging two symmetric hallway modes into a wall) or from the full belief when unimodal.
- `twist.twist.linear.x`: forward speed (`m/s`).
- `twist.twist.linear.y`: CoM lateral velocity (`m/s`, optional; set when lateral velocity is estimated).
- `twist.twist.angular.z`: yaw rate (`rad/s`).

### 3.2 TF Broadcast

| Transform | Type | Rate | Semantics |
|---|---|---|---|
| `map -> odom` | `geometry_msgs/TransformStamped` | 20 Hz (`0.05` s timer) | Published when `publish_tf: true` ([node.py](../fusion_localizer/node.py#L283-L307)). Computed so `map -> odom -> laser` equals the estimated `laser` pose (`com` shifted by `+lidar_offset`). Stamped `odom_laser.header.stamp + 0.05` s (`transform_tolerance`). |

### 3.3 Visualization & Diagnostics (Foxglove / RViz)

Existing visualization topics in `frame_id` (`map`):

| Topic | Type | Rate | Purpose |
|---|---|---|---|
| `/fusion/pose` | `geometry_msgs/PoseStamped` | ~50 Hz | Current estimated pose arrow. |
| `/fusion/path` | `nav_msgs/Path` | 10 Hz | Trailing `300` poses (~6 s at 50 Hz). |
| `/fusion/scan_points` | `sensor_msgs/PointCloud2` | ~15 Hz (on scan) | Used LiDAR endpoints transformed into `map` at the estimated pose (walls alignment check). |
| `/rosout` | `rcl_interfaces/msg/Log` | Periodic (`log_period: 30.0` s) + events | Health stats and lost / recovery / init events. |

**Optional Markov-specific visualization outputs:**
- **2D marginal belief grid (`nav_msgs/OccupancyGrid` or `sensor_msgs/PointCloud2`):** Marginalize $P(x, y, \theta)$ over $\theta$ (e.g., $\max_\theta P$ or $\sum_\theta P$) to display multimodal uncertainty across symmetric corridors in Foxglove.
- **Top-$K$ pose hypotheses (`geometry_msgs/PoseArray`):** Useful for seeing competing modes before symmetry is broken.

---

## 4. Offline Replay & Benchmarking Interface

[replay.py](../fusion_localizer/replay.py) benchmarks localizers directly against recorded MCAP/sqlite3 rosbags without running ROS nodes, using the topics:
- `/sensors/imu/raw`
- `/odom`
- `/scan`
- `/pf/pose/odom` (reference baseline)

If the alternate localizer exposes a pure-Python core matching the callback contract in [localizer.py](../fusion_localizer/localizer.py#L1-L11):
- `initialize(t, x, y, theta)` / `initialize_global(t, ranges, angle_min, angle_increment)`
- `on_gyro(t, raw_rate, raw_ay=None)`
- `on_wheel(t, v, omega_odom)`
- `on_scan(stamp, ranges, angle_min, angle_increment, time_increment)`

then it can be plugged directly into `fusion_replay` to evaluate **scan fit** (median wall distance and fraction within 10 cm), **heading jitter** vs. gyro, **unexplained sideways slip**, and **compute time per scan**.

---

## 5. Practical Notes for a Markov / Grid Localizer on This Car

1. **Discretization vs. Map & Control Needs:**
   - The maps (e.g., [agh_hallway.yaml](../maps/agh_hallway.yaml)) are `0.05` m/cell. A coarse-to-fine or sub-cell refined Markov grid (or a continuous-output wrapper around a discrete 3D $(x, y, \theta)$ grid) matters if the downstream controller (`odom_topic`) expects smooth 50 Hz poses rather than 5 cm staircase jumps.
2. **Dead-Reckoning Rate vs. Grid Updates:**
   - Prediction updates arrive at ~50 Hz (`/odom` + `/sensors/imu/raw`). Propagating a full 3D probability grid at 50 Hz is unnecessary if odometry/gyro is integrated continuously between scans (15 Hz) and applied as a single $( \Delta x, \Delta y, \Delta \theta )$ motion step per scan—while still publishing the 50 Hz interpolated pose on `output_topic`.
3. **Mode Extraction for `Odometry`:**
   - During global localization or kidnapped-robot recovery in symmetric corridors, the grid belief will be multimodal. Publishing the MAP mode's local mean/covariance (rather than the global grid mean) prevents sending the controller an impossible average pose inside a wall.
4. **Configuration & Calibration Reuse:**
   - Keep car-specific sensor constants (`lidar_offset`, `com_offset`, `gyro_scale`, `initial_gyro_bias`, `imu_accel_axis`, `accel_scale`, `lidar_time_offset`) configurable in `config/*.yaml` so the alternate localizer works on the same calibration without code edits.
