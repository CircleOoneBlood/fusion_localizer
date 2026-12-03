# fusion_localizer

Map-based localization for the F1TENTH car: gyro + wheel odometry predict at 50 Hz, the
LiDAR corrects against the map at 15 Hz, in a 5-state EKF on the CPU (no GPU).
Publishes the LiDAR pose like the particle filter (`nav_msgs/Odometry`), so the
controller can switch by changing its odom topic.

## Run on the car

`bringup` starts it by default (with a map_server for `/map`), using the map
`DEFAULT_MAP` of `launch/localizer.launch.py` from this package's `maps/` folder
(`map:=<name>` for another; a map only in particle_filter's `maps/` is found there; build
once after adding a map file). With the car stationary, give a rough start pose with
"Publish pose estimate" (`/initialpose`) in Foxglove. It searches a neighborhood of
about 1.5 m and 34° around the hint using the latest scan, or uses the pose as given
if there is no fresh scan or no good match. It publishes `/fusion/pose/odom`; hybrid
MPPI's `odom_topic` points there.

```bash
bringup                      # fusion localizer (default)
bringup localizer:=pf        # particle filter instead (/pf/pose/odom; MPC and lab8 MPPI need it)
bringup localize:=false      # no localization (mapping with slam)
```

Next to a running particle filter, for comparison, use the same map name as the PF:

```bash
ros2 launch fusion_localizer localizer.launch.py map:=houston1 map_server:=false init_from_topic:=/pf/pose/odom
```

Settings: `config/localizer.yaml`. The shipped config enables lateral-velocity estimation
with the calibration for this car. For other cars, see
[the calibration and test procedure](VY_CALIB_AND_TEST_PROCEDURE.md) before enabling it.
Visualization (Foxglove, frame `map`): `/fusion/pose`, `/fusion/path` (last 6 s),
`/fusion/scan_points` (LiDAR points placed with the estimated pose: on the walls = good).
Once a second it logs accepted scans, inlier share, uncertainty, gyro bias and
speed scale; it logs an error if the scans stop matching the map.

## Compare with the particle filter on a recording

```bash
ros2 run fusion_localizer fusion_replay <run>/bag --map <map.yaml>
ros2 run fusion_localizer fusion_replay <run>/bag --map <map.yaml> --offsets 0 0.025 0.05
```

Prints, for both methods on the same scans: how close the LiDAR points fall to the
map walls, heading jitter against the gyro, and unexplained sideways motion.

## Record data by hand

```bash
src/fusion_localizer/tools/record_manual.sh [LABEL]    # --help for options
```

Records IMU, odometry, LiDAR and particle filter pose: car still, drive, car still.

## How it works

| File | Role |
|---|---|
| `distance_map.py` | Map -> distance to the nearest wall and its gradient (computed once) |
| `ekf.py` | State `[x, y, yaw, gyro_bias, speed_scale]`, prediction from gyro and wheel speed |
| `scan_update.py` | Iterated EKF update: scan points should lie on walls; robust weights ignore unmapped objects |
| `localizer.py` | Short state history for delayed scans, de-skew of the 50 ms sweep, recovery search, no-IMU fallback |
| `node.py` | ROS interface |
| `replay.py` | Offline replay and comparison |

## Results so far (offline replay)

| Recording | Method | Points within 10 cm of walls | Median distance | Heading jitter |
|---|---|---|---|---|
| 2026-11-29 manual, IMU, testmap | particle filter | 79.7 % | 1.39 cm | 1.21 deg |
| | fusion | 83.4 % | 0.39 cm | 0.14 deg |
| 2026-11-25 avoid_test, no IMU, 297 s | particle filter | 90.8 % | 2.31 cm | 1.59 deg |
| | fusion (no-IMU fallback) | 88.5 % | 0.82 cm | 1.18 deg |

Scan update: about 0.5 ms per scan on the laptop.

Known limits: heading jitter is measured against the gyro, which the fusion itself
uses, so that column favours it. Without the IMU, in hard manoeuvres at 2 m/s the
steering-based yaw rate is poor: in avoid_test it lost track for about 60 s and once
recovered to a wrong place before coming back. The reported uncertainty (about 1 cm)
is likely optimistic.
