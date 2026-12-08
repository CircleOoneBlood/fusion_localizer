"""Run the localizer on a recorded bag and compare it with the particle filter.

    ros2 run fusion_localizer fusion_replay <bag dir> --map <map.yaml>
    ros2 run fusion_localizer fusion_replay <bag dir> --map <map.yaml> --offsets 0 0.02 0.04

Needs only rosbag2_py (source ROS); no nodes run, so results are repeatable.
The localizer starts from the first particle filter pose. Metrics, on the same scans:
  scan fit      median distance of the LiDAR points to the nearest wall [cm] and the
                share of points within 10 cm, using each method's pose at the scan time
  heading jitter  RMS difference between each method's heading change and the
                gyro (or odometry) heading change over 0.1 s [deg]
  sideways slip   RMS sideways velocity of the LiDAR beyond what turning explains [m/s]
"""
import argparse
import math
from pathlib import Path
import time

import numpy as np

from .distance_map import DistanceMap
from .localizer import Localizer, LocalizerConfig
from .loop_closure import LoopClosureConfig
from .map_export import export_nav2_map
from .pose_graph import PoseGraphConfig
from .slam_localizer import SlamLocalizer
from .submap import SubmapConfig

TOPICS = ('/sensors/imu/raw', '/odom', '/scan', '/pf/pose/odom')


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def stamp_of(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def read_bag(path, imu_accel_axis='y'):
    """All messages of TOPICS in recording order, as plain numbers."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    bag_path = Path(path)
    if bag_path.is_file():
        storage = 'mcap' if bag_path.suffix == '.mcap' else 'sqlite3'
    else:
        storage = 'mcap' if any(f.suffix == '.mcap' for f in bag_path.iterdir()) else 'sqlite3'
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag_path), storage_id=storage),
                rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    reader.set_filter(rosbag2_py.StorageFilter(topics=[t for t in TOPICS if t in types]))
    events, scan_info = [], None
    while reader.has_next():
        topic, data, _ = reader.read_next()
        msg = deserialize_message(data, get_message(types[topic]))
        t = stamp_of(msg)
        if topic == '/sensors/imu/raw':
            events.append((t, 'gyro', (msg.angular_velocity.z,
                                       getattr(msg.linear_acceleration, imu_accel_axis))))
        elif topic == '/odom':
            events.append((t, 'wheel', (msg.twist.twist.linear.x, msg.twist.twist.angular.z)))
        elif topic == '/scan':
            scan_info = (msg.angle_min, msg.angle_increment, msg.time_increment)
            events.append((t, 'scan', np.asarray(msg.ranges, np.float32)))
        else:
            p = msg.pose.pose
            events.append((t, 'pf', (p.position.x, p.position.y, yaw_of(p.orientation))))
    if scan_info is None:
        raise RuntimeError(f'No /scan messages found in bag {bag_path}; available topics: {sorted(types)}')
    events.sort(key=lambda e: e[0])
    return events, scan_info


def run(events, scan_info, dmap, config):
    """Feed the localizer; returns its live output and per-scan statistics."""
    loc = Localizer(dmap, config)
    angle_min, angle_increment, time_increment = scan_info
    out, scans, timing = [], [], []
    for t, kind, value in events:
        if kind == 'pf' and not loc.initialized:
            x, y, yaw = value
            loc.initialize(t, x - config.lidar_offset * math.cos(yaw),
                           y - config.lidar_offset * math.sin(yaw), yaw)
        elif kind == 'gyro':
            if isinstance(value, tuple):
                loc.on_gyro(t, *value)
            else:
                loc.on_gyro(t, value)
        elif kind == 'wheel':
            loc.on_wheel(t, *value)
        elif kind == 'scan':
            start = time.perf_counter()
            result = loc.on_scan(t, value, angle_min, angle_increment, time_increment)
            if result is not None:
                timing.append(time.perf_counter() - start)
                scans.append((t, result.accepted, result.inlier_ratio, result.median_residual,
                              result.iterations))
        if loc.initialized and kind in ('gyro', 'wheel') and (not out or loc.time > out[-1][0]):
            out.append((loc.time, *loc.state))
    return np.array(out), np.array(scans), np.array(timing)


def pose_at(track, t):
    """Interpolated x, y, heading of a (time, x, y, heading, ...) track."""
    heading = np.unwrap(track[:, 3])
    return np.column_stack([np.interp(t, track[:, 0], track[:, i]) for i in (1, 2)]
                           + [np.interp(t, track[:, 0], heading)])


def scan_fit(track, scan_events, scan_info, dmap, max_range=10.0, lidar_offset=0.0):
    """Median wall distance [m] and share of points within 10 cm, over all scans."""
    angle_min, angle_increment, _ = scan_info
    times = np.array([e[0] for e in scan_events])
    keep = (times >= track[0, 0]) & (times <= track[-1, 0])
    poses = pose_at(track, times[keep])
    distances = []
    for (_, _, ranges), (x, y, th) in zip([e for e, k in zip(scan_events, keep) if k], poses):
        r = ranges.astype(np.float64)
        valid = np.isfinite(r) & (r > 0.15) & (r < max_range)
        lx = x + lidar_offset * math.cos(th)
        ly = y + lidar_offset * math.sin(th)
        a = angle_min + np.flatnonzero(valid) * angle_increment + th
        points = np.column_stack((lx + r[valid] * np.cos(a), ly + r[valid] * np.sin(a)))
        distances.append(dmap.lookup(points)[0])
    d = np.concatenate(distances)
    return float(np.median(d)), float(np.mean(d < 0.10))


def jitter(track, rate_t, rate, lever_arm, window=0.1):
    """RMS heading-change error vs the reference yaw rate, and RMS unexplained sideways speed."""
    t = np.arange(track[0, 0], track[-1, 0] - window, window)
    p0, p1 = pose_at(track, t), pose_at(track, t + window)
    fine = np.arange(track[0, 0], track[-1, 0], 0.005)
    integral = np.concatenate(([0.0], np.cumsum(np.interp(fine[:-1], rate_t, rate) * 0.005)))
    reference = np.interp(t + window, fine, integral) - np.interp(t, fine, integral)
    heading_error = (p1[:, 2] - p0[:, 2]) - reference
    d = p1[:, :2] - p0[:, :2]
    sideways = (-np.sin(p0[:, 2]) * d[:, 0] + np.cos(p0[:, 2]) * d[:, 1]) / window
    turning = reference / window * lever_arm
    return (math.degrees(float(np.sqrt(np.mean(heading_error ** 2)))),
            float(np.sqrt(np.mean((sideways - turning) ** 2))))


def report(events, scan_info, dmap, config, out, scans, timing):
    pf = np.array([(t, *v) for t, k, v in events if k == 'pf'])
    pf = pf[pf[:, 0] >= out[0, 0]]
    scan_events = [e for e in events if e[1] == 'scan']
    gyro = np.array([(t, (v[0] if isinstance(v, tuple) else v) * config.gyro_scale)
                     for t, k, v in events if k == 'gyro'])
    if len(gyro):
        rate_t, rate, reference = gyro[:, 0], gyro[:, 1] - np.median(gyro[:50, 1]), 'gyro'
    else:
        wheel = np.array([(t, v[1]) for t, k, v in events if k == 'wheel'])
        rate_t, rate, reference = wheel[:, 0], wheel[:, 1], 'odometry'
    rows = []
    for name, track, lidar_offset, lever in (
            ('particle filter', pf, 0.0, config.com_offset + config.lidar_offset),
            ('fusion', out, config.lidar_offset, config.com_offset)):
        median, inliers = scan_fit(track, scan_events, scan_info, dmap, lidar_offset=lidar_offset)
        heading, sideways = jitter(track, rate_t, rate, lever)
        rows.append((name, median * 100, inliers * 100, heading, sideways))
    print(f'{"":16s} {"scan fit":>10s} {"within":>8s} {"heading jitter":>15s} {"sideways":>10s}')
    print(f'{"":16s} {"median cm":>10s} {"10 cm":>8s} {"vs " + reference + " deg":>15s} {"m/s":>10s}')
    for name, *values in rows:
        print(f'{name:16s} {values[0]:10.2f} {values[1]:7.1f}% {values[2]:15.3f} {values[3]:10.3f}')
    accepted = scans[:, 1].mean() * 100 if len(scans) else 0
    vy_summary = (f', final vy {out[-1, 6]:+.2f} m/s ay bias {out[-1, 7]:+.3f} m/s^2'
                  if config.estimate_lateral_velocity else '')
    print(f'fusion: {len(scans)} scans, {accepted:.0f}% accepted, inlier ratio median '
          f'{np.median(scans[:, 2]) * 100:.0f}%, scan update {np.mean(timing) * 1e3:.2f} ms mean / '
          f'{np.percentile(timing, 95) * 1e3:.2f} ms p95, final gyro bias '
          f'{math.degrees(out[-1, 4]):+.3f} deg/s, speed scale {out[-1, 5]:.3f}{vy_summary}, '
          f'yaw input: {"gyro" if len(gyro) else "odometry (no IMU in the bag)"}')
    return rows


def run_slam(
    events,
    scan_info,
    config,
    submap_config=SubmapConfig(),
    graph_config=PoseGraphConfig(),
    loop_config=LoopClosureConfig(),
    export_prefix=None,
):
    """Feed SlamLocalizer synchronously; returns track, scan stats, scan timings, and slam instance."""
    slam = SlamLocalizer(
        config=config,
        submap_config=submap_config,
        graph_config=graph_config,
        loop_config=loop_config,
    )
    angle_min, angle_increment, time_increment = scan_info
    out, scans, timing = [], [], []
    for t, kind, value in events:
        if kind == 'gyro':
            if isinstance(value, tuple):
                slam.on_gyro(t, *value)
            else:
                slam.on_gyro(t, value)
        elif kind == 'wheel':
            slam.on_wheel(t, *value)
        elif kind == 'scan':
            start = time.perf_counter()
            result = slam.on_scan(t, value, angle_min, angle_increment, time_increment)
            if result is not None:
                timing.append(time.perf_counter() - start)
                scans.append((t, result.accepted, result.inlier_ratio, result.median_residual,
                              result.iterations))
        if slam.initialized and kind in ('gyro', 'wheel') and (not out or slam.time > out[-1][0]):
            out.append((slam.time, *slam.state))

    yaml_path = None
    if export_prefix is not None and slam.worker is not None:
        polished = slam.worker.pose_graph.batch_polish()
        _, yaml_path = export_nav2_map(
            slam.all_submaps_snapshot(), polished, export_prefix, submap_config, config.lidar_offset,
        )
    return np.array(out), np.array(scans), np.array(timing), slam, yaml_path


def report_slam(config, out, scans, timing, slam, yaml_path=None):
    accepted = scans[:, 1].mean() * 100 if len(scans) else 0.0
    inlier_med = np.median(scans[:, 2]) * 100 if len(scans) else 0.0
    vy_summary = (f', final vy {out[-1, 6]:+.2f} m/s ay bias {out[-1, 7]:+.3f} m/s^2'
                  if config.estimate_lateral_velocity and len(out) else '')
    lc_count = slam.worker.loop_closures if slam.worker is not None else 0
    print(f'slam: {len(scans)} scans, {accepted:.0f}% accepted, inlier ratio median {inlier_med:.0f}%, '
          f'submaps {len(slam._submaps)}, loop closures {lc_count}, '
          f'on_scan {np.mean(timing) * 1e3:.2f} ms mean / {np.percentile(timing, 95) * 1e3:.2f} ms p95, '
          f'final gyro bias {math.degrees(out[-1, 4]):+.3f} deg/s, speed scale {out[-1, 5]:.3f}{vy_summary}')
    if yaml_path is not None:
        print(f'exported Nav2 map: {yaml_path}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('bag')
    parser.add_argument('--map', help='nav2 map YAML the bag was recorded in (required unless --slam)')
    parser.add_argument('--slam', action='store_true', help='run EKF-submap + GTSAM SLAM instead of static-map localization')
    parser.add_argument('--save-map', help='output prefix for exported .pgm/.yaml in --slam mode')
    parser.add_argument('--no-loop-closure', action='store_true', help='disable loop closure in --slam mode')
    parser.add_argument('--offsets', type=float, nargs='*', default=[0.0],
                        help='LiDAR time offsets to try [s]')
    parser.add_argument('--no-imu', action='store_true', help='ignore the IMU in the bag')
    parser.add_argument('--lateral-velocity', action='store_true',
                        help='enable 7-state lateral velocity and ay_bias estimation')
    parser.add_argument('--imu-accel-axis', choices=('x', 'y', 'z'), default='y',
                        help='raw IMU axis aligned with lateral acceleration (default: y)')
    parser.add_argument('--accel-scale', type=float, default=1.0,
                        help='signed IMU acceleration scale to m/s^2 (default: 1.0)')
    parser.add_argument('--initial-ay-bias', type=float, default=0.0,
                        help='initial lateral acceleration bias in m/s^2 (default: 0.0)')
    parser.add_argument('--save', help='write the fusion track to this .npz')
    args = parser.parse_args(argv)

    if not args.slam and not args.map:
        parser.error('--map is required unless --slam is specified')

    events, scan_info = read_bag(args.bag, args.imu_accel_axis)
    if args.no_imu:
        events = [e for e in events if e[1] != 'gyro']
    dmap = DistanceMap.from_yaml(args.map) if args.map else None
    for offset in args.offsets:
        config = LocalizerConfig(lidar_time_offset=offset,
                                 estimate_lateral_velocity=args.lateral_velocity,
                                 accel_scale=args.accel_scale,
                                 initial_ay_bias=args.initial_ay_bias)
        print(f'\n== {args.bag}  LiDAR time offset {offset * 1e3:.0f} ms')
        if args.slam:
            out, scans, timing, slam, yaml_path = run_slam(
                events, scan_info, config,
                loop_config=LoopClosureConfig(enabled=not args.no_loop_closure),
                export_prefix=args.save_map,
            )
            report_slam(config, out, scans, timing, slam, yaml_path)
        else:
            out, scans, timing = run(events, scan_info, dmap, config)
            report(events, scan_info, dmap, config, out, scans, timing)
        if args.save:
            np.savez(args.save, track=out, scans=scans)


def slam_main(argv=None):
    import sys
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    main(['--slam', *raw_argv])


if __name__ == '__main__':
    main()
