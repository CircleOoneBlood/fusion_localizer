"""Closed-loop sensor simulator for diagnosing fusion_localizer behavior on real maps.

Generates a smooth ground-truth CoM trajectory in a nav2 map, synthesizes noisy
IMU (gyro + lateral accel), wheel odometry, and swept/instantaneous LiDAR scans,
feeds them to Localizer under configurable initialization modes and prior errors,
and records/plots position error, covariance, and scan acceptance over time.

Example:
    python -m fusion_localizer.sim --map maps/agh_hallway.yaml --error-x 2.0 --mode near
"""
import argparse
from dataclasses import dataclass, field, fields, replace
import math
from pathlib import Path

import numpy as np
import yaml

from .distance_map import DistanceMap, free_cells, occupied_cells
from .ekf import THETA, X, Y, wrap_angle
from .localizer import Localizer, LocalizerConfig
from .loop_closure import LoopClosureConfig
from .map_export import export_nav2_map
from .pose_graph import PoseGraphConfig
from .search import SearchConfig
from .se2 import pose_between, pose_compose
from .slam_localizer import SlamLocalizer
from .submap import SubmapConfig


DEFAULT_TRAJECTORIES = {
    'agh_hallway': [
        (2.49, -6.99),
        (2.49, -4.99),
        (2.49, -2.99),
        (2.49, -0.99),
        (2.49, 1.01),
        (1.84, 2.91),
        (1.84, 4.91),
        (1.84, 6.91),
        (1.79, 8.91),
        (1.69, 10.91),
        (1.59, 12.91),
        (1.49, 14.91),
        (0.44, 16.66),
        (0.29, 18.01),
    ],
    'houston1': [
        (-9.0, -9.0), (-7.95, -9.0), (-6.95, -9.0), (-5.95, -9.2),
        (-5.0, -9.6), (-4.1, -9.1), (-3.9, -8.1), (-3.9, -7.1),
        (-3.15, -6.35), (-2.4, -5.6), (-1.65, -4.85), (-0.75, -4.35),
        (0.25, -4.35), (1.25, -4.35), (2.25, -4.35), (3.25, -4.35),
        (4.05, -3.75), (4.75, -2.95), (4.75, -1.95), (5.15, -1.0),
        (5.9, -0.25), (6.65, 0.5), (7.4, 1.25), (8.4, 1.45),
        (9.4, 1.45), (10.4, 1.45), (11.4, 1.45), (12.4, 1.45), (13.0, 1.0),
    ],
    'houston_open': [
        (-12.98, 8.01),
        (-10.98, 8.01),
        (-8.98, 8.01),
        (-6.98, 8.01),
        (-5.08, 8.76),
        (-3.08, 8.76),
        (-1.08, 8.41),
        (0.77, 7.56),
        (2.62, 6.71),
        (4.47, 5.86),
        (6.32, 5.06),
        (8.17, 4.21),
        (9.92, 3.11),
        (11.02, 2.01),
    ],
}


@dataclass(frozen=True)
class SimWorld:
    name: str
    occupied: np.ndarray
    free: np.ndarray
    resolution: float
    origin: np.ndarray
    distance_map: DistanceMap


@dataclass(frozen=True)
class SimConfig:
    dt: float = 0.02                 # 50 Hz IMU / wheel odometry
    scan_period: float = 0.06        # ~16.7 Hz LiDAR
    sweep_duration: float = 0.05     # 50 ms swept LiDAR scan
    standstill_time: float = 0.5     # stationary wait at start [s]
    cruise_speed: float = 1.5        # [m/s]
    n_beams: int = 811
    angle_min: float = -2.356
    angle_increment: float = 0.0058172
    max_range: float = 10.0
    range_noise: float = 0.015       # [m]
    gyro_noise: float = 0.003        # [rad/s]
    accel_noise: float = 0.15        # [m/s^2]
    wheel_noise: float = 0.02        # [m/s]
    odom_omega_noise: float = 0.02   # [rad/s]
    true_gyro_bias: float = 0.010    # [rad/s]
    true_speed_scale: float = 1.03   # true_speed / wheel_speed
    true_ay_bias: float = 0.62       # [m/s^2]
    seed: int = 0


@dataclass(frozen=True)
class TruthTrajectory:
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    theta: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    omega: np.ndarray
    ay: np.ndarray

    def pose_at(self, query_t):
        """Interpolate CoM pose (x, y, theta) at scalar or array timestamps."""
        heading = np.unwrap(self.theta)
        x = np.interp(query_t, self.t, self.x)
        y = np.interp(query_t, self.t, self.y)
        th = wrap_angle(np.interp(query_t, self.t, heading))
        if np.ndim(query_t) == 0:
            return np.array([float(x), float(y), float(th)])
        return np.column_stack((x, y, th))


@dataclass(frozen=True)
class ScanEvent:
    t: float
    ranges: np.ndarray
    angle_min: float
    angle_increment: float
    time_increment: float


@dataclass(frozen=True)
class SensorStream:
    gyro: list
    wheel: list
    scans: list


@dataclass(frozen=True)
class InitRecord:
    mode: str
    prior_pose: np.ndarray
    started_pose: np.ndarray
    search_fit: float
    search_found: bool


@dataclass
class SimulationResult:
    map_name: str
    init: InitRecord
    truth: TruthTrajectory
    est_times: np.ndarray
    est_states: np.ndarray
    est_stds: np.ndarray
    scan_log: np.ndarray          # (M, 6): t, accepted, inlier_ratio, median_res, rejected_streak, recoveries
    lost: bool
    initial_error_xy: float
    initial_error_theta: float
    final_error_xy: float
    final_error_theta: float
    mean_error_last_2s: float
    accepted_rate: float


@dataclass
class SlamSimulationResult:
    map_name: str
    loop_enabled: bool
    start_pose: np.ndarray
    truth: TruthTrajectory
    est_times: np.ndarray
    est_states: np.ndarray
    est_stds: np.ndarray
    scan_log: np.ndarray
    num_submaps: int
    num_loop_closures: int
    mean_ate_xy: float
    max_ate_xy: float
    final_ate_xy: float
    final_ate_theta: float
    mean_scan_ms: float
    p95_scan_ms: float
    exported_wall_median_cm: float | None = None
    exported_wall_inlier_10cm: float | None = None


def load_world(map_yaml, max_distance=0.5):
    """Load map occupancy, free mask, and precomputed DistanceMap."""
    path = Path(map_yaml)
    occupied, resolution, origin = occupied_cells(path)
    free = free_cells(path)
    dmap = DistanceMap.from_yaml(path, max_distance=max_distance)
    return SimWorld(path.stem, occupied, free, resolution, origin, dmap)


def _load_dataclass_params(base, params, prefix=''):
    updates = {}
    for f in fields(base):
        val = getattr(base, f.name)
        key = prefix + f.name
        if hasattr(val, '__dataclass_fields__'):
            updates[f.name] = _load_dataclass_params(val, params, f'{key}.')
        elif key in params:
            updates[f.name] = type(val)(params[key])
    return replace(base, **updates)


def load_car_config(config_yaml='config/localizer.yaml'):
    """Build LocalizerConfig from a ROS parameter YAML file."""
    data = yaml.safe_load(Path(config_yaml).read_text())
    params = data.get('fusion_localizer', {}).get('ros__parameters', {})
    return _load_dataclass_params(LocalizerConfig(), params)


def load_slam_configs(config_yaml='config/localizer.yaml'):
    """Load (SubmapConfig, PoseGraphConfig, LoopClosureConfig) from a ROS parameter YAML file."""
    data = yaml.safe_load(Path(config_yaml).read_text())
    params = data.get('fusion_localizer', {}).get('ros__parameters', {})
    return (
        _load_dataclass_params(SubmapConfig(), params, 'slam.'),
        _load_dataclass_params(PoseGraphConfig(), params, 'graph.'),
        _load_dataclass_params(LoopClosureConfig(), params, 'loop.'),
    )


def _resample_and_smooth_path(waypoints, ds=0.02, smooth_radius_m=0.6):
    pts = np.asarray(waypoints, dtype=np.float64)
    diffs = np.diff(pts, axis=0)
    seg_len = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(seg_len)))
    s_grid = np.arange(0.0, cum[-1] + 1e-9, ds)
    px = np.interp(s_grid, cum, pts[:, 0])
    py = np.interp(s_grid, cum, pts[:, 1])

    half = max(1, int(round(smooth_radius_m / ds)))
    kernel = np.hanning(2 * half + 1)
    kernel /= kernel.sum()
    pad_x = np.pad(px, half, mode='edge')
    pad_y = np.pad(py, half, mode='edge')
    sx = np.convolve(pad_x, kernel, mode='valid')
    sy = np.convolve(pad_y, kernel, mode='valid')
    sx[0], sy[0] = pts[0]
    sx[-1], sy[-1] = pts[-1]
    return sx, sy


def generate_trajectory(waypoints, sim_config, com_offset=0.17, world=None):
    """Generate a smooth CoM trajectory with initial standstill followed by driving."""
    sx, sy = _resample_and_smooth_path(waypoints)
    step_s = np.hypot(np.diff(sx), np.diff(sy))
    arc = np.concatenate(([0.0], np.cumsum(step_s)))
    total_len = arc[-1]

    dt = sim_config.dt
    ramp = 0.5
    v_cruise = sim_config.cruise_speed
    # Distance covered during linear ramp-up is 0.5 * v_cruise * ramp.
    ramp_dist = 0.5 * v_cruise * ramp
    cruise_time = max(0.0, (total_len - ramp_dist) / v_cruise)
    drive_time = ramp + cruise_time
    total_time = sim_config.standstill_time + drive_time

    t = np.arange(0.0, total_time + 1e-9, dt)
    s = np.zeros_like(t)
    vx = np.zeros_like(t)
    for i, ti in enumerate(t):
        drive_t = ti - sim_config.standstill_time
        if drive_t <= 0.0:
            s[i], vx[i] = 0.0, 0.0
        elif drive_t < ramp:
            vx[i] = v_cruise * (drive_t / ramp)
            s[i] = 0.5 * vx[i] * drive_t
        else:
            vx[i] = v_cruise
            s[i] = ramp_dist + v_cruise * (drive_t - ramp)
    s = np.clip(s, 0.0, total_len)

    x = np.interp(s, arc, sx)
    y = np.interp(s, arc, sy)
    dx_ds = np.gradient(sx, arc)
    dy_ds = np.gradient(sy, arc)
    path_theta = np.unwrap(np.arctan2(dy_ds, dx_ds))
    theta = wrap_angle(np.interp(s, arc, path_theta))

    # Derivative of unwrapped heading along time gives yaw rate.
    theta_unwrapped = np.unwrap(theta)
    omega = np.gradient(theta_unwrapped, dt)
    vy = com_offset * omega
    ay = np.gradient(vy, dt) + omega * vx

    if world is not None:
        d, _ = world.distance_map.lookup(np.column_stack((x, y)))
        if np.any(d < 0.25):
            raise ValueError(f'Simulated trajectory passes too close to walls (min clearance {d.min():.2f} m)')

    return TruthTrajectory(t, x, y, theta, vx, vy, omega, ay)


def cast_scan(occupied, origin, resolution, laser_poses, angles, max_range=10.0, chunk=32):
    """Vectorized 2D LiDAR raycast against an occupancy grid with chunked early exit."""
    step = 0.5 * resolution
    steps = np.arange(0.0, max_range + step, step)
    poses = np.broadcast_to(np.asarray(laser_poses, dtype=np.float64), (len(angles), 3))
    world_angles = poses[:, 2] + angles
    ca, sa = np.cos(world_angles), np.sin(world_angles)
    px0, py0 = poses[:, 0], poses[:, 1]
    ox, oy = origin
    rows, cols = occupied.shape
    occ_flat = np.ascontiguousarray(occupied).ravel()
    ranges = np.full(len(angles), max_range + 1.0, dtype=np.float64)
    active = np.arange(len(angles))
    for s0 in range(0, len(steps), chunk):
        if not len(active):
            break
        st = steps[s0:s0 + chunk]
        ci = np.floor((px0[active, None] + ca[active, None] * st[None, :] - ox) / resolution).astype(np.int32)
        ri = np.floor((py0[active, None] + sa[active, None] * st[None, :] - oy) / resolution).astype(np.int32)
        inside = (ci >= 0) & (ri >= 0) & (ci < cols) & (ri < rows)
        hit = inside & occ_flat[np.where(inside, ri * cols + ci, 0)]
        has_hit = np.any(hit, axis=1)
        if np.any(has_hit):
            ranges[active[has_hit]] = st[np.argmax(hit[has_hit], axis=1)]
            active = active[~has_hit]
    return ranges


def _laser_poses_for_scan(truth, stamp, angles, time_increment, lidar_offset):
    if time_increment <= 0.0:
        pose = truth.pose_at(stamp)
        return np.array([pose[0] + lidar_offset * math.cos(pose[2]),
                         pose[1] + lidar_offset * math.sin(pose[2]),
                         pose[2]])
    beam_times = stamp - (len(angles) - 1 - np.arange(len(angles))) * time_increment
    beam_times = np.clip(beam_times, truth.t[0], truth.t[-1])
    poses = truth.pose_at(beam_times)
    return np.column_stack((
        poses[:, 0] + lidar_offset * np.cos(poses[:, 2]),
        poses[:, 1] + lidar_offset * np.sin(poses[:, 2]),
        poses[:, 2],
    ))


def simulate_sensors(world, truth, loc_config, sim_config, clutter_ratio=0.0):
    """Synthesize noisy gyro/accel, wheel odometry, and LiDAR scan streams."""
    rng = np.random.default_rng(sim_config.seed)
    angles = sim_config.angle_min + np.arange(sim_config.n_beams) * sim_config.angle_increment
    time_inc = sim_config.sweep_duration / max(1, sim_config.n_beams - 1) if sim_config.sweep_duration > 0 else 0.0

    gyro, wheel, scans = [], [], []
    next_scan = 0.0
    for i, ti in enumerate(truth.t):
        v_wheel = truth.vx[i] / sim_config.true_speed_scale + rng.normal(0.0, sim_config.wheel_noise)
        omega_odom = truth.omega[i] + rng.normal(0.0, sim_config.odom_omega_noise)
        wheel.append((float(ti), float(v_wheel), float(omega_odom)))

        raw_gyro = (truth.omega[i] + sim_config.true_gyro_bias
                    + rng.normal(0.0, sim_config.gyro_noise)) / loc_config.gyro_scale
        raw_ay = (truth.ay[i] + sim_config.true_ay_bias
                  + rng.normal(0.0, sim_config.accel_noise)) / loc_config.accel_scale
        gyro.append((float(ti), float(raw_gyro), float(raw_ay)))

        if ti + 1e-9 >= next_scan:
            laser_poses = _laser_poses_for_scan(truth, float(ti), angles, time_inc, loc_config.lidar_offset)
            ranges = cast_scan(world.occupied, world.origin, world.resolution,
                               laser_poses, angles, sim_config.max_range)
            hit = ranges <= sim_config.max_range
            ranges[hit] = np.clip(ranges[hit] + rng.normal(0.0, sim_config.range_noise, hit.sum()),
                                  0.05, sim_config.max_range)
            if clutter_ratio > 0.0 and np.any(hit):
                clutter = hit & (rng.random(len(ranges)) < clutter_ratio)
                ranges[clutter] = np.maximum(0.25, ranges[clutter] * rng.uniform(0.35, 0.75, clutter.sum()))
            scans.append(ScanEvent(float(ti), ranges, sim_config.angle_min,
                                   sim_config.angle_increment, time_inc))
            next_scan += sim_config.scan_period

    return SensorStream(gyro, wheel, scans)


def _initialize_localizer(loc, truth, sensors, init_mode, init_error, wide_std_xy=2.5, wide_std_theta=0.5):
    t0 = float(truth.t[0])
    prior = np.array([truth.x[0] + init_error[0],
                      truth.y[0] + init_error[1],
                      wrap_angle(truth.theta[0] + init_error[2])])
    first_scan = sensors.scans[0]
    if init_mode == 'direct':
        loc.initialize(t0, *prior)
        return InitRecord(init_mode, prior, loc.state[:3].copy(), float('nan'), False)
    if init_mode == 'direct_wide':
        loc.initialize(t0, *prior, std_xy=wide_std_xy, std_theta=wide_std_theta)
        return InitRecord(init_mode, prior, loc.state[:3].copy(), float('nan'), False)
    if init_mode == 'near':
        state, fit, found = loc.initialize_near(
            t0, prior[0], prior[1], prior[2],
            first_scan.ranges, first_scan.angle_min, first_scan.angle_increment)
        return InitRecord(init_mode, prior, state[:3].copy(), float(fit), bool(found))
    if init_mode == 'delayed_near':
        loc.queue_initial_pose(*prior)
        return InitRecord(init_mode, prior, prior.copy(), float('nan'), False)
    if init_mode == 'global':
        found = loc.initialize_global(
            t0, first_scan.ranges, first_scan.angle_min, first_scan.angle_increment)
        if found is None:
            loc.initialize(t0, *prior)
            return InitRecord(init_mode, prior, loc.state[:3].copy(), 0.0, False)
        best, fit, _ = found
        loc.initialize(t0, best[0], best[1], best[2], std_xy=0.1, std_theta=0.05)
        return InitRecord(init_mode, prior, loc.state[:3].copy(), float(fit), True)
    raise ValueError(f'Unknown init_mode: {init_mode}')


def _step_localizer(loc, sensors):
    scan_idx = 0
    est_times, est_states, est_stds, scan_log = [], [], [], []
    for (_, v_w, om_w), (ti, raw_g, raw_ay) in zip(sensors.wheel, sensors.gyro):
        loc.on_wheel(ti, v_w, om_w)
        loc.on_gyro(ti, raw_g, raw_ay)
        while scan_idx < len(sensors.scans) and sensors.scans[scan_idx].t <= ti + 1e-9:
            sc = sensors.scans[scan_idx]
            res = loc.on_scan(sc.t, sc.ranges, sc.angle_min, sc.angle_increment, sc.time_increment)
            if res is not None:
                scan_log.append((sc.t, float(res.accepted), res.inlier_ratio,
                                 res.median_residual, float(loc.rejected_in_a_row), float(loc.recoveries)))
            scan_idx += 1
        if loc.initialized:
            est_times.append(loc.time)
            est_states.append(loc.state.copy())
            est_stds.append(np.sqrt(np.diag(loc.cov)))
    return (np.asarray(est_times), np.asarray(est_states), np.asarray(est_stds),
            np.asarray(scan_log) if scan_log else np.zeros((0, 6)))


def _build_result(world, truth, init_record, loc, est_times, est_states, est_stds, scan_log):
    true_poses = truth.pose_at(est_times)
    xy_err = np.hypot(est_states[:, X] - true_poses[:, 0], est_states[:, Y] - true_poses[:, 1])
    th_err = np.abs(wrap_angle(est_states[:, THETA] - true_poses[:, 2]))
    tail = est_times >= est_times[-1] - 2.0
    t0_pose = truth.pose_at(float(truth.t[0]))
    init_err_xy = float(math.hypot(init_record.started_pose[0] - t0_pose[0],
                                   init_record.started_pose[1] - t0_pose[1]))
    init_err_th = float(abs(wrap_angle(init_record.started_pose[2] - t0_pose[2])))
    return SimulationResult(
        map_name=world.name,
        init=init_record,
        truth=truth,
        est_times=est_times,
        est_states=est_states,
        est_stds=est_stds,
        scan_log=scan_log,
        lost=loc.lost,
        initial_error_xy=init_err_xy,
        initial_error_theta=init_err_th,
        final_error_xy=float(xy_err[-1]),
        final_error_theta=float(th_err[-1]),
        mean_error_last_2s=float(np.mean(xy_err[tail])),
        accepted_rate=float(np.mean(scan_log[:, 1])) if len(scan_log) else 0.0,
    )


def run_simulation(world, loc_config=None, sim_config=None, waypoints=None,
                   init_mode='near', init_error=(2.0, 0.0, 0.0),
                   wide_std_xy=2.5, wide_std_theta=0.5,
                   truth=None, sensors=None):
    """Run one closed-loop simulation and return errors, states, and scan logs."""
    loc_config = loc_config or load_car_config()
    sim_config = sim_config or SimConfig()
    if truth is None:
        if waypoints is None:
            if world.name not in DEFAULT_TRAJECTORIES:
                raise ValueError(f'No default trajectory for map {world.name}; pass waypoints')
            waypoints = DEFAULT_TRAJECTORIES[world.name]
        truth = generate_trajectory(waypoints, sim_config, com_offset=loc_config.com_offset, world=world)
    if sensors is None:
        sensors = simulate_sensors(world, truth, loc_config, sim_config)
    loc = Localizer(world.distance_map, loc_config)
    init_record = _initialize_localizer(loc, truth, sensors, init_mode, init_error,
                                        wide_std_xy=wide_std_xy, wide_std_theta=wide_std_theta)
    if init_mode == 'delayed_near' and sensors.scans:
        # Drop the t=0 scan so the initial pose sits queued until the next scan arrives.
        sensors = SensorStream(sensors.gyro, sensors.wheel, sensors.scans[1:])
    est_times, est_states, est_stds, scan_log = _step_localizer(loc, sensors)
    if init_mode == 'delayed_near' and loc.initialized:
        init_record = replace(init_record, started_pose=est_states[0, :3].copy(), search_found=True)
    return _build_result(world, truth, init_record, loc, est_times, est_states, est_stds, scan_log)


def run_kidnap_simulation(world, pre_waypoints, post_waypoints, loc_config=None,
                          sim_config=None, stationary_post=False):
    """Track pre_waypoints cleanly, then teleport physical car to post_waypoints mid-run."""
    loc_config = loc_config or load_car_config()
    sim_config = sim_config or SimConfig()
    truth1 = generate_trajectory(pre_waypoints, sim_config, com_offset=loc_config.com_offset, world=world)
    sens1 = simulate_sensors(world, truth1, loc_config, sim_config)

    sim_post = replace(sim_config, standstill_time=6.0 if stationary_post else 0.2,
                       cruise_speed=0.0 if stationary_post else sim_config.cruise_speed,
                       seed=sim_config.seed + 1)
    truth2_raw = generate_trajectory(post_waypoints, sim_post, com_offset=loc_config.com_offset, world=world)
    t_offset = float(truth1.t[-1]) + sim_config.dt
    truth2 = TruthTrajectory(
        truth2_raw.t + t_offset, truth2_raw.x, truth2_raw.y, truth2_raw.theta,
        truth2_raw.vx, truth2_raw.vy, truth2_raw.omega, truth2_raw.ay)
    sens2_raw = simulate_sensors(world, truth2_raw, loc_config, sim_post)
    sens2 = SensorStream(
        [(t + t_offset, g, ay) for t, g, ay in sens2_raw.gyro],
        [(t + t_offset, v, om) for t, v, om in sens2_raw.wheel],
        [replace(sc, t=sc.t + t_offset) for sc in sens2_raw.scans],
    )

    truth = TruthTrajectory(
        np.concatenate((truth1.t, truth2.t)),
        np.concatenate((truth1.x, truth2.x)),
        np.concatenate((truth1.y, truth2.y)),
        np.concatenate((truth1.theta, truth2.theta)),
        np.concatenate((truth1.vx, truth2.vx)),
        np.concatenate((truth1.vy, truth2.vy)),
        np.concatenate((truth1.omega, truth2.omega)),
        np.concatenate((truth1.ay, truth2.ay)),
    )
    sensors = SensorStream(sens1.gyro + sens2.gyro, sens1.wheel + sens2.wheel, sens1.scans + sens2.scans)
    loc = Localizer(world.distance_map, loc_config)
    init_record = _initialize_localizer(loc, truth1, sens1, 'near', (0.3, -0.2, 0.0))
    est_times, est_states, est_stds, scan_log = _step_localizer(loc, sensors)
    return _build_result(world, truth, init_record, loc, est_times, est_states, est_stds, scan_log)


def run_crash_simulation(world, waypoints, loc_config=None, sim_config=None,
                         crash_time=4.0, spin_duration=1.5, spin_speed=1.5, yaw_kick=2.0):
    """Track cleanly, then freeze the physical car during wheel spin + yaw impulse before resuming."""
    loc_config = loc_config or load_car_config()
    sim_config = sim_config or SimConfig()
    truth_base = generate_trajectory(waypoints, sim_config, com_offset=loc_config.com_offset, world=world)
    n_crash = int(round(spin_duration / sim_config.dt))
    k_split = int(np.searchsorted(truth_base.t, crash_time))
    # Hold physical pose fixed during the crash while injecting wheel spin and yaw impulse.
    t_hold = truth_base.t[k_split] + np.arange(1, n_crash + 1) * sim_config.dt
    hold_x = np.full(n_crash, truth_base.x[k_split])
    hold_y = np.full(n_crash, truth_base.y[k_split])
    hold_th = np.full(n_crash, truth_base.theta[k_split])
    zeros = np.zeros(n_crash)
    truth = TruthTrajectory(
        np.concatenate((truth_base.t[:k_split + 1], t_hold, truth_base.t[k_split + 1:] + spin_duration)),
        np.concatenate((truth_base.x[:k_split + 1], hold_x, truth_base.x[k_split + 1:])),
        np.concatenate((truth_base.y[:k_split + 1], hold_y, truth_base.y[k_split + 1:])),
        np.concatenate((truth_base.theta[:k_split + 1], hold_th, truth_base.theta[k_split + 1:])),
        np.concatenate((truth_base.vx[:k_split + 1], zeros, truth_base.vx[k_split + 1:])),
        np.concatenate((truth_base.vy[:k_split + 1], zeros, truth_base.vy[k_split + 1:])),
        np.concatenate((truth_base.omega[:k_split + 1], zeros, truth_base.omega[k_split + 1:])),
        np.concatenate((truth_base.ay[:k_split + 1], zeros, truth_base.ay[k_split + 1:])),
    )
    sensors = simulate_sensors(world, truth, loc_config, sim_config)
    # Corrupt wheel speed and gyro during the crash window.
    t_start, t_end = float(truth_base.t[k_split]), float(truth_base.t[k_split] + spin_duration)
    wheel = [(t, spin_speed if t_start < t <= t_end else v, om) for t, v, om in sensors.wheel]
    gyro = [(t, g + (yaw_kick / loc_config.gyro_scale if t_start < t <= t_start + 0.3 else 0.0), ay)
            for t, g, ay in sensors.gyro]
    corrupted = SensorStream(gyro, wheel, sensors.scans)

    loc = Localizer(world.distance_map, loc_config)
    init_record = _initialize_localizer(loc, truth, corrupted, 'near', (0.3, -0.2, 0.0))
    est_times, est_states, est_stds, scan_log = _step_localizer(loc, corrupted)
    return _build_result(world, truth, init_record, loc, est_times, est_states, est_stds, scan_log)


def multilap_waypoints(map_name: str, laps: int = 2) -> list[tuple[float, float]]:
    """Build a smooth out-and-back multi-lap waypoint sequence on `map_name`."""
    if map_name not in DEFAULT_TRAJECTORIES:
        raise ValueError(f'No default trajectory for map {map_name}')
    base = list(DEFAULT_TRAJECTORIES[map_name])
    wps = list(base)
    for lap in range(1, laps):
        seq = list(reversed(base[:-1])) if lap % 2 == 1 else list(base[1:])
        wps.extend(seq)
    return wps


def evaluate_exported_map(world: SimWorld, yaml_path: str | Path, start_pose: np.ndarray) -> tuple[float, float]:
    """Compare exported Nav2 .pgm/.yaml occupied cells against `world.distance_map`."""
    occ, res, origin = occupied_cells(yaml_path)
    r_i, c_i = np.nonzero(occ)
    if len(r_i) == 0:
        return float('nan'), 0.0
    pts_slam = np.column_stack(((c_i + 0.5) * res + origin[0], (r_i + 0.5) * res + origin[1]))
    c, s = math.cos(float(start_pose[2])), math.sin(float(start_pose[2]))
    pts_world = np.column_stack((
        c * pts_slam[:, 0] - s * pts_slam[:, 1] + start_pose[0],
        s * pts_slam[:, 0] + c * pts_slam[:, 1] + start_pose[1],
    ))
    dists = world.distance_map.lookup_distance(pts_world)
    return float(np.median(dists) * 100.0), float(np.mean(dists < 0.10))


def run_slam_simulation(
    world: SimWorld,
    loc_config: LocalizerConfig | None = None,
    sim_config: SimConfig | None = None,
    submap_config: SubmapConfig | None = None,
    graph_config: PoseGraphConfig | None = None,
    loop_config: LoopClosureConfig | None = None,
    waypoints=None,
    laps: int = 2,
    truth: TruthTrajectory | None = None,
    sensors: SensorStream | None = None,
    export_prefix: str | Path | None = None,
) -> SlamSimulationResult:
    """Run closed-loop SlamLocalizer on a synthetic multi-lap trajectory and evaluate ATE & map."""
    import time

    loc_config = loc_config or load_car_config()
    sim_config = sim_config or SimConfig()
    submap_config = submap_config or SubmapConfig()
    graph_config = graph_config or PoseGraphConfig()
    loop_config = loop_config or LoopClosureConfig()

    if truth is None:
        wps = waypoints if waypoints is not None else multilap_waypoints(world.name, laps=laps)
        truth = generate_trajectory(wps, sim_config, com_offset=loc_config.com_offset, world=world)
    if sensors is None:
        sensors = simulate_sensors(world, truth, loc_config, sim_config)

    slam = SlamLocalizer(
        config=loc_config,
        submap_config=submap_config,
        graph_config=graph_config,
        loop_config=loop_config,
    )

    scan_idx = 0
    est_times, est_states, est_stds, scan_log, scan_times_ms = [], [], [], [], []
    for (_, v_w, om_w), (ti, raw_g, raw_ay) in zip(sensors.wheel, sensors.gyro):
        slam.on_wheel(ti, v_w, om_w)
        slam.on_gyro(ti, raw_g, raw_ay)
        while scan_idx < len(sensors.scans) and sensors.scans[scan_idx].t <= ti + 1e-9:
            sc = sensors.scans[scan_idx]
            t0 = time.perf_counter()
            res = slam.on_scan(sc.t, sc.ranges, sc.angle_min, sc.angle_increment, sc.time_increment)
            dt_ms = (time.perf_counter() - t0) * 1e3
            if res is not None:
                scan_times_ms.append(dt_ms)
                scan_log.append((sc.t, float(res.accepted), res.inlier_ratio,
                                 res.median_residual, float(slam.rejected_in_a_row), float(slam.recoveries)))
            scan_idx += 1
        if slam.initialized:
            est_times.append(slam.time)
            est_states.append(slam.state.copy())
            est_stds.append(np.sqrt(np.diag(slam.cov)))

    est_times_arr = np.asarray(est_times)
    est_states_arr = np.asarray(est_states)
    est_stds_arr = np.asarray(est_stds)
    scan_log_arr = np.asarray(scan_log) if scan_log else np.zeros((0, 6))

    start_pose = truth.pose_at(float(truth.t[0]))
    true_world = truth.pose_at(est_times_arr)
    true_slam = np.array([pose_between(start_pose, p) for p in true_world])
    xy_err = np.hypot(est_states_arr[:, X] - true_slam[:, 0], est_states_arr[:, Y] - true_slam[:, 1])
    th_err = np.abs(wrap_angle(est_states_arr[:, THETA] - true_slam[:, 2]))

    wall_med_cm = None
    wall_inlier = None
    if export_prefix is not None and slam.worker is not None:
        polished = slam.worker.pose_graph.batch_polish()
        submaps = slam.all_submaps_snapshot()
        _, yaml_path = export_nav2_map(
            submaps, polished, export_prefix, submap_config, loc_config.lidar_offset,
        )
        # Verify exported YAML loads cleanly via DistanceMap.from_yaml()
        _ = DistanceMap.from_yaml(yaml_path, max_distance=submap_config.max_wall_distance)
        wall_med_cm, wall_inlier = evaluate_exported_map(world, yaml_path, start_pose)

    return SlamSimulationResult(
        map_name=world.name,
        loop_enabled=loop_config.enabled,
        start_pose=start_pose,
        truth=truth,
        est_times=est_times_arr,
        est_states=est_states_arr,
        est_stds=est_stds_arr,
        scan_log=scan_log_arr,
        num_submaps=len(slam._submaps),
        num_loop_closures=slam.worker.loop_closures if slam.worker is not None else 0,
        mean_ate_xy=float(np.mean(xy_err)),
        max_ate_xy=float(np.max(xy_err)),
        final_ate_xy=float(xy_err[-1]),
        final_ate_theta=float(th_err[-1]),
        mean_scan_ms=float(np.mean(scan_times_ms)) if scan_times_ms else 0.0,
        p95_scan_ms=float(np.percentile(scan_times_ms, 95)) if scan_times_ms else 0.0,
        exported_wall_median_cm=wall_med_cm,
        exported_wall_inlier_10cm=wall_inlier,
    )


def plot_simulation(world, result, out_path, title=None):
    """Plot trajectory on map, position error + std, and scan inlier ratio over time."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    true_poses = result.truth.pose_at(result.est_times)
    xy_err = np.hypot(result.est_states[:, X] - true_poses[:, 0],
                      result.est_states[:, Y] - true_poses[:, 1])
    th_err_deg = np.degrees(np.abs(wrap_angle(result.est_states[:, THETA] - true_poses[:, 2])))
    std_xy = np.hypot(result.est_stds[:, X], result.est_stds[:, Y])

    fig = plt.figure(figsize=(14, 6.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], hspace=0.35, wspace=0.25)

    ax_map = fig.add_subplot(gs[:, 0])
    ox, oy = world.origin
    h, w = world.occupied.shape
    extent = [ox, ox + w * world.resolution, oy, oy + h * world.resolution]
    bg = np.where(world.occupied, 0.1, np.where(world.free, 0.96, 0.72))
    ax_map.imshow(bg, origin='lower', extent=extent, cmap='gray', vmin=0, vmax=1)
    ax_map.plot(result.truth.x, result.truth.y, 'g-', lw=2.0, label='True CoM')
    ax_map.plot(result.est_states[:, X], result.est_states[:, Y], 'r--', lw=1.8, label='EKF estimate')
    ax_map.scatter([result.init.prior_pose[0]], [result.init.prior_pose[1]],
                   marker='x', s=90, c='blue', zorder=6, label='Given prior')
    ax_map.scatter([result.init.started_pose[0]], [result.init.started_pose[1]],
                   marker='o', s=65, facecolors='none', edgecolors='orange', lw=2, zorder=6,
                   label='Started pose')
    xs = np.concatenate((result.truth.x, result.est_states[:, X], [result.init.prior_pose[0]]))
    ys = np.concatenate((result.truth.y, result.est_states[:, Y], [result.init.prior_pose[1]]))
    pad = 4.0
    ax_map.set_xlim(xs.min() - pad, xs.max() + pad)
    ax_map.set_ylim(ys.min() - pad, ys.max() + pad)
    ax_map.set_aspect('equal')
    ax_map.set_xlabel('x [m]')
    ax_map.set_ylabel('y [m]')
    ax_map.set_title(title or f'{result.map_name} ({result.init.mode})')
    ax_map.legend(loc='best', fontsize=8)

    ax_err = fig.add_subplot(gs[0, 1])
    ax_err.plot(result.est_times, xy_err, 'r-', lw=1.8, label='XY error [m]')
    ax_err.plot(result.est_times, std_xy, 'b--', lw=1.3, label='EKF std_xy [m]')
    ax_err.set_ylabel('Position error / std [m]')
    ax_err.grid(True, alpha=0.3)
    ax_err.legend(loc='upper right', fontsize=8)
    ax_err2 = ax_err.twinx()
    ax_err2.plot(result.est_times, th_err_deg, color='purple', alpha=0.6, lw=1.1, label='Yaw err [deg]')
    ax_err2.set_ylabel('Yaw error [deg]', color='purple')

    ax_scan = fig.add_subplot(gs[1, 1])
    if len(result.scan_log):
        st = result.scan_log[:, 0]
        acc = result.scan_log[:, 1] > 0.5
        inliers = result.scan_log[:, 2] * 100.0
        ax_scan.plot(st, inliers, 'k-', lw=1.0, alpha=0.6)
        ax_scan.scatter(st[acc], inliers[acc], c='green', s=18, label='Accepted')
        ax_scan.scatter(st[~acc], inliers[~acc], c='red', s=22, marker='x', label='Rejected')
        ax_scan.axhline(30.0, color='gray', ls=':', lw=1.0, label='min_inlier_ratio (30%)')
    ax_scan.set_xlabel('Time [s]')
    ax_scan.set_ylabel('Scan inliers [%]')
    ax_scan.set_ylim(-5, 105)
    ax_scan.grid(True, alpha=0.3)
    ax_scan.legend(loc='best', fontsize=8)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--map', default='maps/agh_hallway.yaml')
    parser.add_argument('--config', default='config/localizer.yaml')
    parser.add_argument('--mode', choices=('near', 'delayed_near', 'direct', 'direct_wide', 'global'), default='near')
    parser.add_argument('--error-x', type=float, default=2.0)
    parser.add_argument('--error-y', type=float, default=0.0)
    parser.add_argument('--error-deg', type=float, default=0.0)
    parser.add_argument('--wide-std-xy', type=float, default=2.5)
    parser.add_argument('--no-map-prior', action='store_true', help='disable Option 4 MAP prior/ellipsoid')
    parser.add_argument('--no-ray-consistency', action='store_true', help='disable Option 4 ray check')
    parser.add_argument('--no-option4', action='store_true', help='disable all Option 4 features (Option 3 only)')
    parser.add_argument('--plot', help='optional path to write a diagnostic PNG plot')
    args = parser.parse_args(argv)

    world = load_world(args.map)
    loc_cfg = load_car_config(args.config)
    use_prior = not (args.no_map_prior or args.no_option4)
    use_ray = not (args.no_ray_consistency or args.no_option4)
    loc_cfg = replace(loc_cfg, search=replace(loc_cfg.search,
                                              use_map_prior=use_prior,
                                              use_ray_consistency=use_ray))
    res = run_simulation(
        world, loc_cfg, init_mode=args.mode,
        init_error=(args.error_x, args.error_y, math.radians(args.error_deg)),
        wide_std_xy=args.wide_std_xy,
    )
    print(f'map={res.map_name} mode={res.init.mode} '
          f'prior_err=({args.error_x:+.2f}, {args.error_y:+.2f} m, {args.error_deg:+.1f} deg) '
          f'search_found={res.init.search_found} search_fit={res.init.search_fit:.2f} '
          f'init_err={res.initial_error_xy:.2f}m final_err={res.final_error_xy:.2f}m '
          f'mean_last2s={res.mean_error_last_2s:.2f}m '
          f'accepted={res.accepted_rate * 100:.0f}% lost={res.lost}')
    if args.plot:
        plot_simulation(world, res, args.plot)


if __name__ == '__main__':
    main()
