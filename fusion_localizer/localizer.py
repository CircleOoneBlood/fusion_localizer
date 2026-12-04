"""The localizer without ROS: feed it timestamped sensor data, read the pose.

  on_gyro(t, rate)            IMU yaw rate (raw units)  -> one prediction step
  on_wheel(t, v, omega_odom)  wheel speed; also predicts while the IMU is missing
  on_scan(stamp, ranges, ...) LiDAR -> correction at the time the scan was measured

A short history of predicted states is kept so that a scan, which arrives after it
was measured, corrects the state at its own time; the later steps are then predicted
again from their stored inputs. The same history gives the motion during the 50 ms
sweep, used to de-skew the beams.
"""
from dataclasses import dataclass, field
import math

import numpy as np

from .ekf import AY_BIAS, BIAS, SCALE, VY, MotionNoise, predict
from .ekf import wrap_angle
from .scan_update import (ScanUpdateConfig, beam_selection, scan_update, search_from_hint,
                          search_global, search_nearby)


@dataclass(frozen=True)
class LocalizerConfig:
    lidar_offset: float = 0.10            # LiDAR ahead of CoM [m]
    com_offset: float = 0.17              # CoM ahead of the rear axle [m] (5-state kinematic)
    gyro_scale: float = math.pi / 180.0   # raw gyro units -> rad/s (VESC: deg/s); negative flips
    initial_gyro_bias: float = 0.0072     # [rad/s]; 0.41 deg/s measured standing still
    lidar_time_offset: float = 0.0        # scan stamp minus end-of-sweep time [s]
    imu_timeout: float = 0.2              # gyro older than this: use steering-based yaw rate [s]
    max_step: float = 0.1                 # longest gap integrated as one step [s]
    history: float = 1.0                  # states kept for delayed scans [s]
    initial_std_xy: float = 0.3           # [m]
    initial_std_theta: float = 0.2        # [rad]
    initial_std_bias: float = 0.005       # [rad/s]
    initial_std_scale: float = 0.05       # [-]
    estimate_lateral_velocity: bool = False  # augment state with CoM vy and ay_bias
    use_imu_accel: bool = True            # integrate IMU linear_acceleration.y when available
    accel_scale: float = 1.0              # raw accel_y units -> m/s^2; negative flips
    initial_ay_bias: float = 0.0          # [m/s^2]
    initial_std_vy: float = 0.2           # [m/s]
    initial_std_ay_bias: float = 0.2      # [m/s^2]
    fallback_yaw_rate_std: float = 0.2    # steering-based yaw rate error [rad/s]
    lost_after: int = 15                  # rejected scans in a row before reporting lost
    recover_after: int = 3                # rejected scans in a row before searching around
    recover_radius: float = 1.0           # search +- this far [m]
    recover_angle: float = 0.3            # ... and +- this heading [rad]
    recover_min_inlier_ratio: float = 0.5 # accept the best match only above this
    init_search_radius: float = 1.5       # a pose set by hand is searched around +- this far [m]
    init_search_angle: float = 0.6        # ... and +- this heading [rad]
    motion: MotionNoise = field(default_factory=MotionNoise)
    scan: ScanUpdateConfig = field(default_factory=ScanUpdateConfig)


@dataclass
class Step:
    """One prediction step: its inputs and the state after it."""
    t: float
    v: float
    omega: float
    from_gyro: bool
    dt: float
    state: np.ndarray
    cov: np.ndarray
    ay: float = 0.0
    has_ay: bool = False


class Localizer:
    def __init__(self, distance_map, config=LocalizerConfig()):
        self.map = distance_map
        self.config = config
        self.history = []
        self.speed = 0.0
        self.odom_yaw_rate = 0.0
        self.last_gyro_time = None
        self.rejected_in_a_row = 0
        self.recoveries = 0
        self.last_scan = None
        self.last_points = None

    # ------------------------------------------------------------------ state access
    @property
    def initialized(self):
        return bool(self.history)

    @property
    def state(self):
        return self.history[-1].state

    @property
    def cov(self):
        return self.history[-1].cov

    @property
    def time(self):
        return self.history[-1].t

    @property
    def lost(self):
        return self.rejected_in_a_row >= self.config.lost_after

    def yaw_rate(self):
        last = self.history[-1]
        return last.omega - last.state[BIAS] if last.from_gyro else last.omega

    def forward_speed(self):
        return self.state[SCALE] * self.speed

    def lateral_speed(self):
        return (float(self.state[VY]) if self.config.estimate_lateral_velocity
                else self.yaw_rate() * self.config.com_offset)

    def _scan_points_in_com(self, angles, ranges):
        """Convert laser-frame polar hits into the CoM reference frame."""
        return np.column_stack((ranges * np.cos(angles) + self.config.lidar_offset,
                                ranges * np.sin(angles)))

    # ------------------------------------------------------------------ inputs
    def initialize(self, t, x, y, theta, std_xy=None, std_theta=None):
        c = self.config
        std_xy = c.initial_std_xy if std_xy is None else std_xy
        std_theta = c.initial_std_theta if std_theta is None else std_theta
        values = [x, y, theta, c.initial_gyro_bias, 1.0]
        stds = [std_xy, std_xy, std_theta, c.initial_std_bias, c.initial_std_scale]
        if c.estimate_lateral_velocity:
            values.extend([0.0, c.initial_ay_bias])
            stds.extend([c.initial_std_vy, c.initial_std_ay_bias])
        state = np.array(values)
        cov = np.diag(np.square(stds))
        if self.initialized:   # keep what was learned about the sensors
            state[BIAS:SCALE + 1] = self.state[BIAS:SCALE + 1]
            cov[BIAS:SCALE + 1, BIAS:SCALE + 1] = self.cov[BIAS:SCALE + 1, BIAS:SCALE + 1]
            if c.estimate_lateral_velocity and len(self.state) > AY_BIAS:
                state[AY_BIAS] = self.state[AY_BIAS]
                cov[AY_BIAS, AY_BIAS] = self.cov[AY_BIAS, AY_BIAS]
        self.history = [Step(t, self.speed, 0.0, True, 0.0, state, cov)]
        self.rejected_in_a_row = 0

    def initialize_near(self, t, x, y, theta, ranges, angle_min, angle_increment):
        """Start from the pose near a rough one (set by hand) that fits the scan best.

        The car should be standing: the scan is used as it is. If nothing near the given
        pose fits (below recover_min_inlier_ratio), the given pose itself is used, as
        initialize() does. -> (state started from, its inlier ratio, whether it was found
        by the search).
        """
        c = self.config
        _, angles, r = beam_selection(ranges, angle_min, angle_increment, c.scan)
        if len(r) < 10:
            self.initialize(t, x, y, theta)
            return self.state.copy(), 0.0, False
        points = self._scan_points_in_com(angles, r)
        hint = np.array([x, y, theta, 0.0, 1.0])
        best, ratio = search_from_hint(hint, points, self.map, c.scan,
                                       c.init_search_radius, c.init_search_angle)
        found = ratio >= c.recover_min_inlier_ratio
        if found:
            self.initialize(t, best[0], best[1], best[2], std_xy=0.1, std_theta=0.05)
        else:
            self.initialize(t, x, y, theta)
        return self.state.copy(), ratio, found

    def initialize_global(self, t, ranges, angle_min, angle_increment):
        """Find the pose on the whole map from one scan (car standing) and start from it.
        -> (state, inlier ratio, best ratio of a different pose) or None if nothing fits."""
        _, angles, r = beam_selection(ranges, angle_min, angle_increment, self.config.scan)
        points = self._scan_points_in_com(angles, r)
        found = search_global(points, self.map, self.config.scan)
        if not found:
            return None
        best, ratio = found[0]
        other = max((q for s, q in found[1:]
                     if np.hypot(*(s[:2] - best[:2])) > 1.0 or abs(wrap_angle(s[2] - best[2])) > 0.5),
                    default=0.0)
        return best, ratio, other

    def on_gyro(self, t, raw_rate, raw_ay=None):
        self.last_gyro_time = t
        if self.initialized:
            ay = (raw_ay * self.config.accel_scale
                  if self.config.use_imu_accel and raw_ay is not None else None)
            self._advance(t, raw_rate * self.config.gyro_scale, from_gyro=True, ay=ay)

    def on_wheel(self, t, v, omega_odom):
        self.speed, self.odom_yaw_rate = v, omega_odom
        gyro_missing = (self.last_gyro_time is None
                        or t - self.last_gyro_time > self.config.imu_timeout)
        if self.initialized and gyro_missing:
            self._advance(t, omega_odom, from_gyro=False)

    def on_scan(self, stamp, ranges, angle_min, angle_increment, time_increment):
        """Correct with one scan. Returns the ScanUpdateResult, or None if not used."""
        if not self.initialized:
            return None
        end_time = stamp - self.config.lidar_time_offset
        k = self._step_nearest(end_time)
        if k is None:
            return None
        index, angles, r = beam_selection(ranges, angle_min, angle_increment, self.config.scan)
        beam_times = end_time - (len(ranges) - 1 - index) * time_increment
        points = self._deskewed_points(angles, r, beam_times, k)
        step = self.history[k]
        result = scan_update(step.state, step.cov, points, self.map, self.config.scan)
        if not result.accepted and self.rejected_in_a_row + 1 >= self.config.recover_after:
            result = self._recover(step, points) or result
        if result.accepted:
            step.state, step.cov = result.state, result.cov
            self._repredict_after(k)
            self.rejected_in_a_row = 0
        else:
            self.rejected_in_a_row += 1
        self.last_scan = (step.t, result)
        self.last_points = points   # CoM frame at the scan time, for visualization
        return result

    # ------------------------------------------------------------------ internals
    def _recover(self, step, points):
        """Search around the lost pose; restart the update from the best match if good."""
        c = self.config
        guess, ratio = search_nearby(step.state, points, self.map, c.scan,
                                     radius=c.recover_radius, angle_range=c.recover_angle)
        if ratio < c.recover_min_inlier_ratio:
            return None
        cov = step.cov.copy()
        cov[:3, :] = cov[:, :3] = 0.0
        cov[:3, :3] = np.diag([0.1 ** 2, 0.1 ** 2, 0.05 ** 2])
        result = scan_update(guess, cov, points, self.map, c.scan)
        self.recoveries += result.accepted
        return result if result.accepted else None

    def _advance(self, t, omega, from_gyro, ay=None):
        last = self.history[-1]
        dt = t - last.t
        if dt <= 0.0:
            return
        dt = min(dt, self.config.max_step)
        state, cov = self._predict(last.state, last.cov, self.speed, omega, dt, from_gyro, ay)
        has_ay = ay is not None
        self.history.append(
            Step(t, self.speed, omega, from_gyro, dt, state, cov,
                 float(ay) if has_ay else 0.0, has_ay))
        while self.history[0].t < t - self.config.history and len(self.history) > 1:
            self.history.pop(0)

    def _predict(self, state, cov, v, omega, dt, from_gyro, ay=None):
        noise = self.config.motion
        if not from_gyro:
            noise = MotionNoise(**{**noise.__dict__, 'yaw_rate': self.config.fallback_yaw_rate_std})
        return predict(state, cov, v, omega, dt, self.config.com_offset, noise, from_gyro, ay)

    def _repredict_after(self, k):
        for previous, step in zip(self.history[k:], self.history[k + 1:]):
            ay = step.ay if step.has_ay else None
            step.state, step.cov = self._predict(previous.state, previous.cov, step.v,
                                                 step.omega, step.dt, step.from_gyro, ay)

    def _step_nearest(self, t):
        times = np.array([s.t for s in self.history])
        if t < times[0] - 0.05:
            return None   # older than the history: too late to use
        return int(np.argmin(np.abs(times - t)))

    def _deskewed_points(self, angles, ranges, beam_times, k):
        """Beam end points in the CoM frame at history step k, motion removed."""
        times = np.array([s.t for s in self.history])
        states = np.array([s.state[:3] for s in self.history])
        heading = np.unwrap(states[:, 2])
        x = np.interp(beam_times, times, states[:, 0])
        y = np.interp(beam_times, times, states[:, 1])
        th = np.interp(beam_times, times, heading)
        ref_x, ref_y, ref_th = states[k, 0], states[k, 1], heading[k]
        c, s = np.cos(ref_th), np.sin(ref_th)
        dx, dy = x - ref_x, y - ref_y
        offset = np.column_stack((c * dx + s * dy, -s * dx + c * dy))
        dth = th - ref_th
        lx = self.config.lidar_offset
        local = np.column_stack((lx * np.cos(dth) + ranges * np.cos(angles + dth),
                                 lx * np.sin(dth) + ranges * np.sin(angles + dth)))
        return local + offset
