"""The localizer without ROS: feed it timestamped sensor data, read the pose.

  on_gyro(t, rate)            IMU yaw rate (raw units)  -> one prediction step
  on_wheel(t, v, omega_odom)  wheel speed; also predicts while the IMU is missing
  on_scan(stamp, ranges, ...) LiDAR -> correction at the time the scan was measured

A short history of predicted states is kept so that a scan, which arrives after it
was measured, corrects the state at its own time; the later steps are then predicted
again from their stored inputs. The same history gives the motion during the 50 ms
sweep, used to de-skew the beams.
"""
from dataclasses import dataclass, field, replace
import math

import numpy as np

from .ekf import AY_BIAS, BIAS, SCALE, VY, MotionNoise, predict, wrap_angle
from .scan_update import ScanUpdateConfig, beam_selection, scan_update
from .search import SearchConfig, hierarchical_search, ray_through_wall_ratio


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
    init_search_radius: float = 1.5       # kept for config compatibility
    init_search_angle: float = 0.6        # kept for config compatibility
    init_prior_std_xy: float = 1.2        # startup prior std for hierarchical search [m]
    init_prior_std_theta: float = 0.5     # startup prior heading std [rad]
    high_cov_search_std: float = 0.45     # trigger relocalization above this xy std [m]
    high_cov_search_theta: float = 0.35   # ... or above this heading std [rad]
    search_cooldown: float = 0.5          # minimum time between relocalization searches [s]
    max_local_recover_tries: int = 2      # local recovery attempts before global search
    uncertain_min_inlier_ratio: float = 0.50  # stricter acceptance bar when std_xy is high
    max_through_wall_ratio: float = 0.22  # Option 4 ray-consistency acceptance ceiling
    motion: MotionNoise = field(default_factory=MotionNoise)
    scan: ScanUpdateConfig = field(default_factory=ScanUpdateConfig)
    search: SearchConfig = field(default_factory=SearchConfig)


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
        self._pending_hint = None
        self._last_search_time = -1e9
        self._recover_attempts = 0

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
        self._pending_hint = None
        self._recover_attempts = 0

    def queue_initial_pose(self, x, y, theta):
        """Store a pose hint to align on the next incoming scan."""
        self._pending_hint = (float(x), float(y), float(theta))

    def initialize_near(self, t, x, y, theta, ranges, angle_min, angle_increment):
        """Start from the pose near a rough one (set by hand) that fits the scan best."""
        c = self.config
        _, angles, r = beam_selection(ranges, angle_min, angle_increment, c.scan)
        if len(r) < 10:
            self.initialize(t, x, y, theta)
            return self.state.copy(), 0.0, False
        points = self._scan_points_in_com(angles, r)
        hint = np.array([x, y, theta], dtype=np.float64)
        prior_cov = np.diag([c.init_prior_std_xy ** 2, c.init_prior_std_xy ** 2, c.init_prior_std_theta ** 2])
        res = hierarchical_search(hint, prior_cov, points, self.map, c.scan, c.search,
                                  c.lidar_offset, global_mode=False)
        if res is None or res.inlier_ratio < c.recover_min_inlier_ratio:
            global_res = hierarchical_search(hint, None, points, self.map, c.scan, c.search,
                                             c.lidar_offset, global_mode=True)
            if global_res is not None and (res is None or global_res.inlier_ratio > res.inlier_ratio):
                res = global_res
        ratio = res.inlier_ratio if res is not None else 0.0
        found = res is not None and ratio >= c.recover_min_inlier_ratio
        if found:
            self.initialize(t, res.pose[0], res.pose[1], res.pose[2], std_xy=0.1, std_theta=0.05)
        else:
            self.initialize(t, x, y, theta, std_xy=c.init_prior_std_xy, std_theta=c.init_prior_std_theta)
        self._last_search_time = t
        return self.state.copy(), ratio, found

    def initialize_global(self, t, ranges, angle_min, angle_increment):
        """Find the pose on the whole map from one scan (car standing) and start from it.
        -> (state, inlier ratio, best ratio of a different pose) or None if nothing fits."""
        _, angles, r = beam_selection(ranges, angle_min, angle_increment, self.config.scan)
        points = self._scan_points_in_com(angles, r)
        res = hierarchical_search(None, None, points, self.map, self.config.scan,
                                  self.config.search, self.config.lidar_offset, global_mode=True)
        if res is None:
            return None
        return res.pose, res.inlier_ratio, res.other_inlier_ratio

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
        end_time = stamp - self.config.lidar_time_offset
        if self._pending_hint is not None:
            hx, hy, hth = self._pending_hint
            self._pending_hint = None
            self.initialize_near(end_time, hx, hy, hth, ranges, angle_min, angle_increment)
        if not self.initialized:
            return None
        k = self._step_nearest(end_time)
        if k is None:
            return None
        index, angles, r = beam_selection(ranges, angle_min, angle_increment, self.config.scan)
        beam_times = end_time - (len(ranges) - 1 - index) * time_increment
        points = self._deskewed_points(angles, r, beam_times, k)
        step = self.history[k]
        result = self._evaluate_scan(step, points)
        if result.accepted:
            step.state, step.cov = result.state, result.cov
            self._repredict_after(k)
            self.rejected_in_a_row = 0
            self._recover_attempts = 0
        else:
            self.rejected_in_a_row += 1
        self.last_scan = (step.t, result)
        self.last_points = points   # CoM frame at the scan time, for visualization
        return result

    # ------------------------------------------------------------------ internals
    def _is_uncertain(self, cov):
        std_xy = math.sqrt(max(float(cov[0, 0]), float(cov[1, 1]), 0.0))
        std_th = math.sqrt(max(float(cov[2, 2]), 0.0))
        return std_xy > self.config.high_cov_search_std or std_th > self.config.high_cov_search_theta

    def _scan_passes_guard(self, result, step_cov, points):
        if not result.accepted:
            return False
        c = self.config
        if c.search.use_ray_consistency:
            tw = ray_through_wall_ratio(
                result.state[:3], points, self.map, c.lidar_offset,
                c.search.ray_min_range, c.search.ray_clear_margin)
            if tw > c.max_through_wall_ratio:
                return False
            if self._is_uncertain(step_cov) and result.inlier_ratio < c.uncertain_min_inlier_ratio:
                return False
        return True

    def _evaluate_scan(self, step, points):
        c = self.config
        uncertain = self._is_uncertain(step.cov)
        cooldown_ready = (step.t - self._last_search_time) >= c.search_cooldown
        if uncertain and cooldown_ready:
            reloc = self._relocalize(step, points)
            if reloc is not None:
                return reloc

        result = scan_update(step.state, step.cov, points, self.map, c.scan)
        if not self._scan_passes_guard(result, step.cov, points):
            result = replace(result, state=step.state, cov=step.cov, accepted=False)
            need_recover = uncertain or (self.rejected_in_a_row + 1 >= c.recover_after)
            if need_recover and cooldown_ready:
                reloc = self._relocalize(step, points)
                if reloc is not None:
                    return reloc
        return result

    def _relocalize_cov(self, step):
        c = self.config
        attempt = self._recover_attempts
        min_std_xy = (1.5 / c.search.sigma_scale) * (1.8 ** min(attempt, 2))
        min_std_th = 0.35 * (1.8 ** min(attempt, 2))
        cov3 = step.cov[:3, :3].copy()
        cov3[0, 0] = max(cov3[0, 0], min_std_xy ** 2)
        cov3[1, 1] = max(cov3[1, 1], min_std_xy ** 2)
        cov3[2, 2] = max(cov3[2, 2], min_std_th ** 2)
        return cov3

    def _relocalize(self, step, points):
        """Unified uncertainty- and surprise-driven hierarchical relocalization."""
        c = self.config
        self._last_search_time = step.t
        global_mode = self._recover_attempts >= c.max_local_recover_tries
        cov3 = None if global_mode else self._relocalize_cov(step)
        res = hierarchical_search(step.state[:3], cov3, points, self.map, c.scan,
                                  c.search, c.lidar_offset, global_mode=global_mode)
        if res is None or res.inlier_ratio < c.recover_min_inlier_ratio:
            if not global_mode:
                self._recover_attempts += 1
            return None
        if c.search.use_ray_consistency and res.through_wall_ratio > c.max_through_wall_ratio:
            self._recover_attempts += 1
            return None

        guess = step.state.copy()
        jump_xy = math.hypot(res.pose[0] - step.state[0], res.pose[1] - step.state[1])
        jump_th = abs(wrap_angle(res.pose[2] - step.state[2]))
        guess[:3] = res.pose
        cov = step.cov.copy()
        cov[:3, :] = cov[:, :3] = 0.0
        cov[:3, :3] = np.diag([0.1 ** 2, 0.1 ** 2, 0.05 ** 2])
        if jump_xy > 0.5 or jump_th > 0.25:
            # A large relocalization implies prior tracking may have corrupted speed_scale/bias.
            guess[SCALE] = 1.0
            cov[SCALE, :] = cov[:, SCALE] = 0.0
            cov[SCALE, SCALE] = c.initial_std_scale ** 2
            cov[BIAS, BIAS] = max(cov[BIAS, BIAS], c.initial_std_bias ** 2)
        if c.estimate_lateral_velocity and len(guess) > VY:
            guess[VY] = 0.0
            cov[VY, :] = cov[:, VY] = 0.0
            cov[VY, VY] = c.initial_std_vy ** 2
        result = scan_update(guess, cov, points, self.map, c.scan)
        if not self._scan_passes_guard(result, cov, points):
            self._recover_attempts += 1
            return None
        self.recoveries += 1
        self._recover_attempts = 0
        return result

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
