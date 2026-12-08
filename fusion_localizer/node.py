"""ROS 2 node around the Localizer: subscribe to the sensors, publish the CoM pose.

Publishes nav_msgs/Odometry with the vehicle CoM pose and body twist in the map, at
every prediction step (about 50 Hz), so the controller can use it directly by setting
odom_topic to /fusion/pose/odom.
"""
from dataclasses import fields, replace
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TransformStamped
from nav_msgs.msg import Odometry, Path
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Imu, LaserScan, PointCloud2
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener

from .distance_map import DistanceMap
from .ekf import MotionNoise, wrap_angle
from .localizer import Localizer, LocalizerConfig
from .scan_update import ScanUpdateConfig, to_map
from .search import SearchConfig

PATH_LENGTH = 300   # poses in /fusion/path (6 s at 50 Hz)


def stamp_seconds(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class LocalizerNode(Node):
    def __init__(self):
        super().__init__('fusion_localizer')
        self.localizer = Localizer(
            DistanceMap.from_yaml(self.declare_parameter('map_yaml', '').value,
                                  self.declare_parameter('max_wall_distance', 0.5).value),
            self._declare_config())
        self.frame_id = self.declare_parameter('frame_id', 'map').value
        self.child_frame_id = self.declare_parameter('child_frame_id', 'com').value
        self.laser_frame = self.declare_parameter('laser_frame', 'laser').value
        use_imu = self.declare_parameter('use_imu', True).value
        init_from = self.declare_parameter('init_from_topic', '/pf/pose/odom').value

        self.pose_pub = self.create_publisher(
            Odometry, self.declare_parameter('output_topic', '/fusion/pose/odom').value, 10)
        # visualization (Foxglove / RViz, fixed frame `frame_id`)
        self.viz_pose_pub = self.create_publisher(PoseStamped, '/fusion/pose', 10)
        self.path_pub = self.create_publisher(Path, '/fusion/path', 1)
        self.points_pub = self.create_publisher(PointCloud2, '/fusion/scan_points', 1)
        self.path = Path()
        self.path.header.frame_id = self.frame_id
        self.create_timer(0.1, self.publish_path)
        # map -> odom, like AMCL: connects map -> odom -> base_link -> laser in TF
        self.odom_frame = self.declare_parameter('odom_frame', 'odom').value
        if self.declare_parameter('publish_tf', True).value:
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
            self.tf_broadcaster = TransformBroadcaster(self)
            self.create_timer(0.05, self.publish_map_to_odom)
        self.create_subscription(
            LaserScan, self.declare_parameter('scan_topic', '/scan').value, self.on_scan, 10)
        self.create_subscription(
            Odometry, self.declare_parameter('odom_topic', '/odom').value, self.on_odom, 50)
        if use_imu:
            self.imu_accel_axis = self.declare_parameter('imu_accel_axis', 'y').value
            if self.imu_accel_axis not in ('x', 'y', 'z'):
                raise ValueError('imu_accel_axis must be x, y, or z')
            self.create_subscription(
                Imu, self.declare_parameter('imu_topic', '/sensors/imu/raw').value,
                self.on_imu, 50)
        # No pose yet: find it on the whole map from the scans (car standing at start).
        self.auto_init = self.declare_parameter('auto_init', True).value
        self.auto_init_min_fit = self.declare_parameter('auto_init_min_fit', 0.6).value
        self.last_auto_try = -1e9
        self.latest_scan = None   # (time received, message): a pose set by hand is matched to it
        self.create_subscription(PoseWithCovarianceStamped, '/initialpose', self.on_initial_pose, 1)
        self.init_sub = (self.create_subscription(Odometry, init_from, self.on_init_pose, 1)
                         if init_from else None)
        self.create_timer(self.declare_parameter('log_period', 30.0).value, self.log_health)
        self.scans = self.accepted = 0
        self.was_lost = False
        self.recoveries_logged = 0
        self.get_logger().info(
            'Waiting for an initial pose on /initialpose'
            + (f' or the first message on {init_from}' if init_from else ''))

    def _declare_config(self):
        """Every LocalizerConfig field as a parameter; motion.* and scan.* nested."""
        def declared(prefix, config):
            values = {}
            for f in fields(config):
                value = getattr(config, f.name)
                if isinstance(value, (MotionNoise, ScanUpdateConfig, SearchConfig)):
                    values[f.name] = declared(f'{f.name}.', value)
                elif isinstance(value, tuple):
                    raw = self.declare_parameter(prefix + f.name, list(value)).value
                    values[f.name] = tuple(float(v) for v in raw)
                else:
                    values[f.name] = type(value)(self.declare_parameter(prefix + f.name, value).value)
            return replace(config, **values)
        return declared('', LocalizerConfig())

    # ------------------------------------------------------------------ callbacks
    def on_initial_pose(self, msg):
        p = msg.pose.pose
        x, y, yaw = p.position.x, p.position.y, yaw_of(p.orientation)
        frame = msg.header.frame_id or self.frame_id
        if frame != self.frame_id:
            placed = self.pose_in_map(frame, x, y, yaw)
            if placed is None:
                self.get_logger().error(
                    f'/initialpose came in frame "{frame}" and cannot be placed in the map; '
                    f'set the display frame of the Foxglove 3D panel to "{self.frame_id}".')
                return
            x, y, yaw = placed
        source = 'initialpose' if frame == self.frame_id else f'initialpose (given in {frame})'
        # The car's clock, not the stamp: Foxglove stamps with the laptop's clock.
        now = self._now()
        if self.latest_scan is None or now - self.latest_scan[0] > 1.0:
            self.localizer.queue_initial_pose(x, y, yaw)
            self.get_logger().info(
                f'Queued {source} (x {x:.2f} y {y:.2f} yaw {math.degrees(yaw):.1f} deg) '
                'until the next scan arrives.')
            return
        scan = self.latest_scan[1]
        state, fit, found = self.localizer.initialize_near(
            now, x, y, yaw, scan.ranges, scan.angle_min, scan.angle_increment)
        if found:
            self.get_logger().info(
                f'Initialized from {source}: x {state[0]:.2f} y {state[1]:.2f} '
                f'yaw {math.degrees(state[2]):.1f} deg (fit {fit:.0%}; the best match around the '
                f'given pose, {math.hypot(state[0] - x, state[1] - y):.2f} m and '
                f'{math.degrees(abs(wrap_angle(state[2] - yaw))):.0f} deg from it)')
        else:
            self.get_logger().warn(
                f'Initialized from {source} as given: x {x:.2f} y {y:.2f} yaw {math.degrees(yaw):.1f} deg. '
                f'Nothing around it matches the scan (best fit {fit:.0%}): is the pose on the right '
                f'part of the map?')

    def pose_in_map(self, frame, x, y, yaw):
        """A pose given in a frame on the car, as a map pose; None if that is not possible.

        Foxglove publishes a clicked pose in the display frame of its 3D panel. When that
        frame is on the car, the map on the screen was drawn with the current estimate
        (map -> ... -> laser), so the same estimate gives back the map point clicked on,
        however wrong the estimate is.
        """
        if not self.localizer.initialized:
            return None
        if frame == self.child_frame_id:
            u = v = psi = 0.0
        else:
            laser_to_frame = (0.0, 0.0, 0.0)
            if frame != self.laser_frame:
                try:
                    tf = self.tf_buffer.lookup_transform(self.laser_frame, frame, Time()).transform
                except (AttributeError, TransformException):
                    return None
                laser_to_frame = (tf.translation.x, tf.translation.y, yaw_of(tf.rotation))
            u, v, psi = compose((self.localizer.config.lidar_offset, 0.0, 0.0), laser_to_frame)
        return compose(self.localizer.state[:3], compose((u, v, psi), (x, y, yaw)))

    def on_init_pose(self, msg):
        p = msg.pose.pose
        x, y, yaw = p.position.x, p.position.y, yaw_of(p.orientation)
        if msg.child_frame_id == self.laser_frame:
            x, y, yaw = compose((x, y, yaw), (-self.localizer.config.lidar_offset, 0.0, 0.0))
        self._initialize(stamp_seconds(msg), x, y, yaw, 'the particle filter')
        self.destroy_subscription(self.init_sub)   # only the first one
        self.init_sub = None

    def try_global_init(self, msg):
        self.last_auto_try = self._now()
        started = time.monotonic()
        found = self.localizer.initialize_global(stamp_seconds(msg), msg.ranges, msg.angle_min,
                                                 msg.angle_increment)
        took = time.monotonic() - started
        if found is None or found[1] < self.auto_init_min_fit:
            fit = f'{found[1]:.0%}' if found else 'nothing'
            self.get_logger().warn(f'Global search: best fit {fit} ({took:.1f} s), below '
                                   f'{self.auto_init_min_fit:.0%}; trying again. Or set the pose in Foxglove.')
            return
        state, fit, other = found
        self._initialize(stamp_seconds(msg), state[0], state[1], state[2],
                         f'global search (fit {fit:.0%}, next other pose {other:.0%}, {took:.1f} s)')
        if other > 0.9 * fit:
            self.get_logger().warn('Another pose fits almost as well: check the car in Foxglove '
                                   'and correct it with "Publish pose estimate" if needed.')

    def _initialize(self, t, x, y, theta, source):
        self.localizer.initialize(t, x, y, theta)
        self.get_logger().info(f'Initialized from {source}: x {x:.2f} y {y:.2f} '
                               f'yaw {math.degrees(theta):.1f} deg')

    def on_imu(self, msg):
        self.localizer.on_gyro(stamp_seconds(msg), msg.angular_velocity.z,
                               getattr(msg.linear_acceleration, self.imu_accel_axis))
        if self.localizer.initialized:
            self.publish_pose()

    def on_odom(self, msg):
        before = self.localizer.time if self.localizer.initialized else None
        self.localizer.on_wheel(stamp_seconds(msg), msg.twist.twist.linear.x,
                                msg.twist.twist.angular.z)
        if self.localizer.initialized and self.localizer.time != before:
            self.publish_pose()   # predicting from odometry: no fresh IMU

    def on_scan(self, msg):
        self.latest_scan = (self._now(), msg)
        if not self.localizer.initialized and self.auto_init and self._now() - self.last_auto_try > 2.0:
            self.try_global_init(msg)
        result = self.localizer.on_scan(stamp_seconds(msg), msg.ranges, msg.angle_min,
                                        msg.angle_increment, msg.time_increment)
        if result is not None:
            self.scans += 1
            self.accepted += result.accepted
            self.publish_scan_points(msg.header.stamp, result.state)
            self.log_events()

    def log_events(self):
        """Print only when something changes: lost, found by search, tracking again."""
        loc = self.localizer
        if loc.recoveries > self.recoveries_logged:
            self.recoveries_logged = loc.recoveries
            self.get_logger().warn('Was off; found the pose again by searching around it.')
        if loc.lost and not self.was_lost:
            self.get_logger().error('Lost: scans do not match the map. Set the pose in Foxglove.')
        elif self.was_lost and not loc.lost:
            self.get_logger().info('Tracking again.')
        self.was_lost = loc.lost

    # ------------------------------------------------------------------ output
    def publish_scan_points(self, stamp, state):
        """The used LiDAR points placed in the map with the estimated pose."""
        if self.points_pub.get_subscription_count() == 0:
            return
        world = to_map(state, self.localizer.last_points)
        header = Header(stamp=stamp, frame_id=self.frame_id)
        points = np.column_stack((world, np.zeros(len(world)))).astype(np.float32)
        self.points_pub.publish(create_cloud_xyz32(header, points.tolist()))

    def publish_path(self):
        if self.path.poses:
            self.path.header.stamp = self.path.poses[-1].header.stamp
            self.path_pub.publish(self.path)

    def publish_pose(self):
        loc = self.localizer
        x, y, theta = loc.state[:3]
        msg = Odometry()
        seconds = loc.time
        msg.header.stamp.sec = int(seconds)
        msg.header.stamp.nanosec = int((seconds - int(seconds)) * 1e9)
        msg.header.frame_id = self.frame_id
        msg.child_frame_id = self.child_frame_id
        msg.pose.pose.position.x, msg.pose.pose.position.y = float(x), float(y)
        msg.pose.pose.orientation.z = math.sin(theta / 2.0)
        msg.pose.pose.orientation.w = math.cos(theta / 2.0)
        cov = np.zeros((6, 6))
        cov[np.ix_([0, 1, 5], [0, 1, 5])] = loc.cov[:3, :3]
        msg.pose.covariance = cov.ravel().tolist()
        msg.twist.twist.linear.x = float(loc.forward_speed())
        if loc.config.estimate_lateral_velocity:
            msg.twist.twist.linear.y = float(loc.lateral_speed())
        msg.twist.twist.angular.z = float(loc.yaw_rate())
        self.pose_pub.publish(msg)

        pose = PoseStamped(header=msg.header, pose=msg.pose.pose)
        self.viz_pose_pub.publish(pose)
        self.path.poses.append(pose)
        del self.path.poses[:-PATH_LENGTH]

    def publish_map_to_odom(self):
        """map -> odom such that map -> odom -> laser equals the estimated laser pose."""
        if not self.localizer.initialized:
            return
        try:
            odom_laser = self.tf_buffer.lookup_transform(
                self.odom_frame, self.laser_frame, Time())
        except TransformException:
            return
        t, q = odom_laser.transform.translation, odom_laser.transform.rotation
        u, v, psi = t.x, t.y, yaw_of(q)
        x, y, theta = compose(
            self.localizer.state[:3], (self.localizer.config.lidar_offset, 0.0, 0.0))
        phi = theta - psi                      # map -> odom rotation
        c, s = math.cos(phi), math.sin(phi)
        msg = TransformStamped()
        stamp = Time.from_msg(odom_laser.header.stamp) + Duration(seconds=0.05)
        msg.header.stamp = stamp.to_msg()     # a little ahead, like AMCL's transform_tolerance
        msg.header.frame_id = self.frame_id
        msg.child_frame_id = self.odom_frame
        msg.transform.translation.x = x - (c * u - s * v)
        msg.transform.translation.y = y - (s * u + c * v)
        msg.transform.rotation.z = math.sin(phi / 2.0)
        msg.transform.rotation.w = math.cos(phi / 2.0)
        self.tf_broadcaster.sendTransform(msg)

    def log_health(self):
        loc = self.localizer
        if not loc.initialized:
            return
        last = loc.last_scan[1] if loc.last_scan else None
        std = np.sqrt(np.diag(loc.cov))
        vy_info = (f', vy {loc.state[5]:+.2f} m/s ay bias {loc.state[6]:+.3f} m/s^2'
                   if loc.config.estimate_lateral_velocity else '')
        self.get_logger().info(
            f'scans {self.accepted}/{self.scans} accepted, inliers '
            f'{(last.inlier_ratio * 100 if last else float("nan")):.0f}%, '
            f'std x/y {std[0] * 100:.1f}/{std[1] * 100:.1f} cm yaw {math.degrees(std[2]):.2f} deg, '
            f'gyro bias {math.degrees(loc.state[3]):+.3f} deg/s, speed scale {loc.state[4]:.3f}'
            f'{vy_info}, recoveries {loc.recoveries}')
        self.scans = self.accepted = 0

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9


def compose(a, b):
    """Pose b, given in the frame of pose a, in the frame a is given in ([x, y, yaw])."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2]


def main(args=None):
    rclpy.init(args=args)
    node = LocalizerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
