"""Start the fusion localizer (and, by default, a map_server so the map shows in Foxglove).

    ros2 launch fusion_localizer localizer.launch.py
    ros2 launch fusion_localizer localizer.launch.py map:=levineAmazing use_imu:=false
    ros2 launch fusion_localizer localizer.launch.py map_server:=false   # PF already serves /map

bringup starts this by default (localizer:=fusion). Give the start pose with
"Publish pose estimate" (/initialpose) in Foxglove, or let it take the first particle
filter pose when the particle filter runs too. Publishes /fusion/pose/odom.
`map` is a map name in this package's maps/ folder (<name>.yaml + image); default:
DEFAULT_MAP below. A map that is only in particle_filter's maps/ folder is found there.
After adding a map file, build the package once (colcon installs the maps).
"""
import os

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def arg(context, name):
    return LaunchConfiguration(name).perform(context)


DEFAULT_MAP = 'agh_hallway'


def map_yaml_path(name):
    own = os.path.join(get_package_share_directory('fusion_localizer'), 'maps', name + '.yaml')
    if not os.path.exists(own):
        try:
            other = os.path.join(get_package_share_directory('particle_filter'), 'maps', name + '.yaml')
        except PackageNotFoundError:
            return own
        if os.path.exists(other):
            return other
    return own


def nodes(context):
    mode = arg(context, 'mode').lower()
    map_yaml = map_yaml_path(arg(context, 'map')) if mode != 'slam' else ''
    actions = [Node(
        package='fusion_localizer', executable='localizer', output='screen',
        parameters=[LaunchConfiguration('config_file'),
                    {'mode': mode,
                     'map_yaml': map_yaml,
                     'use_imu': arg(context, 'use_imu').lower() == 'true',
                     'init_from_topic': arg(context, 'init_from_topic')}])]
    if mode != 'slam' and arg(context, 'map_server').lower() == 'true':
        actions += [
            Node(package='nav2_map_server', executable='map_server', name='map_server',
                 parameters=[{'yaml_filename': map_yaml}]),
            Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
                 name='lifecycle_manager_fusion_map',
                 parameters=[{'autostart': True, 'node_names': ['map_server']}]),
        ]
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('mode', default_value='localize',
                              description="'localize' (static map) or 'slam' (EKF-submap + GTSAM)"),
        DeclareLaunchArgument('map', default_value=DEFAULT_MAP,
                              description="Map name in this package's maps/ folder "
                                          "(or particle_filter's, if it is only there)"),
        DeclareLaunchArgument('use_imu', default_value='true',
                              description='false: yaw rate from steering odometry'),
        DeclareLaunchArgument('map_server', default_value='true',
                              description='Also serve /map (for Foxglove)'),
        DeclareLaunchArgument('init_from_topic', default_value='',
                              description="Take the first pose here as the start; '' = /initialpose only"),
        DeclareLaunchArgument('config_file', default_value=os.path.join(
            get_package_share_directory('fusion_localizer'), 'config', 'localizer.yaml')),
        OpaqueFunction(function=nodes),
    ])
