"""Start the fusion localizer (and, by default, a map_server so the map shows in Foxglove).

    ros2 launch fusion_localizer localizer.launch.py
    ros2 launch fusion_localizer localizer.launch.py map:=levineAmazing use_imu:=false
    ros2 launch fusion_localizer localizer.launch.py map_server:=false   # PF already serves /map

bringup starts this by default (localizer:=fusion). Give the start pose with
"Publish pose estimate" (/initialpose) in Foxglove, or let it take the first particle
filter pose when the particle filter runs too. Publishes /fusion/pose/odom.
`map` is a map name in particle_filter's maps/ folder; default: the map in
particle_filter's localize.yaml, so both localizers always use the same map.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import yaml


def arg(context, name):
    return LaunchConfiguration(name).perform(context)


def particle_filter_map():
    config = os.path.join(get_package_share_directory('particle_filter'), 'config', 'localize.yaml')
    with open(config) as stream:
        return yaml.safe_load(stream)['map_server']['ros__parameters']['map']


def nodes(context):
    name = arg(context, 'map') or particle_filter_map()
    map_yaml = os.path.join(get_package_share_directory('particle_filter'), 'maps', name + '.yaml')
    actions = [Node(
        package='fusion_localizer', executable='localizer', output='screen',
        parameters=[LaunchConfiguration('config_file'),
                    {'map_yaml': map_yaml,
                     'use_imu': arg(context, 'use_imu').lower() == 'true',
                     'init_from_topic': arg(context, 'init_from_topic')}])]
    if arg(context, 'map_server').lower() == 'true':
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
        DeclareLaunchArgument('map', default_value='',
                              description="Map name in particle_filter's maps/ folder "
                                          "(default: the one in localize.yaml)"),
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
