from glob import glob

from setuptools import setup

package_name = 'fusion_localizer'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/maps', glob('maps/*')),
        ('share/' + package_name + '/foxglove', glob('foxglove/*.json')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='CircleOoneBlood',
    maintainer_email='CircleOoneBlood@users.noreply.github.com',
    description='IMU + wheel odometry + LiDAR localization, and tools to record data for it',
    license='MIT',
    entry_points={
        'console_scripts': [
            'localizer = fusion_localizer.node:main',
            'fusion_replay = fusion_localizer.replay:main',
            'slam_replay = fusion_localizer.replay:slam_main',
            'bag_test.py = fusion_localizer.bag_test:main',
            'bag_test = fusion_localizer.bag_test:main',
        ],
    },
)
