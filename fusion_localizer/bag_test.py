"""Run EKF-submap + GTSAM SLAM on a rosbag2 recording and save the map at the end.

Supports ROS-launch-style `key:=value` arguments as well as standard flags:
    ros2 run fusion_localizer bag_test.py bag:=$PATH_TO_BAG
    ros2 run fusion_localizer bag_test.py bag:=$PATH_TO_BAG out:=maps/my_run
    ros2 run fusion_localizer bag_test.py bag:=$PATH_TO_BAG live:=true rate:=1.0
"""
import argparse
from dataclasses import replace
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import yaml

from .replay import read_bag, report_slam, run_slam
from .sim import load_car_config, load_slam_configs


def _default_config_path() -> Path:
    repo_cfg = Path(__file__).resolve().parent.parent / 'config' / 'localizer.yaml'
    try:
        from ament_index_python.packages import get_package_share_directory
        installed = Path(get_package_share_directory('fusion_localizer')) / 'config' / 'localizer.yaml'
        if installed.exists():
            return installed
    except Exception:
        pass
    return repo_cfg


def _default_out_prefix(bag_path: Path) -> Path:
    name = bag_path.stem if bag_path.is_file() else bag_path.name
    if not name or name == 'bag':
        name = bag_path.parent.name or 'slam_map'
    maps_dir = Path('maps')
    if maps_dir.is_dir():
        return maps_dir / name
    return Path.cwd() / name


def _parse_bool(val: str) -> bool:
    low = val.strip().lower()
    if low in ('1', 'true', 'yes', 'on'):
        return True
    if low in ('0', 'false', 'no', 'off'):
        return False
    raise argparse.ArgumentTypeError(f'Expected boolean value, got {val!r}')


def parse_args(argv=None) -> argparse.Namespace:
    raw = list(sys.argv[1:] if argv is None else argv)
    kv_overrides: dict[str, str] = {}
    cli_tokens: list[str] = []
    for tok in raw:
        if ':=' in tok and not tok.startswith('-'):
            key, val = tok.split(':=', 1)
            kv_overrides[key.strip()] = val.strip()
        else:
            cli_tokens.append(tok)

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('bag_pos', nargs='?', help='path to rosbag2 directory or .mcap/.db3 file')
    parser.add_argument('--bag', dest='bag_opt', help='path to rosbag2 directory or .mcap/.db3 file')
    parser.add_argument('--out', help='output map prefix without .pgm/.yaml extension')
    parser.add_argument('--config', help='path to localizer.yaml parameter file')
    parser.add_argument('--no-loop-closure', action='store_true', help='disable loop closure')
    parser.add_argument('--live', action='store_true',
                        help='run live ROS 2 localizer (mode:=slam) + ros2 bag play + /slam/save_map')
    parser.add_argument('--rate', type=float, default=1.0, help='playback rate for --live mode')
    parser.add_argument('--save-track', help='optional .npz path to save trajectory and scan log')
    args = parser.parse_args(cli_tokens)

    bag_str = kv_overrides.get('bag') or args.bag_opt or args.bag_pos
    if not bag_str:
        parser.error('Missing rosbag path: pass bag:=$PATH_TO_BAG or --bag $PATH_TO_BAG')

    args.bag = Path(bag_str).expanduser()
    args.out = Path(kv_overrides['out']).expanduser() if 'out' in kv_overrides else (
        Path(args.out).expanduser() if args.out else _default_out_prefix(args.bag)
    )
    args.config = Path(kv_overrides['config']).expanduser() if 'config' in kv_overrides else (
        Path(args.config).expanduser() if args.config else _default_config_path()
    )
    if 'no_loop' in kv_overrides:
        args.no_loop_closure = _parse_bool(kv_overrides['no_loop'])
    if 'live' in kv_overrides:
        args.live = _parse_bool(kv_overrides['live'])
    if 'rate' in kv_overrides:
        args.rate = float(kv_overrides['rate'])
    if 'save_track' in kv_overrides:
        args.save_track = kv_overrides['save_track']
    return args


def _load_ros_yaml_extras(config_path: Path) -> tuple[str, bool]:
    data = yaml.safe_load(config_path.read_text())
    params = data.get('fusion_localizer', {}).get('ros__parameters', {})
    imu_axis = str(params.get('imu_accel_axis', 'y'))
    use_imu = bool(params.get('use_imu', True))
    return imu_axis, use_imu


def run_offline_bag(args: argparse.Namespace) -> Path:
    """Replay a rosbag2 recording through SlamLocalizer and export Nav2 .pgm/.yaml."""
    if not args.bag.exists():
        raise FileNotFoundError(f'Bag path does not exist: {args.bag}')

    loc_cfg = load_car_config(args.config)
    sub_cfg, graph_cfg, loop_cfg = load_slam_configs(args.config)
    imu_axis, use_imu = _load_ros_yaml_extras(args.config)
    if args.no_loop_closure:
        loop_cfg = replace(loop_cfg, enabled=False)

    events, scan_info = read_bag(args.bag, imu_accel_axis=imu_axis)
    if not use_imu:
        events = [e for e in events if e[1] != 'gyro']

    out, scans, timing, slam, yaml_path = run_slam(
        events,
        scan_info,
        loc_cfg,
        submap_config=sub_cfg,
        graph_config=graph_cfg,
        loop_config=loop_cfg,
        export_prefix=args.out,
    )
    report_slam(loc_cfg, out, scans, timing, slam, yaml_path)
    if args.save_track:
        np.savez(args.save_track, track=out, scans=scans)
    return Path(yaml_path)


def _wait_for_service(node, client, timeout_s: float = 10.0) -> None:
    import rclpy
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if client.wait_for_service(timeout_sec=0.25):
            return
        rclpy.spin_once(node, timeout_sec=0.05)
    raise TimeoutError('Timed out waiting for /slam/save_map service')


def run_live_bag(args: argparse.Namespace) -> Path:
    """Launch ROS 2 localizer (mode:=slam), play the bag with --clock, and call /slam/save_map."""
    import rclpy
    from std_srvs.srv import Trigger

    if not args.bag.exists():
        raise FileNotFoundError(f'Bag path does not exist: {args.bag}')

    save_dir = args.out.parent.resolve()
    save_name = args.out.name
    save_dir.mkdir(parents=True, exist_ok=True)

    node_cmd = [
        'ros2', 'run', 'fusion_localizer', 'localizer',
        '--ros-args',
        '--params-file', str(args.config),
        '-p', 'mode:=slam',
        '-p', 'use_sim_time:=true',
        '-p', f'slam.save_dir:={save_dir}',
        '-p', f'slam.save_name:={save_name}',
        '-p', f'loop.enabled:={"false" if args.no_loop_closure else "true"}',
    ]
    node_proc = subprocess.Popen(node_cmd)
    rclpy.init()
    client_node = rclpy.create_node('bag_test_save_client')
    try:
        client = client_node.create_client(Trigger, '/slam/save_map')
        _wait_for_service(client_node, client, timeout_s=15.0)

        play_cmd = ['ros2', 'bag', 'play', str(args.bag), '--clock', '-r', str(args.rate)]
        play_res = subprocess.run(play_cmd, check=False)
        if play_res.returncode != 0:
            raise RuntimeError(f'ros2 bag play exited with code {play_res.returncode}')

        # Allow the worker/outbox to process the final scan before saving.
        time.sleep(0.5)
        future = client.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(client_node, future, timeout_sec=20.0)
        resp = future.result()
        if resp is None or not resp.success:
            msg = resp.message if resp is not None else 'no response from /slam/save_map'
            raise RuntimeError(f'Failed to save map: {msg}')
        print(resp.message)
        return save_dir / f'{save_name}.yaml'
    finally:
        client_node.destroy_node()
        rclpy.try_shutdown()
        if node_proc.poll() is None:
            node_proc.send_signal(signal.SIGINT)
            try:
                node_proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                node_proc.terminate()


def main(argv=None) -> None:
    args = parse_args(argv)
    yaml_path = run_live_bag(args) if args.live else run_offline_bag(args)
    pgm_path = yaml_path.with_suffix('.pgm')
    print(f'Saved map files: {pgm_path} and {yaml_path}')


if __name__ == '__main__':
    main()
