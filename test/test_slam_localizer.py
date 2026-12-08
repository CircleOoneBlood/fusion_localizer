"""Tests for SlamLocalizer, map_export, async backend queue mode, and multi-lap SLAM."""
import math

import numpy as np
import pytest

from fusion_localizer.distance_map import DistanceMap
from fusion_localizer.loop_closure import LoopClosureConfig
from fusion_localizer.map_export import compose_occupancy_grid, export_nav2_map
from fusion_localizer.pose_graph import PoseGraphConfig
from fusion_localizer.replay import report_slam, run_slam
from fusion_localizer.sim import (
    SimConfig,
    generate_trajectory,
    load_car_config,
    load_slam_configs,
    load_world,
    multilap_waypoints,
    run_slam_simulation,
    simulate_sensors,
)
from fusion_localizer.slam_localizer import (
    GraphUpdateMsg,
    SaveMapMsg,
    SaveMapResultMsg,
    SlamBackendWorker,
    SlamLocalizer,
)
from fusion_localizer.submap import SubmapConfig, create_submap, stamp_scan


def test_compose_occupancy_grid_and_nav2_export_roundtrip(tmp_path):
    cfg = SubmapConfig(resolution=0.05, submap_size_m=12.0)
    sub = create_submap(0, np.zeros(3), cfg)
    angles = np.linspace(-math.pi, math.pi, 180, endpoint=False)
    # Square room of half-width 2.0 m
    wx = np.where(np.abs(np.cos(angles)) >= np.abs(np.sin(angles)),
                  2.0 * np.sign(np.cos(angles)),
                  2.0 * np.tan(math.pi / 2 - np.abs(angles)) * np.sign(np.cos(angles)))
    ranges = np.minimum(
        2.0 / np.maximum(np.abs(np.cos(angles)), 1e-6),
        2.0 / np.maximum(np.abs(np.sin(angles)), 1e-6),
    )
    del wx
    pts = np.column_stack((ranges * np.cos(angles), ranges * np.sin(angles)))
    for _ in range(4):
        stamp_scan(sub, np.zeros(3), pts, max_range=10.0, lidar_offset=0.0, config=cfg)

    grid = compose_occupancy_grid([sub], {0: np.zeros(3)}, resolution=cfg.resolution)
    assert grid.data.ndim == 2
    assert np.any(grid.data == -1)
    assert np.any(grid.data >= 65)
    assert np.any((grid.data >= 0) & (grid.data <= 20))

    _, yaml_path = export_nav2_map([sub], {0: np.zeros(3)}, tmp_path / 'test_room', cfg, lidar_offset=0.0)
    dmap = DistanceMap.from_yaml(yaml_path, max_distance=cfg.max_wall_distance)
    assert dmap.free is not None and np.any(dmap.free)
    wall_dists = dmap.lookup_distance(np.array([[2.0, 0.0], [-2.0, 0.0], [0.0, 2.0], [0.0, -2.0]]))
    assert np.all(wall_dists < cfg.resolution), wall_dists


def test_async_queue_mode_and_save_map_message(tmp_path):
    loc_cfg = load_car_config('config/localizer.yaml')
    sub_cfg = SubmapConfig()
    graph_cfg = PoseGraphConfig()
    loop_cfg = LoopClosureConfig(enabled=True)
    world = load_world('maps/agh_hallway.yaml')
    wps = multilap_waypoints('agh_hallway', laps=1)[:6]
    sim_cfg = SimConfig()
    truth = generate_trajectory(wps, sim_cfg, com_offset=loc_cfg.com_offset, world=world)
    sens = simulate_sensors(world, truth, loc_cfg, sim_cfg)

    inbox = []
    slam = SlamLocalizer(
        config=loc_cfg,
        submap_config=sub_cfg,
        graph_config=graph_cfg,
        loop_config=loop_cfg,
        backend_sink=inbox.append,
    )
    worker = SlamBackendWorker(sub_cfg, graph_cfg, loop_cfg, loc_cfg)

    scan_idx = 0
    for (_, v_w, om_w), (ti, raw_g, raw_ay) in zip(sens.wheel, sens.gyro):
        slam.on_wheel(ti, v_w, om_w)
        slam.on_gyro(ti, raw_g, raw_ay)
        while scan_idx < len(sens.scans) and sens.scans[scan_idx].t <= ti + 1e-9:
            sc = sens.scans[scan_idx]
            slam.on_scan(sc.t, sc.ranges, sc.angle_min, sc.angle_increment, sc.time_increment)
            while inbox:
                reply = worker.handle(inbox.pop(0), force_map=False)
                if isinstance(reply, GraphUpdateMsg):
                    slam.apply_graph_estimates(
                        reply.estimates,
                        occupancy_grid=reply.occupancy_grid,
                        odom_edges=reply.odom_edges,
                        loop_edges=reply.loop_edges,
                    )
            scan_idx += 1

    assert slam.initialized
    assert not slam.lost
    assert slam.latest_grid is not None
    save_res = worker.handle(SaveMapMsg(str(tmp_path / 'async_map'), slam.snapshot_active_submap()))
    assert isinstance(save_res, SaveMapResultMsg)
    assert save_res.success
    dmap = DistanceMap.from_yaml(save_res.yaml_path)
    assert np.any(dmap.distance < 0.1)


@pytest.mark.parametrize('map_name', ['agh_hallway', 'houston1', 'houston_open'])
def test_multilap_slam_loop_closure_improves_ate_and_map(map_name, tmp_path):
    loc_cfg = load_car_config('config/localizer.yaml')
    sim_cfg = SimConfig()
    world = load_world(f'maps/{map_name}.yaml')
    wps = multilap_waypoints(map_name, laps=2)
    truth = generate_trajectory(wps, sim_cfg, com_offset=loc_cfg.com_offset, world=world)
    sens = simulate_sensors(world, truth, loc_cfg, sim_cfg)

    open_res = run_slam_simulation(
        world, loc_cfg, sim_cfg,
        loop_config=LoopClosureConfig(enabled=False),
        truth=truth, sensors=sens,
        export_prefix=tmp_path / f'{map_name}_open',
    )
    closed_res = run_slam_simulation(
        world, loc_cfg, sim_cfg,
        loop_config=LoopClosureConfig(enabled=True),
        truth=truth, sensors=sens,
        export_prefix=tmp_path / f'{map_name}_closed',
    )

    assert closed_res.num_loop_closures >= 2
    assert closed_res.mean_ate_xy <= open_res.mean_ate_xy
    assert closed_res.final_ate_xy < 0.05
    assert closed_res.exported_wall_median_cm < open_res.exported_wall_median_cm
    assert closed_res.exported_wall_median_cm < 6.0
    assert closed_res.exported_wall_inlier_10cm > open_res.exported_wall_inlier_10cm


def test_yaml_slam_config_loading_and_replay_run_slam(tmp_path):
    loc_cfg = load_car_config('config/localizer.yaml')
    sub_cfg, graph_cfg, loop_cfg = load_slam_configs('config/localizer.yaml')
    assert sub_cfg.rollover_distance == 6.0
    assert graph_cfg.loop_cauchy_scale == 3.0
    assert loop_cfg.enabled is True

    world = load_world('maps/agh_hallway.yaml')
    wps = multilap_waypoints('agh_hallway', laps=1)[:5]
    sim_cfg = SimConfig()
    truth = generate_trajectory(wps, sim_cfg, com_offset=loc_cfg.com_offset, world=world)
    sens = simulate_sensors(world, truth, loc_cfg, sim_cfg)

    events = []
    for t, g, ay in sens.gyro:
        events.append((t, 'gyro', (g, ay)))
    for t, v, om in sens.wheel:
        events.append((t, 'wheel', (v, om)))
    for sc in sens.scans:
        events.append((sc.t, 'scan', sc.ranges))
    events.sort(key=lambda e: e[0])
    sc0 = sens.scans[0]
    scan_info = (sc0.angle_min, sc0.angle_increment, sc0.time_increment)

    out, scans, timing, slam, yaml_path = run_slam(
        events, scan_info, loc_cfg, sub_cfg, graph_cfg, loop_cfg,
        export_prefix=tmp_path / 'replay_map',
    )
    report_slam(loc_cfg, out, scans, timing, slam, yaml_path)
    assert len(out) > 10
    assert len(scans) > 10
    assert yaml_path is not None
    dmap = DistanceMap.from_yaml(yaml_path)
    assert np.any(dmap.distance < 0.1)


def test_bag_test_arg_parsing_and_offline_map_export(tmp_path, monkeypatch):
    from fusion_localizer import bag_test

    args_kv = bag_test.parse_args(['bag:=/tmp/my_run/bag', 'out:=/tmp/out_map', 'live:=true', 'no_loop:=true', 'rate:=2.0'])
    assert str(args_kv.bag) == '/tmp/my_run/bag'
    assert str(args_kv.out) == '/tmp/out_map'
    assert args_kv.live is True
    assert args_kv.no_loop_closure is True
    assert args_kv.rate == 2.0

    bag_dir = tmp_path / 'sample_run' / 'bag'
    bag_dir.mkdir(parents=True)
    world = load_world('maps/agh_hallway.yaml')
    loc_cfg = load_car_config('config/localizer.yaml')
    sim_cfg = SimConfig()
    truth = generate_trajectory(multilap_waypoints('agh_hallway', laps=1)[:4], sim_cfg,
                                com_offset=loc_cfg.com_offset, world=world)
    sens = simulate_sensors(world, truth, loc_cfg, sim_cfg)
    events = ([(t, 'gyro', (g, ay)) for t, g, ay in sens.gyro]
              + [(t, 'wheel', (v, om)) for t, v, om in sens.wheel]
              + [(sc.t, 'scan', sc.ranges) for sc in sens.scans])
    events.sort(key=lambda e: e[0])
    sc0 = sens.scans[0]
    scan_info = (sc0.angle_min, sc0.angle_increment, sc0.time_increment)

    monkeypatch.setattr(bag_test, 'read_bag', lambda path, imu_accel_axis='x': (events, scan_info))
    out_prefix = tmp_path / 'saved_bag_map'
    args = bag_test.parse_args([f'bag:={bag_dir}', f'out:={out_prefix}'])
    yaml_path = bag_test.run_offline_bag(args)
    assert yaml_path.exists()
    assert yaml_path.with_suffix('.pgm').exists()
    dmap = DistanceMap.from_yaml(yaml_path)
    assert np.any(dmap.distance < 0.1)
