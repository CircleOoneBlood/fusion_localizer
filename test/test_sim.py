"""Minimal regression suite (M1-M6) and Option 4 ablation checks for fusion_localizer."""
from dataclasses import replace
import math

import numpy as np
import pytest

from fusion_localizer.benchmark import HOUSTON1_CORRIDOR_WAYPOINTS
from fusion_localizer.localizer import Localizer
from fusion_localizer.search import SearchConfig
from fusion_localizer.sim import (
    DEFAULT_TRAJECTORIES,
    SimConfig,
    generate_trajectory,
    load_car_config,
    load_world,
    run_kidnap_simulation,
    run_simulation,
    simulate_sensors,
)


@pytest.fixture(scope='module')
def sim_data():
    loc_cfg = load_car_config('config/localizer.yaml')
    sim_cfg = SimConfig()
    worlds = {name: load_world(f'maps/{name}.yaml') for name in DEFAULT_TRAJECTORIES}
    short_agh = DEFAULT_TRAJECTORIES['agh_hallway'][:5]
    truth_agh = generate_trajectory(short_agh, sim_cfg, com_offset=loc_cfg.com_offset, world=worlds['agh_hallway'])
    sens_agh = simulate_sensors(worlds['agh_hallway'], truth_agh, loc_cfg, sim_cfg)
    return loc_cfg, sim_cfg, worlds, truth_agh, sens_agh


def test_m1_to_m4_initialization_and_false_wall_recovery(sim_data):
    loc_cfg, sim_cfg, worlds, truth_agh, sens_agh = sim_data
    w_agh = worlds['agh_hallway']

    # M1: near baseline
    m1 = run_simulation(w_agh, loc_cfg, sim_cfg, init_mode='near',
                        init_error=(0.8, 0.0, 0.0), truth=truth_agh, sensors=sens_agh)
    assert m1.init.search_found
    assert m1.final_error_xy < 0.05
    assert m1.accepted_rate >= 0.95

    # M2: ~2-2.5 m off in near mode on agh_hallway and houston_open
    for err in [(2.0, 0.0, 0.0), (2.0, 1.5, math.radians(35))]:
        m2 = run_simulation(w_agh, loc_cfg, sim_cfg, init_mode='near',
                            init_error=err, truth=truth_agh, sensors=sens_agh)
        assert m2.init.search_found
        assert m2.final_error_xy < 0.10
        assert not m2.lost

    m2_open = run_simulation(worlds['houston_open'], loc_cfg, sim_cfg,
                             waypoints=DEFAULT_TRAJECTORIES['houston_open'][:6],
                             init_mode='near', init_error=(2.0, 0.0, 0.0))
    assert m2_open.init.search_found
    assert m2_open.final_error_xy < 0.10

    # M3: direct 2 m false-wall trap recovers instead of collapsing on wrong walls
    m3 = run_simulation(w_agh, loc_cfg, sim_cfg, init_mode='direct',
                        init_error=(0.0, 2.0, 0.0), truth=truth_agh, sensors=sens_agh)
    assert m3.final_error_xy < 0.10
    assert not m3.lost

    # M4: delayed scan arrives after /initialpose hint
    m4 = run_simulation(w_agh, loc_cfg, sim_cfg, init_mode='delayed_near',
                        init_error=(2.0, 0.0, 0.0), truth=truth_agh, sensors=sens_agh)
    assert m4.final_error_xy < 0.10


def test_m5_kidnap_recovery_and_option4_ablation(sim_data):
    loc_cfg, sim_cfg, worlds, _, _ = sim_data
    w_h1 = worlds['houston1']
    pre_wps = DEFAULT_TRAJECTORIES['houston1'][:5]
    post_wps = DEFAULT_TRAJECTORIES['houston1'][15:25]

    opt34 = run_kidnap_simulation(w_h1, pre_wps, post_wps, loc_cfg, sim_cfg)
    assert opt34.final_error_xy < 0.10
    assert not opt34.lost

    opt3_only_cfg = replace(loc_cfg, search=SearchConfig(use_map_prior=False, use_ray_consistency=False))
    opt3_only = run_kidnap_simulation(w_h1, pre_wps, post_wps, opt3_only_cfg, sim_cfg)
    assert opt34.final_error_xy < opt3_only.final_error_xy


def test_m6_sparse_scan_is_safe(sim_data):
    loc_cfg, sim_cfg, worlds, _, _ = sim_data
    loc = Localizer(worlds['agh_hallway'].distance_map, loc_cfg)
    sparse = np.full(811, 30.0)
    state, fit, found = loc.initialize_near(0.0, 2.5, -7.0, 0.0, sparse, -2.356, 0.0058172)
    assert not found and fit == 0.0
    assert state.shape[0] == 7


def test_houston1_longitudinal_corridor_recovery(sim_data):
    loc_cfg, sim_cfg, worlds, _, _ = sim_data
    w_h1 = worlds['houston1']
    mid_wps = HOUSTON1_CORRIDOR_WAYPOINTS[9:]
    truth = generate_trajectory(mid_wps, sim_cfg, com_offset=loc_cfg.com_offset, world=w_h1)
    sensors = simulate_sensors(w_h1, truth, loc_cfg, sim_cfg)
    th0 = truth.theta[0]
    ux, uy = math.cos(th0), math.sin(th0)

    for d_long in (-3.0, 3.0):
        near = run_simulation(w_h1, loc_cfg, sim_cfg, init_mode='near',
                              init_error=(d_long * ux, d_long * uy, 0.0), truth=truth, sensors=sensors)
        assert near.init.search_found
        assert near.final_error_xy < 0.05

    direct = run_simulation(w_h1, loc_cfg, sim_cfg, init_mode='direct',
                            init_error=(2.0 * ux, 2.0 * uy, 0.0), truth=truth, sensors=sensors)
    assert direct.final_error_xy < 0.15


def test_default_trajectories_stay_clear_of_walls(sim_data):
    loc_cfg, sim_cfg, worlds, _, _ = sim_data
    for name, wps in DEFAULT_TRAJECTORIES.items():
        world = worlds[name]
        truth = generate_trajectory(wps, sim_cfg, com_offset=loc_cfg.com_offset, world=world)
        d, _ = world.distance_map.lookup(np.column_stack((truth.x, truth.y)))
        assert d.min() >= 0.25
