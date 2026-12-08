"""Reproducible benchmark suites for EKF initialization, ablation, and corridor tests.

Run:
    python -m fusion_localizer.benchmark --suite all
    python -m fusion_localizer.benchmark --suite corridor
    python -m fusion_localizer.benchmark --suite ablation --plot-dir docs/issues/figures
"""
import argparse
from dataclasses import replace
import math
from pathlib import Path
import time

from .loop_closure import LoopClosureConfig
from .search import SearchConfig
from .sim import (
    DEFAULT_TRAJECTORIES,
    SimConfig,
    generate_trajectory,
    load_car_config,
    load_world,
    multilap_waypoints,
    plot_simulation,
    run_crash_simulation,
    run_kidnap_simulation,
    run_simulation,
    run_slam_simulation,
    simulate_sensors,
)

HOUSTON1_CORRIDOR_WAYPOINTS = [
    (-6.5, -15.8), (-5.55, -15.45), (-4.65, -14.9), (-3.75, -14.45), (-2.85, -13.95),
    (-2.05, -13.35), (-1.15, -12.9), (-0.15, -12.55), (0.7, -12.0), (1.45, -11.3),
    (2.2, -10.55), (3.1, -10.05), (4.1, -9.75), (4.85, -9.0), (5.6, -8.25),
    (6.35, -7.5), (7.1, -6.75), (7.85, -6.0), (8.6, -5.25), (9.35, -4.5),
    (10.1, -3.75), (10.85, -3.0), (11.6, -2.25), (12.15, -1.35), (12.5, -1.0),
]

ABLATION_VARIANTS = [
    ('opt3_only', SearchConfig(use_map_prior=False, use_ray_consistency=False)),
    ('opt3+prior', SearchConfig(use_map_prior=True, use_ray_consistency=False)),
    ('opt3+ray', SearchConfig(use_map_prior=False, use_ray_consistency=True)),
    ('opt3+4', SearchConfig(use_map_prior=True, use_ray_consistency=True)),
]


def _print_row(label, result):
    rec = int(result.scan_log[-1, 5]) if len(result.scan_log) else 0
    print(f'  {label:28s}: start={result.initial_error_xy:4.2f}m '
          f'final={result.final_error_xy:5.3f}m last2s={result.mean_error_last_2s:5.3f}m '
          f'acc={result.accepted_rate * 100:3.0f}% rec={rec} lost={result.lost}')


def run_ablation_suite(base_cfg, sim_cfg, worlds, truths, sensors):
    """Run M1-M5, F2, F4, F6 across Option 3/4 ablation variants."""
    print('=== Ablation Suite ===')
    for vname, sc in ABLATION_VARIANTS:
        cfg = replace(base_cfg, search=sc)
        t0 = time.perf_counter()
        cases = [
            ('M1 near +0.8m (agh)', run_simulation(
                worlds['agh_hallway'], cfg, sim_cfg, init_mode='near',
                init_error=(0.8, 0.0, 0.0), truth=truths['agh_hallway'], sensors=sensors['agh_hallway'])),
            ('M2a near +2.0m (agh)', run_simulation(
                worlds['agh_hallway'], cfg, sim_cfg, init_mode='near',
                init_error=(2.0, 0.0, 0.0), truth=truths['agh_hallway'], sensors=sensors['agh_hallway'])),
            ('M2b near +2,+1.5,35d (agh)', run_simulation(
                worlds['agh_hallway'], cfg, sim_cfg, init_mode='near',
                init_error=(2.0, 1.5, math.radians(35)), truth=truths['agh_hallway'], sensors=sensors['agh_hallway'])),
            ('M2c near +2.0m (h_open)', run_simulation(
                worlds['houston_open'], cfg, sim_cfg, init_mode='near',
                init_error=(2.0, 0.0, 0.0), truth=truths['houston_open'], sensors=sensors['houston_open'])),
            ('M3 direct +2.0m (agh)', run_simulation(
                worlds['agh_hallway'], cfg, sim_cfg, init_mode='direct',
                init_error=(0.0, 2.0, 0.0), truth=truths['agh_hallway'], sensors=sensors['agh_hallway'])),
            ('M4 delayed +2.0m (agh)', run_simulation(
                worlds['agh_hallway'], cfg, sim_cfg, init_mode='delayed_near',
                init_error=(2.0, 0.0, 0.0), truth=truths['agh_hallway'], sensors=sensors['agh_hallway'])),
            ('M5 kidnap (houston1)', run_kidnap_simulation(
                worlds['houston1'], DEFAULT_TRAJECTORIES['houston1'][:5],
                DEFAULT_TRAJECTORIES['houston1'][15:25], cfg, sim_cfg)),
            ('F2 straight hall (agh)', run_simulation(
                worlds['agh_hallway'], cfg, sim_cfg, waypoints=DEFAULT_TRAJECTORIES['agh_hallway'][5:],
                init_mode='near', init_error=(1.0, 2.0, math.radians(15)))),
            ('F4 crash spin (houston1)', run_crash_simulation(
                worlds['houston1'], DEFAULT_TRAJECTORIES['houston1'][:15], cfg, sim_cfg)),
            ('F6 30% clutter (houston1)', run_simulation(
                worlds['houston1'], cfg, sim_cfg, init_mode='near', init_error=(0.5, -0.3, 0.1),
                truth=truths['houston1'],
                sensors=simulate_sensors(worlds['houston1'], truths['houston1'], cfg, sim_cfg, clutter_ratio=0.30))),
        ]
        dt = time.perf_counter() - t0
        print(f'-- {vname} ({dt:.1f}s) --')
        for name, res in cases:
            _print_row(name, res)


def run_corridor_suite(base_cfg, sim_cfg, houston1_world, plot_dir=None):
    """Run longitudinal corridor error sweeps along houston1's ~25 m corridor."""
    print('=== Houston1 Longitudinal Corridor Suite ===')
    regimes = [
        ('full_corridor', HOUSTON1_CORRIDOR_WAYPOINTS),
        ('mid_corridor', HOUSTON1_CORRIDOR_WAYPOINTS[9:]),
    ]
    for rname, wps in regimes:
        truth = generate_trajectory(wps, sim_cfg, base_cfg.com_offset, houston1_world)
        sens = simulate_sensors(houston1_world, truth, base_cfg, sim_cfg)
        th0 = truth.theta[0]
        ux, uy = math.cos(th0), math.sin(th0)
        print(f'-- {rname} (T={truth.t[-1]:.1f}s, th0={math.degrees(th0):.1f}deg) --')
        for vname, sc in [('opt3_only', ABLATION_VARIANTS[0][1]),
                          ('opt3+ray', ABLATION_VARIANTS[2][1]),
                          ('opt3+4', ABLATION_VARIANTS[3][1])]:
            cfg = replace(base_cfg, search=sc)
            for mode in ('near', 'direct'):
                for d_long in (-3.0, -2.0, 2.0, 3.0):
                    res = run_simulation(
                        houston1_world, cfg, sim_cfg, init_mode=mode,
                        init_error=(d_long * ux, d_long * uy, 0.0), truth=truth, sensors=sens)
                    _print_row(f'{vname} {mode} {d_long:+.0f}m', res)
                    if plot_dir and rname == 'mid_corridor' and mode == 'direct' and d_long == 2.0 and vname in ('opt3_only', 'opt3+4'):
                        tag = 'opt3_only' if vname == 'opt3_only' else 'opt3_4'
                        plot_simulation(
                            houston1_world, res,
                            Path(plot_dir) / f'houston1_mid_corridor_{tag}_direct_p2.png',
                            title=f'houston1 mid_corridor (direct, +2m long, {vname})')


def run_slam_suite(base_cfg, sim_cfg, worlds, out_dir=None, laps=2):
    """Run closed-loop multi-lap SLAM benchmark comparing open-loop vs loop closure."""
    import tempfile

    print('=== Multi-Lap SLAM Suite ===')
    tmp_ctx = tempfile.TemporaryDirectory() if out_dir is None else None
    export_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(out_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    try:
        for m in ('houston1', 'agh_hallway', 'houston_open'):
            world = worlds[m]
            wps = multilap_waypoints(m, laps=laps)
            truth = generate_trajectory(wps, sim_cfg, base_cfg.com_offset, world)
            sens = simulate_sensors(world, truth, base_cfg, sim_cfg)
            print(f'-- {m} ({laps} laps, T={truth.t[-1]:.1f}s) --')
            for loop_on in (False, True):
                res = run_slam_simulation(
                    world, base_cfg, sim_cfg,
                    loop_config=LoopClosureConfig(enabled=loop_on),
                    truth=truth, sensors=sens,
                    export_prefix=export_dir / f'{m}_loop_{int(loop_on)}',
                )
                tag = 'loop_on' if loop_on else 'open_loop'
                print(
                    f'  {tag:10s}: submaps={res.num_submaps:2d} lc={res.num_loop_closures:2d} '
                    f'mean_ate={res.mean_ate_xy:.3f}m max_ate={res.max_ate_xy:.3f}m '
                    f'final_ate={res.final_ate_xy:.3f}m '
                    f'wall_med={res.exported_wall_median_cm:.2f}cm '
                    f'wall_in10={res.exported_wall_inlier_10cm * 100:.1f}% '
                    f'scan_ms={res.mean_scan_ms:.2f}/{res.p95_scan_ms:.2f}'
                )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--suite', choices=('ablation', 'corridor', 'slam', 'all'), default='all')
    parser.add_argument('--config', default='config/localizer.yaml')
    parser.add_argument('--plot-dir', help='optional directory for diagnostic plots')
    args = parser.parse_args(argv)

    base_cfg = load_car_config(args.config)
    sim_cfg = SimConfig()
    worlds = {m: load_world(f'maps/{m}.yaml') for m in DEFAULT_TRAJECTORIES}
    if args.suite in ('ablation', 'all'):
        truths = {m: generate_trajectory(DEFAULT_TRAJECTORIES[m], sim_cfg, base_cfg.com_offset, worlds[m])
                  for m in worlds}
        sensors = {m: simulate_sensors(worlds[m], truths[m], base_cfg, sim_cfg) for m in worlds}
        run_ablation_suite(base_cfg, sim_cfg, worlds, truths, sensors)
    if args.suite in ('corridor', 'all'):
        run_corridor_suite(base_cfg, sim_cfg, worlds['houston1'], plot_dir=args.plot_dir)
    if args.suite in ('slam', 'all'):
        run_slam_suite(base_cfg, sim_cfg, worlds, out_dir=args.plot_dir)


if __name__ == '__main__':
    main()
