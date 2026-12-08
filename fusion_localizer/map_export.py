"""Live OccupancyGrid map composer and high-precision Nav2 PGM/YAML exporter."""
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
import yaml

from .scan_update import to_map
from .se2 import pose_compose, pose_inverse
from .submap import LocalSubmap, SubmapConfig, stamp_scan_into_grid


@dataclass(frozen=True)
class GlobalOccupancyGrid:
    """ROS-free OccupancyGrid buffer (row 0 at bottom; -1 unknown, 0..100 occupancy)."""
    data: np.ndarray
    origin: np.ndarray
    resolution: float


def _submap_world_bounds(submap: LocalSubmap, anchor: np.ndarray) -> tuple[float, float, float, float]:
    """World-frame axis-aligned bounding box around a submap's observed_bbox."""
    r0, r1, c0, c1 = submap.observed_bbox
    res = submap.resolution
    lx0 = submap.origin[0] + c0 * res
    lx1 = submap.origin[0] + (c1 + 1) * res
    ly0 = submap.origin[1] + r0 * res
    ly1 = submap.origin[1] + (r1 + 1) * res
    corners_local = np.array([[lx0, ly0], [lx1, ly0], [lx0, ly1], [lx1, ly1]], dtype=np.float64)
    corners_world = to_map(anchor, corners_local)
    return (
        float(np.min(corners_world[:, 0])),
        float(np.max(corners_world[:, 0])),
        float(np.min(corners_world[:, 1])),
        float(np.max(corners_world[:, 1])),
    )


def _global_grid_bounds(
    submaps: list[LocalSubmap],
    poses: dict[int, np.ndarray],
    resolution: float,
    pad_cells: int = 4,
) -> tuple[np.ndarray, int, int] | None:
    observed = [s for s in submaps if s.observed_bbox is not None]
    if not observed:
        return None
    bounds = [
        _submap_world_bounds(s, poses.get(s.submap_id, s.anchor_pose))
        for s in observed
    ]
    pad = pad_cells * resolution
    x_min = math.floor((min(b[0] for b in bounds) - pad) / resolution) * resolution
    x_max = math.ceil((max(b[1] for b in bounds) + pad) / resolution) * resolution
    y_min = math.floor((min(b[2] for b in bounds) - pad) / resolution) * resolution
    y_max = math.ceil((max(b[3] for b in bounds) + pad) / resolution) * resolution
    cols = max(1, int(round((x_max - x_min) / resolution)))
    rows = max(1, int(round((y_max - y_min) / resolution)))
    return np.array([x_min, y_min], dtype=np.float64), rows, cols


def _accumulate_submap_into_global(
    global_log_odds: np.ndarray,
    touched: np.ndarray,
    global_origin: np.ndarray,
    resolution: float,
    submap: LocalSubmap,
    anchor: np.ndarray,
) -> None:
    """Inverse-warp observed cells of `submap` into `global_log_odds` via nearest-neighbor lookup."""
    x0, x1, y0, y1 = _submap_world_bounds(submap, anchor)
    rows, cols = global_log_odds.shape
    gc0 = max(0, int(math.floor((x0 - global_origin[0]) / resolution)))
    gc1 = min(cols, int(math.ceil((x1 - global_origin[0]) / resolution)))
    gr0 = max(0, int(math.floor((y0 - global_origin[1]) / resolution)))
    gr1 = min(rows, int(math.ceil((y1 - global_origin[1]) / resolution)))
    if gc1 <= gc0 or gr1 <= gr0:
        return

    gx = global_origin[0] + (np.arange(gc0, gc1, dtype=np.float64) + 0.5) * resolution
    gy = global_origin[1] + (np.arange(gr0, gr1, dtype=np.float64) + 0.5) * resolution
    gx_grid, gy_grid = np.meshgrid(gx, gy)

    inv_anchor = pose_inverse(anchor)
    c, s = math.cos(inv_anchor[2]), math.sin(inv_anchor[2])
    sx = c * gx_grid - s * gy_grid + inv_anchor[0]
    sy = s * gx_grid + c * gy_grid + inv_anchor[1]

    ci = np.floor((sx - submap.origin[0]) / submap.resolution).astype(np.intp)
    ri = np.floor((sy - submap.origin[1]) / submap.resolution).astype(np.intp)
    s_rows, s_cols = submap.log_odds.shape
    inb = (ci >= 0) & (ci < s_cols) & (ri >= 0) & (ri < s_rows)

    sampled = np.where(inb, submap.log_odds[np.clip(ri, 0, s_rows - 1), np.clip(ci, 0, s_cols - 1)], 0.0)
    obs = inb & (sampled != 0.0)
    global_log_odds[gr0:gr1, gc0:gc1][obs] += sampled[obs]
    touched[gr0:gr1, gc0:gc1] |= obs


def compose_occupancy_grid(
    submaps: list[LocalSubmap],
    optimized_poses: dict[int, np.ndarray],
    resolution: float = 0.05,
) -> GlobalOccupancyGrid:
    """Compose a live Nav2-compatible OccupancyGrid by inverse-warping submap log-odds grids."""
    grid_spec = _global_grid_bounds(submaps, optimized_poses, resolution)
    if grid_spec is None:
        return GlobalOccupancyGrid(
            data=np.full((1, 1), -1, dtype=np.int8),
            origin=np.zeros(2, dtype=np.float64),
            resolution=resolution,
        )
    origin, rows, cols = grid_spec
    global_log_odds = np.zeros((rows, cols), dtype=np.float32)
    touched = np.zeros((rows, cols), dtype=bool)
    for submap in submaps:
        if submap.observed_bbox is None:
            continue
        anchor = optimized_poses.get(submap.submap_id, submap.anchor_pose)
        _accumulate_submap_into_global(global_log_odds, touched, origin, resolution, submap, anchor)

    probs = 1.0 / (1.0 + np.exp(-np.clip(global_log_odds, -10.0, 10.0)))
    data = np.where(touched, np.rint(100.0 * probs).astype(np.int8), np.int8(-1))
    return GlobalOccupancyGrid(data=data, origin=origin, resolution=resolution)


def _write_pgm_and_yaml(
    global_log_odds: np.ndarray,
    origin: np.ndarray,
    out_prefix: Path,
    config: SubmapConfig,
) -> tuple[Path, Path]:
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    pgm_path = out_prefix.with_suffix('.pgm')
    yaml_path = out_prefix.with_suffix('.yaml')

    pixels_bottom_up = np.full(global_log_odds.shape, 205, dtype=np.uint8)
    pixels_bottom_up[global_log_odds > config.occupied_thresh_log] = 0
    pixels_bottom_up[global_log_odds < config.free_thresh_log] = 255
    pgm_img = np.ascontiguousarray(pixels_bottom_up[::-1])

    rows, cols = pgm_img.shape
    header = f'P5\n{cols} {rows}\n255\n'.encode('ascii')
    pgm_path.write_bytes(header + pgm_img.tobytes())

    meta = {
        'image': pgm_path.name,
        'mode': 'trinary',
        'resolution': float(config.resolution),
        'origin': [float(origin[0]), float(origin[1]), 0.0],
        'negate': 0,
        'occupied_thresh': 0.65,
        'free_thresh': 0.196,
    }
    yaml_path.write_text(yaml.safe_dump(meta, sort_keys=False))
    return pgm_path, yaml_path


def export_nav2_map(
    submaps: list[LocalSubmap],
    polished_poses: dict[int, np.ndarray],
    out_prefix: str | Path,
    config: SubmapConfig = SubmapConfig(),
    lidar_offset: float = 0.10,
) -> tuple[Path, Path]:
    """Replay every StampedScan at polished submap poses and export Nav2 .pgm + .yaml."""
    grid_spec = _global_grid_bounds(submaps, polished_poses, config.resolution, pad_cells=10)
    if grid_spec is None:
        origin = np.zeros(2, dtype=np.float64)
        global_log_odds = np.zeros((1, 1), dtype=np.float32)
    else:
        origin, rows, cols = grid_spec
        global_log_odds = np.zeros((rows, cols), dtype=np.float32)
        for submap in sorted(submaps, key=lambda s: s.submap_id):
            anchor = polished_poses.get(submap.submap_id, submap.anchor_pose)
            for scan in submap.stamped_scans:
                if scan.is_overlap:
                    continue
                pose_M = pose_compose(anchor, scan.pose_S)
                stamp_scan_into_grid(
                    global_log_odds, origin, config.resolution,
                    pose_M, scan.points_com, scan.max_range, lidar_offset,
                    config, is_hit=scan.is_hit,
                )

    return _write_pgm_and_yaml(global_log_odds, origin, Path(out_prefix), config)
