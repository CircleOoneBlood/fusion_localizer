"""Distance from any map point to the nearest wall, with its gradient.

Built once from a nav2 map (PGM + YAML). The distance is truncated at `max_distance`:
beyond that a LiDAR point is treated as "not near any wall" (gradient zero), which is
what makes unmapped obstacles and see-through phantom walls harmless.
"""
from pathlib import Path

import numpy as np
import yaml


def read_pgm(path):
    """8-bit binary (P5) or ASCII (P2) PGM as a uint8 array, row 0 at the top."""
    data = Path(path).read_bytes()
    tokens, i = [], 0
    while len(tokens) < 4:
        while data[i:i + 1].isspace():
            i += 1
        if data[i:i + 1] == b'#':
            while data[i:i + 1] not in (b'\n', b''):
                i += 1
            continue
        start = i
        while not data[i:i + 1].isspace():
            i += 1
        tokens.append(data[start:i])
    magic, width, height = tokens[0], int(tokens[1]), int(tokens[2])
    if magic == b'P5':
        pixels = np.frombuffer(data[i + 1:i + 1 + width * height], np.uint8)
    elif magic == b'P2':
        pixels = np.array(data[i:].split()[:width * height], np.uint8)
    else:
        raise ValueError(f'unsupported PGM type {magic!r}: {path}')
    return pixels.reshape(height, width).copy()


def occupied_cells(yaml_path):
    """Boolean occupancy (row 0 at the BOTTOM, i.e. y up), resolution and origin."""
    meta = yaml.safe_load(Path(yaml_path).read_text())
    image = Path(meta['image'])
    if not image.is_absolute():
        image = Path(yaml_path).parent / image
    pixels = read_pgm(image).astype(np.float64)
    occupancy = pixels / 255.0 if int(meta.get('negate', 0)) else (255.0 - pixels) / 255.0
    origin = [float(v) for v in meta['origin']]
    if abs(origin[2]) > 1e-9:
        raise ValueError('maps with a rotated origin are not supported')
    occupied = occupancy > float(meta.get('occupied_thresh', 0.65))
    return occupied[::-1], float(meta['resolution']), np.array(origin[:2])


def free_cells(yaml_path):
    """Boolean free space (row 0 at the BOTTOM), like occupied_cells."""
    meta = yaml.safe_load(Path(yaml_path).read_text())
    image = Path(meta['image'])
    if not image.is_absolute():
        image = Path(yaml_path).parent / image
    pixels = read_pgm(image).astype(np.float64)
    occupancy = pixels / 255.0 if int(meta.get('negate', 0)) else (255.0 - pixels) / 255.0
    return (occupancy < float(meta.get('free_thresh', 0.196)))[::-1]


def truncated_distance(occupied, resolution, max_distance):
    """Euclidean distance [m] to the nearest occupied cell, capped at max_distance."""
    radius = int(np.ceil(max_distance / resolution))
    rows, cols = occupied.shape
    inf = (max_distance / resolution + 1.0) ** 2
    row_min = np.full((rows, cols), inf, dtype=np.float64)
    padded_occ = np.pad(occupied, ((0, 0), (radius, radius)), constant_values=False)
    for dj in range(-radius, radius + 1):
        shifted = padded_occ[:, radius + dj:radius + dj + cols]
        np.minimum(row_min, np.where(shifted, float(dj * dj), inf), out=row_min)
    best = np.full((rows, cols), inf, dtype=np.float64)
    padded_row = np.pad(row_min, ((radius, radius), (0, 0)), constant_values=inf)
    for di in range(-radius, radius + 1):
        np.minimum(best, float(di * di) + padded_row[radius + di:radius + di + rows, :], out=best)
    return np.minimum(np.sqrt(best) * resolution, max_distance)


def _bilinear_sample(field_flat, idx00, cols, w00, w01, w10, w11):
    return (w00 * field_flat[idx00] + w01 * field_flat[idx00 + 1]
            + w10 * field_flat[idx00 + cols] + w11 * field_flat[idx00 + cols + 1])


class DistanceMap:
    """Bilinear lookup of the truncated wall distance and its gradient at map points."""

    def __init__(self, distance, resolution, origin, max_distance):
        self.distance = distance
        self.resolution = resolution
        self.origin = origin
        self.max_distance = max_distance
        self.free = None                                   # free space, for the global search
        grad_rows, grad_cols = np.gradient(distance, resolution)
        self.grad_x, self.grad_y = grad_cols, grad_rows   # rows grow with y (map flipped)
        self._dist_flat = np.ascontiguousarray(distance).ravel()
        self._gx_flat = np.ascontiguousarray(self.grad_x).ravel()
        self._gy_flat = np.ascontiguousarray(self.grad_y).ravel()

    @classmethod
    def from_yaml(cls, yaml_path, max_distance=0.5):
        occupied, resolution, origin = occupied_cells(yaml_path)
        dm = cls(truncated_distance(occupied, resolution, max_distance), resolution, origin, max_distance)
        dm.free = free_cells(yaml_path)
        return dm

    def _interpolation_terms(self, points):
        g = (points - self.origin) / self.resolution - 0.5
        rows, cols = self.distance.shape
        c0 = np.floor(g[:, 0]).astype(np.intp)
        r0 = np.floor(g[:, 1]).astype(np.intp)
        inside = (c0 >= 0) & (r0 >= 0) & (c0 < cols - 1) & (r0 < rows - 1)
        c0c = np.clip(c0, 0, cols - 2)
        r0c = np.clip(r0, 0, rows - 2)
        fc, fr = g[:, 0] - c0c, g[:, 1] - r0c
        fc1, fr1 = 1.0 - fc, 1.0 - fr
        weights = (fr1 * fc1, fr1 * fc, fr * fc1, fr * fc)
        return inside, r0c * cols + c0c, cols, weights

    def lookup_distance(self, points):
        """Wall distance (N,) at map points (N, 2); outside = max_distance."""
        inside, idx00, cols, weights = self._interpolation_terms(points)
        distance = _bilinear_sample(self._dist_flat, idx00, cols, *weights)
        return np.where(inside, distance, self.max_distance)

    def lookup(self, points):
        """Distance (N,) and gradient (N, 2) at map points (N, 2); outside = max_distance."""
        inside, idx00, cols, weights = self._interpolation_terms(points)
        distance = np.where(inside, _bilinear_sample(self._dist_flat, idx00, cols, *weights),
                            self.max_distance)
        gx = _bilinear_sample(self._gx_flat, idx00, cols, *weights)
        gy = _bilinear_sample(self._gy_flat, idx00, cols, *weights)
        gradient = np.column_stack((gx, gy))
        gradient[~inside] = 0.0
        return distance, gradient
