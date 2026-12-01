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
    padded = np.zeros((rows + 2 * radius, cols + 2 * radius), bool)
    padded[radius:radius + rows, radius:radius + cols] = occupied
    distance = np.full(occupied.shape, max_distance)
    for di in range(-radius, radius + 1):
        for dj in range(-radius, radius + 1):
            d = np.hypot(di, dj) * resolution
            if d >= max_distance:
                continue
            shifted = padded[radius + di:radius + di + rows, radius + dj:radius + dj + cols]
            np.minimum(distance, np.where(shifted, d, max_distance), out=distance)
    return distance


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

    @classmethod
    def from_yaml(cls, yaml_path, max_distance=0.5):
        occupied, resolution, origin = occupied_cells(yaml_path)
        dm = cls(truncated_distance(occupied, resolution, max_distance), resolution, origin, max_distance)
        dm.free = free_cells(yaml_path)
        return dm

    def lookup(self, points):
        """Distance (N,) and gradient (N, 2) at map points (N, 2); outside = max_distance."""
        g = (points - self.origin) / self.resolution - 0.5
        rows, cols = self.distance.shape
        c0 = np.floor(g[:, 0]).astype(int)
        r0 = np.floor(g[:, 1]).astype(int)
        inside = (c0 >= 0) & (r0 >= 0) & (c0 < cols - 1) & (r0 < rows - 1)
        c0c, r0c = np.clip(c0, 0, cols - 2), np.clip(r0, 0, rows - 2)
        fc, fr = g[:, 0] - c0c, g[:, 1] - r0c
        weights = ((1 - fr) * (1 - fc), (1 - fr) * fc, fr * (1 - fc), fr * fc)
        corners = ((r0c, c0c), (r0c, c0c + 1), (r0c + 1, c0c), (r0c + 1, c0c + 1))

        def bilinear(field):
            return sum(w * field[r, c] for w, (r, c) in zip(weights, corners))

        distance = np.where(inside, bilinear(self.distance), self.max_distance)
        gradient = np.stack((bilinear(self.grad_x), bilinear(self.grad_y)), axis=1)
        gradient[~inside] = 0.0
        return distance, gradient
