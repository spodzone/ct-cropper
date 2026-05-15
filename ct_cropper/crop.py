"""Crop and mask volumetric data using interpolated polygon profiles."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ct_cropper.geometry import (
    build_polygon_tests,
    compute_bounds,
    inside_polygon,
    interpolate_vertices,
    output_dimensions,
)
from ct_cropper.geometry import Profile
from ct_cropper.volume import TomVolume


def crop_volume(
    volume: TomVolume,
    profiles: list[Profile],
    lower_bound: int,
    upper_bound: int,
    fill_value: int = 0,
) -> tuple[tuple[int, int, int], list[np.ndarray]]:
    bounds = compute_bounds(profiles, volume.size, lower_bound, upper_bound)
    if bounds is None:
        raise ValueError("Could not compute crop bounds from profiles")

    min_b, max_b = bounds
    dimensions = output_dimensions(bounds)
    out_x, out_y, _out_z = dimensions
    sx, sy, _sz = volume.size

    cropped_layers: list[np.ndarray] = []
    fill = np.int8(np.clip(fill_value, -128, 127))

    for z in range(int(min_b[2]), int(max_b[2]) + 1):
        layer = volume.layer(z)
        interp = interpolate_vertices(z, profiles)
        tris, areas = build_polygon_tests(interp, (sx, sy))
        out = np.full((out_y, out_x), fill, dtype=np.int8)
        idx = 0
        for y in range(int(min_b[1]), int(max_b[1]) + 1):
            for x in range(int(min_b[0]), int(max_b[0]) + 1):
                if inside_polygon(x + 0.5, y + 0.5, tris, areas):
                    val = layer[y, x] if 0 <= y < sy and 0 <= x < sx else fill_value
                    out.flat[idx] = np.int8(val)
                idx += 1
        cropped_layers.append(out)

    return dimensions, cropped_layers


def save_cropped_tom(
    volume: TomVolume,
    path: Path,
    profiles: list[Profile],
    lower_bound: int,
    upper_bound: int,
    fill_value: int = 0,
) -> tuple[int, int, int]:
    dimensions, layers = crop_volume(volume, profiles, lower_bound, upper_bound, fill_value)
    header = bytearray(volume.header)
    volume.header = bytes(header)
    volume.save_cropped(path, layers, dimensions)
    return dimensions
