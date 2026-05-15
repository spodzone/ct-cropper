"""Polygon profiles, bounds, and point-in-polygon tests."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Vec2 = tuple[float, float]


@dataclass
class Profile:
    layer_number: int
    vertices: list[Vec2] = field(default_factory=list)


def sort_profiles(profiles: list[Profile]) -> list[Profile]:
    return sorted(profiles, key=lambda p: -p.layer_number)


def interpolate_vertices(layer: int, profiles: list[Profile]) -> list[Vec2]:
    if not profiles:
        return []

    ordered = sort_profiles(profiles)
    for profile in ordered:
        if layer == profile.layer_number:
            return [tuple(v) for v in profile.vertices]

    upper_profile: Profile | None = None
    lower_profile: Profile | None = None
    for i, profile in enumerate(ordered):
        if layer < profile.layer_number:
            upper_profile = profile
            if i + 1 < len(ordered) and ordered[i + 1].layer_number < layer:
                lower_profile = ordered[i + 1]
            break

    if upper_profile is None:
        return [tuple(v) for v in ordered[0].vertices]
    if lower_profile is None:
        return [tuple(v) for v in upper_profile.vertices]

    t = (layer - lower_profile.layer_number) / (
        upper_profile.layer_number - lower_profile.layer_number
    )
    result: list[Vec2] = []
    for a, b in zip(lower_profile.vertices, upper_profile.vertices, strict=True):
        ax, ay = a
        bx, by = b
        result.append(((1 - t) * ax + t * bx, (1 - t) * ay + t * by))
    return result


def compute_bounds(
    profiles: list[Profile],
    size_xyz: tuple[int, int, int],
    lower_bound: int,
    upper_bound: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    if upper_bound <= lower_bound:
        return None

    sx, sy, _sz = size_xyz
    min_x, max_x = sx, -sx
    min_y, max_y = sy, -sy
    min_z, max_z = lower_bound, upper_bound

    for profile in profiles:
        for vx, vy in profile.vertices:
            min_x = min(min_x, vx)
            min_y = min(min_y, vy)
            max_x = max(max_x, vx)
            max_y = max(max_y, vy)

    min_x = int(np.floor(min_x + sx / 2))
    min_y = int(np.floor(min_y + sy / 2))
    max_x = int(np.ceil(max_x + sx / 2))
    max_y = int(np.ceil(max_y + sy / 2))

    if max_x <= min_x or max_y <= min_y:
        return None

    return (
        np.array([min_x, min_y, min_z], dtype=int),
        np.array([max_x - 1, max_y - 1, max_z], dtype=int),
    )


def output_dimensions(bounds: tuple[np.ndarray, np.ndarray]) -> tuple[int, int, int]:
    min_b, max_b = bounds
    return (
        int(max_b[0] - min_b[0] + 1),
        int(max_b[1] - min_b[1] + 1),
        int(max_b[2] - min_b[2] + 1),
    )


def _inside_triangle(
    area: float,
    p0: Vec2,
    p1: Vec2,
    p2: Vec2,
    x: float,
    y: float,
) -> bool:
    if area == 0:
        return False
    s = (1 / (2 * area)) * (p0[1] * p2[0] - p0[0] * p2[1] + (p2[1] - p0[1]) * x + (p0[0] - p2[0]) * y)
    t = (1 / (2 * area)) * (p0[0] * p1[1] - p0[1] * p1[0] + (p0[1] - p1[1]) * x + (p1[0] - p0[0]) * y)
    if s <= 0 or t <= 0:
        return False
    return 1 - s - t > 0


def _triangle_area(p0: Vec2, p1: Vec2, p2: Vec2) -> float:
    return 0.5 * (
        -p1[1] * p2[0]
        + p0[1] * (-p1[0] + p2[0])
        + p0[0] * (p1[1] - p2[1])
        + p1[0] * p2[1]
    )


def build_polygon_tests(vertices: list[Vec2], size_xy: tuple[int, int]) -> tuple[list[tuple[Vec2, Vec2, Vec2]], list[float]]:
    """Fan-triangulate polygon (centered coords) for point-in-poly tests in pixel space."""
    sx, sy = size_xy
    offset = (sx / 2, sy / 2)
    centered = [(vx + offset[0], vy + offset[1]) for vx, vy in vertices]
    n = len(centered)
    if n < 3:
        return [], []

    tris: list[tuple[Vec2, Vec2, Vec2]] = []
    areas: list[float] = []

    half = n // 2
    for k in range(half - 1):
        p0 = centered[k]
        p1 = centered[k + 1]
        p2 = centered[n - 1 - k]
        tris.append((p0, p1, p2))
        areas.append(_triangle_area(p0, p1, p2))
        p0 = centered[k + 1]
        p1 = centered[n - 2 - k]
        p2 = centered[n - 1 - k]
        tris.append((p0, p1, p2))
        areas.append(_triangle_area(p0, p1, p2))

    if n % 2 == 1:
        p0 = centered[half - 1]
        p1 = centered[half]
        p2 = centered[half + 1]
        tris.append((p0, p1, p2))
        areas.append(_triangle_area(p0, p1, p2))

    return tris, areas


def inside_polygon(
    x: float,
    y: float,
    tris: list[tuple[Vec2, Vec2, Vec2]],
    areas: list[float],
) -> bool:
    for (p0, p1, p2), area in zip(tris, areas, strict=True):
        if _inside_triangle(area, p0, p1, p2, x, y):
            return True
    return False


def initial_polygon_vertices(num_points: int, radius: float = 100.0) -> list[Vec2]:
    n = max(3, int(num_points))
    return [
        (radius * np.cos(i * 2 * np.pi / n), radius * np.sin(i * 2 * np.pi / n))
        for i in range(n)
    ]
