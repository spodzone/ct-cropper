import numpy as np

from ct_cropper.geometry import (
    Profile,
    build_polygon_tests,
    compute_bounds,
    initial_polygon_vertices,
    inside_polygon,
    interpolate_vertices,
)


def test_interpolate_between_profiles():
    profiles = [
        Profile(10, [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0)]),
        Profile(0, [(0.0, 0.0), (20.0, 0.0), (0.0, 20.0)]),
    ]
    mid = interpolate_vertices(5, profiles)
    assert len(mid) == 3
    assert mid[1][0] == 15.0


def test_inside_unit_square():
    verts = initial_polygon_vertices(4, radius=50)
    tris, areas = build_polygon_tests(verts, (100, 100))
    assert inside_polygon(50.5, 50.5, tris, areas)
    assert not inside_polygon(5.5, 5.5, tris, areas)


def test_bounds():
    profiles = [Profile(0, [(-10.0, -10.0), (10.0, 10.0)])]
    bounds = compute_bounds(profiles, (100, 100, 10), 0, 5)
    assert bounds is not None
    min_b, max_b = bounds
    assert min_b[2] == 0
    assert max_b[2] == 5
