"""Routing tests (run with: python -m pytest -v)."""
import numpy as np

from floodsight.routing import IMPASSABLE_M, compare_routes
from floodsight.terrain import generate_roads

ROADS = generate_roads()
START, END = (5, 4), (37, 36)


def test_dry_city_same_route():
    dry, flood = compare_routes(ROADS, np.zeros(ROADS.shape), START, END)
    assert dry["path"] == flood["path"]
    assert dry["distance_m"] == 1280


def test_flooded_road_triggers_detour():
    dry0, _ = compare_routes(ROADS, np.zeros(ROADS.shape), START, END)
    depth = np.zeros(ROADS.shape)
    for cell in dry0["path"][10:14]:           # flood 4 cells on the dry route
        depth[cell] = 0.2
    _, flood = compare_routes(ROADS, depth, START, END)
    assert flood["path"] != dry0["path"]
    assert flood["max_depth_m"] < 0.2


def test_impassable_road_avoided():
    dry0, _ = compare_routes(ROADS, np.zeros(ROADS.shape), START, END)
    depth = np.zeros(ROADS.shape)
    depth[dry0["path"][10]] = IMPASSABLE_M + 0.1
    _, flood = compare_routes(ROADS, depth, START, END)
    assert dry0["path"][10] not in flood["path"]


def test_no_route_when_fully_flooded():
    depth = np.where(ROADS, IMPASSABLE_M + 0.5, 0.0)
    _, flood = compare_routes(ROADS, depth, START, END)
    assert flood is None