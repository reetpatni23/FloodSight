"""Flood-aware routing on the synthetic road network (NetworkX Dijkstra).

Edge cost = travel time (s) * (1 + penalty), where penalty grows with the
water depth on the road cells. Cells deeper than IMPASSABLE_M are removed.
ASSUMPTIONS: speed and penalty factors are illustrative, not calibrated.
"""
import networkx as nx
import numpy as np

from floodsight.terrain import CELL_SIZE_M

FREE_SPEED_MS = 8.0       # ~29 km/h urban free-flow speed
PENALTY_PER_M = 20.0      # extra cost multiplier per metre of water depth
IMPASSABLE_M = 0.30       # road cell closed above this depth


def build_graph(roads: np.ndarray, depth=None, flood_aware: bool = True) -> nx.Graph:
    """Grid graph over road cells. depth=None or flood_aware=False => dry baseline."""
    g = nx.Graph()
    rows, cols = np.nonzero(roads)
    d = np.zeros(roads.shape) if (depth is None or not flood_aware) else np.asarray(depth)
    for r, c in zip(rows, cols):
        if d[r, c] <= IMPASSABLE_M:
            g.add_node((int(r), int(c)))
    for r, c in list(g.nodes):
        for dr, dc in ((1, 0), (0, 1)):
            n = (r + dr, c + dc)
            if n in g:
                mean_d = (d[r, c] + d[n]) / 2
                t = CELL_SIZE_M / FREE_SPEED_MS
                g.add_edge((r, c), n, weight=t * (1 + PENALTY_PER_M * mean_d))
    return g


def _stats(g, path, depth):
    if path is None:
        return None
    dd = np.asarray(depth)
    depths = [dd[p] for p in path]
    return {"path": path, "cells": len(path),
            "distance_m": (len(path) - 1) * CELL_SIZE_M,
            "time_min": nx.path_weight(g, path, "weight") / 60.0,
            "max_depth_m": float(max(depths)),
            "mean_depth_m": float(np.mean(depths))}


def compare_routes(roads, depth, start, end):
    """Return (dry_route, flood_route) stats for start/end road cells (row, col).

    dry_route   : shortest path ignoring water, then evaluated against the flood.
    flood_route : Dijkstra on the flood-penalised graph (None if no passable route).
    Costs in both are flood-penalised so times are directly comparable.
    """
    g_dry = build_graph(roads, None)
    g_flood = build_graph(roads, depth, flood_aware=True)
    dry_path = nx.dijkstra_path(g_dry, start, end, weight="weight")
    # Evaluate the dry path under flood costs (full graph, no closures)
    g_eval = nx.Graph()
    dd = np.asarray(depth)
    for r, c in zip(*np.nonzero(roads)):
        g_eval.add_node((int(r), int(c)))
    for r, c in list(g_eval.nodes):
        for dr, dc in ((1, 0), (0, 1)):
            n = (r + dr, c + dc)
            if n in g_eval:
                md = (dd[r, c] + dd[n]) / 2
                g_eval.add_edge((r, c), n, weight=CELL_SIZE_M / FREE_SPEED_MS * (1 + PENALTY_PER_M * md))
    dry = _stats(g_eval, dry_path, depth)
    try:
        fp = nx.dijkstra_path(g_flood, start, end, weight="weight")
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        fp = None
    return dry, (_stats(g_flood, fp, depth) if fp else None)


if __name__ == "__main__":
    from floodsight.simulation import drains_to_grid, simulate
    from floodsight.terrain import load_dataset

    d = load_dataset()
    r = simulate(d["elevation"], d["runoff"], drains_to_grid(d["drains"]), 50, 60)
    start, end = (5, 4), (37, 36)
    dry, flood = compare_routes(d["roads"], r["depth"], start, end)
    for name, s in (("dry-shortest", dry), ("flood-aware", flood)):
        if s is None:
            print(name, "-> no passable route")
        else:
            print(f"{name:13s} dist={s['distance_m']:.0f} m  time={s['time_min']:.2f} min  "
                  f"max_depth={s['max_depth_m']:.3f} m  mean_depth={s['mean_depth_m']:.3f} m")
    print("same path:", flood is not None and dry["path"] == flood["path"])