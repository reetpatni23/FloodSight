"""Time-stepped grid flood simulation (simplified, physics-inspired).

Units: depth m, volume m3, rain mm/h, drain capacity m3/h, time s.
Each step: (1) rain -> runoff volume, (2) simultaneous 4-neighbour water
transfer driven by water-surface elevation, (3) drainage removal.
Boundaries are closed (no water leaves except through drains).
ASSUMPTION: flow_coeff is a numerical relaxation factor, not calibrated.
"""
import numpy as np
import pandas as pd

from floodsight.terrain import CELL_SIZE_M, GRID_SIZE, load_dataset

CELL_AREA_M2 = CELL_SIZE_M ** 2


def drains_to_grid(drains: pd.DataFrame, size: int = GRID_SIZE) -> np.ndarray:
    """Convert the drains table to a (size, size) capacity grid in m3/h."""
    g = np.zeros((size, size))
    np.add.at(g, (drains["row"].to_numpy(), drains["col"].to_numpy()),
              drains["capacity_m3_per_h"].to_numpy())
    return g


def simulate(elevation, runoff, drain_cap_grid, intensity_mm_h, duration_min,
             blockage_pct=0.0, post_rain_min=60, dt_s=60.0, flow_coeff=0.1):
    z = np.asarray(elevation, dtype=float)
    A = CELL_AREA_M2
    V = np.zeros_like(z)                      # water volume per cell (m3)
    depth_max = np.zeros_like(z)
    drain_step = drain_cap_grid * (1 - blockage_pct / 100.0) * dt_s / 3600.0
    rain_steps = int(round(duration_min * 60 / dt_s))
    n_steps = int(round((duration_min + post_rain_min) * 60 / dt_s))
    rain_depth = intensity_mm_h / 1000.0 * dt_s / 3600.0   # m per step

    tot_rain = tot_runoff = tot_drained = 0.0
    rows = []
    for k in range(n_steps):
        # 1) rainfall -> runoff
        if k < rain_steps:
            tot_rain += rain_depth * A * z.size
            add = runoff * rain_depth * A
            V += add
            tot_runoff += add.sum()

        # 2) simultaneous water transfer to 4 neighbours
        W = z + V / A
        Wp = np.pad(W, 1, mode="edge")        # edge pad => zero flux off-grid
        nbs = (Wp[:-2, 1:-1], Wp[2:, 1:-1], Wp[1:-1, :-2], Wp[1:-1, 2:])  # up, down, left, right
        out = [A * flow_coeff * np.maximum(W - nb, 0.0) for nb in nbs]
        total = out[0] + out[1] + out[2] + out[3]
        scale = np.minimum(1.0, V / np.maximum(total, 1e-12))  # cannot send more than it holds
        f_up, f_down, f_left, f_right = [o * scale for o in out]
        inflow = np.zeros_like(V)
        inflow[:-1, :] += f_up[1:, :]         # from cell below (it sent "up")
        inflow[1:, :] += f_down[:-1, :]       # from cell above (it sent "down")
        inflow[:, :-1] += f_left[:, 1:]
        inflow[:, 1:] += f_right[:, :-1]
        V = np.maximum(V - total * scale + inflow, 0.0)   # clip only float rounding

        # 3) drainage
        removed = np.minimum(V, drain_step)
        V -= removed
        tot_drained += removed.sum()

        depth_max = np.maximum(depth_max, V / A)
        rows.append({"time_min": (k + 1) * dt_s / 60.0,
                     "stored_m3": V.sum(), "drained_m3": tot_drained,
                     "rain_m3": tot_rain, "max_depth_m": (V / A).max()})

    return {
        "depth": V / A, "depth_max": depth_max,
        "series": pd.DataFrame(rows),
        "total_rain_m3": tot_rain, "total_runoff_m3": tot_runoff,
        "infiltrated_m3": tot_rain - tot_runoff,
        "drained_m3": tot_drained, "stored_m3": V.sum(),
        "mass_error_m3": tot_runoff - V.sum() - tot_drained,
    }


if __name__ == "__main__":
    d = load_dataset()
    cap = drains_to_grid(d["drains"])
    r = simulate(d["elevation"], d["runoff"], cap, intensity_mm_h=50, duration_min=60)
    for key in ["total_rain_m3", "total_runoff_m3", "infiltrated_m3",
                "drained_m3", "stored_m3", "mass_error_m3"]:
        print(f"{key:16s} {r[key]:14.4f}")
    print("max depth (m):", round(float(r["depth_max"].max()), 3))
    print("cells > 0.1 m at end:", int((r["depth"] > 0.1).sum()))