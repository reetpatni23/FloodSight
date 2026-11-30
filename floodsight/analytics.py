"""Risk classification and summary metrics (computed from simulation output).

ASSUMPTION: depth thresholds are illustrative scenario categories,
not official flood-hazard standards.
"""
import numpy as np
import pandas as pd

from floodsight.simulation import CELL_AREA_M2

RISK_LABELS = ["None", "Low", "Moderate", "High", "Severe"]
RISK_BINS_M = [0.02, 0.10, 0.30, 0.60]   # upper edges between classes (m)
RISK_COLORS = ["#1f2a44", "#2ecc71", "#f1c40f", "#e67e22", "#e74c3c"]
AFFECTED_DEPTH_M = 0.10                  # a cell is "affected" at/above this peak depth


def classify_risk(depth) -> np.ndarray:
    """Integer risk level 0-4 for each cell (index into RISK_LABELS)."""
    return np.digitize(np.asarray(depth), RISK_BINS_M)


def summarize(result: dict, top_n: int = 5) -> dict:
    """KPIs from a simulate() result. Risk uses PEAK depth during the event."""
    peak = result["depth_max"]
    level = classify_risk(peak)
    counts = np.bincount(level.ravel(), minlength=len(RISK_LABELS))
    affected = peak >= AFFECTED_DEPTH_M
    runoff = result["total_runoff_m3"]
    idx = np.argsort(peak.ravel())[::-1][:top_n]
    hotspots = pd.DataFrame({
        "row": idx // peak.shape[1], "col": idx % peak.shape[1],
        "peak_depth_m": np.round(peak.ravel()[idx], 3)})
    return {
        "max_depth_m": float(peak.max()),
        "affected_cells": int(affected.sum()),
        "affected_area_ha": float(affected.sum() * CELL_AREA_M2 / 10_000),
        "affected_pct": float(100 * affected.mean()),
        "peak_stored_m3": float(result["series"]["stored_m3"].max()),
        "final_stored_m3": float(result["stored_m3"]),
        "drained_m3": float(result["drained_m3"]),
        "drainage_effectiveness_pct": float(100 * result["drained_m3"] / runoff) if runoff > 0 else 0.0,
        "risk_counts": dict(zip(RISK_LABELS, counts.astype(int).tolist())),
        "risk_pct": dict(zip(RISK_LABELS, np.round(100 * counts / peak.size, 1).tolist())),
        "hotspots": hotspots,
    }


if __name__ == "__main__":
    from floodsight.simulation import drains_to_grid, simulate
    from floodsight.terrain import load_dataset

    d = load_dataset()
    r = simulate(d["elevation"], d["runoff"], drains_to_grid(d["drains"]), 50, 60)
    s = summarize(r)
    for k, v in s.items():
        if k != "hotspots":
            print(f"{k:28s} {v}")
    print("top hotspots:\n", s["hotspots"].to_string(index=False))