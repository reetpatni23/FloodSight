"""Synthetic terrain generation for FloodSight (SYNTHETIC DATA)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

GRID_SIZE = 40            # cells per side
CELL_SIZE_M = 20.0        # each cell is 20 m x 20 m
BASE_ELEVATION_M = 900.0  # synthetic datum, roughly Bengaluru plateau height


def generate_elevation(seed: int = 42, size: int = GRID_SIZE) -> np.ndarray:
    """Return a (size, size) array of ground elevation in metres.

    Built from smooth mathematical features, so neighbouring cells are
    spatially coherent: regional slope + hills + depressions + a valley
    + small low-amplitude undulation.
    """
    rng = np.random.default_rng(seed)
    row, col = np.mgrid[0:size, 0:size].astype(float)
    xn, yn = col / (size - 1), row / (size - 1)  # normalised 0..1

    # Regional slope: high in north-west, low in south-east (~6 m drop)
    z = BASE_ELEVATION_M + 6.0 * (1.0 - 0.6 * xn - 0.4 * yn)

    def bump(cx, cy, sx, sy, amp):
        return amp * np.exp(-(((xn - cx) / sx) ** 2 + ((yn - cy) / sy) ** 2) / 2)

    # Hills (+) and depressions (-): cx, cy, sx, sy, amplitude (m)
    for cx, cy, sx, sy, amp in [
        (0.20, 0.25, 0.15, 0.15, 3.0),
        (0.75, 0.20, 0.12, 0.12, 2.0),
        (0.55, 0.60, 0.09, 0.09, -3.0),
        (0.30, 0.80, 0.08, 0.10, -2.5),
        (0.85, 0.85, 0.07, 0.07, -2.0),
    ]:
        z += bump(cx, cy, sx, sy, amp)

    # Meandering valley (natural drainage channel)
    centre = 0.45 + 0.15 * np.sin(2 * np.pi * xn)
    z -= 1.5 * np.exp(-((yn - centre) ** 2) / (2 * 0.04 ** 2))

    # Gentle undulation: a few seeded sinusoids (smooth, not per-cell noise)
    for _ in range(4):
        fx, fy = rng.uniform(2, 6, size=2)
        px, py = rng.uniform(0, 2 * np.pi, size=2)
        z += 0.15 * np.sin(2 * np.pi * fx * xn + px) * np.sin(2 * np.pi * fy * yn + py)

    return np.round(z, 2)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ROAD_ROWS = [5, 13, 21, 29, 37]   # east-west roads
ROAD_COLS = [4, 12, 20, 28, 36]   # north-south roads
RUNOFF_ROAD = 0.95


def generate_roads(size: int = GRID_SIZE) -> np.ndarray:
    """Boolean (size, size) mask: True where a road cell exists."""
    mask = np.zeros((size, size), dtype=bool)
    mask[ROAD_ROWS, :] = True
    mask[:, ROAD_COLS] = True
    return mask


def generate_runoff_coeff(size: int = GRID_SIZE) -> np.ndarray:
    """Runoff coefficient C (0-1): fraction of rain that becomes surface runoff.

    Dense commercial core = high C, parks = low C, roads = 0.95.
    """
    row, col = np.mgrid[0:size, 0:size].astype(float)
    xn, yn = col / (size - 1), row / (size - 1)

    def zone(cx, cy, s, amp):
        return amp * np.exp(-(((xn - cx) ** 2 + (yn - cy) ** 2) / (2 * s ** 2)))

    c = np.full((size, size), 0.65)
    c += zone(0.50, 0.50, 0.18, 0.25)   # commercial core
    c += zone(0.20, 0.75, 0.10, -0.35)  # park 1
    c += zone(0.80, 0.30, 0.10, -0.35)  # park 2
    c = np.clip(c, 0.25, 0.90)
    c[generate_roads(size)] = RUNOFF_ROAD
    return np.round(c, 2)


def generate_drains(seed: int = 42, size: int = GRID_SIZE) -> pd.DataFrame:
    """Storm drains along roads. Capacity in m3/h per drain cell."""
    rng = np.random.default_rng(seed + 2)
    cells = []
    for r in ROAD_ROWS:
        cells += [(r, c) for c in range(size) if c % 4 == 2]
    for c in ROAD_COLS:
        cells += [(r, c) for r in range(size) if r % 4 == 2]
    cap = np.round(rng.uniform(60, 140, size=len(cells)), 1)
    return pd.DataFrame({"row": [x[0] for x in cells],
                         "col": [x[1] for x in cells],
                         "capacity_m3_per_h": cap})


def build_dataset(seed: int = 42) -> dict:
    return {
        "elevation": generate_elevation(seed),
        "runoff": generate_runoff_coeff(),
        "roads": generate_roads(),
        "drains": generate_drains(seed),
    }


def save_dataset(seed: int = 42, folder: Path = DATA_DIR) -> None:
    folder.mkdir(exist_ok=True)
    d = build_dataset(seed)
    np.savetxt(folder / "elevation.csv", d["elevation"], fmt="%.2f", delimiter=",")
    np.savetxt(folder / "runoff_coeff.csv", d["runoff"], fmt="%.2f", delimiter=",")
    r, c = np.nonzero(d["roads"])
    pd.DataFrame({"row": r, "col": c}).to_csv(folder / "roads.csv", index=False)
    d["drains"].to_csv(folder / "drains.csv", index=False)
    meta = {
        "data_type": "SYNTHETIC (procedurally generated, not real survey data)",
        "seed": seed, "grid_size": GRID_SIZE, "cell_size_m": CELL_SIZE_M,
        "elevation_unit": "m", "drain_capacity_unit": "m3/h per drain cell",
        "note": "Prototype scenario data; not calibrated to any real city.",
    }
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2))


def load_dataset(folder: Path = DATA_DIR) -> dict:
    roads_df = pd.read_csv(folder / "roads.csv")
    roads = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
    roads[roads_df["row"], roads_df["col"]] = True
    return {
        "elevation": np.loadtxt(folder / "elevation.csv", delimiter=","),
        "runoff": np.loadtxt(folder / "runoff_coeff.csv", delimiter=","),
        "roads": roads,
        "drains": pd.read_csv(folder / "drains.csv"),
    }


if __name__ == "__main__":
    save_dataset()
    d = load_dataset()
    print("elevation:", d["elevation"].shape, "| runoff range:",
          d["runoff"].min(), "-", d["runoff"].max())
    print("road cells:", int(d["roads"].sum()), "| drains:", len(d["drains"]),
          "| total capacity (m3/h):", round(d["drains"]["capacity_m3_per_h"].sum(), 1))