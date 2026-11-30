"""Validation tests for the flood engine (run with: python -m pytest -v)."""
import numpy as np
import pytest

from floodsight.simulation import drains_to_grid, simulate
from floodsight.terrain import load_dataset


@pytest.fixture(scope="module")
def data():
    d = load_dataset()
    return d["elevation"], d["runoff"], drains_to_grid(d["drains"])


def run(data, rain=50, dur=60, block=0.0, cap_scale=1.0):
    z, c, cap = data
    return simulate(z, c, cap * cap_scale, rain, dur, blockage_pct=block)


def test_zero_rain_zero_accumulation(data):
    r = run(data, rain=0)
    assert r["stored_m3"] == 0 and r["depth_max"].max() == 0


def test_more_rain_more_water(data):
    stored = [run(data, rain=i)["stored_m3"] for i in (20, 50, 100)]
    assert stored[0] < stored[1] < stored[2]


def test_more_drainage_less_water(data):
    assert run(data, cap_scale=2.0)["stored_m3"] < run(data)["stored_m3"]


def test_full_blockage_removes_nothing(data):
    r = run(data, block=100)
    assert r["drained_m3"] == 0
    assert r["stored_m3"] == pytest.approx(r["total_runoff_m3"], abs=1e-6)


def test_mass_balance_all_scenarios(data):
    for rain, block in [(20, 0), (50, 0), (100, 0), (100, 60)]:
        assert abs(run(data, rain=rain, block=block)["mass_error_m3"]) < 1e-6


def test_no_negative_depth(data):
    assert run(data, rain=120)["depth"].min() >= 0


def test_deterministic(data):
    a, b = run(data, rain=80), run(data, rain=80)
    assert np.array_equal(a["depth"], b["depth"])


def test_water_moves_downhill():
    # 5x9 slope falling to the right; rain falls only on cell (2, 2)
    col = np.tile(np.arange(9), (5, 1)).astype(float)
    z = 10.0 - 0.5 * col
    runoff = np.zeros_like(z)
    runoff[2, 2] = 1.0
    r = simulate(z, runoff, np.zeros_like(z), 50, 30, post_rain_min=60)
    centroid = (r["depth"] * col).sum() / r["depth"].sum()
    assert centroid > 2.5
    assert abs(r["mass_error_m3"]) < 1e-9