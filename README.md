# FloodSight

Interactive urban flood simulation and risk analysis mini-project (RNSIT Phase 2, SDG 11 Sustainable Cities and SDG 13 Climate Action).

FloodSight is a **decision-support prototype**, not a calibrated prediction model. It runs on **synthetic data only** and is not tied to any real city.

## Features

- Rainfall runoff, storm-drain removal (with blockage) and surface water accumulation on a 40x40 grid (20 m cells)
- Flood risk heatmap with five risk classes (none, low, moderate, high, severe) and hotspot ranking
- 2D and 3D terrain views with drain locations
- Analytics: water stored over time, drainage effectiveness, affected area
- Side-by-side scenario comparison (Compare tab)
- Flood-aware routing with Dijkstra vs dry-shortest route (Routes tab)
- CSV export of the current scenario

## Model summary

Rain becomes runoff using a per-cell runoff coefficient. Water moves between 4-neighbour cells according to water-surface elevation (closed boundaries), and drains remove water up to their capacity, reduced by the blockage percentage. Mass balance is checked in every run (mass error is 0.0 m3 in all experiments). Display maps are smoothed by 5x interpolation; the model itself stays 40x40.

## Run it

    cd FloodSight
    python3.12 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    streamlit run app.py

Run the tests:

    python -m pytest -q

Regenerate experiment results and figures:

    python run_experiments.py
    python make_figures.py

## Results (computed by run_experiments.py)

| Scenario | Rain (mm/h) | Blocked (%) | Drain capacity | Max depth (m) | Affected area (ha) | Final stored (m3) | Drainage effectiveness (%) |
|---|---|---|---|---|---|---|---|
| Normal rain | 25 | 10 | x1 | 0.525 | 3.20 | 7,193 | 38.0 |
| Heavy rain | 80 | 10 | x1 | 1.004 | 9.60 | 28,415 | 23.5 |
| Heavy rain + blocked drains | 80 | 60 | x1 | 1.046 | 10.48 | 32,320 | 13.0 |
| Heavy rain + improved drainage | 80 | 10 | x2 | 0.954 | 8.76 | 24,090 | 35.2 |

All scenarios last 60 minutes of rain followed by 60 minutes of drainage.

Route from cell (5,4) to (37,36), evaluated against peak flood depth:

| Scenario | Dry-shortest time (min) | Flood-aware time (min) | Dry-shortest max depth (m) | Flood-aware max depth (m) |
|---|---|---|---|---|
| Normal rain | 2.92 | 2.77 | 0.133 | 0.020 |
| Heavy rain | 3.51 | 3.39 | 0.359 | 0.263 |
| Heavy rain + blocked drains | 3.70 | 3.49 | 0.405 | 0.289 |
| Heavy rain + improved drainage | 3.37 | 3.29 | 0.334 | 0.231 |

## Project structure

    app.py                 Streamlit app (Risk map, Terrain, Analytics, Compare, Routes)
    run_experiments.py     Runs the four preset scenarios, writes results/*.csv
    make_figures.py        Builds HTML figures from results/*.csv
    floodsight/            terrain, simulation, analytics, routing modules
    data/                  Synthetic elevation, runoff, roads, drains
    tests/                 pytest tests (12)
    results/               Experiment outputs

## Limitations

- Synthetic terrain and drains; results are illustrative, not real-world forecasts.
- Simplified physics: no infiltration dynamics, no sewer network hydraulics, no open boundaries.
- Parameters (flow coefficient, risk bins, routing penalties) are not calibrated.
- Routing travel times are relative indicators, not real traffic estimates.

## Stack

Python 3.12, Streamlit, NumPy, Pandas, Plotly, NetworkX, pytest.
