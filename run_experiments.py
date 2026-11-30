"""Run the four preset scenarios and save real computed results to results/."""
import pandas as pd

from floodsight.analytics import summarize
from floodsight.routing import compare_routes
from floodsight.simulation import drains_to_grid, simulate
from floodsight.terrain import load_dataset

SCENARIOS = {
    "Normal rain": dict(rain=25, dur=60, block=10, cap=1.0),
    "Heavy rain": dict(rain=80, dur=60, block=10, cap=1.0),
    "Heavy rain + blocked drains": dict(rain=80, dur=60, block=60, cap=1.0),
    "Heavy rain + improved drainage": dict(rain=80, dur=60, block=10, cap=2.0),
}
START, END = (5, 4), (37, 36)


def main():
    d = load_dataset()
    base_cap = drains_to_grid(d["drains"])
    rows, series_all = [], []
    for name, p in SCENARIOS.items():
        res = simulate(d["elevation"], d["runoff"], base_cap * p["cap"],
                       p["rain"], p["dur"], blockage_pct=p["block"])
        s = summarize(res)
        dry, flood = compare_routes(d["roads"], res["depth_max"], START, END)
        rows.append({
            "scenario": name, "rain_mm_h": p["rain"], "duration_min": p["dur"],
            "blockage_pct": p["block"], "capacity_x": p["cap"],
            "max_depth_m": s["max_depth_m"], "affected_area_ha": s["affected_area_ha"],
            "peak_stored_m3": s["peak_stored_m3"], "final_stored_m3": s["final_stored_m3"],
            "drained_m3": s["drained_m3"],
            "drainage_effectiveness_pct": s["drainage_effectiveness_pct"],
            "mass_error_m3": res["mass_error_m3"],
            "dry_route_time_min": dry["time_min"], "dry_route_max_depth_m": dry["max_depth_m"],
            "flood_route_time_min": flood["time_min"] if flood else None,
            "flood_route_max_depth_m": flood["max_depth_m"] if flood else None,
        })
        ts = res["series"].copy()
        ts.insert(0, "scenario", name)
        series_all.append(ts)

    summary = pd.DataFrame(rows).round(3)
    summary.to_csv("results/scenario_summary.csv", index=False)
    pd.concat(series_all).to_csv("results/scenario_timeseries.csv", index=False)
    print(summary.T.to_string())


main()
