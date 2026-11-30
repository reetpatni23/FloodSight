"""Build comparison figures from results/*.csv (real computed data only)."""
import pandas as pd
import plotly.express as px

s = pd.read_csv("results/scenario_summary.csv")
ts = pd.read_csv("results/scenario_timeseries.csv")

fig1 = px.line(ts, x="time_min", y="stored_m3", color="scenario",
               title="Water stored on surface over time",
               labels={"time_min": "Time (min)", "stored_m3": "Stored water (m³)"})
fig1.write_html("results/fig_accumulation.html")

fig2 = px.bar(s, x="scenario", y="max_depth_m", color="scenario",
              title="Maximum flood depth by scenario",
              labels={"max_depth_m": "Max depth (m)", "scenario": ""})
fig2.update_layout(showlegend=False)
fig2.write_html("results/fig_max_depth.html")

fig3 = px.bar(s, x="scenario", y="drainage_effectiveness_pct", color="scenario",
              title="Drainage effectiveness by scenario",
              labels={"drainage_effectiveness_pct": "Effectiveness (%)", "scenario": ""})
fig3.update_layout(showlegend=False)
fig3.write_html("results/fig_drainage.html")
print("saved 3 figures")
