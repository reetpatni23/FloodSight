"""FloodSight: interactive urban flood scenario simulator (Streamlit)."""
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from floodsight.analytics import RISK_COLORS, RISK_LABELS, classify_risk, summarize
from floodsight.simulation import drains_to_grid, simulate
from floodsight.terrain import CELL_SIZE_M, ROAD_COLS, ROAD_ROWS, load_dataset
from floodsight.routing import compare_routes

st.set_page_config(page_title="FloodSight", page_icon="🌊", layout="wide")

PRESETS = {
    "Custom": None,
    "Normal rain": dict(rain=25, dur=60, block=10, cap=1.0),
    "Heavy rain": dict(rain=80, dur=60, block=10, cap=1.0),
    "Heavy rain + blocked drains": dict(rain=80, dur=60, block=60, cap=1.0),
    "Heavy rain + improved drainage": dict(rain=80, dur=60, block=10, cap=2.0),
}


@st.cache_data
def get_data():
    return load_dataset()


@st.cache_data
def run_sim(rain, dur, block, cap_scale):
    d = get_data()
    cap = drains_to_grid(d["drains"]) * cap_scale
    return simulate(d["elevation"], d["runoff"], cap, rain, dur, blockage_pct=block)


def sidebar_params():
    st.sidebar.title("🌊 FloodSight")
    st.sidebar.caption("Scenario simulation & decision-support prototype")
    preset = st.sidebar.selectbox("Preset scenario", list(PRESETS))
    p = PRESETS[preset] or dict(rain=50, dur=60, block=0, cap=1.0)
    locked = PRESETS[preset] is not None
    rain = st.sidebar.slider("Rainfall intensity (mm/h)", 0, 150, p["rain"], 5, disabled=locked)
    dur = st.sidebar.slider("Rainfall duration (min)", 10, 180, p["dur"], 10, disabled=locked)
    block = st.sidebar.slider("Drain blockage (%)", 0, 100, p["block"], 5, disabled=locked)
    cap = st.sidebar.slider("Drainage capacity multiplier", 0.5, 3.0, p["cap"], 0.25, disabled=locked)
    if locked:
        st.sidebar.info("Preset active. Choose 'Custom' to edit sliders.")
    return preset, p["rain"] if locked else rain, p["dur"] if locked else dur, \
        p["block"] if locked else block, p["cap"] if locked else cap


def upsample(a, f=5):
    """Bilinear upsampling for display only (the model stays 40x40)."""
    n = a.shape[0]
    idx = np.arange(n)
    xs = np.linspace(0, n - 1, (n - 1) * f + 1)
    tmp = np.array([np.interp(xs, idx, r) for r in a])
    return np.array([np.interp(xs, idx, c) for c in tmp.T]).T, xs


def hillshade(z_up, f=5):
    gy, gx = np.gradient(z_up, CELL_SIZE_M / f)
    slope = np.arctan(np.hypot(gx, gy) * 25)          # 25x vertical exaggeration
    aspect = np.arctan2(gy, -gx)
    az, alt = np.radians(315), np.radians(40)
    sh = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    return (sh - sh.min()) / (sh.max() - sh.min() + 1e-9)


def base_map(fig, z, f=5):
    zu, xs = upsample(z, f)
    fig.add_trace(go.Heatmap(z=hillshade(zu, f), x=xs, y=xs, showscale=False, hoverinfo="skip",
                             colorscale=[[0, "#171b28"], [1, "#8d97ab"]]))
    return zu, xs


def style_map(fig, h=640, w=720):
    for r in ROAD_ROWS:
        fig.add_shape(type="line", x0=0, x1=39, y0=r, y1=r, layer="above",
                      line=dict(color="rgba(255,255,255,0.30)", width=1.2, dash="dot"))
    for c in ROAD_COLS:
        fig.add_shape(type="line", x0=c, x1=c, y0=0, y1=39, layer="above",
                      line=dict(color="rgba(255,255,255,0.30)", width=1.2, dash="dot"))
    fig.update_xaxes(range=[0, 39], constrain="domain", showgrid=False, zeroline=False,
                     title="Column (1 cell = 20 m)")
    fig.update_yaxes(range=[39, 0], scaleanchor="x", constrain="domain", showgrid=False,
                     zeroline=False, title="Row (1 cell = 20 m)")
    fig.update_layout(template="plotly_dark", height=h, width=w, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def risk_heatmap(peak, elevation, h=640, w=720):
    fig = go.Figure()
    base_map(fig, elevation)
    pu, xs = upsample(peak)
    pu = np.where(pu >= 0.02, pu, np.nan)             # dry = transparent, shows terrain
    fig.add_trace(go.Heatmap(
        z=pu, x=xs, y=xs, zmin=0, zmax=1.0, opacity=0.88,
        colorscale=[[0, "#2ecc71"], [0.1, "#a8d84a"], [0.3, "#f1c40f"], [0.6, "#e67e22"], [1, "#c0392b"]],
        hovertemplate="col %{x:.0f}, row %{y:.0f}<br>peak depth %{z:.2f} m<extra></extra>",
        colorbar=dict(title="Peak depth", thickness=14, len=0.8,
                      tickvals=[0.02, 0.10, 0.30, 0.60, 1.0],
                      ticktext=["Low ≥2 cm", "Moderate ≥10 cm", "High ≥30 cm", "Severe ≥60 cm", "1 m"])))
    return style_map(fig, h, w)

def fix_layout(fig, height=420):
    fig.update_layout(template="plotly_dark", height=height,
                      margin=dict(l=10, r=10, t=60, b=60),
                      title=dict(x=0, xanchor="left", y=0.95),
                      legend=dict(orientation="h", x=0, y=-0.22, yanchor="top"))
    return fig


def terrain_fig(z, drains, mode):
    if mode == "3D surface":
        zu, xs = upsample(z, 3)
        fig = go.Figure(go.Surface(
            z=zu, x=xs, y=xs, colorscale="Earth",
            colorbar=dict(title="Elevation (m)", thickness=14),
            lighting=dict(ambient=0.55, diffuse=0.9, specular=0.15, roughness=0.8),
            lightposition=dict(x=-200, y=-200, z=400)))
        fig.update_layout(template="plotly_dark", height=620, margin=dict(l=0, r=0, t=10, b=0),
                          scene=dict(aspectratio=dict(x=1, y=1, z=0.3), xaxis_title="Column",
                                     yaxis_title="Row", zaxis_title="Elevation (m)"))
        return fig
    fig = go.Figure()
    zu, xs = base_map(fig, z)
    fig.add_trace(go.Heatmap(z=zu, x=xs, y=xs, colorscale="Earth", opacity=0.6,
                             colorbar=dict(title="Elevation (m)", thickness=14, len=0.8),
                             hovertemplate="col %{x:.0f}, row %{y:.0f}<br>%{z:.2f} m<extra></extra>"))
    fig.add_trace(go.Contour(z=zu, x=xs, y=xs, ncontours=12, showscale=False, hoverinfo="skip",
                             contours=dict(coloring="lines"),
                             line=dict(color="rgba(255,255,255,0.35)", width=0.6)))
    fig.add_trace(go.Scatter(x=drains["col"], y=drains["row"], mode="markers", name="Storm drains",
                             marker=dict(size=5, color="#00e5ff", symbol="diamond"),
                             customdata=drains["capacity_m3_per_h"],
                             hovertemplate="drain: %{customdata:.0f} m³/h<extra></extra>"))
    return style_map(fig)


def timeseries_fig(series):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=series["time_min"], y=series["stored_m3"], name="Stored on surface",
                             fill="tozeroy", line=dict(color="#3498db")))
    fig.add_trace(go.Scatter(x=series["time_min"], y=series["drained_m3"], name="Cumulative drained",
                             line=dict(color="#2ecc71")))
    fig.add_trace(go.Scatter(x=series["time_min"], y=series["rain_m3"], name="Cumulative rainfall",
                             line=dict(color="#95a5a6", dash="dot")))
    fig.update_xaxes(title="Time (min)")
    fig.update_yaxes(title="Volume (m³)")
    fig.update_layout(title="Water accumulation over time")
    return fix_layout(fig)


def risk_bar_fig(s):
    labels = list(s["risk_pct"])
    fig = go.Figure(go.Bar(x=labels, y=[s["risk_pct"][k] for k in labels],
                           marker_color=RISK_COLORS,
                           text=[f"{s['risk_counts'][k]} cells" for k in labels],
                           textposition="outside"))
    fig.update_yaxes(title="Share of grid (%)")
    fig.update_layout(title="Risk distribution (peak depth)")
    return fix_layout(fig)


def main():
    preset, rain, dur, block, cap = sidebar_params()
    d = get_data()
    res = run_sim(rain, dur, block, cap)
    s = summarize(res)
    st.sidebar.divider()
    st.sidebar.caption("Export current scenario")
    summary = pd.DataFrame([{
        "rain_mm_h": rain, "duration_min": dur, "blockage_pct": block, "capacity_x": cap,
        "max_depth_m": s["max_depth_m"], "affected_area_ha": s["affected_area_ha"],
        "final_stored_m3": s["final_stored_m3"], "drained_m3": s["drained_m3"],
        "drainage_effectiveness_pct": s["drainage_effectiveness_pct"],
        "mass_error_m3": res["mass_error_m3"]}])
    st.sidebar.download_button("⬇ Summary (CSV)", summary.to_csv(index=False),
                               "floodsight_summary.csv", "text/csv")
    st.sidebar.download_button("⬇ Time series (CSV)", res["series"].to_csv(index=False),
                               "floodsight_timeseries.csv", "text/csv")
    st.sidebar.download_button("⬇ Peak depth grid (CSV)",
                               pd.DataFrame(res["depth_max"]).round(4).to_csv(index_label="row"),
                               "floodsight_peak_depth.csv", "text/csv")   

    st.title("FloodSight")
    st.caption("Synthetic data | simplified physics-inspired model | not calibrated to any real city")
    st.caption(f"Scenario: **{preset}** | {rain} mm/h for {dur} min | {block}% blocked | drain capacity x{cap}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Max water depth", f"{s['max_depth_m']:.2f} m")
    c2.metric("Affected area", f"{s['affected_area_ha']:.1f} ha",
              f"{s['affected_pct']:.1f}% of grid", delta_color="off", delta_arrow="off")
    c3.metric("Water stored (end)", f"{s['final_stored_m3']:,.0f} m³")
    c4.metric("Drainage effectiveness", f"{s['drainage_effectiveness_pct']:.1f}%")

    tab_risk, tab_terrain, tab_an, tab_cmp, tab_routes = st.tabs(
        ["Risk map", "Terrain", "Analytics", "Compare", "Routes"])

    with tab_risk:
        left, right = st.columns([3, 2])
        left.plotly_chart(risk_heatmap(res["depth_max"], d["elevation"]), use_container_width=False)
        with right:
            st.markdown("##### Risk distribution")
            st.dataframe({"Risk": list(s["risk_counts"]), "Cells": list(s["risk_counts"].values()),
                          "Share (%)": list(s["risk_pct"].values())},
                         hide_index=True, use_container_width=True)
            st.caption("Map shows PEAK water depth over terrain relief; dry cells are transparent. "
                       "Dotted lines = synthetic road grid. Display is smoothed by interpolation; "
                       "the model runs on a 40×40 grid. "
                       f"Mass-balance error: {res['mass_error_m3']:.2e} m³.")

    with tab_terrain:
        mode = st.radio("View", ["2D map + drains", "3D surface"], horizontal=True)
        st.plotly_chart(terrain_fig(d["elevation"], d["drains"], mode),
                        use_container_width=(mode == "3D surface"))
        st.caption("SYNTHETIC elevation (m above an arbitrary datum), with contour lines. "
                   "Cyan diamonds = storm drains (hover for capacity in m³/h).")

    with tab_an:
        a, b = st.columns(2)
        a.plotly_chart(timeseries_fig(res["series"]), use_container_width=True)
        b.plotly_chart(risk_bar_fig(s), use_container_width=True)
        st.subheader("Top flood hotspots")
        hs = s["hotspots"].rename(columns={"row": "Row", "col": "Column", "peak_depth_m": "Peak depth (m)"})
        hs["Peak depth (m)"] = hs["Peak depth (m)"].map("{:.3f}".format)
        st.columns([1, 1])[0].dataframe(hs.astype(str), hide_index=True, use_container_width=True)

    with tab_cmp:
        opts = {"Current sidebar settings": dict(rain=rain, dur=dur, block=block, cap=cap)}
        opts.update({k: v for k, v in PRESETS.items() if v})
        names = list(opts)
        runs = {}
        for col, tag, default in zip(st.columns(2), "AB",
                                     ["Heavy rain + blocked drains", "Heavy rain + improved drainage"]):
            nm = col.selectbox(f"Scenario {tag}", names, index=names.index(default), key=f"cmp_{tag}")
            p = opts[nm]
            r = run_sim(p["rain"], p["dur"], p["block"], p["cap"])
            runs[tag] = (nm, r, summarize(r))
            col.caption(f"{p['rain']} mm/h for {p['dur']} min | {p['block']}% blocked | capacity x{p['cap']}")
            col.plotly_chart(risk_heatmap(r["depth_max"], d["elevation"], h=460, w=None),
                             use_container_width=True, key=f"cmpmap_{tag}")

        (na, ra, sa), (nb, rb, sb) = runs["A"], runs["B"]
        rows = [("Max water depth (m)", "max_depth_m"), ("Affected area (ha)", "affected_area_ha"),
                ("Peak surface storage (m³)", "peak_stored_m3"), ("Final stored water (m³)", "final_stored_m3"),
                ("Water drained (m³)", "drained_m3"),
                ("Drainage effectiveness (%)", "drainage_effectiveness_pct")]
        st.subheader("Computed comparison")
        st.dataframe(pd.DataFrame({"Metric": [r[0] for r in rows],
                                   "A": [round(sa[r[1]], 2) for r in rows],
                                   "B": [round(sb[r[1]], 2) for r in rows],
                                   "B − A": [round(sb[r[1]] - sa[r[1]], 2) for r in rows]}),
                     hide_index=True, use_container_width=True)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ra["series"]["time_min"], y=ra["series"]["stored_m3"],
                                 name=f"A: {na}", line=dict(color="#e67e22")))
        fig.add_trace(go.Scatter(x=rb["series"]["time_min"], y=rb["series"]["stored_m3"],
                                 name=f"B: {nb}", line=dict(color="#3498db")))
        fig.update_xaxes(title="Time (min)")
        fig.update_yaxes(title="Water stored on surface (m³)")
        fig.update_layout(title="Water accumulation: A vs B")
        st.plotly_chart(fix_layout(fig), use_container_width=True)
        st.caption("Both scenarios are full simulation runs on the same synthetic terrain; "
                   "every number above is computed, not preset.")    

    with tab_routes:
        cells = [(int(r), int(c)) for r, c in zip(*np.where(d["roads"]))]
        fmt = lambda p: f"row {p[0]}, col {p[1]}"
        k1, k2 = st.columns(2)
        start = k1.selectbox("Start (road cell)", cells, index=cells.index((5, 4)), format_func=fmt)
        end = k2.selectbox("End (road cell)", cells, index=cells.index((37, 36)), format_func=fmt)
        dry, flood = compare_routes(d["roads"], res["depth_max"], start, end)

        fig = risk_heatmap(res["depth_max"], d["elevation"], h=560, w=None)
        for stats, name, color in [(dry, "Dry-shortest", "#ffffff"), (flood, "Flood-aware", "#00e5ff")]:
            if stats:
                fig.add_trace(go.Scatter(x=[p[1] for p in stats["path"]], y=[p[0] for p in stats["path"]],
                                         mode="lines", name=name, line=dict(color=color, width=4)))
        fig.add_trace(go.Scatter(x=[start[1], end[1]], y=[start[0], end[0]], mode="markers+text",
                                 text=["Start", "End"], textposition="top center", showlegend=False,
                                 marker=dict(size=12, color="black", line=dict(color="white", width=2))))
        st.plotly_chart(fig, use_container_width=True)

        if flood is None:
            st.warning("No passable flood-aware route exists between these points (roads closed at ≥ 30 cm).")
        rows = [("Distance (m)", "distance_m"), ("Travel time (min)", "time_min"),
                ("Max depth on route (m)", "max_depth_m"), ("Mean depth on route (m)", "mean_depth_m")]
        st.dataframe(pd.DataFrame({
            "Metric": [r[0] for r in rows],
            "Dry-shortest": [round(dry[r[1]], 3) for r in rows],
            "Flood-aware": [round(flood[r[1]], 3) if flood else None for r in rows]}),
            hide_index=True, use_container_width=True)
        st.caption("Routes use the peak-depth map of the current sidebar scenario. "
                   "Dry-shortest ignores water but is evaluated against it; "
                   f"flood-aware avoids deep water (closed at {0.30:.2f} m).")

main()