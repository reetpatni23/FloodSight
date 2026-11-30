# FloodSight demo flow (about 5 minutes)

Start: `streamlit run app.py`. Say first: synthetic data, decision-support prototype, not a calibrated forecast.

1. **Risk map** (preset: Normal rain). Max depth 0.525 m, 3.2 ha affected. Point out the hotspots in low-lying cells.
2. **Preset: Heavy rain.** Max depth 1.004 m, 9.6 ha, drainage effectiveness 23.5%. Same terrain, more rain, much larger flooded area.
3. **Terrain tab.** Show 2D with drains, then 3D. Water collects where the surface is low and drains are few.
4. **Analytics tab.** Stored water rises for 60 min of rain, then slowly falls as drains work.
5. **Compare tab** (A = blocked drains, B = improved drainage). Max depth 1.046 m vs 0.954 m, affected area 10.48 ha vs 8.76 ha, effectiveness 13.0% vs 35.2%. Message: drain maintenance and capacity matter.
6. **Routes tab** (Heavy rain, start row 5 col 4, end row 37 col 36). Dry-shortest 3.51 min with 0.359 m max depth; flood-aware 3.39 min with 0.263 m max depth. Avoiding deep water costs no extra time here.
7. **Close:** mass balance error is 0.0 m3 in every run, 12 tests pass, code and results are on GitHub.

Likely questions: model is simplified (no infiltration dynamics, no sewer hydraulics), parameters are uncalibrated, real-data (Bengaluru) mode is future work.
