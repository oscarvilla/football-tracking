"""Exercise 4: physical metrics at 25 fps vs 5 fps, through the pipeline's own functions.

usage: python compare_fps.py <x25_dir> <players.parquet> <physical_summary_5fps.csv> <out_csv>
"""
import sys
import time

import numpy as np
import pandas as pd

from football_tracking import metrics, transform
from football_tracking.config import HSR_THRESHOLD_MS, SPRINT_THRESHOLD_MS

x25, players_path, pipe5_path, out_csv = sys.argv[1:5]
players = pd.read_parquet(players_path)
pos = pd.read_parquet(f"{x25}/positions25.parquet")
ball = pd.read_parquet(f"{x25}/ball25.parquet")
pos["player_id"] = pos["player_id"].astype(str)
pos["team"] = pos["player_id"].map(players.set_index("player_id")["team"])

# time_s exactly as kloppy builds it: frames since the period's first frame / 25
start = ball.groupby("period_id")["frame_id"].min()
pos["time_s"] = (pos["frame_id"] - pos["period_id"].map(start)) / 25.0
pos = pos.sort_values(["player_id", "period_id", "frame_id"], ignore_index=True)

# kloppy's sample_rate=0.2: per period, keep the i-th frame (sorted) where i % 5 == 0
ball = ball.sort_values(["period_id", "frame_id"])
ball["i"] = ball.groupby("period_id").cumcount()
keep5 = ball.loc[ball["i"] % 5 == 0, ["period_id", "frame_id"]]
pos5 = pos.merge(keep5, on=["period_id", "frame_id"]).sort_values(
    ["player_id", "period_id", "frame_id"], ignore_index=True)

res = {}
for label, df in (("25", pos), ("5", pos5)):
    t0 = time.perf_counter()
    k = transform.add_kinematics(df)
    t1 = time.perf_counter()
    res[label] = metrics.physical_summary(k, players)
    print(f"[{label} fps] {len(df):,} rows: add_kinematics {t1 - t0:.1f}s, "
          f"physical_summary {time.perf_counter() - t1:.1f}s", flush=True)
    if label == "25":
        k25 = k

# Independent reference: DFL's own speed (km/h) at 25 fps, same thresholds and dt
d = k25.dropna(subset=["dt"]).copy()
d["s"] = d["provider_speed"] / 3.6
d["dist"] = d["s"] * d["dt"]
g = d.groupby("player_id")
dfl = pd.DataFrame({
    "dfl_distance_km": g["dist"].sum() / 1000,
    "dfl_hsr_m": d["dist"].where(d["s"] > HSR_THRESHOLD_MS, 0).groupby(d["player_id"]).sum(),
    "dfl_sprint_m": d["dist"].where(d["s"] > SPRINT_THRESHOLD_MS, 0).groupby(d["player_id"]).sum(),
    "dfl_top_kmh": g["provider_speed"].quantile(0.999),
}).reset_index()

# Check: our 5 fps replica must reproduce the pipeline's own 5 fps CSV
pipe5 = pd.read_csv(pipe5_path)
chk = res["5"].merge(pipe5, on="player_id", suffixes=("", "_pipe"))
for c in ("distance_km", "hsr_m", "sprint_m", "top_speed_kmh", "minutes"):
    print(f"replica vs pipeline 5fps, max |diff| {c}: {np.abs(chk[c] - chk[c + '_pipe']).max():.4f}")

cols = ["minutes", "distance_km", "hsr_m", "sprint_m", "top_speed_kmh"]
m = res["5"][["player_id", "team", "name", "position"] + cols].merge(
    res["25"][["player_id"] + cols], on="player_id", suffixes=("_5", "_25")).merge(dfl, on="player_id")
for c in cols[1:]:
    m[f"{c}_pct"] = (m[f"{c}_25"] / m[f"{c}_5"] - 1) * 100
m.to_csv(out_csv, index=False)

pd.set_option("display.width", 250)
show = m[m["minutes_25"] > 20].sort_values(["team", "distance_km_25"], ascending=[True, False])
print(show[["team", "name", "position", "minutes_25",
            "distance_km_5", "distance_km_25", "distance_km_pct", "dfl_distance_km",
            "hsr_m_5", "hsr_m_25", "hsr_m_pct", "dfl_hsr_m",
            "sprint_m_5", "sprint_m_25", "sprint_m_pct", "dfl_sprint_m",
            "top_speed_kmh_5", "top_speed_kmh_25", "top_speed_kmh_pct", "dfl_top_kmh"]].round(1).to_string(index=False))

outf = show[show["position"] != "Goalkeeper"]
print("\nOUTFIELD (>20 min): median % change 5 -> 25 fps, and [min, max]")
for c in cols[1:]:
    s = outf[f"{c}_pct"]
    print(f"  {c:14s} median {s.median():+6.1f}%   [{s.min():+.1f}, {s.max():+.1f}]")
print("  totals: distance 5fps %.1f km, 25fps %.1f km, DFL %.1f km" % (
    outf.distance_km_5.sum(), outf.distance_km_25.sum(), outf.dfl_distance_km.sum()))
print("  totals: HSR 5fps %.0f m, 25fps %.0f m, DFL %.0f m; sprint 5fps %.0f, 25fps %.0f, DFL %.0f" % (
    outf.hsr_m_5.sum(), outf.hsr_m_25.sum(), outf.dfl_hsr_m.sum(),
    outf.sprint_m_5.sum(), outf.sprint_m_25.sum(), outf.dfl_sprint_m.sum()))
print("  top speed range: 5fps %.1f-%.1f, 25fps %.1f-%.1f, DFL %.1f-%.1f km/h" % (
    outf.top_speed_kmh_5.min(), outf.top_speed_kmh_5.max(), outf.top_speed_kmh_25.min(),
    outf.top_speed_kmh_25.max(), outf.dfl_top_kmh.min(), outf.dfl_top_kmh.max()))
