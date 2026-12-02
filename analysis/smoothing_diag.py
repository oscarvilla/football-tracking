"""Why do 5 and 25 fps agree? Vary the smoothing window and the top-speed statistic.

usage: python smoothing_diag.py <x25_dir> <players.parquet>
"""
import sys

import pandas as pd

from football_tracking import transform
from football_tracking.config import HSR_THRESHOLD_MS, SPRINT_THRESHOLD_MS

x25, players_path = sys.argv[1:3]
players = pd.read_parquet(players_path)
outfield = set(players.loc[players["position"] != "Goalkeeper", "player_id"])
pos = pd.read_parquet(f"{x25}/positions25.parquet")
ball = pd.read_parquet(f"{x25}/ball25.parquet").sort_values(["period_id", "frame_id"])
pos["player_id"] = pos["player_id"].astype(str)
pos = pos[pos["player_id"].isin(outfield)]
start = ball.groupby("period_id")["frame_id"].min()
pos["time_s"] = (pos["frame_id"] - pos["period_id"].map(start)) / 25.0
pos = pos.sort_values(["player_id", "period_id", "frame_id"], ignore_index=True)
ball["i"] = ball.groupby("period_id").cumcount()
pos5 = pos.merge(ball.loc[ball["i"] % 5 == 0, ["period_id", "frame_id"]], on=["period_id", "frame_id"]).sort_values(
    ["player_id", "period_id", "frame_id"], ignore_index=True)

rows = []
for fps, df in (("25", pos), ("5", pos5)):
    for sm in (0.0, 0.3, 0.4, 1.0):
        k = transform.add_kinematics(df, smoothing_s=sm).dropna(subset=["speed", "dt"])
        dt = 0.04 if fps == "25" else 0.2
        win = max(1, int(round(sm / dt)))
        dist = k["speed"] * k["dt"]
        g = k.groupby("player_id")["speed"]
        rows.append({
            "fps": fps, "smoothing_s": sm, "window_frames": win,
            # effective secant span: mean-of-window then diff == (x[i+w] - x[i]) / (w*dt)
            "secant_span_s": win * dt,
            "distance_km": dist.sum() / 1000,
            "hsr_m": dist[k["speed"] > HSR_THRESHOLD_MS].sum(),
            "sprint_m": dist[k["speed"] > SPRINT_THRESHOLD_MS].sum(),
            "top_p999_kmh_median": (g.quantile(0.999) * 3.6).median(),
            "top_p9999_kmh_median": (g.quantile(0.9999) * 3.6).median(),
            "top_max_kmh_median": (g.max() * 3.6).median(),
            "n_glitch_dropped": int(df.shape[0] - k.shape[0]),
        })
print(pd.DataFrame(rows).round(2).to_string(index=False))

# DFL's own speed, same statistics
p = pos.groupby("player_id")["provider_speed"]
print(f"\nDFL provider speed: p99.9 median {p.quantile(0.999).median():.1f}, "
      f"p99.99 median {p.quantile(0.9999).median():.1f}, max median {p.max().median():.1f}, "
      f"overall max {pos['provider_speed'].max():.1f} km/h")
# how long is 0.1% of a 97-min match?
print(f"0.1% of 97.5 min = {97.5 * 60 * 0.001:.1f} s of running at or above the p99.9 value; "
      f"0.01% = {97.5 * 60 * 0.0001:.2f} s")
