"""Which top-speed statistic? Compare candidates per outfield player.

usage: python analysis/top_speed.py <processed_dir> [<processed_dir_5fps>]

Candidates, all from our smoothed speed (add_kinematics):
  p999        99.9th percentile (the old definition: a speed held ~6 s in total)
  max         the single fastest frame (sensitive to one bad frame)
  peak_<w>s   the highest average speed over any w-second stretch
and DFL's own speed column for reference (max and 1 s peak).
"""
import sys

import numpy as np
import pandas as pd

from football_tracking.transform import smoothing_window


def peak_over(df: pd.DataFrame, col: str, window_s: float) -> pd.Series:
    """Per player: highest mean of `col` over a full window of `window_s` seconds."""
    dt = df.groupby(["player_id", "period_id"])["time_s"].diff().median()
    w = smoothing_window(window_s, dt)
    rolled = df.groupby(["player_id", "period_id"], sort=False)[col].transform(
        lambda s: s.rolling(w, min_periods=w).mean())
    return rolled.groupby(df["player_id"]).max()


def candidates(proc: str) -> pd.DataFrame:
    players = pd.read_parquet(f"{proc}/players.parquet")
    pos = pd.read_parquet(f"{proc}/positions.parquet",
                          columns=["player_id", "period_id", "frame_id", "time_s", "speed", "provider_speed"])
    pos = pos.sort_values(["player_id", "period_id", "frame_id"], ignore_index=True)
    pos["dfl"] = pos["provider_speed"] / 3.6
    g = pos.groupby("player_id")["speed"]
    out = pd.DataFrame({
        "p999": g.quantile(0.999),
        "max": g.max(),
        **{f"peak_{w}s": peak_over(pos, "speed", w) for w in (0.5, 1.0, 2.0)},
        "dfl_max": pos.groupby("player_id")["dfl"].max(),
        "dfl_peak_1.0s": peak_over(pos, "dfl", 1.0),
    }) * 3.6
    minutes = pos.groupby("player_id")["time_s"].size() / (25 if pos["time_s"].diff().median() < 0.1 else 5) / 60
    out = out.join(players.set_index("player_id")[["name", "position"]])
    return out[(out["position"] != "Goalkeeper") & (minutes > 20)]


pd.set_option("display.width", 200)
c25 = candidates(sys.argv[1])
cols = ["p999", "max", "peak_0.5s", "peak_1.0s", "peak_2.0s", "dfl_max", "dfl_peak_1.0s"]
print(c25.sort_values("peak_1.0s", ascending=False)[["name"] + cols].round(1).head(10).to_string())
print("\noutfield > 20 min, 25 fps: median and range (km/h)")
for c in cols:
    print(f"  {c:14s} median {c25[c].median():5.1f}   range {c25[c].min():5.1f} - {c25[c].max():5.1f}")
print("\ndistance to DFL's own 1 s peak (median |diff|, km/h):",
      {c: round((c25[c] - c25['dfl_peak_1.0s']).abs().median(), 2) for c in ["max", "peak_0.5s", "peak_1.0s", "peak_2.0s"]})
if len(sys.argv) > 2:
    c5 = candidates(sys.argv[2])
    j = c25[cols].join(c5[cols], rsuffix="_5")
    print("\n5 vs 25 fps, median |diff| per player (km/h):",
          {c: round((j[c] - j[c + "_5"]).abs().median(), 2) for c in ["p999", "max", "peak_0.5s", "peak_1.0s", "peak_2.0s"]})
