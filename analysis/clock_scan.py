"""Find the offset between event time_s and tracking time_s (passer-ball distance).

usage: python clock_scan.py <x25_dir> <events.parquet> <frames.parquet>
"""
import sys
import numpy as np
import pandas as pd
x25, events_path, frames_path = sys.argv[1:4]
ball = pd.read_parquet(f"{x25}/ball25.parquet")
pos = pd.read_parquet(f"{x25}/positions25.parquet", columns=["player_id", "period_id", "frame_id", "x", "y"])
pos["player_id"] = pos["player_id"].astype(str)
pos = pos.merge(ball[["period_id", "frame_id", "ball_x", "ball_y"]], on=["period_id", "frame_id"])
pidx = pos.set_index(["player_id", "period_id", "frame_id"])
pidx = np.hypot(pidx["x"] - pidx["ball_x"], pidx["y"] - pidx["ball_y"])
start = ball.groupby("period_id")["frame_id"].min()
ev = pd.read_parquet(events_path)
fr = pd.read_parquet(frames_path)
print("pipeline frames: first frame_id / time_s per period:",
      fr.groupby("period_id").agg(f0=("frame_id", "min"), t0=("time_s", "min")).to_dict("index"),
      "| raw first frame per period:", start.to_dict())
passes = ev[(ev["event_type"] == "PASS") & ev["player_id"].notna()]
for per in (1, 2):
    p = passes[passes["period_id"] == per]
    res = []
    for shift in np.arange(-8, 2.01, 0.2):
        f = (start[per] + np.round((p["time_s"] + shift) * 25)).astype(int)
        dd = pidx.reindex(list(zip(p["player_id"], p["period_id"], f)))
        res.append((round(shift, 1), dd.median(), np.mean(dd < 1.5)))
    best = min(res, key=lambda r: r[1])
    print(f"period {per}: best shift {best[0]:+.1f} s -> median passer-ball {best[1]:.2f} m, "
          f"{best[2] * 100:.0f}% within 1.5 m;  at 0 s: {[r for r in res if r[0] == 0][0][1]:.2f} m")
