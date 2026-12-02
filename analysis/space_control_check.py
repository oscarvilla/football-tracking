"""Space control on a processed match: timing, and does 1 s sampling lose anything?

usage: python analysis/space_control_check.py <processed_dir>

Runs space_control_per_frame at 1 s (the default) and at 0.2 s, and compares
the summary per team x phase x zone.
"""
import resource
import sys
import time

import pandas as pd

from football_tracking.space_control import space_control_per_frame, space_control_summary

proc = sys.argv[1]
frames = pd.read_parquet(f"{proc}/frames.parquet")
positions = pd.read_parquet(f"{proc}/positions.parquet",
                            columns=["period_id", "frame_id", "team", "player_id", "x", "y", "vx", "vy"])
pd.set_option("display.width", 200)
summaries = {}
for every_s in (1.0, 0.2):
    t0 = time.perf_counter()
    control = space_control_per_frame(positions, frames, 105.0, 68.0, every_s=every_s)
    dt = time.perf_counter() - t0
    n = control["frame_id"].nunique()
    print(f"every {every_s} s: {n:,} surfaces in {dt:.1f} s ({n / dt:.0f}/s)")
    summaries[every_s] = space_control_summary(control).set_index(["team", "phase", "zone"])
both = summaries[1.0].merge(summaries[0.2], left_index=True, right_index=True, suffixes=("", "_0.2s"))
both["diff_pp"] = (both["control_pct"] - both["control_pct_0.2s"]).round(2)
print(both.to_string())
print(f"max |diff| {both['diff_pp'].abs().max():.2f} percentage points")
print(f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB")
