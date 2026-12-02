"""Check the stream reader against kloppy output already on disk (a copy of the kloppy reader's 5 fps output, kept in data/interim/J03WPY/kloppy_5fps/).

usage: uv run python analysis/check_stream_vs_kloppy.py   (J03WPY, sample_rate 0.2)
"""
import resource, time
from pathlib import Path
import numpy as np, pandas as pd
from football_tracking import transform
from football_tracking.parse import load_match
raw = Path("data/raw/idsse")
meta = next(raw.glob("*matchinformation*J03WPY*")); trk = next(raw.glob("*positions*J03WPY*"))
t0 = time.perf_counter()
p = load_match("J03WPY", meta, trk, None, sample_rate=0.2, reader="stream")
print(f"stream parse 5 fps: {time.perf_counter()-t0:.0f}s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f} MB, {len(p.tracking):,} frames")
f, pos = transform.build_frames_and_positions(p.tracking, p.meta, "J03WPY")
kf = pd.read_parquet("data/interim/J03WPY/kloppy_5fps/frames.parquet")
kp = pd.read_parquet("data/interim/J03WPY/kloppy_5fps/positions.parquet")
print("frames rows", len(f), len(kf), "| positions rows", len(pos), len(kp))
cols = ["period_id", "frame_id", "time_s", "ball_alive", "possession", "ball_x", "ball_y", "ball_z"]
m = f[cols].merge(kf[cols], on=["period_id", "frame_id"], suffixes=("", "_k"))
for c in cols[2:]:
    a, b = m[c], m[c + "_k"]
    d = (a != b).sum() if a.dtype == bool or a.dtype == object or str(a.dtype) == "str" else np.nanmax(np.abs(a - b))
    print(f"  frames.{c}: {'mismatches' if isinstance(d, (int, np.integer)) else 'max |diff|'} {d}")
k = ["player_id", "period_id", "frame_id"]
mp = pos.merge(kp[k + ["x", "y", "provider_speed", "team"]], on=k, suffixes=("", "_k"))
print(f"  positions matched {len(mp):,}; max |dx| {np.abs(mp.x - mp.x_k).max()}, |dy| {np.abs(mp.y - mp.y_k).max()}, "
      f"|d speed| {np.abs(mp.provider_speed - mp.provider_speed_k).max()}, team mismatches {(mp.team != mp.team_k).sum()}")
