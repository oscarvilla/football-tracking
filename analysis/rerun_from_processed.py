"""Re-run the transform tail + metrics on existing processed parquet, and compare.

Stand-in for a full pipeline run while the parse stage doesn't fit in memory
(kloppy loads every frame before sampling; see docs/PIPELINE.md). It calls the
same stage functions as pipeline.run, in the same order, after parsing:

    frames    -> transform.add_possession_phase
    positions -> transform.add_kinematics       (recomputed: smoothing-window fix)
    metrics   -> physical_summary, team_shape_per_frame, team_shape_summary (+ by ball third)

It overwrites the processed frames/positions and the output CSVs, then compares
them with the pre-change backups (*_5fps.csv).

usage: python analysis/rerun_from_processed.py <match_id> [pitch_length] [pitch_width]
"""
import sys

import pandas as pd

from football_tracking import metrics, transform
from football_tracking.config import OUTPUT_DIR, PROCESSED_DIR

match_id = sys.argv[1]
length = float(sys.argv[2]) if len(sys.argv) > 2 else 105.0
x_min, x_max = -length / 2, length / 2
proc, out = PROCESSED_DIR / match_id, OUTPUT_DIR / match_id

players = pd.read_parquet(proc / "players.parquet")
frames = pd.read_parquet(proc / "frames.parquet")
positions = pd.read_parquet(proc / "positions.parquet")

# ---- Stage 3 tail --------------------------------------------------------
frames = transform.add_possession_phase(
    frames.drop(columns=["possession_phase", "time_since_switch_s"], errors="ignore"))
positions = transform.add_kinematics(
    positions.drop(columns=["dt", "vx", "vy", "speed"], errors="ignore"))
frames.to_parquet(proc / "frames.parquet", index=False)
positions.to_parquet(proc / "positions.parquet", index=False)

# ---- Stage 4 ---------------------------------------------------------------
physical = metrics.physical_summary(positions, players)
shape = metrics.team_shape_per_frame(positions, frames, players, x_min, x_max)
shape_summary = metrics.team_shape_summary(shape)
shape_by_third = metrics.team_shape_summary(shape, by=("team", "phase", "ball_third"))
physical.to_csv(out / "physical_summary.csv", index=False)
shape_summary.to_csv(out / "team_shape_summary.csv", index=False)
shape_by_third.to_csv(out / "team_shape_by_third.csv", index=False)

# ---- Compare with the pre-change outputs -----------------------------------
pd.set_option("display.width", 200)
cols = ["width", "length", "line_height", "centroid_x"]
old = pd.read_csv(out / "team_shape_summary_5fps.csv").set_index(["team", "phase"])
raw = metrics.team_shape_summary(
    metrics.team_shape_per_frame(positions, frames, players, x_min, x_max, possession_col="possession")
).set_index(["team", "phase"])
new = shape_summary.set_index(["team", "phase"])
print("Regression check: raw flag through the new code == old summary?",
      bool((raw[cols] == old[cols]).all().all()))
print("\nTEAM SHAPE: old (raw flag) vs new (possession_phase), and the difference")
print(old[cols].astype(str).add(" -> ").add(new[cols].astype(str)).to_string())

print("\nTEAM SHAPE BY BALL THIRD (possession_phase)")
print(shape_by_third.to_string(index=False))
t = shape_by_third.pivot_table(index=["team", "ball_third"], columns="phase", values="line_height", observed=True)
t["in-out"] = t["in_possession"] - t["out_of_possession"]
print("\nline height, in minus out of possession, per ball third:")
print(t.round(1))

old_phys = pd.read_csv(out / "physical_summary_5fps.csv").set_index("player_id")
p = physical.set_index("player_id")
outfield = p.index[(p["position"] != "Goalkeeper") & (p["minutes"] > 20)]
print("\nPHYSICAL (outfield, > 20 min): smoothing-window fix at 5 fps, total old -> new")
for c in ("distance_km", "hsr_m", "sprint_m"):
    o, n = old_phys.loc[outfield, c].sum(), p.loc[outfield, c].sum()
    print(f"  {c:12s} {o:10.1f} -> {n:10.1f}  ({(n / o - 1) * 100:+.1f}%)")
print(f"  top_speed_kmh range {old_phys.loc[outfield, 'top_speed_kmh'].min():.1f}-"
      f"{old_phys.loc[outfield, 'top_speed_kmh'].max():.1f} -> "
      f"{p.loc[outfield, 'top_speed_kmh'].min():.1f}-{p.loc[outfield, 'top_speed_kmh'].max():.1f}")
