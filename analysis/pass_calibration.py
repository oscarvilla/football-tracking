"""Is pitch control a calibrated pass-success probability once passes are synced?

usage: python analysis/pass_calibration.py <processed_dir>

The 1.275 recalibration bias was fitted in the original pitch_control project
on UNSYNCED passes: the frame from kloppy's logged event time, the target from
the logged end location (for a failed pass, the next event's location). Here
the same passes are scored three ways, on the same set of passes:

  1 logged frame, logged target     (the original project's setup)
  2 logged frame, tracked target    (ball position at the synced receive frame)
  3 synced kick frame, tracked target  (the pipeline: passes.build_passes)

For each: log loss of raw control and of control recalibrated with 1.275,
ROC-AUC (ranking quality, unchanged by any monotonic recalibration), the bias
that minimises log loss on this match, and predicted vs actual completion.
Log loss: lower is better; 0.693 = a coin flip.
"""
import sys

import numpy as np
import pandas as pd

from football_tracking.passes import build_passes, passing_team_control
from football_tracking.physics.recalibration import PASS_RECALIBRATION_BIAS, recalibrate_probability_reference

FPS = 25
proc = sys.argv[1]
events = pd.read_parquet(f"{proc}/events.parquet")
frames = pd.read_parquet(f"{proc}/frames.parquet")
positions = pd.read_parquet(f"{proc}/positions.parquet",
                            columns=["period_id", "frame_id", "player_id", "team", "x", "y", "vx", "vy"])

p = build_passes(events, frames, positions, 105.0, 68.0)  # all IDSSE pitches are 105 x 68 m
p = p[p["completed"].notna()].merge(events[["event_id", "time_s", "x", "y", "end_x", "end_y"]]
                                    .rename(columns={"x": "ev_x", "y": "ev_y", "end_x": "log_end_x", "end_y": "log_end_y"}),
                                    on="event_id")

# Logged frame: kloppy's clock (zero at the half's KickOff) placed on the half's first frame.
first = frames.groupby("period_id")["frame_id"].min()
p["logged_frame_id"] = p["period_id"].map(first) + (p["time_s"] * FPS).round()

# Logged target: DFL's end location; for a failed pass, the next event's location (as the original).
ev = events.dropna(subset=["x"]).sort_values(["period_id", "time_s"])
nxt = ev.groupby("period_id")[["x", "y"]].shift(-1).set_axis(["next_x", "next_y"], axis=1)
p = p.merge(pd.concat([ev[["event_id"]], nxt], axis=1), on="event_id", how="left")
p["logged_target_x"] = p["log_end_x"].fillna(p["next_x"])
p["logged_target_y"] = p["log_end_y"].fillna(p["next_y"])

variants = {
    "1 logged frame, logged target": ("logged_frame_id", "logged_target_x", "logged_target_y"),
    "2 logged frame, tracked target": ("logged_frame_id", "end_x", "end_y"),
    "3 synced frame, tracked target": ("kick_frame_id", "end_x", "end_y"),
}
for name, (f, x, y) in variants.items():
    p[name] = passing_team_control(p, positions, f, x, y)
p = p.dropna(subset=list(variants))  # same passes for every variant
y_true = p["completed"].astype(bool).to_numpy()


def log_loss(y, q):
    q = np.clip(q, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def roc_auc(y, q):
    """Probability that a random completed pass scores above a random failed one."""
    r = pd.Series(q).rank().to_numpy()
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def recal(q, bias):
    return np.array([recalibrate_probability_reference(float(v), bias) for v in q])


rows = []
grid = np.arange(0, 3.0001, 0.025)
for name in variants:
    q = p[name].to_numpy()
    losses = [log_loss(y_true, recal(q, b)) for b in grid]
    best = grid[int(np.argmin(losses))]
    rows.append({"variant": name, "n": len(q), "auc": roc_auc(y_true, q),
                 "logloss_raw": log_loss(y_true, q),
                 f"logloss_{PASS_RECALIBRATION_BIAS}": log_loss(y_true, recal(q, PASS_RECALIBRATION_BIAS)),
                 "best_bias": best, "logloss_best": min(losses),
                 "mean_raw_%": q.mean() * 100,
                 f"mean_{PASS_RECALIBRATION_BIAS}_%": recal(q, PASS_RECALIBRATION_BIAS).mean() * 100,
                 "actual_%": y_true.mean() * 100})
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).round(3).to_string(index=False))

# Reliability of the pipeline's p_success: predicted vs actual completion per bin.
q = recal(p["3 synced frame, tracked target"].to_numpy(), PASS_RECALIBRATION_BIAS)
bins = pd.cut(q, [0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0])
rel = pd.DataFrame({"bin": bins, "p": q, "y": y_true}).groupby("bin", observed=True).agg(
    n=("y", "size"), predicted_pct=("p", "mean"), actual_pct=("y", "mean"))
rel[["predicted_pct", "actual_pct"]] *= 100
print("\npipeline p_success (variant 3 + 1.275), reliability:")
print(rel.round(1).to_string())

moved = (p["kick_frame_id"] - p["logged_frame_id"]) / FPS
print(f"\nkick frame - logged frame: median {moved.median():.2f} s, |.| median {moved.abs().median():.2f} s")
