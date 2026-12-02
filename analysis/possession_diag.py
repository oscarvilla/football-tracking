"""Task 2 Step A: how noisy is DFL's BallPossession flag? (25 fps, raw codes)

usage: python possession_diag.py <x25_dir> <players.parquet> <events.parquet>
"""
import sys

import numpy as np
import pandas as pd

x25, players_path, events_path = sys.argv[1:4]
FPS = 25.0
ball = pd.read_parquet(f"{x25}/ball25.parquet").sort_values(["period_id", "frame_id"], ignore_index=True)
players = pd.read_parquet(players_path)
team_of = players.set_index("player_id")["team"]

print("raw BallPossession codes:", ball["possession_code"].value_counts().to_dict())
print("raw BallStatus codes    :", ball["status_code"].value_counts().to_dict())
print("possession code by status:\n", pd.crosstab(ball["status_code"], ball["possession_code"]))

ball["alive"] = ball["status_code"] == 1
ball["team"] = ball["possession_code"].map({1: "home", 2: "away"})  # kloppy: 1 -> home, else away

# ---- switches -------------------------------------------------------------
same_period = ball["period_id"].eq(ball["period_id"].shift())
changed = ball["team"].ne(ball["team"].shift()) & same_period
both_alive = ball["alive"] & ball["alive"].shift(fill_value=False)
print(f"\nswitches, all frames: {changed.sum()}   during live play (both frames alive): {(changed & both_alive).sum()}")
alive_min = ball["alive"].sum() / FPS / 60
print(f"live play: {alive_min:.1f} min -> {(changed & both_alive).sum() / alive_min:.1f} switches per live minute")

# ---- spells: maximal runs of constant team inside one live stretch ---------
live_id = (ball["alive"].ne(ball["alive"].shift()) | ~same_period).cumsum()
spell_id = (changed | ball["alive"].ne(ball["alive"].shift()) | ~same_period).cumsum()
live = ball[ball["alive"]].copy()
live["live_id"], live["spell_id"] = live_id[ball["alive"]], spell_id[ball["alive"]]
spells = live.groupby("spell_id").agg(team=("team", "first"), n=("frame_id", "size"), live_id=("live_id", "first"),
                                      start=("frame_id", "first"), period_id=("period_id", "first"))
spells["dur_s"] = spells["n"] / FPS
# a spell bounded by a switch on both sides (not by a stoppage) is "interior"
first_last = spells.groupby("live_id").cumcount(), spells.iloc[::-1].groupby("live_id").cumcount().iloc[::-1]
spells["interior"] = (first_last[0] > 0) & (first_last[1] > 0)
d = spells["dur_s"]
print(f"\nlive spells: {len(spells)}  (live stretches: {spells['live_id'].nunique()})")
print("spell duration percentiles (s):", {q: round(d.quantile(q), 2) for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)})
bins = [0, 0.2, 0.5, 1, 2, 3, 5, 10, 20, 60, 1e9]
tab = pd.DataFrame({
    "n_spells": pd.cut(d, bins).value_counts().sort_index(),
    "share_of_live_time_%": (d.groupby(pd.cut(d, bins), observed=False).sum() / d.sum() * 100).round(1),
})
print(tab)
# ping-pong: A -> B -> A where the B spell is interior and short
pp = spells[spells["interior"] & (spells["dur_s"] < 1.0)]
print(f"interior spells < 1 s (A->B->A blips): {len(pp)}  = {len(pp) / max(1, (changed & both_alive).sum()) * 100:.0f}% of live switches"
      f"   < 2 s: {(spells['interior'] & (d < 2)).sum()}")

# ---- does the flag follow the nearest player? ------------------------------
pos = pd.read_parquet(f"{x25}/positions25.parquet", columns=["player_id", "period_id", "frame_id", "x", "y"])
pos["player_id"] = pos["player_id"].astype(str)
pos = pos.merge(live[["period_id", "frame_id", "ball_x", "ball_y", "ball_z", "ball_speed", "team"]],
                on=["period_id", "frame_id"])
pos["d"] = np.hypot(pos["x"] - pos["ball_x"], pos["y"] - pos["ball_y"])
near = pos.loc[pos.groupby(["period_id", "frame_id"])["d"].idxmin()].copy()
near["near_team"] = near["player_id"].map(team_of)
near["agree"] = near["near_team"] == near["team"]
print(f"\nflag == team of nearest player: {near['agree'].mean() * 100:.1f}% of live frames")
for lo, hi in ((0, 1), (1, 2), (2, 5), (5, 10), (10, 1e9)):
    s = near[(near["d"] >= lo) & (near["d"] < hi)]
    print(f"  nearest player {lo:>2}-{hi if hi < 1e9 else 'inf':>3} m from ball: {len(s) / len(near) * 100:5.1f}% of frames, agreement {s['agree'].mean() * 100:5.1f}%")
near["ball_speed_ms"] = near["ball_speed"] / 3.6
slow = near[(near["d"] < 2) & (near["ball_speed_ms"] < 8)]
print(f"  'clear control' (nearest < 2 m and ball < 8 m/s): {len(slow) / len(near) * 100:.1f}% of frames, agreement {slow['agree'].mean() * 100:.1f}%")

# What is happening during the short blips?
blip_frames = live[live["spell_id"].isin(pp.index)][["period_id", "frame_id"]]
b = near.merge(blip_frames, on=["period_id", "frame_id"])
print(f"  during <1 s blips: median nearest distance {b['d'].median():.1f} m, flag agrees with nearest {b['agree'].mean() * 100:.0f}%,"
      f" median ball speed {b['ball_speed_ms'].median():.1f} m/s")

# ---- events: same clock as tracking? ---------------------------------------
ev = pd.read_parquet(events_path)
start = ball.groupby("period_id")["frame_id"].min()
pidx = pos.set_index(["player_id", "period_id", "frame_id"])["d"]
passes = ev[(ev["event_type"] == "PASS") & ev["player_id"].notna()]
print(f"\nevent clock check on {len(passes)} passes: median passer-ball distance at event time + shift")
for shift in (-1.0, -0.5, -0.24, 0.0, 0.24, 0.5, 1.0):
    f = (passes["period_id"].map(start) + np.round((passes["time_s"] + shift) * FPS)).astype(int)
    keys = list(zip(passes["player_id"], passes["period_id"], f))
    dd = pidx.reindex(keys)
    print(f"  shift {shift:+.2f} s: median {dd.median():.2f} m, within 2 m {np.mean(dd < 2) * 100:.0f}%  (found {dd.notna().mean() * 100:.0f}%)")
print("events sorted by time within period?", bool((ev.groupby("period_id")["time_s"].diff().dropna() >= 0).all()),
      f"- out-of-order rows: {(ev.groupby('period_id')['time_s'].diff() < 0).sum()}")
print("events with team:", ev["team"].notna().sum(), "of", len(ev), "; by type without team:",
      ev[ev["team"].isna()]["event_type"].value_counts().to_dict())
