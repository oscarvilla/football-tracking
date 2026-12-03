"""Why do pressed defenders fall short? Their options at the kick (insight 2).

usage: python analysis/pressed_defenders.py <processed_dir> <outputs_dir>

Hypothesis (the owner's): defenders have few teammates behind them to pass
back to when pressed, so they must play forward, and with no teammate near
they put the ball in the air.

Per pass, from the players at the kick frame (seen from the passing team,
whose own goal is behind it):
  teammates_behind     teammates (not the passer) nearer the own goal line
                       than the ball: the backward escape routes, goalkeeper
                       included
  nearest_teammate_m   distance from the ball to the nearest teammate
Direction, third and pressure (< 1.5 s pressed, >= 2 s free) as in
pressure_bands.py; role from the line-up position (comparison/player_match.csv).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

proc, out = Path(sys.argv[1]), Path(sys.argv[2])
ROLE = {"Goalkeeper": "goalkeeper", "LeftCenterBack": "centre back", "RightCenterBack": "centre back",
        "CenterBack": "centre back", "LeftBack": "full back", "RightBack": "full back",
        "LeftWingBack": "full back", "RightWingBack": "full back", "CenterDefensiveMidfield": "defensive mid",
        "LeftDefensiveMidfield": "defensive mid", "RightDefensiveMidfield": "defensive mid"}
roster = pd.read_csv(out / "comparison" / "player_match.csv", usecols=["match_id", "player_id", "position"])

rows = []
for f in sorted(out.glob("*/passes.parquet")):
    p = pd.read_parquet(f).dropna(subset=["completed", "p_success", "time_to_pressure_s"])
    kicks = p["kick_frame_id"].astype(int)
    pos = pd.read_parquet(proc / f.parent.name / "positions.parquet", columns=["period_id", "frame_id", "player_id", "team", "x", "y"],
                          filters=[("frame_id", "in", kicks.unique().tolist())])
    m = p[["event_id", "period_id", "kick_frame_id", "team", "player_id", "start_x", "start_y"]].rename(
        columns={"player_id": "passer"}).assign(frame_id=kicks)
    m = m.merge(pos, on=["period_id", "frame_id", "team"])  # teammates only (same team)
    m = m[m["player_id"] != m["passer"]]
    sign = np.where(m["team"] == "home", 1, -1)  # home attacks +x: its own goal is at -x
    m["behind"] = sign * m["x"] < sign * m["start_x"]
    m["dist"] = np.hypot(m["x"] - m["start_x"], m["y"] - m["start_y"])
    g = m.groupby("event_id")
    p = p.join(pd.DataFrame({"teammates_behind": g["behind"].sum(), "nearest_teammate_m": g["dist"].min()}), on="event_id")
    rows.append(p)
p = pd.concat(rows, ignore_index=True).merge(roster, on=["match_id", "player_id"], how="left")
towards_goal = np.where(p["team"] == "home", 1, -1)
angle = np.degrees(np.arctan2(np.abs(p["end_y"] - p["start_y"]), towards_goal * (p["end_x"] - p["start_x"])))
p["direction"] = pd.cut(angle, [0, 45, 135, 180], include_lowest=True, labels=["forward", "sideways", "backward"])
p["third"] = pd.cut(towards_goal * p["start_x"], [-99, -17.5, 17.5, 99], labels=["defensive", "middle", "attacking"])
p["press"] = pd.cut(p["time_to_pressure_s"], [0, 1.5, 2.0, 99], right=False, labels=["pressed", "mid", "free"])
p["role"] = p["position"].map(ROLE).fillna("other (midfield, attack)")
p["defender"] = p["role"] != "other (midfield, attack)"
p["y"] = p["completed"].astype(float)
p["backward"] = p["direction"] == "backward"
p["forward"] = p["direction"] == "forward"
p["aerial_f"] = p["aerial"].astype(float)


def table(g):
    rate = g["y"].mean()
    t = pd.DataFrame({"n": g.size(), "teammates_behind": g["teammates_behind"].mean(),
                      "nearest_teammate_m": g["nearest_teammate_m"].median(),
                      "backward_pct": g["backward"].mean() * 100, "forward_pct": g["forward"].mean() * 100,
                      "aerial_pct": g["aerial_f"].mean() * 100, "completed_pct": rate * 100,
                      "ci95_pp": 1.96 * np.sqrt(rate * (1 - rate) / g.size()) * 100,
                      "diff_pp": (rate - g["p_success"].mean()) * 100})
    return t.round(1)


pd.set_option("display.width", 250)
pressed = p[p["press"] == "pressed"]
print(f"{len(p)} labelled passes, {len(pressed)} pressed (< 1.5 s)\n")
print("1. pressed passes by role: escape routes behind, direction, height, result")
print(table(pressed.groupby("role")).to_string())
print("\n2. pressed passes by the number of teammates behind the ball, defenders vs the rest")
behind = pd.cut(pressed["teammates_behind"], [-1, 1, 3, 5, 99], labels=["0-1", "2-3", "4-5", "6+"])
print(table(pressed.groupby(["defender", behind], observed=True)).to_string())
print("\n3. pressed FORWARD passes by the distance to the nearest teammate, defenders vs the rest")
fwd = pressed[pressed["forward"]]
near = pd.cut(fwd["nearest_teammate_m"], [0, 8, 12, 16, 99], right=False, labels=["< 8 m", "8-12 m", "12-16 m", ">= 16 m"])
print(table(fwd.groupby(["defender", near], observed=True)).drop(columns=["backward_pct", "forward_pct"]).to_string())
