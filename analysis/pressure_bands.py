"""How does completion change with the time the passer has? Pooled and by pitch third.

usage: python analysis/pressure_bands.py <outputs_dir>

Reads every <outputs_dir>/<match>/passes.parquet (labelled passes with
time_to_pressure_s and p_success) and prints:

  1. ten equal-sized bands of time_to_pressure_s: completion with its 95%
     interval, the model's expectation, median length, % backward, % aerial;
  2. the same by pitch third, seen from the passing team (where the pass
     starts; thirds of a 105 m pitch, the defensive third nearest its own goal);
  3. the same by pass direction;
  4. direction x third, pressed (< 1.5 s) vs free (>= 2 s);
  5. by the passer's role (line-up position, from comparison/player_match.csv):
     the defensive-third forward cell, and all passes, pressed vs free.

Direction, from the ball's start to its end, seen from the passing team:
forward = within 45 degrees of the line towards the opponent's goal,
backward = within 45 degrees of the line towards its own goal, sideways =
the rest. The 95% interval is the binomial one, from the band size alone.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(sys.argv[1])
p = pd.concat([pd.read_parquet(f) for f in sorted(out.glob("*/passes.parquet"))])
p = p.dropna(subset=["completed", "p_success", "time_to_pressure_s"])
p["y"] = p["completed"].astype(float)
towards_goal = np.where(p["team"] == "home", 1, -1)  # home attacks +x in both halves
angle = np.degrees(np.arctan2(np.abs(p["end_y"] - p["start_y"]), towards_goal * (p["end_x"] - p["start_x"])))
p["direction"] = pd.cut(angle, [0, 45, 135, 180], include_lowest=True, labels=["forward", "sideways", "backward"])
p["backward"] = p["direction"] == "backward"
p["forward"] = p["direction"] == "forward"
p["third"] = pd.cut(towards_goal * p["start_x"], [-99, -17.5, 17.5, 99], labels=["defensive", "middle", "attacking"])


def bands(g):
    rate = g["y"].mean()
    t = pd.DataFrame({"n": g.size(), "completed_pct": rate * 100,
                      "ci95_pp": 1.96 * np.sqrt(rate * (1 - rate) / g.size()) * 100,
                      "expected_pct": g["p_success"].mean() * 100,
                      "median_length_m": g["length_m"].median(), "forward_pct": g["forward"].mean() * 100,
                      "backward_pct": g["backward"].mean() * 100,
                      "aerial_pct": g["aerial"].mean().astype(float) * 100,
                      "nearest_opponent_m": g["nearest_opponent_m"].median()})
    t["diff_pp"] = t["completed_pct"] - t["expected_pct"]
    return t.round(1)


pd.set_option("display.width", 250)
print(f"{len(p)} labelled passes, {p['match_id'].nunique()} matches\n")
edges = list(np.round(p["time_to_pressure_s"].quantile(np.linspace(0, 0.9, 10)).to_numpy(), 2)) + [99]
print("1. ten equal-sized bands of time to pressure (s):")
print(bands(p.groupby(pd.cut(p["time_to_pressure_s"], edges, right=False), observed=True)).to_string())

print("\n2. by pitch third (where the pass starts):")
band = pd.cut(p["time_to_pressure_s"], [0, 1.25, 1.5, 2.0, 99], right=False,
              labels=["<1.25 s", "1.25-1.5 s", "1.5-2 s", ">=2 s"])
print(bands(p.groupby(["third", band], observed=True)).to_string())

print("\n3. by direction:")
print(bands(p.groupby(["direction", band], observed=True)).drop(columns=["forward_pct", "backward_pct"]).to_string())

print("\n4. direction x third, pressed (< 1.5 s) vs free (>= 2 s):")
press = pd.cut(p["time_to_pressure_s"], [0, 1.5, 2.0, 99], right=False, labels=["pressed", "mid", "free"])
t = bands(p.groupby(["third", "direction", press], observed=True))
t = t.reset_index()
t = t[t.iloc[:, 2] != "mid"]
print(t[["third", "direction", t.columns[2], "n", "completed_pct", "ci95_pp", "expected_pct", "median_length_m",
         "aerial_pct"]].to_string(index=False))

print("\n5. by the passer's role (line-up position):")
ROLE = {"Goalkeeper": "goalkeeper", "LeftCenterBack": "centre back", "RightCenterBack": "centre back",
        "CenterBack": "centre back", "LeftBack": "full back", "RightBack": "full back",
        "LeftWingBack": "full back", "RightWingBack": "full back", "CenterDefensiveMidfield": "defensive mid",
        "LeftDefensiveMidfield": "defensive mid", "RightDefensiveMidfield": "defensive mid"}
roster = pd.read_csv(out / "comparison" / "player_match.csv", usecols=["match_id", "player_id", "position"])
p = p.merge(roster, on=["match_id", "player_id"], how="left")
p["role"] = p["position"].map(ROLE).fillna("other (midfield, attack)")
p["press"] = press.to_numpy()
cell = p[(p["third"] == "defensive") & (p["direction"] == "forward") & (p["press"] != "mid")]
cols = ["n", "completed_pct", "ci95_pp", "expected_pct", "diff_pp", "median_length_m", "aerial_pct"]
print("defensive third, forward:")
print(bands(cell.groupby(["role", "press"], observed=True))[cols].to_string())
print("all passes:")
print(bands(p[p["press"] != "mid"].groupby(["role", "press"], observed=True))[cols].to_string())
