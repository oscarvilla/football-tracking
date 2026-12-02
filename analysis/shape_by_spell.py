"""Is flat line_height caused by flag noise? Recompute shape on stable possession only.

usage: python shape_by_spell.py <x25_dir> <players.parquet>
Raw DFL coordinates (teams swap ends at half-time), so each team's own goal is
found per period from its goalkeeper's mean x.
"""
import sys

import numpy as np
import pandas as pd

x25, players_path = sys.argv[1:3]
FPS, HALF = 25.0, 52.5
players = pd.read_parquet(players_path)
team_of = players.set_index("player_id")["team"]
gks = set(players.loc[players["position"] == "Goalkeeper", "player_id"])

ball = pd.read_parquet(f"{x25}/ball25.parquet").sort_values(["period_id", "frame_id"], ignore_index=True)
ball["team"] = ball["possession_code"].map({1: "home", 2: "away"})
ball["alive"] = ball["status_code"] == 1
same = ball["period_id"].eq(ball["period_id"].shift())
brk = ball["team"].ne(ball["team"].shift()) | ball["alive"].ne(ball["alive"].shift()) | ~same
ball["spell"] = brk.cumsum()
g = ball.groupby("spell")
ball["spell_s"] = g["frame_id"].transform("size") / FPS
ball["t_in"] = g.cumcount() / FPS
ball["t_left"] = ball["spell_s"] - ball["t_in"]
ball["stable"] = (ball["spell_s"] >= 5) & (ball["t_in"] >= 2) & (ball["t_left"] >= 2)
ball = ball[ball["alive"]]

pos = pd.read_parquet(f"{x25}/positions25.parquet", columns=["player_id", "period_id", "frame_id", "x", "y"])
pos["player_id"] = pos["player_id"].astype(str)
pos["team"] = pos["player_id"].map(team_of)
own = (pos[pos["player_id"].isin(gks)].groupby(["period_id", "team"])["x"].mean()
       .apply(lambda m: -HALF if m < 0 else HALF).rename("own_goal_x").reset_index())
print("own goal x per period/team (raw coords):", own.to_dict("records"))
pos = pos[~pos["player_id"].isin(gks)].merge(own, on=["period_id", "team"])
pos["depth"] = (pos["x"] - pos["own_goal_x"]).abs()

pos = pos.merge(ball[["period_id", "frame_id", "team", "stable", "spell_s", "ball_x"]].rename(columns={"team": "poss"}),
                on=["period_id", "frame_id"])
grp = pos.groupby(["period_id", "frame_id", "team"])
shape = pd.DataFrame({
    "n": grp["depth"].size(),
    "line_height": grp["depth"].min(),
    "centroid": grp["depth"].mean(),
    "width": grp["y"].quantile(0.9) - grp["y"].quantile(0.1),
    "poss": grp["poss"].first(), "stable": grp["stable"].first(), "spell_s": grp["spell_s"].first(),
    "ball_x": grp["ball_x"].first(), "own_goal_x": grp["own_goal_x"].first(),
}).reset_index()
shape = shape[shape["n"] >= 9]
shape["phase"] = np.where(shape["poss"] == shape["team"], "IN", "OUT")
shape["ball_depth"] = (shape["ball_x"] - shape["own_goal_x"]).abs()  # ball distance from this team's goal
shape["ball_third"] = pd.cut(shape["ball_depth"], [-1, 35, 70, 200], labels=["own", "mid", "final"])

cols = ["line_height", "centroid", "width"]
pd.set_option("display.width", 200)
print("\nA) all live frames (what the pipeline does)")
print(shape.groupby(["team", "phase"])[cols].mean().round(1))
print("\nB) stable possession only (spell >= 5 s, >= 2 s from either edge): share of frames kept",
      f"{shape['stable'].mean() * 100:.0f}%")
print(shape[shape["stable"]].groupby(["team", "phase"])[cols].mean().round(1))
print("\nC) frames in short spells (< 2 s)")
print(shape[shape["spell_s"] < 2].groupby(["team", "phase"])[cols].mean().round(1))
print("\nD) by ball position (third, relative to each team's own goal), all live frames")
t = shape.groupby(["team", "ball_third", "phase"], observed=True).agg(
    line_height=("line_height", "mean"), centroid=("centroid", "mean"), n=("n", "size")).round(1)
t["share_%"] = (t["n"] / t.groupby(["team", "phase"])["n"].transform("sum") * 100).round(0)
print(t.drop(columns="n"))
