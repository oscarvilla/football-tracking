"""Stage 4 - METRICS.

Two families, on purpose:

1. physical_summary  -- a VALIDATION metric. Elite outfield players cover
   roughly 10-12 km per match and top out around 30-35 km/h. If our numbers
   land there, the parsing, units, smoothing and gap handling are probably
   right. If a player "runs" 25 km, something upstream is broken. Always
   check a pipeline against numbers you already know before trusting new ones.

2. team_shape  -- the first TACTICAL metric. For every frame and each team
   (goalkeeper excluded):
       width       spread across the pitch (y), metres
       length      distance deepest -> most advanced outfield player (x)
       line_height distance from own goal line to the deepest outfield player
                   (the "defensive line")
       centroid_x  average x, as distance from own goal line
   then averaged separately IN possession and OUT of possession, with the
   ball in play. "Compact out of possession, wide in possession" is a classic
   question this answers directly.

   Width uses the 10th-90th percentile instead of min-max, so one full-back
   hugging the touchline doesn't define the whole team's width.
"""

import pandas as pd

from football_tracking.config import HSR_THRESHOLD_MS, SPRINT_THRESHOLD_MS


def physical_summary(positions: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """Distance, high-speed running, sprinting and top speed per player."""
    df = positions.dropna(subset=["speed", "dt"]).copy()
    df["dist"] = df["speed"] * df["dt"]  # metres covered between two frames
    df["dist_hsr"] = df["dist"].where(df["speed"] > HSR_THRESHOLD_MS, 0.0)
    df["dist_sprint"] = df["dist"].where(df["speed"] > SPRINT_THRESHOLD_MS, 0.0)

    g = df.groupby("player_id")
    summary = pd.DataFrame(
        {
            "minutes": g["dt"].sum() / 60,
            "distance_km": g["dist"].sum() / 1000,
            "hsr_m": g["dist_hsr"].sum(),
            "sprint_m": g["dist_sprint"].sum(),
            # 99.9th percentile instead of max: one glitchy frame can't set it
            "top_speed_kmh": g["speed"].quantile(0.999) * 3.6,
        }
    )
    summary["km_per_90"] = summary["distance_km"] / summary["minutes"] * 90

    out = players[["player_id", "team", "name", "position"]].merge(
        summary.reset_index(), on="player_id"
    )
    return out.sort_values(["team", "distance_km"], ascending=[True, False], ignore_index=True)


def team_shape_per_frame(
    positions: pd.DataFrame,
    frames: pd.DataFrame,
    players: pd.DataFrame,
    x_min: float,
    x_max: float,
) -> pd.DataFrame:
    """Shape of each team (outfield players only) in every frame."""
    goalkeepers = set(players.loc[players["position"] == "Goalkeeper", "player_id"])
    outfield = positions[~positions["player_id"].isin(goalkeepers)].copy()

    # Express x as "metres from own goal line" so home and away are comparable.
    # (STATIC_HOME_AWAY orientation: home defends x_min, away defends x_max.)
    own_goal = outfield["team"].map({"home": x_min, "away": x_max})
    outfield["depth"] = (outfield["x"] - own_goal).abs()

    g = outfield.groupby(["period_id", "frame_id", "team"])
    shape = pd.DataFrame(
        {
            "n_players": g["player_id"].size(),
            "width": g["y"].quantile(0.9) - g["y"].quantile(0.1),
            "length": g["depth"].max() - g["depth"].min(),
            "line_height": g["depth"].min(),
            "centroid_x": g["depth"].mean(),
        }
    ).reset_index()

    shape = shape.merge(
        frames[["period_id", "frame_id", "ball_alive", "possession"]],
        on=["period_id", "frame_id"],
    )
    shape["phase"] = (shape["possession"] == shape["team"]).map(
        {True: "in_possession", False: "out_of_possession"}
    )
    return shape


def team_shape_summary(shape: pd.DataFrame) -> pd.DataFrame:
    """Average shape per team and phase, ball in play, (near-)full teams only."""
    live = shape[shape["ball_alive"] & (shape["n_players"] >= 9) & shape["possession"].notna()]
    return (
        live.groupby(["team", "phase"])[["width", "length", "line_height", "centroid_x"]]
        .mean()
        .round(1)
        .reset_index()
    )
