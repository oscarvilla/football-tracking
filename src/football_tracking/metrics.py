"""Stage 4 - METRICS.

Two families, on purpose:

1. physical_summary  -- a VALIDATION metric. Elite outfield players cover
   roughly 10-12 km per match and top out around 30-35 km/h. If our numbers
   land there, the parsing, units, smoothing and gap handling are probably
   right. If a player "runs" 25 km, something upstream is broken. Always
   check a pipeline against numbers you already know before trusting new ones.

   Top speed = PEAK SPEED over 1 s: the highest average speed over any full
   second (``peak_speed``). That is what "top speed" means in match reports.
   It is robust to a single bad frame, independent of the frame rate, and
   matches DFL's own speed measured the same way (J03WPY: median difference
   0.04 km/h). The old definition, the 99.9th percentile, measured a speed
   held for ~6 s in total over the match: ~2 km/h lower, and a different
   question.

2. team_shape  -- the first TACTICAL metric. For every frame and each team
   (goalkeeper excluded):
       width       spread across the pitch (y), metres
       length      distance deepest -> most advanced outfield player (x)
       line_height distance from own goal line to the deepest outfield player
                   (the "defensive line")
       centroid_x  average x, as distance from own goal line
   then averaged separately IN possession and OUT of possession, with the
   ball in play. "Compact out of possession, wide in possession" is a classic
   question this answers directly. Possession = ``possession_phase`` from
   the transform stage (the provider flag with sub-second flips removed).

   Split it by BALL THIRD as well (``by=("team", "phase", "ball_third")``).
   Line height mostly follows the ball. In possession a team spends a lot of
   time building up from its own third (deep line); out of possession it
   spends a lot of time pressing the opponent's build-up (high line). Averaged
   over the match the two cancel and in/out look the same, although within
   every third the line is higher in possession. This is a composition effect
   (Simpson's paradox); ``share_pct`` shows the mix.

   Width uses the 10th-90th percentile instead of min-max, so one full-back
   hugging the touchline doesn't define the whole team's width.

A third family, SPACE CONTROL (how much of each third a team controls), lives
in ``space_control.py`` because it needs the pitch-control engine in
``physics/``. Pass metrics (pressure, pass probability) are in ``passes.py``:
they need the synced events.
"""

import pandas as pd

from football_tracking.config import HSR_THRESHOLD_MS, SPRINT_THRESHOLD_MS, TOP_SPEED_WINDOW_S
from football_tracking.transform import smoothing_window


def peak_speed(positions: pd.DataFrame, window_s: float = TOP_SPEED_WINDOW_S) -> pd.Series:
    """Per player: the highest average speed (m/s) over any full ``window_s`` stretch.

    A rolling mean of ``speed`` over ``window_s`` (whole frames, see
    ``smoothing_window``) per player and half. ``min_periods`` = the full
    window, so a window touching a gap or a removed glitch (speed NaN) does
    not count: the peak can't straddle a substitution or a data hole.
    """
    df = positions.sort_values(["player_id", "period_id", "frame_id"])
    window = smoothing_window(window_s, df["dt"].median())
    rolled = df.groupby(["player_id", "period_id"], sort=False)["speed"].transform(
        lambda s: s.rolling(window, min_periods=window).mean()
    )
    return rolled.groupby(df["player_id"]).max()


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
        }
    )
    summary["top_speed_kmh"] = peak_speed(positions) * 3.6  # peak over 1 s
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
    possession_col: str = "possession_phase",
) -> pd.DataFrame:
    """Shape of each team (outfield players only) in every frame.

    Grain: one row per frame x team. ``possession_col`` picks the possession
    signal: ``possession_phase`` (default) or the raw provider flag
    ``possession``. ``ball_third`` is where the ball is, seen from the team:
    defensive (nearest its own goal) / middle / attacking.
    """
    goalkeepers = set(players.loc[players["position"] == "Goalkeeper", "player_id"])
    outfield = positions[~positions["player_id"].isin(goalkeepers)].copy()

    # Express x as "metres from own goal line" so home and away are comparable.
    # (STATIC_HOME_AWAY orientation: home defends x_min, away defends x_max.)
    own_goal = {"home": x_min, "away": x_max}
    outfield["depth"] = (outfield["x"] - outfield["team"].map(own_goal)).abs()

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
        frames[["period_id", "frame_id", "ball_alive", "ball_x", possession_col]].rename(
            columns={possession_col: "possession_team"}
        ),
        on=["period_id", "frame_id"],
    )
    shape["phase"] = (shape["possession_team"] == shape["team"]).map(
        {True: "in_possession", False: "out_of_possession"}
    )
    third = (x_max - x_min) / 3
    ball_depth = (shape["ball_x"] - shape["team"].map(own_goal)).abs()
    shape["ball_third"] = pd.cut(
        ball_depth, [-1e-9, third, 2 * third, 3 * third + 1e-9],
        labels=["defensive", "middle", "attacking"],
    )
    return shape


def team_shape_summary(
    shape: pd.DataFrame, by: tuple[str, ...] = ("team", "phase")
) -> pd.DataFrame:
    """Average shape per group, ball in play, (near-)full teams only.

    Grain: one row per value of ``by`` (default: team x phase).
    With finer groups, e.g. ``("team", "phase", "ball_third")``, ``share_pct``
    gives each row's share of its team x phase frames. It shows the mix that
    the coarser average hides.
    """
    live = shape[
        shape["ball_alive"] & (shape["n_players"] >= 9) & shape["possession_team"].notna()
    ]
    grouped = live.groupby(list(by), observed=True)
    out = grouped[["width", "length", "line_height", "centroid_x"]].mean().round(1)
    if set(by) > {"team", "phase"}:
        n = grouped.size()
        out["share_pct"] = (n / n.groupby(level=["team", "phase"]).transform("sum") * 100).round(1)
    return out.reset_index()
