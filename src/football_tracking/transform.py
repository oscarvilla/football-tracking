"""Stage 3 - TRANSFORM: kloppy objects -> four tidy tables (Parquet).

Data model (one row = one thing; it maps 1:1 to BigQuery tables later)

    players    one row per player          roster, team, position
    frames     one row per frame           time, ball x/y/z, ball state, possession
    positions  one row per player x frame  x, y, speed  <- the big table
    events     one row per event           pass/shot/... with location

Wide vs long
    kloppy's ``to_df()`` returns a WIDE table: one row per frame, two columns
    per player (``<id>_x``, ``<id>_y``). That's handy for plotting a single
    frame, but awkward for analysis: "average speed per player" needs 22
    column operations. In LONG format it's one ``groupby("player_id")``. Long
    format also has a fixed schema, whatever the number of players, which is
    what databases want.

Kinematics
    DFL gives a speed column, but SkillCorner, PFF and others may not, or may
    compute it differently. So we compute our own speed from positions (same
    method for every provider) and keep DFL's value as ``provider_speed`` to
    check ours against.
"""

import math

import numpy as np
import pandas as pd
from kloppy.domain import TrackingDataset

from football_tracking.config import MAX_PLAUSIBLE_SPEED_MS


def team_ground_lookup(dataset: TrackingDataset) -> dict[str, str]:
    """team_id -> 'home' / 'away'."""
    return {team.team_id: team.ground.value for team in dataset.metadata.teams}


def build_players(dataset: TrackingDataset, match_id: str) -> pd.DataFrame:
    rows = []
    for team in dataset.metadata.teams:
        for p in team.players:
            rows.append(
                {
                    "match_id": match_id,
                    "player_id": p.player_id,
                    "team_id": team.team_id,
                    "team_name": team.name,
                    "team": team.ground.value,  # 'home' / 'away'
                    "name": p.name,
                    "jersey_no": p.jersey_no,
                    "starting": p.starting,
                    "position": p.starting_position.name if p.starting_position else None,
                }
            )
    return pd.DataFrame(rows)


def build_frames_and_positions(
    dataset: TrackingDataset, match_id: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split kloppy's wide table into a frame table and a long position table."""
    wide = dataset.to_df(engine="pandas")
    grounds = team_ground_lookup(dataset)

    frames = pd.DataFrame(
        {
            "match_id": match_id,
            "period_id": wide["period_id"].astype("int8"),
            "frame_id": wide["frame_id"],
            # seconds since the start of the period
            "time_s": wide["timestamp"].dt.total_seconds(),
            "ball_alive": wide["ball_state"] == "alive",
            "possession": wide["ball_owning_team_id"].map(grounds),  # home/away
            "ball_x": wide["ball_x"],
            "ball_y": wide["ball_y"],
            "ball_z": wide["ball_z"],
        }
    )

    # Wide -> long: one small table per player, then stack them.
    keys = wide[["period_id", "frame_id", "timestamp"]]
    pieces = []
    for team in dataset.metadata.teams:
        for p in team.players:
            x_col, y_col, s_col = f"{p.player_id}_x", f"{p.player_id}_y", f"{p.player_id}_s"
            if x_col not in wide:
                continue  # unused substitute: never on the pitch
            piece = pd.DataFrame(
                {
                    "period_id": keys["period_id"].astype("int8"),
                    "frame_id": keys["frame_id"],
                    "time_s": keys["timestamp"].dt.total_seconds(),
                    "player_id": p.player_id,
                    "team": team.ground.value,
                    "x": wide[x_col],
                    "y": wide[y_col],
                    "provider_speed": pd.to_numeric(wide.get(s_col), errors="coerce"),
                }
            )
            # NaN position = player not on the pitch at that moment
            pieces.append(piece.dropna(subset=["x", "y"]))

    positions = pd.concat(pieces, ignore_index=True)
    positions.insert(0, "match_id", match_id)
    positions = positions.sort_values(["player_id", "period_id", "frame_id"], ignore_index=True)
    return frames, positions


def smoothing_window(smoothing_s: float, dt: float) -> int:
    """How many frames make ``smoothing_s`` seconds at a frame step of ``dt``.

    Nearest whole frame, with exact halves rounded UP, at any frame rate:
        0.3 s at 25 fps (dt 0.04) -> 7.5 -> 8 frames = 0.32 s
        0.3 s at  5 fps (dt 0.2)  -> 1.5 -> 2 frames = 0.40 s

    Why not just ``round(smoothing_s / dt)``? Two traps, both hit in practice:
      - floating point: 0.3 / 0.2 == 1.4999999999999998, so it rounds to 1;
      - Python's round() sends exact halves to the nearest EVEN number
        (round(2.5) == 2), so the answer flips with tiny noise in dt.
    With 1 frame there is no smoothing at all, which is what the 5 fps
    pipeline silently did before this function existed. The tiny epsilon
    absorbs float error; floor(x + 0.5) rounds halves up.
    """
    return max(1, math.floor(smoothing_s / dt + 0.5 + 1e-9))


def add_kinematics(positions: pd.DataFrame, smoothing_s: float = 0.3) -> pd.DataFrame:
    """Add vx, vy (m/s), speed (m/s) and dt (s) to the long positions table.

    Steps, per player and per half:
      1. Smooth x and y with a centred rolling mean over ``smoothing_s``
         (converted to whole frames by ``smoothing_window``).
         Raw positions jitter by a few centimetres; differentiating noise
         multiplies it (a 5 cm jump in 0.04 s already reads as 1.25 m/s).
      2. Velocity = change in smoothed position / change in time.
         Steps 1 + 2 together are simply a secant: the difference of two
         rolling means of w frames telescopes to (x[i+w] - x[i]) / (w * dt).
         So what sets the result is the time span w * dt, not the frame rate:
         5 fps and 25 fps give the same metrics for the same span.
      3. Break the series wherever time jumps (substitution, data gap), so we
         don't invent a 40 m "sprint" across a gap.
      4. Remove physically impossible speeds (tracking glitches).
    """
    df = positions.copy()
    group = df.groupby(["player_id", "period_id"], sort=False)

    dt = group["time_s"].diff()
    typical_dt = dt.median()
    window = smoothing_window(smoothing_s, typical_dt)

    for axis in ("x", "y"):
        df[f"{axis}_smooth"] = group[axis].transform(
            lambda s: s.rolling(window, center=True, min_periods=1).mean()
        )

    vx = group["x_smooth"].diff() / dt
    vy = group["y_smooth"].diff() / dt

    gap = dt > 2.5 * typical_dt  # first frame after a gap: velocity is meaningless
    vx[gap] = np.nan
    vy[gap] = np.nan

    speed = np.hypot(vx, vy)
    glitch = speed > MAX_PLAUSIBLE_SPEED_MS
    vx[glitch], vy[glitch], speed[glitch] = np.nan, np.nan, np.nan

    df["dt"] = dt.where(~gap)
    df["vx"], df["vy"], df["speed"] = vx, vy, speed
    return df.drop(columns=["x_smooth", "y_smooth"])


def build_events(parsed_events, match_id: str, grounds: dict[str, str]) -> pd.DataFrame:
    if parsed_events is None:
        return pd.DataFrame()
    df = parsed_events.to_df(engine="pandas")
    keep = [
        "event_id", "event_type", "period_id", "timestamp", "team_id", "player_id",
        "coordinates_x", "coordinates_y", "end_coordinates_x", "end_coordinates_y",
        "receiver_player_id", "result", "success",
    ]
    df = df[[c for c in keep if c in df.columns]].copy()
    df.insert(0, "match_id", match_id)
    df["time_s"] = df.pop("timestamp").dt.total_seconds()
    df["team"] = df["team_id"].map(grounds)
    return df.rename(columns={
        "coordinates_x": "x", "coordinates_y": "y",
        "end_coordinates_x": "end_x", "end_coordinates_y": "end_y",
    })
