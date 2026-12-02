"""Stage 3 - TRANSFORM: parsed match -> four tidy tables (Parquet).

Data model (one row = one thing; it maps 1:1 to BigQuery tables later)

    players    one row per player          roster, team, position
    frames     one row per frame           time, ball x/y/z, ball state,
                                           possession (raw flag) + possession_phase (smoothed)
    positions  one row per player x frame  x, y, speed  <- the big table
    events     one row per event           pass/shot/... with location

Wide vs long
    Parse hands over a WIDE table: one row per frame, columns per player
    (``<id>_x``, ``<id>_y``, ``<id>_s``), whichever reader produced it. That's handy for plotting a single
    frame, but awkward for analysis: "average speed per player" needs 22
    column operations. In LONG format it's one ``groupby("player_id")``. Long
    format also has a fixed schema, whatever the number of players, which is
    what databases want.

Kinematics
    DFL gives a speed column, but SkillCorner, PFF and others may not, or may
    compute it differently. So we compute our own speed from positions (same
    method for every provider) and keep DFL's value as ``provider_speed`` to
    check ours against.

Event clock
    ``add_event_clock`` keeps DFL's wall-clock event time and fixes the period
    of events DFL logged late. Syncing events to frames is in ``event_sync.py``.

Possession phases
    The provider's possession flag flips at contested touches. ``add_possession_phase``
    keeps it as ``possession`` and adds ``possession_phase``: the same flag
    with flips shorter than ``POSSESSION_MIN_SPELL_S`` ignored (hysteresis).
"""

import math

import numpy as np
import pandas as pd
from football_tracking.config import MAX_PLAUSIBLE_SPEED_MS, POSSESSION_MIN_SPELL_S
from football_tracking.parse import MatchMeta


def team_ground_lookup(meta: MatchMeta) -> dict[str, str]:
    """team_id -> 'home' / 'away'."""
    return {team.team_id: team.ground.value for team in meta.teams}


def build_players(meta: MatchMeta, match_id: str) -> pd.DataFrame:
    rows = []
    for team in meta.teams:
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
                    # resolved in parse: kloppy's mapping + the DFL codes it misses
                    "position": meta.positions.get(p.player_id),
                    "provider_position": meta.provider_positions.get(p.player_id),
                }
            )
    return pd.DataFrame(rows)


def build_frames_and_positions(
    wide: pd.DataFrame, meta: MatchMeta, match_id: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split parse's wide table into a frame table and a long position table."""
    grounds = team_ground_lookup(meta)

    frames = pd.DataFrame(
        {
            "match_id": match_id,
            "period_id": wide["period_id"].astype("int8"),
            "frame_id": wide["frame_id"],
            "time_s": wide["time_s"],  # seconds since the start of the period
            "ball_alive": wide["ball_alive"],
            "possession": wide["ball_owning_team_id"].map(grounds),  # home/away
            "ball_x": wide["ball_x"],
            "ball_y": wide["ball_y"],
            "ball_z": wide["ball_z"],
        }
    )

    # Wide -> long: one small table per player, then stack them.
    keys = wide[["period_id", "frame_id", "time_s"]]
    pieces = []
    for team in meta.teams:
        for p in team.players:
            x_col, y_col, s_col = f"{p.player_id}_x", f"{p.player_id}_y", f"{p.player_id}_s"
            if x_col not in wide:
                continue  # unused substitute: never on the pitch
            piece = pd.DataFrame(
                {
                    "period_id": keys["period_id"].astype("int8"),
                    "frame_id": keys["frame_id"],
                    "time_s": keys["time_s"],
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


def _smooth_team_labels(labels: pd.Series, time_s: pd.Series, min_spell_s: float) -> pd.Series:
    """Hysteresis on one period's per-frame team labels (see add_possession_phase).

    Works on RUNS (maximal stretches of the same raw label), not on frames:
      1. find the runs and how long each lasts, in seconds (start of the next
         run minus start of this one), so the rule is the same at any fps;
      2. walk the runs in time order, keeping a current team ("state"):
         - a run that lasts >= min_spell_s becomes the state, from its FIRST
           frame (the switch is back-dated to when the new team got the ball);
         - a shorter run is a blip: its frames keep the current state;
         - a missing label (NaN) also keeps the current state.
    The period starts in the team of its first run that is long enough, so a
    0.3 s touch right after kick-off can't decide the opening phase.
    """
    lab = labels.to_numpy(dtype=object)
    t = time_s.to_numpy(dtype=float)
    n = len(lab)
    if n == 0:
        return labels.copy()

    missing = pd.isna(lab)
    key = np.where(missing, "<none>", lab)
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    ends = np.r_[starts[1:], n]
    step = float(np.median(np.diff(t))) if n > 1 else 0.0
    duration = np.r_[t[starts[1:]], t[-1] + step] - t[starts]
    # epsilon: 5 frames at 5 fps can come out as 0.9999999 s
    accepted = ~missing[starts] & (duration >= min_spell_s - 1e-6)

    labelled = starts[~missing[starts]]
    if accepted.any():
        state = lab[starts[accepted][0]]
    elif len(labelled):
        state = lab[labelled[0]]
    else:
        state = None

    out = np.empty(n, dtype=object)
    for s, e, ok in zip(starts, ends, accepted):
        if ok:
            state = lab[s]
        out[s:e] = state
    return pd.Series(out, index=labels.index).astype(labels.dtype)


def add_possession_phase(
    frames: pd.DataFrame, min_spell_s: float = POSSESSION_MIN_SPELL_S
) -> pd.DataFrame:
    """Add a cleaner possession signal to the frames table. Grain unchanged (one row per frame).

    New columns:
        possession_phase     'home' / 'away': the team in possession after
                             ignoring flips shorter than ``min_spell_s``
        time_since_switch_s  seconds since possession_phase last changed (or
                             since the period started). Lets metrics separate
                             transitions (the first seconds after a regain or
                             a loss) from settled possession.

    The raw provider flag stays in ``possession``, untouched.

    Why: DFL's flag follows every touch, so a duel can make it go
    home -> away -> home within a few frames. Those blips are not real changes
    of possession. A minimum duration in SECONDS (not frames) gives the same
    answer at 5 and 25 fps. Changes of ``ball_alive`` are ignored on purpose:
    the DFL flag keeps a team through dead ball (throw-ins, free kicks), and
    so does the phase.
    """
    df = frames.sort_values(["period_id", "frame_id"], ignore_index=True)
    df["possession_phase"] = pd.concat(
        [
            _smooth_team_labels(per["possession"], per["time_s"], min_spell_s)
            for _, per in df.groupby("period_id", sort=True)
        ]
    )
    phase = df["possession_phase"]
    new_spell = phase.ne(phase.shift()) | df["period_id"].ne(df["period_id"].shift())
    spell_start = df["time_s"].where(new_spell).ffill()
    df["time_since_switch_s"] = (df["time_s"] - spell_start).where(phase.notna())
    return df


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


def add_event_clock(events: pd.DataFrame, event_path) -> pd.DataFrame:
    """Add DFL's wall-clock ``utc_timestamp`` and fix the period of late-logged events.

    kloppy puts an event in the period it appears under in the XML. Events that
    DFL appended later (corrections) end up in the second half with a negative
    ``time_s`` (J03WPY: 13 events, e.g. a recovery at 11:02 UTC labelled
    period 2, time_s = -3,654 s). Here the period comes from the time instead:
    between that half's KickOff and FinalWhistle events (ELASTIC's rule, see
    ``sync.sportec_events.load_event_data``). ``time_s`` is recomputed on
    kloppy's clock: zero at the half's KickOff event. Events kloppy creates
    itself (BALL_OUT) have no DFL time and keep kloppy's values.
    """
    from football_tracking.sync.sportec_events import load_event_data  # DFL-specific parser

    raw = load_event_data(str(event_path))[["event_id", "period_id", "utc_timestamp"]]
    raw = raw[raw["period_id"] > 0].rename(columns={"period_id": "dfl_period_id"})
    raw["event_id"] = raw["event_id"].astype(str)
    events = events.drop(columns=["utc_timestamp"], errors="ignore").merge(raw, on="event_id", how="left")

    # kloppy's zero per period, measured on the events whose period agrees
    agree = events["period_id"] == events["dfl_period_id"]
    zero = (events.loc[agree, "utc_timestamp"] - pd.to_timedelta(events.loc[agree, "time_s"], unit="s")) \
        .groupby(events.loc[agree, "period_id"]).median()

    fix = events["dfl_period_id"].notna() & ~agree
    events.loc[fix, "period_id"] = events.loc[fix, "dfl_period_id"].astype(int)
    events.loc[fix, "time_s"] = (
        events.loc[fix, "utc_timestamp"] - events.loc[fix, "period_id"].map(zero)).dt.total_seconds()
    return events.drop(columns="dfl_period_id")
