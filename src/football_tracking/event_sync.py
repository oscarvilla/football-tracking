"""Stage 3 - TRANSFORM: put every event on its tracking frame (ELASTIC).

Why: DFL events are logged by people. Their `EventTime` is a median 0.8-1.0 s
from the true moment, and 5% are more than 4 s off. No single time shift fixes
that (analysis/sync_baseline.py). Anything that joins an event to the tracking
(pressure on the passer, pass success from pitch control) needs the frame
where the ball was really played.

How: ELASTIC (Kim et al., CIKM 2026), copied in ``sync/``. It ignores the
logged time and location except to keep events in order, and looks at the
trajectories:

1. Episodes: stretches of continuous live play. Each is aligned on its own.
2. End points: a virtual ``control`` event (the next player receives the ball)
   is inserted between two actions of different players; ``out`` before throw-ins,
   goal kicks and corners; ``goal`` after a scored shot. This is how each pass
   also gets a receive frame.
3. Candidate frames: frames where a touch is physically possible. The ball
   is closest to a player (within 3 m, below 4 m high), the ball's acceleration
   peaks, or the ball reaches a boundary.
4. Scores: each event x candidate pair gets a score in [0, 1] from ball
   acceleration, player-ball distance, how far the ball travels after a kick
   (or before a reception) and how the distance changes. It is 0 if the
   candidate belongs to another player.
5. Alignment: Needleman-Wunsch (as in DNA sequence alignment) picks the
   highest-scoring matching that keeps the events in order. Two events may
   share a frame (a dispossession and a tackle). Matches scoring < 0.5 are
   left unsynced (`frame_id` NaN) rather than guessed.

This module is our adapter: it builds ELASTIC's inputs from our tables and
maps the result back to DFL event ids. ELASTIC needs 25 fps: its windows are
in frames.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from football_tracking.sync import elastic_nw, sportec_events
from football_tracking.sync.config import PITCH_X, PITCH_Y
from football_tracking.sync.tracking import format_tracking_for_syncer
from football_tracking.sync.utils import collapse_events

SYNC_FPS = 25.0
ELASTIC_EVENT_COLS = ["period_id", "utc_timestamp", "player_id", "spadl_type", "success"]


def object_ids(players: pd.DataFrame) -> pd.Series:
    """Our player_id -> ELASTIC's object id (``home_23``: team and shirt number)."""
    ids = players["team"] + "_" + players["jersey_no"].astype(int).astype(str)
    return pd.Series(ids.to_numpy(), index=players["player_id"].to_numpy())


def wide_tracking(frames: pd.DataFrame, positions: pd.DataFrame, players: pd.DataFrame,
                  pitch_length: float, pitch_width: float) -> pd.DataFrame:
    """Our tables -> the wide table ELASTIC reads (as kloppy's ``to_df`` gives it).

    Columns: frame_id, period_id, timestamp (s since the half's first frame),
    ball_state ("alive"/"dead"), ball_x/y/z, and <object_id>_x/_y per player.
    Coordinates move to ELASTIC's origin, the bottom-left corner (0..105, 0..68);
    the orientation is the same (home attacks +x).
    """
    if (pitch_length, pitch_width) != (PITCH_X, PITCH_Y):
        raise ValueError(f"ELASTIC assumes a {PITCH_X} x {PITCH_Y} m pitch, got {pitch_length} x {pitch_width}")
    dx, dy = pitch_length / 2, pitch_width / 2

    wide = frames[["frame_id", "period_id", "time_s", "ball_alive", "ball_x", "ball_y", "ball_z"]].copy()
    wide = wide.rename(columns={"time_s": "timestamp"})
    wide["ball_state"] = np.where(wide.pop("ball_alive"), "alive", "dead")
    wide["ball_x"] += dx
    wide["ball_y"] += dy

    pos = positions[["period_id", "frame_id", "player_id", "x", "y"]].copy()
    pos["object_id"] = pos["player_id"].map(object_ids(players))
    pos["x"] += dx
    pos["y"] += dy
    xy = pos.pivot_table(index=["period_id", "frame_id"], columns="object_id", values=["x", "y"], aggfunc="first")
    xy.columns = [f"{obj}_{axis}" for axis, obj in xy.columns]
    wide = wide.merge(xy.reset_index(), on=["period_id", "frame_id"], how="inner")
    return wide.sort_values(["period_id", "frame_id"], ignore_index=True)


def run_elastic(events: pd.DataFrame, raw_events: pd.DataFrame, wide: pd.DataFrame) -> pd.DataFrame:
    """ELASTIC on events already in its format. Returns one row per input event,
    in input order, with ``frame_id``, ``receive_frame_id``, ``receiver_id``, ``score``.

    ``raw_events`` (all DFL events, from ``sportec_events.load_event_data``) only
    gives each half's kick-off time, which anchors the tracking clock.
    """
    tracking = format_tracking_for_syncer(wide, raw_events, fps=SYNC_FPS)
    # ELASTIC was written for pandas 2: text columns of dtype `object` and times
    # in nanoseconds. pandas 3 uses a `str` dtype and parses times in microseconds.
    tracking = tracking.astype({"player_id": object})
    events = events.reset_index(drop=True).astype({"player_id": object, "utc_timestamp": "datetime64[ns]"})
    syncer = elastic_nw.ELASTIC_NW(events, tracking, fps=SYNC_FPS)
    synced = collapse_events(syncer.run())  # virtual control/out/goal rows become receive_* columns
    if len(synced) != len(events):
        raise RuntimeError(f"ELASTIC returned {len(synced)} events for {len(events)} inputs")
    return synced


def sync_events(
    events: pd.DataFrame,
    event_path: Path,
    meta_path: Path,
    frames: pd.DataFrame,
    positions: pd.DataFrame,
    players: pd.DataFrame,
    pitch_length: float,
    pitch_width: float,
) -> pd.DataFrame:
    """Add synced frames to our ``events`` table (grain unchanged: one row per event).

    New columns, NaN for events ELASTIC does not handle (cards, substitutions,
    deletes, fouls...) or could not place with confidence:
        spadl_type        ELASTIC's action type (pass, interception, tackle...)
        synced_frame_id   the frame the action happened
        receive_frame_id  for passes, crosses, shots...: the frame it was received
        sync_score        alignment score in [0, 1]; below 0.5 is left unsynced
        synced_time_s     synced_frame_id as time since the half's first frame
    """
    lineup = sportec_events.load_lineup_data(str(meta_path))
    raw = sportec_events.load_event_data(str(event_path))
    elastic_in = sportec_events.events_for_syncer(lineup, raw)

    synced = run_elastic(elastic_in[ELASTIC_EVENT_COLS], raw, wide_tracking(frames, positions, players, pitch_length, pitch_width))
    synced["event_id"] = elastic_in["event_id"].to_numpy()  # same rows, same order

    out = synced[["event_id", "spadl_type", "frame_id", "receive_frame_id", "score"]].rename(
        columns={"frame_id": "synced_frame_id", "score": "sync_score"})
    events = events.drop(columns=[c for c in out.columns if c != "event_id" and c in events.columns])
    events = events.merge(out, on="event_id", how="left")

    # The synced frame identifies the half by itself (frame ids restart high in
    # each half), so take its time from `frames`, not from the event's period.
    events["synced_time_s"] = events["synced_frame_id"].map(frames.set_index("frame_id")["time_s"])
    return events
