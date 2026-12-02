"""Stage 4 - METRICS: passes, on the frames where they really happened.

Every pass needs its kick frame and receive frame from the event sync
(``event_sync.py``). The logged event time is ~0.5 s late with a wide
spread, so the tracking at the logged time often shows the ball already
travelling or the receiver already there.

Per pass, at the KICK frame:

    pressure       distance from the passer to the nearest opponent, and how
                   many opponents are within ``PRESSURE_RADIUS_M`` (3 m).
    control_at_target
                   the passing team's pitch control (physics/, the same model
                   as space control) at the point where the ball was received
                   or intercepted (the ball position at the receive frame).
                   "If the ball goes there, who gets there first?"
    p_success      control_at_target calibrated as a pass probability:
                   sigmoid(2.346 * logit(p) + 0.952)  (``calibrate``).
                   Raw control is too flat as a probability: passes it rates
                   0.6 succeed less often than that, passes it rates 0.85 more.
                   The SLOPE sharpens the curve, the SHIFT moves it up. Both
                   were fitted on 5,814 synced passes of 7 matches and checked
                   match by match (analysis/pass_calibration_multi.py). The
                   original project's shift-only 1.275 was fitted on
                   unsynced passes and now overshoots.

The label is ``completed``: True for a COMPLETE pass, False for INCOMPLETE
(the opponent won it). Passes that went OUT are kept but not labelled, as in
the original project: no opponent won them.

The target is where the ball actually ended, so a failed pass is scored at
the point where the opponent won it. That is the original project's
definition (it used the next event's location). It answers "how safe was
the space the ball went to", not "how good was the decision".
"""

import jax
import numpy as np
import pandas as pd

from football_tracking.config import PASS_CALIBRATION_SHIFT, PASS_CALIBRATION_SLOPE, PRESSURE_RADIUS_M
from football_tracking.physics.pitch_control import control_at_point
from football_tracking.space_control import player_batches

FPS = 25.0


@jax.jit
def _control_at(points, batch):
    """Home's control at points[i] for the frame in batch[i] (vmap over passes)."""
    return jax.vmap(control_at_point)(points, batch)


def calibrate(control, slope: float = PASS_CALIBRATION_SLOPE, shift: float = PASS_CALIBRATION_SHIFT):
    """Pitch control -> pass-success probability: sigmoid(slope * logit(p) + shift).

    Platt scaling: a logistic regression on the log-odds of the raw value. It
    is monotonic (a pass rated safer stays safer, so ROC-AUC is unchanged) and
    stays strictly inside (0, 1). p is clipped away from 0 and 1 first, where
    the log-odds are infinite.
    """
    p = np.clip(np.asarray(control, dtype=float), 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-(slope * np.log(p / (1 - p)) + shift)))


def passing_team_control(passes: pd.DataFrame, positions: pd.DataFrame,
                         frame_col: str, x_col: str, y_col: str) -> np.ndarray:
    """The passing team's pitch control at (x_col, y_col), at frame ``frame_col``.
    NaN where the frame or the point is missing or a team has no tracked player."""
    out = np.full(len(passes), np.nan)
    ok = passes[[frame_col, x_col, y_col]].notna().all(axis=1).to_numpy()
    if not ok.any():
        return out
    sub = passes[ok]
    keys = pd.DataFrame({"period_id": sub["period_id"].to_numpy(), "frame_id": sub[frame_col].astype(int).to_numpy()})
    batch, counts = player_batches(positions, keys)
    home = np.asarray(_control_at(sub[[x_col, y_col]].to_numpy(dtype=np.float32), batch), dtype=float)
    control = np.where(sub["team"].to_numpy() == "home", home, 1 - home)
    control[((counts["home"] == 0) | (counts["away"] == 0)).to_numpy()] = np.nan
    out[ok] = control
    return out


def pressure_on_passer(passes: pd.DataFrame, positions: pd.DataFrame, frame_col: str = "kick_frame_id",
                       radius_m: float = PRESSURE_RADIUS_M) -> pd.DataFrame:
    """Per pass: distance to the nearest opponent and opponents within ``radius_m``, at ``frame_col``."""
    k = passes[["event_id", "period_id", frame_col, "player_id", "team"]].dropna(subset=[frame_col])
    k = k.astype({frame_col: int}).rename(columns={"player_id": "passer_id", "team": "passing_team"})
    at = positions[["period_id", "frame_id", "player_id", "team", "x", "y"]]
    m = k.merge(at, left_on=["period_id", frame_col], right_on=["period_id", "frame_id"])
    passer = m[m["player_id"] == m["passer_id"]].set_index("event_id")[["x", "y"]]
    opp = m[m["team"] != m["passing_team"]].merge(passer.add_suffix("_passer"), left_on="event_id", right_index=True)
    opp["dist"] = np.hypot(opp["x"] - opp["x_passer"], opp["y"] - opp["y_passer"])
    g = opp.groupby("event_id")["dist"]
    return pd.DataFrame({"nearest_opponent_m": g.min(), "opponents_within_radius": g.apply(lambda d: int((d <= radius_m).sum()))})


def build_passes(events: pd.DataFrame, frames: pd.DataFrame, positions: pd.DataFrame) -> pd.DataFrame:
    """One row per synced pass (DFL PASS events with a kick frame).

    Columns: who and when (team, player_id, receiver_player_id, spadl_type,
    result, completed, kick/receive frame), where (start = ball at the kick,
    end = ball at the receive frame, length_m, duration_s), pressure
    (nearest_opponent_m, opponents_within_radius, under_pressure) and the
    model (control_at_target, p_success).
    """
    p = events[(events["event_type"] == "PASS") & events["synced_frame_id"].notna()].copy()
    p = p.rename(columns={"synced_frame_id": "kick_frame_id"})
    ball = frames.set_index("frame_id")[["ball_x", "ball_y"]]
    p["start_x"] = p["kick_frame_id"].map(ball["ball_x"])
    p["start_y"] = p["kick_frame_id"].map(ball["ball_y"])
    p["end_x"] = p["receive_frame_id"].map(ball["ball_x"])
    p["end_y"] = p["receive_frame_id"].map(ball["ball_y"])
    p["length_m"] = np.hypot(p["end_x"] - p["start_x"], p["end_y"] - p["start_y"])
    p["duration_s"] = (p["receive_frame_id"] - p["kick_frame_id"]) / FPS
    p["completed"] = p["result"].map({"COMPLETE": True, "INCOMPLETE": False}).astype("boolean")  # OUT: <NA>

    p = p.join(pressure_on_passer(p, positions), on="event_id")
    p["under_pressure"] = p["nearest_opponent_m"] <= PRESSURE_RADIUS_M
    p["control_at_target"] = passing_team_control(p, positions, "kick_frame_id", "end_x", "end_y")
    p["p_success"] = calibrate(p["control_at_target"].to_numpy())  # NaN stays NaN

    cols = ["match_id", "event_id", "period_id", "team", "player_id", "receiver_player_id", "spadl_type",
            "result", "completed", "kick_frame_id", "receive_frame_id", "start_x", "start_y", "end_x", "end_y",
            "length_m", "duration_s", "nearest_opponent_m", "opponents_within_radius", "under_pressure",
            "control_at_target", "p_success"]
    return p[cols].sort_values(["period_id", "kick_frame_id"], ignore_index=True)


def pass_summary(passes: pd.DataFrame, by: str = "team", players: pd.DataFrame | None = None,
                 min_passes: int = 1) -> pd.DataFrame:
    """Completion against the model's expectation, per team (or per player).

    completion_pct   completed / (completed + incomplete); OUT passes excluded
    expected_pct     mean p_success over the same passes: what the model expects
                     an average passer to complete from those situations
    above_expected_pp   completion_pct - expected_pct (percentage points):
                     positive = completed more than the situations suggest
    under_pressure_pct  share of passes with an opponent within PRESSURE_RADIUS_M
    """
    labelled = passes[passes["completed"].notna() & passes["p_success"].notna()]
    g = labelled.groupby(by)
    out = pd.DataFrame({
        "n_passes": g.size(),
        "completion_pct": g["completed"].mean().astype(float) * 100,
        "expected_pct": g["p_success"].mean() * 100,
        "under_pressure_pct": g["under_pressure"].mean() * 100,
        "median_length_m": g["length_m"].median(),
    })
    out["above_expected_pp"] = out["completion_pct"] - out["expected_pct"]
    out = out[out["n_passes"] >= min_passes].round(1).reset_index()
    if players is not None and by == "player_id":
        out = players[["player_id", "team", "name", "position"]].merge(out, on="player_id")
    return out.sort_values("above_expected_pp", ascending=False, ignore_index=True)
