"""Stage 4 - METRICS: passes, on the frames where they really happened.

Every pass needs its kick frame and receive frame from the event sync
(``event_sync.py``). The logged event time is ~0.5 s late with a wide
spread, so the tracking at the logged time often shows the ball already
travelling or the receiver already there.

Per pass, at the KICK frame:

    pressure       distance from the passer to the nearest opponent, and how
                   many opponents are within ``PRESSURE_RADIUS_M`` (3 m).
                   Plain geometry: a defender 4 m away sprinting in and one
                   2 m away running off count the same.
    time_to_pressure_s
                   the fastest opponent's time to reach the ball at the kick
                   (physics/kinematics.py, the time to intercept that pitch
                   control is built on). It takes speed, running direction and
                   reaction time into account: how long the passer had before
                   someone could get to the ball. An opponent standing right
                   there still needs the reaction time (0.525 s).
    presser_id     the fastest opponent, the one behind time_to_pressure_s.
    control_at_passer
                   the passing team's pitch control at the ball at the kick:
                   ~1 = the passer stands in his team's space, ~0.5 = the ball
                   is contested where he stands.
    control_at_target
                   the passing team's pitch control (physics/, the same model
                   as space control) at the point where the ball was received
                   or intercepted (the ball position at the receive frame).
                   "If the ball goes there, who gets there first?"
    aerial         the ball rose above ``AERIAL_HEIGHT_M`` (2 m) between kick
                   and reception (``peak_ball_z_m``): a lofted pass.
    launch         how the ball left the foot (``launch_velocity``): the
                   frame of the kick's impulse, the mean velocity over the
                   first 0.24 s and the vertical speed at the kick. The pass
                   as struck, before anyone touches it: the input of the
                   trajectory model (where would the ball have gone?).
    p_success      control_at_target calibrated as a pass probability, with
                   one curve per pass height (``pass_probability``):
                     ground  sigmoid(2.728 * logit(p) + 1.246)
                     aerial  sigmoid(1.572 * logit(p) + 0.433)
                   Raw control is too flat as a probability: passes it rates
                   0.6 succeed less often than that, passes it rates 0.85 more.
                   The SLOPE sharpens the curve, the SHIFT moves it up. A ball
                   in the air lands in a duel (a header, a contested first
                   touch), so the race to the spot matters less (flatter) and
                   the pass is harder (lower). With one curve for both, aerial
                   passes were over-rated by 5 points. Fitted on 5,814 synced
                   passes of 7 matches and checked match by match
                   (analysis/pass_calibration_multi.py, pass_pressure.py).

First touch at the kick (``first_touch_at_kick``), from what is known when
the ball is struck: where the untouched ball would go (physics/ball.py, from
the launch) and who would control it first along the way
(physics/first_touch.py, the passer excluded):

    p_teammate_first, p_opponent_first, p_nobody
                   chance that a teammate, an opponent or nobody (out of
                   play, never reached within 5 s) controls it first; they
                   add up to 1. Control rate 9 /s (config.FIRST_TOUCH_RATE).
    likely_receiver_id, p_likely_receiver
                   the teammate with the highest chance: for a failed pass,
                   whom it was probably meant for (DFL records only who got
                   the ball). Right on 92.4% of completed passes.
    predicted_peak_z_m
                   the highest point of the predicted path: lofted above 2 m,
                   known at the kick (agrees with the measured height on
                   97.6% of passes).
    p_success_kick the pass probability judged at the kick
                   (``pass_probability_at_kick``): q = p_teammate_first /
                   (p_teammate_first + p_opponent_first), the chance a
                   teammate gets it if anyone does, calibrated with one curve
                   per predicted height:
                     ground  sigmoid(1.182 * logit(q) + 1.272)
                     lofted  sigmoid(0.685 * logit(q) + 0.160)
                   ROC-AUC 0.915 against 0.937 for p_success on the same
                   passes; fitted and validated leave-one-match-out
                   (analysis/pass_model_kick.py). NaN for the ~0.2% of
                   passes nobody can reach on the predicted path.

Unlike p_success it does not look at where the ball ended, so a failed pass
is not judged at the spot where it was cut out.

Descriptive context (in no model; for splits, controls and visualisations):

    direction      forward / sideways / backward from the launch velocity,
                   seen from the passing team (``pass_direction``)
    third          defensive / middle / attacking third where the pass
                   starts, seen from the passing team (``pitch_third``)
    opponents_nearby, opponents_nearby_ahead, opponents_nearby_behind
                   opponents within ``NEARBY_RADIUS_M`` (5 m) of the passer
                   at the kick, and how many are nearer the goal he attacks
                   or nearer his own
    opponents_reaching_path
                   the traffic in the pass lane: opponents who could reach
                   the predicted path in time, before the likely receiver
                   can (``first_touch_at_kick``)

Pressure is reported but not in p_success: on top of the aerial curves it
improved held-out log loss by only 0.3%. A pressed passer mostly chooses
shorter passes into contested space, and control_at_target already sees that.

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

from football_tracking.config import (
    AERIAL_HEIGHT_M,
    FIRST_TOUCH_RATE,
    NEARBY_RADIUS_M,
    PASS_CALIBRATION,
    PASS_KICK_CALIBRATION,
    PRESSURE_RADIUS_M,
)
from football_tracking.physics.ball import STEP_S, ball_paths
from football_tracking.physics.first_touch import REACH_M, SIGMA_ARRIVAL_S, first_touches, playable
from football_tracking.physics.kinematics import time_to_intercept
from football_tracking.physics.pitch_control import control_at_point
from football_tracking.space_control import TEAM_ID, player_batches, slot_player_ids

FPS = 25.0
GRAVITY = 9.81  # m/s^2
LAUNCH_SEARCH_FRAMES = 3  # the kick is looked for within +-3 frames of the synced kick frame
LAUNCH_WINDOW_FRAMES = 6  # launch velocity: straight-line fit over the next 6 frames (0.24 s)
IN_FLIGHT_VZ = 0.5  # m/s: a launch rising faster than this is in flight, otherwise along the ground
PATH_HORIZON_S = 5.0  # the untouched ball is followed for 5 s (99% of completed passes arrive sooner)
DIRECTIONS = ["forward", "sideways", "backward"]
THIRDS = ["defensive", "middle", "attacking"]


@jax.jit
def _control_at(points, batch):
    """Home's control at points[i] for the frame in batch[i] (vmap over passes)."""
    return jax.vmap(control_at_point)(points, batch)


@jax.jit
def _tti_to(points, batch):
    """(n, slots): every player slot's time to intercept points[i], in the frame of batch[i]."""
    return jax.vmap(lambda q, b: jax.vmap(time_to_intercept, in_axes=(None, 0))(q, b))(points, batch)


@jax.jit
def _tti_along(paths, batch):
    """(n, steps, slots): every player slot's time to intercept each point of pass i's path, in the frame of batch[i]."""
    return jax.vmap(lambda path, b: jax.vmap(lambda q: jax.vmap(time_to_intercept, in_axes=(None, 0))(q, b))(path))(
        paths, batch)


def pass_direction(team, dx, dy) -> pd.Categorical:
    """forward / sideways / backward, seen from the passing team (home attacks
    +x in both halves): forward = within 45 degrees of the direction of the
    opponent's goal, backward = within 45 degrees of its own goal, sideways =
    the rest. Missing where (dx, dy) is missing or zero."""
    towards = np.where(np.asarray(team) == "home", 1.0, -1.0)
    dx, dy = np.asarray(dx, dtype=float), np.asarray(dy, dtype=float)
    angle = np.degrees(np.arctan2(np.abs(dy), towards * dx))
    angle[(dx == 0) & (dy == 0)] = np.nan
    return pd.cut(angle, [0, 45, 135, 180], include_lowest=True, labels=DIRECTIONS)


def pitch_third(team, x, pitch_length: float) -> pd.Categorical:
    """defensive / middle / attacking third of the pitch length at ``x``, seen
    from the team (defensive = nearest its own goal). A point on a third line
    goes to the third nearer the team's own goal."""
    towards = np.where(np.asarray(team) == "home", 1.0, -1.0)
    edge = pitch_length / 6
    return pd.cut(towards * np.asarray(x, dtype=float), [-np.inf, -edge, edge, np.inf], labels=THIRDS)


def calibrate(control, slope: float, shift: float):
    """Pitch control -> pass-success probability: sigmoid(slope * logit(p) + shift).

    Platt scaling: a logistic regression on the log-odds of the raw value. It
    is monotonic (a pass rated safer stays safer, so ROC-AUC is unchanged) and
    stays strictly inside (0, 1). p is clipped away from 0 and 1 first, where
    the log-odds are infinite.
    """
    p = np.clip(np.asarray(control, dtype=float), 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-(slope * np.log(p / (1 - p)) + shift)))


def _two_curves(score, aerial, curves: dict) -> np.ndarray:
    """``calibrate`` with the ground or the aerial (slope, shift) of ``curves``;
    NaN where the score or aerial is NaN."""
    aerial = np.asarray(aerial, dtype=float)
    ground = calibrate(score, *curves["ground"])
    lofted = calibrate(score, *curves["aerial"])
    return np.where(np.isnan(aerial), np.nan, np.where(aerial == 1, lofted, ground))


def pass_probability(control, aerial) -> np.ndarray:
    """p_success: ``calibrate`` with the ground or the aerial curve of
    ``config.PASS_CALIBRATION``. NaN where control or aerial is NaN."""
    return _two_curves(control, aerial, PASS_CALIBRATION)


def pass_probability_at_kick(p_teammate, p_opponent, peak_z) -> np.ndarray:
    """p_success_kick, from the first touch at the kick.

    q = p_teammate / (p_teammate + p_opponent): the chance a teammate gets the
    ball if anyone does (the label, completed vs intercepted, leaves out passes
    that went out). Calibrated with ``config.PASS_KICK_CALIBRATION``: the
    lofted curve where the predicted path peaks above AERIAL_HEIGHT_M, the
    ground curve otherwise. NaN where nobody can reach the ball (q = 0/0) or
    an input is NaN.
    """
    mate, opp = np.asarray(p_teammate, dtype=float), np.asarray(p_opponent, dtype=float)
    peak = np.asarray(peak_z, dtype=float)
    reachable = mate + opp > 1e-9
    q = np.divide(mate, mate + opp, out=np.full_like(mate, np.nan), where=reachable)
    lofted = np.where(np.isnan(peak), np.nan, peak > AERIAL_HEIGHT_M)
    return _two_curves(q, lofted, PASS_KICK_CALIBRATION)


def _ball_track(frames: pd.DataFrame) -> pd.DataFrame:
    return frames.set_index("frame_id")[["ball_x", "ball_y", "ball_z"]].sort_index()


def _launch_window(ball: pd.DataFrame, launch: int, receive: float) -> pd.DataFrame:
    """The tracked ball over the launch window: the LAUNCH_WINDOW_FRAMES frames
    after the kick, stopping before the receive frame; untracked frames dropped."""
    last = launch + LAUNCH_WINDOW_FRAMES
    if not np.isnan(receive):
        last = min(last, int(receive) - 1)
    return ball.loc[launch + 1:last].dropna()


def _vertical_speed(t: np.ndarray, z: np.ndarray) -> float:
    """Initial vertical speed: ballistic fit (z + g t^2/2 linear in t) or ground fit
    (z linear in t), whichever leaves the smaller squared error."""
    best = None
    for lifted in (z + GRAVITY * t ** 2 / 2, z):
        slope, icept = np.polyfit(t, lifted, 1)
        err = np.sum((lifted - (slope * t + icept)) ** 2)
        if best is None or err < best[1]:
            best = (slope, err)
    return float(best[0])


def launch_velocity(passes: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """How the ball left the foot: the frame it was struck and its velocity just after.

    launch_frame_id   within +-LAUNCH_SEARCH_FRAMES of the synced kick frame,
                      the frame where the ball's velocity vector changes most:
                      the impulse of the kick. Speed alone would miss one-touch
                      passes, where the ball arrives as fast as it leaves.
    launch_vx/vy      slope of a straight line fitted to the ball's x and y
                      over the next LAUNCH_WINDOW_FRAMES frames (0.24 s): the
                      mean velocity over the first quarter-second. The ball is
                      already slowing, so this is ~1 m/s below the speed at
                      the instant of contact; the line is steady where a curve
                      would be noisy (shift the window one frame: <= 0.6 m/s
                      for 90% of passes, against 1.7 m/s for a quadratic).
    launch_vz         vertical speed at the instant of the kick. Two fits of
                      the height, and the one with the smaller error wins:
                      in flight, z + g t^2 / 2 is a straight line in t (a
                      ball under gravity); on the ground, z itself is (the
                      grass holds the ball up, so gravity must not be added:
                      it would invent ~1.4 m/s of lift on every rolling pass).
    launch_speed_ms   horizontal speed, hypot(vx, vy)
    launch_elevation_deg   angle above the ground, atan2(vz, horizontal speed)

    The window stops before the receive frame; with fewer than 4 frames left
    (a touch within 0.16 s) the velocity is NaN.
    """
    f = _ball_track(frames)
    vx = f["ball_x"].diff().shift(-1) * FPS  # velocity from frame f to f+1
    vy = f["ball_y"].diff().shift(-1) * FPS
    jump = np.hypot(vx - vx.shift(1), vy - vy.shift(1))  # change of velocity at frame f
    rows = []
    for kick, receive in zip(passes["kick_frame_id"].to_numpy(), passes["receive_frame_id"].to_numpy()):
        row = dict.fromkeys(["launch_frame_id", "launch_vx", "launch_vy", "launch_vz"], np.nan)
        rows.append(row)
        if np.isnan(kick):
            continue
        search = jump.loc[kick - LAUNCH_SEARCH_FRAMES:kick + LAUNCH_SEARCH_FRAMES].dropna()
        if search.empty:
            continue
        launch = int(search.idxmax())
        row["launch_frame_id"] = launch
        seg = _launch_window(f, launch, receive)
        if len(seg) < 4:
            continue
        t = (seg.index.to_numpy() - launch) / FPS
        row["launch_vx"] = np.polyfit(t, seg["ball_x"].to_numpy(), 1)[0]
        row["launch_vy"] = np.polyfit(t, seg["ball_y"].to_numpy(), 1)[0]
        row["launch_vz"] = _vertical_speed(t, seg["ball_z"].to_numpy())
    out = pd.DataFrame(rows, index=passes.index)
    out["launch_speed_ms"] = np.hypot(out["launch_vx"], out["launch_vy"])
    out["launch_elevation_deg"] = np.degrees(np.arctan2(out["launch_vz"], out["launch_speed_ms"]))
    return out


def path_start(passes: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """Where the untouched ball's path starts: the launch fit at the middle of its window.

    Needs the columns of ``launch_velocity``. A straight line fitted by least
    squares passes through the mean of its points, so the launch line's own
    point is the ball's mean position at the window's mean time.

    t0_s      that time, in seconds after the kick (0.14 s for a full window)
    x, y      the ball's mean position over the window
    vx, vy    launch_vx, launch_vy
    z, vz     in flight (launch_vz > IN_FLIGHT_VZ): the fitted parabola's
              height at t0 and launch_vz slowed by gravity since the kick.
              Along the ground: 0 and 0 (the tracked ball's centre sits about
              0.1 m up while it rolls; the path model wants it on the grass).

    NaN where the launch velocity is NaN.
    """
    ball = _ball_track(frames)
    cols = ["t0_s", "x", "y", "z", "vx", "vy", "vz"]
    out = pd.DataFrame(np.nan, index=passes.index, columns=cols)
    ok = passes[["launch_frame_id", "launch_vx", "launch_vy", "launch_vz"]].notna().all(axis=1)
    for i, launch, receive, vz0 in zip(passes.index[ok], passes.loc[ok, "launch_frame_id"].astype(int),
                                       passes.loc[ok, "receive_frame_id"].astype(float), passes.loc[ok, "launch_vz"]):
        seg = _launch_window(ball, launch, receive)
        t = (seg.index.to_numpy() - launch) / FPS
        t0 = t.mean()
        flying = vz0 > IN_FLIGHT_VZ
        z = np.mean(seg["ball_z"].to_numpy() + GRAVITY * t ** 2 / 2) - GRAVITY * t0 ** 2 / 2 if flying else 0.0
        out.loc[i, ["t0_s", "x", "y", "z", "vz"]] = [t0, seg["ball_x"].mean(), seg["ball_y"].mean(), z,
                                                     vz0 - GRAVITY * t0 if flying else 0.0]
    out["vx"], out["vy"] = passes["launch_vx"].where(ok), passes["launch_vy"].where(ok)
    return out


def first_touch_at_kick(passes: pd.DataFrame, frames: pd.DataFrame, positions: pd.DataFrame,
                        half_length: float, half_width: float, sigma: float = SIGMA_ARRIVAL_S,
                        rate: float = FIRST_TOUCH_RATE, reach: float = REACH_M,
                        horizon_s: float = PATH_HORIZON_S) -> pd.DataFrame:
    """Who would reach the ball first, from what is known when it is struck.

    The ball's path from ``path_start`` (physics/ball.py), the players at the
    launch frame, and physics/first_touch.py along that path for
    ``horizon_s``; the passer may not take his own pass. Needs the columns of
    ``launch_velocity``.

    p_teammate_first    chance that a teammate of the passer controls the ball first
    p_opponent_first    chance that an opponent does
    p_nobody            chance that nobody does within ``horizon_s``: it goes
                        out of play or is never reached. The three add up to 1.
    likely_receiver_id  the teammate with the highest chance: for a failed
                        pass, the best guess of whom it was meant for
    p_likely_receiver   his chance to be first
    predicted_peak_z_m  the highest point of the predicted path (m): lofted
                        above AERIAL_HEIGHT_M, known at the kick
    opponents_reaching_path
                        descriptive: opponents who could get to the ball's
                        path no later than the ball, at a point where it can
                        be played, before the likely receiver can get to it
                        (expected arrival times, no spread). The pass lane's
                        traffic. Without a likely receiver, along the whole
                        path.

    The control rate is the pass model's (config.FIRST_TOUCH_RATE, 9 /s);
    the arrival spread and the reach are Spearman's.

    NaN (None for the receiver) where the launch velocity is NaN.
    """
    out = pd.DataFrame({"p_teammate_first": np.nan, "p_opponent_first": np.nan, "p_nobody": np.nan,
                        "likely_receiver_id": None, "p_likely_receiver": np.nan, "predicted_peak_z_m": np.nan,
                        "opponents_reaching_path": np.nan},
                       index=passes.index)
    start = path_start(passes, frames)
    ok = start["t0_s"].notna().to_numpy()
    if not ok.any():
        return out
    sub, st = passes[ok], start[ok]
    keys = pd.DataFrame({"period_id": sub["period_id"].to_numpy(),
                         "frame_id": sub["launch_frame_id"].astype(int).to_numpy()})
    batch, _ = player_batches(positions, keys)
    ids = slot_player_ids(positions, keys)
    eligible = np.asarray(batch.valid) & (ids != sub["player_id"].to_numpy()[:, None])

    f32 = np.float32
    path_xy, path_z = ball_paths(st[["x", "y"]].to_numpy(f32), st["z"].to_numpy(f32), st[["vx", "vy"]].to_numpy(f32),
                                 st["vz"].to_numpy(f32), int(round(horizon_s / STEP_S)))
    p_player, p_none = first_touches(path_xy, path_z, st["t0_s"].to_numpy(f32), batch, eligible,
                                     half_length, half_width, sigma, rate, reach)
    p_player = np.asarray(p_player, dtype=float)
    mine = np.asarray(batch.team_id) == sub["team"].map(TEAM_ID).to_numpy()[:, None]
    out.loc[ok, "p_teammate_first"] = (p_player * mine).sum(axis=1)
    out.loc[ok, "p_opponent_first"] = (p_player * ~mine).sum(axis=1)
    out.loc[ok, "p_nobody"] = np.asarray(p_none, dtype=float)
    candidates = np.where(mine & eligible, p_player, -1.0)
    best = candidates.argmax(axis=1)
    has = candidates.max(axis=1) >= 0
    rows = np.arange(len(sub))
    out.loc[ok, "likely_receiver_id"] = np.where(has, ids[rows, best], None)
    out.loc[ok, "p_likely_receiver"] = np.where(has, p_player[rows, best], np.nan)
    out.loc[ok, "predicted_peak_z_m"] = np.asarray(path_z, dtype=float).max(axis=1)

    # who could be at the ball, on time, where it can be played: (passes, steps, slots)
    t = st["t0_s"].to_numpy()[:, None] + STEP_S * np.arange(path_z.shape[1])
    can = np.asarray(_tti_along(path_xy, batch)) <= t[:, :, None]
    can &= np.asarray(playable(path_xy, path_z, half_length, half_width, reach), dtype=bool)[:, :, None]
    receiver_there = can[rows, :, best] & has[:, None]                     # (passes, steps)
    until = np.where(receiver_there.any(axis=1), receiver_there.argmax(axis=1), can.shape[1] - 1)
    before = np.arange(can.shape[1])[None, :] <= until[:, None]
    opponent = ~mine & np.asarray(batch.valid)
    out.loc[ok, "opponents_reaching_path"] = ((can & before[:, :, None]).any(axis=1) & opponent).sum(axis=1)
    out["opponents_reaching_path"] = out["opponents_reaching_path"].astype("Int64")
    return out


def peak_ball_height(passes: pd.DataFrame, frames: pd.DataFrame) -> np.ndarray:
    """Highest ball_z from the kick frame to the receive frame (NaN without a receive frame)."""
    z = frames.set_index("frame_id")["ball_z"].sort_index()
    ids, vals = z.index.to_numpy(), z.to_numpy()
    out = np.full(len(passes), np.nan)
    for i, (a, b) in enumerate(zip(passes["kick_frame_id"].to_numpy(), passes["receive_frame_id"].to_numpy())):
        if np.isnan(a) or np.isnan(b):
            continue
        seg = vals[np.searchsorted(ids, a):np.searchsorted(ids, b, side="right")]
        if len(seg) and not np.isnan(seg).all():
            out[i] = np.nanmax(seg)
    return out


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


def fastest_opponent(passes: pd.DataFrame, positions: pd.DataFrame, frame_col: str = "kick_frame_id",
                     x_col: str = "start_x", y_col: str = "start_y") -> pd.DataFrame:
    """The opponent who would reach (x_col, y_col) first, at ``frame_col``.

    time_to_pressure_s   his time to intercept that point (s)
    presser_id           who he is: the presser, for "who presses" questions
                         (his role, his team's pressing height)
    NaN / None where the frame or point is missing or no opponent is tracked.
    """
    out = pd.DataFrame({"time_to_pressure_s": np.nan, "presser_id": None}, index=passes.index)
    ok = passes[[frame_col, x_col, y_col]].notna().all(axis=1).to_numpy()
    if not ok.any():
        return out
    sub = passes[ok]
    keys = pd.DataFrame({"period_id": sub["period_id"].to_numpy(), "frame_id": sub[frame_col].astype(int).to_numpy()})
    batch, _ = player_batches(positions, keys)
    tti = np.asarray(_tti_to(sub[[x_col, y_col]].to_numpy(dtype=np.float32), batch), dtype=float)
    opponent = np.where(sub["team"].to_numpy() == "home", 1, 0)[:, None]
    is_opp = np.asarray(batch.valid) & (np.asarray(batch.team_id) == opponent)
    tti = np.where(is_opp, tti, np.inf)
    first = tti.argmin(axis=1)
    t = tti[np.arange(len(sub)), first]
    found = np.isfinite(t)
    out.loc[ok, "time_to_pressure_s"] = np.where(found, t, np.nan)
    out.loc[ok, "presser_id"] = np.where(found, slot_player_ids(positions, keys)[np.arange(len(sub)), first], None)
    return out


def time_to_pressure(passes: pd.DataFrame, positions: pd.DataFrame, frame_col: str = "kick_frame_id",
                     x_col: str = "start_x", y_col: str = "start_y") -> np.ndarray:
    """Seconds the fastest opponent needs to reach (x_col, y_col) at ``frame_col``
    (``fastest_opponent``). NaN where the frame or point is missing or no opponent is tracked."""
    return fastest_opponent(passes, positions, frame_col, x_col, y_col)["time_to_pressure_s"].to_numpy(dtype=float)


def pressure_on_passer(passes: pd.DataFrame, positions: pd.DataFrame, frame_col: str = "kick_frame_id",
                       radius_m: float = PRESSURE_RADIUS_M, nearby_m: float = NEARBY_RADIUS_M) -> pd.DataFrame:
    """Per pass, at ``frame_col``: distance to the nearest opponent, opponents
    within ``radius_m``, and, descriptive, opponents within ``nearby_m``:
    all of them, those ahead of the passer (nearer the goal he attacks) and
    those behind him (nearer his own goal). One level with him is neither."""
    k = passes[["event_id", "period_id", frame_col, "player_id", "team"]].dropna(subset=[frame_col])
    k = k.astype({frame_col: int}).rename(columns={"player_id": "passer_id", "team": "passing_team"})
    at = positions[["period_id", "frame_id", "player_id", "team", "x", "y"]]
    m = k.merge(at, left_on=["period_id", frame_col], right_on=["period_id", "frame_id"])
    passer = m[m["player_id"] == m["passer_id"]].set_index("event_id")[["x", "y"]]
    opp = m[m["team"] != m["passing_team"]].merge(passer.add_suffix("_passer"), left_on="event_id", right_index=True)
    opp["dist"] = np.hypot(opp["x"] - opp["x_passer"], opp["y"] - opp["y_passer"])
    ahead = np.where(opp["passing_team"] == "home", 1.0, -1.0) * (opp["x"] - opp["x_passer"])
    near = opp["dist"] <= nearby_m
    g = opp.assign(within=opp["dist"] <= radius_m, near=near, near_ahead=near & (ahead > 0),
                   near_behind=near & (ahead < 0)).groupby("event_id")
    return pd.DataFrame({"nearest_opponent_m": g["dist"].min(), "opponents_within_radius": g["within"].sum(),
                         "opponents_nearby": g["near"].sum(), "opponents_nearby_ahead": g["near_ahead"].sum(),
                         "opponents_nearby_behind": g["near_behind"].sum()})


def build_passes(events: pd.DataFrame, frames: pd.DataFrame, positions: pd.DataFrame,
                 pitch_length: float, pitch_width: float) -> pd.DataFrame:
    """One row per synced pass (DFL PASS events with a kick frame).

    Columns: who and when (team, player_id, receiver_player_id, spadl_type,
    result, completed, kick/receive frame), where (start = ball at the kick,
    end = ball at the receive frame, length_m, duration_s, peak_ball_z_m,
    aerial), launch (launch_frame_id, launch_vx/vy/vz, launch_speed_ms,
    launch_elevation_deg), pressure
    (nearest_opponent_m, opponents_within_radius, under_pressure,
    time_to_pressure_s, control_at_passer), the model (control_at_target,
    p_success) and the first touch at the kick (``first_touch_at_kick``:
    p_teammate_first, p_opponent_first, p_nobody, likely_receiver_id,
    p_likely_receiver, predicted_peak_z_m; the pitch size tells when the ball
    is out) with its calibrated probability p_success_kick.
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
    p = p.join(launch_velocity(p, frames))

    p = p.join(pressure_on_passer(p, positions), on="event_id")
    p["under_pressure"] = p["nearest_opponent_m"] <= PRESSURE_RADIUS_M
    p = p.join(fastest_opponent(p, positions))
    p["control_at_passer"] = passing_team_control(p, positions, "kick_frame_id", "start_x", "start_y")
    p["control_at_target"] = passing_team_control(p, positions, "kick_frame_id", "end_x", "end_y")
    peak = peak_ball_height(p, frames)
    aerial = np.where(np.isnan(peak), np.nan, peak > AERIAL_HEIGHT_M)  # 1.0 / 0.0 / NaN
    p["peak_ball_z_m"] = peak
    p["aerial"] = pd.array(aerial, dtype="Float64").astype("boolean")  # NaN -> <NA>
    p["p_success"] = pass_probability(p["control_at_target"].to_numpy(), aerial)
    p = p.join(first_touch_at_kick(p, frames, positions, pitch_length / 2, pitch_width / 2))
    p["p_success_kick"] = pass_probability_at_kick(p["p_teammate_first"], p["p_opponent_first"],
                                                   p["predicted_peak_z_m"])
    p["direction"] = pass_direction(p["team"], p["launch_vx"], p["launch_vy"])
    p["third"] = pitch_third(p["team"], p["start_x"], pitch_length)

    cols = ["match_id", "event_id", "period_id", "team", "player_id", "receiver_player_id", "spadl_type",
            "result", "completed", "kick_frame_id", "receive_frame_id", "start_x", "start_y", "end_x", "end_y",
            "length_m", "duration_s", "third", "peak_ball_z_m", "aerial", "launch_frame_id", "launch_vx", "launch_vy",
            "launch_vz", "launch_speed_ms", "launch_elevation_deg", "direction",
            "nearest_opponent_m", "opponents_within_radius", "under_pressure", "opponents_nearby",
            "opponents_nearby_ahead", "opponents_nearby_behind", "time_to_pressure_s", "presser_id",
            "control_at_passer", "control_at_target", "p_success",
            "p_teammate_first", "p_opponent_first", "p_nobody", "likely_receiver_id", "p_likely_receiver",
            "predicted_peak_z_m", "p_success_kick", "opponents_reaching_path"]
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
    pressed_above_expected_pp   above_expected_pp over the under-pressure passes
                     only: who holds up when closed down (NaN without any)
    median_time_to_pressure_s   typical time the fastest opponent needed to reach
                     the ball at the kick: lower = more closely pressed
    aerial_pct       share of lofted passes (ball above AERIAL_HEIGHT_M)
    expected_kick_pct, above_expected_kick_pp
                     the same comparison with p_success_kick, the pass judged
                     at the kick: a failed pass is not judged where it was cut
                     out. Over the passes the at-kick model can score, which
                     leaves out the passes blocked at the foot (no flight to
                     measure, see blocked_pct): above_expected_kick_pp is
                     completion minus expectation over the same passes, so it
                     need not equal completion_pct - expected_kick_pct.
    blocked_pct      share of passes cut out within 0.16 s of the kick, too
                     soon to measure a launch: blocked at the foot (1.4% of
                     all labelled passes). Read it next to the at-kick gap.
                     The kick columns are NaN for outputs written before them.
    """
    labelled = passes[passes["completed"].notna() & passes["p_success"].notna()]
    g = labelled.groupby(by)
    out = pd.DataFrame({
        "n_passes": g.size(),
        "completion_pct": g["completed"].mean().astype(float) * 100,
        "expected_pct": g["p_success"].mean() * 100,
        "under_pressure_pct": g["under_pressure"].mean() * 100,
        "median_length_m": g["length_m"].median(),
        "median_time_to_pressure_s": g["time_to_pressure_s"].median(),
        "aerial_pct": g["aerial"].mean().astype(float) * 100,
    })
    out["above_expected_pp"] = out["completion_pct"] - out["expected_pct"]
    if "p_success_kick" in labelled:
        kick = labelled.assign(gap=labelled["completed"].astype(float) - labelled["p_success_kick"],
                               blocked=labelled["launch_vx"].isna() & ~labelled["completed"].astype(bool))
        g_kick = kick.groupby(by)
        out["expected_kick_pct"] = g_kick["p_success_kick"].mean() * 100
        out["above_expected_kick_pp"] = g_kick["gap"].mean() * 100
        out["blocked_pct"] = g_kick["blocked"].mean() * 100
    else:
        out["expected_kick_pct"] = out["above_expected_kick_pp"] = out["blocked_pct"] = np.nan
    pressed = labelled[labelled["under_pressure"].astype(bool)].groupby(by)
    out["pressed_above_expected_pp"] = (pressed["completed"].mean().astype(float) - pressed["p_success"].mean()) * 100
    out = out[out["n_passes"] >= min_passes].round(1).reset_index()
    if players is not None and by == "player_id":
        out = players[["player_id", "team", "name", "position"]].merge(out, on="player_id")
    return out.sort_values("above_expected_pp", ascending=False, ignore_index=True)
