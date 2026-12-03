"""Pass metrics (stage 4) on tiny synthetic frames with known answers."""

import numpy as np
import pandas as pd
import pytest

from football_tracking import passes


def _positions(frame_id, rows):
    """rows: (player_id, team, x, y); everyone standing still."""
    df = pd.DataFrame(rows, columns=["player_id", "team", "x", "y"])
    return df.assign(period_id=1, frame_id=frame_id, vx=0.0, vy=0.0)


def test_pressure_is_the_nearest_opponent_and_the_count_within_the_radius():
    """Passer H1 at the origin; opponents 2 m, 4 m and 14 m away; a teammate 1 m away."""
    pos = _positions(5, [("H1", "home", 0, 0), ("H2", "home", 1, 0),
                         ("A1", "away", 2, 0), ("A2", "away", 0, 4), ("A3", "away", 10, 10)])
    one = pd.DataFrame({"event_id": ["e"], "period_id": [1], "kick_frame_id": [5],
                        "player_id": ["H1"], "team": ["home"]})
    got = passes.pressure_on_passer(one, pos, radius_m=3.0).loc["e"]
    assert got["nearest_opponent_m"] == pytest.approx(2.0)
    assert got["opponents_within_radius"] == 1


def test_time_to_pressure_takes_the_opponents_running_into_account():
    """Ball at the origin. A1 stands 10 m away; A2 is 10 m away but running
    away at 4 m/s; teammate H2 is on the ball. A1's time is the hand-computed
    2.60 s (0.525 s reaction + 1.758 s to reach 8.35 m/s over 7.34 m
    + 2.66 m at top speed). A2 first drifts 2.1 m further off during the
    reaction, so A1 is the fastest opponent. The teammate doesn't count.
    Alone, A2 needs the same formula over 12.1 m."""
    pos = _positions(5, [("H2", "home", 0, 0), ("A1", "away", 10, 0), ("A2", "away", 0, 10)])
    pos.loc[pos["player_id"] == "A2", "vy"] = 4.0
    one = pd.DataFrame({"period_id": [1], "kick_frame_id": [5], "start_x": [0.0], "start_y": [0.0],
                        "team": ["home"]})
    tau_a = 8.35 / 4.75
    d_acc = 0.5 * 4.75 * tau_a**2

    def tti(d):
        return 0.525 + tau_a + (d - d_acc) / 8.35

    assert passes.time_to_pressure(one, pos)[0] == pytest.approx(tti(10.0), abs=1e-3)
    assert tti(10.0) == pytest.approx(2.60, abs=0.01)
    only_a2 = pos[pos["player_id"] != "A1"]
    assert passes.time_to_pressure(one, only_a2)[0] == pytest.approx(tti(10.0 + 4.0 * 0.525), abs=1e-3)
    # From the away side the "opponent" is H2, standing on the ball: reaction time only.
    assert passes.time_to_pressure(one.assign(team="away"), pos)[0] == pytest.approx(0.525, abs=1e-3)


def test_control_at_a_point_halfway_between_two_players_is_one_half_for_either_team():
    """One home player at x=-5, one away player at x=+5, nobody moving: the
    centre spot is a dead heat, so the passing team's control there is 0.5,
    whichever team passes."""
    pos = _positions(5, [("H1", "home", -5, 0), ("A1", "away", 5, 0)])
    two = pd.DataFrame({"period_id": [1, 1], "f": [5, 5], "x": [0.0, 0.0], "y": [0.0, 0.0],
                        "team": ["home", "away"]})
    control = passes.passing_team_control(two, pos, "f", "x", "y")
    assert control == pytest.approx([0.5, 0.5], abs=1e-6)
    # At H1's feet. H1 needs only the reaction time (0.525 s). A1 is 10 m away:
    # 0.525 s reaction + 1.758 s accelerating over 7.34 m (to 8.35 m/s)
    # + 2.66 m / 8.35 m/s = 2.60 s, i.e. 2.08 s later. A1's weight is
    # 1 / (1 + exp(2.08 / 0.45)) = 0.0098, H1's 0.5: home's control 0.981.
    tau_a = 8.35 / 4.75
    d_acc = 0.5 * 4.75 * tau_a**2
    lag = tau_a + (10 - d_acc) / 8.35
    expected = 0.5 / (0.5 + 1 / (1 + np.exp(lag / 0.45)))
    near_home = passes.passing_team_control(two.assign(x=-5.0), pos, "f", "x", "y")
    assert near_home == pytest.approx([expected, 1 - expected], abs=1e-4)
    assert expected == pytest.approx(0.981, abs=1e-3)


def test_build_passes_reads_start_and_end_from_the_ball_and_labels_outcomes():
    """Pass 1: kicked at frame 10 from (0,0), received at frame 35 at (20,0):
    20 m in 1 s. Pass 2 went OUT: kept, but not labelled."""
    frames = pd.DataFrame({"frame_id": [10, 35, 50, 60], "ball_x": [0.0, 20.0, 5.0, 40.0],
                           "ball_y": [0.0, 0.0, 0.0, 0.0], "ball_z": [0.1, 0.3, 0.1, 0.2]})
    pos = pd.concat([_positions(f, [("H1", "home", 0, 0), ("H2", "home", 20, 0), ("A1", "away", 30, 20)])
                     for f in (10, 50)], ignore_index=True)
    events = pd.DataFrame({
        "match_id": "T", "event_id": ["p1", "p2", "x"], "event_type": ["PASS", "PASS", "SHOT"],
        "period_id": 1, "team": "home", "player_id": "H1", "receiver_player_id": ["H2", None, None],
        "spadl_type": ["pass", "pass", "shot"], "result": ["COMPLETE", "OUT", None],
        "synced_frame_id": [10.0, 50.0, 55.0], "receive_frame_id": [35.0, 60.0, np.nan]})
    got = passes.build_passes(events, frames, pos).set_index("event_id")
    assert list(got.index) == ["p1", "p2"]  # the shot is not a pass
    assert got.loc["p1", "length_m"] == pytest.approx(20.0)
    assert got.loc["p1", "duration_s"] == pytest.approx(1.0)
    assert bool(got.loc["p1", "completed"]) is True
    assert pd.isna(got.loc["p2", "completed"])
    assert got.loc["p1", "nearest_opponent_m"] == pytest.approx(np.hypot(30, 20))
    assert not got.loc["p1", "under_pressure"]
    assert got.loc["p1", "peak_ball_z_m"] == pytest.approx(0.3)
    assert not got.loc["p1", "aerial"]


def test_pass_summary_compares_completion_with_the_model():
    """Two labelled passes: one completed with p=0.8, one failed with p=0.4.
    Completion 50%, expected 60%: 10 points below expected. The OUT pass is ignored.
    Under pressure only the first: 100% vs 80% expected, +20 points."""
    p = pd.DataFrame({"team": "home", "completed": pd.array([True, False, pd.NA], dtype="boolean"),
                      "p_success": [0.8, 0.4, 0.9], "under_pressure": [True, False, False],
                      "length_m": [10.0, 30.0, 50.0], "time_to_pressure_s": [0.9, 2.1, 1.0],
                      "aerial": pd.array([False, True, True], dtype="boolean")})
    row = passes.pass_summary(p).iloc[0]
    assert row["n_passes"] == 2
    assert row["completion_pct"] == pytest.approx(50.0)
    assert row["expected_pct"] == pytest.approx(60.0)
    assert row["above_expected_pp"] == pytest.approx(-10.0)
    assert row["under_pressure_pct"] == pytest.approx(50.0)
    assert row["pressed_above_expected_pp"] == pytest.approx(20.0)
    assert row["median_time_to_pressure_s"] == pytest.approx(1.5)
    assert row["aerial_pct"] == pytest.approx(50.0)


def test_calibration_is_platt_scaling_of_the_log_odds():
    """logit(0.5) = 0, so a dead heat maps to sigmoid(shift). The curve is
    monotonic, stays inside (0, 1) and keeps NaN as NaN."""
    shift, slope = 0.952, 2.346
    got = passes.calibrate([0.5, 0.0, 1.0, np.nan, 0.2, 0.8], slope, shift)
    assert got[0] == pytest.approx(1 / (1 + np.exp(-shift)))
    assert 0 < got[1] < got[4] < got[0] < got[5] < got[2] < 1
    assert np.isnan(got[3])
    # p = 0.8: logit = ln 4 = 1.386 -> sigmoid(2.346 * 1.386 + 0.952) = 0.983
    assert got[5] == pytest.approx(1 / (1 + np.exp(-(slope * np.log(4) + shift))))


def test_aerial_passes_get_the_flatter_lower_curve():
    """A dead heat (control 0.5, logit 0) maps to sigmoid(shift): 0.777 on the
    ground (shift 1.246), 0.607 in the air (0.433). At control 0.9 the curves
    are 0.997 and 0.968: the race matters less when the ball lands in a duel.
    Unknown height (NaN) gives NaN, not a guess."""
    got = passes.pass_probability([0.5, 0.5, 0.9, 0.9, 0.9], [0.0, 1.0, 0.0, 1.0, np.nan])
    assert got[0] == pytest.approx(1 / (1 + np.exp(-1.246)), abs=1e-6)
    assert got[1] == pytest.approx(1 / (1 + np.exp(-0.433)), abs=1e-6)
    assert got[2] == pytest.approx(1 / (1 + np.exp(-(2.728 * np.log(9) + 1.246))), abs=1e-6)
    assert got[3] == pytest.approx(1 / (1 + np.exp(-(1.572 * np.log(9) + 0.433))), abs=1e-6)
    assert got[1] < got[0] and got[3] < got[2]
    assert np.isnan(got[4])


def test_peak_ball_height_is_the_highest_point_between_kick_and_reception():
    """A chip from frame 10 to 14 peaks at 6 m; frames outside the pass don't count."""
    frames = pd.DataFrame({"frame_id": range(8, 17), "ball_z": [9.0, 0.1, 0.1, 3.0, 6.0, 3.0, 0.2, 0.1, 9.0]})
    p = pd.DataFrame({"kick_frame_id": [10.0, 9.0, 10.0], "receive_frame_id": [14.0, 10.0, np.nan]})
    got = passes.peak_ball_height(p, frames)
    assert got[0] == pytest.approx(6.0)
    assert got[1] == pytest.approx(0.1)
    assert np.isnan(got[2])


def _kicked_ball(v_in=(0.0, 0.0), v_out=(12.0, 5.0), vz=6.0, kick=100, n=130):
    """The ball moves at v_in until frame `kick`, then leaves at v_out with
    vertical speed vz under gravity (a lofted pass if vz > 0)."""
    f = np.arange(n)
    t = np.clip(f - kick, 0, None) / 25
    before = np.minimum(f - kick, 0) / 25
    return pd.DataFrame({"frame_id": f, "ball_x": v_in[0] * before + v_out[0] * t,
                         "ball_y": v_in[1] * before + v_out[1] * t,
                         "ball_z": np.maximum(vz * t - 9.81 * t ** 2 / 2, 0.0)})


def test_launch_velocity_finds_the_kick_and_measures_the_ball_leaving():
    """Kicked at frame 100 with (12, 5) m/s and 6 m/s upwards; the sync says
    frame 101. The kick is found at 100, the speed is 13 m/s, the elevation
    atan(6/13) = 24.8 degrees."""
    frames = _kicked_ball()
    p = pd.DataFrame({"kick_frame_id": [101.0], "receive_frame_id": [125.0]})
    got = passes.launch_velocity(p, frames).iloc[0]
    assert got["launch_frame_id"] == 100
    assert got[["launch_vx", "launch_vy", "launch_vz"]].tolist() == pytest.approx([12.0, 5.0, 6.0], abs=1e-6)
    assert got["launch_speed_ms"] == pytest.approx(13.0)
    assert got["launch_elevation_deg"] == pytest.approx(np.degrees(np.arctan2(6, 13)))


def test_launch_velocity_finds_a_one_touch_kick():
    """The ball arrives at 10 m/s and leaves at 15 m/s at a right angle: speed
    barely changes, direction does. Kick at frame 100, sync says 98."""
    frames = _kicked_ball(v_in=(-10.0, 0.0), v_out=(0.0, 15.0), vz=0.0)
    p = pd.DataFrame({"kick_frame_id": [98.0], "receive_frame_id": [140.0]})
    got = passes.launch_velocity(p, frames).iloc[0]
    assert got["launch_frame_id"] == 100
    assert got[["launch_vx", "launch_vy", "launch_vz"]].tolist() == pytest.approx([0.0, 15.0, 0.0], abs=1e-6)


def test_launch_velocity_needs_four_frames_before_the_touch():
    frames = _kicked_ball()
    p = pd.DataFrame({"kick_frame_id": [100.0, 100.0], "receive_frame_id": [104.0, 106.0]})
    got = passes.launch_velocity(p, frames)
    assert np.isnan(got.loc[0, "launch_vx"])          # frames 101-103: too few
    assert got.loc[1, "launch_vx"] == pytest.approx(12.0)  # frames 101-105
