"""Pass metrics (stage 4) on tiny synthetic frames with known answers."""

import numpy as np
import pandas as pd
import pytest

from football_tracking import passes
from football_tracking.physics.ball import ball_path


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


def test_nearby_opponents_are_counted_ahead_of_and_behind_the_passer():
    """Passer H1 at the origin. Within 5 m: A1 3 m ahead (towards x > 0, the
    goal home attacks), A2 4 m behind, A3 at (2, 4), 4.5 m away and ahead;
    A4 is 6 m away. Home passing: 3 nearby, 2 ahead, 1 behind. The same
    scene with an away passer (who attacks x < 0): 1 ahead, 2 behind."""
    opponents = [("A1", 3, 0), ("A2", -4, 0), ("A3", 2, 4), ("A4", 6, 0)]
    home = _positions(5, [("H1", "home", 0, 0)] + [(p, "away", x, y) for p, x, y in opponents])
    away = _positions(5, [("H1", "away", 0, 0)] + [(p, "home", x, y) for p, x, y in opponents])
    for pos, team, want in ((home, "home", [3, 2, 1]), (away, "away", [3, 1, 2])):
        one = pd.DataFrame({"event_id": ["e"], "period_id": [1], "kick_frame_id": [5], "player_id": ["H1"], "team": [team]})
        got = passes.pressure_on_passer(one, pos).loc["e"]
        assert got[["opponents_nearby", "opponents_nearby_ahead", "opponents_nearby_behind"]].tolist() == want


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
    assert passes.fastest_opponent(one, pos)["presser_id"].iloc[0] == "A1"
    assert tti(10.0) == pytest.approx(2.60, abs=0.01)
    only_a2 = pos[pos["player_id"] != "A1"]
    assert passes.time_to_pressure(one, only_a2)[0] == pytest.approx(tti(10.0 + 4.0 * 0.525), abs=1e-3)
    # From the away side the "opponent" is H2, standing on the ball: reaction time only.
    assert passes.time_to_pressure(one.assign(team="away"), pos)[0] == pytest.approx(0.525, abs=1e-3)
    assert passes.fastest_opponent(one.assign(team="away"), pos)["presser_id"].iloc[0] == "H2"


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
    got = passes.build_passes(events, frames, pos, 105.0, 68.0).set_index("event_id")
    assert list(got.index) == ["p1", "p2"]  # the shot is not a pass
    assert got.loc["p1", "length_m"] == pytest.approx(20.0)
    assert got.loc["p1", "duration_s"] == pytest.approx(1.0)
    assert bool(got.loc["p1", "completed"]) is True
    assert pd.isna(got.loc["p2", "completed"])
    assert got.loc["p1", "nearest_opponent_m"] == pytest.approx(np.hypot(30, 20))
    assert not got.loc["p1", "under_pressure"]
    assert got.loc["p1", "peak_ball_z_m"] == pytest.approx(0.3)
    assert not got.loc["p1", "aerial"]
    assert got[["p_teammate_first", "p_nobody"]].isna().all().all()  # 4 frames: no launch velocity, no path


def test_pass_summary_compares_completion_with_the_model():
    """Two labelled passes: one completed with p=0.8, one failed with p=0.4.
    Completion 50%, expected 60%: 10 points below expected. The OUT pass is ignored.
    Under pressure only the first: 100% vs 80% expected, +20 points."""
    p = pd.DataFrame({"team": "home", "completed": pd.array([True, False, pd.NA], dtype="boolean"),
                      "p_success": [0.8, 0.4, 0.9], "under_pressure": [True, False, False],
                      "length_m": [10.0, 30.0, 50.0], "time_to_pressure_s": [0.9, 2.1, 1.0],
                      "aerial": pd.array([False, True, True], dtype="boolean"),
                      "p_success_kick": [0.6, 0.2, 0.9], "launch_vx": [10.0, 12.0, 8.0]})
    row = passes.pass_summary(p).iloc[0]
    assert row["n_passes"] == 2
    assert row["completion_pct"] == pytest.approx(50.0)
    assert row["expected_pct"] == pytest.approx(60.0)
    assert row["above_expected_pp"] == pytest.approx(-10.0)
    assert row["under_pressure_pct"] == pytest.approx(50.0)
    assert row["pressed_above_expected_pp"] == pytest.approx(20.0)
    assert row["median_time_to_pressure_s"] == pytest.approx(1.5)
    assert row["aerial_pct"] == pytest.approx(50.0)
    # judged at the kick: expected mean(0.6, 0.2) = 40%, so 10 points above
    assert row["expected_kick_pct"] == pytest.approx(40.0)
    assert row["above_expected_kick_pp"] == pytest.approx(10.0)
    assert row["blocked_pct"] == pytest.approx(0.0)
    # outputs written before p_success_kick existed: NaN, not an error
    old = passes.pass_summary(p.drop(columns="p_success_kick")).iloc[0]
    assert np.isnan(old["expected_kick_pct"]) and np.isnan(old["above_expected_kick_pp"])


def test_passes_blocked_at_the_foot_are_counted_and_left_out_of_the_kick_judgement():
    """Four labelled passes. One was cut out within 0.16 s (no launch velocity,
    no p_success_kick): blocked, 25% of passes. The at-kick gap is over the
    other three: mean(1 - 0.9, 0 - 0.5, 1 - 0.8) = -6.7 points, while
    completion over all four is 50%. A pass touched at once by a teammate
    (completed) is not a block."""
    p = pd.DataFrame({"team": "home", "completed": pd.array([True, False, False, True], dtype="boolean"),
                      "p_success": [0.9, 0.2, 0.5, 0.8], "under_pressure": False, "length_m": 10.0,
                      "time_to_pressure_s": 1.5, "aerial": pd.array([False] * 4, dtype="boolean"),
                      "p_success_kick": [0.9, np.nan, 0.5, 0.8], "launch_vx": [9.0, np.nan, 7.0, 8.0]})
    row = passes.pass_summary(p).iloc[0]
    assert row["completion_pct"] == pytest.approx(50.0)
    assert row["blocked_pct"] == pytest.approx(25.0)
    assert row["expected_kick_pct"] == pytest.approx(73.3, abs=0.05)
    assert row["above_expected_kick_pp"] == pytest.approx(-6.7, abs=0.05)
    p.loc[1, "completed"] = True  # the quick touch was a teammate's: a one-two, not a block
    assert passes.pass_summary(p).iloc[0]["blocked_pct"] == pytest.approx(0.0)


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


def test_the_path_starts_on_the_launch_line_at_the_middle_of_its_window():
    """Lofted: (12, 5) m/s and 6 m/s up, kicked at frame 100. The window is
    frames 101-106, mean time 3.5 frames = 0.14 s: x = 12 x 0.14 = 1.68,
    y = 0.70, height 6 x 0.14 - 9.81 x 0.14^2 / 2 = 0.744, rising at
    6 - 9.81 x 0.14 = 4.627 m/s. Along the ground: height and vertical speed 0.
    A touch at frame 106 shortens the window to 101-105: t0 = 0.12 s."""
    p = pd.DataFrame({"kick_frame_id": [100.0], "receive_frame_id": [125.0]})
    lofted = _kicked_ball()
    got = passes.path_start(p.join(passes.launch_velocity(p, lofted)), lofted).iloc[0]
    assert got[["t0_s", "x", "y", "z", "vx", "vy", "vz"]].tolist() == pytest.approx(
        [0.14, 1.68, 0.70, 0.7439, 12.0, 5.0, 4.6266], abs=1e-4)
    ground = _kicked_ball(vz=0.0)
    short = pd.DataFrame({"kick_frame_id": [100.0], "receive_frame_id": [106.0]})
    got = passes.path_start(short.join(passes.launch_velocity(short, ground)), ground).iloc[0]
    assert got[["t0_s", "x", "z", "vz"]].tolist() == pytest.approx([0.12, 1.44, 0.0, 0.0], abs=1e-6)


def _rolling_ball(speed, kick=100, n=260):
    """Still at the origin until frame `kick`, then a ground pass along +x
    slowing as physics/ball.py says."""
    xy, _ = ball_path([0.0, 0.0], 0.0, [speed, 0.0], 0.0, n - kick)
    x = np.concatenate([np.zeros(kick), np.asarray(xy)[:, 0]])
    return pd.DataFrame({"frame_id": np.arange(n), "ball_x": x, "ball_y": 0.0, "ball_z": 0.0})


def _struck(frames, team, passer):
    p = pd.DataFrame({"period_id": [1], "team": [team], "player_id": [passer],
                      "kick_frame_id": [100.0], "receive_frame_id": [np.nan]})
    return p.join(passes.launch_velocity(p, frames))


PROBS = ["p_teammate_first", "p_opponent_first", "p_nobody"]


def test_first_touch_at_kick_a_teammate_and_an_opponent_in_mirror_image_split_the_ball():
    """A 12 m/s ground pass along y = 0. A teammate stands 4 m to one side of
    the line 15 m on, an opponent on his mirror image, the passer behind the
    ball. By symmetry they are first with the same chance, and the three
    probabilities add up to 1."""
    frames = _rolling_ball(12.0)
    pos = _positions(100, [("H1", "home", -1, 0), ("H2", "home", 15, 4), ("A1", "away", 15, -4)])
    got = passes.first_touch_at_kick(_struck(frames, "home", "H1"), frames, pos, 52.5, 34.0).iloc[0]
    assert got["p_teammate_first"] == pytest.approx(got["p_opponent_first"], abs=1e-5)
    assert got["p_teammate_first"] > 0.4
    assert sum(got[PROBS]) == pytest.approx(1.0, abs=1e-5)
    assert got["likely_receiver_id"] == "H2"


def test_first_touch_at_kick_leaves_out_the_passer_and_reads_both_teams_alike():
    """A slow 5 m/s ground pass stops about 5.5 m on. The passer, 1 m behind
    the ball, would reach it first, but may not take his own pass: H2, 12 m to
    the side, is the likely receiver. H0 (far away) sorts before the passer,
    so a wrong slot would exclude the wrong man. The only opponent cannot
    get there within the 5 s. Swap home and away: the same answer."""
    frames = _rolling_ball(5.0)
    home = _positions(100, [("H0", "home", -40, -30), ("H1", "home", -1, 0), ("H2", "home", 5, 12),
                            ("A1", "away", 30, -25)])
    away = _positions(100, [("A0", "away", -40, -30), ("A1", "away", -1, 0), ("A2", "away", 5, 12),
                            ("H1", "home", 30, -25)])
    got = passes.first_touch_at_kick(_struck(frames, "home", "H1"), frames, home, 52.5, 34.0).iloc[0]
    flip = passes.first_touch_at_kick(_struck(frames, "away", "A1"), frames, away, 52.5, 34.0).iloc[0]
    assert got["likely_receiver_id"] == "H2" and flip["likely_receiver_id"] == "A2"
    assert got["p_teammate_first"] > 0.95
    assert got["p_likely_receiver"] == pytest.approx(got["p_teammate_first"], abs=1e-6)
    assert got[PROBS].tolist() == pytest.approx(flip[PROBS].tolist(), abs=1e-6)


def test_the_pass_probability_at_the_kick_uses_the_teammates_share_and_the_predicted_height():
    """Teammate 0.6, opponent 0.2 (nobody 0.2): q = 0.6 / 0.8 = 0.75, logit 3.
    Ground (peak 0.3 m): sigmoid(1.182 ln 3 + 1.272) = 0.929. Lofted (peak
    6 m): sigmoid(0.685 ln 3 + 0.160) = 0.713. Nobody can reach it (0 and 0)
    or the height is unknown: NaN."""
    got = passes.pass_probability_at_kick([0.6, 0.6, 0.0, 0.6], [0.2, 0.2, 0.0, 0.2], [0.3, 6.0, 0.0, np.nan])
    assert got[0] == pytest.approx(1 / (1 + np.exp(-(1.182 * np.log(3) + 1.272))), abs=1e-9)
    assert got[1] == pytest.approx(1 / (1 + np.exp(-(0.685 * np.log(3) + 0.160))), abs=1e-9)
    assert got[0] == pytest.approx(0.929, abs=1e-3) and got[1] == pytest.approx(0.713, abs=1e-3)
    assert np.isnan(got[2]) and np.isnan(got[3])


def test_the_predicted_path_peaks_where_the_launch_says():
    """Kicked with 6 m/s upwards: the ball peaks at 6^2 / (2 x 9.81) = 1.83 m,
    below 2 m, so a pass on the ground curve. The path is sampled every
    0.04 s, the nearest sample 1 cm off the apex in time: within 1 mm."""
    frames = _kicked_ball(n=200)
    pos = _positions(100, [("H1", "home", 0, 0), ("H2", "home", 20, 8), ("A1", "away", -20, -20)])
    p = pd.DataFrame({"period_id": [1], "team": ["home"], "player_id": ["H1"],
                      "kick_frame_id": [100.0], "receive_frame_id": [np.nan]})
    got = passes.first_touch_at_kick(p.join(passes.launch_velocity(p, frames)), frames, pos, 52.5, 34.0).iloc[0]
    assert 6.0 ** 2 / (2 * 9.81) == pytest.approx(1.835, abs=1e-3)
    assert got["predicted_peak_z_m"] == pytest.approx(6.0 ** 2 / (2 * 9.81), abs=1e-3)
    assert got["likely_receiver_id"] == "H2"


def test_pass_direction_and_third_are_seen_from_the_passing_team():
    """Home attacks +x, away attacks -x. A ball still at the kick has no direction.
    Thirds of a 105 m pitch: the lines at x = -17.5 and +17.5."""
    got = passes.pass_direction(["home", "home", "home", "away", "home", "away"],
                                [10, 0, -10, 10, 0, -5], [0, 10, 1, 0, 0, 5])
    assert list(got[:4]) == ["forward", "sideways", "backward", "backward"]
    assert pd.isna(got[4])
    assert got[5] == "forward"  # exactly 45 degrees from the goal direction: forward
    third = passes.pitch_third(["home", "home", "away", "away"], [-30, 0, -30, 17.5], 105.0)
    assert list(third) == ["defensive", "middle", "attacking", "defensive"]


def test_opponents_reaching_the_path_before_the_receiver():
    """A 19 m/s ground pass along y = 0 to H2, 30 m away. A1 stands on the
    line at 25 m: he gets there first. A2 is 4 m off the line 3 m from the
    passer: the ball is past before he can move. A3 is 10 m behind the
    passer. A4 is beyond the receiver at 45 m: he could reach the ball, but
    only after H2 has met it. One opponent in the lane."""
    frames = _rolling_ball(19.0)
    pos = _positions(100, [("H1", "home", -1, 0), ("H2", "home", 30, 0), ("A1", "away", 25, 0.5),
                           ("A2", "away", 3, 4), ("A3", "away", -10, 0), ("A4", "away", 45, 0)])
    got = passes.first_touch_at_kick(_struck(frames, "home", "H1"), frames, pos, 52.5, 34.0).iloc[0]
    assert got["likely_receiver_id"] == "H2"
    assert got["opponents_reaching_path"] == 1
    without_a1 = pos[pos["player_id"] != "A1"]
    assert passes.first_touch_at_kick(_struck(frames, "home", "H1"), frames, without_a1,
                                      52.5, 34.0).iloc[0]["opponents_reaching_path"] == 0
