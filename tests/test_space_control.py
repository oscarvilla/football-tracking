"""Space control (stage 4) on tiny synthetic frames with known answers.

The physics engine itself is tested in tests/physics/ (copied from KineticPitch-JAX).
"""

import numpy as np
import pandas as pd
import pytest

from football_tracking import space_control
from football_tracking.physics.types import MAX_ROSTER_PER_TEAM

# Nine home players in their own half; away players stand on their mirror image (x -> -x).
HOME_XY = [(-40, -20), (-40, 0), (-40, 20), (-25, -25), (-25, -8), (-25, 8), (-25, 25), (-10, -10), (-10, 10)]


def _frame(home_xy, away_xy, home_v=(0.0, 0.0), frame_id=1, possession="home"):
    rows = [("home", f"H{i}", x, y, *home_v) for i, (x, y) in enumerate(home_xy)]
    rows += [("away", f"A{i}", x, y, 0.0, 0.0) for i, (x, y) in enumerate(away_xy)]
    positions = pd.DataFrame(rows, columns=["team", "player_id", "x", "y", "vx", "vy"]).assign(
        period_id=1, frame_id=frame_id)
    frames = pd.DataFrame({"match_id": ["T"], "period_id": [1], "frame_id": [frame_id], "time_s": [0.0],
                           "ball_alive": [True], "possession_phase": [possession], "ball_x": [0.0]})
    return positions, frames


def _shares(positions, frames, **kw):
    out = space_control.space_control_per_frame(positions, frames, pitch_length=105, pitch_width=68, **kw)
    return out.set_index(["team", "zone"])["control_share"]


def test_mirror_image_teams_split_the_pitch_evenly():
    """Away = home reflected in the halfway line, nobody moving. By symmetry:
    each team controls exactly half the pitch, both control the same share of
    their own defensive third, and a team's attacking share is 1 - its
    defensive share (its attacking third is the opponent's defensive third)."""
    away_xy = [(-x, y) for x, y in HOME_XY]
    s = _shares(*_frame(HOME_XY, away_xy))
    assert s[("home", "whole_pitch")] == pytest.approx(0.5, abs=1e-5)
    assert s[("away", "whole_pitch")] == pytest.approx(0.5, abs=1e-5)
    assert s[("home", "defensive")] == pytest.approx(s[("away", "defensive")], abs=1e-5)
    assert s[("home", "attacking")] == pytest.approx(1 - s[("home", "defensive")], abs=1e-5)
    assert s[("home", "middle")] == pytest.approx(0.5, abs=1e-5)
    assert s[("home", "defensive")] > 0.9  # deep in its own half, home owns its third


def test_running_forward_gains_space_ahead():
    """Same mirror setup, but home runs towards the away goal (+x) at 5 m/s.
    During the reaction time home drifts forward, so it gains space ahead."""
    away_xy = [(-x, y) for x, y in HOME_XY]
    still = _shares(*_frame(HOME_XY, away_xy))
    running = _shares(*_frame(HOME_XY, away_xy, home_v=(5.0, 0.0)))
    assert running[("home", "attacking")] > still[("home", "attacking")]
    assert running[("home", "whole_pitch")] > 0.5


def test_home_and_away_shares_add_up_to_one_in_every_zone():
    """Random players. Each patch of grass belongs to one team or the other, so
    shares of the same area add to 1. Home's defensive third IS away's
    attacking third."""
    rng = np.random.default_rng(0)
    home_xy = rng.uniform([-50, -30], [50, 30], size=(10, 2))
    away_xy = rng.uniform([-50, -30], [50, 30], size=(11, 2))
    s = _shares(*_frame(home_xy, away_xy))
    same_area = [("whole_pitch", "whole_pitch"), ("defensive", "attacking"),
                 ("middle", "middle"), ("attacking", "defensive")]
    for home_zone, away_zone in same_area:
        assert s[("home", home_zone)] + s[("away", away_zone)] == pytest.approx(1, abs=1e-5)


def test_sample_frames_takes_the_first_live_frame_of_each_second():
    """25 fps for 3 s; the ball is dead from 1.00 s to 1.48 s.
    Windows 0-1, 1-2, 2-3 s -> frames at 0.00, 1.52 (first live one) and 2.00 s."""
    t = np.round(np.arange(75) * 0.04, 2)
    frames = pd.DataFrame({"period_id": 1, "frame_id": np.arange(75), "time_s": t,
                           "ball_alive": ~((t >= 1.0) & (t < 1.5)), "possession_phase": "home"})
    picked = space_control.sample_frames(frames, every_s=1.0)
    assert picked["time_s"].tolist() == [0.0, 1.52, 2.0]


def test_player_batches_fill_home_then_away_slots():
    positions, frames = _frame(HOME_XY[:3], [(10, 0), (20, 0)])
    positions.loc[0, "vx"] = np.nan  # a first frame: no velocity yet
    batch, counts = space_control.player_batches(positions, frames)
    assert batch.pos.shape == (1, 2 * MAX_ROSTER_PER_TEAM, 2)
    assert batch.valid[0].nonzero()[0].tolist() == [0, 1, 2, MAX_ROSTER_PER_TEAM, MAX_ROSTER_PER_TEAM + 1]
    assert (batch.team_id[0, MAX_ROSTER_PER_TEAM:] == 1).all()
    assert batch.vel[0, 0, 0] == 0.0
    assert counts.loc[0].tolist() == [3, 2]
    ids = space_control.slot_player_ids(positions, frames)
    assert ids[0, batch.valid[0]].tolist() == ["H0", "H1", "H2", "A0", "A1"]
    assert (ids[0, ~batch.valid[0]] == None).all()  # noqa: E711 (elementwise on an object array)


def test_frames_with_a_short_team_are_skipped():
    """8 away players (< MIN_PLAYERS = 9): the frame gives no rows."""
    out = space_control.space_control_per_frame(*_frame(HOME_XY, [(-x, y) for x, y in HOME_XY[:8]]),
                                                pitch_length=105, pitch_width=68)
    assert out.empty


def test_summary_averages_per_team_phase_and_zone():
    away_xy = [(-x, y) for x, y in HOME_XY]
    p1, f1 = _frame(HOME_XY, away_xy, frame_id=1, possession="home")
    p2, f2 = _frame(HOME_XY, away_xy, home_v=(5.0, 0.0), frame_id=2, possession="away")
    f2["time_s"] = 1.0
    control = space_control.space_control_per_frame(pd.concat([p1, p2]), pd.concat([f1, f2]),
                                                    pitch_length=105, pitch_width=68)
    summary = space_control.space_control_summary(control).set_index(["team", "phase", "zone"])
    assert len(summary) == 2 * 2 * 4  # team x phase x zone, one frame each
    assert summary.loc[("home", "in_possession", "whole_pitch"), "control_pct"] == pytest.approx(50.0)
    assert (summary["n_frames"] == 1).all()
