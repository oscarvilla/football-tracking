"""Tests = the facts this pipeline relies on, written down so they're checked.

Run:  uv run pytest -v

Fixtures are small DFL-format files shipped with kloppy (same format as IDSSE),
so these tests run offline in a second.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from kloppy.domain import Orientation

from football_tracking import metrics, transform
from football_tracking.parse import READERS, load_match

FIX = Path(__file__).parent / "fixtures"


def _load(reader: str, sample_rate: float | None = None):
    return load_match(
        "FIXTURE", FIX / "sportec_meta.xml", FIX / "sportec_positional.xml", FIX / "sportec_events.xml",
        sample_rate=sample_rate, reader=reader,
    )


@pytest.fixture(scope="module", params=READERS)
def parsed(request):
    """Every test using this runs once per reader: both must satisfy the same facts."""
    return _load(request.param)


@pytest.fixture(scope="module")
def tables(parsed):
    frames, positions = transform.build_frames_and_positions(parsed.tracking, parsed.meta, "FIXTURE")
    return frames, transform.add_kinematics(positions)


# ---- Stage 2: parse -------------------------------------------------------

def test_coordinates_are_metres_centred(parsed):
    half = parsed.meta.pitch_length / 2
    xs = parsed.tracking.filter(regex=r"^DFL-OBJ-.*_x$").stack()
    assert 90 <= parsed.meta.pitch_length <= 120  # metres, not 0-1 or 0-100 units
    assert xs.min() < 0 < xs.max()  # origin at the centre spot
    assert xs.abs().max() <= half + 5  # nobody far outside the pitch


def test_orientation_is_static(parsed, tables):
    """Home stands left of away (home attacks +x), measured on frames where
    both teams have someone on the pitch. (The tiny fixture only has such
    frames in period 1; both halves of J03WPY were checked, see PIPELINE.md.)"""
    _, positions = tables
    per_frame = positions.groupby(["period_id", "frame_id", "team"])["x"].mean().unstack().dropna()
    mean_x = per_frame.groupby("period_id").mean()
    assert len(mean_x) >= 1
    assert (mean_x["home"] < mean_x["away"]).all()
    assert parsed.events.metadata.orientation == Orientation.STATIC_HOME_AWAY


@pytest.mark.parametrize("sample_rate", [None, 0.2])
def test_stream_reader_matches_kloppy(sample_rate):
    """The streaming reader must give exactly kloppy's tables (to float precision).
    The fixture rotates period 2 (home starts on the left); J03WPY rotates
    period 1, which was checked once on the full match (docs/PIPELINE.md)."""
    out = {}
    for reader in READERS:
        p = _load(reader, sample_rate)
        out[reader] = transform.build_frames_and_positions(p.tracking, p.meta, "FIXTURE")
        assert (p.meta.pitch_length, p.meta.pitch_width, p.meta.frame_rate) == (
            out.get("meta", (p.meta.pitch_length, p.meta.pitch_width, p.meta.frame_rate)))
        out["meta"] = (p.meta.pitch_length, p.meta.pitch_width, p.meta.frame_rate)
    for i, name in enumerate(("frames", "positions")):
        pd.testing.assert_frame_equal(out["stream"][i], out["kloppy"][i], check_exact=False, rtol=0, atol=1e-9)


def test_dfl_positions_fill_codes_kloppy_misses(tmp_path):
    """DMZ (J. Geis) and HL are unknown to kloppy; LV is known and must stay kloppy's."""
    from types import SimpleNamespace
    from kloppy.domain import PositionType

    from football_tracking.parse import _dfl_positions

    meta = tmp_path / "meta.xml"
    meta.write_text(
        '<Root><Player PersonId="A" PlayingPosition="DMZ"/><Player PersonId="B" PlayingPosition="HL"/>'
        '<Player PersonId="C" PlayingPosition="LV"/><Player PersonId="D" PlayingPosition="XYZ"/></Root>'
    )
    unknown = PositionType.Unknown
    team = SimpleNamespace(players=[
        SimpleNamespace(player_id="A", starting_position=unknown),
        SimpleNamespace(player_id="B", starting_position=unknown),
        SimpleNamespace(player_id="C", starting_position=PositionType.LeftBack),
        SimpleNamespace(player_id="D", starting_position=unknown),
    ])
    names, codes = _dfl_positions(meta, [team])
    assert names == {"A": "CenterDefensiveMidfield", "B": "LeftCentralMidfield",
                     "C": "LeftBack", "D": "Unknown"}  # an unseen code stays Unknown, visibly
    assert codes["A"] == "DMZ"


def test_every_player_with_a_dfl_code_has_a_known_position(parsed):
    """Bench players without a PlayingPosition stay Unknown (nothing to map);
    everyone with a code must get a real position."""
    players = transform.build_players(parsed.meta, "FIXTURE")
    coded = players[players["provider_position"].notna()]
    assert len(coded) > 0
    assert (coded["position"] != "Unknown").all()


# ---- Stage 3: transform ---------------------------------------------------

def test_long_table_has_one_row_per_player_per_frame(tables):
    _, positions = tables
    assert not positions.duplicated(["player_id", "period_id", "frame_id"]).any()


def test_our_speed_matches_provider_speed_in_kmh(tables):
    """DFL's 'S' field is km/h; ours is m/s. They must agree (x 3.6)."""
    _, p = tables
    p = p.dropna(subset=["speed"])
    assert p["speed"].corr(p["provider_speed"]) > 0.9
    assert (p["provider_speed"] / p["speed"]).median() == pytest.approx(3.6, rel=0.1)


def _synthetic_run(speed_ms: float, seconds: float, fps: int = 25) -> pd.DataFrame:
    t = np.arange(0, seconds, 1 / fps)
    return pd.DataFrame({
        "player_id": "P1", "period_id": 1, "frame_id": np.arange(len(t)),
        "time_s": t, "team": "home", "x": speed_ms * t, "y": np.zeros_like(t),
    })


def test_kinematics_recovers_constant_speed():
    out = transform.add_kinematics(_synthetic_run(speed_ms=5.0, seconds=4))
    assert out["speed"].median() == pytest.approx(5.0, abs=0.05)


@pytest.mark.parametrize(
    "dt, frames",
    [
        (0.2, 2),                   # 5 fps: 0.3 / 0.2 is 1.4999... in floats; used to give 1 (= no smoothing)
        (0.04, 8),                  # 25 fps: exactly 7.5 -> half rounds up
        (0.04000000000000092, 8),   # 25 fps with float noise in the median dt: must not flip to 7
        (0.03999999999999915, 8),
        (0.1, 3),                   # 10 fps
    ],
)
def test_smoothing_window_is_stable_across_frame_rates(dt, frames):
    assert transform.smoothing_window(0.3, dt) == frames


def test_smoothing_is_applied_at_5fps():
    """At 5 fps, smoothing_s=0.3 must actually smooth (it used to be a no-op)."""
    run = _synthetic_run(speed_ms=5.0, seconds=20, fps=5)
    run["x"] += np.where(np.arange(len(run)) % 2 == 0, 0.05, -0.05)  # +-5 cm jitter
    # interior only: the first frame of a series sees a half-empty window (min_periods=1)
    raw = transform.add_kinematics(run, smoothing_s=0)["speed"].iloc[5:-5]
    smooth = transform.add_kinematics(run, smoothing_s=0.3)["speed"].iloc[5:-5]
    assert smooth.std() < raw.std() / 5
    assert smooth.median() == pytest.approx(5.0, abs=0.05)


def test_kinematics_does_not_invent_sprint_across_gap():
    """A player missing for 10 s then reappearing 30 m away is NOT a 30 m sprint."""
    run = _synthetic_run(speed_ms=2.0, seconds=4)
    later = run.copy()
    later["time_s"] += 14
    later["frame_id"] += 1000
    later["x"] += 30
    out = transform.add_kinematics(pd.concat([run, later], ignore_index=True))
    assert out["speed"].max() < 3.0


def _frames_from_spells(spells: list[tuple[str, float]], fps: int, period_id: int = 1) -> pd.DataFrame:
    """Frames whose raw possession flag follows (team, seconds) spells."""
    labels = [team for team, secs in spells for _ in range(round(secs * fps))]
    n = len(labels)
    return pd.DataFrame({
        "period_id": period_id, "frame_id": np.arange(n), "time_s": np.arange(n) / fps,
        "possession": pd.array(labels, dtype="str"),
    })


@pytest.mark.parametrize("fps", [5, 25])
def test_possession_phase_ignores_short_flips(fps):
    """Home has it, a 0.6 s blip to away (duel), home again, then away wins it
    for real (1.4 s), a 0.4 s home blip, and away keeps it.
    Known answer with a 1 s minimum: home until t = 5.6 s, away after."""
    spells = [("home", 3.0), ("away", 0.6), ("home", 2.0), ("away", 1.4), ("home", 0.4), ("away", 3.0)]
    frames = _frames_from_spells(spells, fps)
    out = transform.add_possession_phase(frames, min_spell_s=1.0)

    expected = np.where(out["time_s"] < 5.6 - 1e-9, "home", "away")
    assert (out["possession_phase"] == expected).all()
    assert (out["possession"] == frames["possession"]).all()  # raw flag untouched
    assert out.loc[out["time_s"].sub(5.6).abs() < 1e-9, "time_since_switch_s"].item() == pytest.approx(0)
    assert out["time_since_switch_s"].iloc[-1] == pytest.approx(out["time_s"].iloc[-1] - 5.6)


def test_possession_phase_starts_fresh_each_period_and_skips_opening_blip():
    first = _frames_from_spells([("home", 5.0)], fps=5, period_id=1)
    second = _frames_from_spells([("home", 0.4), ("away", 5.0)], fps=5, period_id=2)
    out = transform.add_possession_phase(pd.concat([first, second], ignore_index=True), min_spell_s=1.0)

    p2 = out[out["period_id"] == 2]
    assert (p2["possession_phase"] == "away").all()  # 0.4 s opening touch can't set the phase
    assert p2["time_since_switch_s"].iloc[0] == 0  # clock restarts at the period start


# ---- Stage 4: metrics -----------------------------------------------------

def test_top_speed_is_the_peak_over_one_second():
    """25 fps, one player: 10 s at 5 m/s, a 2 s sprint at 8 m/s, a 0.4 s burst
    at 9.5 m/s, and a one-frame spike at 11 m/s (below the 12.5 m/s glitch
    cut-off). Known answer: 8 m/s. Only the sprint lasts a full second; the
    burst averages (0.4*9.5 + 0.6*5) / 1 = 6.8 m/s over its best second."""
    speeds = np.r_[np.full(250, 5.0), np.full(50, 8.0), np.full(50, 5.0),
                   np.full(10, 9.5), np.full(50, 5.0), [11.0], np.full(50, 5.0)]
    n = len(speeds)
    positions = pd.DataFrame({
        "player_id": "P1", "period_id": 1, "frame_id": np.arange(n), "time_s": np.arange(n) / 25,
        "speed": speeds, "dt": 0.04,
    })
    players = pd.DataFrame({"player_id": ["P1"], "team": ["home"], "name": ["P"], "position": ["X"]})

    row = metrics.physical_summary(positions, players).iloc[0]
    assert row["top_speed_kmh"] == pytest.approx(8.0 * 3.6)


def test_top_speed_window_does_not_cross_a_gap():
    """0.6 s at 9 m/s, a data gap (speed NaN), 0.6 s at 9 m/s. Known answer:
    the best full second that avoids the gap is 0.6 s at 9 + 0.4 s at 5 =
    7.4 m/s. A window allowed to straddle the gap would report 9.0."""
    speeds = np.r_[np.full(100, 5.0), np.full(15, 9.0), [np.nan], np.full(15, 9.0), np.full(100, 5.0)]
    n = len(speeds)
    positions = pd.DataFrame({
        "player_id": "P1", "period_id": 1, "frame_id": np.arange(n), "time_s": np.arange(n) / 25,
        "speed": speeds, "dt": 0.04,
    })
    assert metrics.peak_speed(positions).item() == pytest.approx(7.4)


def test_team_shape_on_a_known_formation():
    """Home back four on a line 20 m from own goal (x = -52.5 + 20)."""
    ys = [-20, -7, 7, 20, -15, -5, 5, 15, -10, 10]
    xs = [-32.5] * 4 + [-12.5] * 4 + [7.5] * 2  # 4-4-2, depths 20 / 40 / 60 m
    positions = pd.DataFrame({
        "period_id": 1, "frame_id": 1, "team": "home",
        "player_id": [f"P{i}" for i in range(10)], "x": xs, "y": ys,
    })
    frames = pd.DataFrame({"period_id": [1], "frame_id": [1], "ball_alive": [True],
                           "possession_phase": ["away"], "ball_x": [0.0]})
    players = pd.DataFrame({"player_id": positions["player_id"], "position": "X"})

    shape = metrics.team_shape_per_frame(positions, frames, players, x_min=-52.5, x_max=52.5)
    row = shape.iloc[0]
    assert row["line_height"] == pytest.approx(20)
    assert row["length"] == pytest.approx(40)
    assert row["phase"] == "out_of_possession"


def test_team_shape_by_ball_third_on_a_known_example():
    """Two frames, both teams in a flat line. Frame 1: ball at x = -40, i.e.
    12.5 m from home's goal (home defensive third) and 92.5 m from away's goal
    (away attacking third). Frame 2: ball on the centre spot (middle for both).
    Home has the ball in frame 1, away in frame 2."""
    ys = np.linspace(-25, 25, 10)
    home = pd.DataFrame({"team": "home", "player_id": [f"H{i}" for i in range(10)], "x": -30.0, "y": ys})
    away = pd.DataFrame({"team": "away", "player_id": [f"A{i}" for i in range(10)], "x": 20.0, "y": ys})
    one_frame = pd.concat([home, away], ignore_index=True)
    positions = pd.concat([one_frame.assign(period_id=1, frame_id=f) for f in (1, 2)], ignore_index=True)
    frames = pd.DataFrame({
        "period_id": [1, 1], "frame_id": [1, 2], "ball_alive": [True, True],
        "possession_phase": ["home", "away"], "ball_x": [-40.0, 0.0],
    })
    players = pd.DataFrame({"player_id": positions["player_id"].unique(), "position": "X"})

    shape = metrics.team_shape_per_frame(positions, frames, players, x_min=-52.5, x_max=52.5)
    got = shape.set_index(["frame_id", "team"])
    assert got.loc[(1, "home"), "ball_third"] == "defensive"
    assert got.loc[(1, "away"), "ball_third"] == "attacking"
    assert (got.loc[2, "ball_third"] == "middle").all()
    assert got.loc[(1, "home"), "phase"] == "in_possession"
    assert got.loc[(1, "home"), "line_height"] == pytest.approx(22.5)   # -30 is 22.5 m from -52.5
    assert got.loc[(1, "away"), "line_height"] == pytest.approx(32.5)   # 20 is 32.5 m from +52.5

    by_third = metrics.team_shape_summary(shape, by=("team", "phase", "ball_third"))
    assert len(by_third) == 4  # each team: one frame in, one out, in different thirds
    assert (by_third.groupby(["team", "phase"])["share_pct"].sum() == 100).all()
