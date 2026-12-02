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
from football_tracking.parse import load_match

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def parsed():
    return load_match(
        "FIXTURE", FIX / "sportec_meta.xml", FIX / "sportec_positional.xml", FIX / "sportec_events.xml"
    )


@pytest.fixture(scope="module")
def tables(parsed):
    frames, positions = transform.build_frames_and_positions(parsed.tracking, "FIXTURE")
    return frames, transform.add_kinematics(positions)


# ---- Stage 2: parse -------------------------------------------------------

def test_coordinates_are_metres_centred(parsed):
    dims = parsed.tracking.metadata.pitch_dimensions
    assert dims.x_dim.min == -dims.x_dim.max  # origin at the centre spot
    assert dims.unit.value == "m"


def test_orientation_is_static(parsed):
    assert parsed.tracking.metadata.orientation == Orientation.STATIC_HOME_AWAY
    assert parsed.events.metadata.orientation == Orientation.STATIC_HOME_AWAY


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


# ---- Stage 4: metrics -----------------------------------------------------

def test_team_shape_on_a_known_formation():
    """Home back four on a line 20 m from own goal (x = -52.5 + 20)."""
    ys = [-20, -7, 7, 20, -15, -5, 5, 15, -10, 10]
    xs = [-32.5] * 4 + [-12.5] * 4 + [7.5] * 2  # 4-4-2, depths 20 / 40 / 60 m
    positions = pd.DataFrame({
        "period_id": 1, "frame_id": 1, "team": "home",
        "player_id": [f"P{i}" for i in range(10)], "x": xs, "y": ys,
    })
    frames = pd.DataFrame({"period_id": [1], "frame_id": [1], "ball_alive": [True], "possession": ["away"]})
    players = pd.DataFrame({"player_id": positions["player_id"], "position": "X"})

    shape = metrics.team_shape_per_frame(positions, frames, players, x_min=-52.5, x_max=52.5)
    row = shape.iloc[0]
    assert row["line_height"] == pytest.approx(20)
    assert row["length"] == pytest.approx(40)
    assert row["phase"] == "out_of_possession"
