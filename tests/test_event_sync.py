"""Event-tracking sync (ELASTIC) on a tiny synthetic clip with known answers."""

import numpy as np
import pandas as pd
import pytest

from football_tracking import event_sync

T0 = pd.Timestamp("2024-01-01 15:00:00")
FPS = 25
F0 = 10000  # first frame id of the half, as in DFL files


def _clip():
    """8 s of one live episode. home_1 stands at x=-10, home_2 at x=+10 (centre
    origin), two away players stand far off. The ball rests at home_1's feet,
    is kicked at frame F0+50 (2 s) at 10 m/s, arrives at home_2 at F0+100 (4 s),
    rests, is kicked back at F0+125 (5 s) and arrives at home_1 at F0+175 (7 s)."""
    n = 8 * FPS
    f = np.arange(n)
    ball_x = np.select(
        [f < 50, f < 100, f < 125, f < 175],
        [-9.7, -9.7 + 0.4 * (f - 50), 9.7, 9.7 - 0.4 * (f - 125)],
        default=-9.7,
    )
    frames = pd.DataFrame({"period_id": 1, "frame_id": F0 + f, "time_s": f / FPS, "ball_alive": True,
                           "ball_x": ball_x, "ball_y": 0.0, "ball_z": 0.0})
    xy = {"P1": ("home", 1, -10.0, 0.0), "P2": ("home", 2, 10.0, 0.0),
          "Q1": ("away", 1, 30.0, -20.0), "Q2": ("away", 2, 30.0, 20.0)}
    positions = pd.concat([
        pd.DataFrame({"period_id": 1, "frame_id": F0 + f, "player_id": pid, "x": x, "y": y})
        for pid, (_, _, x, y) in xy.items()], ignore_index=True)
    players = pd.DataFrame([(pid, team, no) for pid, (team, no, _, _) in xy.items()],
                           columns=["player_id", "team", "jersey_no"])
    return frames, positions, players


def test_object_ids_are_team_and_shirt_number():
    _, _, players = _clip()
    assert event_sync.object_ids(players).to_dict() == {"P1": "home_1", "P2": "home_2", "Q1": "away_1", "Q2": "away_2"}


def test_wide_tracking_moves_the_origin_to_the_corner():
    frames, positions, players = _clip()
    wide = event_sync.wide_tracking(frames, positions, players, 105.0, 68.0)
    first = wide.iloc[0]
    assert first["home_1_x"] == pytest.approx(42.5)   # -10 + 52.5
    assert first["home_1_y"] == pytest.approx(34.0)   #   0 + 34
    assert first["ball_state"] == "alive"
    assert len(wide) == len(frames)


def test_two_passes_land_on_their_kick_and_reception_frames():
    """The logged times are 0.7 s late and 0.5 s early. ELASTIC must still find
    the kicks (F0+50, F0+125), within 2 frames.

    Receptions come from the NEXT event: a `control` is inserted only between
    two actions of different players. So pass 1 is received when home_2 plays
    the ball (F0+100), and the last pass of the clip has no receive frame."""
    frames, positions, players = _clip()
    events = pd.DataFrame({
        "period_id": 1,
        "utc_timestamp": [T0 + pd.Timedelta(seconds=2.7), T0 + pd.Timedelta(seconds=4.5)],
        "player_id": ["home_1", "home_2"],
        "spadl_type": "pass",
        "success": True,
    })
    raw_events = events[["period_id", "utc_timestamp"]].assign(utc_timestamp=T0)  # kick-off = first frame
    wide = event_sync.wide_tracking(frames, positions, players, 105.0, 68.0)

    synced = event_sync.run_elastic(events, raw_events, wide)

    assert synced["frame_id"].tolist() == pytest.approx([F0 + 50, F0 + 125], abs=2)
    assert synced.loc[0, "receive_frame_id"] == pytest.approx(F0 + 100, abs=2)
    assert synced.loc[0, "receiver_id"] == "home_2"
    assert np.isnan(synced.loc[1, "receive_frame_id"])


def test_event_clock_moves_a_late_logged_event_back_to_its_half(tmp_path):
    """DFL appends corrections at the end of the file, so kloppy files a
    first-half recovery (13:05) under the second half with time_s = -3300 s.
    Its EventTime puts it between the first KickOff (13:00) and FinalWhistle
    (13:10): period 1, 300 s after kick-off."""
    from football_tracking import transform

    xml = tmp_path / "events.xml"
    xml.write_text("""<?xml version="1.0" encoding="utf-8"?>
<PutDataRequest>
  <Event EventId="1" EventTime="2022-10-15T13:00:00.000+02:00"><KickOff GameSection="firstHalf"/></Event>
  <Event EventId="2" EventTime="2022-10-15T13:10:00.000+02:00"><FinalWhistle GameSection="firstHalf"/></Event>
  <Event EventId="3" EventTime="2022-10-15T14:00:00.000+02:00"><KickOff GameSection="secondHalf"/></Event>
  <Event EventId="4" EventTime="2022-10-15T14:50:00.000+02:00"><FinalWhistle GameSection="secondHalf"/></Event>
  <Event EventId="5" EventTime="2022-10-15T13:05:00.000+02:00"><BallClaiming Type="BallClaimed"/></Event>
</PutDataRequest>""")
    events = pd.DataFrame({"event_id": ["1", "2", "3", "4", "5", "kloppy-ball-out"],
                           "period_id": [1, 1, 2, 2, 2, 2],
                           "time_s": [0.0, 600.0, 0.0, 3000.0, -3300.0, 10.0]})
    out = transform.add_event_clock(events, xml).set_index("event_id")
    assert out.loc["5", "period_id"] == 1
    assert out.loc["5", "time_s"] == pytest.approx(300.0)
    assert out.loc["5", "utc_timestamp"] == pd.Timestamp("2022-10-15 11:05:00")
    assert out.loc["4", "time_s"] == 3000.0                  # already right: untouched
    assert out.loc["kloppy-ball-out", "time_s"] == 10.0      # no DFL time: kloppy's values kept
    assert pd.isna(out.loc["kloppy-ball-out", "utc_timestamp"])
