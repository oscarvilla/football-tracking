"""Cross-match tables on a tiny synthetic match with known answers."""

import pandas as pd
import pytest

from football_tracking import compare
from football_tracking.parse import match_info

INFO = {"match_id": "M1", "home_team_id": "H", "home_team_name": "Home FC", "away_team_id": "A",
        "away_team_name": "Away FC", "home_goals": 2, "away_goals": 1,
        "home_formation": "4-4-2", "away_formation": "3-5-2"}


def _physical():
    return pd.DataFrame({
        "player_id": ["h1", "h2", "a1"], "team": ["home", "home", "away"], "name": ["H1", "H2", "A1"],
        "position": ["CenterBack", "Striker", "Goalkeeper"], "minutes": [90.0, 30.0, 90.0],
        "distance_km": [10.0, 4.0, 5.0], "hsr_m": [500.0, 300.0, 50.0], "sprint_m": [100.0, 80.0, 0.0],
        "top_speed_kmh": [30.0, 33.0, 25.0], "km_per_90": [10.0, 12.0, 5.0]})


def _passes():
    """h1: 3 labelled passes (2 completed) + 1 OUT; a1: 1 failed pass; h2: none."""
    return pd.DataFrame({
        "team": ["home", "home", "home", "home", "away"], "player_id": ["h1", "h1", "h1", "h1", "a1"],
        "completed": pd.array([True, True, False, pd.NA, False], dtype="boolean"),
        "p_success": [0.9, 0.8, 0.4, 0.5, 0.5], "under_pressure": [False, True, False, False, True],
        "length_m": [10.0, 20.0, 30.0, 40.0, 50.0], "time_to_pressure_s": [2.0, 1.0, 2.5, 3.0, 0.8],
        "aerial": pd.array([False, False, True, True, True], dtype="boolean"),
        "p_success_kick": [0.8, 0.7, 0.3, 0.5, 0.4], "launch_vx": [10.0, 10.0, 10.0, 10.0, 10.0]})


def test_match_info_reads_the_header(tmp_path):
    xml = tmp_path / "meta.xml"
    xml.write_text("""<?xml version="1.0" encoding="utf-8"?>
<PutDataRequest><MatchInformation>
  <General CompetitionName="2. Bundesliga" MatchDay="12" Season="2022/2023"
           KickoffTime="2022-10-15T11:01:28.300+00:00" MatchId="DFL-MAT-J03WPY"
           HomeTeamName="Home FC" HomeTeamId="H" GuestTeamName="Away FC" GuestTeamId="A" Result="0:1"/>
  <Teams><Team Role="guest" LineUp="4-1-3-2"/><Team Role="home" LineUp="4-2-3-1"/></Teams>
</MatchInformation></PutDataRequest>""")
    info = match_info(xml)
    assert info["match_id"] == "J03WPY"
    assert (info["home_goals"], info["away_goals"]) == (0, 1)
    assert (info["home_formation"], info["away_formation"]) == ("4-2-3-1", "4-1-3-2")
    assert info["matchday"] == 12
    assert info["kickoff_utc"] == pd.Timestamp("2022-10-15 11:01:28.300")


def test_team_context_gives_each_side_its_result():
    ctx = compare.team_context(INFO).set_index("team")
    assert ctx.loc["home", ["goals_for", "goals_against", "result", "points"]].tolist() == [2, 1, "W", 3]
    assert ctx.loc["away", ["goals_for", "goals_against", "result", "points"]].tolist() == [1, 2, "L", 0]
    assert ctx.loc["away", "opponent_name"] == "Home FC"
    draw = compare.team_context({**INFO, "away_goals": 2})
    assert draw["points"].tolist() == [1, 1]


def test_team_match_table():
    """Possession counts live frames only: 3 home, 1 away (the dead home frame is ignored).
    Physical totals add up every player; passes: home 2 of 3 labelled (OUT excluded)."""
    frames = pd.DataFrame({"ball_alive": [True, True, True, True, False],
                           "possession_phase": ["home", "home", "away", "home", "home"]})
    t = compare.team_match_table(INFO, frames, _physical(), _passes()).set_index("team")
    assert t.loc["home", "possession_pct"] == 75.0
    assert t.loc["away", "possession_pct"] == 25.0
    assert t.loc["home", ["players_used", "distance_km", "hsr_m", "top_speed_kmh"]].tolist() == [2, 14.0, 800.0, 33.0]
    assert t.loc["home", "n_passes"] == 3
    assert t.loc["home", "completion_pct"] == pytest.approx(66.7)
    assert t.loc["home", "expected_pct"] == pytest.approx(70.0)           # mean(0.9, 0.8, 0.4)
    assert t.loc["home", "above_expected_pp"] == pytest.approx(-3.3)
    assert t.loc["home", "pressed_above_expected_pp"] == pytest.approx(20.0)  # 1 pressed pass, p 0.8, completed
    assert t.loc["home", "aerial_pct"] == pytest.approx(33.3)
    assert t.loc["home", "expected_kick_pct"] == pytest.approx(60.0)       # mean(0.8, 0.7, 0.3)
    assert t.loc["home", "above_expected_kick_pp"] == pytest.approx(6.7)


def test_team_phase_table_puts_zones_in_columns():
    shape = pd.DataFrame({"team": ["home", "home"], "phase": ["in_possession", "out_of_possession"],
                          "width": [40.0, 30.0], "length": [35.0, 30.0], "line_height": [40.0, 30.0],
                          "centroid_x": [50.0, 40.0]})
    control = pd.DataFrame([("home", ph, z, v) for ph, base in [("in_possession", 60), ("out_of_possession", 40)]
                            for z, v in zip(["whole_pitch", "defensive", "middle", "attacking"],
                                            [base, base + 20, base, base - 20])],
                           columns=["team", "phase", "zone", "control_pct"])
    t = compare.team_phase_table(INFO, shape, control)
    assert list(t.columns[-4:]) == ["control_whole_pitch_pct", "control_defensive_pct",
                                    "control_middle_pct", "control_attacking_pct"]
    row = t.set_index("phase").loc["in_possession"]
    assert row[["width", "control_whole_pitch_pct", "control_attacking_pct"]].tolist() == [40.0, 60, 40]
    assert (t["team_name"] == "Home FC").all()


def test_player_match_table_keeps_players_without_passes():
    t = compare.player_match_table(INFO, _physical(), _passes()).set_index("player_id")
    assert len(t) == 3
    assert t.loc["h1", "n_passes"] == 3 and t.loc["h1", "completion_pct"] == pytest.approx(66.7)
    assert t.loc["a1", "n_passes"] == 1 and t.loc["a1", "completion_pct"] == 0.0
    assert t.loc["h2", "n_passes"] == 0 and pd.isna(t.loc["h2", "completion_pct"])
    assert t.loc["a1", "team_name"] == "Away FC"
    assert (t["match_id"] == "M1").all()
