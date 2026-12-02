# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/ (copy in LICENSE-MPL-2.0).
#
# Copied from ELASTIC (Kim et al., CIKM 2026), https://github.com/hyunsungkim-ds/elastic
# commit e245224, tools/sportec_data.py. Changes: the SportecData static methods
# load_lineup_data, load_event_data, find_object_ids and find_spadl_event_types
# became module functions (bodies unchanged); format_events_for_syncer became
# `events_for_syncer` below and keeps `event_id`.

"""DFL event XML -> ELASTIC's event input (SPADL action types, `home_23` player ids).

ELASTIC needs events as SPADL actions ("pass", "interception", "tackle", ...).
DFL's own vocabulary is different, and its catch-all "OtherBallAction" is
resolved by looking at the events around it (`find_spadl_event_types`): a touch
by the intended receiver of a failed pass is an interception, a touch next to a
ground duel is a tackle or a dispossession, and so on.
"""

import xml.etree.ElementTree as ET
from typing import Optional, Tuple

import pandas as pd

POSITION_MAPPING = {
    None: None,
    "TW": "GK",
    "IVR": "RCB",
    "IVL": "LCB",
    "IVZ": "CB",
    "RV": "RB",
    "LV": "LB",
    "DMR": "RDM",
    "DRM": "RDM",
    "DML": "LDM",
    "DLM": "LDM",
    "DMZ": "CDM",
    "HR": "RCM",
    "HL": "LCM",
    "MZ": "CM",
    "RM": "RM",
    "LM": "LM",
    "ORM": "RAM",
    "OLM": "LAM",
    "ZO": "CAM",
    "RA": "RWF",
    "LA": "LWF",
    "STR": "RCF",
    "STL": "LCF",
    "STZ": "CF",
}


def load_lineup_data(meta_path: str) -> pd.DataFrame:
    tree = ET.parse(meta_path)
    root = tree.getroot()
    lineup_list = []

    for team in root.findall(".//Team"):
        team_id = team.attrib.get("TeamId")
        team_name = team.attrib.get("TeamName")
        home_away = "away" if team.attrib.get("Role") == "guest" else "home"

        players = team.find("Players")
        if players is not None:
            for player in players.findall("Player"):
                uniform_number = int(player.attrib.get("ShirtNumber"))
                lineup_list.append(
                    {
                        "team_id": team_id,
                        "team_name": team_name,
                        "home_away": home_away,
                        "player_id": player.attrib.get("PersonId"),
                        "uniform_number": uniform_number,
                        "object_id": f"{home_away}_{uniform_number}",
                        "player_name": player.attrib.get("Shortname"),
                        "starting": player.attrib.get("Starting") == "true",
                        "playing_position": POSITION_MAPPING[player.attrib.get("PlayingPosition")],
                        "captain": player.attrib.get("TeamLeader") == "true",
                    }
                )

    return pd.DataFrame(lineup_list).sort_values(["home_away", "uniform_number"], ignore_index=True)


def load_event_data(event_path: str) -> pd.DataFrame:
    def parse_play(play: Optional[ET.Element] = None) -> Tuple[str, str, str, str, str, bool, str]:
        if play is not None and play.tag == "Play":
            if play.find("Pass") is not None:
                event_type = "Pass"
            elif play.find("Cross") is not None:
                event_type = "Cross"
            else:
                event_type = "Play"

            team_id = play.attrib.get("Team")
            player_id = play.attrib.get("Player")
            receiver_id = play.attrib.get("Recipient")
            result = play.attrib.get("Evaluation")
            success = result == "successfullyCompleted"
            body_part = None

            return event_type, team_id, player_id, receiver_id, result, success, body_part

        elif play is not None and play.tag == "ShotAtGoal":
            event_type = "Shot"
            team_id = play.attrib.get("Team")
            player_id = play.attrib.get("Player")
            receiver_id = None
            result = None
            success = play.find("SuccessfulShot") is not None

            if play.find("ShotWide") is not None:
                result = "OffTarget"
            elif play.find("SavedShot") is not None:
                receiver_id = play.find("SavedShot").attrib.get("GoalKeeper")
                result = "Saved"
            elif play.find("BlockedShot") is not None:
                receiver_id = play.find("BlockedShot").attrib.get("Player")
                result = "Blocked"
            elif play.find("ShotWoodWork") is not None:
                result = "Post"
            elif play.find("SuccessfulShot") is not None:
                result = "Goal"

            if play.attrib.get("TypeOfShot") == "head":
                body_part = "Head"
            elif play.attrib.get("TypeOfShot") == "leftLeg":
                body_part = "LeftFoot"
            elif play.attrib.get("TypeOfShot") == "rightLeg":
                body_part = "RightFoot"
            else:
                body_part = None

            return event_type, team_id, player_id, receiver_id, result, success, body_part

        else:
            return None, None, None, None, None, None, None

    tree = ET.parse(event_path)
    root = tree.getroot()

    event_rows = []

    for event in root.findall(".//Event"):
        event_id = event.attrib.get("EventId")
        period_id = 0
        timestamp = event.attrib.get("EventTime")

        child = next((c for c in event if c.tag not in ["Qualifier"]), None)
        event_type = child.tag if child is not None else "UNKNOWN"
        if event_type == "Delete":
            continue

        team_id = child.attrib.get("Team")
        player_id = child.attrib.get("Player")

        x = event.attrib.get("X-Position") or event.attrib.get("X-Source-Position")
        y = event.attrib.get("Y-Position") or event.attrib.get("Y-Source-Position")
        end_x = event.attrib.get("End-X-Position")
        end_y = event.attrib.get("End-Y-Position")

        receiver_id = None
        set_piece_type = None
        result = None
        success = None
        body_part = None
        card_type = None

        if child.tag in ["Play", "ShotAtGoal"]:
            event_type, team_id, player_id, receiver_id, result, success, body_part = parse_play(child)

        elif child.tag in ["KickOff", "FinalWhistle"]:
            set_piece_type = child.tag
            if child.attrib.get("GameSection") == "firstHalf":
                period_id = 1
            elif child.attrib.get("GameSection") == "secondHalf":
                period_id = 2
            if set_piece_type == "KickOff":
                play = child.find("Play")
                event_type, team_id, player_id, receiver_id, result, success, body_part = parse_play(play)

        elif child.tag in ["KickOff", "ThrowIn", "GoalKick", "CornerKick", "FreeKick", "Penalty"]:
            set_piece_type = child.tag
            if child.find("Play") is not None:
                play = child.find("Play")
            elif child.find("ShotAtGoal") is not None:
                play = child.find("ShotAtGoal")
            else:
                play = None
            event_type, team_id, player_id, receiver_id, result, success, body_part = parse_play(play)

        elif child.tag == "TacklingGame":
            team_id = child.attrib.get("WinnerTeam")
            player_id = child.attrib.get("Winner")
            receiver_id = child.attrib.get("Loser")
            success = True
            if child.attrib.get("PossessionChange") == "true":
                result = "PossessionChange"
            if child.attrib.get("Type") == "air":
                event_type = "AerialDuel"
            elif child.attrib.get("Type") == "ground":
                event_type = "GroundDuel"

        elif child.tag == "BallClaiming":
            if child.attrib.get("Type") == "InterceptedBall":
                event_type = "Interception"
            elif child.attrib.get("Type") == "BallClaimed":
                event_type = "Recovery"

        elif child.tag == "OtherBallAction":
            if child.attrib.get("DefensiveClearance") == "true":
                event_type = "Clearance"
            else:
                event_type = "OtherBallAction"

        elif child.tag == "Foul":
            team_id = child.attrib.get("TeamFouler")
            player_id = child.attrib.get("Fouler")
            receiver_id = child.attrib.get("Fouled")
            result = child.attrib.get("FoulType")

        elif child.tag == "Caution":
            event_type = "Card"
            if child.attrib.get("CardColor") == "yellow":
                card_type = "Yellow"
            elif child.attrib.get("CardColor") == "red":
                card_type = "Red"

        elif child.tag == "Substitution":
            team_id = child.attrib.get("Team")
            player_id = child.attrib.get("PlayerOut")
            receiver_id = child.attrib.get("PlayerIn")

        event_rows.append(
            {
                "event_id": event_id,
                "event_type": event_type,
                "period_id": period_id,
                "utc_timestamp": timestamp,
                "team_id": team_id,
                "player_id": player_id,
                "coordinates_x": float(x) if x else None,
                "coordinates_y": float(y) if y else None,
                "end_coordinates_x": float(end_x) if end_x else None,
                "end_coordinates_y": float(end_y) if end_y else None,
                "receiver_player_id": receiver_id,
                "set_piece_type": set_piece_type,
                "result": result,
                "success": success,
                "body_part_type": body_part,
                "card_type": card_type,
            }
        )

    events = pd.DataFrame(event_rows)
    events["utc_timestamp"] = pd.to_datetime(events["utc_timestamp"]).dt.tz_convert("UTC").dt.tz_localize(None)
    events.sort_values("utc_timestamp", ignore_index=True, inplace=True)

    period_ids = [id for id in events["period_id"].unique() if id > 0]
    for period_id in period_ids:
        period_events = events[events["period_id"] == period_id].copy()
        start_idx = period_events[period_events["set_piece_type"] == "KickOff"].index[0]
        end_idx = period_events[period_events["event_type"] == "FinalWhistle"].index[-1]
        events.loc[start_idx:end_idx, "period_id"] = period_id

    return events


def find_object_ids(lineup: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    events = events.copy()

    player_mapping = lineup.set_index("player_id")["object_id"].to_dict()
    events["object_id"] = events["player_id"].map(player_mapping)
    events["receiver_id"] = events["receiver_player_id"].map(player_mapping)

    return events


def find_spadl_event_types(events: pd.DataFrame) -> pd.DataFrame:
    events = events.copy()
    events["spadl_type"] = None

    pass_mask = events["event_type"] == "Pass"
    events.loc[pass_mask, "spadl_type"] = "pass"
    events.loc[pass_mask & (events["set_piece_type"] == "ThrowIn"), "spadl_type"] = "throw_in"
    events.loc[pass_mask & (events["set_piece_type"] == "GoalKick"), "spadl_type"] = "goalkick"
    events.loc[pass_mask & (events["set_piece_type"] == "CornerKick"), "spadl_type"] = "corner_short"
    events.loc[pass_mask & (events["set_piece_type"] == "FreeKick"), "spadl_type"] = "freekick_short"

    cross_mask = events["event_type"] == "Cross"
    events.loc[cross_mask, "spadl_type"] = "cross"
    events.loc[cross_mask & (events["set_piece_type"] == "CornerKick"), "spadl_type"] = "corner_crossed"
    events.loc[cross_mask & (events["set_piece_type"] == "FreeKick"), "spadl_type"] = "freekick_crossed"

    shot_mask = events["event_type"] == "Shot"
    events.loc[shot_mask, "spadl_type"] = "shot"
    events.loc[shot_mask & (events["set_piece_type"] == "FreeKick"), "spadl_type"] = "shot_freekick"
    events.loc[shot_mask & (events["set_piece_type"] == "Penalty"), "spadl_type"] = "shot_penalty"

    events.loc[events["event_type"] == "Interception", "spadl_type"] = "interception"
    events.loc[events["event_type"] == "Recovery", "spadl_type"] = "ball_recovery"
    events.loc[events["event_type"] == "Clearance", "spadl_type"] = "clearance"
    events.loc[events["event_type"] == "Foul", "spadl_type"] = "foul"

    for i in events[events["event_type"] == "OtherBallAction"].index:
        team_id = events.at[i, "team_id"]
        player_id = events.at[i, "player_id"]
        recent_action = events[~events["event_type"].str.contains("Duel", na=False)].loc[: i - 1].iloc[-1]

        before_a_duel = events.loc[i + 1, ["player_id", "event_type"]] == [player_id, "AerialDuel"]
        after_a_duel = events.loc[i - 1, ["player_id", "event_type"]] == [player_id, "AerialDuel"]
        aerial_duel = before_a_duel.all() or after_a_duel.all()

        if recent_action["receiver_player_id"] == player_id:
            if recent_action["event_type"] in ["Pass", "Cross"] and not recent_action["success"]:
                events.at[i, "spadl_type"] = "clearance" if aerial_duel else "interception"
                continue

            elif recent_action["event_type"] == "Shot" and not recent_action["success"]:
                events.at[i, "spadl_type"] = "shot_block"
                continue

        if recent_action["event_type"] == "Clearance":
            events.at[i, "spadl_type"] = "ball_recovery"

        if events.at[i + 1, "event_type"] == "GroundDuel":
            duel_winner_id = events.at[i + 1, "player_id"]
            duel_loser_id = events.at[i + 1, "receiver_player_id"]
            prev_player_id = events.at[i - 1, "player_id"]
            prev_event_type = events.at[i - 1, "event_type"]

            # If the player is the winner of the following ground duel
            if duel_winner_id == player_id:
                if prev_event_type == "OtherBallAction" and duel_loser_id == prev_player_id:
                    events.at[i - 1, "spadl_type"] = "dispossessed"
                    events.at[i, "spadl_type"] = "tackle"
                    continue

                elif recent_action["team_id"] != team_id:
                    if recent_action["spadl_type"] in ["interception", "clearance"]:
                        events.at[i, "spadl_type"] = "interception"
                    else:
                        events.at[i, "spadl_type"] = "tackle"
                    continue

            # If the player is the loser of the following ground duel
            if duel_loser_id == player_id:
                events.at[i, "spadl_type"] = "dispossessed"
                if prev_event_type == "OtherBallAction" and duel_winner_id == prev_player_id:
                    events.at[i - 1, "spadl_type"] = "tackle"
                continue

        if events.at[i - 1, "event_type"] == "GroundDuel":
            duel_winner_id = events.at[i - 1, "player_id"]
            duel_loser_id = events.at[i - 1, "receiver_player_id"]

            # If the player is the winner of the previous ground duel
            if duel_winner_id == player_id or duel_loser_id == player_id:
                if recent_action["spadl_type"] in ["interception", "clearance"]:
                    events.at[i, "spadl_type"] = "interception"
                else:
                    events.at[i, "spadl_type"] = "tackle"
                continue

        # If the player is not involved in adjoining ground duels and he/she loses possession
        adj_duels = events[events["event_type"] == "GroundDuel"].loc[i - 1 : i + 2]
        if player_id not in adj_duels["player_id"].tolist() + adj_duels["receiver_player_id"].tolist():
            if events.at[i + 1, "player_id"] != player_id:
                events.at[i, "spadl_type"] = "bad_touch"
                continue

    always_success = ["interception", "tackle", "dispossessed", "ball_recovery", "shot_block"]
    always_failure = ["foul"]
    receiver_dependent = ["clearance", "bad_touch"]

    events.loc[events["spadl_type"].isin(always_success), "success"] = True
    events.loc[events["spadl_type"].isin(always_failure), "success"] = False

    dependent_events = events[events["spadl_type"].isin(receiver_dependent)].copy()
    spadl_events = events[events["spadl_type"].notna()].copy()

    for i in dependent_events.index:
        if i == spadl_events.index[-1]:
            events.at[i, "success"] = False

        else:
            period_id = events.at[i, "period_id"]
            team_id = events.at[i, "team_id"]
            next_event = spadl_events.loc[i + 1 :].iloc[0]
            events.at[i, "success"] = next_event["period_id"] == period_id and next_event["team_id"] == team_id

    return events


def events_for_syncer(lineup: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """ELASTIC's `format_events_for_syncer`, plus the DFL `event_id` to join back on."""
    events = find_object_ids(lineup, events)
    events = find_spadl_event_types(events)

    column_mapping = {
        "event_id": "event_id",
        "period_id": "period_id",
        "utc_timestamp": "utc_timestamp",
        "object_id": "player_id",
        "spadl_type": "spadl_type",
        "coordinates_x": "start_x",
        "coordinates_y": "start_y",
        "success": "success",
    }
    input_events = events.loc[events["spadl_type"].notna(), column_mapping.keys()].copy().reset_index(drop=True)

    return input_events.rename(columns=column_mapping).astype({"success": bool})
