"""Stage 2 - PARSE: provider files -> one match in a provider-independent shape.

What comes out (the contract every reader must meet)
    ParsedMatch
      meta      MatchMeta: teams + players (kloppy Team objects), frame rate,
                pitch length/width in metres
      tracking  ONE WIDE DataFrame, one row per frame:
                  period_id, frame_id, time_s (seconds since the period start),
                  ball_alive (bool), ball_owning_team_id (provider team id),
                  ball_x, ball_y, ball_z,
                  <player_id>_x, <player_id>_y, <player_id>_s (provider speed)
                already in metres, centre origin, home attacking +x
      events    kloppy EventDataset (same coordinates and orientation)
    match_info(meta_path)
                a flat dict from the match information header: competition,
                matchday, kick-off, teams, official score, formations

Two readers for DFL/Sportec tracking, same output
    reader="stream" (default)
        Reads the big positions XML element by element with lxml and keeps
        only numbers in compact arrays: ~30 s and < 1 GB for a full match at
        25 fps. kloppy is still used for everything that is not the big file:
        the match information (teams, players, positions, pitch size, frame
        rate) and the events.
    reader="kloppy"
        kloppy's own sportec.load_tracking. It turns every frame of every
        object into Python dicts of strings BEFORE applying sample_rate,
        which costs ~2.4 GB for one match even at 5 fps, and ~3.5 GB at
        25 fps. Kept as the reference: the test suite checks that both readers
        give identical tables. kloppy is also the path for other providers.

What kloppy does for us
    Every provider (DFL/Sportec, SkillCorner, PFF, Metrica, Second Spectrum...)
    has its own file format, its own coordinate system and its own names.
    kloppy reads them all into the *same* Python objects. Code written after
    this stage does not care who produced the data. The streaming reader is a
    DFL-only shortcut for the one file kloppy can't read on a small laptop.

The two decisions made here (and why)
    1. Coordinate system = "secondspectrum": metres, origin at the centre spot,
       x along the length (about -52.5 .. +52.5), y along the width (-34 .. +34).
       Metres matter because speeds, distances and areas must be physical.
       Centre origin makes "own half" simply x < 0 for a team attacking +x.
       (DFL's raw positions are already metres from the centre spot, so for
       DFL this is the identity.)

    2. Orientation = STATIC_HOME_AWAY: the home team attacks towards +x for the
       WHOLE match. In the raw data teams swap ends at half-time, so without
       this a defender's average position would come out as "midfield"
       (half the match at one end, half at the other). After this transform:
           home: own goal at -x, attacks +x
           away: own goal at +x, attacks -x
       In practice: in the periods where home attacks -x, every coordinate is
       rotated 180 degrees (x -> -x, y -> -y).

Tracking and events are put in the same coordinates and orientation so they
can later be joined (e.g. "where was everyone when this pass was played?").
"""

from array import array
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from kloppy import sportec
from kloppy.domain import EventDataset, Ground, Orientation, PositionType, Team, TrackingDataset

# kloppy internals, used so the streaming reader reads the match information
# exactly the way kloppy's own tracking reader does. uv.lock pins the kloppy
# version; test_stream_reader_matches_kloppy catches changes on upgrade.
from kloppy.infra.serializers.event.sportec.deserializer import sportec_metadata_from_xml_elm
from kloppy.infra.serializers.tracking.sportec.deserializer import GAME_SECTION_TO_PERIOD_ID
from lxml import etree, objectify

COORDINATES = "secondspectrum"
ORIENTATION = Orientation.STATIC_HOME_AWAY
READERS = ("stream", "kloppy")

# DFL PlayingPosition codes that kloppy's sportec mapping misses (they come out
# as PositionType.Unknown). Found in the match information of the 7 IDSSE
# matches: 17 player entries. HL / HR are DFL's "halblinks / halbrechts", the
# left / right central midfielders of a midfield three or a diamond.
DFL_POSITIONS_MISSING_IN_KLOPPY = {
    "DMZ": PositionType.CenterDefensiveMidfield,
    "IVZ": PositionType.CenterBack,
    "HL": PositionType.LeftCentralMidfield,
    "HR": PositionType.RightCentralMidfield,
    "LM": PositionType.LeftMidfield,
    "RM": PositionType.RightMidfield,
}


@dataclass
class MatchMeta:
    teams: list[Team]  # kloppy Team objects: team_id, name, ground, players
    frame_rate: float  # frames per second of the provider feed
    pitch_length: float  # metres (x spans -length/2 .. +length/2)
    pitch_width: float  # metres (y spans -width/2 .. +width/2)
    # player_id -> starting position name (kloppy PositionType name), with the
    # DFL codes kloppy misses filled in; and the raw provider code, as is.
    positions: dict[str, str | None] = field(default_factory=dict)
    provider_positions: dict[str, str | None] = field(default_factory=dict)


@dataclass
class ParsedMatch:
    match_id: str
    meta: MatchMeta
    tracking: pd.DataFrame  # wide, one row per frame (see module docstring)
    events: EventDataset | None


def load_match(
    match_id: str,
    meta_path: Path,
    tracking_path: Path,
    event_path: Path | None = None,
    sample_rate: float | None = None,
    limit: int | None = None,
    reader: str = "stream",
) -> ParsedMatch:
    """Parse one match.

    sample_rate: keep this fraction of frames. Tracking is 25 frames/second, so
        a full match is ~140,000 frames x 23 objects. sample_rate=0.2 keeps
        5 frames/second. With the stream reader, 25 fps (None) is affordable.
    limit: only the first N frames. Useful for quick experiments.
    reader: "stream" (low memory) or "kloppy" (reference). Same output.
    """
    if reader == "stream":
        meta, tracking = _stream_sportec_tracking(meta_path, tracking_path, sample_rate, limit)
    elif reader == "kloppy":
        meta, tracking = _kloppy_sportec_tracking(meta_path, tracking_path, sample_rate, limit)
    else:
        raise ValueError(f"reader must be one of {READERS}, got {reader!r}")
    meta.positions, meta.provider_positions = _dfl_positions(meta_path, meta.teams)

    events = None
    if event_path is not None:
        events = sportec.load_event(
            event_data=str(event_path),
            meta_data=str(meta_path),
            coordinates=COORDINATES,
        ).transform(to_orientation=ORIENTATION)

    return ParsedMatch(match_id=match_id, meta=meta, tracking=tracking, events=events)


def match_info(meta_path: Path) -> dict:
    """The header of a DFL match information file: who, when and the score.

    One flat dict: match_id, competition, season, matchday, kickoff_utc,
    home/away team_id, team_name, goals (the official Result, which counts own
    goals too) and formation (the line-up DFL announced, e.g. "4-1-3-2").
    Only the small header is read, not the tracking.
    """
    root = etree.parse(str(meta_path)).getroot()
    g = root.find(".//General").attrib
    home_goals, away_goals = (int(n) for n in g["Result"].split(":"))
    formation = {t.get("Role"): t.get("LineUp") for t in root.iterfind(".//Teams/Team")}
    return {
        "match_id": g["MatchId"].removeprefix("DFL-MAT-"),
        "competition": g["CompetitionName"],
        "season": g["Season"],
        "matchday": int(g["MatchDay"]),
        "kickoff_utc": pd.Timestamp(g["KickoffTime"]).tz_convert(None),
        "home_team_id": g["HomeTeamId"], "home_team_name": g["HomeTeamName"],
        "away_team_id": g["GuestTeamId"], "away_team_name": g["GuestTeamName"],
        "home_goals": home_goals, "away_goals": away_goals,
        "home_formation": formation.get("home"), "away_formation": formation.get("guest"),
    }


def _dfl_positions(meta_path: Path, teams: list[Team]) -> tuple[dict, dict]:
    """Starting position per player: kloppy's, or ours where kloppy says Unknown.

    Returns ({player_id: position name}, {player_id: raw DFL code}).
    """
    codes = {el.get("PersonId"): el.get("PlayingPosition") for el in etree.parse(str(meta_path)).iter("Player")}
    names = {}
    for team in teams:
        for p in team.players:
            pos = p.starting_position
            if pos in (None, PositionType.Unknown):
                pos = DFL_POSITIONS_MISSING_IN_KLOPPY.get(codes.get(p.player_id), pos)
            names[p.player_id] = pos.name if pos is not None else None
    return names, codes


# ---- reader 1: kloppy (reference) -------------------------------------------

def _kloppy_sportec_tracking(meta_path, tracking_path, sample_rate, limit):
    dataset: TrackingDataset = sportec.load_tracking(
        raw_data=str(tracking_path),
        meta_data=str(meta_path),
        coordinates=COORDINATES,
        sample_rate=sample_rate,
        limit=limit,
        only_alive=False,  # keep dead-ball frames: players still run then
    ).transform(to_orientation=ORIENTATION)

    md = dataset.metadata
    meta = MatchMeta(
        teams=md.teams,
        frame_rate=md.frame_rate,
        pitch_length=md.pitch_dimensions.x_dim.max - md.pitch_dimensions.x_dim.min,
        pitch_width=md.pitch_dimensions.y_dim.max - md.pitch_dimensions.y_dim.min,
    )
    wide = dataset.to_df(engine="pandas")
    wide.insert(2, "time_s", wide.pop("timestamp").dt.total_seconds())
    wide.insert(3, "ball_alive", wide.pop("ball_state") == "alive")
    player_cols = [
        col for team in md.teams for p in team.players
        for col in (f"{p.player_id}_x", f"{p.player_id}_y", f"{p.player_id}_s") if col in wide
    ]
    return meta, wide[["period_id", "frame_id", "time_s", "ball_alive", "ball_owning_team_id",
                       "ball_x", "ball_y", "ball_z", *player_cols]]


# ---- reader 2: streaming (default) ------------------------------------------

def _read_sportec_meta(meta_path: Path):
    with open(meta_path, "rb") as fh:
        return sportec_metadata_from_xml_elm(objectify.fromstring(fh.read()))


def _read_framesets(tracking_path: Path, skip: set[str]) -> dict[tuple[int, str], dict[str, array]]:
    """Every <Frame> of every <FrameSet>, as compact number arrays.

    Returns {(period_id, object_id): {"N": frame ids, "X": ..., "Y": ..., ...}}
    where object_id is the PersonId, or "ball" for the ball. Elements are
    cleared as soon as they are read, so memory holds numbers, not XML.
    Missing attributes get kloppy's defaults (speed 0, ball status/possession 0).
    """
    series: dict[tuple[int, str], dict[str, array]] = {}
    current = None
    for event, el in etree.iterparse(
        str(tracking_path), events=("start", "end"), tag=("FrameSet", "Frame"), huge_tree=True
    ):
        if el.tag == "FrameSet":
            if event == "start":
                period = GAME_SECTION_TO_PERIOD_ID.get(el.get("GameSection"))
                obj = "ball" if el.get("TeamId") == "BALL" else el.get("PersonId")
                if period is None or obj is None or obj in skip:
                    current = None
                else:
                    keys = ("N", "X", "Y", "Z", "BallStatus", "BallPossession") if obj == "ball" else ("N", "X", "Y", "S")
                    current = series.setdefault((period, obj), {k: array("d") for k in keys})
            else:  # free the finished FrameSet and anything before it
                el.clear()
                while el.getprevious() is not None:
                    del el.getparent()[0]
            continue
        if event == "end":
            if current is not None:
                a = el.attrib
                for key, arr in current.items():
                    arr.append(float(a.get(key, 0)))
            el.clear()
    return series


def _aligned(data: dict[str, array], key: str, frame_ids: np.ndarray) -> np.ndarray:
    """Values of one attribute at the given frame ids (NaN where absent)."""
    s = pd.Series(np.asarray(data[key]), index=np.asarray(data["N"], dtype=np.int64))
    s = s[~s.index.duplicated(keep="last")]  # a repeated frame: the last one wins, as in kloppy
    return s.reindex(frame_ids).to_numpy()


def _stream_sportec_tracking(meta_path, tracking_path, sample_rate, limit):
    sm = _read_sportec_meta(meta_path)
    home, away = sm.teams
    fps = sm.fps
    meta = MatchMeta(teams=sm.teams, frame_rate=fps, pitch_length=sm.x_max, pitch_width=sm.y_max)
    player_ids = {p.player_id for team in sm.teams for p in team.players}
    team_of = {p.player_id: team.ground for team in sm.teams for p in team.players}
    series = _read_framesets(tracking_path, skip={o.official_id for o in (sm.officials or [])})

    step = 1.0 / sample_rate if sample_rate else 1
    pieces = []
    for period in sm.periods:
        objs = {obj: d for (p, obj), d in series.items() if p == period.id}
        if "ball" not in objs:
            continue
        # Same frame selection as kloppy: every frame id seen in this period,
        # keep index i when i % step == 0, and only frames that have a ball.
        all_ids = np.unique(np.concatenate([np.asarray(d["N"], dtype=np.int64) for d in objs.values()]))
        keep = all_ids[np.arange(len(all_ids)) % step == 0]
        keep = keep[np.isin(keep, np.asarray(objs["ball"]["N"], dtype=np.int64))]

        ball = objs["ball"]
        start_s = period.start_timestamp.seconds  # kloppy uses whole seconds here
        cols = {
            "period_id": np.full(len(keep), period.id, dtype=np.int64),
            "frame_id": keep,
            # rounded to microseconds, like kloppy's timedelta
            "time_s": np.round((keep - start_s * fps) / fps, 6),
            "ball_alive": _aligned(ball, "BallStatus", keep) == 1,
            "ball_owning_team_id": np.where(_aligned(ball, "BallPossession", keep) == 1, home.team_id, away.team_id),
            "ball_x": _aligned(ball, "X", keep),
            "ball_y": _aligned(ball, "Y", keep),
            "ball_z": _aligned(ball, "Z", keep),
        }
        for obj, d in objs.items():
            if obj in player_ids:
                for key, suffix in (("X", "_x"), ("Y", "_y"), ("S", "_s")):
                    cols[obj + suffix] = _aligned(d, key, keep)
        pieces.append(pd.DataFrame(cols))

    wide = pd.concat(pieces, ignore_index=True)
    if limit is not None:
        wide = wide.iloc[:limit].copy()
    wide["ball_owning_team_id"] = wide["ball_owning_team_id"].astype("str")
    return meta, _to_static_home_away(wide, team_of)


def _to_static_home_away(wide: pd.DataFrame, team_of: dict[str, Ground]) -> pd.DataFrame:
    """Rotate 180 degrees (x -> -x, y -> -y) every period where home attacks -x.

    Which way home attacks is decided exactly like kloppy does: in the first
    frame of period 1, if home's players stand on average left of away's
    players, home attacks +x in periods 1 and 3 and -x in 2 and 4 (they swap
    ends); otherwise the reverse. Like kloppy, a team with nobody on the
    pitch in that frame averages 0. (Real matches start with 22 players.)
    """
    first = wide[wide["period_id"] == 1].iloc[0]

    def mean_x(ground: Ground) -> float:
        xs = [first[f"{pid}_x"] for pid, g in team_of.items() if g == ground and f"{pid}_x" in wide]
        xs = [x for x in xs if not np.isnan(x)]
        return sum(xs) / len(xs) if xs else 0.0

    home_left_in_p1 = mean_x(Ground.HOME) < mean_x(Ground.AWAY)
    flip_periods = {2, 4} if home_left_in_p1 else {1, 3}

    flip = wide["period_id"].isin(flip_periods).to_numpy()
    xy = [c for c in wide.columns if c.endswith(("_x", "_y"))]  # players and ball; z stays
    wide.loc[flip, xy] = -wide.loc[flip, xy]
    return wide
