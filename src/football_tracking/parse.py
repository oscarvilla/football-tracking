"""Stage 2 - PARSE: turn provider XML into kloppy's common data model.

What kloppy does for us
    Every provider (DFL/Sportec, SkillCorner, PFF, Metrica, Second Spectrum...)
    has its own file format, its own coordinate system and its own names.
    kloppy reads them all into the *same* Python objects (TrackingDataset,
    EventDataset, Frame, Player, Period). Code written after this stage does
    not care who produced the data. That is what lets us start on DFL data
    today and plug in SkillCorner or PFF later.

The two decisions made here (and why)
    1. Coordinate system = "secondspectrum": metres, origin at the centre spot,
       x along the length (about -52.5 .. +52.5), y along the width (-34 .. +34).
       Metres matter because speeds, distances and areas must be physical.
       Centre origin makes "own half" simply x < 0 for a team attacking +x.

    2. Orientation = STATIC_HOME_AWAY: the home team attacks towards +x for the
       WHOLE match. In the raw data teams swap ends at half-time, so without
       this a defender's average position would come out as "midfield"
       (half the match at one end, half at the other). After this transform:
           home: own goal at -x, attacks +x
           away: own goal at +x, attacks -x

Tracking and events are put in the same coordinates and orientation so they
can later be joined (e.g. "where was everyone when this pass was played?").
"""

from dataclasses import dataclass
from pathlib import Path

from kloppy import sportec
from kloppy.domain import EventDataset, Orientation, TrackingDataset

COORDINATES = "secondspectrum"
ORIENTATION = Orientation.STATIC_HOME_AWAY


@dataclass
class ParsedMatch:
    match_id: str
    tracking: TrackingDataset
    events: EventDataset


def load_match(
    match_id: str,
    meta_path: Path,
    tracking_path: Path,
    event_path: Path | None = None,
    sample_rate: float | None = None,
    limit: int | None = None,
) -> ParsedMatch:
    """Parse one match.

    sample_rate: keep this fraction of frames. Tracking is 25 frames/second, so
        a full match is ~140,000 frames x 23 objects. sample_rate=0.2 keeps
        5 frames/second: much faster for exploring, still fine for shape
        metrics. Use None (all frames) for final physical metrics.
    limit: only parse the first N frames. Useful for quick experiments.
    """
    tracking = sportec.load_tracking(
        raw_data=str(tracking_path),
        meta_data=str(meta_path),
        coordinates=COORDINATES,
        sample_rate=sample_rate,
        limit=limit,
        only_alive=False,  # keep dead-ball frames: players still run then
    ).transform(to_orientation=ORIENTATION)

    events = None
    if event_path is not None:
        events = sportec.load_event(
            event_data=str(event_path),
            meta_data=str(meta_path),
            coordinates=COORDINATES,
        ).transform(to_orientation=ORIENTATION)

    return ParsedMatch(match_id=match_id, tracking=tracking, events=events)
