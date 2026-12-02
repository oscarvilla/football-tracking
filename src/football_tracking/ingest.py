"""Stage 1 - INGEST: download raw provider files and store them untouched.

Principles
    * Raw data is immutable. We never edit these files; every later stage can be
      re-run from them. If a bug is found in Stage 3, you fix the code and
      re-run, you don't re-download.
    * Idempotent: running ingest twice does not download twice.
    * Atomic writes: download to ``*.part`` and rename at the end, so a broken
      connection never leaves a half-file that looks complete.

Each IDSSE match has three DFL XML files:
    meta      match information: teams, players, pitch size, kick-off time
    event     what happened: passes, shots, tackles... (manually tagged)
    tracking  where everyone was: x/y of 22 players + ball, 25 times a second
"""

import shutil
import urllib.request
from pathlib import Path

from football_tracking.config import IDSSE_MATCHES, RAW_DIR

BASE_URL = "https://huggingface.co/datasets/pysport/idsse-data/resolve/main/{filename}"

FILENAME_TEMPLATE = {
    "meta": "DFL_02_01_matchinformation_{competition}_DFL-MAT-{match_id}.xml",
    "event": "DFL_03_02_events_raw_{competition}_DFL-MAT-{match_id}.xml",
    "tracking": "DFL_04_03_positions_raw_observed_{competition}_DFL-MAT-{match_id}.xml",
}


def raw_paths(match_id: str, raw_dir: Path = RAW_DIR) -> dict[str, Path]:
    """Where the three raw files for a match live (whether or not downloaded)."""
    if match_id not in IDSSE_MATCHES:
        raise ValueError(f"Unknown match {match_id!r}. Options: {list(IDSSE_MATCHES)}")
    competition, _ = IDSSE_MATCHES[match_id]
    return {
        kind: raw_dir / template.format(competition=competition, match_id=match_id)
        for kind, template in FILENAME_TEMPLATE.items()
    }


def download_match(match_id: str, raw_dir: Path = RAW_DIR, force: bool = False) -> dict[str, Path]:
    """Download meta, event and tracking XML for one match. Returns their paths."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = raw_paths(match_id, raw_dir)

    for kind, path in paths.items():
        if path.exists() and not force:
            print(f"[ingest] {kind:8s} already present: {path.name}")
            continue

        url = BASE_URL.format(filename=path.name)
        tmp = path.with_suffix(path.suffix + ".part")
        print(f"[ingest] {kind:8s} downloading {url}")
        with urllib.request.urlopen(url) as response, open(tmp, "wb") as out:
            shutil.copyfileobj(response, out)
        tmp.rename(path)
        print(f"[ingest] {kind:8s} saved {path.stat().st_size / 1e6:.1f} MB")

    return paths
