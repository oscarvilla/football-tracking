"""Stream the DFL positions XML at full 25 fps with low memory (no kloppy).

Writes two Parquet files to OUT_DIR:
  positions25.parquet  one row per player x frame: player_id, period_id, frame_id, x, y, provider_speed
  ball25.parquet       one row per frame: period_id, frame_id, ball_x/y/z, ball_speed,
                       possession_code (raw BallPossession), status_code (raw BallStatus)

Coordinates are DFL raw: metres, centre origin, NOT re-oriented (fine for
distances and speeds; orientation does not change a path length).

usage: python extract25.py <positions.xml> <out_dir>
"""
import sys
import time
from array import array
from pathlib import Path

import pandas as pd
from lxml import etree

SECTION = {"firstHalf": 1, "secondHalf": 2}

xml_path, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
t0 = time.perf_counter()

p_pid, p_period, p_n, p_x, p_y, p_s = [], array("b"), array("l"), array("d"), array("d"), array("d")
b_period, b_n, b_x, b_y, b_z, b_s, b_pos, b_stat = (
    array("b"), array("l"), array("d"), array("d"), array("d"), array("d"), array("b"), array("b"),
)

current = None  # (period, person_id, is_ball)
for event, el in etree.iterparse(str(xml_path), events=("start", "end"), tag=("FrameSet", "Frame")):
    if el.tag == "FrameSet":
        if event == "start":
            a = el.attrib
            current = (SECTION[a["GameSection"]], a["PersonId"], a["TeamId"] == "BALL")
        else:
            el.clear()
            while el.getprevious() is not None:
                del el.getparent()[0]
        continue
    if event != "end":
        continue
    a = el.attrib
    period, person, is_ball = current
    if is_ball:
        b_period.append(period); b_n.append(int(a["N"]))
        b_x.append(float(a["X"])); b_y.append(float(a["Y"])); b_z.append(float(a.get("Z", "nan")))
        b_s.append(float(a.get("S", "nan")))
        b_pos.append(int(a.get("BallPossession", "0"))); b_stat.append(int(a.get("BallStatus", "0")))
    else:
        p_pid.append(person); p_period.append(period); p_n.append(int(a["N"]))
        p_x.append(float(a["X"])); p_y.append(float(a["Y"])); p_s.append(float(a.get("S", "nan")))
    el.clear()

positions = pd.DataFrame({
    "player_id": pd.Categorical(p_pid), "period_id": p_period, "frame_id": p_n,
    "x": p_x, "y": p_y, "provider_speed": p_s,
})
ball = pd.DataFrame({
    "period_id": b_period, "frame_id": b_n, "ball_x": b_x, "ball_y": b_y, "ball_z": b_z,
    "ball_speed": b_s, "possession_code": b_pos, "status_code": b_stat,
})
out_dir.mkdir(parents=True, exist_ok=True)
positions.to_parquet(out_dir / "positions25.parquet", index=False)
ball.to_parquet(out_dir / "ball25.parquet", index=False)
print(f"{len(positions):,} player rows, {len(ball):,} ball rows, "
      f"{positions.player_id.nunique()} players, {time.perf_counter() - t0:.0f}s")
