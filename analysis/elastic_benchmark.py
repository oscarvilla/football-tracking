"""Does our copy of ELASTIC, fed with OUR tracking tables, reproduce the paper?

usage: python analysis/elastic_benchmark.py <elastic_benchmark_dir> <match_id> <processed_dir> <event_xml> [<meta_xml>]
(with meta_xml, also runs on the raw DFL events: the pipeline's case)

Input events: ELASTIC's benchmark/unsynced/<match>.parquet (DFL events with
false positives removed and missing ones added by the authors, raw times).
Truth: benchmark/gt/<match>.parquet, the median of three annotators.
Metric as in the paper (Table 2): share of events whose start (and, for passes
and other kicks, receive) frame is within 2 frames = 0.08 s of the truth;
categories pass_like / set_piece / incoming / minor; fouls and take-ons excluded.
"""
import resource
import sys
import time

import numpy as np
import pandas as pd

from football_tracking.event_sync import ELASTIC_EVENT_COLS, run_elastic, wide_tracking
from football_tracking.sync import sportec_events
from football_tracking.sync.config import EVENT_CAT_MAP

bench, match_id, proc, event_xml = sys.argv[1:5]
unsynced = pd.read_parquet(f"{bench}/unsynced/{match_id}.parquet")
gt = pd.read_parquet(f"{bench}/gt/{match_id}.parquet")

frames = pd.read_parquet(f"{proc}/frames.parquet", columns=["period_id", "frame_id", "time_s", "ball_alive", "ball_x", "ball_y", "ball_z"])
positions = pd.read_parquet(f"{proc}/positions.parquet", columns=["period_id", "frame_id", "player_id", "x", "y"])
players = pd.read_parquet(f"{proc}/players.parquet")
wide = wide_tracking(frames, positions, players, 105.0, 68.0)
del positions

t0 = time.perf_counter()
synced = run_elastic(unsynced[ELASTIC_EVENT_COLS], sportec_events.load_event_data(event_xml), wide)
print(f"ELASTIC: {len(synced)} events in {time.perf_counter() - t0:.0f} s, "
      f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB")

cat = gt["spadl_type"].map(EVENT_CAT_MAP)
keep = cat.notna()
rows = []
for name, pred, true in [("start", synced["frame_id"], gt["frame_id"]),
                         ("receive", synced["receive_frame_id"], gt["receive_frame_id"])]:
    diff = (pd.to_numeric(pred) - true).abs()
    has_truth = keep & true.notna()
    for c in ["pass_like", "set_piece", "incoming", "minor", "all"]:
        m = has_truth if c == "all" else has_truth & (cat == c)
        if m.sum() == 0:
            continue
        d = diff[m]
        rows.append({"frame": name, "category": c, "n": int(m.sum()),
                     "within_2_%": (d <= 2).mean() * 100, "within_25_%": (d <= 25).mean() * 100,
                     "unsynced_%": d.isna().mean() * 100, "mean_abs_frames": d.mean()})
pd.set_option("display.width", 200)
print(pd.DataFrame(rows).round(1).to_string(index=False))
both = pd.concat([synced["frame_id"], synced["receive_frame_id"]])
truth = pd.concat([gt["frame_id"], gt["receive_frame_id"]])
k = pd.concat([keep, keep]) & truth.notna()
print(f"total within 2 frames (start + receive): {((pd.to_numeric(both) - truth).abs()[k] <= 2).mean() * 100:.1f}%")

# ---- The pipeline's case: DFL's raw events, uncorrected ---------------------
# Same algorithm, but on the events as DFL ships them (sync/sportec_events.py),
# including the false positives and gaps the authors fixed by hand. Scored on
# the events present in both lists (same raw time and same player).

lineup = sportec_events.load_lineup_data(sys.argv[5]) if len(sys.argv) > 5 else None
if lineup is not None:
    raw = sportec_events.load_event_data(event_xml)
    ours = sportec_events.events_for_syncer(lineup, raw)
    t0 = time.perf_counter()
    synced_raw = run_elastic(ours[ELASTIC_EVENT_COLS], raw, wide)
    print(f"\nraw DFL events: {len(ours)} (benchmark: {len(unsynced)}), synced in {time.perf_counter() - t0:.0f} s")
    key = ["period_id", "utc_timestamp", "player_id"]
    ours["utc_timestamp"] = ours["utc_timestamp"].astype("datetime64[ns]")
    unsynced["utc_timestamp"] = unsynced["utc_timestamp"].astype("datetime64[ns]")
    j = pd.concat([ours[key], synced_raw[["frame_id", "receive_frame_id"]]], axis=1).merge(
        pd.concat([unsynced[key], gt[["frame_id", "receive_frame_id", "spadl_type"]]], axis=1),
        on=key, suffixes=("", "_gt"))
    j = j[j["spadl_type"].map(EVENT_CAT_MAP).notna()]
    for col in ["frame_id", "receive_frame_id"]:
        has = j[f"{col}_gt"].notna()
        d = (pd.to_numeric(j.loc[has, col]) - j.loc[has, f"{col}_gt"]).abs()
        print(f"  {col:17s} n={has.sum():5d}  within 2 frames {(d <= 2).mean() * 100:.1f}%  unsynced {d.isna().mean() * 100:.1f}%")
