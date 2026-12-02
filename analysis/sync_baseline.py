"""How far are DFL event times from the true moment, before any clever sync?

usage: python analysis/sync_baseline.py <elastic_benchmark_dir> <match_id> <tracking_xml> <event_xml>

Ground truth: ELASTIC's benchmark (github.com/hyunsungkim-ds/elastic,
benchmark/{unsynced,gt}/<match>.parquet, CC BY 4.0). Three annotators timed
every event by hand on the tracking replay; the median is the truth
(`frame_id`). `unsynced` holds the same events with DFL's raw `EventTime`
(`utc_timestamp`).

Candidates, each mapping an event's raw time to a tracking frame:
  kickoff     kloppy's clocks: each half's KickOff event = the half's first
              tracking frame (time_s = 0 in both tables)
  wallclock   DFL's absolute clocks: tracking frame N has timestamp T, so
              frame = first_frame + (EventTime - T_first) * fps
  wallclock+c wallclock shifted by the median error of that half: the best a
              single constant can do (an upper bound for any offset fix)
"""
import re
import sys

import numpy as np
import pandas as pd

FPS = 25
bench, match_id, tracking_xml, event_xml = sys.argv[1:5]


def ball_frame_times(path: str) -> pd.DataFrame:
    """(period_id, N, T) of the ball's frames, read line by line (the file is ~370 MB)."""
    rows, period = [], None
    section = {"firstHalf": 1, "secondHalf": 2, "firstHalfExtra": 3, "secondHalfExtra": 4}
    frame = re.compile(r'<Frame N="(\d+)" T="([^"]+)"')
    with open(path, encoding="utf-8") as f:
        for line in f:
            if "<FrameSet" in line:
                period = section[re.search(r'GameSection="(\w+)"', line).group(1)] if 'TeamId="BALL"' in line else None
            elif period is not None and line.lstrip().startswith("<Frame "):
                m = frame.search(line)
                rows.append((period, int(m.group(1)), m.group(2)))
    df = pd.DataFrame(rows, columns=["period_id", "N", "T"])
    df["T"] = pd.to_datetime(df["T"], format="ISO8601").dt.tz_convert(None)
    return df


ball = ball_frame_times(tracking_xml)
first = ball.groupby("period_id").first()
# Is T linear in N within a half? (Then one anchor per half is enough.)
expected = first.loc[ball["period_id"], "T"].to_numpy() + pd.to_timedelta((ball["N"] - first.loc[ball["period_id"], "N"].to_numpy()) / FPS, unit="s")
drift_ms = (ball["T"] - expected).dt.total_seconds().abs().max() * 1000
print(f"tracking: T = T_first + (N - N_first)/{FPS} within each half, max deviation {drift_ms:.1f} ms")
print(first.to_string(), "\n")

raw = pd.read_parquet(f"{bench}/unsynced/{match_id}.parquet")
gt = pd.read_parquet(f"{bench}/gt/{match_id}.parquet")
ev = raw.assign(gt_frame=gt["frame_id"])
ev["utc"] = ev["utc_timestamp"]
f0 = ev["period_id"].map(first["N"])
t0 = ev["period_id"].map(first["T"])
# DFL's KickOff events (the benchmark's first event of a half is not always the kick-off)
from football_tracking.sync.sportec_events import load_event_data  # noqa: E402
raw_ev = load_event_data(event_xml)
kickoffs = raw_ev[raw_ev["set_piece_type"] == "KickOff"].groupby("period_id")["utc_timestamp"].first()
print("KickOff events:", kickoffs.to_dict(), "\n")
kickoff_utc = ev["period_id"].map(kickoffs)

pred = {
    "kickoff": f0 + ((ev["utc"] - kickoff_utc).dt.total_seconds() * FPS).round(),
    "wallclock": f0 + ((ev["utc"] - t0).dt.total_seconds() * FPS).round(),
}
err_wc = pred["wallclock"] - ev["gt_frame"]
pred["wallclock+c"] = pred["wallclock"] - err_wc.groupby(ev["period_id"]).transform("median").round()

rows = []
for name, p in pred.items():
    err_s = (p - ev["gt_frame"]) / FPS
    for period, e in err_s.groupby(ev["period_id"]):
        rows.append({"method": name, "period": period, "median_error_s": e.median(),
                     "median_abs_s": e.abs().median(),
                     "within_0.08s_%": (e.abs() <= 2 / FPS).mean() * 100,
                     "within_0.5s_%": (e.abs() <= 0.5).mean() * 100,
                     "within_1s_%": (e.abs() <= 1).mean() * 100,
                     "p95_abs_s": e.abs().quantile(0.95)})
pd.set_option("display.width", 200)
print(f"{len(ev)} hand-timed events; error = predicted - true, in seconds (negative = event logged early)")
print(pd.DataFrame(rows).round(2).to_string(index=False))

e = (pred["wallclock+c"] - ev["gt_frame"]) / FPS
by_type = e.abs().groupby(ev["spadl_type"]).agg(["size", "median", lambda s: (s <= 0.5).mean() * 100])
by_type.columns = ["n", "median_abs_s", "within_0.5s_%"]
print("\nwallclock+c by event type:")
print(by_type.sort_values("n", ascending=False).round(2).head(10).to_string())
print(f"\nerror spread (wallclock+c): 5th-95th percentile {np.percentile(e, 5):.2f} .. {np.percentile(e, 95):.2f} s")
