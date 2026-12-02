# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/ (copy in LICENSE-MPL-2.0).
#
# Copied from ELASTIC (Kim et al., CIKM 2026), https://github.com/hyunsungkim-ds/elastic
# commit e245224, tools/match_data.py. Changes: the MatchData methods
# calculate_tracking_datetimes and format_tracking_for_syncer became module
# functions; `self.tracking`, `self.events` and `self.fps` became parameters.

"""Wide tracking -> ELASTIC's long tracking input, with its own speed and acceleration.

ELASTIC computes velocities with a Savitzky-Golay filter (window 15 frames,
then 9 for acceleration), not with our transform.add_kinematics. We keep its
version so the candidate frames and scores are exactly those the method was
tuned and benchmarked with.

`utc_timestamp` of a frame = the half's first event (the kick-off) + the
frame's time since the half's first frame. Only used to put events into the
right episode, so its ~1-2 s error is tolerated by design.
"""

import fnmatch
from datetime import timedelta

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


def calculate_tracking_datetimes(events: pd.DataFrame, tracking: pd.DataFrame, fps=25) -> pd.DataFrame:
    assert "timestamp" in tracking.columns  # in seconds
    tracking = tracking.copy()

    if "frame_id" not in tracking.columns:
        tracking["frame_id"] = (tracking["timestamp"] * fps).round().astype(int)
        max_frame_p1 = tracking.loc[tracking["period_id"] == 1, "frame_id"].max()
        tracking.loc[tracking["period_id"] == 2, "frame_id"] += max_frame_p1 + 1

    def utc_timestamp(t: float, offset: np.datetime64) -> np.datetime64:
        return offset + timedelta(seconds=t)

    if events is not None:
        tracking["utc_timestamp"] = pd.NaT
        for i in events["period_id"].unique():
            offset = events[events["period_id"] == i]["utc_timestamp"].iloc[0]
            period_tracking = tracking[tracking["period_id"] == i]
            period_ts = period_tracking["timestamp"].apply(utc_timestamp, args=(offset,))
            tracking.loc[period_ts.index, "utc_timestamp"] = period_ts

    return tracking


def format_tracking_for_syncer(tracking: pd.DataFrame, events: pd.DataFrame, fps: float = 25, margin: int = 0) -> pd.DataFrame:
    """Long-format tracking of in-play frames for the syncers.

    margin > 0 additionally keeps dead-ball frames within ``margin`` frames of an in-play frame,
    so that the Biermann syncer can score frames at episode boundaries such as set-piece kicks.
    """
    tracking = tracking.copy()

    if "frame_id" not in tracking.columns or "utc_timestamp" not in tracking.columns:
        tracking = calculate_tracking_datetimes(events, tracking, fps)

    home_players = [c[:-2] for c in tracking.columns if fnmatch.fnmatch(c, "home_*_x")]
    away_players = [c[:-2] for c in tracking.columns if fnmatch.fnmatch(c, "away_*_x")]
    objects = home_players + away_players + ["ball"]
    tracking_list = []

    for p in objects:
        object_tracking = tracking[["frame_id", "period_id", "timestamp", "utc_timestamp", "ball_state"]].copy()

        if p == "ball":
            object_tracking["player_id"] = None
            object_tracking["ball"] = True
        else:
            object_tracking["player_id"] = p
            object_tracking["ball"] = False

        object_tracking["x"] = tracking[f"{p}_x"].values.round(2)
        object_tracking["y"] = tracking[f"{p}_y"].values.round(2)
        object_tracking["z"] = tracking["ball_z"].values.round(2) if p == "ball" else np.nan

        for i in object_tracking["period_id"].unique():
            period_tracking = object_tracking[object_tracking["period_id"] == i].dropna(subset=["x"]).copy()
            if not period_tracking.empty:
                vx = savgol_filter(np.diff(period_tracking["x"].values) * fps, window_length=15, polyorder=2)
                vy = savgol_filter(np.diff(period_tracking["y"].values) * fps, window_length=15, polyorder=2)
                speed = np.sqrt(vx**2 + vy**2)
                period_tracking.loc[period_tracking.index[1:], "speed"] = speed
                period_tracking["speed"] = period_tracking["speed"].bfill()

                accel = savgol_filter(np.diff(speed) * fps, window_length=9, polyorder=2)
                period_tracking.loc[period_tracking.index[1:-1], "accel_s"] = accel
                period_tracking["accel_s"] = period_tracking["accel_s"].bfill().ffill()

                ax = savgol_filter(np.diff(vx) * fps, window_length=9, polyorder=2)
                ay = savgol_filter(np.diff(vy) * fps, window_length=9, polyorder=2)
                period_tracking.loc[period_tracking.index[1:-1], "accel_v"] = np.sqrt(ax**2 + ay**2)
                period_tracking["accel_v"] = period_tracking["accel_v"].bfill().ffill()
                tracking_list.append(period_tracking)

    out = pd.concat(tracking_list, ignore_index=True)
    if margin:
        states = out[["frame_id", "period_id", "ball_state"]].drop_duplicates("frame_id").sort_values("frame_id")
        keep = states.groupby("period_id")["ball_state"].transform(
            lambda s: (s == "alive").astype(float).rolling(2 * margin + 1, center=True, min_periods=1).max() > 0
        )
        out = out[out["frame_id"].isin(states.loc[keep.values, "frame_id"])]
    else:
        out = out[out["ball_state"] == "alive"]
    out = out.drop("ball_state", axis=1).reset_index(drop=True)
    return out.astype({"period_id": int, "z": float})
