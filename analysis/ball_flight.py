"""How does the ball travel after a pass? Launch, rolling and flight, from tracking.

usage: python analysis/ball_flight.py <processed_dir> <outputs_dir> [<match_id> ...]

The trajectory model (where would the ball have gone if nobody touched it?)
needs these facts, measured here on every synced pass of the 7 matches:

0. Launch velocity per pass, with the pipeline's passes.launch_velocity:
   speed and elevation for ground and lofted passes, and how the speed
   grows with the length the passer chose.
1. Launch. Ball speed frame by frame, aligned on the synced kick frame: is
   the kick frame the moment of contact, and how fast does the ball leave?
2. Rolling. For passes that stay on the ground (peak height <= 0.5 m), the
   deceleration as a function of speed, between the kick and the reception.
   The shape says which physics applies: a constant (rolling friction), one
   proportional to v (linear damping), or to v^2 (air drag). A least-squares
   fit of  decel = a + b*v + c*v^2  over speed bins gives the numbers.
3. Flight. For lofted passes (peak > 2 m): does the tracked height follow a
   parabola with g = 9.81 m/s^2 until the first bounce? And how fast does the
   ball slow down horizontally while in the air?

Velocities come from positions smoothed over 5 frames (0.2 s), then central
differences; accelerations from central differences of the smoothed speed
over +-3 frames. Together they reach 6 frames either side, so frames within
7 of the kick, the reception or the landing are dropped: contact never
counts as deceleration.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from football_tracking.passes import launch_velocity

FPS = 25
proc, out = Path(sys.argv[1]), Path(sys.argv[2])
match_ids = sys.argv[3:] or sorted(p.name for p in out.iterdir() if (p / "passes.parquet").exists())

launch_rows, roll, air, parabolas, launches = [], [], [], [], []
for m in match_ids:
    p = pd.read_parquet(out / m / "passes.parquet").dropna(subset=["kick_frame_id", "receive_frame_id"])
    fr = pd.read_parquet(proc / m / "frames.parquet", columns=["frame_id", "ball_x", "ball_y", "ball_z"])
    launches.append(p.join(launch_velocity(p, fr.reset_index())))
    fr = fr.set_index("frame_id").sort_index()
    sm = fr.rolling(5, center=True).mean()
    v = sm.diff().shift(-1).add(sm.diff()).div(2) * FPS  # central difference of smoothed position
    spd = np.hypot(v["ball_x"], v["ball_y"])
    acc = (spd.shift(-3) - spd.shift(3)) / (6 / FPS)
    raw_spd = np.hypot(fr["ball_x"].diff(), fr["ball_y"].diff()) * FPS
    for k, r, peak in zip(p["kick_frame_id"].astype(int), p["receive_frame_id"].astype(int), p["peak_ball_z_m"]):
        for off in range(-3, 9):
            if k + off <= r and k + off in raw_spd.index:
                launch_rows.append((off, raw_spd.at[k + off], peak > 2))
        seg = slice(k + 7, r - 7)
        if r - k < 20:
            continue
        if peak <= 0.5:
            roll.append(pd.DataFrame({"v": spd.loc[seg], "a": acc.loc[seg]}))
        elif peak > 2:
            z = fr["ball_z"].loc[k:r]
            top = z.idxmax()
            after = z.loc[top:]
            land = after[after < 0.3].index.min() if (after < 0.3).any() else None
            if land is not None and land - k >= 15:
                t = (z.loc[k + 1:land].index - k) / FPS
                c2, c1, c0 = np.polyfit(t, z.loc[k + 1:land].to_numpy(), 2)
                parabolas.append({"g": -2 * c2, "vz0": c1, "flight_s": (land - k) / FPS, "peak_m": peak})
                air.append(pd.DataFrame({"v": spd.loc[k + 7:land - 7], "a": acc.loc[k + 7:land - 7]}))
    print(f"{m}: {len(p)} passes", flush=True)

pd.set_option("display.width", 200)
Lv = pd.concat(launches)
Lv["kind"] = np.where(Lv["peak_ball_z_m"] > 2, "lofted (> 2 m)", "ground (<= 2 m)")
print(f"\n0. launch velocity (passes.launch_velocity), {Lv['launch_speed_ms'].notna().sum():,} of {len(Lv):,} passes:")
print("   launch frame - synced kick frame:", (Lv["launch_frame_id"] - Lv["kick_frame_id"]).value_counts().sort_index().to_dict())
q = Lv.groupby("kind").agg(n=("launch_speed_ms", "count"), speed_median=("launch_speed_ms", "median"),
                           speed_p90=("launch_speed_ms", lambda s: s.quantile(.9)),
                           elevation_median=("launch_elevation_deg", "median"),
                           elevation_p10=("launch_elevation_deg", lambda s: s.quantile(.1)),
                           elevation_p90=("launch_elevation_deg", lambda s: s.quantile(.9)))
print(q.round(1).to_string())
print("   ground passes: median launch speed by length:")
gnd = Lv[Lv["peak_ball_z_m"] <= 2]
print(gnd.groupby(pd.cut(gnd["length_m"], [0, 10, 20, 30, 45, 120]), observed=True)["launch_speed_ms"].median().round(1).to_dict())
L = pd.DataFrame(launch_rows, columns=["off", "speed", "aerial"])
print("\n1. raw ball speed (m/s) around the synced kick frame, median per frame offset:")
print(L.groupby(["off", "aerial"])["speed"].median().unstack().round(2).rename(columns={False: "ground", True: "aerial"})
      .T.to_string())


def law(df, label):
    df = pd.concat(df).dropna()
    df = df[(df["v"] > 1) & (df["v"] < 30)]
    b = df.groupby(pd.cut(df["v"], np.arange(1, 31, 2)), observed=True)["a"].agg(["median", "size"])
    b = b[b["size"] >= 50]
    mid = np.array([iv.mid for iv in b.index])
    decel = -b["median"].to_numpy()
    w = np.sqrt(b["size"].to_numpy())
    X = np.column_stack([np.ones_like(mid), mid, mid ** 2])
    coef = np.linalg.lstsq(X * w[:, None], decel * w, rcond=None)[0]
    Xe = np.column_stack([mid])  # pure linear damping: decel = k * v
    k = float(np.linalg.lstsq(Xe * w[:, None], decel * w, rcond=None)[0][0])
    print(f"\n{label}: deceleration (m/s^2) by speed, {len(df):,} frames")
    print(pd.DataFrame({"speed_m_s": mid, "decel": decel, "n": b["size"].to_numpy(),
                        "fit_a+bv+cv2": X @ coef, "fit_k*v": k * mid}).round(2).to_string(index=False))
    print(f"   decel = {coef[0]:.3f} + {coef[1]:.4f} v + {coef[2]:.5f} v^2      or      decel = {k:.4f} v"
          f"   (time constant 1/k = {1 / k:.2f} s)")
    return coef, k


print("\n2. ROLLING (peak <= 0.5 m)")
law(roll, "rolling")
print("\n3. FLIGHT (peak > 2 m, kick to first landing)")
law(air, "horizontal, in the air")
P = pd.DataFrame(parabolas)
print(f"\nparabola fits of the height, {len(P)} lofted passes: fitted g median {P['g'].median():.2f} m/s^2 "
      f"(IQR {P['g'].quantile(.25):.2f}-{P['g'].quantile(.75):.2f}); launch vz median {P['vz0'].median():.1f} m/s; "
      f"flight {P['flight_s'].median():.2f} s")
