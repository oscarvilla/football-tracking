"""Which law best predicts where an untouched ball goes? (7 matches)

usage: python analysis/ball_path_laws.py <processed_dir> <outputs_dir> [<match_id> ...]

Every pass starts from its measured state just after the kick
(passes.launch_velocity): the ball's mean position and velocity over the 6
frames after the kick's impulse, i.e. its state 0.14 s after the kick. Each
candidate law then moves the ball forward in steps of 0.01 s, and the
prediction is compared with the tracked ball 0.5, 1, 1.5, 2, 2.5 and 3 s
after the kick, while nobody has touched it yet (before the receive frame).

Height, for every law: a ball in the air falls under gravity (9.81 m/s^2);
when it comes down it stays on the ground (no bounce) and rolls.

Horizontal deceleration (m/s^2), v = horizontal speed:
  none      0: constant velocity. The baseline.
  exp       k * v, with k = 0.63 /s on the ground and 0.26 /s in the air:
            one number per state, the best single-exponential fit.
  table     the deceleration measured at each speed (analysis/ball_flight.py),
            linearly interpolated: one curve on the ground, one in the air.
  physics   air drag c * v^2 (c = 0.016 /m, measured in the air) plus, on
            the ground, the grass: 6 m/s^2 while the ball skids, 1 m/s^2 once
            it rolls; it rolls from 60% of the speed it had when it started
            moving along the ground (a hollow sphere struck without spin).
  module    the same physics as implemented in physics/ball.py (JAX,
            trapezoid steps), to check that the pipeline's code reproduces it.

The laws' numbers come from the deceleration measurements, not from
minimising this error, so the comparison is not tuned on its own score.
Error = horizontal distance between predicted and tracked ball (m); also
the signed error along the direction of travel (+ = predicted too far).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from football_tracking.passes import LAUNCH_WINDOW_FRAMES, launch_velocity
from football_tracking.physics.ball import STEP_S, ball_paths

FPS, G, DT = 25, 9.81, 0.01
HORIZON_FRAMES = [12, 25, 38, 50, 62, 75]  # ~0.5, 1, 1.5, 2, 2.5, 3 s after the kick
HORIZONS = [h / FPS for h in HORIZON_FRAMES]  # exact frame times
SPEEDS = np.arange(0, 26, 2.0)
# measured deceleration by speed (analysis/ball_flight.py); 0 at rest
GROUND_TABLE = np.array([0, 0.90, 1.36, 2.01, 4.70, 7.27, 8.15, 9.00, 9.98, 11.13, 12.34, 13.70, 14.16])
AIR_TABLE = np.array([0, 0.22, 0.53, 0.84, 1.19, 1.53, 1.84, 2.68, 4.02, 5.22, 6.75, 8.37, 10.36])
C_DRAG, SKID, ROLL, ROLL_FROM = 0.016, 6.0, 1.0, 0.6


def decel(law, v, on_ground, rolling):
    if law == "none":
        return np.zeros_like(v)
    if law == "exp":
        return np.where(on_ground, 0.63, 0.26) * v
    if law == "table":
        return np.where(on_ground, np.interp(v, SPEEDS, GROUND_TABLE), np.interp(v, SPEEDS, AIR_TABLE))
    drag = C_DRAG * v ** 2
    return drag + np.where(on_ground, np.where(rolling, ROLL, SKID), 0.0)


def simulate(law, xy, z, vxy, vz, t0, times):
    """Positions (n, len(times), 2) of n balls; state given at time t0 (s after the kick)."""
    xy, vxy, z, vz = xy.copy(), vxy.copy(), z.copy(), vz.copy()
    on_ground = (z <= 0.05) & (vz <= 0.5)
    z[on_ground], vz[on_ground] = 0.0, 0.0
    v_ground_start = np.where(on_ground, np.hypot(*vxy.T), np.nan)
    rolling = np.zeros(len(xy), bool)
    out = np.full((len(xy), len(times), 2), np.nan)
    t, i = t0, 0
    while i < len(times):
        if t >= times[i] - 1e-9:
            out[:, i] = xy
            i += 1
            continue
        v = np.hypot(*vxy.T)
        rolling |= on_ground & (v <= ROLL_FROM * v_ground_start)
        dv = np.minimum(decel(law, v, on_ground, rolling) * DT, v)
        unit = np.divide(vxy, v[:, None], out=np.zeros_like(vxy), where=v[:, None] > 0)
        vxy = vxy - unit * dv[:, None]
        xy = xy + vxy * DT
        air = ~on_ground
        vz = np.where(air, vz - G * DT, 0.0)
        z = np.where(air, z + vz * DT, 0.0)
        landed = air & (z <= 0)
        if landed.any():
            on_ground |= landed
            z[landed], vz[landed] = 0.0, 0.0
            v_ground_start = np.where(landed, np.hypot(*vxy.T), v_ground_start)
        t += DT
    return out


rows = []
proc, out = Path(sys.argv[1]), Path(sys.argv[2])
match_ids = sys.argv[3:] or sorted(p.name for p in out.iterdir() if (p / "passes.parquet").exists())
for m in match_ids:
    p = pd.read_parquet(out / m / "passes.parquet").dropna(subset=["kick_frame_id", "receive_frame_id"])
    frames = pd.read_parquet(proc / m / "frames.parquet", columns=["frame_id", "ball_x", "ball_y", "ball_z"])
    p = p.join(launch_velocity(p, frames)).dropna(subset=["launch_vx"]).reset_index(drop=True)
    f = frames.set_index("frame_id").sort_index()
    L = p["launch_frame_id"].astype(int).to_numpy()
    R = p["receive_frame_id"].astype(int).to_numpy()
    # state at the middle of the launch window: mean position (the fitted line's value there)
    last = np.minimum(L + LAUNCH_WINDOW_FRAMES, R - 1)
    ref = np.array([f.loc[a + 1:b, ["ball_x", "ball_y", "ball_z"]].mean().to_numpy() for a, b in zip(L, last)])
    t0 = ((L + 1 + last) / 2 - L) / FPS
    vz0 = p["launch_vz"].to_numpy()
    vz_ref = np.where(vz0 > 0.5, vz0 - G * t0, 0.0)  # in flight: gravity since the kick
    vxy = p[["launch_vx", "launch_vy"]].to_numpy()
    lofted = (p["peak_ball_z_m"] > 2).to_numpy()
    for law in ["none", "exp", "table", "physics", "module"]:
        # each pass has its own t0 (shorter window before an early touch): one run per distinct t0
        pred = np.full((len(p), len(HORIZONS), 2), np.nan)
        for t in np.unique(t0):
            s = t0 == t
            if law == "module":
                path, _ = ball_paths(ref[s, :2], ref[s, 2], vxy[s], vz_ref[s], int(3.2 / STEP_S))
                k = (np.array(HORIZONS) - t) / STEP_S  # fractional step index: interpolate
                lo = np.floor(k).astype(int)
                w = (k - lo)[None, :, None]
                path = np.asarray(path)
                pred[s] = path[:, lo] * (1 - w) + path[:, lo + 1] * w
            else:
                pred[s] = simulate(law, ref[s, :2], ref[s, 2], vxy[s], vz_ref[s], t, HORIZONS)
        for j, (h, hf) in enumerate(zip(HORIZONS, HORIZON_FRAMES)):
            fid = L + hf
            ok = fid < R - 1
            if not ok.any():
                continue
            truth = f.loc[fid[ok], ["ball_x", "ball_y"]].to_numpy()
            err = pred[ok, j] - truth
            unit = vxy[ok] / np.linalg.norm(vxy[ok], axis=1, keepdims=True)
            rows.append(pd.DataFrame({"match": m, "law": law, "horizon_s": round(h, 2), "lofted": lofted[ok],
                                      "err_m": np.hypot(*err.T), "along_m": (err * unit).sum(1)}))
    print(f"{m}: {len(p)} passes", flush=True)

d = pd.concat(rows, ignore_index=True)
d["kind"] = np.where(d["lofted"], "lofted", "ground")
pd.set_option("display.width", 250)
for kind, g in d.groupby("kind"):
    t = g.groupby(["horizon_s", "law"]).agg(n=("err_m", "size"), median_err=("err_m", "median"),
                                            p90_err=("err_m", lambda s: s.quantile(.9)),
                                            median_along=("along_m", "median"))
    print(f"\n{kind} passes: error (m) by horizon after the kick")
    print(t.round(2).unstack("law").to_string())
print("\nper match, median error over all horizons and passes:")
print(d.groupby(["match", "law"])["err_m"].median().unstack().round(2).to_string())
