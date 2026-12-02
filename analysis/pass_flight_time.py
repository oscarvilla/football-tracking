"""Does the ball's flight time improve the pass model? (synced passes, 7 matches)

usage: python analysis/pass_flight_time.py <processed_dir> <outputs_dir> [<match_id> ...]

The pipeline's control_at_target asks "who reaches the target first?" as if
the ball were already there. A long ball takes ~3 s to land, and any player
who reaches the spot before it does still has to wait for it. So a player's
effective arrival is

    arrival_i = max(tti_i, t_ball),   t_ball = pass length / v_ball

and the usual logistic (SIGMA_TIME) and team normalisation follow. Players who
all beat the ball tie: they contest it on equal terms, which is the point.

A softer form keeps tti as it is and starts the logistic from
max(earliest tti, t_ball) instead of the earliest tti: players who beat the
ball saturate towards weight 1 (closer still counts a little more) instead of
tying exactly; when the ball beats everyone it is the plain model.

Candidates: no ball term (the pipeline), and both forms with v_ball from a grid.
Each is scored with leave-one-match-out: on each held-out match, v_ball AND the
Platt calibration are chosen on the other matches only (nested), so the
comparison is not flattered by tuning on the scored passes.

Reads <outputs_dir>/<match>/passes.parquet (kick frame, target, label) and
only the kick frames of <processed_dir>/<match>/positions.parquet.
"""
import sys
from pathlib import Path

import jax
import numpy as np
import pandas as pd

from football_tracking.physics.kinematics import time_to_intercept
from football_tracking.physics.pitch_control import SIGMA_TIME
from football_tracking.space_control import player_batches

proc, out = Path(sys.argv[1]), Path(sys.argv[2])
match_ids = sys.argv[3:] or sorted(p.name for p in out.iterdir() if (p / "passes.parquet").exists())
V_GRID = [8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 25.0]


@jax.jit
def _tti(points, batch):
    """(n_passes, n_slots) time to intercept: every player slot to its pass's target."""
    return jax.vmap(lambda q, b: jax.vmap(time_to_intercept, in_axes=(None, 0))(q, b))(points, batch)


def control(tti, valid, is_home, passing_home, t_ball, soft=False):
    """Passing team's control with the ball's arrival t_ball; t_ball=0 is the plain model.

    hard: arrival = max(tti, t_ball), logistic from the earliest arrival.
    soft: tti unchanged, logistic from max(earliest tti, t_ball): those who
          beat the ball saturate towards weight 1 instead of tying exactly."""
    tti = np.where(valid, tti, np.inf)
    if soft:
        ref = np.maximum(tti.min(axis=1), t_ball)[:, None]
        z = (tti - ref) / SIGMA_TIME
    else:
        arrive = np.maximum(tti, t_ball[:, None])
        z = (arrive - arrive.min(axis=1, keepdims=True)) / SIGMA_TIME
    w = np.where(valid, 1 / (1 + np.exp(np.where(valid, z, 0.0))), 0.0)
    home = (w * is_home).sum(1) / (w.sum(1) + 1e-9)
    return np.where(passing_home, home, 1 - home)


rows = []
for m in match_ids:
    p = pd.read_parquet(out / m / "passes.parquet")
    p = p.dropna(subset=["completed", "control_at_target", "length_m"]).reset_index(drop=True)
    frames = p["kick_frame_id"].astype(int).unique().tolist()
    pos = pd.read_parquet(proc / m / "positions.parquet", filters=[("frame_id", "in", frames)],
                          columns=["period_id", "frame_id", "player_id", "team", "x", "y", "vx", "vy"])
    batch, _ = player_batches(pos, pd.DataFrame({"period_id": p["period_id"], "frame_id": p["kick_frame_id"].astype(int)}))
    tti = np.asarray(_tti(p[["end_x", "end_y"]].to_numpy(np.float32), batch), dtype=float)
    valid, is_home = np.asarray(batch.valid), np.asarray(batch.team_id) == 0
    passing_home = (p["team"] == "home").to_numpy()
    plain = control(tti, valid, is_home, passing_home, np.zeros(len(p)))
    assert np.allclose(plain, p["control_at_target"], atol=1e-3), "plain variant must reproduce the pipeline"
    d = pd.DataFrame({"match": m, "y": p["completed"].astype(bool).astype(float), "length_m": p["length_m"], "v0": plain})
    for v in V_GRID:
        d[f"v{v:g}"] = control(tti, valid, is_home, passing_home, p["length_m"].to_numpy() / v)
        d[f"s{v:g}"] = control(tti, valid, is_home, passing_home, p["length_m"].to_numpy() / v, soft=True)
    rows.append(d)
    print(f"{m}: {len(p)} passes", flush=True)
data = pd.concat(rows, ignore_index=True)
variants = ["v0"] + [f"v{v:g}" for v in V_GRID] + [f"s{v:g}" for v in V_GRID]
FAMILIES = {"hard": [f"v{v:g}" for v in V_GRID], "soft": [f"s{v:g}" for v in V_GRID]}


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def logit(q):
    q = np.clip(q, 1e-6, 1 - 1e-6)
    return np.log(q / (1 - q))


def log_loss(y, s):
    s = np.clip(s, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(s) + (1 - y) * np.log(1 - s)))


def platt(z, y):
    a, b = 1.0, 0.0
    X = np.column_stack([z, np.ones_like(z)])
    for _ in range(50):
        s = sigmoid(a * z + b)
        a, b = np.array([a, b]) + np.linalg.solve((X * (s * (1 - s))[:, None]).T @ X, X.T @ (y - s))
    return a, b


def roc_auc(y, s):
    r = pd.Series(s).rank().to_numpy()
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# Held-out predictions: every fixed variant (Platt refitted per fold) + "nested" (v chosen per fold).
pred = {k: np.empty(len(data)) for k in variants + list(FAMILIES)}
folds = []
for m in match_ids:
    test = (data["match"] == m).to_numpy()
    y_tr = data.loc[~test, "y"].to_numpy()
    fits, train_ll = {}, {}
    for k in variants:
        a, b = platt(logit(data.loc[~test, k].to_numpy()), y_tr)
        fits[k] = (a, b)
        train_ll[k] = log_loss(y_tr, sigmoid(a * logit(data.loc[~test, k].to_numpy()) + b))
        pred[k][test] = sigmoid(a * logit(data.loc[test, k].to_numpy()) + b)
    y = data.loc[test, "y"].to_numpy()
    row = {"held_out": m, "n": int(test.sum()), "auc_v0": roc_auc(y, data.loc[test, "v0"].to_numpy()),
           "ll_v0": log_loss(y, pred["v0"][test])}
    for fam, ks in FAMILIES.items():
        best = min(ks, key=train_ll.get)
        pred[fam][test] = pred[best][test]
        row |= {f"{fam}_v": best, f"auc_{fam}": roc_auc(y, data.loc[test, best].to_numpy()),
                f"ll_{fam}": log_loss(y, pred[fam][test])}
    folds.append(row)

pd.set_option("display.width", 250)
print("\nper held-out match (hard/soft: v_ball and Platt chosen on the other matches):")
print(pd.DataFrame(folds).round(4).to_string(index=False))
y = data["y"].to_numpy()
print(f"\npooled over held-out passes (n = {len(y)}), Platt refitted per fold:")
for k in variants + list(FAMILIES):
    auc = roc_auc(y, data[k].to_numpy()) if k in data else roc_auc(y, pred[k])
    print(f"  {k:7s} log loss {log_loss(y, pred[k]):.4f}   Brier {np.mean((pred[k] - y) ** 2):.4f}   pooled AUC {auc:.4f}")

for k in ["v0", folds[0]["hard_v"], folds[0]["soft_v"]]:
    a, b = platt(logit(data[k].to_numpy()), y)
    print(f"\nfitted on all matches, {k}: platt a = {a:.3f}, b = {b:.3f}")
by_len = pd.DataFrame({"len": pd.cut(data["length_m"], [0, 10, 20, 30, 45, 120]), "y": y,
                       **{f"resid_{k}": (y - pred[k]) * 100 for k in ["v0", *FAMILIES]}})
print("\nby pass length: resid = actual - predicted (pp), held-out")
print(by_len.groupby("len", observed=True).agg(n=("y", "size"), actual_pct=("y", "mean"),
                                               **{c: (c, "mean") for c in by_len if c.startswith("resid")})
      .assign(actual_pct=lambda t: t["actual_pct"] * 100).round(2).to_string())
