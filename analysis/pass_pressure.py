"""Pressure on the passer: does it change success, choice, and the model? (7 matches)

usage: python analysis/pass_pressure.py <processed_dir> <outputs_dir> [<match_id> ...]

Reads <outputs_dir>/<match>/passes.parquet and, for the kick frames only,
<processed_dir>/<match>/positions.parquet and frames.parquet, then computes
with the pipeline's own functions (passes.py):

  time_to_pressure_s  fastest opponent's time to reach the ball at the kick
  control_at_passer   passing team's pitch control at the ball at the kick
  aerial              ball above 2 m at some point between kick and receive

1. Success vs pressure: completion and the model's expectation per band of
   time_to_pressure_s (and of nearest-opponent distance, for comparison).
2. Is pressure priced in? actual - expected per pressure band WITHIN bands of
   p_success: if pressed passes fall short of their p_success, the model
   misses pressure.
3. Does pressure change the choice? Pass length and target control per band.
4. Model test: logistic regressions on logit(control_at_target) plus each
   candidate, leave-one-match-out (fit on six matches, score the seventh).
   Rule: adopt only if held-out log loss AND AUC both improve on the
   pipeline's Platt model.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from football_tracking.passes import passing_team_control, time_to_pressure

proc, out = Path(sys.argv[1]), Path(sys.argv[2])
match_ids = sys.argv[3:] or sorted(p.name for p in out.iterdir() if (p / "passes.parquet").exists())
AERIAL_M = 2.0
T_CAP = 3.0  # beyond ~3 s nobody is pressing: cap the feature there

rows = []
for m in match_ids:
    p = pd.read_parquet(out / m / "passes.parquet")
    p = p.dropna(subset=["completed", "control_at_target", "receive_frame_id"]).reset_index(drop=True)
    kicks = p["kick_frame_id"].astype(int).unique().tolist()
    pos = pd.read_parquet(proc / m / "positions.parquet", filters=[("frame_id", "in", kicks)],
                          columns=["period_id", "frame_id", "player_id", "team", "x", "y", "vx", "vy"])
    p["time_to_pressure_s"] = time_to_pressure(p, pos)
    p["control_at_passer"] = passing_team_control(p, pos, "kick_frame_id", "start_x", "start_y")
    z = pd.read_parquet(proc / m / "frames.parquet", columns=["frame_id", "ball_z"]).set_index("frame_id")["ball_z"]
    p["peak_z"] = [z.loc[int(a):int(b)].max() for a, b in zip(p["kick_frame_id"], p["receive_frame_id"])]
    rows.append(p.assign(match=m))
    print(f"{m}: {len(p)} passes", flush=True)
d = pd.concat(rows, ignore_index=True).dropna(subset=["time_to_pressure_s", "control_at_passer"])
d["y"] = d["completed"].astype(bool).astype(float)
d["aerial"] = (d["peak_z"] > AERIAL_M).astype(float)
pd.set_option("display.width", 250)

print(f"\n{len(d)} labelled passes. time_to_pressure_s quantiles (5/25/50/75/95%):",
      np.round(d["time_to_pressure_s"].quantile([.05, .25, .5, .75, .95]).to_numpy(), 2))
print("correlation with nearest_opponent_m: %.2f" % d[["time_to_pressure_s", "nearest_opponent_m"]].corr().iloc[0, 1])

T_BANDS = [0, 1.0, 1.25, 1.5, 2.0, 99]
d["t_band"] = pd.cut(d["time_to_pressure_s"], T_BANDS, right=False)
d["p_band"] = pd.cut(d["p_success"], [0, .6, .8, .9, .95, 1])


def table(g):
    t = g.agg(n=("y", "size"), actual_pct=("y", "mean"), expected_pct=("p_success", "mean"))
    t[["actual_pct", "expected_pct"]] *= 100
    t["actual_minus_expected_pp"] = t["actual_pct"] - t["expected_pct"]
    return t.round(1)


print("\n1. success by time to pressure (s):")
print(table(d.groupby("t_band", observed=True)).to_string())

print("\n2. actual - expected (pp) by pressure WITHIN p_success bands (n in brackets):")
g = d.groupby(["p_band", "t_band"], observed=True)
cell = (g["y"].mean() - g["p_success"].mean()) * 100
n = g.size()
print(cell.round(1).astype(str).str.cat(" (" + n.astype(str) + ")").unstack("t_band").to_string())

print("\n3. pass choice by time to pressure:")
print(d.groupby("t_band", observed=True).agg(
    median_length_m=("length_m", "median"), aerial_pct=("aerial", "mean"),
    median_control_at_target=("control_at_target", "median"),
    median_control_at_passer=("control_at_passer", "median")).assign(aerial_pct=lambda t: t["aerial_pct"] * 100)
      .round(2).to_string())


# ---- 4. model test ---------------------------------------------------------
def logit(q):
    q = np.clip(q, 1e-6, 1 - 1e-6)
    return np.log(q / (1 - q))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def fit(X, y, ridge=1e-6):
    w = np.zeros(X.shape[1])
    for _ in range(100):
        s = sigmoid(X @ w)
        H = (X * (s * (1 - s))[:, None]).T @ X + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - s))
        w += step
        if np.abs(step).max() < 1e-10:
            break
    return w


def log_loss(y, s):
    s = np.clip(s, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(s) + (1 - y) * np.log(1 - s)))


def roc_auc(y, s):
    r = pd.Series(s).rank().to_numpy()
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


feat = {
    "target": logit(d["control_at_target"].to_numpy()),
    "pressure": np.minimum(d["time_to_pressure_s"].to_numpy(), T_CAP),
    "passer": logit(d["control_at_passer"].to_numpy()),
    "aerial": d["aerial"].to_numpy(),
}
feat["aerial_x_target"] = feat["aerial"] * feat["target"]
models = {
    "platt (pipeline)": ["target"],
    "+ pressure": ["target", "pressure"],
    "+ passer control": ["target", "passer"],
    "+ aerial": ["target", "aerial"],
    "+ aerial (own slope)": ["target", "aerial", "aerial_x_target"],
    "+ aerial + pressure": ["target", "aerial", "pressure"],
    "+ aerial (own slope) + pressure": ["target", "aerial", "aerial_x_target", "pressure"],
    "+ all": ["target", "aerial", "aerial_x_target", "pressure", "passer"],
}
y = d["y"].to_numpy()
pred = {k: np.empty(len(d)) for k in models}
per_match = []
for m in match_ids:
    test = (d["match"] == m).to_numpy()
    row = {"held_out": m}
    for k, cols in models.items():
        X = np.column_stack([feat[c] for c in cols] + [np.ones(len(d))])
        w = fit(X[~test], y[~test])
        pred[k][test] = sigmoid(X[test] @ w)
        row[k] = log_loss(y[test], pred[k][test])
    per_match.append(row)

print(f"\n4. held-out (leave-one-match-out), n = {len(y)}:")
base_ll, base_auc = log_loss(y, pred["platt (pipeline)"]), roc_auc(y, pred["platt (pipeline)"])
pm = pd.DataFrame(per_match)
for k in models:
    ll, auc = log_loss(y, pred[k]), roc_auc(y, pred[k])
    better = int((pm[k] < pm["platt (pipeline)"]).sum())
    print(f"  {k:32s} log loss {ll:.4f}  Brier {np.mean((pred[k] - y) ** 2):.4f}  AUC {auc:.4f}"
          f"  better in {better}/7 matches  adopt: {ll < base_ll and auc > base_auc}")

ref = "+ aerial (own slope)"
for k in ["+ aerial (own slope) + pressure", "+ all"]:
    print(f"  {k} vs {ref}: log loss {log_loss(y, pred[k]) - log_loss(y, pred[ref]):+.4f},"
          f" AUC {roc_auc(y, pred[k]) - roc_auc(y, pred[ref]):+.4f}, better in {int((pm[k] < pm[ref]).sum())}/7 matches")

for k in ["+ aerial (own slope)", "+ aerial (own slope) + pressure", "+ all"]:
    X = np.column_stack([feat[c] for c in models[k]] + [np.ones(len(d))])
    print(f"\nfitted on all matches, {k}: " + ", ".join(f"{c} {w:.3f}" for c, w in zip(models[k] + ["const"], fit(X, y))))

best = min(models, key=lambda k: log_loss(y, pred[k]))
d["resid_base"] = (y - pred["platt (pipeline)"]) * 100
d["resid_best"] = (y - pred[best]) * 100
print(f"\nheld-out actual - predicted (pp), pipeline vs '{best}':")
for col in ["t_band", "aerial"]:
    print(d.groupby(col, observed=True).agg(n=("y", "size"), base=("resid_base", "mean"), best=("resid_best", "mean"))
          .round(2).to_string(), "\n")
