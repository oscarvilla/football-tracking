"""Which recalibration of pitch control generalises across matches? (synced passes)

usage: python analysis/pass_calibration_multi.py <outputs_dir> [<match_id> ...]

Reads <outputs_dir>/<match>/passes.parquet (written by the pipeline at 25 fps)
and scores pass probabilities with leave-one-match-out cross-validation: each
candidate is fitted on the other matches and scored on the held-out one, so a
model never sees the passes it is judged on.

Candidates for p = the passing team's control at the target:
  raw        p as it is
  fixed      sigmoid(logit(p) + 1.275): the original project's bias, fitted on
             unsynced passes (the pipeline's p_success before Platt)
  bias       sigmoid(logit(p) + b), b refitted on the other synced matches
  platt      sigmoid(a * logit(p) + b), slope and shift refitted

Metrics: log loss (lower is better; 0.693 = coin flip) and Brier score (mean
squared error of the probability), pooled over all held-out passes; ROC-AUC
per match (a monotonic recalibration cannot change it).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from football_tracking.physics.recalibration import PASS_RECALIBRATION_BIAS

out_dir = Path(sys.argv[1])
match_ids = sys.argv[2:] or sorted(p.name for p in out_dir.iterdir() if (p / "passes.parquet").exists())

frames = []
for m in match_ids:
    p = pd.read_parquet(out_dir / m / "passes.parquet", columns=["completed", "control_at_target", "length_m"])
    p = p.dropna(subset=["completed", "control_at_target"])
    frames.append(p.assign(match=m, y=p["completed"].astype(bool).astype(float)))
data = pd.concat(frames, ignore_index=True)
q = np.clip(data["control_at_target"].to_numpy(), 1e-6, 1 - 1e-6)
data["z"] = np.log(q / (1 - q))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def log_loss(y, s):
    s = np.clip(s, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(s) + (1 - y) * np.log(1 - s)))


def fit(z, y, slope: bool):
    """Maximum likelihood for sigmoid(a*z + b) (a fixed at 1 unless slope), by Newton's method."""
    a, b = 1.0, 0.0
    for _ in range(50):
        s = sigmoid(a * z + b)
        w = s * (1 - s)
        if slope:
            X = np.column_stack([z, np.ones_like(z)])
            g = X.T @ (y - s)
            H = (X * w[:, None]).T @ X
            a, b = np.array([a, b]) + np.linalg.solve(H, g)
        else:
            b += np.sum(y - s) / np.sum(w)
    return a, b


def roc_auc(y, s):
    r = pd.Series(s).rank().to_numpy()
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


preds = {k: np.empty(len(data)) for k in ["raw", "fixed", "bias", "platt"]}
folds = []
for m in match_ids:
    test = (data["match"] == m).to_numpy()
    z_tr, y_tr = data.loc[~test, "z"].to_numpy(), data.loc[~test, "y"].to_numpy()
    _, b = fit(z_tr, y_tr, slope=False)
    a2, b2 = fit(z_tr, y_tr, slope=True)
    z = data.loc[test, "z"].to_numpy()
    preds["raw"][test] = sigmoid(z)
    preds["fixed"][test] = sigmoid(z + PASS_RECALIBRATION_BIAS)
    preds["bias"][test] = sigmoid(z + b)
    preds["platt"][test] = sigmoid(a2 * z + b2)
    y = data.loc[test, "y"].to_numpy()
    folds.append({"held_out": m, "n": int(test.sum()), "completion_%": y.mean() * 100,
                  "auc": roc_auc(y, z), "bias_b": b, "platt_a": a2, "platt_b": b2,
                  **{f"ll_{k}": log_loss(y, v[test]) for k, v in preds.items()}})

pd.set_option("display.width", 250)
print(pd.DataFrame(folds).round(3).to_string(index=False))
y = data["y"].to_numpy()
print("\npooled over held-out passes (n = %d):" % len(y))
for k, v in preds.items():
    print(f"  {k:6s} log loss {log_loss(y, v):.4f}   Brier {np.mean((v - y) ** 2):.4f}   mean predicted {v.mean() * 100:.1f}%"
          f"   (actual {y.mean() * 100:.1f}%)")
a_all, b_all = fit(data["z"].to_numpy(), y, slope=True)
_, b_only = fit(data["z"].to_numpy(), y, slope=False)
print(f"\nfitted on all matches: bias-only b = {b_only:.3f};  platt a = {a_all:.3f}, b = {b_all:.3f}")

# Reliability of the best candidate, pooled.
best = min(["fixed", "bias", "platt"], key=lambda k: log_loss(y, preds[k]))
rel = pd.DataFrame({"bin": pd.cut(preds[best], [0, .3, .5, .7, .8, .9, .95, 1]), "p": preds[best], "y": y})
rel = rel.groupby("bin", observed=True).agg(n=("y", "size"), predicted_pct=("p", "mean"), actual_pct=("y", "mean"))
rel[["predicted_pct", "actual_pct"]] *= 100
print(f"\nreliability of '{best}' (held-out predictions):")
print(rel.round(1).to_string())

# Does the miss depend on pass length (the model has no ball flight time)?
data["resid_pp"] = (y - preds[best]) * 100
by_len = data.groupby(pd.cut(data["length_m"], [0, 10, 20, 30, 45, 120]), observed=True).agg(
    n=("y", "size"), actual_pct=("y", "mean"), resid_pp=("resid_pp", "mean"))
by_len["actual_pct"] *= 100
print(f"\nby pass length ('{best}'): resid = actual - predicted, percentage points")
print(by_len.round(1).to_string())
