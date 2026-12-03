"""Step 3b: calibrate and validate the pass probability judged at the kick.

usage: python analysis/pass_model_kick.py <processed_dir> <outputs_dir> [<match_id> ...]

For every synced pass, the first-touch model (passes.first_touch_at_kick)
gives the chance that a teammate or an opponent controls the ball first,
from what is known when it is struck. The score is
    q = p_teammate_first / (p_teammate_first + p_opponent_first),
the chance a teammate gets it if someone does: the label (completed vs
intercepted) leaves out passes that went out. Platt scaling turns q into a
probability: sigmoid(a * logit(q) + b).

Everything is leave-one-match-out: each held-out match is scored by a model
fitted on the other six. Three rules, fixed before running this:

  1. Spearman's parameters (sigma 0.45 s, rate 4.3 /s, reach 2.5 m) are
     replaced by the grid's best only if, held out, log loss improves by at
     least 1%, AUC does not fall, and log loss is lower in at least 5 of 7
     matches. In each fold the grid point is chosen on the six training
     matches alone.
  2. The physics model is kept only if it beats a plain before-the-kick
     baseline by the same 1% of log loss, at least +0.005 AUC, in at least
     5 of 7 matches. The baseline is a logistic regression on launch speed,
     launch elevation, how forward the launch points, where the pass starts
     (up the pitch, distance from the centre line) and time to pressure.
  3. A second calibration curve for lofted balls (predicted peak above 2 m,
     from the launch) only if it passes rule 1's test against one curve.

For information, not a rule: physics and baseline features in one logistic
regression; the pass direction at the launch (forward / sideways / backward,
45 degrees) as a shift on top of the two curves, to see whether pressers
easing off backward passes is worth modelling; and the current model
(control where the ball ended) for scale.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from football_tracking.config import AERIAL_HEIGHT_M
from football_tracking.passes import PATH_HORIZON_S, launch_velocity, path_start
from football_tracking.physics.ball import STEP_S, ball_paths
from football_tracking.physics.first_touch import RATE, REACH_M, SIGMA_ARRIVAL_S, first_touches
from football_tracking.space_control import TEAM_ID, player_batches, slot_player_ids

HALF_L, HALF_W = 52.5, 34.0
SPEARMAN = (SIGMA_ARRIVAL_S, RATE, REACH_M)
# rate first ran up to 9 /s, which every fold chose: the grid was widened until the optimum was inside it
GRID = [(s, r, h) for s in (0.30, 0.45, 0.60) for r in (2.0, 3.0, 4.3, 6.0, 9.0, 13.0, 20.0, 30.0)
        for h in (2.0, 2.5, 3.0)]
MIN_GAIN = 0.01        # rule 1-3: held-out log loss at least 1% lower
MIN_AUC_GAIN = 0.005   # rule 2
MIN_MATCHES = 5        # of 7


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def log_loss(y, s):
    s = np.clip(s, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(s) + (1 - y) * np.log(1 - s)))


def roc_auc(y, s):
    r = pd.Series(s).rank().to_numpy()
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fit_logistic(X, y, ridge=1e-6):
    """Maximum-likelihood logistic regression with an intercept (Newton's method)."""
    X = np.column_stack([X, np.ones(len(X))])
    w = np.zeros(X.shape[1])
    for _ in range(50):
        s = sigmoid(X @ w)
        H = (X * (s * (1 - s))[:, None]).T @ X + ridge * np.eye(len(w))
        step = np.linalg.solve(H, X.T @ (y - s) - ridge * w)
        w += step
        if np.abs(step).max() < 1e-9:
            break
    return w


def predict(w, X):
    return sigmoid(np.column_stack([X, np.ones(len(X))]) @ w)


# ---- inputs per match: everything that does not depend on sigma, rate, reach
proc, out = Path(sys.argv[1]), Path(sys.argv[2])
match_ids = sys.argv[3:] or sorted(p.name for p in out.iterdir() if (p / "passes.parquet").exists())
n_steps = int(round(PATH_HORIZON_S / STEP_S))
inputs, tables = {}, []
for m in match_ids:
    p = pd.read_parquet(out / m / "passes.parquet").dropna(subset=["kick_frame_id"]).reset_index(drop=True)
    frames = pd.read_parquet(proc / m / "frames.parquet", columns=["frame_id", "ball_x", "ball_y", "ball_z"])
    p = p.drop(columns=[c for c in p.columns if c.startswith("launch_")]).join(launch_velocity(p, frames))
    st = path_start(p, frames)
    ok = st["t0_s"].notna().to_numpy()
    p, st = p[ok].reset_index(drop=True), st[ok].reset_index(drop=True)
    keys = pd.DataFrame({"period_id": p["period_id"], "frame_id": p["launch_frame_id"].astype(int)})
    pos = pd.read_parquet(proc / m / "positions.parquet", columns=["period_id", "frame_id", "player_id", "team", "x", "y", "vx", "vy"],
                          filters=[("frame_id", "in", keys["frame_id"].unique().tolist())])
    batch, _ = player_batches(pos, keys)
    ids = slot_player_ids(pos, keys)
    f32 = np.float32
    path_xy, path_z = ball_paths(st[["x", "y"]].to_numpy(f32), st["z"].to_numpy(f32), st[["vx", "vy"]].to_numpy(f32),
                                 st["vz"].to_numpy(f32), n_steps)
    mine = np.asarray(batch.team_id) == p["team"].map(TEAM_ID).to_numpy()[:, None]
    inputs[m] = dict(path_xy=path_xy, path_z=path_z, t0=st["t0_s"].to_numpy(f32), batch=batch,
                     eligible=np.asarray(batch.valid) & (ids != p["player_id"].to_numpy()[:, None]), mine=mine, ids=ids)
    towards = np.where(p["team"] == "home", 1.0, -1.0)
    p["match"] = m
    p["aerial_kick"] = np.asarray(path_z).max(axis=1) > AERIAL_HEIGHT_M  # predicted from the launch
    p["up_pitch"] = towards * p["start_x"]
    p["from_centre"] = p["start_y"].abs()
    p["forwardness"] = towards * p["launch_vx"] / p["launch_speed_ms"]
    angle = np.degrees(np.arctan2(np.abs(p["launch_vy"]), towards * p["launch_vx"]))
    p["launch_forward"], p["launch_backward"] = angle <= 45, angle >= 135
    tables.append(p)
    print(f"{m}: {len(p)} passes with a path", flush=True)
data = pd.concat(tables, ignore_index=True)


def scores(params):
    """q, p_nobody and the likely receiver for every pass, with (sigma, rate, reach)."""
    q, none, recv = [], [], []
    for m in match_ids:
        d = inputs[m]
        pp, pn = first_touches(d["path_xy"], d["path_z"], d["t0"], d["batch"], d["eligible"], HALF_L, HALF_W, *params)
        pp = np.asarray(pp, dtype=float)
        mate, opp = (pp * d["mine"]).sum(1), (pp * ~d["mine"]).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            q.append(np.where(mate + opp > 1e-9, mate / (mate + opp), np.nan))
        none.append(np.asarray(pn, dtype=float))
        cand = np.where(d["mine"] & d["eligible"], pp, -1.0)
        recv.append(d["ids"][np.arange(len(cand)), cand.argmax(1)])
    return np.concatenate(q), np.concatenate(none), np.concatenate(recv)


t = time.perf_counter()
Q, RECV = {}, {}
for params in GRID:
    Q[params], none, recv = scores(params)
    if params == SPEARMAN:
        data["p_nobody"], data["likely_receiver"] = none, recv
    RECV[params] = recv
print(f"\n{len(GRID)} parameter sets scored in {time.perf_counter() - t:.0f} s")

# ---- the common evaluation set: labelled, q defined for every parameter set, baseline features known
base_cols = ["launch_speed_ms", "launch_elevation_deg", "forwardness", "up_pitch", "from_centre", "time_to_pressure_s"]
lab = data["completed"].notna().to_numpy() & np.all([~np.isnan(v) for v in Q.values()], axis=0) \
    & data[base_cols].notna().all(axis=1).to_numpy()
print(f"labelled passes with a path: {int(data['completed'].notna().sum())}; evaluated: {int(lab.sum())} "
      f"(q undefined for some parameter set or a feature missing: {int(data['completed'].notna().sum() - lab.sum())})")
E = data[lab].reset_index(drop=True)
y = E["completed"].astype(float).to_numpy()
Z = {k: logit(v[lab]) for k, v in Q.items()}
match = E["match"].to_numpy()
X_base = E[base_cols].to_numpy(float)


def held_out(make):
    """Leave-one-match-out predictions: make(train_mask, test_mask) -> predictions for the test rows."""
    pred = np.empty(len(E))
    for m in match_ids:
        test = match == m
        pred[test] = make(~test, test)
    return pred


def platt(z, aerial=None):
    def make(tr, te):
        if aerial is None:
            return predict(fit_logistic(z[tr, None], y[tr]), z[te, None])
        out = np.empty(te.sum())
        for flag in (False, True):
            a_tr, a_te = tr & (aerial == flag), (aerial == flag)[te]
            out[a_te] = predict(fit_logistic(z[a_tr, None], y[a_tr]), z[te][a_te, None])
        return out
    return make


def refit_grid(tr, te):
    """Choose the grid point on the training matches alone, then predict the test match."""
    best = min(GRID, key=lambda k: log_loss(y[tr], predict(fit_logistic(Z[k][tr, None], y[tr]), Z[k][tr, None])))
    chosen.append(best)
    return predict(fit_logistic(Z[best][tr, None], y[tr]), Z[best][te, None])


def standardised(X):
    def make(tr, te):
        mu, sd = X[tr].mean(0), X[tr].std(0)
        return predict(fit_logistic((X[tr] - mu) / sd, y[tr]), (X[te] - mu) / sd)
    return make


def compare(name_new, new, name_old, old, min_auc_gain=0.0):
    ll_new, ll_old = log_loss(y, new), log_loss(y, old)
    auc_new, auc_old = roc_auc(y, new), roc_auc(y, old)
    wins = sum(log_loss(y[match == m], new[match == m]) < log_loss(y[match == m], old[match == m]) for m in match_ids)
    gain = 1 - ll_new / ll_old
    passed = gain >= MIN_GAIN and auc_new - auc_old >= min_auc_gain and wins >= MIN_MATCHES
    print(f"  {name_new} vs {name_old}: log loss {ll_new:.4f} vs {ll_old:.4f} ({gain * 100:+.1f}%), "
          f"AUC {auc_new:.3f} vs {auc_old:.3f}, lower log loss in {wins} of {len(match_ids)} matches -> "
          f"{'PASSES' if passed else 'fails'}")
    return passed


preds = {}
chosen = []
preds["spearman"] = held_out(platt(Z[SPEARMAN]))
preds["refit"] = held_out(refit_grid)
print("\nRule 1: refit sigma, rate, reach (chosen per fold:", ", ".join(f"{s}/{r}/{h}" for s, r, h in chosen) + ")")
rule1 = compare("refit", preds["refit"], "Spearman", preds["spearman"])
physics_key = "refit" if rule1 else "spearman"
if rule1:
    final_params = min(GRID, key=lambda k: log_loss(y, predict(fit_logistic(Z[k][:, None], y), Z[k][:, None])))
else:
    final_params = SPEARMAN
z_final = Z[final_params]

preds["baseline"] = held_out(standardised(X_base))
print("\nRule 2: physics vs the plain before-the-kick baseline")
rule2 = compare(physics_key, preds[physics_key], "baseline", preds["baseline"], MIN_AUC_GAIN)

aerial = E["aerial_kick"].to_numpy()
preds["two_curves"] = held_out(platt(z_final, aerial))
print("\nRule 3: a second curve for lofted balls (predicted peak > 2 m)")
rule3 = compare("two curves", preds["two_curves"], "one curve", held_out(platt(z_final)))

print("\nFor information:")
preds["combined"] = held_out(standardised(np.column_stack([z_final, X_base])))
compare("physics + baseline features", preds["combined"], "physics, one curve", held_out(platt(z_final)))
compare("physics + baseline features", preds["combined"], "physics, two curves", preds["two_curves"])
two_curve_score = logit(preds["two_curves"])  # held-out two-curve log-odds, shifted by direction out of match
direction = E[["launch_forward", "launch_backward"]].to_numpy(float)
preds["direction"] = held_out(lambda tr, te: predict(fit_logistic(np.column_stack([two_curve_score, direction])[tr], y[tr]),
                                                     np.column_stack([two_curve_score, direction])[te]))
compare("two curves + direction", preds["direction"], "two curves", preds["two_curves"])
leaky = E["control_at_target"].to_numpy()
ok = ~np.isnan(leaky)
print(f"  current model (control where the ball ended, sees the outcome): AUC {roc_auc(y[ok], leaky[ok]):.3f} "
      f"on {ok.sum()} of these passes")

final = preds["two_curves"] if rule3 else held_out(platt(z_final))
print("\nPer match, held out:")
rows = []
for m in match_ids:
    s = match == m
    rows.append({"match": m, "n": int(s.sum()), "completed_%": y[s].mean() * 100, "predicted_%": final[s].mean() * 100,
                 "ll_physics": log_loss(y[s], final[s]), "ll_baseline": log_loss(y[s], preds["baseline"][s]),
                 "auc_physics": roc_auc(y[s], final[s]), "auc_baseline": roc_auc(y[s], preds["baseline"][s])})
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).round(3).to_string(index=False))

rel = pd.DataFrame({"bin": pd.cut(final, [0, .3, .5, .7, .8, .9, .95, 1]), "p": final, "y": y})
rel = rel.groupby("bin", observed=True).agg(n=("y", "size"), predicted_pct=("p", "mean"), actual_pct=("y", "mean"))
rel[["predicted_pct", "actual_pct"]] *= 100
print("\nReliability (held out):")
print(rel.round(1).to_string())
for flag, name in ((False, "ground"), (True, "lofted")):
    s = aerial == flag
    print(f"  {name}: {s.sum()} passes, completed {y[s].mean() * 100:.1f}%, predicted {final[s].mean() * 100:.1f}%")

print(f"\nFinal parameters: sigma {final_params[0]} s, rate {final_params[1]} /s, reach {final_params[2]} m")
if rule3:
    for flag, name in ((False, "ground"), (True, "aerial")):
        a, b = fit_logistic(z_final[aerial == flag, None], y[aerial == flag])
        print(f"  calibration on all matches, {name}: sigmoid({a:.3f} * logit(q) + {b:.3f})")
else:
    a, b = fit_logistic(z_final[:, None], y)
    print(f"  calibration on all matches: sigmoid({a:.3f} * logit(q) + {b:.3f})")
c = (y == 1) & E["receiver_player_id"].notna().to_numpy()
for name, params in (("Spearman's", SPEARMAN), ("final", final_params)):
    hit = RECV[params][lab][c] == E.loc[c, "receiver_player_id"].to_numpy()
    print(f"likely receiver = actual receiver on completed passes ({name} parameters): {hit.mean() * 100:.1f}% of {c.sum()}")
print("held-out log loss by rate (sigma 0.45, reach 2.5; one curve, Platt fitted out of match):",
      {r: round(log_loss(y, held_out(platt(Z[(0.45, r, 2.5)]))), 4) for r in (2.0, 3.0, 4.3, 6.0, 9.0, 13.0, 20.0, 30.0)})
print(f"\nRules: 1 refit {'adopted' if rule1 else 'not adopted'}; 2 physics {'kept' if rule2 else 'NOT better than the baseline'}; "
      f"3 aerial curve {'adopted' if rule3 else 'not adopted'}")
