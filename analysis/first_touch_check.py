"""First check of the first-touch pass model on real passes (before calibration).

usage: python analysis/first_touch_check.py   (reads data/outputs/<match>/passes.parquet
                                               and data/processed/<match>/, all 7 matches)

For every synced pass, using only what is known at the kick:
  ball path    physics/ball.py from the launch state (passes.launch_velocity):
               mean position and velocity over the 6 frames after the kick
  players      positions and velocities at the kick frame; the passer excluded
  first touch  physics/first_touch.py: each player's chance to be first to
               control the ball, and the chance that nobody does (out of play)

p_pass = P(passing team first) / P(anyone first). Compared with the outcome
(ROC-AUC) next to the current model (control where the ball ENDED, which
partly sees the outcome) and naive baselines. Spearman's parameters
(sigma 0.45 s, rate 4.3 /s), nothing fitted: the calibration is the next step.
"""
import numpy as np, pandas as pd
from football_tracking.passes import launch_velocity, LAUNCH_WINDOW_FRAMES, GRAVITY
from football_tracking.space_control import player_batches, TEAM_ID
from football_tracking.physics.types import MAX_ROSTER_PER_TEAM
from football_tracking.physics.ball import ball_paths, STEP_S
from football_tracking.physics.first_touch import first_touches, SIGMA_ARRIVAL_S, RATE, REACH_M
FPS = 25
def auc(y, s):
    r = pd.Series(s).rank().to_numpy(); pos = y == 1
    return float((r[pos].sum() - pos.sum()*(pos.sum()+1)/2)/(pos.sum()*(~pos).sum()))
res = []
for m in ["J03WMX","J03WN1","J03WOH","J03WOY","J03WPY","J03WQQ","J03WR9"]:
    p = pd.read_parquet(f"data/outputs/{m}/passes.parquet").dropna(subset=["kick_frame_id"])
    fr = pd.read_parquet(f"data/processed/{m}/frames.parquet", columns=["frame_id","period_id","ball_x","ball_y","ball_z"])
    p = p.join(launch_velocity(p, fr)).dropna(subset=["launch_vx"]).reset_index(drop=True)
    f = fr.set_index("frame_id").sort_index()
    L = p.launch_frame_id.astype(int).to_numpy()
    R = p.receive_frame_id.fillna(p.launch_frame_id + 2*LAUNCH_WINDOW_FRAMES).astype(int).to_numpy()
    last = np.minimum(L + LAUNCH_WINDOW_FRAMES, np.maximum(R - 1, L + 4))
    ref = np.array([f.loc[a+1:b, ["ball_x","ball_y","ball_z"]].mean().to_numpy() for a, b in zip(L, last)])
    t0 = ((L + 1 + last)/2 - L)/FPS
    vz = np.where(p.launch_vz > 0.5, p.launch_vz - GRAVITY*t0, 0.0)
    path, z = ball_paths(ref[:, :2].astype(np.float32), ref[:, 2].astype(np.float32),
                         p[["launch_vx","launch_vy"]].to_numpy(np.float32), vz.astype(np.float32), 125)
    keys = pd.DataFrame({"period_id": p.period_id, "frame_id": L})
    pos = pd.read_parquet(f"data/processed/{m}/positions.parquet", filters=[("frame_id","in",np.unique(L).tolist())],
                          columns=["period_id","frame_id","player_id","team","x","y","vx","vy"])
    batch, _ = player_batches(pos, keys)
    # passer's slot, same rule as player_batches
    q = pos.merge(keys.reset_index(names="f"), on=["period_id","frame_id"]).dropna(subset=["x","y"]).sort_values(["f","team","player_id"])
    q["slot"] = q.groupby(["f","team"]).cumcount() + q.team.map(TEAM_ID)*MAX_ROSTER_PER_TEAM
    passer = q.merge(p[["player_id"]].reset_index(names="f"), on=["f","player_id"]).set_index("f")["slot"]
    eligible = np.ones((len(p), 2*MAX_ROSTER_PER_TEAM), bool)
    eligible[passer.index.to_numpy(), passer.to_numpy()] = False
    pp, pnone = first_touches(path, z, t0.astype(np.float32), batch, eligible, 52.5, 34.0, SIGMA_ARRIVAL_S, RATE, REACH_M)
    pp = np.asarray(pp); team = np.asarray(batch.team_id)
    home, away = (pp*(team==0)).sum(1), (pp*(team==1)).sum(1)
    mine = np.where(p.team=="home", home, away); theirs = np.where(p.team=="home", away, home)
    res.append(p.assign(match=m, p_mine=mine, p_theirs=theirs, p_none=np.asarray(pnone)))
d = pd.concat(res, ignore_index=True)
d["p_pass"] = d.p_mine/(d.p_mine + d.p_theirs + 1e-9)
lab = d[d.completed.notna()].copy(); y = lab.completed.astype(bool).to_numpy()
print(f"{len(d)} passes, {len(lab)} labelled")
print("AUC  first-touch (before the kick): %.3f" % auc(y, lab.p_pass.to_numpy()))
print("AUC  current model (where the ball ended): %.3f" % auc(y, lab.control_at_target.fillna(0.5).to_numpy()))
print("AUC  pass length alone (shorter = safer): %.3f" % auc(y[lab.length_m.notna().to_numpy()], -lab.length_m.dropna().to_numpy()))
print("per match first-touch AUC:", lab.groupby("match").apply(lambda g: round(auc(g.completed.astype(bool).to_numpy(), g.p_pass.to_numpy()),3), include_groups=False).to_dict())
print("mean p_none: OUT passes %.2f, labelled %.2f" % (d[d.result=="OUT"].p_none.mean(), lab.p_none.mean()))
print("mean p_pass: completed %.2f, failed %.2f" % (lab[y].p_pass.mean(), lab[~y].p_pass.mean()))
