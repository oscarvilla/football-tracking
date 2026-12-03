"""Stage 4 - METRICS across matches: the tables a dashboard is built on.

The pipeline runs one match at a time and writes per-match tables. This
module gathers them into one table per grain, over every match that has
been run, with the match context (opponent, score, competition) attached:

    matches.csv           one row per match: competition, season, matchday,
                          kick-off, teams, official score, formations
    team_match.csv        match x team: result and points, possession share,
                          team physical totals, passes against expectation
    team_match_phase.csv  match x team x phase (in / out of possession):
                          team shape and space-control share per zone
    player_match.csv      match x player: physical and passes

Usage, after the pipeline has run the matches:

    uv run python -m football_tracking.compare            # every match run
    uv run python -m football_tracking.compare --match J03WPY J03WOH

Almost nothing is recomputed. The exceptions:
- possession_pct, from ``frames.possession_phase`` over live-ball frames (the
  same signal that splits shape and control into phases);
- the per-player pass numbers, from ``passes.parquet`` with no minimum number
  of passes (the per-match CSV keeps players with >= 20). ``n_passes`` is in
  the table, so a reader can set their own minimum.

Team physical totals add up every player who played, substitutes included:
"how much did the team run", not "per player".

The score comes from the official Result in the match information (it counts
own goals, which event data can miss), via ``parse.match_info``.
"""

import argparse
from pathlib import Path

import pandas as pd

from football_tracking import passes as pass_metrics
from football_tracking.config import OUTPUT_DIR, PROCESSED_DIR
from football_tracking.ingest import raw_paths
from football_tracking.parse import match_info
from football_tracking.space_control import ZONES

COMPARISON_DIR = "comparison"
PASS_COLS = ["n_passes", "completion_pct", "expected_pct", "above_expected_pp", "under_pressure_pct",
             "pressed_above_expected_pp", "median_time_to_pressure_s", "aerial_pct", "expected_kick_pct",
             "above_expected_kick_pp", "blocked_pct"]
SHAPE_COLS = ["width", "length", "line_height", "centroid_x"]
POINTS = {"W": 3, "D": 1, "L": 0}


def team_context(info: dict) -> pd.DataFrame:
    """Two rows (home, away): the team, its opponent and the result from its side."""
    rows = []
    for side, other in [("home", "away"), ("away", "home")]:
        gf, ga = info[f"{side}_goals"], info[f"{other}_goals"]
        result = "W" if gf > ga else "D" if gf == ga else "L"
        rows.append({"match_id": info["match_id"], "team": side, "team_id": info[f"{side}_team_id"],
                     "team_name": info[f"{side}_team_name"], "opponent_name": info[f"{other}_team_name"],
                     "formation": info[f"{side}_formation"], "goals_for": gf, "goals_against": ga,
                     "result": result, "points": POINTS[result]})
    return pd.DataFrame(rows)


def possession_share(frames: pd.DataFrame) -> pd.Series:
    """Per team ("home"/"away"): % of live-ball frames in that team's possession phase."""
    live = frames.loc[frames["ball_alive"], "possession_phase"]
    return (live.value_counts(normalize=True) * 100).rename("possession_pct")


def team_match_table(info: dict, frames: pd.DataFrame, physical: pd.DataFrame,
                     passes: pd.DataFrame) -> pd.DataFrame:
    """Grain: one row per team of one match."""
    out = team_context(info)
    out["possession_pct"] = out["team"].map(possession_share(frames))
    phys = physical.groupby("team").agg(players_used=("player_id", "size"), distance_km=("distance_km", "sum"),
                                        hsr_m=("hsr_m", "sum"), sprint_m=("sprint_m", "sum"),
                                        top_speed_kmh=("top_speed_kmh", "max"))
    out = out.join(phys, on="team")
    if not passes.empty:
        out = out.merge(pass_metrics.pass_summary(passes, by="team")[["team", *PASS_COLS]], on="team", how="left")
    return out.round(1)


def team_phase_table(info: dict, shape: pd.DataFrame, control: pd.DataFrame) -> pd.DataFrame:
    """Grain: one row per team x phase of one match. The four control zones are
    columns (control_<zone>_pct): a fixed set, like the shape measures."""
    ctrl = control.pivot(index=["team", "phase"], columns="zone", values="control_pct")[ZONES]
    ctrl.columns = [f"control_{z}_pct" for z in ctrl.columns]
    out = shape[["team", "phase", *SHAPE_COLS]].join(ctrl, on=["team", "phase"])
    out = team_context(info)[["match_id", "team", "team_name"]].merge(out, on="team")
    return out.sort_values(["team", "phase"], ignore_index=True)


def player_match_table(info: dict, physical: pd.DataFrame, passes: pd.DataFrame) -> pd.DataFrame:
    """Grain: one row per player who played in one match. Players without a
    labelled pass have n_passes 0 and empty pass columns."""
    names = team_context(info).set_index("team")["team_name"]
    out = physical.assign(match_id=info["match_id"], team_name=physical["team"].map(names))
    out = out[["match_id", "team", "team_name", *[c for c in physical.columns if c != "team"]]]
    if not passes.empty:
        by_player = pass_metrics.pass_summary(passes, by="player_id")[["player_id", *PASS_COLS]]
        out = out.merge(by_player, on="player_id", how="left")
        out["n_passes"] = out["n_passes"].fillna(0).astype(int)
    return out.round(1).sort_values(["team", "player_id"], ignore_index=True)


def load_match(match_id: str, processed_dir: Path = PROCESSED_DIR, output_dir: Path = OUTPUT_DIR) -> dict:
    """Everything the comparison needs for one match, from the pipeline's files."""
    res = output_dir / match_id
    pass_path = res / "passes.parquet"
    return {
        "info": match_info(raw_paths(match_id)["meta"]),
        "frames": pd.read_parquet(processed_dir / match_id / "frames.parquet",
                                  columns=["ball_alive", "possession_phase"]),
        "physical": pd.read_csv(res / "physical_summary.csv"),
        "shape": pd.read_csv(res / "team_shape_summary.csv"),
        "control": pd.read_csv(res / "space_control_summary.csv"),
        "passes": pd.read_parquet(pass_path) if pass_path.exists() else pd.DataFrame(),
    }


def build(match_ids: list[str], processed_dir: Path = PROCESSED_DIR,
          output_dir: Path = OUTPUT_DIR) -> dict[str, pd.DataFrame]:
    """The four comparison tables over ``match_ids``."""
    parts: dict[str, list[pd.DataFrame]] = {"matches": [], "team_match": [], "team_match_phase": [],
                                             "player_match": []}
    for m in match_ids:
        d = load_match(m, processed_dir, output_dir)
        parts["matches"].append(pd.DataFrame([d["info"]]))
        parts["team_match"].append(team_match_table(d["info"], d["frames"], d["physical"], d["passes"]))
        parts["team_match_phase"].append(team_phase_table(d["info"], d["shape"], d["control"]))
        parts["player_match"].append(player_match_table(d["info"], d["physical"], d["passes"]))
    tables = {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}
    tables["matches"] = tables["matches"].sort_values("kickoff_utc", ignore_index=True)
    return tables


def runs_available(output_dir: Path = OUTPUT_DIR) -> list[str]:
    """Matches the pipeline has written outputs for."""
    return sorted(p.name for p in output_dir.iterdir() if (p / "physical_summary.csv").exists())


def main() -> None:
    ap = argparse.ArgumentParser(description="Cross-match comparison tables")
    ap.add_argument("--match", nargs="*", help="match ids (default: every match with outputs)")
    args = ap.parse_args()
    match_ids = args.match or runs_available()
    tables = build(match_ids)
    out = OUTPUT_DIR / COMPARISON_DIR
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
    print(f"[compare] {len(match_ids)} matches -> {out}")
    pd.set_option("display.width", 250)
    tm = tables["team_match"]
    print(tm[["match_id", "team_name", "opponent_name", "goals_for", "goals_against", "possession_pct",
              "distance_km", *[c for c in PASS_COLS if c in tm]]].to_string(index=False))


if __name__ == "__main__":
    main()
