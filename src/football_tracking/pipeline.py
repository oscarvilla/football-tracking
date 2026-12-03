"""Run the whole pipeline for one match:  ingest -> parse -> transform -> metrics.

Usage
    uv run python -m football_tracking.pipeline --match J03WPY --sample-rate 0.2
    uv run python -m football_tracking.pipeline --match J03WPY            # all frames (25 fps)
    uv run python -m football_tracking.pipeline --match J03WPY --reader kloppy   # reference reader (needs > 3 GB RAM)

Each stage writes its output to disk, so you can stop after any stage and
inspect the result in a notebook (see docs/PIPELINE.md).
"""

import argparse
import time
from pathlib import Path

import pandas as pd

from football_tracking import event_sync, metrics, passes, plots, space_control, transform
from football_tracking.config import IDSSE_MATCHES, OUTPUT_DIR, PROCESSED_DIR
from football_tracking.ingest import download_match
from football_tracking.parse import READERS, load_match


def run(
    match_id: str,
    meta_path: Path,
    tracking_path: Path,
    event_path: Path | None,
    sample_rate: float | None = None,
    limit: int | None = None,
    reader: str = "stream",
    processed_dir: Path = PROCESSED_DIR,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, pd.DataFrame]:
    t0 = time.perf_counter()

    # ---- Stage 2: parse --------------------------------------------------
    parsed = load_match(match_id, meta_path, tracking_path, event_path, sample_rate, limit, reader)
    meta = parsed.meta
    print(f"[parse] {len(parsed.tracking):,} frames at {meta.frame_rate} fps "
          f"(sample_rate={sample_rate}, reader={reader}) in {time.perf_counter() - t0:.0f}s")

    # ---- Stage 3: transform ----------------------------------------------
    grounds = transform.team_ground_lookup(meta)
    players = transform.build_players(meta, match_id)
    frames, positions = transform.build_frames_and_positions(parsed.tracking, meta, match_id)
    parsed.tracking = None  # the wide table is no longer needed: free it before kinematics
    frames = transform.add_possession_phase(frames)
    positions = transform.add_kinematics(positions)
    events = transform.build_events(parsed.events, match_id, grounds)
    if not events.empty and event_path is not None:
        events = transform.add_event_clock(events, event_path)
    if events.empty:
        pass
    elif sample_rate not in (None, 1.0):
        print("[transform] event sync skipped: ELASTIC needs all frames (25 fps)")
    else:
        t_sync = time.perf_counter()
        events = event_sync.sync_events(events, event_path, meta_path, frames, positions, players,
                                        meta.pitch_length, meta.pitch_width)
        n = events["synced_frame_id"].notna().sum()
        print(f"[transform] synced {n:,} of {len(events):,} events to tracking frames "
              f"in {time.perf_counter() - t_sync:.0f}s")

    tables = {"players": players, "frames": frames, "positions": positions, "events": events}
    out = processed_dir / match_id
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        if not df.empty:
            df.to_parquet(out / f"{name}.parquet", index=False)
    print(f"[transform] {len(positions):,} position rows, {len(events):,} events -> {out}")

    # ---- Stage 4: metrics --------------------------------------------------
    x_min, x_max = -meta.pitch_length / 2, meta.pitch_length / 2
    physical = metrics.physical_summary(positions, players)
    shape = metrics.team_shape_per_frame(positions, frames, players, x_min, x_max)
    shape_summary = metrics.team_shape_summary(shape)
    shape_by_third = metrics.team_shape_summary(shape, by=("team", "phase", "ball_third"))
    t_pc = time.perf_counter()
    control = space_control.space_control_per_frame(positions, frames, meta.pitch_length, meta.pitch_width)
    control_summary = space_control.space_control_summary(control)
    control_by_third = space_control.space_control_summary(control, by=("team", "phase", "ball_third", "zone"))
    print(f"[metrics] space control: {control['frame_id'].nunique():,} surfaces in {time.perf_counter() - t_pc:.0f}s")
    if "synced_frame_id" in events.columns:
        pass_table = passes.build_passes(events, frames, positions, meta.pitch_length, meta.pitch_width)
        pass_by_team = passes.pass_summary(pass_table)
        pass_by_player = passes.pass_summary(pass_table, by="player_id", players=players, min_passes=20)
    else:  # no event sync (no events, or not 25 fps): no pass metrics
        pass_table = pass_by_team = pass_by_player = pd.DataFrame()

    res = output_dir / match_id
    res.mkdir(parents=True, exist_ok=True)
    physical.to_csv(res / "physical_summary.csv", index=False)
    shape_summary.to_csv(res / "team_shape_summary.csv", index=False)
    shape_by_third.to_csv(res / "team_shape_by_third.csv", index=False)
    control.to_parquet(res / "space_control.parquet", index=False)
    control_summary.to_csv(res / "space_control_summary.csv", index=False)
    control_by_third.to_csv(res / "space_control_by_ball_third.csv", index=False)
    if not pass_table.empty:
        pass_table.to_parquet(res / "passes.parquet", index=False)
        pass_by_team.to_csv(res / "pass_summary.csv", index=False)
        pass_by_player.to_csv(res / "pass_summary_players.csv", index=False)

    # One sanity plot from the middle of each half
    for period_id, fr in frames[frames["ball_alive"]].groupby("period_id"):
        mid = fr["frame_id"].iloc[len(fr) // 2]
        plots.plot_frame(
            positions, frames, period_id, mid,
            pitch_length=meta.pitch_length, pitch_width=meta.pitch_width,
            out_path=res / f"frame_p{period_id}_{mid}.png",
            title=f"{IDSSE_MATCHES.get(match_id, ('', match_id))[1]} | period {period_id}",
        )

    print(f"[metrics] written to {res}  (total {time.perf_counter() - t0:.0f}s)")
    return {**tables, "physical": physical, "shape_summary": shape_summary,
            "shape_by_third": shape_by_third, "space_control": control,
            "space_control_summary": control_summary, "space_control_by_ball_third": control_by_third,
            "passes": pass_table, "pass_summary": pass_by_team, "pass_summary_players": pass_by_player}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--match", default="J03WPY", choices=list(IDSSE_MATCHES))
    ap.add_argument("--sample-rate", type=float, default=None,
                    help="fraction of frames to keep, e.g. 0.2 = 5 fps (default: all)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N frames")
    ap.add_argument("--reader", default="stream", choices=list(READERS),
                    help="stream: low-memory XML reader (default); kloppy: reference reader")
    args = ap.parse_args()

    # ---- Stage 1: ingest ---------------------------------------------------
    paths = download_match(args.match)
    result = run(args.match, paths["meta"], paths["tracking"], paths["event"],
                 args.sample_rate, args.limit, args.reader)

    pd.set_option("display.width", 160)
    print("\nPHYSICAL (top 5 per team by distance)")
    print(result["physical"].groupby("team").head(5).round(1).to_string(index=False))
    print("\nTEAM SHAPE (ball in play, metres)")
    print(result["shape_summary"].to_string(index=False))
    print("\nTEAM SHAPE BY BALL THIRD (share_pct = share of that team's phase)")
    print(result["shape_by_third"].to_string(index=False))
    print("\nSPACE CONTROL (% of each zone a team controls, ball in play, one frame per second)")
    print(result["space_control_summary"].pivot(index=["team", "phase"], columns="zone", values="control_pct").to_string())
    if not result["pass_summary"].empty:
        print("\nPASSES (completion vs the pitch-control model; pressure = opponent within 3 m at the kick)")
        print(result["pass_summary"].to_string(index=False))


if __name__ == "__main__":
    main()
