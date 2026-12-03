# analysis/: one-off investigations

These scripts are **not** pipeline stages. They answer a question once, and
their findings went into `docs/PIPELINE.md`. Keep them so the findings can be
reproduced.

The laptop has only ~2–3.5 GB of free RAM. Run anything heavy under a memory cap
**below** what `free -h` shows as available, so an overflow kills the script,
not the laptop:

```bash
systemd-run --user --scope -q -p MemoryMax=2500M -p MemorySwapMax=0 \
  uv run python analysis/<script>.py ...
```

## Scripts

| Script | Question | Input |
|---|---|---|
| `extract25.py` | Get every frame (25 fps) without kloppy's memory cost. Streams the XML with `lxml.iterparse` | raw positions XML → `data/interim/<match>/{positions25,ball25}.parquet` |
| `compare_fps.py` | Do physical metrics change between 5 and 25 fps? | interim parquet + `players.parquet` + the pipeline's 5 fps CSV |
| `smoothing_diag.py` | Why not? Vary the smoothing window and the top-speed statistic | interim parquet + `players.parquet` |
| `possession_diag.py` | How noisy is DFL's `BallPossession` flag? Do events share the tracking clock? | interim parquet + `players.parquet` + `events.parquet` |
| `shape_by_spell.py` | Is flat line height caused by flag noise? | interim parquet + `players.parquet` |
| `clock_scan.py` | Offset between event `time_s` and tracking `time_s` | interim parquet + `events.parquet` + `frames.parquet` |
| `rerun_from_processed.py` | Re-run the transform tail + metrics on existing processed parquet (while parse doesn't fit in memory) and compare with the `*_5fps.csv` backups | `data/processed/<match>` |
| `check_stream_vs_kloppy.py` | Does the streaming reader reproduce kloppy on a real match? | J03WPY XML + `data/interim/J03WPY/kloppy_5fps/` |
| `top_speed.py` | Which top-speed statistic: percentile, max, or peak over w seconds? | processed dir(s) at 25 and 5 fps |
| `space_control_check.py` | Space control: how fast, and does sampling 1 frame/s lose anything vs 5 frames/s? | `data/processed/<match>` |
| `sync_baseline.py` | How far are DFL's logged event times from the hand-timed truth, with timestamps alone? | ELASTIC benchmark dir + raw tracking and event XML |
| `elastic_benchmark.py` | Does our copy of ELASTIC, fed with our tables, reproduce the paper? Also on raw DFL events | ELASTIC benchmark dir + `data/processed/<match>` + raw event (and meta) XML |
| `pass_calibration.py` | Is pitch control a calibrated pass probability? Logged vs synced frames, logged vs tracked targets | `data/processed/<match>` (after a 25 fps pipeline run) |
| `pass_calibration_multi.py` | Which recalibration generalises? Shift vs Platt, leave-one-match-out | `data/outputs/` with `passes.parquet` per match |
| `pass_flight_time.py` | Does the ball's flight time improve the pass model? Hard and soft forms, nested leave-one-match-out | `data/processed/` (kick frames only) + `data/outputs/` |
| `pass_pressure.py` | Pressure on the passer: does it lower success, change the choice, improve the model? Also tests the aerial curve | `data/processed/` (kick frames) + `data/outputs/` |
| `pressed_defenders.py` | Pressed defenders' options at the kick: teammates behind the ball, nearest teammate (`docs/INSIGHTS.md`, insight 2) | `data/processed/` positions and `data/outputs/` passes and `comparison/player_match.csv` |
| `pressure_bands.py` | Completion vs time on the ball: ten equal bands, by pitch third, by direction (`docs/INSIGHTS.md`, insight 1), and by the passer's role (insight 2) | `data/outputs/` with `passes.parquet` per match and `comparison/player_match.csv` |
| `ball_flight.py` | How does the ball travel? Launch speed and angle, deceleration vs speed on the ground and in the air, gravity check | `data/processed/` + `data/outputs/` |
| `ball_path_laws.py` | Which law best predicts where an untouched ball goes? None, exponential, measured table, physics, and the `physics/ball.py` module | `data/processed/` + `data/outputs/` |
| `pass_model_kick.py` | Step 3b: calibrate and validate the pass probability at the kick (refit vs Spearman, physics vs a plain baseline, a lofted curve), leave-one-match-out | `data/processed/` + `data/outputs/`, all 7 matches |
| `first_touch_check.py` | First check of the before-the-kick pass model (ball path + first touch) on real passes, before calibration | `data/processed/` + `data/outputs/`, all 7 matches |
| `measure.py` | Wall time and peak RSS of a command (`/usr/bin/time` isn't installed). Not called `timeit.py`: that name shadows the standard library for every script in this folder | any command |

Example:

```bash
uv run python analysis/extract25.py \
  data/raw/idsse/DFL_04_03_positions_raw_observed_DFL-COM-000002_DFL-MAT-J03WPY.xml \
  data/interim/J03WPY
uv run python analysis/compare_fps.py data/interim/J03WPY data/processed/J03WPY/players.parquet \
  data/outputs/J03WPY/physical_summary_5fps.csv data/interim/J03WPY/fps_comparison.csv
```

## Findings (J03WPY, 2026-12-02)

- **Memory, not frame rate, is the limit.** kloppy's sportec reader loads every
  frame before applying `sample_rate`, so even a 5 fps parse needed > 2.5 GB.
  Streaming the XML at 25 fps took 30 s and 0.75 GB. This became the
  pipeline's default reader (`parse.py`, `--reader stream`): full 25 fps
  pipeline in 32 s / 1.5 GB.
- **5 vs 25 fps:** outfield distance −0.1%, HSR −0.7%, sprint −1.5%, top
  speed −0.2%. What matters is the derivative's time span (rolling mean + diff =
  a secant over the window), not the frame rate. At equal spans the two rates agree
  to within 0.1%.
- **Smoothing bug:** `round(0.3 / 0.2)` = `round(1.4999…)` = 1 frame, so the
  5 fps pipeline did not smooth at all. Fixed in `transform.smoothing_window`.
- **Top speed is a definition issue:** p99.9 is the speed held for 5.9 s of the
  match, not the peak. DFL's own speed gives the same values. Now defined as
  the peak over 1 s: median 30.9 km/h, within 0.04 km/h of DFL's own speed.
- **Possession flag:** 6 switches per live minute, median spell 3.8 s. Spells
  < 2 s are 29% of spells but only 4% of live time. The flag matches the
  nearest player in 79% of frames (93% when that player is < 1 m from the ball).
- **Flat line height is not flag noise:** it is a composition effect.
  Within every ball third, the line is 3–7 m higher in possession, but in
  possession teams spend more time building up from their own third.
- **Events vs tracking:** DFL's KickOff event is logged ~1 s before the first
  tracking frame in both halves (1.01 s and 0.95 s), 148 events out of time order, and 292 events
  without a team (all 208 duels).
- **Space control (pitch control):** ~300 surfaces/s on this laptop with the
  JAX engine; one per second of live play = 3,350 surfaces in 11 s. 1 s vs
  0.2 s sampling: ≤ 0.3 percentage points in every team × phase × zone. Full
  25 fps pipeline with space control: 47 s / 1.7 GB.
- **Event times are noise, not offset:** against 1,202 hand-timed J03WPY events
  (ELASTIC benchmark), the logged time is a median 0.4–0.7 s late; the best
  constant shift per half still leaves a median 0.8–1.0 s error.
- **ELASTIC on our tables** reproduces the paper: 96.3% of starts and 95.1% of
  receptions within 2 frames (paper 96.5% / 95.2%); 96.1% / 93.4% on DFL's raw
  events. ~70 s per match. Full pipeline with sync: 113 s / 2.0 GB.
- **kloppy period bug:** 13 late-logged first-half events come out as
  second-half events with negative `time_s`; `transform.add_event_clock` fixes it.
- **Pass probability:** on synced passes, pitch control ranks outcomes with
  ROC-AUC 0.941 (0.854 with the original's logged frames and targets). The
  best bias on this match drops from 1.425 (unsynced) to 1.025 (synced); 1.275
  still helps (log loss 0.360 -> 0.295). The reliability curve wants a slope
  too (in-sample Platt a = 2.25, b = 1.10: 0.256).
- **Pass calibration across 7 matches** (`pass_calibration_multi.py`,
  leave-one-match-out, 5,814 passes): Platt a = 2.35, b = 0.95 gives held-out
  log loss 0.277 vs 0.327 for the fixed 1.275, better in 7 of 7 matches. Fitted
  values are stable (a 2.30-2.38, b 0.91-1.00). Adopted in `passes.calibrate`.
- **Ball flight time** (`pass_flight_time.py`, 5,814 passes, v_ball and Platt
  chosen on the other matches): the soft form (v_ball 12 m/s, chosen in 7 of 7
  folds) lowers held-out log loss 0.277 -> 0.268 in every match, but AUC stays
  at 0.931, Brier goes 0.085 -> 0.086, and passes > 45 m become more over-rated
  (-5.1 pp vs -1.7). Not adopted. The long-pass miss is aerial balls: peak
  ball_z > 2 m passes are over-rated by 2-9 pp at every length, ground passes
  under-rated by 1.5-3 pp.
- **Pressure and aerial passes** (`pass_pressure.py`, 5,814 passes): completion
  falls from 85.5% (>= 2 s to pressure) to 73.8% (< 1 s), and the model already
  expects it, because pressed passers play shorter (9.6 vs 20.3 m) into
  contested space (target control 0.59 vs 0.84). time_to_pressure_s correlates
  0.97 with the nearest-opponent distance. A separate calibration curve for
  aerial passes: held-out log loss 0.277 -> 0.269, AUC 0.931 -> 0.933, better in
  7 of 7; adopted. Pressure on top: -0.0009; not adopted.
- **Ball physics** (`ball_flight.py`, 7 matches): launch within 1 frame of the
  synced kick for 91% of passes; ground passes leave at 14.8 m/s (1 deg), lofted
  at 17.2 m/s (23 deg); launch speed grows with length (9.8 m/s under 10 m, 24.2
  over 45 m). In the air the ball decelerates ~0.016 v^2 (drag, Cd ~0.3); on the
  ground drag plus ~6 m/s^2 of grass while fast, ~1 m/s^2 when slow (skid, then
  roll). Height parabolas give g = 9.4 m/s^2.
- **Ball path law** (`ball_path_laws.py`): from the state 0.14 s after the kick,
  drag + skid-then-roll physics predicts the untouched ball with median error
  0.2 m at 0.5 s, 0.7-0.9 m at 1 s, 2.4-2.9 m at 2 s; lowest in 7 of 7 matches
  (constant velocity: 3 m at 1 s). Over-predicts slow rolling balls after 2 s.
  physics/ball.py reproduces it within 0.03 m.
- **First touch, before the kick** (`first_touch_check.py`, nothing fitted):
  ROC-AUC 0.895 (0.878-0.904 per match) using only the launch and the players
  at the kick, vs 0.931 for control where the ball ended (sees the outcome),
  0.64 for length alone (same 5,793 passes). Passes that went out: 36% "nobody", others 7%.
- **Pass probability at the kick** (`pass_model_kick.py`, leave-one-match-out):
  control rate 9 /s beats Spearman's 4.3 (log loss -1.9%, 6 of 7 matches);
  the physics beats a plain before-the-kick logistic regression by 15.3% (AUC
  0.906 vs 0.847, 7 of 7); a lofted curve adds 5.3% (AUC 0.915). For scale,
  control where the ball ended: AUC 0.933.
- **Event sync on J03WMX / J03WN1:** 96.4% / 95.7% of starts and 94.5% /
  91.7% of receptions within 2 frames on raw DFL events.

Ground truth for the sync scripts: `git clone https://github.com/hyunsungkim-ds/elastic`
(the `benchmark/` folder, CC BY 4.0). It is not copied into this repo.
