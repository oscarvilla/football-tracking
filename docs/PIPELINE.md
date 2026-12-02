# How the pipeline works

This is a guide to read once, slowly, with the code open beside it. Each
section maps to one file in `src/football_tracking/`.

```
 Hugging Face (IDSSE)                                  your laptop / GCP
 ────────────────────                                  ─────────────────
  3 XML files per match
        │
        ▼
 ┌──────────────┐   data/raw/idsse/*.xml   (immutable, never edited)
 │ 1. ingest.py │
 └──────┬───────┘
        ▼
 ┌──────────────┐   in memory: match meta + one wide tracking table + kloppy events
 │ 2. parse.py  │   decisions: metres, centre origin, home attacks +x
 └──────┬───────┘
        ▼
 ┌──────────────────┐  data/processed/<match>/{players,frames,positions,events}.parquet
 │ 3. transform.py  │  wide → long, compute velocity & speed
 └──────┬───────────┘
        ▼
 ┌──────────────┐   data/outputs/<match>/physical_summary.csv
 │ 4. metrics.py│                         team_shape_summary.csv
 └──────────────┘                         team_shape_by_third.csv
                                          frame_p*.png
```

`pipeline.py` only calls the stages in order. `config.py` holds paths and
constants. `plots.py` draws a frame on a pitch.

---

## Stage 1 — Ingest (`ingest.py`)

**What it does:** downloads three XML files per match and saves them unchanged.

| File | Contains | Size |
|---|---|---|
| `matchinformation` (meta) | teams, players, positions, pitch size, kick-off | small |
| `events_raw` | passes, shots, tackles… tagged by human operators | medium |
| `positions_raw_observed` (tracking) | x, y (and speed) of 22 players + ball, 25×/s | **large** (hundreds of MB) |

**Ideas to take away**
- *Raw is immutable.* All later stages can be rebuilt from raw. You fix code,
  not data.
- *Idempotent.* Running it twice doesn't download twice.
- *Atomic write.* `.part` file, renamed at the end, so a broken connection
  never leaves a half-file that looks complete.

**Open one file and look at it.** Run `head -c 3000` on the tracking XML.
You'll see `<FrameSet>` blocks: **one per object per half**, with a `<Frame>`
per 0.04 s. So the XML is organised *by player*, not by moment in time:
every reader has to "unstack" it into one row per moment. How it does that
decides whether a match fits in memory (see Stage 2).

---

## Stage 2 — Parse (`parse.py`)

**What it does:** turns the provider files into one `ParsedMatch`, the
**contract** between parse and transform:

```
ParsedMatch
 ├─ meta:     MatchMeta(teams → players, frame_rate, pitch_length, pitch_width)
 ├─ tracking: ONE wide DataFrame, one row per frame:
 │              period_id, frame_id, time_s, ball_alive, ball_owning_team_id,
 │              ball_x/y/z, <player_id>_x / _y / _s
 │            already in metres, centre origin, home attacking +x
 └─ events:   kloppy EventDataset (same coordinates and orientation)
```

Whatever reader fills it, transform runs the same code.

### Player positions: kloppy's mapping + the DFL codes it misses
kloppy translates DFL's `PlayingPosition` codes (`IVL`, `DMR`, `STZ`…) into
its `PositionType`, but its table misses six codes used in the IDSSE
matches: `DMZ`, `IVZ`, `HL`, `HR`, `LM`, `RM` (17 player entries across the 7
matches). These came out as `Unknown`, e.g. J. Geis (`DMZ`, central
defensive midfielder). `_dfl_positions` fills them from
`DFL_POSITIONS_MISSING_IN_KLOPPY`. `HL`/`HR` are DFL's *halblinks /
halbrechts*: left / right central midfielders. The raw code is kept as
`provider_position`, and an unseen code stays `Unknown` visibly rather than
being guessed. Bench players who never came on have no code at all. The
proper long-term fix is adding these codes to kloppy itself.

### Two readers, one output (`--reader`)
| Reader | How | J03WPY, 5 fps | J03WPY, 25 fps |
|---|---|---|---|
| `stream` (default) | lxml reads the XML element by element and keeps only numbers in compact arrays. kloppy still reads the match information and the events | parse 21 s / 0.33 GB; pipeline 26 s / 0.56 GB | pipeline **32 s / 1.5 GB** |
| `kloppy` (reference) | `sportec.load_tracking` | > 2.5 GB (out of memory on a laptop with ~3 GB free) | ~3.5 GB+ (froze the laptop) |

**Why kloppy is so heavy here:** its sportec reader first builds a nested
Python dict `{period: {frame: {object: {attribute: "string"}}}}` for **every**
frame of every object (≈ 0.7 KB each × 3.4 M), and only *then* applies
`sample_rate`. Then it creates a Python `Frame` object per frame. Python
objects cost ~10–50× the raw numbers.

**Why we still use kloppy:** the same model comes out for SkillCorner, PFF,
Metrica… It reads our match information and events, and it is the
**reference** the streaming reader is checked against:
- `test_stream_reader_matches_kloppy`: identical `frames` and `positions`
  on the fixture, at 25 and 5 fps.
- `analysis/check_stream_vs_kloppy.py`: on J03WPY at 5 fps, identical rows,
  times, possession and ball state; coordinates equal to 1.8e-14 m.

The price: we own ~100 lines of DFL-specific reading code, so a change in
DFL's format would not be fixed for us by a kloppy update. The tests would
catch it. To stay identical, the stream reader copies kloppy's rules exactly,
including some quirks: frames are sampled by index over all frame ids in a
period, `time_s` uses the period start in whole seconds, and a missing
possession code counts as *away*.

### Decision 1: coordinate system → `secondspectrum`
- **Metres**, so speed and distance are physical (m/s, km).
- **Origin at the centre spot**: x ∈ [-52.5, 52.5], y ∈ [-34, 34] on a 105×68 pitch.

Other common systems: Opta/StatsBomb use 0–100 or 0–120 units, where 1 unit
in x ≠ 1 unit in y. You can't compute a speed in those units.

### Decision 2: orientation → `STATIC_HOME_AWAY`
In the raw data teams **swap ends at half-time**. If you average a centre
back's x over the match without fixing this, you get ≈ 0 (the centre line):
half the time at one end, half at the other. After the transform:

- home defends **-x**, attacks **+x**, in both halves
- away defends **+x**, attacks **-x**, in both halves

Check it: open `data/outputs/<match>/frame_p1_*.png` and `frame_p2_*.png`.
The blue team should look the same way round in both.

How the readers decide (kloppy's rule, copied by `_to_static_home_away`): in
the first frame of period 1, if home's players stand on average left of
away's, home attacks +x in periods 1 and 3, else in 2 and 4. In the other
periods every coordinate is rotated 180° (x → −x, y → −y). DFL's raw
coordinates are otherwise used as they are: they already are metres from
the centre spot.

Other options kloppy offers: `BALL_OWNING_TEAM` (whoever has the ball attacks
+x; good for possession models) and `ACTION_EXECUTING_TEAM` (for events).

### sample_rate
25 fps × ~95 min ≈ 140,000 frames × 23 objects ≈ 3.2 M positions. With the
stream reader the full match takes 32 s and 1.5 GB, so **all frames is the
default**. `--sample-rate 0.2` (5 fps) still works (26 s, 0.56 GB) when
memory is tight. Parsing takes ~21 s either way: that's the time to scan
370 MB of XML.

**Measured on J03WPY (Exercise 4, `analysis/compare_fps.py`):** 5 → 25 fps
changes outfield distance by −0.1%, HSR by −0.7%, sprint by −1.5% and top
speed by −0.2%. DFL's own 25 fps speed column agrees with both. Curves *do*
become straight lines between samples, but a runner barely curves in 0.2 s.
What really sets the numbers is the smoothing span in seconds (see
`add_kinematics`). So 5 fps is fine for physical metrics too. 25 fps matters
more for what comes next: pitch control needs velocities at the native rate.

---

## Stage 3 — Transform (`transform.py`)

### The four tables

| Table | Grain (one row =) | Key columns |
|---|---|---|
| `players` | player | player_id, team (home/away), name, position, provider_position (raw DFL code) |
| `frames` | frame | period_id, frame_id, time_s, ball_alive, possession (raw flag), possession_phase, time_since_switch_s, ball_x/y/z |
| `positions` | player × frame | period_id, frame_id, player_id, team, x, y, vx, vy, speed |
| `events` | event | event_type, time_s, team, player_id, x, y, end_x, end_y, result |

**Join key** between `frames` and `positions`: `(period_id, frame_id)`.
**Grain** is the most important property of any table. If you can't say in
one sentence what one row is, the table is wrong.

### Wide → long
Parse hands over one row per frame and a column per player
(`DFL-OBJ-002G3I_x`, …). We loop over players and stack them, so each player
becomes rows rather than columns. After that, "anything per player" is a
`groupby("player_id")`, and the schema is fixed. BigQuery needs that later.

### Velocity and speed: `add_kinematics`
1. **Smooth** x, y with a 0.3 s centred rolling mean. A 5 cm wobble over
   0.04 s already looks like 1.25 m/s, and differentiating amplifies noise.
   `smoothing_window` turns seconds into whole frames: 8 frames at 25 fps
   (0.32 s), 2 at 5 fps (0.40 s). It rounds halves **up** on purpose:
   `round(0.3 / 0.2)` is `round(1.4999…)` = 1 frame, so before this fix the
   5 fps runs were not smoothed at all
   (`test_smoothing_window_is_stable_across_frame_rates`).
2. **Differentiate:** `vx = Δx / Δt`, `vy = Δy / Δt`, `speed = √(vx² + vy²)`.
   Together, steps 1 and 2 are just a **secant**: the difference of two
   w-frame rolling means telescopes to `(x[i+w] − x[i]) / (w·dt)`. So the
   result depends on the time span `w·dt`, not on the frame rate.
3. **Break at gaps:** if Δt > 2.5× the normal step (substitution, missing data),
   velocity is set to NaN. Otherwise a gap would turn into a fake sprint.
   `test_kinematics_does_not_invent_sprint_across_gap` proves this.
4. **Drop impossible speeds** (> 12.5 m/s ≈ 45 km/h).

We keep DFL's own speed as `provider_speed`. **We found its unit by testing,
not by trusting:** our speed and theirs correlate at 0.94, and the median
ratio is 3.66 ≈ 3.6, so DFL reports km/h. That's written down as
`test_our_speed_matches_provider_speed_in_kmh`.

**Why compute our own when DFL gives one?** SkillCorner, PFF and others
compute speed differently or not at all. Computing it ourselves means a
"sprint" means the same thing for every provider.

### Possession phases: `add_possession_phase`
**Where the raw flag comes from.** Every ball `<Frame>` in the DFL XML carries
`BallPossession` (1 = home, 2 = away) and `BallStatus` (1 = in play). kloppy
turns it into `ball_owning_team` with `home if BallPossession == 1 else away`
(so a missing code would silently become *away*; J03WPY has none). We keep
it as `possession`. The flag is never empty: it keeps a team through dead
ball too.

**How noisy it is (J03WPY, 25 fps, `analysis/possession_diag.py`):** 6
switches per live minute, median spell 3.8 s. Spells under 2 s are 29% of
all spells but only 4% of live time. A→B→A blips under 1 s are 11% of
switches. During them the nearest player to the ball is ~1 m away and the
flag agrees with that player's team only 47% of the time: contested duels.

**Three ways to define possession phases:**

| Option | Pros | Cons |
|---|---|---|
| (a) smooth the provider flag (minimum duration / hysteresis) | simple, testable, keeps the provider's meaning | only as good as the flag; not every provider has one |
| (b) sequences from the events table | analysts' vocabulary (possession chains) | events are ~1 s off the tracking clock, 148 rows out of order, duels have no team: needs re-syncing first |
| (c) ball control from tracking (nearest player, distance, ball speed) | same for every provider; can grow into "time to ball" from pitch control | thresholds to calibrate; in-flight balls and duels are ambiguous |

**We use (a).** A flip only counts if the new team keeps the ball for at
least `POSSESSION_MIN_SPELL_S` (1 s). When it does, the switch is
**back-dated** to the moment the new team got the ball. The rule works on
*runs* (stretches of the same raw label) measured in **seconds**, so 5 and 25
fps give the same phases (306 vs 300 switches, down from 384–390). Only about
0.7% of live frames change label: this is a clean-up, not a revolution.
`time_since_switch_s` is there for transition metrics (e.g. "first 5 s after
a regain"). The function takes any per-frame team label, so a tracking-based
label (option c) can be fed through the same hysteresis later.

Tests: `test_possession_phase_ignores_short_flips` (known answer at 5 and 25
fps) and `test_possession_phase_starts_fresh_each_period_and_skips_opening_blip`.

---

## Stage 4 — Metrics (`metrics.py`)

### `physical_summary`: validation first
Distance, high-speed running (> 19.8 km/h), sprinting (> 25.2 km/h), top
speed, km per 90. **Use it to sanity-check:**

| Expect (elite outfield) | If you see instead | Likely cause |
|---|---|---|
| 9.5–12.5 km per 90 | 30+ km | speed in wrong units, or gaps not broken |
| top speed 30–36 km/h | 50+ km/h | glitches, too little smoothing |
| goalkeeper ~5 km | similar to outfield | positions mixed up between players |
| ~95 min for starters | ~45 min | one period lost in parsing |

### Top speed: the peak over 1 s (`peak_speed`)
"Top speed" in a match report means the fastest a player actually ran, held
long enough to be real. We take the **highest average speed over any full
second** (`TOP_SPEED_WINDOW_S`). A window touching a gap or a removed glitch
doesn't count. Why this statistic and not another (J03WPY, outfield,
`analysis/top_speed.py`):

| Statistic | Median (range) km/h | vs DFL's own speed, same statistic | 5 vs 25 fps |
|---|---|---|---|
| 99.9th percentile (old) | 28.9 (25.5–31.6) | measures a speed held ~6 s **in total**: a different question | 0.05 |
| single fastest frame | 33.5 (28.0–**44.9**) | 1.26 km/h off; one bad stretch sets it | 1.24 |
| **peak over 1 s** | **30.9 (27.8–33.4)** | **0.04** | **0.01** |
| peak over 2 s | 30.5 (26.7–32.9) | 0.46 | 0.01 |

So the earlier "top speeds look low" (25–31.6 km/h) was a definition issue,
not a data or frame-rate issue. 27.8–33.4 km/h is normal for a 2. Bundesliga
match. Tests: `test_top_speed_is_the_peak_over_one_second` (a sprint, a short
burst and a one-frame spike: only the sprint counts) and
`test_top_speed_window_does_not_cross_a_gap`.

### `team_shape_per_frame` / `team_shape_summary`: first tactical metric
Per frame and team, goalkeeper excluded:

- **width**: 90th − 10th percentile of y (robust to one touchline-hugger)
- **length**: deepest to most advanced outfield player
- **line_height**: own goal line → deepest outfield player (the defensive line)
- **centroid_x**: average distance from own goal

Then averaged **in possession** vs **out of possession** (from
`possession_phase`, see Stage 3), ball in play only →
`team_shape_summary.csv`. Typical reading: "Team A defends with a line 30 m
from goal and a 35 m-long block; in possession they stretch to 50 m wide."

### Split by ball third: `team_shape_by_third.csv`
`team_shape_per_frame` also labels where the ball is **as seen from each
team**: `defensive` (the third nearest its own goal), `middle` or
`attacking`. `team_shape_summary(shape, by=("team", "phase", "ball_third"))`
averages per team × phase × third. `share_pct` is the share of that team's
phase spent with the ball in that third.

**Why this split matters (J03WPY):** in the plain summary, line height is the
same in and out of possession (home 36.9 vs 36.9 m, away 31.5 vs 31.8). That
is **not** possession noise. Cleaning the flag moved it by ≤ 0.1 m, and so
did keeping only stable spells (`analysis/shape_by_spell.py`). Split by
third, the line is higher in possession **in every third**:

| Line height, in − out | defensive | middle | attacking |
|---|---|---|---|
| home | +5.2 m | +3.8 m | +5.6 m |
| away | +2.7 m | +3.5 m | +7.0 m |

The averages hide this because the **mix** of thirds differs. In possession,
a team spends 31–36% of its time building up from its own third (deep line).
Out of possession, it spends 31–36% of its time with the ball in its
attacking third, pressing the opponent's build-up (high line). Each phase is
weighted towards a different third, so the match averages cancel. This is
Simpson's paradox: **a pooled average can hide a difference that holds in
every subgroup.** Always ask what the mix is before comparing two averages.

**Known limitations (good first improvements):**
- Goalkeeper = `starting_position == Goalkeeper`. A substitute keeper would be
  counted as outfield.
- Red cards: frames with < 9 outfield players are dropped from the summary.
- Thirds are fixed 35 m bands. Line height still drifts with the ball
  *within* a third; a regression on ball depth would remove that too.

---

## Moving to GCP (later, nothing to do yet)

The layout was chosen so this is a small change:

| Local | GCP |
|---|---|
| `data/raw/` | Cloud Storage bucket `gs://<bucket>/raw/` |
| `data/processed/*.parquet` | same files in GCS → BigQuery external or loaded tables (grains above = table design) |
| `uv run python -m football_tracking.pipeline` | the same command in a container on **Cloud Run Jobs**, one job per match |
| loop over 7 matches | Cloud Run Jobs tasks in parallel, or Cloud Workflows |
| `FT_DATA_ROOT` env var | points at a mounted bucket (Cloud Run supports GCS volume mounts) |

The code itself barely changes; only `config.py` and the deployment around it
do.

---

## Exercises (the best way to really own this)

Do them in order, in a notebook (`uv run --with jupyterlab jupyter lab`, or VS Code with the
project's `.venv` as kernel), reading from `data/processed/J03WPY/`.

1. **Grain check.** Load `positions.parquet`. How many rows per frame? Why not
   always 22?
2. **Orientation.** Average `x` per player. Do home defenders come out negative
   and away defenders positive? Now skip the rotation (in a notebook, call
   `parse._stream_sportec_tracking` and stop before `_to_static_home_away`)
   and repeat. What happens to the centre backs?
3. **Smoothing.** Re-run `add_kinematics` with `smoothing_s=0` and `=1.0`.
   How do top speed and total distance change? Which would you trust?
4. **Sample rate.** Run the pipeline with `--sample-rate 0.2` and with all
   frames. Compare km per player. Explain the difference.
5. **Join events to tracking.** For every `PASS` in `events`, find the nearest
   frame by `period_id` + `time_s` and count how many opponents were within 5 m
   of the passer. That's your first "pressure" metric.
6. **Second match.** Run `--match J03WMX` (Köln vs Bayern). Compare Bayern's
   line height with Düsseldorf's. Is it what you'd expect?

Exercise 5 is the bridge to the next big step (pitch control / pressure
models).
