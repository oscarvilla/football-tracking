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
 ┌──────────────────┐  data/outputs/<match>/physical_summary.csv
 │ 4. metrics.py    │                        team_shape_summary.csv
 │    space_control │                        team_shape_by_third.csv
 │    (+ physics/)  │                        space_control.parquet
 └──────────────────┘                        space_control_summary.csv
                                             space_control_by_ball_third.csv
                                             frame_p*.png
```

`pipeline.py` only calls the stages in order. `config.py` holds paths and
constants. `plots.py` draws a frame on a pitch. `physics/` is the pitch
control engine (JAX) that `space_control.py` uses.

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
370 MB of XML. Space control adds ~11 s at either rate: 47 s / 1.7 GB at
25 fps, 41 s / 0.85 GB at 5 fps, and its shares agree within 0.1 points.

**Measured on J03WPY (`analysis/compare_fps.py`):** 5 → 25 fps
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

### Space control: `space_control.py` + the `physics/` engine
**Question:** how much of the pitch, and of each third, does each team
control?

**The idea: pitch control.** For every point of the pitch, ask who would get
there first. The model, from `physics/` (read its files in the order listed
in `physics/__init__.py`), works in three steps:

1. **Time to intercept** (`kinematics.py`). A player first keeps moving
   with their current velocity for a reaction time `tau_react` (0.525 s).
   From there they accelerate at `a_max` (4.75 m/s²) up to `v_max`
   (8.35 m/s ≈ 30 km/h) in a straight line. Velocity matters: a defender
   running towards their own goal is slow to reach a point behind them.
2. **From times to weights** (`pitch_control.py`). Relative to the fastest
   player, each player gets a logistic weight
   `1 / (1 + exp((t − t_min) / σ))` with σ = 0.45 s. The fastest player gets
   0.5, a player 0.45 s slower gets 0.27, and a player 2 s slower gets about 0.01.
   σ is the uncertainty in arrival time: a team with several players nearly
   as fast keeps a real share.
3. **Normalise per team:** `home = Σ home weights / Σ all weights`.
   Home + away = 1 at every point.

Do this at the 7,314 points of a 1 m grid and you have a **control surface**.
Its mean over a zone is the **share of that zone a team controls**: 0.6 means
it would win the race to 60% of the area.

**Why JAX?** Each physics function is written for *one* player and *one*
point, which keeps it readable. `jax.vmap` maps it over all players × all
points, and `jax.jit` compiles that into one fast function. `jax.grad`
differentiates the same function exactly (`gradients.py`, the "pressure
gradient"). We vmap once more over frames, 64 at a time. On this laptop that
gives ~300 surfaces/s. The code was copied unchanged from the owner's
KineticPitch-JAX project (`~/Documents/pitch_control`, commit `dc06e0b`),
with its 61 tests in `tests/physics/`.

**Choices, and their trade-offs:**

| Choice | Why | Cost |
|---|---|---|
| Same `v_max`, `a_max`, `tau_react` for every player (`physics/defaults.py`, the midpoints of plausible ranges) | No per-player fit yet; control then reflects *positions and movement*, not who is fastest | A fast winger's reach is underestimated. `metrics.peak_speed` could feed `v_max` later |
| The ball is not in the model | This is *space* control: whose territory is it? | Not "can this pass be completed" (that needs the ball's travel time) |
| No recalibration | `physics/recalibration.py` (bias 1.275) corrects *pass-success* probabilities, which the original project found under-confident | On a symmetric surface a bias would just tilt everything towards home |
| One frame per second of live play (`PITCH_CONTROL_EVERY_S`) | Control changes slowly. On J03WPY, 1 s vs 0.2 s differs by ≤ 0.3 percentage points in every team × phase × zone (`analysis/space_control_check.py`) | 3,350 surfaces in 11 s instead of 16,372 in 52 s |
| Skip frames where a team has < 9 tracked players | A missing player would hand their space to the opponent | J03WPY: none skipped (always 11 v 11) |

**Grain** of `space_control.parquet`: one row per sampled frame × team ×
zone. `zone` is `whole_pitch`, `defensive`, `middle` or `attacking` *as seen
from that team* (as for `ball_third`). The columns are `control_share` in
[0, 1], plus `phase` and `ball_third` as in team shape.
`space_control_summary.csv` averages per team × phase × zone (`control_pct`).
`space_control_by_ball_third.csv` adds `ball_third`.

**J03WPY** (home = Düsseldorf), % of each zone controlled:

| team, phase | whole pitch | defensive | middle | attacking |
|---|---|---|---|---|
| home, in possession | 56.9 | 87.3 | 57.7 | 25.7 |
| home, out of possession | 49.7 | 79.3 | 48.5 | 21.3 |
| away, in possession | 50.3 | 78.7 | 51.5 | 20.7 |
| away, out of possession | 43.1 | 74.3 | 42.3 | 12.7 |

Two readings:
- **Possession buys space.** A team controls ~7 points more of the pitch
  in possession. Split by ball third, the gap is larger: +10 to +13 points
  in every third, for both teams (`space_control_by_ball_third.csv`, whole
  pitch). As with line height, the pooled average mixes thirds. Here the
  pooling *shrinks* the difference instead of hiding it.
- **Home controlled more in every situation:** +5 to +9 points on the whole
  pitch, in each phase and each ball third.

**Known limitations (good next steps):**
- Per-player `v_max` from `peak_speed`, then check how much the shares move.
- Pass probability: needs passes synced to tracking (events are ~1 s off, see
  `analysis/clock_scan.py`), then pitch control at the receiver + the
  recalibration.
- The goalkeeper counts like any player, so each team "owns" its box.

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

## Decisions and metrics at a glance

A summary to keep up with the project: what each output means, and why each
component works the way it does. The sections above have the full reasoning.
Numbers are from J03WPY.

### What the numbers mean

| Output | One row = | Column | Meaning |
|---|---|---|---|
| `physical_summary.csv` | player | `distance_km`, `km_per_90` | Distance covered; per 90 min so substitutes compare with starters. Elite outfield: ~10–12 km per match |
| | | `hsr_m`, `sprint_m` | Metres above 19.8 km/h (high-speed running) and above 25.2 km/h (sprinting) |
| | | `top_speed_kmh` | Highest average speed over any full second. Elite: ~30–35 km/h |
| `team_shape_summary.csv` | team × phase | `width` | Spread across the pitch, 10th–90th percentile of y (m) |
| | | `length` | Deepest to most advanced outfield player (m) |
| | | `line_height` | Own goal line → deepest outfield player: how high the defensive line is (m) |
| | | `centroid_x` | Average distance of the outfield players from their own goal (m) |
| `team_shape_by_third.csv` | team × phase × ball third | `share_pct` | Share of that team's phase spent with the ball in that third |
| `space_control_summary.csv` | team × phase × zone | `control_pct` | % of that zone the team would reach first. Home + away = 100 in the same area |
| `space_control_by_ball_third.csv` | team × phase × ball third × zone | `control_pct` | The same, split by where the ball is |

`phase` is `in_possession` / `out_of_possession` from `possession_phase`.
`ball_third` and `zone` are seen from the team: `defensive` = nearest its
own goal.

### Why each component works the way it does

| Component | Decision | Why | Evidence |
|---|---|---|---|
| Ingest | Raw XML is downloaded once and never edited | Every result can be rebuilt from the same input | — |
| Parse: reader | Our own streaming XML reader (`--reader stream`) | kloppy loads every frame into memory before sampling (> 3 GB) | Identical output to kloppy (max diff 1.8e-14 m); full match in 1.5 GB |
| Parse: coordinates | Metres, centre spot = (0, 0) | Distances and speeds read directly in metres | — |
| Parse: orientation | Home attacks +x in **both** halves | Without it teams swap ends at half time, and "how high is the line" would mix two directions | `test_orientation_is_static` |
| Parse: positions | Fill the DFL codes kloppy maps to Unknown (DMZ, IVZ, HL, HR, LM, RM) | Team shape excludes goalkeepers by position, and summaries group by it | No coded player is Unknown in any of the 7 matches |
| Frame rate | All 25 fps by default | It fits in memory now; 5 fps (`--sample-rate 0.2`) stays as a fallback | 5 vs 25 fps: distance −0.1%, top speed −0.2% |
| Tables | Long format, one stated grain per table | "Per player" is a `groupby`; the schema doesn't change with the roster | J03WPY: 22 rows per frame in every frame (only players on the pitch) |
| Velocity | Smooth over 0.3 s, then differentiate | Differentiating amplifies tracking noise; the result depends on the time span, not the frame rate | `smoothing_window` rounds halves up: the old `round(0.3/0.2)` = 1 frame skipped smoothing at 5 fps |
| Velocity gaps | NaN velocity across gaps; drop speeds > 45 km/h | A substitution gap would otherwise look like a sprint | `test_kinematics_does_not_invent_sprint_across_gap` |
| Possession | A change counts only if the new team keeps the ball ≥ 1 s | 11% of switches are sub-second A→B→A blips, mostly contested duels | `analysis/possession_diag.py` |
| Top speed | Peak of the 1 s rolling mean | The 99.9th percentile measured a speed held ~6 s in total, ~2 km/h lower | Median 30.9 km/h, within 0.04 km/h of DFL's own speed |
| Team shape | Goalkeeper excluded; frames with < 9 outfield players dropped | The keeper would define "line height"; red cards distort shape | — |
| Ball-third split | Report shape and control per ball third too | Pooled in/out averages mix thirds (Simpson's paradox) | Line height is the same in/out overall but 3–7 m higher in possession within every third |
| Space control: model | Physics pitch control (reaction, acceleration, top speed), JAX | Who reaches each point first, with movement taken into account | 61 engine tests copied with the code |
| Space control: players | Same speed/acceleration/reaction for everyone | No per-player fit yet: control reflects positions and movement | — |
| Space control: sampling | One frame per second of live play | Control changes slowly | 1 s vs 0.2 s: ≤ 0.3 points; 11 s instead of 52 s |
| Space control: no recalibration | The 1.275 bias is for pass probabilities | On symmetric space control it would favour home | — |

### What J03WPY says

- **Physical:** distances and top speeds land in elite ranges, so the parse,
  units and smoothing are trustworthy.
- **Shape:** within every ball third, both teams hold a higher line in
  possession. The plain average hides it because teams in possession spend
  more time building up from deep.
- **Space:** a team controls ~7 points more of the pitch in possession,
  10–13 points within each ball third. Düsseldorf (home) controlled 5–9
  points more than Nürnberg in every phase and third.

### Open questions (not done yet)

- **Events ↔ tracking sync:** event clocks are ~1 s off the tracking clock
  (`analysis/clock_scan.py`). Syncing them unlocks pass-level metrics: pressure
  on the passer, and pass-success probability from pitch control +
  recalibration.
- **Other matches:** everything above is one match. Running the other six
  (e.g. J03WMX, Köln vs Bayern) would show which findings generalise.
- **Per-player speed in space control:** use each player's `top_speed_kmh`
  as `v_max` and see how much the shares move.
