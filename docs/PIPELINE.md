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
 │    event_sync    │  every event on its tracking frame (+ sync/, ELASTIC)
 └──────┬───────────┘
        ▼
 ┌──────────────────┐  data/outputs/<match>/physical_summary.csv
 │ 4. metrics.py    │                        team_shape_summary.csv
 │    space_control │                        team_shape_by_third.csv
 │    (+ physics/)  │                        space_control.parquet
 │    passes        │                        space_control_summary.csv
 └──────────────────┘                        space_control_by_ball_third.csv
                                             passes.parquet
                                             pass_summary.csv, pass_summary_players.csv
                                             frame_p*.png
        │   (every match run)
        ▼
 ┌──────────────────┐  data/outputs/comparison/matches.csv
 │    compare.py    │                         team_match.csv
 │  (across matches)│                         team_match_phase.csv
 └──────────────────┘                         player_match.csv
```

`pipeline.py` only calls the stages in order, for one match. `compare.py`
runs after it, over every match already run. `config.py` holds paths and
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

### Match information: `match_info`
The match information XML also has a header: competition, season, matchday,
kick-off, both teams, the official score (`Result="0:1"`) and the line-up
each team announced (`LineUp="4-2-3-1"`). `parse.match_info` reads only that
element into a flat dict, for `compare.py`. The official score counts own
goals, which a goal count from events can miss. On the 7 matches the two
agree.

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
370 MB of XML. Space control adds ~11 s at either rate, and its shares agree
within 0.1 points. Event sync adds ~70 s and runs at 25 fps only (its windows
are in frames). The full run: 113 s / 2.0 GB at 25 fps, 41 s / 0.85 GB at
5 fps without sync.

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
| `events` | event | event_type, time_s (logged), utc_timestamp, team, player_id, x, y, end_x, end_y, result, spadl_type, synced_frame_id, receive_frame_id, sync_score, synced_time_s |

**Join key** between `frames` and `positions`: `(period_id, frame_id)`.
An event joins the tracking on `synced_frame_id` (or `receive_frame_id`) =
`frame_id`. Never join on the logged `time_s` (see Event sync below).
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
| (b) sequences from the events table | analysts' vocabulary (possession chains) | logged times are ~0.5 s late with a wide spread, 148 rows out of order, duels have no team: use `synced_frame_id` (Event sync) |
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

### Event clock: `add_event_clock`
kloppy puts each event in the period it appears under in the XML. DFL appends
corrections at the end of the file, so 13 first-half events of J03WPY came
out as second-half events with a negative `time_s` (e.g. a recovery at
11:02 UTC, `time_s` = −3,654 s). `add_event_clock` keeps DFL's wall-clock
`EventTime` as `utc_timestamp`. It takes the period from that time (between
the half's KickOff and FinalWhistle) and recomputes `time_s` on kloppy's
clock, where zero is the half's KickOff event. Events kloppy creates itself
(`BALL_OUT`) have no DFL time and keep kloppy's values.
Test: `test_event_clock_moves_a_late_logged_event_back_to_its_half`.

### Event sync: `event_sync.py` + the `sync/` package (ELASTIC)
**Why.** DFL events are typed in by operators during the match, so their
times are approximate. Measured against 1,202 events of J03WPY that three
people timed frame by frame (the ELASTIC benchmark, see below), the logged
time is a median 0.4–0.7 s late, and only 31–39% of events are within 0.5 s.
5% are more than 4.8 s off. It is not a clock offset: even the best single
shift per half leaves a median error of 0.8–1.0 s
(`analysis/sync_baseline.py`). The KickOff event itself is logged ~1 s
before the first tracking frame in both halves. Any metric that joins an
event to the tracking ("where were the opponents when he passed?") needs
the frame of the actual touch.

**The method we copied: ELASTIC** (Kim et al., CIKM 2026,
github.com/hyunsungkim-ds/elastic, MPL-2.0). It was built and benchmarked on
this very dataset. It does not trust the logged time or location, only the
order of events, and reads the trajectories instead:

1. **Episodes.** It cuts the match into stretches of continuous live play
   and aligns each one separately.
2. **End points.** It inserts virtual events: `control` (the next player
   receives) between two actions of different players, `out` before throw-ins,
   goal kicks and corners, and `goal` after a scored shot. This is how a pass
   gets a receive frame as well as a kick frame.
3. **Candidate frames.** It keeps only frames where a touch is physically
   possible: a player is at their closest to the ball (≤ 3 m, ball ≤ 4 m
   high), the ball's acceleration peaks, or the ball crosses a line.
4. **Scores.** Each event × candidate pair gets a score in [0, 1], an equal
   mix of ball acceleration, player–ball distance, how far the ball travels
   after a kick (or before a reception) and how the distance is changing. The
   score is 0 if the candidate belongs to another player.
5. **Alignment.** Needleman–Wunsch, the DNA sequence-alignment algorithm,
   picks the best-scoring matching that keeps events in order. Two events may
   share a frame (a dispossession and its tackle). A match scoring < 0.5 is
   left unsynced rather than guessed.

The step from DFL's vocabulary to these action types matters too
(`sync/sportec_events.py`). DFL's catch-all "OtherBallAction" is resolved
from its neighbours. A touch by the intended receiver of a failed pass is an
interception; one next to a ground duel is a tackle or a dispossession.

**Why copy it rather than write our own?** It has the best published accuracy
on our data, and the authors' hand-timed events let us check our copy
exactly. ETSY (KU Leuven) and DataBallPy score each event in a time window
and rely on the logged event *location*. That location is often nearer the
reception than the kick. The paper reports 54% and 75% of starts within 2
frames for them, against 96.5% for ELASTIC.

**Checked on our tables** (`analysis/elastic_benchmark.py`, J03WPY):

| Input events | Event starts within 2 frames (0.08 s) | Receptions within 2 frames | Unsynced |
|---|---|---|---|
| authors' corrected list (1,202) | 96.3% (paper, 3 matches: 96.5%) | 95.1% (paper: 95.2%) | 0.6% |
| DFL's raw events, as in the pipeline (1,131 shared) | 96.1% | 93.4% | 0.5% |

The other two hand-timed matches agree. On DFL's raw events, J03WMX gives
96.4% / 94.5% and J03WN1 gives 95.7% / 91.7% (starts / receptions within
2 frames).

**What lands in `events`** (grain unchanged: one row per event). The new
columns are NaN for events ELASTIC doesn't handle: cards, substitutions,
DFL's `Delete` records, duel summaries (`TacklingGame`) and kloppy's
`BALL_OUT`.
- `spadl_type`: the action type ELASTIC used (pass, interception, tackle…).
- `synced_frame_id` / `synced_time_s`: when the action really happened.
- `receive_frame_id`: when a pass, cross, shot… was received. It is set only
  if a later event shows who touched next, so the last action before a
  stoppage often has none.
- `sync_score`: the alignment score.

J03WPY: 1,155 of 1,572 events synced, 98% of passes, 96% with a receive frame.

**Glue we wrote** (`event_sync.py`): ELASTIC's inputs come from our `frames`
and `positions`. The origin moves to the bottom-left corner (ELASTIC's
convention), players get ids like `home_23`, and ELASTIC computes its own
Savitzky–Golay velocities so its tuned thresholds still hold. Two pandas-3
details are handled: text columns as `object` and times in nanoseconds.
Test: `test_two_passes_land_on_their_kick_and_reception_frames`, a synthetic
clip whose logged times are 0.7 s late and 0.5 s early.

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
- The goalkeeper counts like any player, so each team "owns" its box.

### Passes: `passes.py`
**Question:** under how much pressure was each pass played, and how risky
was the space it went to?

Every pass is read at its **synced kick frame** and its **receive frame**
(Stage 3, Event sync). The tracking at the *logged* time is useless for this:
it is ~0.4 s late with a 0.8 s typical error, so the ball is often already
travelling.

Per pass (`passes.parquet`, one row per synced DFL `PASS` event):
- **Where:** `start_x/y` is the ball at the kick and `end_x/y` the ball at
  the receive frame; also `length_m` and `duration_s`.
- **Height:** `peak_ball_z_m`, the highest the ball got between kick and
  reception, and `aerial` = above 2 m (`config.AERIAL_HEIGHT_M`): a lofted pass.
- **Pressure on the passer**, all at the kick frame:
  - `nearest_opponent_m`, and `opponents_within_radius` within
    `PRESSURE_RADIUS_M` = 3 m (about one stride, a convention).
    `under_pressure` is nearest ≤ 3 m. Plain geometry.
  - `time_to_pressure_s`: the fastest opponent's time to reach the ball,
    from the time-to-intercept model pitch control is built on. It knows
    speed, running direction and reaction time: "how long did the passer
    have?" An opponent standing on the ball still needs the 0.525 s
    reaction time, so that is the floor.
  - `control_at_passer`: the passing team's pitch control where the ball
    is. ~1: the passer is in his team's space; ~0.5: contested.
  - `presser_id`: the fastest opponent, the one behind `time_to_pressure_s`.
    It is there for "who presses" questions: his role, his team's pressing
    height.
- **Descriptive context** (step 4 of the trajectory model; in no model, for
  splits, controls and visualisations):
  - `direction`: forward / sideways / backward from the launch velocity,
    seen from the passing team: within 45° of the line to the opponent's
    goal, within 45° of the line to its own goal, the rest. Known at the
    kick; it agrees with the direction to where the ball ended on 95.8% of
    passes (the analyses in `INSIGHTS.md` use the latter). Missing for the
    1.5% of passes with no launch velocity.
  - `third`: defensive / middle / attacking third where the pass starts,
    seen from the passing team.
  - `opponents_nearby`, `opponents_nearby_ahead`, `opponents_nearby_behind`:
    opponents within 5 m of the passer (`config.NEARBY_RADIUS_M`), and how
    many of them are nearer the goal he attacks or nearer his own. Ahead
    and behind are seen from the pitch, not from the pass: combine with
    `direction` for "in the way of the pass".
  - `opponents_reaching_path`: the traffic in the pass lane. Opponents who
    could get to the predicted path no later than the ball, where it can be
    played, before the likely receiver can get to it (expected arrival
    times, no spread). The lane is the pass's own, so it already follows
    the pass's direction.
- **Pass probability:** `control_at_target` is the passing team's pitch
  control at the kick frame, at the point where the ball was received or won.
  It is the same physics model as space control: "if the ball goes there,
  who gets there first?" `p_success` is that value calibrated as a
  probability, with one curve for ground passes and one for aerial passes
  (see below):
  - ground: `sigmoid(2.728 · logit(p) + 1.246)`
  - aerial: `sigmoid(1.572 · logit(p) + 0.433)`
- **Label:** `completed` is True for COMPLETE and False for INCOMPLETE (an
  opponent won it). OUT passes are kept but unlabelled, because nobody won them.
- **No intended receiver for failed passes.** DFL's `Recipient` is the
  player who *got* the ball: the teammate on a completed pass, the opponent
  who won it on a failed one (all 1,217 failed passes of the 7 matches).
  Who the pass was meant for is not in the data. Guessing it from the
  ball's direction in the first 0.3 s picks the right teammate on only
  72–76% of completed passes; `likely_receiver_id` (below, first touch at
  the kick) picks him on 92.4%.
- **First touch at the kick** (`first_touch_at_kick`, step 3 of the
  trajectory model, see "How the ball travels"): from what is known when
  the ball is struck, who would control it first?
  - `p_teammate_first`, `p_opponent_first`, `p_nobody`: the chance that a
    teammate, an opponent or nobody (out of play, never reached within 5 s)
    controls the ball first. They add up to 1.
  - `likely_receiver_id`, `p_likely_receiver`: the teammate with the highest
    chance, and that chance. For a failed pass, the best guess of whom it
    was meant for.
  - `predicted_peak_z_m`: the highest point of the predicted path, so
    "lofted" (above 2 m) is known at the kick.
  - `p_success_kick`: **the pass probability judged at the kick**, next to
    `p_success`. It never looks at where the ball ended, so a failed pass
    is judged as struck, not at the spot where it was cut out. Calibrated
    and validated in step 3b (see "How the ball travels"):
    - ground: `sigmoid(1.182 · logit(q) + 1.272)`
    - lofted: `sigmoid(0.685 · logit(q) + 0.160)`

    with `q = p_teammate_first / (p_teammate_first + p_opponent_first)`.

This is the original pitch_control project's definition, with two upgrades:
the real kick frame instead of the logged time, and the tracked end point
instead of the logged one. Note what it measures: how safe the space the
ball *went to* was. A failed pass is scored where the opponent won it. It is
not a judgement of the decision.

`pass_summary.csv` (per team) and `pass_summary_players.csv` (players with
≥ 20 labelled passes) give:
- `completion_pct`;
- `expected_pct`, the mean `p_success`: what an average passer would
  complete from the same situations;
- `above_expected_pp`, the gap between the two in points;
- `under_pressure_pct`, and `pressed_above_expected_pp`: the same gap over
  the under-pressure passes only, "who holds up when closed down";
- `median_time_to_pressure_s` and `aerial_pct`.

**Does the model work as a probability?** `analysis/pass_calibration.py`
scores the same 853 labelled passes of J03WPY three ways:

| Frame, target | ROC-AUC | Log loss, raw | with 1.275 | Best bias on this match |
|---|---|---|---|---|
| logged time, logged target (the original project's setup) | 0.854 | 0.527 | 0.372 | 1.425 |
| logged time, tracked target | 0.909 | 0.417 | 0.320 | 1.175 |
| **synced kick, tracked target (pipeline)** | **0.941** | 0.360 | **0.295** | 1.025 |

ROC-AUC is the chance that a random completed pass scores above a random
failed one, so 0.5 is useless and 1 is perfect. Log loss punishes confident
mistakes; a coin flip scores 0.693. Read the table this way:
- **Sync is the biggest gain.** Ranking goes from 0.854 to 0.941 because
  the model finally sees the players where they were at the kick.
- **Much of the "under-confidence" was a timing artefact.** On unsynced
  passes this match wants a bias of 1.425. On synced ones it wants 1.025.
  1.275, fitted on 9 unsynced matches, still lowers log loss from 0.360 to 0.295.
- **The shape is off, not just the level.** With 1.275, passes rated 50–70%
  were completed only 27% of the time, while passes rated above 80% were
  completed *more* often than predicted. A curve that is too flat calls for
  a slope as well as a shift.

**The calibration we use: Platt scaling, checked across all 7 matches.**
`p_success = sigmoid(a · logit(p) + b)` is a logistic regression on the
log-odds of the raw control. The slope `a` sharpens the curve and the shift
`b` moves it. It is monotonic, so the ranking (ROC-AUC) is untouched.
`analysis/pass_calibration_multi.py` fits it on six matches and scores it on
the seventh, for each match in turn (5,814 synced, labelled passes):

| Candidate | Log loss (held out) | Brier | Mean predicted (actual 79.9%) | Better than fixed 1.275 in |
|---|---|---|---|---|
| raw pitch control | 0.374 | 0.115 | 66.7% | — |
| shift 1.275 (original project, unsynced) | 0.327 | 0.107 | 84.4% | — |
| shift refitted on synced passes | 0.318 | 0.099 | 79.9% | 7 of 7 matches |
| **slope + shift (Platt)** | **0.277** | **0.085** | 79.9% | **7 of 7 matches** |

The fitted values barely move between folds (slope 2.30–2.38, shift
0.91–1.00). Fitted on all seven they are a = 2.346 and b = 0.952 (since
split into a ground and an aerial curve, below). On held-out passes, predicted
and actual completion agree within ~7 points in every probability band. The
original 1.275 now overshoots (84% predicted vs 80% actual): part of what it
corrected was the timing error that sync removed. It stays in
`physics/recalibration.py` as the original project's value for unsynced
passes.

**Tried and not adopted: the ball's flight time.** The model asks who
reaches the target first, not who gets there before the ball does. A long
ball takes ~3 s to land, and a player who is there earlier still has to
wait for it. `analysis/pass_flight_time.py` tests two ways to add that, with
`t_ball = length / v_ball`:

- *hard*: each player's arrival is `max(tti, t_ball)`. Everyone who beats
  the ball ties.
- *soft*: the logistic starts from `max(earliest tti, t_ball)` instead of
  the earliest tti. Players who beat the ball saturate towards full weight;
  when the ball beats everyone it is the current model.

`v_ball` and the Platt fit were chosen on six matches and scored on the
seventh (nested leave-one-match-out, 5,814 passes):

| Model | Log loss (held out) | Brier | ROC-AUC (pooled) |
|---|---|---|---|
| **current (no ball)** | 0.277 | **0.085** | **0.931** |
| hard, v_ball 12–16 m/s | 0.273 | 0.087 | 0.929 |
| soft, v_ball 12 m/s (chosen in 7 of 7 folds) | **0.268** | 0.086 | 0.931 |

The soft form lowers log loss in every match: it makes fewer confident
mistakes. But it ranks passes no better, its Brier is slightly worse, and
passes over 45 m become *more* over-rated (−5.1 pp, from −1.7). Because
`expected_pct` is an average of probabilities, that bias would make the
players who play long balls (goalkeepers, centre-backs) look worse. The
decision rule, set before running it, was "adopt only if log loss and AUC
both improve", so the pipeline keeps the plain model.

**What the long-pass miss really is: aerial balls.** Split by the ball's
peak height in flight (`ball_z` from tracking), all 7 matches:

| Length | Aerial (> 2 m): n, actual − predicted | Ground: n, actual − predicted |
|---|---|---|
| < 20 m | 539, −2.4 pp | 3,138, +1.5 pp |
| 20–30 m | 289, −6.6 pp | 930, +2.7 pp |
| 30–45 m | 335, −9.1 pp | 237, +3.2 pp |
| > 45 m | 304, −3.1 pp | 19 (too few) |

A ball in the air is a header or a duel at the landing spot, not a race to
it, and the model only sees the race. Ground passes are slightly
*under*-rated at every length. Length mostly stands in for height: long
passes are aerial. So the fix is an aerial term in the calibration, not
flight time (next section).

**Pressure on the passer, and the aerial curves.**
`analysis/pass_pressure.py` computes `time_to_pressure_s`,
`control_at_passer` and `aerial` for the 5,814 labelled passes of the 7
matches and asks three questions. The tables were made with the single
Platt curve, before the aerial split.

*1. Does pressure lower success?* Yes, and the model already expects it.
Expected = mean `p_success` of the current model (ground/aerial curves);
± is the 95% interval of the completion rate from the band's size alone;
backward = heading within 45° of the passer's own goal:

| Time to pressure | Passes | Completed | Expected | Difference | Median length | Backward |
|---|---|---|---|---|---|---|
| < 1 s | 195 | 73.8% ± 6.2 | 76.6% | −2.8 pp | 9.6 m | 32% |
| 1–1.25 s | 709 | 79.5% ± 3.0 | 79.3% | +0.3 pp | 12.6 m | 27% |
| 1.25–1.5 s | 1,333 | 77.4% ± 2.2 | 79.2% | −1.8 pp | 13.8 m | 19% |
| 1.5–2 s | 1,861 | 77.2% ± 1.9 | 77.5% | −0.3 pp | 16.3 m | 13% |
| ≥ 2 s | 1,716 | 85.5% ± 1.7 | 83.6% | +1.9 pp | 20.3 m | 8% |

Completion is not a smooth function of pressure. Cut into ten equal bands,
it is flat at 76–78% from 0.65 s to ~2 s and jumps to 84–86% beyond 2 s
(nearest opponent ~7 m or more). Within the pressed range players
compensate: the more pressed, the shorter and more backward the pass. The
model's expectation is flat there too, so it sees the compensation. The
"Difference" column is noise: every value is inside its band's interval.
Split by direction, more time *does* mean more success (forward passes
58% → 72%); the pooled curve is flat because pressed players pass backward
more, and backward passes almost always arrive. By pitch third, in the
attacking third completion *falls* as the passer gets freer, because free
attackers cross (`docs/INSIGHTS.md`, insight 1; `analysis/pressure_bands.py`).

The median pass gives the passer 1.6 s. In this data the kinematic
measure carries the same information as the plain distance (correlation
0.97): an opponent who can close down fast is, almost always, simply close.

*2. Why does the model already expect it?* Because pressure changes the
choice of pass:

| Time to pressure | Median length | Aerial | Median control at target | Median control at passer |
|---|---|---|---|---|
| < 1 s | 9.6 m | 23% | 0.59 | 0.39 |
| 1.5–2 s | 16.3 m | 24% | 0.66 | 0.61 |
| ≥ 2 s | 20.3 m | 31% | 0.84 | 0.90 |

A pressed passer plays half as far, into space that is contested. The model
scores the target, so it sees the harder pass. Within the same `p_success`
band there is a small residual effect on risky passes (rated ≤ 0.8): the
most pressed complete 6–9 points fewer than expected, the least pressed
1–3 more. On safe passes (rated > 0.95) pressure makes no difference.

*3. Does anything improve the model?* Logistic regressions on
`logit(control_at_target)` plus each candidate, fitted on six matches and
scored on the seventh:

| Model | Log loss | Brier | ROC-AUC | Better in |
|---|---|---|---|---|
| single curve (before) | 0.2772 | 0.0849 | 0.9310 | — |
| + pressure | 0.2772 | 0.0848 | 0.9311 | 6 of 7 |
| + control at passer | 0.2774 | 0.0850 | 0.9309 | 1 of 7 |
| + aerial, same slope | 0.2740 | 0.0846 | 0.9320 | 5 of 7 |
| **+ aerial, own curve (adopted)** | **0.2692** | **0.0840** | **0.9332** | **7 of 7** |
| + aerial own curve + pressure | 0.2683 | 0.0837 | 0.9336 | 6 of 7 vs the adopted one |

The aerial curve is adopted: better on every measure and in every match,
and the aerial miss goes from −4.9 to 0.0 points (ground passes from +1.7
to 0.0). Fitted on all 7 matches: ground `sigmoid(2.728 · logit(p) + 1.246)`,
aerial `sigmoid(1.572 · logit(p) + 0.433)`, in `config.PASS_CALIBRATION`.
The aerial curve is flatter (the race to the spot matters less when the
ball lands in a duel) and lower (lofted passes are harder).

Pressure on top passes the "log loss and AUC both improve" rule only on
paper: −0.0009 log loss (0.3%) for one more input. It stays out of the
model and in the tables, where it describes the passes. A minimum gain
belongs in the rule from now on. Passer control adds nothing.

**How the ball travels (step 1 of a trajectory model).** The model above
scores where the ball *ended*, so for a failed pass it looks at the spot
where the opponent won it. The next model asks a question that comes before
the outcome: *where would the ball have gone if nobody touched it, and who
would reach it first along the way?* That needs the ball's physics,
measured here from tracking rather than assumed (`analysis/ball_flight.py`,
all 7 matches).

*Launch* (`passes.launch_velocity`, new columns in `passes.parquet`):
- `launch_frame_id`: the frame of the kick, found as the **impulse**, the
  frame where the ball's velocity vector changes most within ±3 frames of
  the synced kick. Speed alone would miss one-touch passes, where the ball
  arrives about as fast as it leaves. It lands within one frame of the
  synced kick frame for 91% of passes.
- `launch_vx/vy`, `launch_speed_ms`: a straight line fitted through the
  ball's positions over the next 6 frames (0.24 s), i.e. the mean velocity
  over the first quarter-second. It is ~1 m/s below the speed at contact,
  because the ball is already slowing, but it is steady: shifting the window
  by a frame moves it ≤ 0.6 m/s for 90% of passes, against 1.7 m/s for a
  curve fitted to extrapolate back to the foot.
- `launch_vz`, `launch_elevation_deg`: the vertical speed at the kick. Two
  fits of the height compete, a ball in flight (`z + g·t²/2` is a straight
  line) and a ball on the ground (`z` is). Gravity must not be added for a
  rolling ball, because the grass holds it up; doing so invented 1.4 m/s of
  lift on every ground pass (caught by a test).

| Passes | Count | Launch speed (median, p90) | Elevation (median, middle 80%) |
|---|---|---|---|
| ground (peak ≤ 2 m) | 4,295 | 14.8, 21.9 m/s | 1°, −1° to 12° |
| lofted (peak > 2 m) | 1,520 | 17.2, 26.6 m/s | 23°, 13° to 42° |

Passers weight the ball to the distance: ground passes under 10 m leave at
9.8 m/s, 20–30 m at 19.4 m/s, over 45 m at 24.2 m/s. So the launch speed
carries the passer's intention, even for a pass that was cut out.

*Deceleration*, measured frame by frame as a function of speed (velocities
from positions smoothed over 0.2 s; frames within 7 of a kick, touch or
landing dropped so contact never counts):

| Speed | In the air (horizontal) | Rolling (peak ≤ 0.5 m) | Difference: the grass |
|---|---|---|---|
| 4 m/s | 0.5 m/s² | 1.4 m/s² | 0.8 |
| 6 m/s | 0.8 | 2.0 | 1.2 |
| 8 m/s | 1.2 | 4.7 | 3.5 |
| 10 m/s | 1.5 | 7.3 | 5.7 |
| 14 m/s | 2.7 | 9.0 | 6.3 |
| 20 m/s | 6.8 | 12.3 | 5.6 |

- **In the air** the ball only fights air drag, which grows with the square
  of the speed: above 10 m/s the deceleration is about 0.016·v², which
  means a drag coefficient of ~0.3, the textbook value for a football. The
  tracking reproduces real physics.
- **On the ground** there is the same drag plus the grass: about 6 m/s²
  while the ball is fast, about 1 m/s² once it is slow, switching between 6
  and 10 m/s. A firmly struck ball first skids, then rolls. For a hollow
  sphere struck without spin, simple mechanics puts the switch at 60% of the
  launch speed: for launches of 10–17 m/s, that is 6–10 m/s, as measured.
- **Height** follows gravity: a parabola fitted to the height of 559 lofted
  passes, from kick to first landing, gives g = 9.4 m/s² (median; true
  9.81). The tracked height is noisier than x and y. Median flight 1.56 s.

*Which law predicts the ball best?* (`analysis/ball_path_laws.py`) Each
pass starts from its measured state 0.14 s after the kick (the middle of the
launch window), each candidate law moves it forward in 0.01 s steps, and the
prediction is compared with the tracked ball at fixed times after the kick,
while nobody has touched it. The laws' numbers come from the deceleration
measurements above, not from minimising this error.

| Law | Median error, ground, 0.5 / 1 / 2 s | Lofted, 0.5 / 1 / 2 s | Best in |
|---|---|---|---|
| constant velocity | 0.47 / 3.06 / 12.6 m | 0.36 / 2.45 / 11.3 m | — |
| one exponential per state | 0.20 / 0.79 / 1.89 m | 0.21 / 1.10 / 3.76 m | — |
| the measured table | 0.20 / 0.79 / 1.86 m | 0.16 / 0.87 / 2.97 m | — |
| **physics: drag + skid, then roll** | **0.20 / 0.70 / 2.42 m** | **0.16 / 0.87 / 2.88 m** | **7 of 7 matches** |

The physics law is the most accurate overall in every match (median 0.54–0.81
m over all times and passes) and has four numbers that each mean something.
Its weakness: ground balls still rolling after 2 s are predicted ~1.5–2.4 m
too far, where the table does better: real grass slows a slow ball a bit more
than 1 m/s². Those are the slowest 20% of ground passes, so physics is kept.

It lives in `physics/ball.py` (`ball_path`, `ball_paths` for many passes),
the first file in `physics/` written for this repo rather than copied. The
tests check it against closed forms: a 10 m/s ground pass skids 4.52 m and
rolls 14.22 m more (`ln((a + c·v₀²)/(a + c·v²)) / 2c` for each phase); a
ball thrown up at 9.81 m/s lands after 2 s; in the air only drag acts
(`x = ln(1 + c·v₀·t)/c`). Run against the tracking, the module reproduces
the law's accuracy within 0.03 m.

*Who reaches the ball first along its path?* (`physics/first_touch.py`,
step 2b). Pitch control asks who reaches a fixed point first; a pass is a
ball that moves, and it can be cut out anywhere along the way or run out of
play. Following Spearman's physics-based pass model, at every 0.04 s of the
path:

1. **Who could be there?** Each player's time to intercept the ball's
   position becomes a probability of being there by then (a logistic curve).
2. **Can it be played?** Only below 2.5 m (a header) and only while in
   play: once the ball leaves the pitch it stays out. A ball that starts
   outside the lines, as a throw-in does by a few centimetres, is in play
   once it comes in.
3. **Does someone take it?** Players who are there gain control at 4.3 per
   second each; within a step the ball goes to each in proportion to his
   chance of being there.

Output: each player's chance to be first to control the ball, and the chance
that nobody does. The passer is excluded.

Your pass cone needs no extra rule: it comes out of the timing. A 19 m/s
ground pass to a teammate 30 m away, with one defender always 4 m off the
line:

| Defender's distance from the passer | 3 m | 6 m | 10 m | 15 m | 20 m | 25 m |
|---|---|---|---|---|---|---|
| His chance to win the ball | 1% | 2% | 8% | 38% | 73% | 68% |

(At 25 m he competes with the receiver.) A lofted ball over a defender
standing under its path drops his chance from 38% to 5%.

*Spread of arrival times, a convention that matters.* In Spearman's model,
as in Laurie Shaw's open Friends-of-Tracking code, 0.45 s is the standard
deviation of a player's arrival time, so the logistic's scale is
0.45·√3/π = 0.25 s. The copied pitch control uses 0.45 s as the scale itself,
a curve 1.8× wider. That is harmless there, where only the gaps between
players matter. Along a path the tails add up: with the wide curve, the
defender 10 m from the passer, who cannot reach the line until the ball is
long gone, still won 42% instead of 8%. `first_touch` uses Spearman's
convention; pitch control is unchanged.

*First check on real passes* (`analysis/first_touch_check.py`, all 7
matches, nothing fitted yet). Using only what is known at the kick (launch,
players' positions and velocities):

| Score for completed vs intercepted (ROC-AUC) | |
|---|---|
| **first touch, before the kick** | **0.895** (0.878–0.904 per match) |
| current model (control where the ball ended: partly sees the outcome) | 0.931 |
| pass length alone | 0.636 |

Same 5,793 labelled passes for every score (21 passes touched within 0.16 s
of the kick have no launch velocity and are left out).

Passes that went out of play get a 36% chance that nobody controls the ball,
other passes 7%.

*In the pipeline* (step 3a, `passes.first_touch_at_kick`, new columns in
`passes.parquet`, listed under Passes above). The path starts on the launch
line at the middle of its window, 0.14 s after the kick: a straight line
fitted by least squares passes through the mean of its points, so the
ball's mean position there is the line's own point. A ball in flight starts
at the fitted parabola's height; a ball along the ground starts on the
grass (the tracking puts the ball's centre ~0.1 m up while it rolls). The
players are those at the launch frame; the path is followed for 5 s (99% of
completed passes arrive sooner). On all 7 matches:

- Discrimination of `p_teammate_first / (p_teammate_first + p_opponent_first)`,
  the chance a teammate gets it if someone does: ROC-AUC 0.898
  (0.882–0.908 per match) on 5,787 labelled passes.
- `likely_receiver_id` is the actual receiver on 91.5% of 4,662 completed
  passes (throw-ins 90.5%), against 72–76% from the ball's direction.
- Throw-ins first came out as "nobody's" every time: the ball starts a few
  centimetres beyond the touchline and the rule "once out, out" applied
  before it had ever been in. Fixed (a ball is in play once it comes in):
  passes that nobody can reach fell from 25 to 9. Those 9 are real limits:
  5 "passes" measured as launched almost straight up at 13–18 m/s, which
  the path sends off the pitch, 2 throw-ins, a corner whose curl the model
  lacks (no spin), and a cross drifting over the touchline. For them the
  chance "a teammate if someone" is 0/0, undefined.

*Calibration and validation* (step 3b, `analysis/pass_model_kick.py`). The
score is `q = p_teammate_first / (p_teammate_first + p_opponent_first)`, the
chance a teammate gets the ball if someone does (the label leaves out passes
that went out). Platt scaling turns it into a probability, as for
`p_success`. Everything is leave-one-match-out: each match is scored by a
model fitted on the other six. Three rules were fixed before the run, each
needing held-out log loss at least 1% lower, AUC not lower, and lower log
loss in at least 5 of 7 matches:

| Rule | Held-out log loss | AUC | Matches better | Result |
|---|---|---|---|---|
| 1. Refit spread, control rate and reach (grid chosen on the 6 training matches in each fold) vs Spearman's values | 0.3048 vs 0.3106 (−1.9%) | 0.906 vs 0.898 | 6 of 7 | **adopted: control rate 9 /s** |
| 2. Physics vs a plain before-the-kick baseline (also +0.005 AUC) | 0.3048 vs 0.3600 (−15.3%) | 0.906 vs 0.847 | 7 of 7 | **physics kept** |
| 3. A second curve for lofted balls (predicted peak > 2 m) | 0.2869 vs 0.3029 (−5.3%) | 0.915 vs 0.906 | 7 of 7 | **adopted** |

- **The control rate.** How fast a player who is at the ball takes
  control of it. Spearman's 4.3 per second means 0.23 s on average; the data
  prefer 9 per second, 0.11 s. With the slower rate the ball slips past
  players who are already there, so defenders further along its path get
  chances they don't have in these matches. The arrival spread (0.45 s) and
  the reach (2.5 m) stay as they were: every fold chose 0.45 s, and five of
  seven chose 2.5 m. Held-out log loss by rate: 0.325 at 2 /s, 0.311 at 4.3,
  0.303 at 9 and at 13, 0.307 at 20, 0.316 at 30. The first grid stopped at
  9 /s and every fold chose it, so the grid was widened until the best
  value was inside; the selection stayed within each fold's training matches.
- **The baseline.** A logistic regression on launch speed, launch
  elevation, how forward the launch points, where the pass starts (up the
  pitch, distance from the centre line) and time to pressure. It knows the
  pass and the passer's situation, but not where the other players are. The
  physics beats it in every match (AUC 0.891–0.936 against 0.800–0.888).
  Adding the baseline's features to the physics gains only 0.3% over the
  two-curve model, better in 3 of 7 matches: the physics already holds what
  they know.
- **The pass direction is not in the model.** Pressers may ease off a
  backward pass (less dangerous, and the pressers are often forwards) and
  chase a forward one harder. Held out, the at-kick model is a little
  generous on forward passes (65.1% completed, 67.2% expected) and a little
  harsh on backward ones (96.6% vs 95.1%). As a shift on top of the two
  curves the direction gains only 0.1% of log loss (AUC 0.914 vs 0.915,
  5 of 7 matches): not adopted. The physics already sees how each opponent
  is moving at the kick. Keep the ~2 points in mind when comparing players
  who pass forward a lot; `direction` (step 4) makes it easy to check.
- **Lofted balls** get their own, flatter and lower curve, as with
  `p_success`: a ball that comes down in a duel is harder than the race to
  it says. "Lofted" here is predicted from the launch (the path's peak above
  2 m), so it is known at the kick.

Fitted on all 7 matches (q is the first-touch score above):

- ground: `sigmoid(1.182 · logit(q) + 1.272)`
- lofted: `sigmoid(0.685 · logit(q) + 0.160)`

Held out, the expectation matches completion on ground balls (90.2%
predicted, 90.2% actual) and lofted ones (51.6% and 51.6%), and within 1.6
points per match. It is too sure at the low end: passes rated 0–30% complete
25%, those rated 30–50% complete 35% (900 passes together). AUC 0.915 before
the kick, against 0.933 for `p_success`, which sees where the ball ended. The
likely receiver with the new rate is the actual one on 92.5% of completed
passes (92.4% in the pipeline, which also scores the 12 passes left out here). 5,781 of 5,793 labelled passes with a path are scored; for the other
12 nobody can reach the ball under some setting of the grid.

*In the pipeline* (step 3c). `passes.p_success_kick` with the control rate
of 9 /s (`config.FIRST_TOUCH_RATE`) and the two curves
(`config.PASS_KICK_CALIBRATION`); the physics module keeps Spearman's 4.3
as its default. Rebuilt from the processed data of all 7 matches, on the
5,787 labelled passes it scores: ROC-AUC 0.915 (`p_success`: 0.937 on the
same passes), mean predicted 80.9% against 80.9% completed. Lofted at the
kick (predicted peak above 2 m) agrees with the measured height on 97.6% of
passes. The pass summaries gain `expected_kick_pct` and
`above_expected_kick_pp`: completion against the passes as struck.

*Descriptive counts* (step 4; listed under Passes above). On all 7 matches,
labelled passes:

| Opponents in the lane (`opponents_reaching_path`) | Passes | Completed | `p_success_kick` |
|---|---|---|---|
| 0 | 4,006 | 91.3% | 90.8% |
| 1 | 806 | 60.4% | 60.4% |
| 2 | 405 | 55.8% | 58.1% |
| 3+ | 576 | 54.7% | 56.4% |

One opponent able to cut the pass out is the big step; more add little. The
at-kick model follows it, as it should: it is built from the same race.
Opponents within 5 m of the passer: none on 38% of passes (85.2% completed),
one on 45% (76.9%), three or more on 3% (64.5%, against 69.5% expected,
± 7: within the noise). On average 0.82 opponents are within 5 m, 0.59 ahead
of the passer and 0.23 behind.

How hard opponents press may depend on the pass direction (forwards ease
off when the ball goes back), on who presses (some forwards are pressing
specialists), and on the team's block (low, middle, high). None of that is
in a model: `direction`, `third` and `presser_id` are there to split by it.

J03WPY:

| team | passes | completion | expected | above expected | under pressure | above expected, pressed | aerial | above expected, at the kick | blocked |
|---|---|---|---|---|---|---|---|---|---|
| home (Düsseldorf) | 577 | 85.8% | 84.5% | +1.3 pp | 32.1% | +0.9 pp | 18.2% | +0.5 pp | 1.6% |
| away (Nürnberg) | 276 | 73.9% | 72.7% | +1.2 pp | 43.8% | +0.3 pp | 32.6% | −0.9 pp | 0.7% |

Nürnberg passed half as often, more often under pressure and more often in
the air. Its lower completion is explained by harder situations, not worse
passing: both teams are within 2 points of the model, also under pressure.
With the old 1.275 shift, Nürnberg looked 5.8 points *below* expectation.
That was the miscalibration talking. Across all 7 matches every team is
within −2.5 to +2.9 points. The calibration was fitted on these matches, so
team averages near zero are partly by construction.

Individual players differ more: on J03WPY, from +13.7 pp (Nürnberger, a
left back) to −12.5 pp (Mathenia, a goalkeeper). The aerial curve moved
Mathenia only a point (from −13.5). His long kicks are now rated as aerial
balls, so what is left is his own completion, with the caveat of 35 passes.
Judged at the kick, Nürnberger stays on top (+11.6) and Mathenia falls to
−23.7: the at-kick model is too generous on goalkeepers' long kicks (about
7.5 points over all keepers), so part of that is the model.

Reading the pressed numbers: a team makes 100–250 pressed passes in a
match, so one team's `pressed_above_expected_pp` has a noise of about
±3 points. Pooled over all 7 matches, pressed passes are completed 1.3
points less often than expected (75.1% vs 76.4%, 2,179 passes): the small
pressure effect the model leaves out.

Tests (`tests/test_passes.py`) check:
- pressure: nearest opponent and the count within 3 m;
- time to pressure: a standing opponent 10 m away needs the hand-computed
  2.60 s; one running away needs longer; a teammate doesn't count;
- control halfway between two players is 0.5 for either team;
- control at a player's feet against an opponent 10 m away is 0.981, matching
  a hand calculation of the two arrival times;
- start, end, length and labels on a two-pass clip, and the summary
  arithmetic;
- the calibration: a dead heat (0.5) maps to `sigmoid(b)`, the curve is
  monotonic and NaN stays NaN;
- the aerial curve: lower and flatter than the ground one, and unknown
  height gives NaN;
- the peak ball height counts only the frames between kick and reception.

### Across matches: `compare.py`

The pipeline works one match at a time. A dashboard needs every match side
by side, with the context a reader expects (opponent, score). `compare.py`
gathers what the pipeline already wrote into one table per grain:

```
uv run python -m football_tracking.compare        # every match in data/outputs/
```

| Table | Grain | Columns |
|---|---|---|
| `matches.csv` | match | competition, season, matchday, kick-off (UTC), teams, official score, announced formations |
| `team_match.csv` | match × team | opponent, goals for/against, result (W/D/L), points, `possession_pct`, `players_used`, team `distance_km`, `hsr_m`, `sprint_m`, `top_speed_kmh`, passes: `n_passes`, `completion_pct`, `expected_pct`, `above_expected_pp`, `under_pressure_pct`, `pressed_above_expected_pp`, `median_time_to_pressure_s`, `aerial_pct`, `expected_kick_pct`, `above_expected_kick_pp` (filled once the matches are rerun with step 3c) |
| `team_match_phase.csv` | match × team × phase | `width`, `length`, `line_height`, `centroid_x`, `control_<zone>_pct` for whole pitch, defensive, middle, attacking third |
| `player_match.csv` | match × player | everything in `physical_summary.csv` plus the pass columns |

Decisions:
- **Gather, don't recompute.** Every number is the one the per-match run
  wrote, so the comparison can't disagree with it. The only new numbers:
  - `possession_pct`: share of live-ball frames in the team's
    `possession_phase`, the same signal that splits shape and control into
    in/out of possession;
  - per-player pass numbers with no minimum. The per-match CSV keeps
    players with ≥ 20 passes; here `n_passes` is a column, so the reader
    sets the cut-off. Players without a labelled pass get `n_passes = 0`
    and empty pass columns.
- **Team physical totals include substitutes.** They answer "how much did
  the team run", so a team that used five substitutes isn't penalised.
  `players_used` is there to read them against.
- **Zones as columns in `team_match_phase.csv`.** The four zones are a fixed
  set, like the four shape measures, so one row per team × phase carries
  both. The long per-match `space_control_summary.csv` is unchanged.
- **Teams are identified by `team_id`** (DFL's club id), not by home/away:
  Düsseldorf is home in five matches and its id is the same in all.

Tests (`tests/test_compare.py`) check the header parse, each side's result
and points, possession over live frames only, team totals, pass completion
excluding OUT passes, the zone columns and players without passes.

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
| `passes.parquet` | synced pass | `nearest_opponent_m`, `under_pressure` | Pressure on the passer at the kick frame (opponent within 3 m) |
| | | `time_to_pressure_s` | Fastest opponent's time to reach the ball at the kick (s); median 1.6, floor 0.525 (reaction time) |
| | | `control_at_passer` | Passing team's pitch control at the ball: ~1 in own space, ~0.5 contested |
| | | `aerial`, `peak_ball_z_m` | The ball rose above 2 m between kick and reception |
| | | `launch_speed_ms`, `launch_elevation_deg` | How the ball left the foot: mean horizontal speed over the first 0.24 s, and angle above the ground. Median 14.8 m/s and 1° on the ground, 17.2 m/s and 23° lofted |
| | | `control_at_target`, `p_success` | Passing team's pitch control where the ball ended, at the kick; `p_success` = that, calibrated as a pass probability (one curve for ground, one for aerial passes; fitted on 7 matches) |
| | | `p_teammate_first`, `p_opponent_first`, `p_nobody` | From what is known when the ball is struck: chance that a teammate, an opponent or nobody controls it first (physics ball path + first touch). Add up to 1 |
| | | `direction`, `third` | Pass direction at the launch (forward / sideways / backward, 45°) and the third where it starts, seen from the passing team |
| | | `opponents_nearby`, `_ahead`, `_behind` | Opponents within 5 m of the passer at the kick; ahead = nearer the goal he attacks. Mean 0.82 (0.59 ahead, 0.23 behind) |
| | | `presser_id` | The fastest opponent to the ball at the kick (the one behind `time_to_pressure_s`) |
| | | `opponents_reaching_path` | Opponents who could reach the predicted path, where it is playable, before the likely receiver can: the traffic in the lane. 0 on 69% of labelled passes (91% completed), 1 on 14% (60%) |
| | | `p_success_kick`, `predicted_peak_z_m` | The pass probability judged at the kick, never at where the ball ended (one curve for ground, one for lofted balls, lofted = predicted peak above 2 m). ROC-AUC 0.915 against 0.937 for `p_success` |
| | | `likely_receiver_id`, `p_likely_receiver` | The teammate most likely to get the ball first: for a failed pass, whom it was probably meant for. Right on 91.5% of completed passes |
| `pass_summary.csv` / `_players.csv` | team / player (≥ 20 passes) | `completion_pct`, `expected_pct`, `above_expected_pp` | Actual vs model-expected completion from the same situations; positive = better than the situations suggest |
| | | `expected_kick_pct`, `above_expected_kick_pp` | The same against `p_success_kick`: the passes judged as struck, so a failed pass is not judged where it was cut out. Over the passes the at-kick model scores |
| | | `blocked_pct` | Passes cut out within 0.16 s of the kick (blocked at the foot): left out of the at-kick gap, so read it beside it. 1.4% of passes |
| | | `pressed_above_expected_pp` | The same gap over passes with an opponent within 3 m: who holds up when closed down |
| `comparison/team_match.csv` | match × team | `possession_pct` | % of live-ball time in the team's possession phase |
| | | `distance_km`, `hsr_m`, `sprint_m` | Team totals, substitutes included (`players_used` beside them) |
| | | `result`, `points`, `goals_for` | From the official score in the match information |
| `comparison/team_match_phase.csv` | match × team × phase | shape columns, `control_<zone>_pct` | The per-match shape and space-control summaries, one row per team × phase |
| `comparison/player_match.csv` | match × player | physical + pass columns | As per match, but passes for every player (`n_passes` to filter) |
| `events.parquet` | event | `synced_frame_id` | The tracking frame of the actual touch (ELASTIC). Join to `frames`/`positions` on it, never on the logged `time_s` |
| | | `receive_frame_id` | For passes and other kicks: the frame the next player received the ball |
| | | `sync_score` | ELASTIC's alignment score in [0, 1]; below 0.5 the event is left unsynced |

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
| Event clock | Period and `time_s` from DFL's `EventTime` | kloppy files late-logged corrections under the wrong half | 13 events of J03WPY moved back to period 1 |
| Event sync: need | Sync every event to its frame | Logged times are operator-typed: median 0.4–0.7 s late, 5% > 4.8 s off; no single shift fixes it | `analysis/sync_baseline.py` vs 1,202 hand-timed events |
| Event sync: method | ELASTIC, copied (`sync/`) | Built and benchmarked on this dataset; uses trajectories, not the logged location | 96.1% of starts / 93.4% of receptions within 0.08 s on raw DFL events |
| Event sync: frame rate | Only at 25 fps | Its windows are counted in frames | — |
| Passes: frames | Read at the synced kick and receive frames | At the logged time the ball is often already travelling | Synced vs logged: ROC-AUC 0.941 vs 0.854 |
| Passes: target | Ball position at the receive frame | Where the ball really went (the original used logged/next-event locations) | Part of the AUC gain (0.854 → 0.909 with the target alone) |
| Passes: probability | Platt scaling of the log-odds | Raw control is too flat as a probability; the original 1.275 shift was fitted on unsynced passes | Leave-one-match-out on 7 matches: log loss 0.277 vs 0.327 for 1.275, better in 7 of 7 |
| Passes: aerial curve | Separate calibration for lofted passes (ball > 2 m) | A lofted ball lands in a duel, which the race-to-the-spot model can't see | `analysis/pass_pressure.py`: log loss 0.269 vs 0.277, AUC 0.933 vs 0.931, better in 7 of 7; aerial miss −4.9 → 0.0 pp |
| Passes: pressure not in the model | Reported, not used in `p_success` | Pressed passers choose shorter passes into contested space, which the target control already sees; the gain on top is 0.3% | Same script: −0.0009 log loss |
| Ball path law | Air drag 0.016·v², plus on the ground 6 m/s² skidding, then 1 m/s² rolling from 60% of the starting speed; no bounce | Measured, physically meaningful, best predictor | `analysis/ball_path_laws.py`: lowest median error in 7 of 7 matches; over-predicts slow rolling balls after 2 s |
| First touch: arrival spread | 0.45 s as the standard deviation of arrival time (logistic scale 0.25 s), Spearman's convention | Along a path the curve's tails accumulate; the wider pitch-control curve let unreachable defenders win | Defender 10 m from the passer, 4 m off the line: 8% instead of 42% |
| First touch: passer | Excluded from taking his own pass | A slow ball could be "caught up" by the passer | `test_the_passer_is_left_out_when_not_eligible` |
| First touch: control rate | 9 per second in the pass model, not Spearman's 4.3 (the physics default stays his) | At the slower rate the ball slips past players already there | `analysis/pass_model_kick.py`: held-out log loss −1.9%, AUC 0.906 vs 0.898, 6 of 7 matches; flat between 9 and 13 /s |
| Pass at the kick: physics | Kept over a plain before-the-kick baseline | Where the other players are and how fast they can get there is what the baseline lacks | Same script: log loss −15.3%, AUC 0.906 vs 0.847, 7 of 7 matches |
| Descriptive: direction at the launch | `direction` from the launch velocity, not from where the ball ended | Known at the kick; the end of a failed pass is where it was cut out | Agrees with the end direction on 95.8% of passes |
| Descriptive: the lane | Opponents reaching the path before the likely receiver can, expected arrival times | Beyond the receiver, anyone can reach a ball that stops; counting them would measure the pitch, not the lane | `test_opponents_reaching_the_path_before_the_receiver`: the opponent beyond the receiver is not counted |
| Pass summaries: blocked passes | Reported as `blocked_pct`, left out of the at-kick gap | No flight to measure; leaving them out silently flattered teams that get blocked (Köln: +0.2 where the ball ended, +2.5 at the kick, 10 of its 454 passes blocked) | 97 labelled passes have no `p_success_kick`, 91% of them failed |
| Pass at the kick: no direction term | Forward / sideways / backward not added to the model | Pressers easing off backward passes shows as ~2 points, but the gain is negligible | `analysis/pass_model_kick.py`: log loss −0.1%, AUC 0.914 vs 0.915, 5 of 7 matches |
| Pass at the kick: lofted curve | A second, flatter calibration curve when the path's predicted peak is above 2 m | A ball that comes down in a duel is harder than the race to it says | Same script: log loss −5.3%, AUC 0.915 vs 0.906, 7 of 7 matches |
| First touch: in play | Playable from when the ball is on the pitch until it leaves; a ball starting outside is in play once it comes in | Throw-ins start a few cm beyond the touchline | Passes nobody could reach: 25 → 9 (18 throw-ins were "out" from the start) |
| First touch at the kick: start | The launch line at the middle of its window (0.14 s); ground balls on the grass; players at the launch frame; 5 s of path | Only what is known when the ball is struck; the start is the fit's own point | ROC-AUC 0.898 on 5,787 passes; likely receiver right on 91.5% of completed passes |
| Launch: kick frame | Impulse: largest change of the ball's velocity vector within ±3 frames of the synced kick | Speed alone misses one-touch passes | Within 1 frame of the sync for 91% of passes |
| Launch: velocity | Straight line through the next 6 frames (0.24 s) | A curve extrapolated to the foot is noisy | Window shifted 1 frame: ≤ 0.6 vs 1.7 m/s (p90) |
| Launch: height | Ballistic or ground fit, whichever fits better | Adding gravity to a rolling ball invents lift | `test_launch_velocity_*` |
| Passes: time to pressure | Time to intercept of the fastest opponent, to the ball | Knows running direction and speed, unlike distance | Correlation 0.97 with distance in this data: mostly the same signal |
| Passes: no ball flight time | Not in the model | Tested: better log loss, but no better ranking, worse Brier, long passes more over-rated | `analysis/pass_flight_time.py`: soft form 0.268 vs 0.277 log loss, AUC 0.931 vs 0.931, Brier 0.086 vs 0.085 |
| Comparison: source | Gather per-match outputs, recompute nothing but possession share | The comparison can't disagree with the per-match numbers | — |
| Comparison: score | Official `Result` from the match information | Counts own goals; event goals could miss them | Equal to the goal events in all 7 matches |
| Comparison: team totals | Sum over every player who played | "How much did the team run"; `players_used` alongside | — |
| Passes: pressure | Opponent within 3 m at the kick | One stride: a convention, kept in `config.PRESSURE_RADIUS_M` | — |

### What J03WPY says

- **Physical:** distances and top speeds land in elite ranges, so the parse,
  units and smoothing are trustworthy.
- **Shape:** within every ball third, both teams hold a higher line in
  possession. The plain average hides it because teams in possession spend
  more time building up from deep.
- **Space:** a team controls ~7 points more of the pitch in possession,
  10–13 points within each ball third. Düsseldorf (home) controlled 5–9
  points more than Nürnberg in every phase and third.
- **Events:** DFL's logged times are good for ordering but not for timing.
  After sync, 98% of passes have their kick frame and 96% their receive frame.
- **Passes:** pitch control ranks pass outcomes well (ROC-AUC 0.91–0.94
  per match) once passes are synced, and with Platt calibration it is a
  usable probability. Nürnberg passed half as often as Düsseldorf and more
  often under pressure (44% vs 32%). Its lower completion matches its harder
  situations (+1.2 pp vs expected; Düsseldorf +1.3).

### What the 7 matches say (`data/outputs/comparison/`)

Seven matches is a small sample: these are descriptions, not findings.
Insights with their evidence are collected in `docs/INSIGHTS.md`.

- **Passes against expectation:** every team is within −2.5 to +2.9
  points. The calibration was fitted on these passes, so a spread near
  zero is expected; the team ranking within it is what to watch.
- **The same, judged at the kick** (`above_expected_kick_pp`): −4.9 to
  +3.1 points. The two judgements agree broadly (correlation 0.62 over the
  14 team-matches, 0.85 over the 7 players with 150+ passes) and part where
  passes were cut out from situations that looked easy when struck. Bayer
  Leverkusen, beaten 0–3 at Bochum: −2.5 points where the ball ended, −4.9
  at the kick. Its passes looked easier when struck (75.3% expected) than
  where they ended (72.2%): judging a failed pass at the spot where it was
  cut out partly excuses it. Kaiserslautern goes the other way (+2.9 → +0.6).
  Neither gap tells winners from losers here (winners +0.1, losers −0.2 at
  the kick).
- **Read the at-kick gap with `blocked_pct`:** passes cut out within
  0.16 s have no flight to judge and are left out of it (1.4% of passes, up
  to 2.8% per team). Two known leanings of the at-kick model: about 2 points
  generous on forward passes, and 7.5 ± 6.6 points generous on goalkeepers'
  long kicks (223 lofted kicks over 40 m: 47.1% completed, 54.6% expected).
  It knows who reaches the landing spot first, not the aerial duel there.
- **Under pressure:** 8 of 14 team-matches complete fewer pressed passes
  than expected (−5.3 to +2.8 points). Each value has a noise of about ±3
  points, so a single match says little about a team; the pooled −1.3
  points is the real signal.
- **Possession did not win:** losers averaged more possession than winners
  (53% vs 47%). Düsseldorf's two defeats (Nürnberg 0–1, Kaiserslautern 1–2)
  were its most dominant matches on paper: 62–63% possession, its highest
  defensive line (36.9–38.5 m from its goal vs 29.8–34.5 m in the three wins)
  and its largest share of the pitch (57–59% in possession).
- **Physical:** teams ran 91–118 km; top speeds up to 35.6 km/h (Sané).

### Open questions (not done yet)

- **Blocks and landing duels in the at-kick model:** a body in the line in
  the first fraction of a second (blocked passes are not scored now), and
  the aerial duel where a long ball lands (goalkeepers' long kicks are
  over-rated by ~7.5 points). Each would have to pass the 1% rule.
- **Model rules:** the first-touch pass model used a minimum gain of 1%
  (step 3b). The older decisions (`p_success`'s curves) predate it; the
  aerial curve passed it (2.9%), pressure would not (0.3%).
- **The dashboard:** `data/outputs/comparison/` holds the tables it would
  read. Which views and where it runs are still open.
- **Per-player speed in space control:** use each player's `top_speed_kmh`
  as `v_max` and see how much the shares move.
