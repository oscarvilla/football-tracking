# Insights: what the data says about how football is played

Findings backed by data, kept for the dashboard. Each one has the claim,
the evidence with its uncertainty, the caveats, and the script that
reproduces it. `PIPELINE.md` explains how the numbers are made; this file
records what they show.

Sample for everything here: the 7 IDSSE matches (5 involve Fortuna
Düsseldorf), 5,814 labelled passes (completed or intercepted; passes that
went out are excluded).

---

## 1. Under pressure, players pass backward; in the final third, free players cross

**Claim.** Pooled over all passes, more time on the ball does not steadily
mean more successful passes: completion is flat at 76–78% while an opponent
can reach the ball within ~2 s, then jumps to 84–86% beyond (nearest
opponent ~7 m or more). Two splits explain it:

- **By direction, more time does mean more success.** Forward passes go
  from 58% (most pressed) to 72% (free), sideways from 84% to 91%, backward
  from 94% to 100%. Direction matters far more than pressure: forward
  passes complete 58–72%, backward ones 94–100%.
- **Pressed players choose backward.** 32% of passes under 1 s of pressure
  go backward, 8% of those with 2 s or more. Backward passes almost always
  arrive, so the safer choices hide the pressure effect in the pooled curve.
- **In the attacking third the relation reverses, because of crosses.**
  Pressed passes there complete 77%, free ones 53.5%. The free ones are
  mostly sideways balls in the air from wide areas into the box: free
  sideways passes in the attacking third complete 48% (159 passes, 77%
  aerial, median 26 m), pressed sideways ones 74%.

The passer's pressure is not the pass's difficulty; direction and target
are. The pass model scores the target, and its expectation tracks almost
every one of these patterns. One cell sits below it: forward passes under
pressure from the defensive third complete 58% against 65% expected
(−7 ± 6 points). It is not a centre-back weakness but a defender one
(insight 2).

**Evidence.** Time to pressure = the fastest opponent's time to reach the
ball at the kick (`passes.time_to_pressure_s`). ± = 95% interval of the
completion rate from the band size alone. Expected = mean `p_success`.
Direction, from the ball's start to its end, seen from the passing team:
forward = within 45° of the line to the opponent's goal, backward = within
45° of the line to its own goal, sideways = the rest (51% of passes are
sideways, 34% forward, 15% backward).

Ten equal-sized bands, whole pitch:

| Time to pressure | Passes | Completed | Expected | Median length | Forward | Backward | Nearest opponent |
|---|---|---|---|---|---|---|---|
| 0.65–1.16 s | 580 | 76.0% ± 3.5 | 78.5% | 10.8 m | 31% | 31% | 1.9 m |
| 1.16–1.30 s | 572 | 78.1% ± 3.4 | 78.8% | 13.3 m | 35% | 23% | 2.2 m |
| 1.30–1.41 s | 575 | 77.9% ± 3.4 | 78.7% | 14.1 m | 36% | 20% | 2.3 m |
| 1.41–1.52 s | 628 | 78.2% ± 3.2 | 79.3% | 14.0 m | 36% | 16% | 2.6 m |
| 1.52–1.62 s | 529 | 75.8% ± 3.6 | 78.3% | 15.2 m | 33% | 14% | 3.1 m |
| 1.62–1.77 s | 609 | 78.0% ± 3.3 | 76.7% | 16.4 m | 36% | 14% | 4.1 m |
| 1.77–1.98 s | 572 | 78.0% ± 3.4 | 78.0% | 17.5 m | 37% | 9% | 5.2 m |
| 1.98–2.29 s | 597 | 85.9% ± 2.8 | 82.3% | 18.2 m | 33% | 11% | 7.0 m |
| 2.29–2.80 s | 569 | 86.3% ± 2.8 | 84.4% | 19.9 m | 29% | 11% | 9.8 m |
| ≥ 2.80 s | 583 | 84.4% ± 2.9 | 83.8% | 23.0 m | 33% | 2% | 17.2 m |

By direction:

| Direction | Time to pressure | Passes | Completed | Expected | Median length | Aerial |
|---|---|---|---|---|---|---|
| forward | < 1.25 s | 297 | 57.6% ± 5.6 | 60.5% | 12.8 m | 41% |
| | 1.25–1.5 s | 471 | 59.7% ± 4.4 | 63.4% | 14.5 m | 40% |
| | 1.5–2 s | 662 | 61.0% ± 3.7 | 61.2% | 18.1 m | 41% |
| | ≥ 2 s | 547 | 72.0% ± 3.8 | 68.8% | 22.3 m | 53% |
| sideways | < 1.25 s | 357 | 84.3% ± 3.8 | 82.9% | 11.8 m | 17% |
| | 1.25–1.5 s | 615 | 84.4% ± 2.9 | 84.7% | 13.6 m | 15% |
| | 1.5–2 s | 958 | 83.5% ± 2.4 | 83.7% | 16.1 m | 17% |
| | ≥ 2 s | 1,035 | 90.8% ± 1.8 | 89.5% | 20.2 m | 20% |
| backward | < 1.25 s | 250 | 94.4% ± 2.9 | 94.4% | 11.7 m | 5% |
| | 1.25–1.5 s | 247 | 93.9% ± 3.0 | 95.7% | 13.3 m | 5% |
| | 1.5–2 s | 241 | 96.7% ± 2.3 | 97.6% | 14.6 m | 6% |
| | ≥ 2 s | 134 | 100% (134 of 134) | 99.2% | 16.3 m | 21% |

By pitch third, where the pass starts, seen from the passing team:

| Third | Time to pressure | Passes | Completed | Expected | Median length | Forward | Backward | Aerial |
|---|---|---|---|---|---|---|---|---|
| defensive | < 1.25 s | 188 | 81.4% ± 5.6 | 82.2% | 15.7 m | 45% | 20% | 27% |
| | 1.25–1.5 s | 336 | 75.6% ± 4.6 | 80.9% | 16.6 m | 45% | 16% | 28% |
| | 1.5–2 s | 539 | 78.8% ± 3.4 | 80.6% | 19.8 m | 46% | 9% | 30% |
| | ≥ 2 s | 848 | 88.1% ± 2.2 | 86.6% | 21.6 m | 38% | 3% | 28% |
| middle | < 1.25 s | 492 | 77.6% ± 3.7 | 79.7% | 12.4 m | 33% | 29% | 21% |
| | 1.25–1.5 s | 685 | 81.0% ± 2.9 | 81.6% | 13.6 m | 36% | 20% | 20% |
| | 1.5–2 s | 921 | 82.8% ± 2.4 | 81.8% | 16.1 m | 34% | 16% | 21% |
| | ≥ 2 s | 666 | 92.0% ± 2.1 | 88.9% | 17.4 m | 31% | 14% | 22% |
| attacking | < 1.25 s | 224 | 77.2% ± 5.5 | 73.5% | 8.8 m | 22% | 31% | 20% |
| | 1.25–1.5 s | 312 | 71.5% ± 5.0 | 72.2% | 11.4 m | 23% | 20% | 20% |
| | 1.5–2 s | 401 | 62.1% ± 4.7 | 63.6% | 13.2 m | 25% | 11% | 25% |
| | ≥ 2 s | 202 | 53.5% ± 6.9 | 53.8% | 24.3 m | 11% | 10% | 72% |

Direction × third, pressed (< 1.5 s) vs free (≥ 2 s), the cells with 90+
passes in both:

| Third | Direction | Pressed | Free |
|---|---|---|---|
| defensive | forward | 57.9% ± 6.3 (235; expected 65.3%) | 69.1% ± 5.1 (320; 42 m, 61% aerial) |
| defensive | sideways | 92.5% ± 3.7 (199) | 99.6% ± 0.5 (504) |
| middle | forward | 59.9% ± 4.7 (411) | 78.9% ± 5.6 (204) |
| middle | sideways | 86.9% ± 3.0 (489) | 97.3% ± 1.6 (372) |
| attacking | sideways | 74.3% ± 5.1 (284) | 47.8% ± 7.8 (159; 26 m, 77% aerial) |

**Caveats.**
- 7 matches, 5 of them Düsseldorf's: a description of these games, not a
  law of football.
- The "expected" column comes from a calibration fitted on these same
  passes. It shows the model *can* account for the pattern; it is not an
  independent test.
- Time to pressure behaves almost like distance to the nearest opponent
  here (correlation 0.97).
- Direction is measured from where the ball ended, so a failed pass's
  direction is towards where it was cut out.
- Crosses are inferred (sideways, lofted, from the attacking third); DFL's
  events mark crosses, which would confirm it.

**Reproduce.** `uv run python analysis/pressure_bands.py data/outputs`

**Next.**
- Per team: does one team pass backward more than another under the same
  pressure?
- Per position: insight 2.
- Crosses on their own, using DFL's cross flag.

---

## 2. Under pressure, defenders fall short, and they have nowhere back to go

**Claim.** Split by the passer's line-up role:

- **Given time, centre backs complete what the model expects:** 95.7%
  against 95.5%. There is no sign of a general skill gap.
- **Pressed, every defensive role falls short:** together 2.9 ± 2.1 points
  below the model over 1,423 passes, which is beyond the noise. Pressed
  midfielders and forwards don't fall short.
- **In that cell** (forward passes under pressure from the defensive third,
  insight 1), **centre backs aren't the worst.** Full backs and goalkeepers
  fall further below.
- **Hurried long balls are part of it.** Pressed centre backs going forward
  put 47% of their passes in the air, against 17% when free.

**Why: no escape route backward** (the owner's explanation, tested).
Defenders have few teammates behind them, so under pressure they can't
play back and must play forward:

- Pressed centre backs have 2.5 teammates behind the ball on average,
  goalkeepers 0.2, full backs and defensive midfielders ~4.7; midfielders
  and forwards 7.0.
- So defenders pass backward less and forward more: centre backs 13%
  backward and 45% forward, against 28.5% and 26% for midfield and attack.
- **The fewer the escape routes, the larger the shortfall.** Pressed
  defenders with 0–1 teammates behind the ball fall 7.7 ± 5.7 points short,
  with 2–3 behind 3.5 ± 3.6, with 4 or more about 1.

**Only partly: "in the air if no teammate is near".** Pressed defenders do
put their forward passes in the air more often than midfielders and
forwards (42% against 35%). But not more so when the nearest teammate is
far: 46% with one within 8 m, 33–39% at 8–16 m. The shortfall does grow
with the distance (−3.4 points within 8 m, −5.8 at 8–12 m, −14.1 ± 10.4 at
12–16 m). A near teammate is not necessarily an open one: the first-touch
model (`likely_receiver_id`, `p_likely_receiver`) can measure whether an
open teammate was there.

**Evidence.** Completed vs expected (mean `p_success`), in points; pressed
= time to pressure < 1.5 s, free ≥ 2 s; ± = 95% interval from the count
alone.

| Role | Defensive third, forward, pressed | All passes, pressed | All passes, free |
|---|---|---|---|
| centre back | −6.8 ± 9.6 (99; 47% aerial) | −2.6 ± 3.7 (452) | +0.3 ± 1.7 (562) |
| full back | −11.7 ± 14.8 (43) | −3.3 ± 4.3 (376) | +6.1 ± 4.6 (247) |
| defensive midfielder | −2.8 ± 13.9 (46) | −2.1 ± 3.3 (566) | +2.0 ± 4.9 (231) |
| goalkeeper | −21.6 ± 20.2 (21; 49 m, 91% aerial) | −17.4 ± 18.2 (29) | +1.5 ± 3.4 (480) |
| midfield and attack | +0.3 ± 18.7 (26) | +1.7 ± 2.9 (814) | +2.3 ± 6.5 (196) |

Pressed passes, the options at the kick (teammates behind = teammates
nearer their own goal line than the ball, goalkeeper included):

| Role | Passes | Teammates behind | Nearest teammate | Backward | Forward | Aerial | Completed vs expected |
|---|---|---|---|---|---|---|---|
| centre back | 452 | 2.5 | 10.1 m | 13% | 45% | 27% | −2.6 |
| full back | 376 | 4.6 | 9.2 m | 22% | 39% | 20% | −3.3 |
| defensive midfielder | 566 | 4.8 | 7.6 m | 22% | 33% | 19% | −2.1 |
| goalkeeper | 29 | 0.2 | 12.2 m | 0% | 76% | 72% | −17.4 |
| midfield and attack | 814 | 7.0 | 6.8 m | 28.5% | 26% | 20% | +1.7 |

Pressed defenders (all four defensive roles) by teammates behind the ball:

| Teammates behind | Passes | Backward | Completed | Completed vs expected |
|---|---|---|---|---|
| 0–1 | 201 | 13% | 78.6% | −7.7 ± 5.7 |
| 2–3 | 455 | 20% | 81.3% | −3.5 ± 3.6 |
| 4–5 | 458 | 20% | 80.3% | −0.8 ± 3.6 |
| 6+ | 309 | 18% | 72.5% | −1.8 ± 5.0 |

**Caveats.**
- 7 matches, 5 of them Düsseldorf's: a description of these games.
- Roles are line-up positions: a substitute counts in the position the
  line-up lists for him.
- "Expected" comes from a calibration fitted on these same passes, so the
  gaps of all roles together are near zero by construction: the defenders'
  shortfall is mirrored by the others' small surplus.
- `p_success` judges a pass where it ended. A rushed long ball cut out far
  away is judged at that spot.
- Few passes per cell for goalkeepers and for isolated defenders: the
  direction of the pattern is clearer than its size.

**Reproduce.** `uv run python analysis/pressure_bands.py data/outputs`
(role table, section 5) and
`uv run python analysis/pressed_defenders.py data/processed data/outputs`
(options at the kick).

**Next.**
- Was an *open* teammate there? The first-touch model's chance for the best
  teammate at the kick, for pressed defenders: rushed choice or no choice?
- Judge the same passes at the kick (step 3 of the trajectory model), not
  where they ended.
- Per team: do some teams leave their defenders without a way back?
- Pressing (the owner's questions), now possible with `presser_id`,
  `third` and `direction` in `passes.parquet` once the matches are rerun:
  does the press ease off when the ball goes backward (pressers are
  often forwards)? Who presses, by role and by player (some forwards are
  pressing specialists)? Where does each team press: a low, middle or high
  block, from the third where its opponents are pressed? Held out, the
  at-kick model completes 1.5 points more backward passes and 2 fewer
  forward ones than it expects: a first hint.
