# Insights: what the data says about how football is played

Findings backed by data, kept for the dashboard. Each one has the claim,
the evidence with its uncertainty, the caveats, and the script that
reproduces it. `PIPELINE.md` explains how the numbers are made; this file
records what they show.

Sample for everything here: the 7 IDSSE matches (5 involve Fortuna
Düsseldorf), 5,814 labelled passes (completed or intercepted; passes that
went out are excluded).

---

## 1. Under pressure, players compensate, and in the final third the relation reverses

**Claim.** More time on the ball does not steadily mean more successful
passes. Pooled over the pitch, completion is flat at 76–78% while an
opponent can reach the ball within ~2 s, then jumps to 84–86% beyond 2 s
(nearest opponent ~7 m or more). Inside the pressed range players play
safer: the more pressed, the shorter and more backward the pass. Split by
pitch third, the pooled picture turns out to be a mix of two opposite
behaviours:

- **Own half (defensive and middle thirds):** more time, more success.
  The free passer completes 88–92%.
- **Attacking third:** the reverse. Pressed passes are completed 77% of the
  time, free ones 53.5%. A pressed attacker lays the ball off short and
  backward (8.8 m, 39% backward). A free one attempts the hard pass: crosses
  and balls into the box (24 m, 72% in the air).

The passer's pressure is not the pass's difficulty. The target is. The pass
model scores the target, and its expectation tracks every one of these
patterns.

**Evidence.** Time to pressure = the fastest opponent's time to reach the
ball at the kick (`passes.time_to_pressure_s`). ± = 95% interval of the
completion rate from the band size alone. Expected = mean `p_success`.

Ten equal-sized bands, whole pitch:

| Time to pressure | Passes | Completed | Expected | Median length | Backward | Nearest opponent |
|---|---|---|---|---|---|---|
| 0.65–1.16 s | 580 | 76.0% ± 3.5 | 78.5% | 10.8 m | 43% | 1.9 m |
| 1.16–1.30 s | 572 | 78.1% ± 3.4 | 78.8% | 13.3 m | 35% | 2.2 m |
| 1.30–1.41 s | 575 | 77.9% ± 3.4 | 78.7% | 14.1 m | 35% | 2.3 m |
| 1.41–1.52 s | 628 | 78.2% ± 3.2 | 79.3% | 14.0 m | 31% | 2.6 m |
| 1.52–1.62 s | 529 | 75.8% ± 3.6 | 78.3% | 15.2 m | 32% | 3.1 m |
| 1.62–1.77 s | 609 | 78.0% ± 3.3 | 76.7% | 16.4 m | 30% | 4.1 m |
| 1.77–1.98 s | 572 | 78.0% ± 3.4 | 78.0% | 17.5 m | 24% | 5.2 m |
| 1.98–2.29 s | 597 | 85.9% ± 2.8 | 82.3% | 18.2 m | 26% | 7.0 m |
| 2.29–2.80 s | 569 | 86.3% ± 2.8 | 84.4% | 19.9 m | 26% | 9.8 m |
| ≥ 2.80 s | 583 | 84.4% ± 2.9 | 83.8% | 23.0 m | 14% | 17.2 m |

By pitch third, where the pass starts, seen from the passing team:

| Third | Time to pressure | Passes | Completed | Expected | Median length | Backward | Aerial |
|---|---|---|---|---|---|---|---|
| defensive | < 1.25 s | 188 | 81.4% ± 5.6 | 82.2% | 15.7 m | 37% | 27% |
| | 1.25–1.5 s | 336 | 75.6% ± 4.6 | 80.9% | 16.6 m | 31% | 28% |
| | 1.5–2 s | 539 | 78.8% ± 3.4 | 80.6% | 19.8 m | 27% | 30% |
| | ≥ 2 s | 848 | 88.1% ± 2.2 | 86.6% | 21.6 m | 12% | 28% |
| middle | < 1.25 s | 492 | 77.6% ± 3.7 | 79.7% | 12.4 m | 43% | 21% |
| | 1.25–1.5 s | 685 | 81.0% ± 2.9 | 81.6% | 13.6 m | 34% | 20% |
| | 1.5–2 s | 921 | 82.8% ± 2.4 | 81.8% | 16.1 m | 32% | 21% |
| | ≥ 2 s | 666 | 92.0% ± 2.1 | 88.9% | 17.4 m | 29% | 22% |
| attacking | < 1.25 s | 224 | 77.2% ± 5.5 | 73.5% | 8.8 m | 39% | 20% |
| | 1.25–1.5 s | 312 | 71.5% ± 5.0 | 72.2% | 11.4 m | 33% | 20% |
| | 1.5–2 s | 401 | 62.1% ± 4.7 | 63.6% | 13.2 m | 23% | 25% |
| | ≥ 2 s | 202 | 53.5% ± 6.9 | 53.8% | 24.3 m | 40% | 72% |

**Caveats.**
- 7 matches, 5 of them Düsseldorf's: a description of these games, not a
  law of football.
- The "expected" column comes from a calibration fitted on these same
  passes. It shows the model *can* account for the pattern; it is not an
  independent test.
- Time to pressure behaves almost like distance to the nearest opponent
  here (correlation 0.97).
- "Backward" in the free attacking-third band (40%) includes switches and
  cut-backs from the byline, not only safe recycling.

**Reproduce.** `uv run python analysis/pressure_bands.py data/outputs`

**Next.**
- Per team: does one team compensate more (shorter, more backward) than
  another under the same pressure?
- Per position: centre-backs vs midfielders vs forwards.
- Crosses on their own: the free attacking-third band is mostly them.
