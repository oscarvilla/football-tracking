"""Central configuration: where data lives and which matches exist.

Why a config module?
    Every other module asks *this* file where to read and write. When we move
    to GCP, only this file changes (DATA_ROOT becomes a mounted bucket or a
    gs:// path) and the rest of the pipeline stays untouched.

Override the data location without editing code:
    export FT_DATA_ROOT=/some/other/folder
"""

import os
from pathlib import Path

# Root folder for all data. Defaults to ./data inside the project.
DATA_ROOT = Path(os.environ.get("FT_DATA_ROOT", "data"))

# Stage 1 output: provider files exactly as downloaded. Never edited by hand.
RAW_DIR = DATA_ROOT / "raw" / "idsse"

# Stage 3 output: clean, provider-independent tables (Parquet).
PROCESSED_DIR = DATA_ROOT / "processed"

# Stage 4 output: metrics and figures.
OUTPUT_DIR = DATA_ROOT / "outputs"

# The seven IDSSE matches (Bassek et al., Scientific Data 2025, CC-BY 4.0).
# The value is the DFL competition id, which is part of the file names.
IDSSE_MATCHES: dict[str, tuple[str, str]] = {
    "J03WMX": ("DFL-COM-000001", "1. FC Köln vs. FC Bayern München"),
    "J03WN1": ("DFL-COM-000001", "VfL Bochum 1848 vs. Bayer 04 Leverkusen"),
    "J03WPY": ("DFL-COM-000002", "Fortuna Düsseldorf vs. 1. FC Nürnberg"),
    "J03WOH": ("DFL-COM-000002", "Fortuna Düsseldorf vs. SSV Jahn Regensburg"),
    "J03WQQ": ("DFL-COM-000002", "Fortuna Düsseldorf vs. FC St. Pauli"),
    "J03WOY": ("DFL-COM-000002", "Fortuna Düsseldorf vs. F.C. Hansa Rostock"),
    "J03WR9": ("DFL-COM-000002", "Fortuna Düsseldorf vs. 1. FC Kaiserslautern"),
}

# Speed thresholds (m/s). These are the common industry bands:
#   high-speed running > 19.8 km/h, sprinting > 25.2 km/h.
HSR_THRESHOLD_MS = 19.8 / 3.6  # 5.5 m/s
SPRINT_THRESHOLD_MS = 25.2 / 3.6  # 7.0 m/s

# Anything faster than this is a tracking glitch, not a footballer.
MAX_PLAUSIBLE_SPEED_MS = 12.5

# Top speed = highest average speed over any stretch of this many seconds
# (metrics.peak_speed). 1 s matches DFL's own speed to 0.04 km/h and differs by
# 0.01 km/h between 5 and 25 fps on J03WPY (analysis/top_speed.py).
TOP_SPEED_WINDOW_S = 1.0

# Possession phases (transform.add_possession_phase): a change of the
# provider's possession flag only counts if the new team keeps the ball at
# least this long. Measured on J03WPY (analysis/possession_diag.py): A->B->A
# blips under 1 s are 11% of switches. During them the flag agrees with the
# team of the nearest player only 47% of the time, i.e. contested duels.
POSSESSION_MIN_SPELL_S = 1.0

# Space control (space_control.py): one pitch-control surface per this many
# seconds of live play. Control changes slowly: on J03WPY, 1 s and 0.2 s give
# averages within 0.3 percentage points, and 1 s takes ~11 s instead of ~52 s
# (analysis/space_control_check.py).
PITCH_CONTROL_EVERY_S = 1.0

# Passes (passes.py): the passer counts as "under pressure" when an opponent
# is within this distance at the kick frame. A convention, not a measurement:
# about one stride, so the opponent can reach the ball before or during the kick.
PRESSURE_RADIUS_M = 3.0

# Passes (passes.py), descriptive only: opponents within this distance of the
# passer at the kick, and how many of them are ahead of him (nearer the goal
# he attacks) or behind him. A convention: the players who can step into
# him or his first pass within about a second.
NEARBY_RADIUS_M = 5.0

# Pass probability (passes.py): p_success = sigmoid(slope * logit(p) + shift),
# with p = the passing team's pitch control at the target at the synced kick,
# and one (slope, shift) for ground passes and one for aerial passes (the ball
# above AERIAL_HEIGHT_M between kick and reception). Fitted on 5,814 synced
# passes of all 7 IDSSE matches. Leave-one-match-out, against a single curve
# (2.346, 0.952): log loss 0.269 vs 0.277, ROC-AUC 0.933 vs 0.931, better in
# 7 of 7 held-out matches (analysis/pass_pressure.py). The aerial curve is
# flatter and lower: where a lofted ball lands is a duel, so who would get
# there first matters less, and the pass is harder.
AERIAL_HEIGHT_M = 2.0
PASS_CALIBRATION = {"ground": (2.728, 1.246), "aerial": (1.572, 0.433)}

# Pass probability AT THE KICK (passes.first_touch_at_kick and
# pass_probability_at_kick, step 3 of the trajectory model): from the launch
# and the players when the ball is struck, the chance q that a teammate
# controls it first if anyone does, then p_success_kick =
# sigmoid(slope * logit(q) + shift), one curve for balls whose predicted path
# peaks above AERIAL_HEIGHT_M (lofted) and one for the rest.
# FIRST_TOUCH_RATE: how fast a player at the ball controls it (1/s). The data
# prefer 9 to Spearman's 4.3 (physics/first_touch.py's default): held-out
# log loss -1.9%, ROC-AUC 0.906 vs 0.898, 6 of 7 matches; flat between 9 and
# 13. The lofted curve: -5.3%, AUC 0.915 vs 0.906, 7 of 7. Fitted on 5,781
# synced passes of all 7 matches, leave-one-match-out
# (analysis/pass_model_kick.py).
FIRST_TOUCH_RATE = 9.0
PASS_KICK_CALIBRATION = {"ground": (1.182, 1.272), "aerial": (0.685, 0.160)}
