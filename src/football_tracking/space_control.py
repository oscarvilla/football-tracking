"""Stage 4 - METRICS: space control from physics-informed pitch control.

Question: how much of the pitch, and of each third, does each team control?

For one frame, ``physics.pitch_control.control_surface`` gives home's
probability of reaching each 1 m cell of the pitch first. Every player is
modelled with the same speed, acceleration and reaction time
(``physics.defaults``), plus their position and current velocity. Away's
control is 1 - home's.

The mean of a team's control over a zone is the share of that zone the team
controls: 0.6 in the middle third means it would win the race to 60% of that
area. We report it per frame x team x zone, where zone is the whole pitch or
one of the three thirds, seen from the team: ``defensive`` is the third
nearest its own goal (home defends x < 0, STATIC_HOME_AWAY).

Three choices to know about:

- One frame per ``PITCH_CONTROL_EVERY_S`` (1 s) of live play. Control changes
  slowly, and 25 surfaces per second would cost 25x the time for almost the
  same averages. A full match is about 5,500 surfaces, ~15 s on a laptop.
- Frames where either team has fewer than 9 tracked players are skipped
  (same rule as team shape): a missing player would hand their space to the
  opponent.
- No recalibration. ``physics.recalibration`` corrects PASS probabilities;
  applied here it would just tilt the symmetric surface towards home.

Each surface is reduced to its zone shares as soon as it is computed, so the
7,314-cell surfaces are never stored.
"""

import jax
import numpy as np
import pandas as pd

from football_tracking.config import PITCH_CONTROL_EVERY_S
from football_tracking.physics.defaults import DEFAULT_A_MAX, DEFAULT_TAU_REACT, DEFAULT_V_MAX
from football_tracking.physics.grid import build_pitch_grid
from football_tracking.physics.pitch_control import control_surface
from football_tracking.physics.types import MAX_ROSTER_PER_TEAM, PlayerBatch

BATCH_SIZE = 64  # frames per JAX call; the original project measured 443-449 surfaces/s at 16-64
MIN_PLAYERS = 9  # per team, as in metrics.team_shape_summary
ZONES = ["whole_pitch", "defensive", "middle", "attacking"]
TEAM_ID = {"home": 0, "away": 1}  # team_id 0 is "team A" in the engine: control_surface returns home's control


def sample_frames(frames: pd.DataFrame, every_s: float = PITCH_CONTROL_EVERY_S) -> pd.DataFrame:
    """The first live frame in each ``every_s`` window of each period.

    Live = ball alive and a possession phase known. Windows are aligned on the
    period clock (0-1 s, 1-2 s, ...), so the result does not depend on the
    frame rate.
    """
    live = frames[frames["ball_alive"] & frames["possession_phase"].notna()]
    window = np.floor(live["time_s"] / every_s + 1e-9)  # +1e-9: 2.0 / 1.0 must land in window 2, not 1
    return live.groupby([live["period_id"], window]).head(1).sort_values(["period_id", "frame_id"])


def _slotted(positions: pd.DataFrame, keys: pd.DataFrame) -> pd.DataFrame:
    """The tracked players at each frame of ``keys``, with ``f`` (the row of
    ``keys``) and ``slot``: home 0-13, away 14-27, by player_id within a team."""
    keys = keys[["period_id", "frame_id"]].reset_index(drop=True)
    p = positions.merge(keys.reset_index(names="f"), on=["period_id", "frame_id"])
    p = p.dropna(subset=["x", "y"]).sort_values(["f", "team", "player_id"])
    p["slot"] = p.groupby(["f", "team"]).cumcount()
    if (p["slot"] >= MAX_ROSTER_PER_TEAM).any():
        raise ValueError(f"more than {MAX_ROSTER_PER_TEAM} players of one team in a frame")
    p["slot"] += p["team"].map(TEAM_ID) * MAX_ROSTER_PER_TEAM
    return p


def player_batches(positions: pd.DataFrame, keys: pd.DataFrame) -> tuple[PlayerBatch, pd.DataFrame]:
    """One ``PlayerBatch`` per frame in ``keys`` (period_id, frame_id), stacked.

    Each field gets a leading frame axis: ``pos`` is (n_frames, 28, 2). Home
    players fill slots 0-13 and away players slots 14-27; empty slots are
    ``valid=False``. A missing velocity (a player's first frame) counts as 0.
    Also returns the number of players per frame and team.
    """
    keys = keys[["period_id", "frame_id"]].reset_index(drop=True)
    p = _slotted(positions, keys)
    n, slots = len(keys), 2 * MAX_ROSTER_PER_TEAM
    pos = np.zeros((n, slots, 2), dtype=np.float32)
    vel = np.zeros((n, slots, 2), dtype=np.float32)
    valid = np.zeros((n, slots), dtype=bool)
    f, s = p["f"].to_numpy(), p["slot"].to_numpy()
    pos[f, s] = p[["x", "y"]].to_numpy()
    vel[f, s] = p[["vx", "vy"]].fillna(0.0).to_numpy()
    valid[f, s] = True

    def full(value):
        return np.full((n, slots), value, dtype=np.float32)

    team_id = np.tile(np.repeat([0, 1], MAX_ROSTER_PER_TEAM), (n, 1))
    batch = PlayerBatch(pos=pos, vel=vel, v_max=full(DEFAULT_V_MAX), a_max=full(DEFAULT_A_MAX),
                        tau_react=full(DEFAULT_TAU_REACT), team_id=team_id, valid=valid)
    counts = p.groupby(["f", "team"]).size().unstack("team").reindex(index=range(n), columns=list(TEAM_ID))
    return batch, counts.fillna(0).astype(int)


def slot_player_ids(positions: pd.DataFrame, keys: pd.DataFrame) -> np.ndarray:
    """(n_frames, 28) object array: who is in each slot of ``player_batches``
    for the same ``keys`` (None where the slot is empty)."""
    p = _slotted(positions, keys)
    ids = np.full((len(keys), 2 * MAX_ROSTER_PER_TEAM), None, dtype=object)
    ids[p["f"].to_numpy(), p["slot"].to_numpy()] = p["player_id"].to_numpy()
    return ids


@jax.jit
def _home_control(grid, batch: PlayerBatch):
    """Home's control surface for every frame in ``batch``: (n_frames, n_cells)."""
    return jax.vmap(lambda players: control_surface(grid, players).team_a_control)(batch)


def _zone_masks(grid_x: np.ndarray, pitch_length: float) -> np.ndarray:
    """(4, n_cells) 0/1 masks in pitch coordinates: whole, left, middle, right third.

    A cell exactly on a third line (x = +-length/6) goes to the middle. The grid
    is float32, so "exactly" needs a tolerance: -17.5 is stored as -17.499996
    and +17.5 as +17.500002. Without it the two lines would fall on different
    sides and the thirds would not be mirror images.
    """
    edge = pitch_length / 6 + 1e-4  # 0.1 mm
    return np.stack([np.ones_like(grid_x), grid_x < -edge, np.abs(grid_x) <= edge, grid_x > edge]).astype(np.float32)


def space_control_per_frame(
    positions: pd.DataFrame,
    frames: pd.DataFrame,
    pitch_length: float,
    pitch_width: float,
    every_s: float = PITCH_CONTROL_EVERY_S,
    min_players: int = MIN_PLAYERS,
) -> pd.DataFrame:
    """Share of the pitch and of each third that each team controls.

    Grain: one row per sampled frame x team x zone (``whole_pitch`` /
    ``defensive`` / ``middle`` / ``attacking``, seen from the team).
    ``control_share`` is in [0, 1], and home + away = 1 in every zone.
    ``phase`` and ``ball_third`` are defined as in ``metrics.team_shape_per_frame``.
    """
    keys = sample_frames(frames, every_s)
    batch, counts = player_batches(positions, keys)
    keep = ((counts["home"] >= min_players) & (counts["away"] >= min_players)).to_numpy()
    keys = keys.reset_index(drop=True)[keep]
    batch = PlayerBatch(*(np.asarray(field)[keep] for field in batch))

    cols = ["match_id", "period_id", "frame_id", "time_s", "team", "phase", "ball_third", "zone", "control_share"]
    if not keep.any():
        return pd.DataFrame(columns=cols)

    grid = build_pitch_grid(pitch_length, pitch_width)
    masks = _zone_masks(np.asarray(grid.coords[:, 0]), pitch_length)  # whole, left, middle, right
    n = len(keys)
    shares = np.zeros((n, 4), dtype=np.float64)
    for start in range(0, n, BATCH_SIZE):
        idx = np.arange(start, start + BATCH_SIZE).clip(max=n - 1)  # pad the last batch: one shape, one compile
        surf = np.asarray(_home_control(grid, PlayerBatch(*(field[idx] for field in batch))))
        shares[start:start + BATCH_SIZE] = (surf @ masks.T / masks.sum(axis=1))[: n - start]

    # Columns of `shares` are home's control over whole / left / middle / right.
    # Seen from away, left is its attacking third, and its control is 1 - home's.
    home = pd.DataFrame(shares, columns=ZONES)
    away = 1 - home[["whole_pitch", "attacking", "middle", "defensive"]].set_axis(ZONES, axis=1)
    wide = pd.concat([keys.reset_index(drop=True).assign(team="home"), home], axis=1)
    wide = pd.concat([wide, pd.concat([keys.reset_index(drop=True).assign(team="away"), away], axis=1)])

    out = wide.melt(
        id_vars=["match_id", "period_id", "frame_id", "time_s", "team", "possession_phase", "ball_x"],
        value_vars=ZONES, var_name="zone", value_name="control_share",
    )
    out["phase"] = (out["possession_phase"] == out["team"]).map({True: "in_possession", False: "out_of_possession"})
    own_goal = out["team"].map({"home": -pitch_length / 2, "away": pitch_length / 2})
    third = pitch_length / 3
    out["ball_third"] = pd.cut((out["ball_x"] - own_goal).abs(), [-1e-9, third, 2 * third, 3 * third + 1e-9],
                               labels=["defensive", "middle", "attacking"])
    out["zone"] = pd.Categorical(out["zone"], categories=ZONES, ordered=True)
    return out[cols].sort_values(["period_id", "frame_id", "team", "zone"], ignore_index=True)


def space_control_summary(control: pd.DataFrame, by: tuple[str, ...] = ("team", "phase", "zone")) -> pd.DataFrame:
    """Average share controlled (percent) per group, and how many frames it rests on.

    Grain: one row per value of ``by``. Add ``"ball_third"`` to see how
    control depends on where the ball is.
    """
    g = control.groupby(list(by), observed=True)["control_share"]
    return pd.DataFrame({"control_pct": (g.mean() * 100).round(1), "n_frames": g.size()}).reset_index()
