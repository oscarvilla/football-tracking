"""The pitch grid: the points where pitch control is evaluated.

The default grid has 106 x 69 = 7,314 points at 1 m spacing. It covers a
105 x 68 m pitch with the centre spot at the origin, and both touchlines and
goal lines are included. It is built once and reused for every frame.

The pitch-control model itself has no pitch-size term; only the grid it is
sampled on does. Pass a match's own pitch size (`MatchMeta.pitch_length`,
`pitch_width`) to `build_pitch_grid` so that "share of the pitch" means share
of THAT pitch."""

from __future__ import annotations

import jax.numpy as jnp

from football_tracking.physics.types import PitchGrid

PITCH_X_MIN, PITCH_X_MAX = -52.5, 52.5
PITCH_Y_MIN, PITCH_Y_MAX = -34.0, 34.0
GRID_SPACING_M = 1.0

N_X = 106  # (52.5 - (-52.5)) / 1.0 + 1
N_Y = 69   # (34.0 - (-34.0)) / 1.0 + 1
N_CELLS = N_X * N_Y  # 7,314

_SPACING_FIT_M = 1e-6
"""A pitch extent must be a whole number of grid spacings to within this —
otherwise the grid would not reach the touchlines and shares would be of a
different area than the pitch."""


def _cells(extent_m: float, spacing_m: float, axis: str) -> int:
    steps = extent_m / spacing_m
    if extent_m <= 0 or spacing_m <= 0 or abs(steps - round(steps)) > _SPACING_FIT_M:
        raise ValueError(f"pitch {axis} {extent_m} m is not a whole number of {spacing_m} m grid spacings")
    return int(round(steps)) + 1


def build_pitch_grid(
    pitch_length_m: float = PITCH_X_MAX - PITCH_X_MIN,
    pitch_width_m: float = PITCH_Y_MAX - PITCH_Y_MIN,
    spacing_m: float = GRID_SPACING_M,
) -> PitchGrid:
    """Grid over a `pitch_length_m` x `pitch_width_m` pitch, centre origin, at
    `spacing_m`, including both touchlines and goal lines. Pure and
    deterministic; with no arguments it is the engine's 105 x 68 m grid."""
    n_x = _cells(pitch_length_m, spacing_m, "length")
    n_y = _cells(pitch_width_m, spacing_m, "width")
    xs = jnp.linspace(-pitch_length_m / 2.0, pitch_length_m / 2.0, n_x)
    ys = jnp.linspace(-pitch_width_m / 2.0, pitch_width_m / 2.0, n_y)
    xx, yy = jnp.meshgrid(xs, ys, indexing="xy")
    coords = jnp.stack([xx.ravel(), yy.ravel()], axis=-1)
    return PitchGrid(coords=coords)


PITCH_GRID = build_pitch_grid()
"""The default 105 x 68 m grid. Reuse it instead of rebuilding it."""
