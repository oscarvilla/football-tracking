"""Typed structures shared by the physics engine.

Struct-of-arrays layout: each field of a `PlayerBatch` is ONE array that covers
every player (all positions in one (n, 2) array, all top speeds in one (n,)
array...), not a list of per-player objects. `jax.vmap` and `jax.jit` work
directly on this layout.

`PlayerBatch` is also used, unchanged, to represent a *single* player row:
when `jax.vmap` maps a function over a `PlayerBatch`'s leading axis, the
function receives the same `PlayerBatch` type back with each field reduced
to a scalar/lower-rank slice. No separate "PlayerRow" type is needed —
NamedTuple + vmap already gives this for free.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

MAX_ROSTER_PER_TEAM = 14
"""Fixed number of player slots per team (padding). On-pitch players fill the
first slots and the rest are marked `valid=False`. 14 leaves room for
substitutes. Because the array shape never changes, `jax.jit` compiles once
per match instead of once per player count."""


class PitchGrid(NamedTuple):
    coords: jnp.ndarray  # (n_cells, 2): (x, y) metres, centre origin


class PlayerBatch(NamedTuple):
    """Struct-of-arrays. Batch shape is `(2 * MAX_ROSTER_PER_TEAM, ...)`;
    a single-row slice (post-vmap) has the same fields with no leading axis.
    """

    pos: jnp.ndarray        # (..., 2) meters
    vel: jnp.ndarray        # (..., 2) m/s
    v_max: jnp.ndarray      # (...) m/s
    a_max: jnp.ndarray      # (...) m/s^2
    tau_react: jnp.ndarray  # (...) s
    team_id: jnp.ndarray    # (...) int, 0 or 1
    valid: jnp.ndarray      # (...) bool


class TimeToInterceptGrid(NamedTuple):
    tti: jnp.ndarray  # (n_cells,) seconds


class TeamControlSurface(NamedTuple):
    team_a_control: jnp.ndarray  # (n_cells,) in [0, 1]
    team_b_control: jnp.ndarray  # (n_cells,) == 1 - team_a_control


class PressureGradient(NamedTuple):
    query_xy: jnp.ndarray   # (2,)
    grad_xy: jnp.ndarray    # (2,)
    magnitude: jnp.ndarray  # scalar
