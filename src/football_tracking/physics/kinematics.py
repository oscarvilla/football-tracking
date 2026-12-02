"""Time to intercept: how long a player needs to reach a point.

The model has two phases:

1. Reaction. For `tau_react` seconds the player keeps their current velocity,
   so they drift to `pos + vel * tau_react`. This is why a player running
   the wrong way is slow to reach a point behind them.
2. Run. From there they accelerate at `a_max` in a straight line until they
   reach `v_max`, then hold it. They need `tau_a = v_max / a_max` seconds and
   `d_acc = a_max * tau_a^2 / 2` metres to reach top speed, so:
       distance <= d_acc:  t = sqrt(2 * distance / a_max)
       otherwise:          t = tau_a + (distance - d_acc) / v_max

time to intercept = tau_react + t.

`time_to_intercept` is the one scalar kernel (one player, one point). Every
other function vmaps it, and `pitch_control.control_at_point` and `jax.grad`
build on it, so the formula lives only here. `time_to_intercept_reference` is
a plain NumPy twin; the tests check that the two agree.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from football_tracking.physics.grid import PitchGrid
from football_tracking.physics.types import PlayerBatch

_A_MAX_EPS = 1e-4
_V_MAX_EPS = 1e-4
_NORM_EPS_SQ = 1e-12
"""`jnp.linalg.norm` has an undefined (NaN) gradient at exactly zero
displacement (0/0 in `v / ||v||`). This is reachable in practice: a masked
padding player's dummy position can coincide with a query point (e.g. both
default to the origin), and even though that row's contribution is masked
out downstream, `0 * NaN = NaN` still poisons the result under `jax.grad`.
Adding a tiny constant under the square root gives a well-defined,
negligibly-biased distance and gradient everywhere, including at zero."""


@jax.jit
def time_to_intercept(query_xy: jnp.ndarray, player: PlayerBatch) -> jnp.ndarray:
    """One player, one point. `player`'s fields are scalar/vector (no
    leading batch axis) — either a single manually-built `PlayerBatch` row,
    or what `jax.vmap` passes in when mapping over a batch's leading axis.
    """
    pos_after_react = player.pos + player.vel * player.tau_react
    displacement = query_xy - pos_after_react
    distance = jnp.sqrt(jnp.sum(displacement**2) + _NORM_EPS_SQ)

    a_max_safe = jnp.maximum(player.a_max, _A_MAX_EPS)
    v_max_safe = jnp.maximum(player.v_max, _V_MAX_EPS)
    tau_a = player.v_max / a_max_safe
    d_acc = 0.5 * a_max_safe * (tau_a**2)

    time_under_acceleration = jnp.sqrt(2.0 * distance / a_max_safe)
    time_sprinting = tau_a + (distance - d_acc) / v_max_safe
    sprint_tti = jnp.where(distance <= d_acc, time_under_acceleration, time_sprinting)

    return player.tau_react + sprint_tti


def time_to_intercept_reference(query_xy: np.ndarray, player: PlayerBatch) -> float:
    """Plain NumPy/Python twin of `time_to_intercept`, used to test the JAX version."""
    pos = np.asarray(player.pos, dtype=float)
    vel = np.asarray(player.vel, dtype=float)
    v_max = float(player.v_max)
    a_max = float(player.a_max)
    tau_react = float(player.tau_react)
    query_xy = np.asarray(query_xy, dtype=float)

    pos_after_react = pos + vel * tau_react
    displacement = query_xy - pos_after_react
    distance = math.sqrt(float(np.sum(displacement**2)) + _NORM_EPS_SQ)

    a_max_safe = max(a_max, _A_MAX_EPS)
    v_max_safe = max(v_max, _V_MAX_EPS)
    tau_a = v_max / a_max_safe
    d_acc = 0.5 * a_max_safe * (tau_a**2)

    if distance <= d_acc:
        sprint_tti = math.sqrt(2.0 * distance / a_max_safe)
    else:
        sprint_tti = tau_a + (distance - d_acc) / v_max_safe

    return tau_react + sprint_tti


@jax.jit
def time_to_intercept_grid(grid: PitchGrid, player: PlayerBatch) -> jnp.ndarray:
    """`jax.vmap` of `time_to_intercept` over the pitch grid, for one player."""
    return jax.vmap(time_to_intercept, in_axes=(0, None))(grid.coords, player)


@jax.jit
def all_players_tti(grid: PitchGrid, players: PlayerBatch) -> jnp.ndarray:
    """`jax.vmap` of `time_to_intercept_grid` over the player axis. Rows of
    invalid (padding) players are `+inf` everywhere."""
    tti = jax.vmap(time_to_intercept_grid, in_axes=(None, 0))(grid, players)
    return jnp.where(players.valid[:, None], tti, jnp.inf)
