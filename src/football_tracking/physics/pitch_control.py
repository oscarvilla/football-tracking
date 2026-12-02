"""Pitch control: the probability that each team would win the ball at a point.

At one point:
1. Compute every valid player's time to intercept (kinematics.py).
2. Turn each into a weight with a logistic curve relative to the fastest
   player:  p_i = 1 / (1 + exp((tti_i - min_tti) / SIGMA_TIME)).
   The fastest player gets 0.5; a player SIGMA_TIME (0.45 s) slower gets
   0.27; a player 2 s slower gets about 0.01. SIGMA_TIME is the uncertainty
   in arrival time: the larger it is, the more a slightly slower player
   still counts.
3. Sum the weights per team and normalise:  control_A = sum_A / (sum_A + sum_B).

So the two teams' controls add up to 1 at every point. Two players arriving
at the same time split the point 50/50, and a teammate close behind adds to
their team's share.

`control_at_point` takes any continuous point, not only a grid cell.
`control_surface` vmaps it over the grid, and gradients.py passes it straight
to `jax.grad`. The `_reference` functions are plain NumPy twins, used only in
tests.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from football_tracking.physics.grid import PitchGrid
from football_tracking.physics.kinematics import time_to_intercept, time_to_intercept_reference
from football_tracking.physics.types import PlayerBatch, TeamControlSurface

SIGMA_TIME = 0.45
"""Spread of the logistic in seconds: the uncertainty in arrival time."""

_TOTAL_EPS = 1e-9


def per_player_control_weights(query_xy: jnp.ndarray, players: PlayerBatch, sigma_time: float = SIGMA_TIME) -> jnp.ndarray:
    """Each valid player's logistic weight `p_i` at `query_xy`, before the
    per-team sum. Kept separate so the weights can be inspected (or
    aggregated differently) without copying the physics."""
    tti = jax.vmap(time_to_intercept, in_axes=(None, 0))(query_xy, players)
    tti = jnp.where(players.valid, tti, jnp.inf)

    min_tti = jnp.min(tti)
    z = (tti - min_tti) / sigma_time
    # `z` is +inf for invalid rows. Forward-pass-wise, exp(inf) -> 0
    # contribution is already correct, but jax.grad differentiates the
    # sigmoid *at* z=+inf, which is an inf/inf indeterminate form -> NaN,
    # even though the true limiting derivative is 0. Clamp the *input* to a
    # safe value for invalid rows before exp() (not just mask the output
    # afterward) so the sigmoid is never evaluated at infinity at all; the
    # team-sum mask below still excludes their contribution regardless of
    # what value they compute.
    z_safe = jnp.where(players.valid, z, 0.0)
    return 1.0 / (1.0 + jnp.exp(z_safe))


@jax.jit
def control_at_point(query_xy: jnp.ndarray, players: PlayerBatch, sigma_time: float = SIGMA_TIME) -> jnp.ndarray:
    """Team A's (team_id 0) control probability at one point. `players`
    covers both teams; rows with `valid=False` are ignored."""
    p_i = per_player_control_weights(query_xy, players, sigma_time)

    is_team_a = players.valid & (players.team_id == 0)
    is_team_b = players.valid & (players.team_id == 1)
    team_a_sum = jnp.sum(jnp.where(is_team_a, p_i, 0.0))
    team_b_sum = jnp.sum(jnp.where(is_team_b, p_i, 0.0))

    return team_a_sum / (team_a_sum + team_b_sum + _TOTAL_EPS)


def per_player_control_weights_reference(query_xy: np.ndarray, players: PlayerBatch, sigma_time: float = SIGMA_TIME) -> np.ndarray:
    """Plain NumPy twin of `per_player_control_weights`, used in tests."""
    query_xy = np.asarray(query_xy, dtype=float)
    n = len(np.asarray(players.valid))

    tti = np.full(n, math.inf)
    for i in range(n):
        if not bool(np.asarray(players.valid)[i]):
            continue
        row = PlayerBatch(
            pos=np.asarray(players.pos)[i], vel=np.asarray(players.vel)[i],
            v_max=float(np.asarray(players.v_max)[i]), a_max=float(np.asarray(players.a_max)[i]),
            tau_react=float(np.asarray(players.tau_react)[i]),
            team_id=int(np.asarray(players.team_id)[i]), valid=True,
        )
        tti[i] = time_to_intercept_reference(query_xy, row)

    min_tti = tti.min()
    return 1.0 / (1.0 + np.exp((tti - min_tti) / sigma_time))


def control_at_point_reference(query_xy: np.ndarray, players: PlayerBatch, sigma_time: float = SIGMA_TIME) -> float:
    """Plain NumPy twin of `control_at_point`, used in tests."""
    p_i = per_player_control_weights_reference(query_xy, players, sigma_time)

    team_id = np.asarray(players.team_id)
    valid = np.asarray(players.valid)
    team_a_sum = float(p_i[valid & (team_id == 0)].sum())
    team_b_sum = float(p_i[valid & (team_id == 1)].sum())

    return team_a_sum / (team_a_sum + team_b_sum + _TOTAL_EPS)


@jax.jit
def control_surface(grid: PitchGrid, players: PlayerBatch) -> TeamControlSurface:
    """`jax.vmap` of `control_at_point` over every cell of `grid`: one frame's surface."""
    team_a_control = jax.vmap(control_at_point, in_axes=(0, None))(grid.coords, players)
    return TeamControlSurface(team_a_control=team_a_control, team_b_control=1.0 - team_a_control)
