"""First touch: who reaches a moving ball first, along its whole path.

Written for this repo (not part of the KineticPitch-JAX copy). Pitch control
asks who reaches a fixed point first. A pass is a ball that MOVES: a defender
can cut it out anywhere along the way, and the ball can run out of play. This
follows the physics-based pass model of Spearman et al. (2017) and
Spearman (2018), in the form of Laurie Shaw's open Friends-of-Tracking
code (sigma = 0.45 s, rate = 4.3 /s), with the pieces this repo already has: the ball path from ball.py and each player's
time to intercept from kinematics.py.

At every step j of the path (time t_j after the kick, every 0.04 s):

1. Who could be there? Player i reaches the ball's position by t_j with
   probability  a_ij = 1 / (1 + exp(-(t_j - tti_ij) * pi / (sqrt(3) * sigma)))
   where tti_ij is his time to intercept that position. sigma = 0.45 s is
   the STANDARD DEVIATION of his arrival time, as in Spearman's model (a
   logistic with standard deviation sigma has scale sigma * sqrt(3) / pi =
   0.25 s). Pitch control (pitch_control.py, copied) uses 0.45 s as the
   logistic's scale instead, a curve 1.8x wider. That is harmless there,
   where only the gaps between players matter, but not here: along a path
   the tails ADD UP: with the wider curve, a defender 4 m off the line, 10 m
   from the passer, who cannot get there until the ball is long past, still
   won a 19 m/s pass 42% of the time; with this one, 8%.
2. Can the ball be played? Only below REACH_M (2.5 m: a header) and only
   while it is in play: from the moment it is on the pitch until it leaves
   it. A ball that leaves stays out. A ball that starts outside the lines (a
   throw-in, taken a few centimetres beyond the touchline) is in play once it
   comes in.
3. Does someone take it? Players who are there gain control at RATE per
   second each, so the total rate is  RATE * sum_i a_ij  and the chance that
   nobody has controlled the ball before step j is
   S_j = exp(-sum_{k<j} rate_k * dt). Within a step the control goes to each
   player in proportion to a_ij (competing exponential clocks).

Output: each player's probability of being the FIRST to control the ball,
and the probability that nobody does within the path (it goes out of play
or is never reached). They add up to 1.

What it does not know: a goalkeeper's hands (more reach in his area), which
way a player faces, and a ball that bounces. RATE and REACH_M are fitted or
checked in the pass model (stage 4), not here.

`first_touch_reference` is a plain NumPy twin, used only in tests.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from football_tracking.physics.ball import STEP_S
from football_tracking.physics.kinematics import time_to_intercept, time_to_intercept_reference
from football_tracking.physics.types import PlayerBatch

SIGMA_ARRIVAL_S = 0.45
"""Standard deviation of a player's arrival time (s), Spearman's value."""
RATE = 4.3
"""Control rate (1/s) of a player who is at the ball: he controls it within
~0.23 s on average. Spearman's value; the pass model can refit it."""
_PI_OVER_SQRT3 = float(np.pi / np.sqrt(3.0))
REACH_M = 2.5
"""Highest ball a player can play (m): a header."""


def playable(path_xy, path_z, half_length, half_width, reach: float = REACH_M):
    """(n_steps,) 1.0 where the ball can be played: in play (from when it is on
    the pitch until it leaves it) and no higher than ``reach``. Works on one
    path or, with a leading axis, on many."""
    inside = (jnp.abs(path_xy[..., 0]) <= half_length) & (jnp.abs(path_xy[..., 1]) <= half_width)
    entered = jnp.cumsum(inside, axis=-1) > 0                  # has been on the pitch
    left = jnp.cumsum(entered & ~inside, axis=-1) > 0          # ... and has left it since: out for good
    return (entered & ~left) * (path_z <= reach)


def first_touch(path_xy, path_z, t0, players: PlayerBatch, eligible, half_length, half_width,
                sigma: float = SIGMA_ARRIVAL_S, rate: float = RATE, reach: float = REACH_M):
    """(p_player (n_players,), p_none) for one ball path.

    path_xy (n_steps, 2), path_z (n_steps,): the ball at t0, t0 + STEP_S, ...
    (seconds after the kick, the moment the players' positions describe).
    eligible (n_players,): who may take the ball (False for the passer).
    The pitch spans |x| <= half_length, |y| <= half_width.
    """
    t = t0 + STEP_S * jnp.arange(path_xy.shape[0])
    tti = jax.vmap(lambda q: jax.vmap(time_to_intercept, in_axes=(None, 0))(q, players))(path_xy)  # (steps, players)
    ok = players.valid & eligible
    z = jnp.where(ok[None, :], (t[:, None] - tti) * _PI_OVER_SQRT3 / sigma, -50.0)
    there = jnp.where(ok[None, :], jax.nn.sigmoid(z), 0.0)

    total = there.sum(axis=1)
    hazard = rate * playable(path_xy, path_z, half_length, half_width, reach) * total * STEP_S  # (steps,)
    survive = jnp.exp(-jnp.concatenate([jnp.zeros(1), jnp.cumsum(hazard)[:-1]]))
    taken = survive * (1.0 - jnp.exp(-hazard))                    # P(first control in step j)
    share = there / jnp.where(total > 0, total, 1.0)[:, None]
    p_player = (taken[:, None] * share).sum(axis=0)
    p_none = jnp.exp(-hazard.sum())
    return p_player, p_none


first_touches = jax.jit(jax.vmap(first_touch, in_axes=(0, 0, 0, 0, 0, None, None, None, None, None)))
"""`first_touch` for many passes: paths, t0, players and eligible with a leading axis;
pitch size, sigma, rate and reach shared."""


def first_touch_reference(path_xy, path_z, t0, players: PlayerBatch, eligible, half_length, half_width,
                          sigma: float = SIGMA_ARRIVAL_S, rate: float = RATE, reach: float = REACH_M):
    """Plain NumPy/Python twin of `first_touch`, used in tests."""
    path_xy, path_z = np.asarray(path_xy, float), np.asarray(path_z, float)
    valid, eligible = np.asarray(players.valid, bool), np.asarray(eligible, bool)
    n = len(valid)
    p_player, survive, entered, out = np.zeros(n), 1.0, False, False
    for j in range(len(path_xy)):
        t = t0 + STEP_S * j
        inside = abs(path_xy[j, 0]) <= half_length and abs(path_xy[j, 1]) <= half_width
        entered = entered or inside
        out = out or (entered and not inside)
        there = np.zeros(n)
        for i in range(n):
            if valid[i] and eligible[i]:
                row = PlayerBatch(pos=np.asarray(players.pos)[i], vel=np.asarray(players.vel)[i],
                                  v_max=float(np.asarray(players.v_max)[i]), a_max=float(np.asarray(players.a_max)[i]),
                                  tau_react=float(np.asarray(players.tau_react)[i]),
                                  team_id=int(np.asarray(players.team_id)[i]), valid=True)
                there[i] = 1 / (1 + np.exp(-(t - time_to_intercept_reference(path_xy[j], row)) * _PI_OVER_SQRT3 / sigma))
        playable = 0.0 if (not entered or out or path_z[j] > reach) else 1.0
        hazard = rate * playable * there.sum() * STEP_S
        taken = survive * (1 - np.exp(-hazard))
        if there.sum() > 0:
            p_player += taken * there / there.sum()
        survive *= np.exp(-hazard)
    return p_player, survive
