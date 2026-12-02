"""Pressure gradient: the direction in which Team A's control rises fastest at
a point, and how fast (control per metre).

This is `jax.grad` of the same `control_at_point` that the surface is built
from: an exact derivative from automatic differentiation, not a finite
difference between neighbouring grid cells. It works at any point, not only
at grid cells. A large magnitude marks the frontier where control flips from
one team to the other.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from football_tracking.physics.pitch_control import control_at_point
from football_tracking.physics.types import PlayerBatch, PressureGradient

_control_grad = jax.grad(control_at_point, argnums=0)


@jax.jit
def pressure_gradient(query_xy: jnp.ndarray, players: PlayerBatch) -> PressureGradient:
    """Direction/magnitude of fastest increase in Team A's control at
    `query_xy`, which may be any point, not only a grid cell.

    Coerced to a single `(2,)` array up front: a bare `(x, y)` Python tuple
    would otherwise be treated as a 2-leaf pytree by `jax.grad`'s own
    argnums handling rather than one array leaf, breaking arithmetic inside
    `time_to_intercept`.
    """
    query_xy = jnp.asarray(query_xy)
    grad_xy = _control_grad(query_xy, players)
    magnitude = jnp.linalg.norm(grad_xy)
    return PressureGradient(query_xy=query_xy, grad_xy=grad_xy, magnitude=magnitude)
