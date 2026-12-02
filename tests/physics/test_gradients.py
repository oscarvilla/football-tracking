"""Unit tests for the pressure-gradient kernel (copied from KineticPitch-JAX)."""

import jax.numpy as jnp
import numpy as np

from football_tracking.physics.gradients import pressure_gradient
from football_tracking.physics.types import MAX_ROSTER_PER_TEAM, PlayerBatch

N = 2 * MAX_ROSTER_PER_TEAM


def _batch(players: list[dict]) -> PlayerBatch:
    pos = np.zeros((N, 2))
    vel = np.zeros((N, 2))
    v_max = np.full(N, 8.0)
    a_max = np.full(N, 4.0)
    tau_react = np.full(N, 0.5)
    team_id = np.zeros(N, dtype=int)
    valid = np.zeros(N, dtype=bool)

    for i, p in enumerate(players):
        pos[i] = p["pos"]
        team_id[i] = p["team_id"]
        valid[i] = True

    return PlayerBatch(
        pos=jnp.array(pos), vel=jnp.array(vel), v_max=jnp.array(v_max),
        a_max=jnp.array(a_max), tau_react=jnp.array(tau_react),
        team_id=jnp.array(team_id), valid=jnp.array(valid),
    )


def test_gradient_points_toward_higher_control_team() -> None:
    # Team A player to the left, Team B player to the right -> control_A
    # decreases as x increases, so the gradient's x-component must be negative
    # (pointing back toward Team A's side, where control is higher).
    players = _batch([
        {"pos": (-30.0, 0.0), "team_id": 0},
        {"pos": (30.0, 0.0), "team_id": 1},
    ])

    grad = pressure_gradient(jnp.array([0.0, 0.0]), players)

    assert float(grad.grad_xy[0]) < 0.0
    assert bool(jnp.isfinite(grad.magnitude))


def test_gradient_magnitude_small_in_uncontested_territory() -> None:
    players = _batch([
        {"pos": (-30.0, 0.0), "team_id": 0},
        {"pos": (30.0, 0.0), "team_id": 1},
    ])

    # Deep in Team A's uncontested territory: control is saturated near 1,
    # so it's changing very little locally.
    deep = pressure_gradient(jnp.array([-45.0, 0.0]), players)
    # Near the contested midpoint: control is changing quickly.
    contested = pressure_gradient(jnp.array([0.0, 0.0]), players)

    assert float(deep.magnitude) < float(contested.magnitude)


def test_gradient_is_finite_at_an_arbitrary_non_grid_point() -> None:
    players = _batch([
        {"pos": (-12.3, 7.1), "team_id": 0},
        {"pos": (18.6, -4.2), "team_id": 1},
    ])

    grad = pressure_gradient(jnp.array([3.14, -2.71]), players)

    assert bool(jnp.all(jnp.isfinite(grad.grad_xy)))
    assert bool(jnp.isfinite(grad.magnitude))
