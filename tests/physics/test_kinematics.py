"""Unit tests for the time-to-intercept kernel (copied from KineticPitch-JAX):
hand-computed answers, and agreement between the JAX kernel and its NumPy twin."""

import math

import jax.numpy as jnp
import numpy as np
import pytest

from football_tracking.physics.grid import build_pitch_grid
from football_tracking.physics.kinematics import (
    all_players_tti,
    time_to_intercept,
    time_to_intercept_grid,
    time_to_intercept_reference,
)
from football_tracking.physics.types import MAX_ROSTER_PER_TEAM, PlayerBatch

TAU_REACT = 0.5
V_MAX = 8.0
A_MAX = 4.0
TAU_A = V_MAX / A_MAX  # 2.0 s
D_ACC = 0.5 * A_MAX * TAU_A**2  # 8.0 m


def _player(pos=(0.0, 0.0), vel=(0.0, 0.0), v_max=V_MAX, a_max=A_MAX, tau_react=TAU_REACT):
    return PlayerBatch(
        pos=jnp.array(pos),
        vel=jnp.array(vel),
        v_max=jnp.array(v_max),
        a_max=jnp.array(a_max),
        tau_react=jnp.array(tau_react),
        team_id=jnp.array(0),
        valid=jnp.array(True),
    )


def test_at_rest_player_within_acceleration_phase() -> None:
    # D = 4m < D_acc = 8m -> pure acceleration-phase formula.
    player = _player()
    target = jnp.array([4.0, 0.0])

    tti = float(time_to_intercept(target, player))

    expected = TAU_REACT + math.sqrt(2 * 4.0 / A_MAX)
    assert tti == pytest.approx(expected, rel=1e-6)


def test_at_rest_player_in_sprint_phase() -> None:
    # D = 20m > D_acc = 8m -> acceleration phase + constant-top-speed phase.
    player = _player()
    target = jnp.array([20.0, 0.0])

    tti = float(time_to_intercept(target, player))

    expected = TAU_REACT + TAU_A + (20.0 - D_ACC) / V_MAX
    assert tti == pytest.approx(expected, rel=1e-6)


def test_continuous_at_acceleration_sprint_boundary() -> None:
    player = _player()
    target = jnp.array([D_ACC, 0.0])

    tti = float(time_to_intercept(target, player))

    assert tti == pytest.approx(TAU_REACT + TAU_A, rel=1e-6)


def test_moving_player_reaches_sooner_when_moving_toward_target() -> None:
    target = jnp.array([20.0, 0.0])
    toward = _player(vel=(3.0, 0.0))
    away = _player(vel=(-3.0, 0.0))

    tti_toward = float(time_to_intercept(target, toward))
    tti_away = float(time_to_intercept(target, away))

    assert tti_toward < tti_away


def test_full_grid_is_finite_and_at_least_reaction_latency() -> None:
    grid = build_pitch_grid()
    player = _player()

    tti = time_to_intercept_grid(grid, player)

    assert tti.shape == (7314,)
    assert bool(jnp.all(jnp.isfinite(tti)))
    assert bool(jnp.all(tti >= TAU_REACT - 1e-9))


def _make_batch(n_valid_home: int, n_valid_away: int) -> PlayerBatch:
    n = 2 * MAX_ROSTER_PER_TEAM
    rng = np.random.default_rng(0)
    pos = rng.uniform(-50, 50, size=(n, 2))
    vel = rng.uniform(-2, 2, size=(n, 2))
    v_max = rng.uniform(6.5, 10.2, size=n)
    a_max = rng.uniform(3.0, 6.5, size=n)
    tau_react = rng.uniform(0.25, 0.80, size=n)
    team_id = np.array([0] * MAX_ROSTER_PER_TEAM + [1] * MAX_ROSTER_PER_TEAM)
    valid = np.array(
        [i < n_valid_home for i in range(MAX_ROSTER_PER_TEAM)]
        + [i < n_valid_away for i in range(MAX_ROSTER_PER_TEAM)]
    )
    return PlayerBatch(
        pos=jnp.array(pos), vel=jnp.array(vel), v_max=jnp.array(v_max),
        a_max=jnp.array(a_max), tau_react=jnp.array(tau_react),
        team_id=jnp.array(team_id), valid=jnp.array(valid),
    )


def test_all_players_tti_masks_invalid_rows_as_infinite() -> None:
    grid = build_pitch_grid()
    players = _make_batch(n_valid_home=11, n_valid_away=11)

    tti = all_players_tti(grid, players)

    assert tti.shape == (2 * MAX_ROSTER_PER_TEAM, 7314)
    valid_mask = np.asarray(players.valid)
    assert bool(jnp.all(jnp.isfinite(tti[valid_mask])))
    assert bool(jnp.all(jnp.isinf(tti[~valid_mask])))


def test_jax_matches_numpy_reference() -> None:
    grid = build_pitch_grid()
    scenarios = [
        (_player(), jnp.array([4.0, 0.0])),
        (_player(), jnp.array([20.0, 0.0])),
        (_player(vel=(3.0, 1.0)), jnp.array([15.0, -10.0])),
        (_player(pos=(-10.0, 5.0), vel=(-1.0, 2.0), v_max=9.0, a_max=5.0, tau_react=0.3), jnp.array([30.0, 20.0])),
    ]
    for player, target in scenarios:
        jax_val = float(time_to_intercept(target, player))
        ref_val = time_to_intercept_reference(np.asarray(target), player._replace(
            pos=np.asarray(player.pos), vel=np.asarray(player.vel),
            v_max=float(player.v_max), a_max=float(player.a_max), tau_react=float(player.tau_react),
        ))
        assert jax_val == pytest.approx(ref_val, rel=1e-5)

    # Also check full-grid equivalence for one scenario.
    player = _player(vel=(1.5, -0.5))
    jax_grid = np.asarray(time_to_intercept_grid(grid, player))
    ref_grid = np.array([
        time_to_intercept_reference(xy, player._replace(
            pos=np.asarray(player.pos), vel=np.asarray(player.vel),
            v_max=float(player.v_max), a_max=float(player.a_max), tau_react=float(player.tau_react),
        ))
        for xy in np.asarray(grid.coords)
    ])
    assert np.allclose(jax_grid, ref_grid, atol=1e-5)
