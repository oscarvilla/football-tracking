"""Unit tests for the team pitch-control synthesis kernel (copied from KineticPitch-JAX):
hand-computed answers, and agreement between the JAX kernel and its NumPy twin."""

import jax.numpy as jnp
import numpy as np
import pytest

from football_tracking.physics.grid import build_pitch_grid
from football_tracking.physics.pitch_control import (
    SIGMA_TIME,
    control_at_point,
    control_at_point_reference,
    control_surface,
)
from football_tracking.physics.types import MAX_ROSTER_PER_TEAM, PlayerBatch

N = 2 * MAX_ROSTER_PER_TEAM


def _batch(players: list[dict]) -> PlayerBatch:
    """`players` is a list of up to N dicts with pos/vel/v_max/a_max/tau_react/team_id;
    remaining slots are padded as invalid."""
    pos = np.zeros((N, 2))
    vel = np.zeros((N, 2))
    v_max = np.full(N, 8.0)
    a_max = np.full(N, 4.0)
    tau_react = np.full(N, 0.5)
    team_id = np.zeros(N, dtype=int)
    valid = np.zeros(N, dtype=bool)

    for i, p in enumerate(players):
        pos[i] = p["pos"]
        vel[i] = p.get("vel", (0.0, 0.0))
        v_max[i] = p.get("v_max", 8.0)
        a_max[i] = p.get("a_max", 4.0)
        tau_react[i] = p.get("tau_react", 0.5)
        team_id[i] = p["team_id"]
        valid[i] = True

    return PlayerBatch(
        pos=jnp.array(pos), vel=jnp.array(vel), v_max=jnp.array(v_max),
        a_max=jnp.array(a_max), tau_react=jnp.array(tau_react),
        team_id=jnp.array(team_id), valid=jnp.array(valid),
    )


def test_equidistant_players_split_control_evenly() -> None:
    players = _batch([
        {"pos": (-5.0, 0.0), "team_id": 0},
        {"pos": (5.0, 0.0), "team_id": 1},
    ])
    target = jnp.array([0.0, 0.0])

    team_a = float(control_at_point(target, players))

    assert team_a == pytest.approx(0.5, abs=1e-6)


def test_closer_team_dominates_control() -> None:
    players = _batch([
        {"pos": (-1.0, 0.0), "team_id": 0},   # very close
        {"pos": (-40.0, 0.0), "team_id": 1},  # far away
    ])
    target = jnp.array([0.0, 0.0])

    team_a = float(control_at_point(target, players))

    assert team_a > 0.9


def test_full_grid_sums_to_one_and_in_range() -> None:
    grid = build_pitch_grid()
    players = _batch([
        {"pos": (-10.0, 0.0), "team_id": 0},
        {"pos": (10.0, 0.0), "team_id": 1},
        {"pos": (-20.0, 10.0), "team_id": 0},
        {"pos": (20.0, -10.0), "team_id": 1},
    ])

    surface = control_surface(grid, players)

    assert surface.team_a_control.shape == (7314,)
    total = surface.team_a_control + surface.team_b_control
    assert bool(jnp.all(jnp.abs(total - 1.0) < 1e-5))
    assert bool(jnp.all(surface.team_a_control >= -1e-9))
    assert bool(jnp.all(surface.team_a_control <= 1.0 + 1e-9))


def test_invalid_player_does_not_affect_result() -> None:
    target = jnp.array([0.0, 0.0])
    without_phantom = _batch([
        {"pos": (-5.0, 0.0), "team_id": 0},
        {"pos": (5.0, 0.0), "team_id": 1},
    ])

    # Same two players, plus a third slot that IS populated with data but
    # left invalid -- must not change the result.
    pos = np.array(without_phantom.pos)
    vel = np.array(without_phantom.vel)
    v_max = np.array(without_phantom.v_max)
    a_max = np.array(without_phantom.a_max)
    tau_react = np.array(without_phantom.tau_react)
    team_id = np.array(without_phantom.team_id)
    valid = np.array(without_phantom.valid)
    pos[5] = [0.01, 0.0]  # a player right at the target, if it counted, would dominate
    team_id[5] = 0
    valid[5] = False

    with_unused_phantom = PlayerBatch(
        pos=jnp.array(pos), vel=jnp.array(vel), v_max=jnp.array(v_max),
        a_max=jnp.array(a_max), tau_react=jnp.array(tau_react),
        team_id=jnp.array(team_id), valid=jnp.array(valid),
    )

    result_without = float(control_at_point(target, without_phantom))
    result_with = float(control_at_point(target, with_unused_phantom))

    assert result_without == pytest.approx(result_with, rel=1e-6)


def test_omitted_sigma_time_matches_explicit_default() -> None:
    """004-model-refinement T003: control_at_point's new sigma_time
    parameter must be fully backward-compatible — every existing call
    (which never passes it) must behave identically to passing the
    documented default explicitly."""
    players = _batch([
        {"pos": (-10.0, 5.0), "vel": (1.0, 0.0), "team_id": 0},
        {"pos": (8.0, -3.0), "vel": (-0.5, 0.5), "team_id": 1},
    ])
    target = jnp.array([2.0, 1.0])

    omitted = float(control_at_point(target, players))
    explicit_default = float(control_at_point(target, players, sigma_time=SIGMA_TIME))

    assert omitted == pytest.approx(explicit_default, rel=1e-9)


def test_explicit_sigma_time_shifts_result() -> None:
    """A different sigma_time must actually change the sharpness of the
    logistic synthesis for a non-tied case (not silently ignored)."""
    players = _batch([
        {"pos": (-2.0, 0.0), "team_id": 0},
        {"pos": (3.0, 0.0), "team_id": 1},  # slightly farther -> a small, real TTI gap
    ])
    target = jnp.array([0.0, 0.0])

    sharp = float(control_at_point(target, players, sigma_time=0.05))
    soft = float(control_at_point(target, players, sigma_time=5.0))

    # A small sigma_time makes a small TTI edge decisive (pushes toward the
    # closer team); a large one blurs it back toward an even split.
    assert sharp > 0.9
    assert abs(soft - 0.5) < abs(sharp - 0.5)


def test_jax_matches_numpy_reference_with_custom_sigma_time() -> None:
    players = _batch([
        {"pos": (-10.0, 5.0), "vel": (1.0, 0.0), "team_id": 0},
        {"pos": (8.0, -3.0), "vel": (-0.5, 0.5), "team_id": 1},
    ])
    target = jnp.array([2.0, 1.0])

    jax_val = float(control_at_point(target, players, sigma_time=0.8))
    ref_val = control_at_point_reference(np.asarray(target), players, sigma_time=0.8)

    assert jax_val == pytest.approx(ref_val, rel=1e-5)


def test_jax_matches_numpy_reference() -> None:
    players = _batch([
        {"pos": (-10.0, 5.0), "vel": (1.0, 0.0), "team_id": 0},
        {"pos": (8.0, -3.0), "vel": (-0.5, 0.5), "team_id": 1},
        {"pos": (-25.0, -10.0), "team_id": 0, "v_max": 9.0, "a_max": 5.0},
    ])
    target = jnp.array([2.0, 1.0])

    jax_val = float(control_at_point(target, players))
    ref_val = control_at_point_reference(np.asarray(target), players)

    assert jax_val == pytest.approx(ref_val, rel=1e-5)
