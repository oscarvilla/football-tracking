"""Unit tests: the pitch grid built from a match's own dimensions (copied from KineticPitch-JAX).

`build_pitch_grid(105, 68)` must reproduce the default 105 x 68 m grid exactly
(element-wise, not within a tolerance), and so must a control surface computed
on it.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from football_tracking.physics.grid import GRID_SPACING_M, N_CELLS, PITCH_GRID, build_pitch_grid
from football_tracking.physics.pitch_control import control_surface
from football_tracking.physics.types import PlayerBatch
from football_tracking.physics.defaults import DEFAULT_A_MAX, DEFAULT_TAU_REACT, DEFAULT_V_MAX


def _pre_010_engine_grid() -> np.ndarray:
    """The grid exactly as `build_pitch_grid()` built it with no arguments."""
    xs = jnp.linspace(-52.5, 52.5, 106)
    ys = jnp.linspace(-34.0, 34.0, 69)
    xx, yy = jnp.meshgrid(xs, ys, indexing="xy")
    return np.asarray(jnp.stack([xx.ravel(), yy.ravel()], axis=-1))


def _players(seed: int = 3) -> PlayerBatch:
    rng = np.random.default_rng(seed)
    n = 22
    ones = jnp.ones(n, dtype=jnp.float32)
    return PlayerBatch(
        pos=jnp.asarray(rng.uniform([-50, -32], [50, 32], (n, 2)).astype(np.float32)),
        vel=jnp.asarray(rng.normal(0, 2, (n, 2)).astype(np.float32)),
        v_max=ones * DEFAULT_V_MAX,
        a_max=ones * DEFAULT_A_MAX,
        tau_react=ones * DEFAULT_TAU_REACT,
        team_id=jnp.asarray(np.repeat([0, 1], 11)),
        valid=jnp.ones(n, dtype=bool),
    )


def test_engine_dimensions_reproduce_pre_existing_grid_exactly() -> None:
    grid = build_pitch_grid(105.0, 68.0, 1.0)

    assert grid.coords.shape == (N_CELLS, 2) == (7314, 2)
    assert np.array_equal(np.asarray(grid.coords), _pre_010_engine_grid())
    assert np.array_equal(np.asarray(PITCH_GRID.coords), _pre_010_engine_grid())
    assert np.array_equal(np.asarray(build_pitch_grid().coords), _pre_010_engine_grid())


def test_surface_on_generalised_engine_grid_is_identical() -> None:
    players = _players()
    before = control_surface(PITCH_GRID, players)
    after = control_surface(build_pitch_grid(105.0, 68.0, GRID_SPACING_M), players)

    assert np.array_equal(np.asarray(before.team_a_control), np.asarray(after.team_a_control))
    assert np.array_equal(np.asarray(before.team_b_control), np.asarray(after.team_b_control))


@pytest.mark.parametrize(("length", "n_x"), [(104.0, 105), (106.0, 107)])
def test_non_engine_pitch_lengths(length: float, n_x: int) -> None:
    grid = build_pitch_grid(length, 68.0, 1.0)
    xs, ys = np.unique(np.asarray(grid.coords)[:, 0]), np.unique(np.asarray(grid.coords)[:, 1])

    assert grid.coords.shape == (n_x * 69, 2)
    assert (xs.min(), xs.max()) == (-length / 2, length / 2)
    assert (ys.min(), ys.max()) == (-34.0, 34.0)
    assert np.allclose(np.diff(xs), 1.0) and np.allclose(np.diff(ys), 1.0)


def test_spacing_must_divide_the_pitch() -> None:
    with pytest.raises(ValueError):
        build_pitch_grid(105.0, 68.0, 0.7)
