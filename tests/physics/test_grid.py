"""Unit test for the fixed pitch grid (copied from KineticPitch-JAX)."""

import numpy as np

from football_tracking.physics.grid import (
    N_CELLS,
    PITCH_X_MAX,
    PITCH_X_MIN,
    PITCH_Y_MAX,
    PITCH_Y_MIN,
    build_pitch_grid,
)


def test_grid_has_exactly_7314_cells() -> None:
    grid = build_pitch_grid()

    assert grid.coords.shape == (7314, 2)
    assert N_CELLS == 7314


def test_grid_covers_documented_bounds_at_1m_spacing() -> None:
    grid = build_pitch_grid()
    xs = np.asarray(grid.coords[:, 0])
    ys = np.asarray(grid.coords[:, 1])

    assert xs.min() == PITCH_X_MIN
    assert xs.max() == PITCH_X_MAX
    assert ys.min() == PITCH_Y_MIN
    assert ys.max() == PITCH_Y_MAX

    unique_xs = np.unique(xs)
    unique_ys = np.unique(ys)
    assert len(unique_xs) == 106
    assert len(unique_ys) == 69
    assert np.allclose(np.diff(unique_xs), 1.0)
    assert np.allclose(np.diff(unique_ys), 1.0)


def test_build_pitch_grid_is_deterministic() -> None:
    a = build_pitch_grid()
    b = build_pitch_grid()

    assert np.array_equal(a.coords, b.coords)
