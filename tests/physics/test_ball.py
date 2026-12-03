"""Ball path (physics/ball.py): closed-form answers, and JAX = NumPy twin."""

import math

import numpy as np
import pytest

from football_tracking.physics.ball import (
    DRAG_PER_M as C,
    GRAVITY as G,
    ROLL_DECEL,
    ROLL_FROM,
    SKID_DECEL,
    STEP_S,
    ball_path,
    ball_path_reference,
    ball_paths,
)


def _distance(a, v0, v1):
    """Distance to slow from v0 to v1 under deceleration a + C v^2: ln((a + C v0^2)/(a + C v1^2)) / (2C)."""
    return math.log((a + C * v0 ** 2) / (a + C * v1 ** 2)) / (2 * C)


def test_a_ball_at_rest_stays_put():
    xy, z = ball_path([3.0, -2.0], 0.0, [0.0, 0.0], 0.0, 10)
    assert np.asarray(xy) == pytest.approx(np.tile([3.0, -2.0], (10, 1)))
    assert np.asarray(z) == pytest.approx(np.zeros(10))


def test_a_ground_pass_skids_then_rolls_and_stops_where_the_closed_form_says():
    """10 m/s along x. Skid (6 + C v^2) until 6 m/s: 4.52 m. Roll (1 + C v^2)
    from 6 m/s to rest: 14.22 m. Total 18.74 m, and the ball stays on the line.
    Within 10 cm (0.5%): the switch to rolling is checked once per 0.01 s
    step, so the ball can skid up to one step too long."""
    skid = _distance(SKID_DECEL, 10.0, ROLL_FROM * 10.0)
    roll = _distance(ROLL_DECEL, ROLL_FROM * 10.0, 0.0)
    assert skid == pytest.approx(4.52, abs=0.01)
    assert roll == pytest.approx(14.22, abs=0.01)
    xy, z = ball_path([0.0, 0.0], 0.0, [10.0, 0.0], 0.0, int(8 / STEP_S))  # 8 s: long stopped
    xy = np.asarray(xy)
    assert xy[-1, 0] == pytest.approx(skid + roll, abs=0.10)
    assert np.abs(xy[:, 1]).max() == pytest.approx(0.0)
    assert np.asarray(z).max() == 0.0


def test_a_ball_thrown_straight_up_lands_after_two_seconds():
    """vz = g: apex g/2 = 4.905 m at 1 s, back on the ground at 2 s, no horizontal motion."""
    xy, z = ball_path([0.0, 0.0], 0.0, [0.0, 0.0], G, 60)
    z = np.asarray(z)
    assert z[25] == pytest.approx(G / 2, abs=0.05)      # t = 1.0 s
    assert z[49] > 0 and z[51] == 0.0                   # lands between 1.96 and 2.04 s
    assert np.abs(np.asarray(xy)).max() == pytest.approx(0.0)


def test_in_the_air_only_drag_slows_the_ball():
    """20 m/s horizontally, 9.81 m/s up (airborne for 2 s). With drag alone,
    x(t) = ln(1 + C v0 t) / C: 17.35 m after 1 s."""
    xy, z = ball_path([0.0, 0.0], 0.0, [20.0, 0.0], G, 30)
    assert np.asarray(xy)[25, 0] == pytest.approx(math.log(1 + C * 20.0) / C, abs=0.05)
    assert np.asarray(z)[25] > 4


def test_a_lofted_ball_skids_from_the_speed_it_lands_with():
    """After landing the ball moves along the ground and decelerates at
    6 + C v^2: much faster than in the air."""
    xy, z = ball_path([0.0, 0.0], 0.0, [15.0, 0.0], 5.0, 50)  # lands at ~1.02 s
    xy, z = np.asarray(xy), np.asarray(z)
    speed = np.diff(xy[:, 0]) / STEP_S
    air = (speed[5] - speed[15]) / (10 * STEP_S)        # 0.2-0.6 s, in the air
    ground = (speed[30] - speed[35]) / (5 * STEP_S)     # 1.2-1.4 s, skidding
    assert air == pytest.approx(C * speed[10] ** 2, rel=0.1)
    assert ground == pytest.approx(SKID_DECEL + C * speed[32] ** 2, rel=0.1)
    assert z[30] == 0.0


def test_jax_matches_the_numpy_twin_for_many_balls():
    rng = np.random.default_rng(0)
    n = 6
    xy = rng.uniform(-40, 40, (n, 2))
    vxy = rng.uniform(-20, 20, (n, 2))
    z = np.array([0.0, 0.0, 0.0, 0.3, 0.1, 0.0])
    vz = np.array([0.0, 4.0, 9.0, 2.0, 0.0, 0.0])
    got_xy, got_z = ball_paths(xy, z, vxy, vz, 75)
    for i in range(n):
        ref_xy, ref_z = ball_path_reference(xy[i], z[i], vxy[i], vz[i], 75)
        assert np.asarray(got_xy[i]) == pytest.approx(ref_xy, abs=0.02)
        assert np.asarray(got_z[i]) == pytest.approx(ref_z, abs=0.02)
