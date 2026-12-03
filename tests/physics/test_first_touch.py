"""First touch along a ball path (physics/first_touch.py): known answers."""

import math

import numpy as np
import pytest

from football_tracking.physics.ball import STEP_S, ball_path
from football_tracking.physics.defaults import DEFAULT_A_MAX, DEFAULT_TAU_REACT, DEFAULT_V_MAX
from football_tracking.physics.first_touch import (
    RATE,
    SIGMA_ARRIVAL_S,
    first_touch,
    first_touch_reference,
    first_touches,
)
from football_tracking.physics.types import PlayerBatch

HALF_L, HALF_W = 52.5, 34.0


def _players(rows):
    """rows: (x, y, team_id); everyone standing still, default kinematics."""
    n = len(rows)
    return PlayerBatch(pos=np.array([[x, y] for x, y, _ in rows], np.float32), vel=np.zeros((n, 2), np.float32),
                       v_max=np.full(n, DEFAULT_V_MAX, np.float32), a_max=np.full(n, DEFAULT_A_MAX, np.float32),
                       tau_react=np.full(n, DEFAULT_TAU_REACT, np.float32),
                       team_id=np.array([t for _, _, t in rows]), valid=np.ones(n, bool))


def _tti_standing(d):
    tau_a = DEFAULT_V_MAX / DEFAULT_A_MAX
    d_acc = 0.5 * DEFAULT_A_MAX * tau_a ** 2
    run = math.sqrt(2 * d / DEFAULT_A_MAX) if d <= d_acc else tau_a + (d - d_acc) / DEFAULT_V_MAX
    return DEFAULT_TAU_REACT + run


def _ground_pass(speed, n=100, start=(0.0, 0.0)):
    xy, z = ball_path(list(start), 0.0, [speed, 0.0], 0.0, n)
    return np.asarray(xy), np.asarray(z)


def test_a_ball_at_rest_is_taken_as_the_closed_form_says():
    """One player 10 m from a still ball: tti = 2.60 s. Over T = 3 s the chance
    that nobody has taken it is exp(-RATE * integral of the logistic), with the
    logistic's scale s = sigma * sqrt(3) / pi:
    exp(-RATE * s * [ln(1 + e^((T - tti)/s)) - ln(1 + e^(-tti/s))]) = 0.148.
    The model gives 0.159: it evaluates the curve at the START of every
    0.04 s step, which undershoots a rising curve by about half a step times
    its rise (0.02 s x 0.83 of the integral 0.44). Hence the 0.015 tolerance."""
    n = int(3.0 / STEP_S)
    path_xy, path_z = np.zeros((n, 2)), np.zeros(n)
    players = _players([(10.0, 0.0, 0)])
    p_player, p_none = first_touch(path_xy, path_z, 0.0, players, np.array([True]), HALF_L, HALF_W)
    tti, s = _tti_standing(10.0), SIGMA_ARRIVAL_S * math.sqrt(3) / math.pi
    integral = s * (math.log(1 + math.exp((3.0 - tti) / s)) - math.log(1 + math.exp(-tti / s)))
    assert tti == pytest.approx(2.60, abs=0.01)
    assert math.exp(-RATE * integral) == pytest.approx(0.148, abs=0.001)
    assert float(p_none) == pytest.approx(math.exp(-RATE * integral), abs=0.015)
    assert float(p_player[0]) == pytest.approx(1 - float(p_none), abs=1e-5)


def test_mirror_image_players_split_the_ball():
    """A ground pass along y = 0; a teammate and an opponent mirror each other
    across the line: each is first with the same probability."""
    xy, z = _ground_pass(12.0)
    players = _players([(15.0, 4.0, 0), (15.0, -4.0, 1)])
    p, p_none = first_touch(xy, z, 0.0, players, np.array([True, True]), HALF_L, HALF_W)
    assert float(p[0]) == pytest.approx(float(p[1]), abs=1e-5)
    assert float(p.sum() + p_none) == pytest.approx(1.0, abs=1e-5)


def test_the_pass_cone_a_defender_off_the_line_matters_more_far_from_the_passer():
    """A 19 m/s ground pass (the median launch speed of 20-30 m passes) to a
    teammate 30 m away, and one defender always 4 m off the line. Near the
    passer the ball is past him before he can move; further along he has time
    to step across: his chance grows with the distance from the passer, which
    is the pass cone (1%, 2%, 8%, 38%, 73% at 3, 6, 10, 15, 20 m)."""
    xy, z = _ground_pass(19.0, n=125)
    both = np.array([True, True])
    chance = [float(first_touch(xy, z, 0.0, _players([(30.0, 0.0, 0), (a, 4.0, 1)]), both, HALF_L, HALF_W)[0][1])
              for a in (3.0, 6.0, 10.0, 15.0, 20.0)]
    assert chance == sorted(chance)
    assert chance[0] < 0.05
    assert chance[-1] > 0.5


def test_the_passer_is_left_out_when_not_eligible():
    """A slow ball: the passer, standing at the start, could catch it up."""
    xy, z = _ground_pass(4.0)
    players = _players([(0.0, 0.0, 0), (20.0, 0.0, 0)])
    with_passer, _ = first_touch(xy, z, 0.0, players, np.array([True, True]), HALF_L, HALF_W)
    without, _ = first_touch(xy, z, 0.0, players, np.array([False, True]), HALF_L, HALF_W)
    assert float(with_passer[0]) > 0.1
    assert float(without[0]) == 0.0


def test_a_ball_over_the_touchline_with_nobody_near_is_nobodys():
    xy, z = ball_path([0.0, 30.0], 0.0, [0.0, 15.0], 0.0, 100)
    players = _players([(-40.0, -30.0, 0), (40.0, -30.0, 1)])
    _, p_none = first_touch(np.asarray(xy), np.asarray(z), 0.0, players, np.array([True, True]), HALF_L, HALF_W)
    assert float(p_none) > 0.99


def test_a_throw_in_from_beyond_the_touchline_is_in_play_once_it_comes_in():
    """Thrown from 0.4 m outside the touchline (y = 34.4) at 8 m/s towards a
    teammate 10 m inside: it was never in play before, so it is not out; he
    takes it. Thrown the other way, it never comes in: nobody's."""
    players = _players([(0.0, 24.0, 0), (-30.0, 0.0, 1)])
    both = np.array([True, True])
    xy, z = ball_path([0.0, 34.4], 0.0, [0.0, -8.0], 0.0, 100)
    p, p_none = first_touch(np.asarray(xy), np.asarray(z), 0.0, players, both, HALF_L, HALF_W)
    assert float(p[0]) > 0.95
    xy, z = ball_path([0.0, 34.4], 0.0, [0.0, 8.0], 0.0, 100)
    _, p_none = first_touch(np.asarray(xy), np.asarray(z), 0.0, players, both, HALF_L, HALF_W)
    assert float(p_none) == 1.0


def test_a_lofted_ball_flies_over_a_defender():
    """Same horizontal path of a 19 m/s pass to a teammate 30 m away; the
    defender stands under it, 12 m from the passer. On the ground he cuts it
    out often (38%); with the ball 5 m up until it nears the teammate, he
    can't (5%). If the ball came down next to him instead, he would still
    win it: that is physics, not a flaw."""
    xy, _ = _ground_pass(19.0, n=125)
    high = np.where((xy[:, 0] > 3) & (xy[:, 0] < 26), 5.0, 0.0)
    players = _players([(30.0, 0.0, 0), (12.0, 1.0, 1)])
    both = np.array([True, True])
    p_ground, _ = first_touch(xy, np.zeros(len(xy)), 0.0, players, both, HALF_L, HALF_W)
    p_lofted, _ = first_touch(xy, high, 0.0, players, both, HALF_L, HALF_W)
    assert float(p_ground[1]) > 0.3
    assert float(p_lofted[1]) < 0.25 * float(p_ground[1])


def test_jax_matches_the_numpy_twin_and_the_batch_matches_single_calls():
    rng = np.random.default_rng(1)
    paths, zs, batches, elig = [], [], [], []
    starts = [[-10.0, 5.0], [0.0, 34.4], [52.8, -20.0]]  # inside; beyond a touchline; beyond a goal line
    for k in range(3):
        xy, z = ball_path(starts[k], 0.0, rng.uniform(-15, 15, 2).tolist(), 3.0, 60)
        paths.append(np.asarray(xy))
        zs.append(np.asarray(z))
        rows = [(*rng.uniform(-40, 40, 2), int(i >= 3)) for i in range(6)]
        p = _players(rows)
        p = p._replace(vel=rng.uniform(-4, 4, (6, 2)).astype(np.float32))
        batches.append(p)
        elig.append(np.array([False] + [True] * 5))
    stacked = PlayerBatch(*[np.stack(f) for f in zip(*batches)])
    t0 = np.array([0.14, 0.14, 0.10])
    got_p, got_none = first_touches(np.stack(paths), np.stack(zs), t0, stacked, np.stack(elig),
                                    HALF_L, HALF_W, SIGMA_ARRIVAL_S, RATE, 2.5)
    for k in range(3):
        ref_p, ref_none = first_touch_reference(paths[k], zs[k], t0[k], batches[k], elig[k], HALF_L, HALF_W)
        assert np.asarray(got_p[k]) == pytest.approx(ref_p, abs=1e-4)
        assert float(got_none[k]) == pytest.approx(ref_none, abs=1e-4)
