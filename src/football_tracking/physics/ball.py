"""Ball path: where the ball goes if nobody touches it.

Written for this repo (not part of the KineticPitch-JAX copy). The law and
its numbers were measured on the tracking of the 7 IDSSE matches
(analysis/ball_flight.py) and chosen because they best predict the tracked
ball (analysis/ball_path_laws.py: median error 0.2 m after 0.5 s, 0.7-0.9 m
after 1 s, against 2.5-3 m for a ball at constant velocity).

The ball's horizontal speed v falls because of:

1. Air drag, always: DRAG_PER_M * v^2. Measured on lofted balls, whose only
   horizontal force is the air. 0.016 /m means a drag coefficient of ~0.3,
   the textbook value for a football.
2. The grass, only while the ball is on the ground. A firmly struck ball
   first SKIDS (SKID_DECEL, 6 m/s^2) and then ROLLS (ROLL_DECEL, 1 m/s^2).
   It starts rolling when its speed falls to ROLL_FROM (60%) of the speed it
   had when it began moving along the ground: for a hollow sphere struck
   without spin, friction turns 40% of the sliding speed into spin.

Integration: steps of 0.01 s; each moves the ball by the mean of its speed at
the start and end of the step (trapezoid rule), which is exact for constant
deceleration. Height: a ball in the air falls under GRAVITY. When it comes down it stays
on the ground and rolls (no bounce: the error this leaves is in the docs).

`ball_path` takes one ball's state and returns its positions at regular
times; `jax.vmap` lifts it to many passes. `ball_path_reference` is a plain
NumPy twin, used only in tests.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

GRAVITY = 9.81
"""m/s^2."""
DRAG_PER_M = 0.016
"""Air drag: deceleration = DRAG_PER_M * v^2 (1/m)."""
SKID_DECEL = 6.0
"""The grass while the ball skids (m/s^2)."""
ROLL_DECEL = 1.0
"""The grass once the ball rolls (m/s^2)."""
ROLL_FROM = 0.6
"""The ball rolls from this fraction of its speed when it started along the ground."""
STEP_S = 0.04
"""Output spacing: one tracking frame at 25 fps."""
SUBSTEPS = 4
"""Integration steps per output step (0.01 s each)."""
_ON_GROUND_Z = 0.05
_STILL = 1e-9


def _advance(state, dt):
    """One integration step of `dt` seconds. state = (xy, z, vxy, vz, on_ground, v_ground_start, rolling)."""
    xy, z, vxy, vz, on_ground, v_start, rolling = state
    v = jnp.sqrt(jnp.sum(vxy ** 2) + _STILL)
    rolling = rolling | (on_ground & (v <= ROLL_FROM * v_start))
    grass = jnp.where(on_ground, jnp.where(rolling, ROLL_DECEL, SKID_DECEL), 0.0)
    dv = jnp.minimum((DRAG_PER_M * v ** 2 + grass) * dt, v)
    new_vxy = vxy * (1.0 - dv / v)
    xy = xy + (vxy + new_vxy) / 2 * dt  # trapezoid: mean speed over the step
    vxy = new_vxy
    new_vz = jnp.where(on_ground, 0.0, vz - GRAVITY * dt)
    z = jnp.where(on_ground, 0.0, z + (vz + new_vz) / 2 * dt)
    vz = new_vz
    landed = (~on_ground) & (z <= 0.0)
    v_after = jnp.sqrt(jnp.sum(vxy ** 2) + _STILL)
    v_start = jnp.where(landed, v_after, v_start)
    z = jnp.where(landed, 0.0, z)
    vz = jnp.where(landed, 0.0, vz)
    return (xy, z, vxy, vz, on_ground | landed, v_start, rolling)


def _initial_state(xy, z, vxy, vz):
    xy, vxy = jnp.asarray(xy, dtype=jnp.float32), jnp.asarray(vxy, dtype=jnp.float32)
    z, vz = jnp.asarray(z, dtype=jnp.float32), jnp.asarray(vz, dtype=jnp.float32)
    on_ground = (z <= _ON_GROUND_Z) & (vz <= 0.0)
    v0 = jnp.sqrt(jnp.sum(vxy ** 2) + _STILL)
    return (xy, jnp.where(on_ground, 0.0, z), vxy, jnp.where(on_ground, 0.0, vz), on_ground,
            jnp.where(on_ground, v0, jnp.inf), jnp.asarray(False))


def ball_path(xy, z, vxy, vz, n_steps: int):
    """Positions of one untouched ball at t = 0, STEP_S, ..., (n_steps-1)*STEP_S.

    xy, vxy: (2,) position (m) and horizontal velocity (m/s); z, vz: height (m)
    and vertical velocity (m/s), all at t = 0. Returns (xy (n_steps, 2),
    z (n_steps,)). A ball that starts at z <= 5 cm and is not rising is on
    the ground.
    """
    dt = STEP_S / SUBSTEPS

    def frame(state, _):
        out = (state[0], state[1])
        state = jax.lax.fori_loop(0, SUBSTEPS, lambda _, s: _advance(s, dt), state)
        return state, out

    _, (path_xy, path_z) = jax.lax.scan(frame, _initial_state(xy, z, vxy, vz), None, length=n_steps)
    return path_xy, path_z


ball_paths = jax.jit(jax.vmap(ball_path, in_axes=(0, 0, 0, 0, None)), static_argnums=4)
"""`ball_path` for many balls at once: inputs with a leading axis, same n_steps."""


def ball_path_reference(xy, z, vxy, vz, n_steps: int):
    """Plain NumPy/Python twin of `ball_path`, used in tests."""
    xy, vxy = np.asarray(xy, float).copy(), np.asarray(vxy, float).copy()
    z, vz = float(z), float(vz)
    on_ground = z <= _ON_GROUND_Z and vz <= 0.0
    if on_ground:
        z, vz = 0.0, 0.0
    v_start = float(np.hypot(*vxy)) if on_ground else np.inf
    rolling = False
    dt = STEP_S / SUBSTEPS
    out_xy, out_z = np.zeros((n_steps, 2)), np.zeros(n_steps)
    for i in range(n_steps):
        out_xy[i], out_z[i] = xy, z
        for _ in range(SUBSTEPS):
            v = float(np.sqrt(np.sum(vxy ** 2) + _STILL))
            rolling = rolling or (on_ground and v <= ROLL_FROM * v_start)
            grass = (ROLL_DECEL if rolling else SKID_DECEL) if on_ground else 0.0
            dv = min((DRAG_PER_M * v ** 2 + grass) * dt, v)
            new_vxy = vxy * (1.0 - dv / v)
            xy = xy + (vxy + new_vxy) / 2 * dt
            vxy = new_vxy
            if not on_ground:
                z += (vz + vz - GRAVITY * dt) / 2 * dt
                vz -= GRAVITY * dt
                if z <= 0.0:
                    z, vz, on_ground = 0.0, 0.0, True
                    v_start = float(np.sqrt(np.sum(vxy ** 2) + _STILL))
    return out_xy, out_z
