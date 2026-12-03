"""Physics-informed pitch control, in JAX (used by stage 4, metrics).

Provenance: copied from the owner's KineticPitch-JAX project
(~/Documents/pitch_control, commit dc06e0b). The code is unchanged; only the
imports and docstrings were adapted so this repo stands on its own. Its tests
are in tests/physics/. Exceptions: ball.py and first_touch.py were written
for this repo.

Reading order:
    types.py          PlayerBatch, PitchGrid... (struct-of-arrays)
    grid.py           the points where control is evaluated (1 m spacing)
    kinematics.py     time for one player to reach one point
    pitch_control.py  times -> each team's probability of control
    gradients.py      jax.grad of control: where it changes fastest
    recalibration.py  pass-success correction (NOT for space control)
    defaults.py       the player kinematics used when we have no per-player fit
    ball.py           where an untouched ball goes (drag, skid, roll, gravity)
    first_touch.py    who reaches a moving ball first along its path

Why JAX? Each function is written for ONE player and ONE point. `jax.vmap`
lifts it to all players x all grid points, and `jax.jit` compiles the result.
That keeps the physics readable and makes it fast: the original project
measured about 440 full surfaces per second on a laptop CPU, against 121 for a
hand-vectorised NumPy version. `jax.grad` differentiates the same function
exactly, which gives the pressure gradient for free.
"""
