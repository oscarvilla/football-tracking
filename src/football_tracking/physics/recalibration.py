"""Recalibrating a PASS-SUCCESS probability:  sigmoid(logit(p) + bias).

When pitch control at a pass's target is read as "probability that the pass
is completed", it is under-confident: real passes are completed more often
than it predicts. In the original pitch_control project, shifting every
probability by one global log-odds bias fixed most of this. Fitted on held-out
matches, the bias was 1.20-1.275, and 1.275 was adopted.

This is for pass probabilities only. Do NOT apply it to a space-control
surface. Space control is symmetric between the teams (A + B = 1), and adding
a bias would favour whichever team is labelled A. Using it here needs passes
synced to tracking (events are about 1 s off; see docs/PIPELINE.md).

The shift happens in log-odds space, so the result is monotonic in `p` and
stays strictly inside (0, 1) by construction, without clipping the output.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

RECALIBRATION_BIAS_RANGE = (0.0, 3.0)
"""Search range for the bias, in log-odds units. The raw model under-predicted
completion by 8-24 percentage points at completion rates of 0.85-0.98, which
is roughly 1.0-1.7 log-odds units; the range brackets that with headroom.
It starts at 0 because every measurement found under-confidence, never
over-confidence."""

PASS_RECALIBRATION_BIAS = 1.275
"""The bias adopted in the original project (global fit across held-out matches)."""

_EPS = 1e-7
"""Clamp p_raw away from exactly 0 and 1 before taking its logit (logit is
undefined there)."""


def recalibrate_probability(p_raw: float, bias: float) -> float:
    """`sigmoid(logit(p_raw) + bias)`. Monotonic in
    `p_raw` for any finite `bias` (shifting a monotone function's input by a
    constant cannot reorder it), and always strictly within `(0, 1)` (the
    sigmoid's own range) -- both guarantees hold by construction, not by
    clipping the output afterward."""
    p_clamped = jnp.clip(p_raw, _EPS, 1.0 - _EPS)
    logit = jnp.log(p_clamped / (1.0 - p_clamped))
    return jax.nn.sigmoid(logit + bias)


def recalibrate_probability_reference(p_raw: float, bias: float) -> float:
    """Plain Python twin of `recalibrate_probability`, used in tests."""
    p_clamped = min(max(p_raw, _EPS), 1.0 - _EPS)
    logit = math.log(p_clamped / (1.0 - p_clamped))
    return 1.0 / (1.0 + math.exp(-(logit + bias)))
