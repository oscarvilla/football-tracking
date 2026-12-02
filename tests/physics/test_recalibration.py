"""Unit tests for the recalibration correction (copied from KineticPitch-JAX)."""

import pytest

from football_tracking.physics.recalibration import (
    RECALIBRATION_BIAS_RANGE,
    recalibrate_probability,
    recalibrate_probability_reference,
)


@pytest.mark.parametrize("p", [0.01, 0.3, 0.5, 0.7, 0.85, 0.99])
def test_zero_bias_is_the_identity_transform(p: float) -> None:
    assert float(recalibrate_probability(p, 0.0)) == pytest.approx(p, abs=1e-5)
    assert recalibrate_probability_reference(p, 0.0) == pytest.approx(p, abs=1e-9)


@pytest.mark.parametrize("bias", [-1.0, 0.0, 0.5, 1.5, 3.0])
@pytest.mark.parametrize("p", [1e-4, 0.001, 0.5, 0.999, 1.0 - 1e-4])
def test_output_is_always_finite_and_strictly_in_unit_interval(p: float, bias: float) -> None:
    # p kept a few orders of magnitude away from exactly 0/1 (rather than
    # e.g. 1e-6) so float32's sigmoid doesn't saturate to exactly 0.0/1.0 --
    # a floating-point precision limit of any sigmoid, not a defect of this
    # transform, which is strictly within (0,1) in real-valued arithmetic
    # for any finite input by construction.
    result = float(recalibrate_probability(p, bias))
    assert result == result  # not NaN
    assert 0.0 < result < 1.0


def test_monotonic_ordering_is_preserved_for_any_fixed_bias() -> None:
    p_a, p_b = 0.3, 0.71
    for bias in [-1.0, 0.0, 1.0, 2.5]:
        corrected_a = float(recalibrate_probability(p_a, bias))
        corrected_b = float(recalibrate_probability(p_b, bias))
        assert corrected_a < corrected_b


def test_positive_bias_increases_probability_monotonically_under_confidence_correction() -> None:
    p = 0.6
    values = [float(recalibrate_probability(p, b)) for b in [0.0, 0.5, 1.0, 2.0, 3.0]]
    assert values == sorted(values)
    assert values[0] == pytest.approx(p, abs=1e-5)
    assert all(v > p for v in values[1:])


def test_jax_and_reference_agree() -> None:
    for p in [0.02, 0.4, 0.6, 0.95, 0.999]:
        for bias in [-0.5, 0.0, 1.0, 2.5]:
            assert float(recalibrate_probability(p, bias)) == pytest.approx(
                recalibrate_probability_reference(p, bias), abs=1e-5
            )


def test_recalibration_bias_range_starts_at_zero_no_correction() -> None:
    lo, hi = RECALIBRATION_BIAS_RANGE
    assert lo == 0.0
    assert hi > lo
