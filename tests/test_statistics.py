from __future__ import annotations

import numpy as np
import pytest

from root_explorer.analysis.arrays import ArrayShapeMismatchError
from root_explorer.analysis.statistics import (
    calculate_quantile_result,
    calculate_threshold_result,
    describe_weighted_array,
    sum_of_weights_is_positive,
)


def test_unweighted_threshold_uses_complementary_boundary_convention() -> None:
    result = calculate_threshold_result(np.array([1.0, 2.0, 3.0]), 2.0)

    assert result.total_count == 3
    assert result.below_count == 2
    assert result.above_count == 1
    assert result.below_fraction == pytest.approx(2.0 / 3.0)
    assert result.above_fraction == pytest.approx(1.0 / 3.0)
    assert not result.weighted


def test_weighted_threshold_uses_weight_sums_for_both_fractions() -> None:
    result = calculate_threshold_result(
        np.array([1.0, 2.0, 3.0]),
        2.0,
        np.array([1.0, 2.0, 3.0]),
    )

    assert result.total_weight == pytest.approx(6.0)
    assert result.below_weight == pytest.approx(3.0)
    assert result.above_weight == pytest.approx(3.0)
    assert result.below_fraction == pytest.approx(0.5)
    assert result.above_fraction == pytest.approx(0.5)


def test_signed_weighted_fractions_are_not_clipped() -> None:
    result = calculate_threshold_result(
        np.array([1.0, 2.0, 3.0]),
        2.0,
        np.array([2.0, -3.0, 2.0]),
    )

    assert result.has_negative_weights
    assert result.total_weight == pytest.approx(1.0)
    assert result.below_fraction == pytest.approx(-1.0)
    assert result.above_fraction == pytest.approx(2.0)


def test_empty_sample_and_zero_total_weight_have_no_fraction() -> None:
    empty = calculate_threshold_result(np.array([]), 0.0)
    assert empty.total_count == 0
    assert empty.below_fraction is None
    assert empty.above_fraction is None

    zero_weight = calculate_threshold_result(
        np.array([1.0, 2.0]),
        1.0,
        np.array([1.0, -1.0]),
    )
    assert zero_weight.total_weight == pytest.approx(0.0)
    assert zero_weight.below_fraction is None
    assert zero_weight.above_fraction is None


def test_threshold_calculator_rejects_misaligned_or_nonfinite_inputs() -> None:
    with pytest.raises(ArrayShapeMismatchError, match="No values were truncated"):
        calculate_threshold_result(np.array([1.0, 2.0]), 1.0, np.array([1.0]))

    with pytest.raises(ValueError, match="finite"):
        calculate_threshold_result(np.array([1.0, np.nan]), 1.0)

    with pytest.raises(ValueError, match="Threshold must be finite"):
        calculate_threshold_result(np.array([1.0]), np.nan)


def test_quantiles_support_unweighted_and_nonnegative_weighted_samples() -> None:
    unweighted = calculate_quantile_result(np.array([1.0, 2.0, 3.0, 4.0]), 50.0)
    assert unweighted.value == pytest.approx(2.5)
    assert not unweighted.weighted

    weighted = calculate_quantile_result(np.array([1.0, 2.0, 3.0]), 50.0, np.array([1.0, 1.0, 8.0]))
    assert weighted.value == pytest.approx(3.0)
    assert weighted.weighted


def test_signed_weighted_quantile_is_explicitly_unavailable() -> None:
    result = calculate_quantile_result(np.array([1.0, 2.0, 3.0]), 50.0, np.array([1.0, -0.5, 1.0]))
    assert result.value is None
    assert result.has_negative_weights


def test_weighted_summary_matches_direct_calculation() -> None:
    values = np.array([1.0, 2.0, 3.0, 4.0])
    weights = np.array([1.0, 1.0, 2.0, 0.5])
    summary = describe_weighted_array(values, weights)
    mean = np.average(values, weights=weights)
    assert summary["sum of weights"] == pytest.approx(4.5)
    assert summary["N_eff"] == pytest.approx(4.5**2 / np.sum(weights**2))
    assert summary["weighted mean"] == pytest.approx(mean)
    assert summary["weighted std"] == pytest.approx(
        np.sqrt(np.average((values - mean) ** 2, weights=weights))
    )
    assert "weighted median" not in summary


def test_uniform_weights_reproduce_unweighted_statistics() -> None:
    values = np.array([3.0, 1.0, 4.0, 1.0, 5.0])
    summary = describe_weighted_array(values, np.full(len(values), 2.5))
    assert summary["weighted mean"] == pytest.approx(np.mean(values))
    assert summary["weighted std"] == pytest.approx(np.std(values))
    assert summary["N_eff"] == pytest.approx(len(values))


@pytest.mark.parametrize("offset", [0.0, float(2**52), -float(2**52)])
@pytest.mark.parametrize("weights", [[1.0, 1.0], [1.0, 3.0]])
def test_weighted_standard_deviation_is_translation_invariant(offset, weights) -> None:
    values = np.array([offset, offset + 1.0])
    weights = np.array(weights)
    original = values.copy()
    expected = describe_weighted_array(np.array([0.0, 1.0]), weights)

    summary = describe_weighted_array(values, weights)

    assert summary["weighted std"] == pytest.approx(expected["weighted std"])
    assert summary["weighted mean"] == pytest.approx(np.average(values, weights=weights))
    assert summary["sum of weights"] == expected["sum of weights"]
    assert summary["N_eff"] == expected["N_eff"]
    np.testing.assert_array_equal(values, original)


def test_weighted_standard_deviation_keeps_signed_weights() -> None:
    weights = np.array([2.0, -1.0, 2.0])
    values = float(2**52) + np.array([0.0, 1.0, 3.0])
    assert describe_weighted_array(values, weights)["weighted std"] == pytest.approx(
        np.sqrt(26.0 / 9.0)
    )


def test_zero_weight_extreme_value_does_not_change_weighted_standard_deviation() -> None:
    offset = float(2**52)
    values = np.array([-1e308, offset, offset + 1.0])
    weights = np.array([0.0, 1.0, 1.0])
    with np.errstate(over="raise", invalid="raise"):
        summary = describe_weighted_array(values, weights)
    assert summary["weighted std"] == pytest.approx(0.5)
    assert (
        summary["weighted mean"]
        == describe_weighted_array(values[1:], weights[1:])["weighted mean"]
    )


def test_tiny_weight_distant_value_does_not_erase_weighted_spread() -> None:
    values = np.array([1e16, 0.0, 1.0])
    weights = np.array([1e-40, 1.0, 1.0])
    mean = np.average(values, weights=weights)
    expected = np.sqrt(np.average((values - mean) ** 2, weights=weights))
    summary = describe_weighted_array(values, weights)
    assert summary["weighted std"] == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("tiny_weight", [1e-100, -1e-100, 1e-33, -1e-33])
@pytest.mark.parametrize("reverse", [False, True])
def test_mixed_sign_distant_value_does_not_erase_weighted_spread(tiny_weight, reverse) -> None:
    offset = float(2**52)
    values = np.array([-offset, offset, offset + 1.0])
    weights = np.array([tiny_weight, 1.0, 1.0])
    offsets = np.array([-2 * offset, 0.0, 1.0])
    mean = np.average(offsets, weights=weights)
    expected = np.sqrt(np.average((offsets - mean) ** 2, weights=weights))
    if reverse:
        values = values[::-1]
        weights = weights[::-1]

    with np.errstate(over="raise", invalid="raise"):
        summary = describe_weighted_array(values, weights)
    assert summary["weighted std"] == pytest.approx(expected, rel=1e-12)


def test_weighted_standard_deviation_preserves_undefined_missing_values() -> None:
    summary = describe_weighted_array(np.array([np.nan, 1.0]), np.ones(2))
    assert np.isnan(summary["weighted mean"])
    assert np.isnan(summary["weighted std"])


def test_weighted_standard_deviation_mixed_sign_extremes() -> None:
    values = np.array([-1e308, 1e308])
    with np.errstate(over="ignore", invalid="raise"):
        assert np.isinf(describe_weighted_array(values, np.ones(2))["weighted std"])


def test_negative_weights_with_positive_sum_keep_weighted_mean() -> None:
    summary = describe_weighted_array(np.array([1.0, 2.0, 3.0]), np.array([1.0, -0.5, 1.0]))
    assert summary["sum of weights"] == pytest.approx(1.5)
    assert summary["weighted mean"] == pytest.approx((1.0 - 1.0 + 3.0) / 1.5)


@pytest.mark.parametrize(
    ("values", "weights", "undefined"),
    [
        ([1.0, 2.0], [-1.0, 0.5], ("weighted mean", "weighted std")),  # sum of weights < 0
        ([1.0, 2.0], [1.0, -1.0], ("weighted mean", "weighted std")),  # sum of weights = 0
        ([0.0, 10.0], [2.0, -1.0], ("weighted std",)),  # negative weighted variance
    ],
)
def test_undefined_weighted_quantities_are_nan(values, weights, undefined) -> None:
    summary = describe_weighted_array(np.array(values), np.array(weights))
    for key in undefined:
        assert np.isnan(summary[key])
    assert np.isfinite(summary["sum of weights"])


def test_empty_weighted_summary() -> None:
    summary = describe_weighted_array(np.array([]), np.array([]))
    assert summary["sum of weights"] == 0.0
    assert all(np.isnan(summary[key]) for key in ("N_eff", "weighted mean", "weighted std"))


def test_weighted_summary_rejects_misaligned_inputs() -> None:
    with pytest.raises(ArrayShapeMismatchError):
        describe_weighted_array(np.array([1.0, 2.0]), np.array([1.0]))


@pytest.mark.parametrize("scale", [1e154, 1e200, 1e-200, 1e-300])
@pytest.mark.parametrize("weights", [[1.0, 1.0], [2.0, 1.0], [2.0, -1.0], [1.0, -1.0]])
def test_weighted_summary_is_invariant_under_extreme_weight_scaling(scale, weights) -> None:
    values = np.array([1.0, 2.0])
    weights = np.array(weights)
    expected = describe_weighted_array(values, weights)
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        actual = describe_weighted_array(values, weights * scale)
    for key in ("N_eff", "weighted mean", "weighted std"):
        assert actual[key] == pytest.approx(expected[key], nan_ok=True)
    assert actual["sum of weights"] / scale == pytest.approx(expected["sum of weights"])


@pytest.mark.parametrize("percentile", [0, 50, 100])
def test_zero_weight_observations_do_not_set_quantile_endpoints(percentile):
    result = calculate_quantile_result(
        np.array([-10.0, 5.0, 100.0]), percentile, np.array([0.0, 1.0, 0.0])
    )
    assert result.value == 5.0


@pytest.mark.parametrize("scale", [1e-308, 1.0, 1e308])
@pytest.mark.parametrize(("percentile", "expected"), [(0, 0.0), (50, 10.0), (100, 20.0)])
def test_weighted_quantiles_are_invariant_to_weight_scale(scale, percentile, expected):
    result = calculate_quantile_result(np.array([0.0, 10.0, 20.0]), percentile, np.full(3, scale))
    assert result.value == expected


@pytest.mark.parametrize("scale", [1e-308, 1.0, 1e308])
def test_threshold_fractions_are_invariant_to_weight_scale(scale):
    result = calculate_threshold_result(np.array([0.0, 1.0]), 0.5, np.full(2, scale))
    assert result.below_fraction == pytest.approx(0.5)
    assert result.above_fraction == pytest.approx(0.5)


# --- Cancelling signed weights (#193) -------------------------------------------------

CANCELLING = np.array([1.0, -1.0, 1.0, -1.0, 0.1, 0.2, -0.3])  # sums to 5.55e-17


def test_cancelling_signed_weights_make_mean_and_std_unavailable() -> None:
    summary = describe_weighted_array(np.arange(7.0), CANCELLING)
    assert abs(summary["sum of weights"]) < 1e-15  # rounding noise, not a real total
    assert np.isnan(summary["weighted mean"])
    assert np.isnan(summary["weighted std"])
    assert not sum_of_weights_is_positive(CANCELLING)


@pytest.mark.parametrize("scale", [1e-300, 1e-6, 1.0, 1e6, 1e300])
def test_cancellation_check_does_not_depend_on_the_weight_scale(scale) -> None:
    assert not sum_of_weights_is_positive(CANCELLING * scale)
    assert np.isnan(describe_weighted_array(np.arange(7.0), CANCELLING * scale)["weighted mean"])
    assert sum_of_weights_is_positive(np.array([1.0, -0.5, 1.0]) * scale)


def test_small_but_genuine_net_weight_keeps_the_mean() -> None:
    # 1e-10 is far above the rounding error of about 4e-15 for these two weights.
    weights = np.array([1.0, -(1.0 - 1e-10)])
    assert sum_of_weights_is_positive(weights)
    summary = describe_weighted_array(np.array([0.0, 0.0]), weights)
    assert summary["weighted mean"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("weights", "positive"),
    [
        (np.array([]), False),
        (np.array([0.0, 0.0]), False),
        (np.array([-1.0, -2.0]), False),
        (np.array([2.0, np.nan, np.inf]), True),  # non-finite weights are ignored
        (np.array([np.nan]), False),
    ],
)
def test_sum_of_weights_is_positive_edge_cases(weights, positive) -> None:
    assert sum_of_weights_is_positive(weights) is positive


def test_summary_note_explains_cancelling_weights() -> None:
    from root_explorer.app.plotting import _weighted_summary_notes

    notes = _weighted_summary_notes("genWeight", CANCELLING)
    assert any("positive and negative weights cancel" in note for note in notes)
    assert not any(
        "unavailable" in note
        for note in _weighted_summary_notes("genWeight", np.array([1.0, -0.5, 1.0]))
    )


# --- Documented quantile conventions (#170) -------------------------------------------


def test_documented_median_examples() -> None:
    # The user guide: the median of [0, 10] is 5 unweighted, but 0 with equal weights,
    # because the weighted quantile takes the first value whose cumulative weight
    # reaches the target (no interpolation).
    values = np.array([0.0, 10.0])
    assert calculate_quantile_result(values, 50.0).value == 5.0
    assert calculate_quantile_result(values, 50.0, np.array([1.0, 1.0])).value == 0.0
    assert calculate_quantile_result(values, 50.0, np.array([3.0, 3.0])).value == 0.0


@pytest.mark.parametrize(
    ("percentile", "expected"),
    [(0.0, 1.0), (25.0, 1.0), (25.1, 2.0), (50.0, 2.0), (75.0, 3.0), (75.1, 4.0), (100.0, 4.0)],
)
def test_weighted_quantile_ties_take_the_lower_value(percentile, expected) -> None:
    # Cumulative weights 0.25, 0.5, 0.75, 1.0: a target exactly on a step belongs to
    # the lower value.
    values = np.array([4.0, 2.0, 1.0, 3.0])
    weights = np.full(4, 2.0)
    assert calculate_quantile_result(values, percentile, weights).value == expected


def test_the_last_weighted_quantile_is_the_largest_value_with_any_weight() -> None:
    # The second weight is smaller than the rounding tolerance.
    result = calculate_quantile_result(np.array([1.0, 2.0]), 100.0, np.array([1.0, 1e-17]))
    assert result.value == 2.0


@pytest.mark.parametrize("scale", [1.0, 10.0, 1e-7])
def test_weighted_quantile_reaches_exact_ties(scale) -> None:
    result = calculate_quantile_result(
        np.array([0.0, 1.0, 2.0]), 50.0, scale * np.array([0.1, 0.7, 0.8])
    )
    assert result.value == 1.0


def test_weighted_quantiles_match_exact_arithmetic() -> None:
    rng = np.random.default_rng(198)
    for _ in range(2000):
        tenths = rng.integers(1, 12, size=rng.integers(2, 40))
        percentile = int(rng.integers(0, 101))
        exact = 100 * np.cumsum(tenths) >= percentile * tenths.sum()
        result = calculate_quantile_result(np.arange(len(tenths)), float(percentile), tenths / 10)
        assert result.value == np.argmax(exact)


def test_small_weights_are_not_taken_for_rounding() -> None:
    weights = np.array([0.5, 1e-13, 0.5])
    assert calculate_quantile_result(np.arange(3), 50.0, weights).value == 1.0


@pytest.mark.parametrize("sum_type", [np.longdouble, np.float64])
def test_weighted_quantile_reaches_ties_in_large_samples(monkeypatch, sum_type) -> None:
    # Extended precision does not exist on every platform, for example on Windows.
    monkeypatch.setattr(np, "longdouble", sum_type)
    rng = np.random.default_rng(263)
    for _ in range(20):
        half = rng.choice(rng.integers(1, 12, 3), 5000) / 10
        values = np.repeat([0.0, 1.0], len(half))
        assert calculate_quantile_result(values, 50.0, np.tile(half, 2)).value == 0.0
