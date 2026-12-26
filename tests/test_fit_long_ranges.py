"""Exponential fits over ranges that are long compared with the decay length (#266)."""

from __future__ import annotations

from dataclasses import replace

import hist
import numpy as np
import pytest
from scipy.optimize import curve_fit

from root_explorer.analysis.fitting import FitConfig, fit_histogram_1d, model_bin_integrals


def _histogram(contents, high) -> hist.Hist:
    histogram = hist.Hist(hist.axis.Regular(len(contents), 0, high), storage=hist.storage.Weight())
    histogram.view().value = contents
    histogram.view().variance = np.abs(contents)
    return histogram


def _sample(high, *, rising=False, outlier=False) -> np.ndarray:
    values = np.random.default_rng(266).exponential(40, 20_000)
    if outlier:
        values = np.append(values, 0.999 * high)
    contents, _ = np.histogram(high - values if rising else values, 200, (0, high))
    return contents.astype(float)


def _independent_fit(contents, high, use_variances) -> tuple[float, float, float, float]:
    """Fit with the amplitude at the highest bin; return k, A at the centre, and errors."""
    edges = np.linspace(0, high, len(contents) + 1)
    used = contents > 0 if use_variances else np.ones(len(contents), dtype=bool)
    left, right = edges[:-1][used], edges[1:][used]
    peak = left[np.argmax(contents[used])]
    slope = 0.025 if peak > high / 2 else -0.025

    def integrals(_, amplitude, k):
        return amplitude * (np.exp(k * (right - peak)) - np.exp(k * (left - peak))) / k

    (amplitude, k), covariance = curve_fit(
        integrals,
        left,
        contents[used],
        p0=[contents.max() / (right[0] - left[0]), slope],
        sigma=np.sqrt(contents[used]) if use_variances else None,
        absolute_sigma=use_variances,
    )
    shift = (left[0] + right[-1]) / 2 - peak
    factor = np.exp(k * shift)
    gradient = np.array([factor, amplitude * factor * shift])
    errors = np.sqrt([covariance[1, 1], gradient @ covariance @ gradient])
    return k, amplitude * factor, *errors


@pytest.mark.parametrize("use_variances", [False, True])
@pytest.mark.parametrize("options", [{}, {"rising": True}, {"outlier": True}], ids=str)
@pytest.mark.parametrize("decay_lengths", [25, 100, 200])
def test_long_ranges_agree_with_an_independent_fit(decay_lengths, options, use_variances) -> None:
    high = 40 * decay_lengths
    contents = _sample(high, **options)
    result = fit_histogram_1d(
        _histogram(contents, high), FitConfig("Exponential", use_variances=use_variances)
    )
    assert result.success, result.message
    k, amplitude, k_error, amplitude_error = _independent_fit(contents, high, use_variances)
    assert abs(k) == pytest.approx(0.025, rel=0.05)
    assert result.parameters["k"] == pytest.approx(k, abs=0.02 * k_error)
    assert result.parameters["A"] == pytest.approx(amplitude, abs=0.02 * amplitude_error)
    assert result.uncertainties["k"] == pytest.approx(k_error, rel=0.02)
    assert result.uncertainties["A"] == pytest.approx(amplitude_error, rel=0.02)


def test_bounds_of_the_amplitude_apply_at_the_centre() -> None:
    histogram = _histogram(_sample(1000), 1000)
    free = fit_histogram_1d(histogram, FitConfig("Exponential"))
    best = free.parameters["A"]
    wide = fit_histogram_1d(
        histogram, FitConfig("Exponential", bounds={"A": (0.5 * best, 2 * best)})
    )
    assert wide.parameters == pytest.approx(free.parameters, rel=1e-7)
    for bounds in ((None, 0.5 * best), (2 * best, None)):
        limited = fit_histogram_1d(histogram, FitConfig("Exponential", bounds={"A": bounds}))
        assert limited.success, limited.message
        assert limited.parameters["A"] == pytest.approx(bounds[0] or bounds[1], rel=1e-3)
        assert limited.statistic > free.statistic


@pytest.mark.parametrize("high", [400, 1000, 4000])
@pytest.mark.parametrize(
    "entered",
    [
        {"A": 1.0, "k": -0.2},
        {"A": 100.0, "k": -0.2},
        {"A": 1.0, "k": 0.1},
        {"A": 1e-30, "k": -1.0},
        {"A": 1e4},
        {"k": 0.5},
    ],
    ids=str,
)
def test_poor_initial_values_do_not_change_the_result(high, entered) -> None:
    histogram = _histogram(_sample(high), high)
    free = fit_histogram_1d(histogram, FitConfig("Exponential"))
    result = fit_histogram_1d(histogram, FitConfig("Exponential", initial_values=entered))
    assert result.success, result.message
    assert result.parameters == pytest.approx(free.parameters, rel=1e-6)
    assert result.statistic == pytest.approx(free.statistic, rel=1e-9)


@pytest.mark.parametrize(
    ("high", "entries"), [(200, 5_000), (8000, 5_000), (8000, 10_000), (8000, 40_000)]
)
@pytest.mark.parametrize("rising", [False, True])
def test_a_spike_at_the_far_end_does_not_change_the_slope(high, entries, rising) -> None:
    # For example overflow values that were set to the upper limit.
    contents = _sample(high, rising=rising)
    contents[0 if rising else -1] += entries
    result = fit_histogram_1d(_histogram(contents, high), FitConfig("Exponential"))
    assert result.success, result.message
    # Over a short range, the curve is not negligible at the spike.
    expected = 0.025 if rising else -0.025
    assert result.parameters["k"] == pytest.approx(expected, rel=0.05 if high == 8000 else 0.1)


def test_outliers_do_not_replace_a_curve_that_fills_one_bin() -> None:
    contents = np.zeros(40)
    contents[[0, 1, 25, 33]] = 10_000, 12, 1, 1
    result = fit_histogram_1d(_histogram(contents, 4000), FitConfig("Exponential"))
    assert result.success, result.message
    assert result.parameters["k"] == pytest.approx(np.log(12 / 10_000) / 100, rel=1e-3)
    assert result.statistic == pytest.approx(2, rel=1e-3)


def test_a_spike_that_hides_the_other_entries_is_explained() -> None:
    contents = _sample(200)
    contents[-1] += 40_000
    result = fit_histogram_1d(_histogram(contents, 200), FitConfig("Exponential"))
    assert not result.success
    assert "Exclude a spike at the edge" in result.message


def test_a_few_outliers_are_not_preferred_to_the_highest_bin() -> None:
    contents = np.zeros(40)
    contents[[0, 28, 30, 31]] = 10_000, 1, 1, 2
    result = fit_histogram_1d(_histogram(contents, 4000), FitConfig("Exponential"))
    # A curve that describes the outliers would be reported as a rising exponential.
    assert not result.success
    assert "the best curve only describes one bin" in result.message


def test_a_separate_peak_is_not_preferred_to_a_steep_decay() -> None:
    centers = np.arange(40) + 0.5
    contents = np.round(80 * np.exp(-0.5 * ((centers - 24) / 1.5) ** 2))
    contents[:2] = 500, 20
    config = FitConfig("Exponential", use_variances=True)
    result = fit_histogram_1d(_histogram(contents, 40), config)
    assert result.success, result.message
    assert result.parameters["k"] < -2


def test_few_entries_do_not_give_a_curve_for_one_bin() -> None:
    # The first of 100 bins holds three of 20 entries, so a curve for this bin is best.
    values = np.random.default_rng(19).exponential(40, 20)
    values -= values.min()
    contents, _ = np.histogram(values, 100)
    histogram = _histogram(contents.astype(float), values.max())
    result = fit_histogram_1d(histogram, FitConfig("Exponential"))
    assert result.success, result.message
    assert result.parameters["k"] == pytest.approx(-0.0191, abs=0.001)


def test_a_curve_for_one_bin_without_a_known_slope_fails() -> None:
    values = np.random.default_rng(1).exponential(40, 20_000)
    contents = np.histogram(values, 100, (0, 240))[0].astype(float)
    contents[-1] += 20_000
    result = fit_histogram_1d(_histogram(contents, 240), FitConfig("Exponential"))
    assert not result.success
    assert "only describes one bin" in result.message


def test_a_note_explains_how_to_get_the_other_curve() -> None:
    contents = np.array([28.0] + [1.0] * 7)
    config = FitConfig("Exponential", use_variances=True)
    result = fit_histogram_1d(_histogram(contents, 8), config)
    assert result.success and abs(result.parameters["k"]) < 1
    assert "Another curve fits better" in result.message
    steep = replace(config, bounds={"k": (None, -1.0)})
    result = fit_histogram_1d(_histogram(contents, 8), steep)
    assert result.success and result.parameters["k"] == pytest.approx(-3.255, abs=0.01)
    assert "Another curve" not in result.message


@pytest.mark.parametrize("bounds", [(0.1, 0.5), (0.2, 0.25), (0.05, 0.15)])
def test_bounds_give_the_other_curve_without_variances(bounds) -> None:
    edges = np.linspace(0, 400, 11)
    contents = np.round(10_000 * -np.diff(np.exp(-edges / 40)))
    contents[-1] += 10_000
    result = fit_histogram_1d(_histogram(contents, 400), FitConfig("Exponential"))
    assert result.success and result.parameters["k"] < 0
    assert "Another curve fits better" in result.message
    config = FitConfig("Exponential", bounds={"k": bounds})
    result = fit_histogram_1d(_histogram(contents, 400), config)
    assert result.success, result.message
    assert result.parameters["k"] >= bounds[0]


def test_one_bound_of_the_slope_is_not_enough_for_a_curve_for_one_bin() -> None:
    values = np.random.default_rng(1).exponential(40, 20_000)
    contents = np.histogram(values, 40, (0, 400))[0].astype(float)
    contents[-1] += 8_000
    results = {
        bounds: fit_histogram_1d(
            _histogram(contents, 400), FitConfig("Exponential", bounds={"k": bounds})
        )
        for bounds in [(0.01, None), (0.1, 0.5)]
    }
    assert not results[0.01, None].success
    assert "set a lower and an upper bound of k" in results[0.01, None].message
    assert results[0.1, 0.5].success, results[0.1, 0.5].message


def test_a_spike_in_a_wide_last_bin_is_explained() -> None:
    edges = np.geomspace(0.1, 50, 101)
    contents = np.round(10_000 * -np.diff(np.exp(-edges / 5)))
    contents[-1] += 20_000
    histogram = hist.Hist(hist.axis.Variable(edges))
    histogram.view()[:] = contents
    result = fit_histogram_1d(histogram, FitConfig("Exponential"))
    assert not result.success
    assert "only describes one bin" in result.message


# With 0.9 and 1.1, the fit first moves past the bound and is repeated from there.
@pytest.mark.parametrize("factor", [0.01, 0.2, 0.9, 1.1, 5, 100])
def test_the_statistic_belongs_to_the_curve_at_a_bound_of_the_amplitude(factor) -> None:
    contents = np.histogram(np.random.default_rng(1).exponential(40, 20_000), 50, (0, 8000))[0]
    histogram = _histogram(contents.astype(float), 8000)
    free = fit_histogram_1d(histogram, FitConfig("Exponential")).parameters["A"]
    bound = (free * factor, None) if factor > 1 else (None, free * factor)
    result = fit_histogram_1d(histogram, FitConfig("Exponential", bounds={"A": bound}))
    assert result.success, result.message
    assert result.parameters["A"] == pytest.approx(free * factor, rel=1e-6)
    left = np.arange(50) * 160.0
    amplitude, k = result.parameters["A"], result.parameters["k"]
    model = amplitude / k * (np.exp(k * (left + 160 - 4000)) - np.exp(k * (left - 4000)))
    assert result.statistic == pytest.approx(np.sum((model - contents) ** 2), rel=1e-3, abs=1)


def test_a_flat_curve_with_one_wide_bin_is_accepted() -> None:
    histogram = hist.Hist(hist.axis.Variable([0, 1, 2, 3, 4, 5, 20]))
    histogram.view()[:] = [101, 97, 104, 99, 102, 1492]
    result = fit_histogram_1d(histogram, FitConfig("Exponential"))
    assert result.success, result.message
    assert result.parameters["k"] == pytest.approx(-0.00103, abs=0.0001)


def test_a_poor_fit_suggests_bounds_of_the_slope() -> None:
    contents = np.where(np.arange(20) % 2, 1000.0, 10.0)
    config = FitConfig("Exponential", use_variances=True)
    result = fit_histogram_1d(_histogram(contents, 20), config)
    assert "Bounds of k, another fit range" in result.message
    assert "initial values" not in result.message


@pytest.mark.parametrize(("bins", "high"), [(10, 1000), (100, 1e6)])
def test_entries_in_only_one_bin_do_not_determine_the_slope(bins, high) -> None:
    contents = np.zeros(bins)
    contents[[0, bins - 2]] = 20_000, 1
    result = fit_histogram_1d(_histogram(contents, high), FitConfig("Exponential"))
    assert not result.success
    assert "the best curve only describes one bin" in result.message


def test_an_active_bound_of_the_amplitude_holds_over_a_long_range() -> None:
    contents = _sample(4000)
    histogram = _histogram(contents, 4000)
    free = fit_histogram_1d(histogram, FitConfig("Exponential"))
    bound = 2 * free.parameters["A"]
    result = fit_histogram_1d(histogram, FitConfig("Exponential", bounds={"A": (bound, None)}))
    assert result.success, result.message
    assert result.parameters["A"] == pytest.approx(bound, rel=1e-6)
    # The best slope for this amplitude, found by trying all.
    edges = np.linspace(0, 4000, 201)
    best = min(
        np.sum(
            (model_bin_integrals("Exponential", edges, {"A": bound, "k": k}, x0=2000) - contents)
            ** 2
        )
        for k in np.linspace(-0.026, -0.023, 3001)
    )
    assert free.statistic < result.statistic <= best


@pytest.mark.parametrize("bounds", [(-0.01, None), (None, -0.1), (0.001, 0.1)], ids=str)
def test_bounds_of_the_slope_hold(bounds) -> None:
    histogram = _histogram(_sample(1000), 1000)
    result = fit_histogram_1d(histogram, FitConfig("Exponential", bounds={"k": bounds}))
    assert result.success, result.message
    active = [bound for bound in bounds if bound is not None]
    assert min(abs(result.parameters["k"] - bound) for bound in active) < 1e-6


def test_a_negative_amplitude_is_found_if_it_is_allowed() -> None:
    truth = {"A": -5.0, "k": -0.01}
    contents = model_bin_integrals("Exponential", np.linspace(0, 1000, 101), truth, x0=500)
    config = FitConfig("Exponential", bounds={"A": (-np.inf, None)})
    result = fit_histogram_1d(_histogram(contents, 1000), config)
    assert result.parameters == pytest.approx(truth, rel=1e-5)


def test_the_uncertainty_of_a_tiny_amplitude_is_not_rounded_to_zero() -> None:
    contents = np.histogram(np.random.default_rng(1).exponential(40, 20_000), 4800, (0, 48_000))[0]
    result = fit_histogram_1d(_histogram(contents, 48_000), FitConfig("Exponential"))
    assert result.parameters["k"] == pytest.approx(-0.025, rel=0.02)
    # The error of A is dominated by the error of k times the distance to the centre.
    relative = result.uncertainties["A"] / result.parameters["A"]
    assert relative == pytest.approx(24_000 * result.uncertainties["k"], rel=0.02)


def test_a_range_without_a_usable_value_at_the_centre_is_explained() -> None:
    contents = 1000 * np.exp(-np.arange(2000.0))
    result = fit_histogram_1d(_histogram(contents, 2000), FitConfig("Exponential"))
    assert not result.success
    assert "too long compared with the decay length" in result.message
