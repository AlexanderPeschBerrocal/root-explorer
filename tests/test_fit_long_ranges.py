"""Exponential fits over ranges that are long compared with the decay length (#266)."""

from __future__ import annotations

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
    assert wide.parameters == pytest.approx(free.parameters, rel=1e-9)
    for bounds in ((None, 0.5 * best), (2 * best, None)):
        limited = fit_histogram_1d(histogram, FitConfig("Exponential", bounds={"A": bounds}))
        assert limited.success, limited.message
        assert limited.parameters["A"] == pytest.approx(bounds[0] or bounds[1], rel=1e-3)
        assert limited.statistic > free.statistic


@pytest.mark.parametrize("entered", [("A",), ("k",), ("A", "k")], ids=str)
def test_entered_initial_values_lead_to_the_same_fit(entered) -> None:
    histogram = _histogram(_sample(4000), 4000)
    free = fit_histogram_1d(histogram, FitConfig("Exponential"))
    start = {"A": 3 * free.parameters["A"], "k": 0.7 * free.parameters["k"]}
    result = fit_histogram_1d(
        histogram,
        FitConfig("Exponential", initial_values={name: start[name] for name in entered}),
    )
    assert result.parameters["k"] == pytest.approx(free.parameters["k"], rel=1e-4)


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
