"""Initial values of custom fits are estimated from the histogram (#215)."""

from __future__ import annotations

import hist
import numpy as np
import pytest

from root_explorer.analysis.fit_expressions import expression_parameter_roles
from root_explorer.analysis.fitting import FitConfig, fit_histogram_1d

PREFILLED = "A * exp(-0.5 * ((x - mu) / sigma)**2) + c"


def _histogram(values, bins, low, high, weights=1.0) -> hist.Hist:
    histogram = hist.Hist(hist.axis.Regular(bins, low, high), storage=hist.storage.Weight())
    histogram.fill(values, weight=weights)
    return histogram


def _fit(histogram, expression=PREFILLED, **options):
    return fit_histogram_1d(
        histogram, FitConfig("Custom expression", expression=expression, **options)
    )


@pytest.mark.parametrize(
    ("expression", "roles"),
    [
        (PREFILLED, {"A": "linear", "mu": "position", "sigma": "width", "c": "linear"}),
        (
            "N / (s * sqrt(2 * pi)) * exp(-(x - m)**2 / (2 * s**2))",
            {"N": "linear", "s": "width", "m": "position"},
        ),
        ("A / ((x - m)**2 + (g / 2)**2)", {"A": "linear", "m": "position", "g": "width"}),
        ("a * exp(-k * x) + b * x", {"a": "linear", "k": "rate", "b": "linear"}),
        ("A * exp(-x / τ)", {"A": "linear", "τ": "width"}),
        ("A * x**n", {"A": "linear", "n": "other"}),
        ("a * b * x", {"a": "linear", "b": "rate"}),
    ],
)
def test_parameter_roles(expression, roles) -> None:
    assert expression_parameter_roles(expression) == roles


@pytest.mark.parametrize("use_variances", [False, True])
@pytest.mark.parametrize("entries", [10**3, 10**4, 10**5])
def test_prefilled_expression_fits_a_standard_normal_sample(entries, use_variances) -> None:
    values = np.random.default_rng(entries).normal(size=entries)
    result = _fit(_histogram(values, 100, -4, 4), use_variances=use_variances)
    assert result.success, result.message
    assert result.parameters["mu"] == pytest.approx(0, abs=0.1)
    assert result.parameters["sigma"] == pytest.approx(1, abs=0.15)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("use_variances", [False, True])
def test_prefilled_expression_finds_a_weighted_peak_on_background(seed, use_variances) -> None:
    rng = np.random.default_rng(seed)
    values = np.concatenate((rng.normal(40, 4, 6000), rng.uniform(0, 100, 14000)))
    histogram = _histogram(values, 100, 0, 100, rng.uniform(0.5, 1.5, len(values)))
    result = _fit(histogram, use_variances=use_variances)
    assert result.success, result.message
    assert result.parameters["mu"] == pytest.approx(40, abs=0.5)
    assert result.parameters["sigma"] == pytest.approx(4, abs=0.5)
    assert "does not describe the data" not in result.message


@pytest.mark.parametrize("unit", [1e-9, 1.0, 1e6])
def test_start_values_follow_the_unit_of_x(unit) -> None:
    rng = np.random.default_rng(5)
    values = np.concatenate((rng.normal(91, 2.5, 3000), 20 + rng.exponential(40, 30000)))
    result = _fit(
        _histogram(values * unit, 100, 20 * unit, 160 * unit),
        "A * exp(-0.5 * ((x - m) / s)**2) + B * exp(-x / t)",
        use_variances=True,
    )
    assert result.success, result.message
    found = [result.parameters[name] / unit for name in ("m", "s", "t")]
    assert found == pytest.approx([91, 2.5, 40], rel=0.1)


def test_two_peaks_are_separated() -> None:
    rng = np.random.default_rng(1)
    values = np.concatenate((rng.normal(30, 3, 4000), rng.normal(60, 5, 4000)))
    result = _fit(
        _histogram(values, 100, 0, 100),
        "A * exp(-0.5 * ((x - m1) / s1)**2) + B * exp(-0.5 * ((x - m2) / s2)**2)",
        use_variances=True,
    )
    assert result.success, result.message
    positions = sorted((result.parameters["m1"], result.parameters["m2"]))
    assert positions == pytest.approx([30, 60], abs=0.5)


def test_a_sparse_histogram_keeps_the_peak_inside_the_range() -> None:
    values = np.random.default_rng(3).normal(50, 5, 40)
    result = _fit(_histogram(values, 100, 0, 100), use_variances=True)
    assert result.success, result.message
    assert 0 <= result.parameters["mu"] <= 100


def test_entered_initial_values_are_used() -> None:
    # Two equal peaks: the entered position decides which one the curve describes.
    centers = np.linspace(0.5, 99.5, 100)
    histogram = _histogram([], 100, 0, 100)
    shape = [np.exp(-0.5 * ((centers - mean) / 3) ** 2) for mean in (25, 75)]
    histogram.view().value = 1000 * sum(shape)
    histogram.view().variance = 1.0
    for position in (24.0, 76.0):
        start = {"A": 900.0, "mu": position, "sigma": 3.0, "c": 0.0}
        result = _fit(histogram, initial_values=start)
        assert result.success, result.message
        assert result.parameters["mu"] == pytest.approx(position, abs=2)


def test_a_fit_that_does_not_converge_suggests_initial_values(monkeypatch) -> None:
    from root_explorer.analysis import fitting

    solve = fitting.least_squares
    monkeypatch.setattr(
        fitting,
        "least_squares",
        lambda *args, **options: solve(*args, **{**options, "max_nfev": 1}),
    )
    histogram = _histogram(np.random.default_rng(1).normal(size=1000), 50, -4, 4)
    result = _fit(histogram)
    assert not result.success
    assert result.message.startswith("Fit did not converge: ")
    assert "Try setting initial values" in result.message
    built_in = fit_histogram_1d(histogram, FitConfig("Gaussian"))
    assert not built_in.success
    assert "Try setting" not in built_in.message


def test_a_poor_weighted_fit_is_noted() -> None:
    values = np.random.default_rng(2).normal(50, 5, 20000)
    histogram = _histogram(values, 50, 0, 100)
    note = "does not describe the data within the errors"
    assert note in _fit(histogram, "a + b * x", use_variances=True).message
    assert note not in _fit(histogram, use_variances=True).message
    # Without variances the sum of squares has no such meaning.
    assert note not in _fit(histogram, "a + b * x").message


def test_gaps_between_the_fitted_bins_are_not_part_of_the_model() -> None:
    histogram = _histogram([], 20, 0, 20)
    centers = np.linspace(0.5, 19.5, 20)
    histogram.view().value = 3 + 2 * centers
    histogram.view().variance = 1.0
    histogram.view().value[5:8] = 1000
    histogram.view().variance[5:8] = 0
    result = _fit(histogram, "a + b * x", use_variances=True)
    assert result.bins_excluded == 3
    assert [result.parameters["a"], result.parameters["b"]] == pytest.approx([3, 2], rel=1e-6)
