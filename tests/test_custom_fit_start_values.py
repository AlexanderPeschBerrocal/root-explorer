"""Initial values of custom fits are estimated from the histogram (#215)."""

from __future__ import annotations

import os
import subprocess
import sys

import hist
import numpy as np
import pytest
import uproot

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
        ("A * exp(-abs(x + m) / s)", {"A": "linear", "m": "negated position", "s": "width"}),
        ("a * sin(k * x + p)", {"a": "linear", "k": "rate", "p": "other"}),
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


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize(
    ("argument", "expected"), [("x + m", -40), ("m - x", 40), ("2 * x - m", 80), ("m + 2 * x", -80)]
)
def test_the_sign_of_a_position_follows_the_expression(argument, expected, seed) -> None:
    rng = np.random.default_rng(seed)
    values = np.concatenate((rng.normal(40, 4, 6000), rng.uniform(0, 100, 14000)))
    result = _fit(_histogram(values, 100, 0, 100), f"A * exp(-0.5 * (({argument}) / s)**2) + c")
    assert result.success, result.message
    assert result.parameters["m"] == pytest.approx(expected, rel=0.02)


@pytest.mark.parametrize("unit", [1.0, 1e-7])
def test_a_small_unit_of_x_does_not_hide_a_linear_term(unit) -> None:
    rng = np.random.default_rng(1)
    values = np.concatenate((rng.normal(0.6, 0.05, 3000), rng.uniform(0, 1, 7000))) * unit
    result = _fit(_histogram(values, 100, 0, unit), PREFILLED + " + d * x", use_variances=True)
    assert result.success, result.message
    assert result.parameters["mu"] / unit == pytest.approx(0.6, abs=0.01)


def _record_minimisations(monkeypatch) -> list[tuple[bool, float]]:
    """Record whether each minimisation converged, and its sum of squares."""
    from root_explorer.analysis import fitting

    minimise = fitting.least_squares
    recorded = []

    def recording(*args, **options):
        solution = minimise(*args, **options)
        recorded.append((bool(solution.success), float(np.sum(solution.fun**2))))
        return solution

    monkeypatch.setattr(fitting, "least_squares", recording)
    return recorded


def test_a_later_start_can_give_the_best_result(monkeypatch) -> None:
    # The highest bin is not in the peak, so only the third start, a narrow peak at the
    # mean of the distribution, finds it.
    rng = np.random.default_rng(1500)
    values = np.concatenate((rng.normal(91, 2.5, 100), 20 + rng.exponential(40, 500)))
    histogram = _histogram(values, 100, 20, 160)
    recorded = _record_minimisations(monkeypatch)
    result = _fit(histogram, "A * exp(-0.5 * ((x - m) / s)**2) + B * exp(-x / t)")
    assert result.success, result.message
    assert result.parameters["m"] == pytest.approx(91, abs=1)
    sums = [total if converged else np.inf for converged, total in recorded]
    assert int(np.argmin(sums)) == 2
    assert min(sums[:2]) > 2 * sums[2]


def test_the_best_start_continues_if_it_runs_out_of_steps(monkeypatch) -> None:
    # Only m + d is defined, so the start that finds the peak needs many steps. The
    # others finish early with a curve that misses it.
    rng = np.random.default_rng(1)
    values = np.concatenate((rng.normal(40, 4, 9000), rng.uniform(0, 100, 21000)))
    histogram = _histogram(values, 40, 0, 100)
    recorded = _record_minimisations(monkeypatch)
    result = _fit(histogram, "A * exp(-0.5 * ((x - (m + d)) / s)**2) + c")
    assert result.success, result.message
    assert result.parameters["m"] + result.parameters["d"] == pytest.approx(40, abs=0.5)
    assert len(recorded) == 5
    assert "Another curve" not in result.message


def test_a_better_unfinished_curve_is_noted(monkeypatch) -> None:
    from root_explorer.analysis import fitting

    minimise = fitting.least_squares

    def only_poor_fits_converge(*args, **options):
        solution = minimise(*args, **options)
        solution.success = float(np.sum(solution.fun**2)) > 1
        return solution

    rng = np.random.default_rng(0)
    values = np.concatenate((rng.normal(40, 4, 9000), rng.uniform(0, 100, 21000)))
    histogram = _histogram(values, 40, 0, 100)
    expression = "A * exp(-0.5 * ((x - (m + d)) / s)**2) + c"
    monkeypatch.setattr(fitting, "least_squares", only_poor_fits_converge)
    result = _fit(histogram, expression)
    assert result.success, result.message
    assert "Another curve describes the data better, but its fit did not converge" in result.message


@pytest.mark.parametrize(
    ("argument", "bounds", "expected"),
    [("x - m", (50.0, None), 70), ("x - m", (None, 50.0), 25), ("x + m", (None, -50.0), -70)],
)
def test_bounds_select_the_peak(argument, bounds, expected) -> None:
    rng = np.random.default_rng(0)
    values = np.concatenate(
        (rng.normal(25, 3, 5000), rng.normal(70, 3, 2000), rng.uniform(0, 100, 8000))
    )
    expression = f"A * exp(-0.5 * (({argument}) / s)**2) + c"
    result = _fit(_histogram(values, 100, 0, 100), expression, bounds={"m": bounds})
    assert result.success, result.message
    assert result.parameters["m"] == pytest.approx(expected, abs=1)


def test_an_exported_script_estimates_the_same_values(tmp_path) -> None:
    from root_explorer.io.histograms import read_histogram
    from root_explorer.plotting.histogram_codegen import generate_histogram_plot_code
    from root_explorer.plotting.histograms import HistogramPlotSpec, fit_persisted_histogram

    path = tmp_path / "peak.root"
    with uproot.recreate(path) as file:
        file["h"] = np.histogram(np.random.default_rng(2).normal(50, 5, 5000), 50, (0, 100))
    config = FitConfig("Custom expression", expression=PREFILLED)
    spec = HistogramPlotSpec(
        str(path), "h", {"fig_width": 6.0, "fig_height": 4.0}, {}, fit_config=config
    )
    script = tmp_path / "plot.py"
    script.write_text(generate_histogram_plot_code(spec), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(script)],
        env={**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"},
        capture_output=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    fitted = fit_persisted_histogram(read_histogram(str(path), "h"), config)
    assert fitted.success
    for name, value in fitted.parameters.items():
        assert f"{name:<5} = {value:.6g} +/-" in result.stdout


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


def test_a_single_entered_initial_value_is_used() -> None:
    # Without it, the fit describes the higher peak.
    centers = np.linspace(0.5, 99.5, 100)
    histogram = _histogram([], 100, 0, 100)
    histogram.view().value = sum(
        height * np.exp(-0.5 * ((centers - mean) / 3) ** 2)
        for mean, height in ((25, 1000), (75, 900))
    )
    histogram.view().variance = np.maximum(histogram.values(), 1)
    for initial_values, position in ((None, 25), ({"mu": 76.0}, 75)):
        result = _fit(histogram, initial_values=initial_values, use_variances=True)
        assert result.success, result.message
        assert result.parameters["mu"] == pytest.approx(position, abs=1)


def test_an_undefined_model_suggests_initial_values() -> None:
    # The end point m must be above all bins, which no start fulfils.
    centers = np.linspace(1, 95, 48)
    histogram = _histogram([], 48, 0, 96)
    histogram.view().value = 20 * centers * np.sqrt(1 - (centers / 100) ** 2)
    histogram.view().variance = 1.0
    expression = "A * x * sqrt(1 - (x / m)**2)"
    result = _fit(histogram, expression)
    assert not result.success
    assert result.message.startswith("Model is undefined")
    assert "Try setting initial values" in result.message
    result = _fit(histogram, expression, initial_values={"m": 105.0})
    assert result.success, result.message
    assert abs(result.parameters["m"]) == pytest.approx(100, abs=1)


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
    entered = {"A": 900.0, "mu": 0.5, "sigma": 2.0, "c": 5.0}
    result = _fit(histogram, initial_values=entered)
    assert not result.success
    assert result.message.endswith("Try other initial values or bounds.")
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
