"""Notes on parameters at a bound, uncertainties of counts and ROOT function names."""

from __future__ import annotations

import os
import subprocess
import sys

import hist
import numpy as np
import pytest
import uproot

from root_explorer.analysis.fit_expressions import discover_fit_parameters
from root_explorer.analysis.fitting import FitConfig, FitResult, _bound_note, fit_histogram_1d
from root_explorer.plotting.codegen import fit_summary_lines

COUNTS_NOTE = "The uncertainties assume the same error in every bin."
BOUND_NOTE = "The uncertainties may therefore not be meaningful."
DEFAULT = "(a default, which can be changed under Override initial parameters and bounds)"
LINEAR_PEAK = "A * exp(-0.5 * ((x - mu) / sigma)**2) + c"


def _gaussian(scale: float = 1.0, weight: float = 1.0) -> hist.Hist:
    histogram = hist.Hist(
        hist.axis.Regular(60, -4 * scale, 4 * scale), storage=hist.storage.Weight()
    )
    histogram.fill(np.random.default_rng(3).normal(0, scale, 20_000), weight=weight)
    return histogram


def _fit(model: str = "Gaussian", histogram: hist.Hist | None = None, **options) -> FitResult:
    result = fit_histogram_1d(histogram or _gaussian(), FitConfig(model, **options))
    assert result.success, result.message
    return result


@pytest.mark.parametrize(
    ("name", "bounds", "note"),
    [
        ("mu", (0.5, 2), "mu stopped at its lower bound 0.5."),
        ("mu", (-3, -0.2), "mu stopped at its upper bound -0.2."),
        ("sigma", (None, 0.5), "sigma stopped at its upper bound 0.5."),
        ("A", (None, 1000), "A stopped at its upper bound 1000."),
    ],
)
@pytest.mark.parametrize("use_variances", [False, True])
def test_a_parameter_at_an_entered_bound_is_named(name, bounds, note, use_variances) -> None:
    result = _fit(bounds={name: bounds}, use_variances=use_variances)
    assert note in result.message
    assert result.message.count("stopped at") == 1
    assert BOUND_NOTE in result.message
    assert DEFAULT not in result.message
    assert result.uncertainties[name] is not None
    assert note in "\n".join(fit_summary_lines(result))


def test_the_note_does_not_depend_on_units_or_yield() -> None:
    for scale, weight in ((1e-9, 1.0), (1e6, 1.0), (1.0, 1e-7), (1.0, 1e7)):
        histogram = _gaussian(scale, weight)
        limited = _fit(histogram=histogram, bounds={"mu": (0.5 * scale, 2 * scale)})
        assert f"mu stopped at its lower bound {0.5 * scale:.10g}." in limited.message
        assert "stopped at" not in _fit(histogram=histogram).message


def test_a_default_bound_is_described_as_such() -> None:
    rng = np.random.default_rng(1)
    histogram = hist.Hist(hist.axis.Regular(100, 0, 100), storage=hist.storage.Weight())
    histogram.fill(rng.normal(80, 3, 20_000))
    histogram.fill(rng.uniform(0, 80, 20_000))  # a flat tail, for which n becomes minimal
    result = _fit("Crystal Ball", histogram)
    assert result.parameters["n"] == pytest.approx(1.0001, abs=1e-3)
    assert f"n stopped at its lower bound 1.0001 {DEFAULT}." in result.message


@pytest.mark.parametrize(
    ("bounds", "name"), [({"k": (-0.3, 0)}, "k"), ({"A": (None, 50)}, "A"), ({}, None)]
)
def test_an_exponential_at_a_bound(bounds, name) -> None:
    histogram = hist.Hist(hist.axis.Regular(50, 0, 10), storage=hist.storage.Weight())
    histogram.fill(np.random.default_rng(3).exponential(2, 5000))
    message = _fit("Exponential", histogram, bounds=bounds).message
    assert message.count("stopped at") == (name is not None)
    if name is not None:
        assert f"{name} stopped at its" in message


def test_no_note_for_parameters_that_are_only_near_a_bound() -> None:
    # mu is 0.0005 +- 0.006, so it is free although it is close to 0.
    for bounds in ({}, {"mu": (0, 1)}, {"mu": (-0.02, 1)}, {"mu": (-3, 3), "sigma": (0.9, 1.1)}):
        assert "stopped at" not in _fit(bounds=bounds).message


@pytest.mark.parametrize(
    ("value", "uncertainty", "expected"),
    [
        (0.5, 0.1, True),
        (0.5001, 0.1, True),  # small compared with scale and uncertainty
        (0.5001, 0.001, False),
        (0.51, 100.0, False),  # far on the scale of the parameter
        (0.5001, None, False),
        (0.5 + 1e-9, None, True),
        (0.5, 0.0, True),
    ],
)
def test_distance_from_a_bound(value, uncertainty, expected) -> None:
    note = _bound_note("p", value, uncertainty, 1.0, (0.5, np.inf), (0.5, None))
    assert (note == "p stopped at its lower bound 0.5.") is expected


def test_uncertainties_of_ordinary_least_squares_are_explained() -> None:
    result = _fit()
    assert result.message.count(COUNTS_NOTE) == 1
    assert COUNTS_NOTE in fit_summary_lines(result)[-1]
    assert COUNTS_NOTE not in _fit(use_variances=True).message
    # Nothing to explain without uncertainties.
    singular = _fit("Custom expression", expression="a + b + c * x")
    assert "uncertainties are unavailable" in singular.message
    assert COUNTS_NOTE not in singular.message


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        ("gaus", "Choose the fit model 'Gaussian' instead"),
        ("gaus(0) + c", "Choose the fit model 'Gaussian' instead"),
        ("expo + c * x", "Choose the fit model 'Exponential' instead"),
        ("crystalball", "Choose the fit model 'Crystal Ball' instead"),
        ("pol1", "Write it as a formula"),
        ("pol2(0)", "Write it as a formula"),
        ("chebyshev3", "Write it as a formula"),
        ("breitwigner(0)", r"for example A / \(\(x - m\)"),
        ("landau", "'landau' is not available here"),
        ("landaun", "'landaun' is not available here"),
        ("crystalballn(0)", "Choose the fit model 'Crystal Ball' instead"),
        ("A * x^2", r"Use \*\* instead of \^ for powers"),
    ],
)
def test_root_notation_is_explained(expression, message) -> None:
    with pytest.raises(ValueError, match=message):
        discover_fit_parameters(expression)
    result = fit_histogram_1d(_gaussian(), FitConfig("Custom expression", expression=expression))
    assert not result.success


@pytest.mark.parametrize(
    "expression", ["gauss * x", "pol * x", "polar + x", "expo1 * x", "Gaus * x"]
)
def test_similar_parameter_names_are_allowed(expression) -> None:
    assert len(discover_fit_parameters(expression)) == 1


def test_a_constant_fit_is_pointed_out() -> None:
    note = "The expression does not contain x, so a constant was fitted."
    assert note in _fit("Custom expression", expression="c").message
    assert note in _fit("Custom expression", expression="exp(c)").message
    assert note not in _fit("Custom expression", expression=LINEAR_PEAK).message
    assert note not in _fit().message


@pytest.mark.parametrize("model", ["Gaussian", "Custom expression"])
def test_exported_scripts_print_the_same_notes(tmp_path, model) -> None:
    from root_explorer.io.histograms import read_histogram
    from root_explorer.plotting.histogram_codegen import generate_histogram_plot_code
    from root_explorer.plotting.histograms import HistogramPlotSpec, fit_persisted_histogram

    path = tmp_path / "peak.root"
    with uproot.recreate(path) as file:
        file["h"] = _gaussian()
    config = (
        FitConfig(model, bounds={"mu": (0.5, 2)})
        if model == "Gaussian"
        else FitConfig(model, expression="c", bounds={"c": (None, 1)})
    )
    spec = HistogramPlotSpec(
        str(path), "h", {"fig_width": 6.0, "fig_height": 4.0}, {}, fit_config=config
    )
    script = tmp_path / "plot.py"
    script.write_text(generate_histogram_plot_code(spec), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(script)],
        env={**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8", "PYTHONPATH": ""},
        capture_output=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    fitted = fit_persisted_histogram(read_histogram(str(path), "h"), config)
    assert "stopped at" in fitted.message
    assert fitted.message.strip() in result.stdout


def _peak_on_background(scale: float, weight: float) -> hist.Hist:
    rng = np.random.default_rng(1)
    histogram = hist.Hist(hist.axis.Regular(60, 0, 10 * scale), storage=hist.storage.Weight())
    histogram.fill(rng.normal(5, 1, 5000) * scale, weight=weight)
    histogram.fill(rng.uniform(0, 10, 6000) * scale, weight=weight)
    return histogram


@pytest.mark.parametrize(("scale", "weight"), [(1, 1), (1e-9, 1), (1e6, 1e-6), (1, 1e6)])
@pytest.mark.parametrize(
    ("starts", "bounds"),
    [
        ({"c": 0}, {"c": (0, None)}),
        ({"mu": 4}, {"mu": (4, 6)}),
        ({"mu": 6}, {"mu": (4, 6)}),
        ({"sigma": 0.5}, {"sigma": (0.5, None)}),
        ({"A": 0, "c": 0, "sigma": 0}, {"A": (0, None), "c": (0, None), "sigma": (0, None)}),
    ],
)
def test_a_fit_can_start_at_a_bound(scale, weight, starts, bounds) -> None:
    # A and c are 0 or free here, so only mu and sigma have a unit.
    unit = {"mu": scale, "sigma": scale, "A": 1, "c": 1}
    histogram = _peak_on_background(scale, weight)
    model = {"model": "Custom expression", "histogram": histogram, "expression": LINEAR_PEAK}
    free = _fit(**model)
    result = _fit(
        **model,
        initial_values={name: value * unit[name] for name, value in starts.items()},
        bounds={
            name: tuple(None if limit is None else limit * unit[name] for limit in limits)
            for name, limits in bounds.items()
        },
    )
    assert result.statistic == pytest.approx(free.statistic, rel=1e-4)
    assert "stopped at" not in result.message


@pytest.mark.parametrize("name", ["A", "mu", "sigma"])
def test_a_gaussian_can_start_at_a_bound(name) -> None:
    free = _fit()
    bound = {"A": 100, "mu": -1, "sigma": 0.3}[name]
    result = _fit(initial_values={name: bound}, bounds={name: (bound, None)})
    assert result.statistic == pytest.approx(free.statistic, rel=1e-4)


def test_a_small_linear_parameter_is_not_lost_by_rounding() -> None:
    # c changes the model by 1, while the contents are about 1e16.
    result = _fit(
        "Custom expression",
        _gaussian(1e-9, 1e13),
        expression=LINEAR_PEAK,
        initial_values={"c": 0},
        bounds={"c": (0, None)},
    )
    assert result.parameters["sigma"] == pytest.approx(1e-9, rel=0.05)


def test_a_parameter_that_belongs_at_its_bound_is_still_named() -> None:
    result = _fit(
        "Custom expression",
        expression=LINEAR_PEAK,
        initial_values={"c": 1000},
        bounds={"c": (1000, None)},
    )
    assert "c stopped at its lower bound 1000." in result.message


@pytest.mark.parametrize("model", ["Gaussian", "Crystal Ball"])
@pytest.mark.parametrize(
    ("bins", "width", "starts"),
    [
        (30, 0.2, {"sigma": 0}),
        (30, 0.5, {"sigma": 0}),
        (100, 0.2, {"sigma": 0}),
        (60, 0.15, {"A": 0}),
        (60, 0.4, {"A": 0}),
        (60, 0.4, {"A": 0, "sigma": 0}),
    ],
)
def test_a_narrow_peak_can_start_at_zero(model, bins, width, starts) -> None:
    histogram = hist.Hist(hist.axis.Regular(bins, 0, 10), storage=hist.storage.Weight())
    histogram.fill(np.random.default_rng(1).normal(5, width, 20_000))
    bounds = dict.fromkeys(starts, (0, None))
    result = _fit(model, histogram, initial_values=starts, bounds=bounds)
    assert result.statistic == pytest.approx(_fit(model, histogram).statistic, rel=1e-3)
    assert result.parameters["sigma"] == pytest.approx(width, rel=0.1)


@pytest.mark.parametrize(
    ("use_variances", "starts"),
    [
        (False, {"A": 500, "mu": 4.5, "sigma": 0.3, "B": 3000, "tau": 5}),
        (True, {"A": 500, "mu": 4.5, "sigma": 0.2, "B": 5000, "tau": 8}),
        (False, {"A": 850}),
        (True, {"A": 850, "mu": 5}),
    ],
)
def test_good_starts_find_a_small_peak_on_a_large_background(use_variances, starts) -> None:
    rng = np.random.default_rng(1)
    histogram = hist.Hist(hist.axis.Regular(100, 0, 10), storage=hist.storage.Weight())
    histogram.fill(rng.exponential(4, 20_000))
    histogram.fill(rng.normal(5, 0.3, 600))
    result = _fit(
        "Custom expression",
        histogram,
        expression="A * exp(-0.5 * ((x - mu) / sigma)**2) + B * exp(-x / tau)",
        use_variances=use_variances,
        initial_values=starts,
    )
    assert result.parameters["mu"] == pytest.approx(5, abs=0.1)
    assert result.parameters["A"] == pytest.approx(850, rel=0.1)


@pytest.mark.parametrize(
    ("seed", "use_variances", "starts"),
    [(5, False, {"A": 1000}), (0, True, {"A": 1000, "mu": 3.5})],
)
def test_some_good_starts_do_not_spoil_the_estimates(seed, use_variances, starts) -> None:
    rng = np.random.default_rng(seed)
    histogram = hist.Hist(hist.axis.Regular(50, 0, 10), storage=hist.storage.Weight())
    histogram.fill(rng.exponential(3.6, 48_000))
    histogram.fill(rng.normal(3.5, 0.35, 900))
    result = _fit(
        "Custom expression",
        histogram,
        expression="A * exp(-0.5 * ((x - mu) / sigma)**2) + B * exp(-x / tau)",
        use_variances=use_variances,
        initial_values=starts,
    )
    assert result.parameters["mu"] == pytest.approx(3.5, abs=0.2)
    assert abs(result.parameters["sigma"]) == pytest.approx(0.35, abs=0.15)


@pytest.mark.parametrize("start", [0.031, 0.04, 0.05, 0.2])
def test_a_width_can_start_at_an_upper_bound(start) -> None:
    rng = np.random.default_rng(1)
    histogram = hist.Hist(hist.axis.Regular(100, 2.6, 3.6), storage=hist.storage.Weight())
    histogram.fill(rng.normal(3.097, 0.03, 5000))
    histogram.fill(rng.uniform(2.6, 3.6, 10_000))
    result = _fit(
        "Custom expression",
        histogram,
        expression=LINEAR_PEAK,
        initial_values={"sigma": start},
        bounds={"sigma": (None, start)},
    )
    assert result.parameters["sigma"] == pytest.approx(0.03, rel=0.05)
