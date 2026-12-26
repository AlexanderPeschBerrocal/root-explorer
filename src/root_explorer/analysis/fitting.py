"""Binned least-squares fits for canonical one-dimensional histograms.

The fit itself assumes no Poisson statistics. The caller explicitly selects
ordinary least squares, the variances retained by hist.Hist, or explicit
variances such as ROOT's sqrt(N) errors of a persisted histogram without Sumw2.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass

import hist
import numpy as np
from scipy.optimize import OptimizeResult, least_squares, minimize_scalar
from scipy.special import erf

from .fit_expressions import (
    discover_fit_parameters,
    evaluate_fit_expression,
    expression_contains_x,
    expression_parameter_roles,
    fit_expression_evaluator,
)

FIT_MODELS: dict[str, tuple[str, ...]] = {
    "Gaussian": ("A", "mu", "sigma"),
    "Exponential": ("A", "k"),
    "Crystal Ball": ("A", "mu", "sigma", "alpha", "n"),
    "Double-sided Crystal Ball": ("A", "mu", "sigma", "alpha_L", "n_L", "alpha_R", "n_R"),
}

# Smallest Jacobian singular value, relative to the largest, still treated as
# identifiable; set above the sqrt(eps) noise of two-point finite differences.
_SINGULAR_RTOL = 10 * np.sqrt(np.finfo(float).eps)


@dataclass(frozen=True)
class FitConfig:
    """Serializable settings for one histogram fit.

    Missing initial values and bounds use model-dependent defaults.
    use_variances=True explicitly requests variance-weighted least squares.
    """

    model: str
    fit_range: tuple[float | None, float | None] = (None, None)
    initial_values: dict[str, float] | None = None
    bounds: dict[str, tuple[float | None, float | None]] | None = None
    use_variances: bool = False
    expression: str | None = None


@dataclass(frozen=True)
class FitResult:
    """Fit parameters, quality indicators and nonfatal diagnostics."""

    model: str
    success: bool
    parameters: dict[str, float]
    uncertainties: dict[str, float | None]
    statistic: float | None
    ndof: int | None
    bins_used: int
    bins_excluded: int
    objective: str
    fit_range: tuple[float, float] | None
    message: str
    reference_x: float | None = None
    expression: str | None = None


_MODEL_FORMULAS = {
    "Gaussian": "A * exp(-0.5 * ((x - mu) / sigma)**2)",
    "Crystal Ball": (
        "A * exp(-0.5 * t**2) with t = (x - mu) / sigma, and a power-law tail "
        "(exponent n) below t = -alpha"
    ),
    "Double-sided Crystal Ball": (
        "A * exp(-0.5 * t**2) with t = (x - mu) / sigma, and power-law tails below "
        "t = -alpha_L (exponent n_L) and above t = alpha_R (exponent n_R)"
    ),
}


def fit_model_formula(result: FitResult) -> str | None:
    """Return the fitted model as readable text, so that ``A`` can be interpreted.

    ``A`` is a density per unit of x: the peak height for the peak models and the
    value at the reference point ``x0`` (the centre of the fitted bins) for the
    Exponential. Custom expressions are shown as entered instead.
    """

    if result.model == "Exponential":
        if result.reference_x is None:
            return "A * exp(k * (x - x0))"
        # Fewer digits would shift the curve: 1000000.5 must not become 1e+06.
        return (
            f"A * exp(k * (x - x0)) with x0 = {result.reference_x:.15g}, "
            "the centre of the fitted bins"
        )
    return _MODEL_FORMULAS.get(result.model)


def _core_integral(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.asarray(
        np.sqrt(np.pi / 2) * (erf(right / np.sqrt(2)) - erf(left / np.sqrt(2))), dtype=float
    )


def _crystal_ball_integral(
    left: np.ndarray,
    right: np.ndarray,
    alpha_left: float,
    n_left: float,
    alpha_right: float,
    n_right: float,
) -> np.ndarray:
    """Integrate an unnormalised double-sided Crystal Ball in standardised x.

    The tail formulae are anchored at the Gaussian transitions, avoiding
    overflow from separately forming the conventional (n / alpha)**n factor.
    """
    left_upper = np.minimum(right, -alpha_left)
    left_lower = np.minimum(left, -alpha_left)
    d_left = n_left / alpha_left
    b_left = d_left - alpha_left
    left_area = (
        np.exp(-0.5 * alpha_left**2)
        * d_left
        / (n_left - 1)
        * (
            ((b_left - left_upper) / d_left) ** (1 - n_left)
            - ((b_left - left_lower) / d_left) ** (1 - n_left)
        )
    )

    core_lower = np.clip(left, -alpha_left, alpha_right)
    core_upper = np.clip(right, -alpha_left, alpha_right)
    core_area = _core_integral(core_lower, core_upper)

    right_lower = np.maximum(left, alpha_right)
    right_upper = np.maximum(right, alpha_right)
    d_right = n_right / alpha_right
    b_right = d_right - alpha_right
    right_area = (
        np.exp(-0.5 * alpha_right**2)
        * d_right
        / (n_right - 1)
        * (
            ((b_right + right_lower) / d_right) ** (1 - n_right)
            - ((b_right + right_upper) / d_right) ** (1 - n_right)
        )
    )
    return np.asarray(left_area + core_area + right_area, dtype=float)


def model_density(
    model: str,
    x: np.ndarray,
    parameters: dict[str, float],
    *,
    x0: float,
    expression: str | None = None,
) -> np.ndarray:
    """Evaluate an unnormalised density for display at arbitrary coordinates."""
    x = np.asarray(x, dtype=float)
    if model == "Custom expression":
        if expression is None:
            raise ValueError("Missing custom fit expression.")
        return evaluate_fit_expression(expression, x, parameters)
    amplitude = parameters["A"]
    if model == "Exponential":
        return np.asarray(amplitude * np.exp(parameters["k"] * (x - x0)), dtype=float)

    t = (x - parameters["mu"]) / parameters["sigma"]
    core = np.exp(-0.5 * t**2)
    if model == "Gaussian":
        return np.asarray(amplitude * core, dtype=float)
    if model == "Crystal Ball":
        alpha, n = parameters["alpha"], parameters["n"]
        d = n / alpha
        tail = np.exp(-(alpha**2) / 2) * (d / (d - alpha - np.minimum(t, -alpha))) ** n
        return np.asarray(amplitude * np.where(t < -alpha, tail, core), dtype=float)
    if model == "Double-sided Crystal Ball":
        al, nl = parameters["alpha_L"], parameters["n_L"]
        ar, nr = parameters["alpha_R"], parameters["n_R"]
        dl, dr = nl / al, nr / ar
        left = np.exp(-(al**2) / 2) * (dl / (dl - al - np.minimum(t, -al))) ** nl
        right = np.exp(-(ar**2) / 2) * (dr / (dr - ar + np.maximum(t, ar))) ** nr
        return np.asarray(
            amplitude * np.where(t < -al, left, np.where(t > ar, right, core)), dtype=float
        )
    raise ValueError(f"Unsupported fit model: {model}")


def _exponential_bin_integrals(
    left: np.ndarray, right: np.ndarray, amplitude: float, k: float, x0: float
) -> np.ndarray:
    """Integrate without treating a dimensionful small slope as exactly zero."""
    widths = right - left
    exponent = k * widths
    factor = np.divide(
        np.expm1(exponent), exponent, out=np.ones_like(exponent), where=exponent != 0
    )
    return np.asarray(amplitude * np.exp(k * (left - x0)) * widths * factor, dtype=float)


def _custom_bin_integrator(
    expression: str, left: np.ndarray, right: np.ndarray
) -> Callable[[dict[str, float]], np.ndarray]:
    """Return a function that integrates the expression over each bin by quadrature.

    A fit calls it thousands of times, so everything that does not depend on the
    parameters is calculated once.
    """
    nodes, weights = np.polynomial.legendre.leggauss(32)
    half = (right - left) / 2
    evaluate = fit_expression_evaluator(
        expression, ((left + right) / 2)[:, None] + half[:, None] * nodes[None, :]
    )

    def integrate(parameters: dict[str, float]) -> np.ndarray:
        with np.errstate(all="ignore"):
            return np.asarray(half * np.sum(evaluate(parameters) * weights, axis=1), dtype=float)

    return integrate


def model_bin_integrals(
    model: str,
    edges: np.ndarray,
    parameters: dict[str, float],
    *,
    x0: float,
    expression: str | None = None,
) -> np.ndarray:
    """Predict bin contents analytically or by quadrature for custom expressions."""
    edges = np.asarray(edges, dtype=float)
    if model == "Custom expression":
        if expression is None:
            raise ValueError("Missing custom fit expression.")
        return _custom_bin_integrator(expression, edges[:-1], edges[1:])(parameters)
    if model not in FIT_MODELS:
        raise ValueError(f"Unsupported fit model: {model}")
    left, right = edges[:-1], edges[1:]
    amplitude = parameters["A"]
    if model == "Exponential":
        return _exponential_bin_integrals(left, right, amplitude, parameters["k"], x0)

    mu, sigma = parameters["mu"], parameters["sigma"]
    t_left, t_right = (left - mu) / sigma, (right - mu) / sigma
    if model == "Gaussian":
        areas = _core_integral(t_left, t_right)
    elif model == "Crystal Ball":
        areas = _crystal_ball_integral(
            t_left, t_right, parameters["alpha"], parameters["n"], 1e6, 2.0
        )
    else:
        areas = _crystal_ball_integral(
            t_left,
            t_right,
            parameters["alpha_L"],
            parameters["n_L"],
            parameters["alpha_R"],
            parameters["n_R"],
        )
    return np.asarray(amplitude * sigma * areas, dtype=float)


def _initial_guess(
    model: str, bin_edges: np.ndarray, values: np.ndarray, *, x0: float
) -> dict[str, float]:
    """Estimate parameters from the *selected* bins, never excluded outliers."""
    centers = 0.5 * (bin_edges[:, 0] + bin_edges[:, 1])
    widths = bin_edges[:, 1] - bin_edges[:, 0]
    positive = np.maximum(values, 0)
    scale = max(float(bin_edges[:, 1].max() - bin_edges[:, 0].min()), float(np.min(widths)))
    if positive.sum() > 0:
        mu = float(np.average(centers, weights=positive))
        sigma = float(np.sqrt(np.average((centers - mu) ** 2, weights=positive)))
    else:
        mu, sigma = float(np.mean(centers)), scale / 6
    sigma = max(sigma, scale / 100, float(np.min(widths)) / 2)
    density = values / widths
    # Positive, but without an absolute floor: a floor such as 1e-6 would start fits
    # to very small yields far from the data (#199).
    peak_density = float(np.max(density))
    amplitude = peak_density if peak_density > 0 else 1.0

    if model == "Exponential":
        positive_bins = density > 0
        k = 0.0
        if np.count_nonzero(positive_bins) >= 2:
            with suppress(ValueError, np.linalg.LinAlgError):
                k = float(np.polyfit(centers[positive_bins], np.log(density[positive_bins]), 1)[0])
        k = float(np.clip(k, -20 / scale, 20 / scale))
        intercepts = np.log(density[positive_bins]) - k * (centers[positive_bins] - x0)
        exponential_amplitude = (
            float(np.exp(np.median(intercepts))) if intercepts.size else amplitude
        )
        return {"A": exponential_amplitude if exponential_amplitude > 0 else amplitude, "k": k}

    guessed = {"A": amplitude, "mu": mu, "sigma": sigma}
    if model == "Crystal Ball":
        guessed.update(alpha=1.5, n=3.0)
    elif model == "Double-sided Crystal Ball":
        guessed.update(alpha_L=1.5, n_L=3.0, alpha_R=1.5, n_R=3.0)
    return guessed


def _peak_position_and_width(
    bin_edges: np.ndarray, values: np.ndarray, low: float = -np.inf, high: float = np.inf
) -> tuple[float, float]:
    """Estimate the highest peak between two positions, above a flat background."""
    widths = bin_edges[:, 1] - bin_edges[:, 0]
    centers = np.mean(bin_edges, axis=1)
    density = values / widths
    if len(density) >= 20:
        # Average neighbours so that a single fluctuation is not taken for the peak.
        density = np.convolve(np.pad(density, 2, mode="edge"), np.full(5, 0.2), mode="valid")
    excess = density - np.percentile(density, 20)
    allowed = (centers >= low) & (centers <= high)
    if not np.any(allowed):
        allowed[:] = True
    peak = int(np.argmax(np.where(allowed, excess, -np.inf)))
    # The full width at half maximum ends at the nearest lower bins on both sides.
    lower = np.flatnonzero(excess <= excess[peak] / 2)
    first = int(np.max(lower[lower < peak], initial=-1)) + 1
    last = int(np.min(lower[lower > peak], initial=len(excess))) - 1
    full_width = float(np.sum(widths[first : last + 1])) if first <= last else 0.0
    # It is 2.355 sigma for a Gaussian.
    return float(centers[peak]), max(full_width, float(widths[peak])) / 2.355


@dataclass(frozen=True)
class _ExponentialScan:
    """Best exponential found by a scan over all slopes."""

    k: float
    # The amplitude at ``position``, where the curve has most of its weight in the fit.
    position: float
    amplitude: float
    # Whether a bound of A at the centre limits the amplitude.
    limited: bool
    # Whether the curve only describes one bin, and whether it is steep within that bin.
    single_bin: bool
    steep: bool
    # False if steeper and steeper curves, which only fill one bin, are equally good.
    determined: bool
    # Whether a curve that mainly describes one bin fits clearly better.
    other_is_better: bool


def _scan_exponential(
    left: np.ndarray,
    right: np.ndarray,
    values: np.ndarray,
    sigma: np.ndarray,
    *,
    amplitude_limits: tuple[float, float],
    slope_limits: tuple[float, float],
) -> _ExponentialScan | None:
    """Find the least-squares exponential without initial values.

    For a given slope, the best amplitude follows directly from the bin contents, so
    only the slope has to be searched. The limits of the amplitude apply at the centre
    of the bins. Returns None if no slope gives a curve that differs from zero.
    """
    low, high = float(left[0]), float(right[-1])
    widths = right - left
    size = float(np.max(np.abs(values / sigma)))
    if not np.isfinite(size) or size <= 0:
        return None
    target = values / sigma / size

    def curves(k: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return shape, amplitude, freely chosen amplitude and cost for each slope.

        The amplitudes apply at the end of the range where the curve is highest, so
        that nothing overflows.
        """
        steepness = np.abs(k)[:, None]
        distance = np.where(k[:, None] > 0, high - right, left - low)
        exponent = steepness * widths
        average = np.divide(
            -np.expm1(-exponent), exponent, out=np.ones_like(exponent), where=exponent > 0
        )
        shape = np.exp(-steepness * distance) * widths * average / sigma
        with np.errstate(all="ignore"):
            free = shape @ target / np.sum(shape**2, axis=1) * size
            # From the centre to the end; a bound of zero stays zero.
            factor = np.exp(np.abs(k) * (high - low) / 2)
            lower, upper = (
                np.zeros_like(k) if limit == 0 else limit * factor for limit in amplitude_limits
            )
            amplitude = np.clip(free, lower, upper)
            cost = np.sum((amplitude[:, None] / size * shape - target) ** 2, axis=1)
        return shape, amplitude, free, np.where(np.isfinite(cost), cost, np.inf)

    def cost_of(k: float) -> float:
        return float(curves(np.array([k]))[3][0])

    # At the largest slope, the neighbours of the first or last bin are empty within
    # rounding errors; at the smallest one, the curve is flat.
    steepest = 36 / float(np.min(widths))
    flattest = 1e-3 / (high - low)
    steps = int(20 * np.log10(steepest / flattest)) + 2
    slopes = np.geomspace(flattest, steepest, steps)
    slopes = np.concatenate((-slopes[::-1], [0.0], slopes))
    slopes = np.unique(np.clip(slopes, *slope_limits))
    # In blocks, which limit the memory for histograms with very many bins.
    block = max(1, 1_000_000 // len(values))
    costs = np.concatenate([curves(slopes[i : i + block])[3] for i in range(0, len(slopes), block)])
    padded = np.concatenate(([np.inf], costs, [np.inf]))
    minima = np.flatnonzero((costs <= padded[:-2]) & (costs <= padded[2:]) & np.isfinite(costs))
    if not minima.size:
        return None
    # Slope and cost of each local minimum.
    candidates: list[tuple[float, float]] = []
    for index in minima:
        k, cost = float(slopes[index]), float(costs[index])
        neighbours = np.array([max(index - 1, 0), min(index + 1, len(slopes) - 1)])
        # Steep curves that only fill one bin have equal costs and need no refinement.
        if np.max(costs[neighbours]) > cost * (1 + 1e-9):
            refined = minimize_scalar(
                cost_of,
                bounds=slopes[neighbours].tolist(),
                method="bounded",
                options={"xatol": 1e-9 * abs(k)},
            )
            if refined.fun < cost:
                k, cost = float(refined.x), float(refined.fun)
        candidates.append((k, cost))
    candidates.sort(key=lambda candidate: candidate[1])

    def residuals(k: float) -> tuple[np.ndarray, np.ndarray]:
        """Return the squared residuals, and the share of each bin in the curve."""
        shape, amplitude, _, _ = (result[0] for result in curves(np.array([k])))
        weight = (shape / np.max(shape)) ** 2
        return (amplitude / size * shape - target) ** 2, weight / np.sum(weight)

    k, cost = candidates[0]
    squares, share = residuals(k)
    peak = int(np.argmax(share))
    others = np.arange(len(values)) != peak
    other_is_better = False
    if share[peak] > 0.9:
        # The curve only describes one bin, for example overflow values in the last bin
        # or a default value. Prefer a wider curve if the data do not distinguish the two
        # (within two standard deviations), as with few entries, or if it describes most
        # of the other bins' contents, unless they only hold a few outliers. If the data
        # allow any steeper slope as well, a small improvement in the other bins is enough.
        any_slope = cost_of(steepest if k > 0 else -steepest) <= cost * (1 + 0.1 / len(values))
        needed = 1.0 if any_slope else 0.5
        similar = cost * (1 + 4 / max(len(values) - 2, 1))
        others_matter = np.sum(np.abs(values[others])) > 0.2 * abs(values[peak])
        for other_k, other_cost in candidates[1:]:
            other_squares, other_share = residuals(other_k)
            describes_others = np.sum(other_squares[others]) < needed * np.sum(squares[others])
            if np.max(other_share) <= 0.9 and (
                other_cost <= similar or (others_matter and describes_others)
            ):
                other_is_better = other_cost > similar
                k, cost = other_k, other_cost
                break
    _, share = residuals(k)
    shape, amplitude, free, _ = (result[0] for result in curves(np.array([k])))
    if amplitude == 0:
        return None
    end = high if k > 0 else low
    width = float(widths[np.argmax(share)])
    position = float(np.average((left + right) / 2, weights=(shape / np.max(shape)) ** 2))
    limit = -steepest if k < 0 else steepest
    return _ExponentialScan(
        k=k,
        position=position,
        amplitude=float(amplitude * np.exp(k * (position - end))),
        limited=bool(amplitude != free),
        single_bin=bool(np.max(share) > 0.9),
        steep=abs(k) * width > 1,
        determined=abs(k) * width < 18
        or not slope_limits[0] <= limit <= slope_limits[1]
        or cost_of(limit) > cost * (1 + 1e-9) + 1e-24,
        other_is_better=other_is_better,
    )


def _custom_shape_guesses(
    roles: dict[str, str],
    limits: dict[str, tuple[float, float]],
    bin_edges: np.ndarray,
    values: np.ndarray,
    *,
    x0: float,
) -> list[dict[str, float]]:
    """Return alternative initial values of the parameters that are not linear.

    The first describes the highest peak, the others the whole distribution. A bounded
    position starts at the highest peak within its ``limits``. Repeated roles get
    different values: two equal peaks would stay equal during the fit.
    """
    gaussian = _initial_guess("Gaussian", bin_edges, values, x0=x0)
    peak, peak_width = _peak_position_and_width(bin_edges, values)
    signs = {"position": 1.0, "negated position": -1.0}
    positions = [name for name, role in roles.items() if role in signs]
    widths = [name for name, role in roles.items() if role == "width"]
    rates = [name for name, role in roles.items() if role == "rate"]
    spread = [
        gaussian["mu"] + gaussian["sigma"] * (2 * index - len(positions) + 1) / len(positions)
        for index in range(len(positions))
    ]
    peaks = [peak, *spread[1:]][: len(positions)]
    for index, name in enumerate(positions):
        low, high = sorted(signs[roles[name]] * limit for limit in limits[name])
        if low > bin_edges[0, 0] or high < bin_edges[-1, 1]:
            position, width = _peak_position_and_width(bin_edges, values, low, high)
            peaks[index] = position
            peak_width = width if index == 0 else peak_width
            if not low <= spread[index] <= high:
                spread[index] = position
    guesses: list[dict[str, float]] = []
    for places, width, rate in (
        (peaks, peak_width, 1 / gaussian["sigma"]),
        (spread, gaussian["sigma"], -1 / gaussian["sigma"]),
        (spread, peak_width, 1 / gaussian["sigma"]),
    ):
        guess = {name: 1.0 for name, role in roles.items() if role == "other"}
        for name, place in zip(positions, places, strict=True):
            guess[name] = signs[roles[name]] * place
        guess.update({name: width * (i + 1) for i, name in enumerate(widths)})
        guess.update({name: rate / (i + 1) for i, name in enumerate(rates)})
        if guess not in guesses:
            guesses.append(guess)
    return guesses


def _parameter_scale(
    name: str, value: float, fit_range: tuple[float, float], *, custom: bool
) -> float:
    """Characteristic size of a parameter, used to solve in unit-free variables.

    The fit is solved for (p - p0) / scale, so finite-difference steps and the
    termination tests follow the parameter's physical scale instead of absolute
    numbers in the user's units (e.g. a width of 1e-9 when x is in seconds).
    """
    half_range = 0.5 * (fit_range[1] - fit_range[0])
    if custom:
        # A custom parameter starting inside the fit range, far from zero relative to
        # the range (a peak position at 1e6 in a range of width 0.1), is a position on
        # the x axis, which varies on the scale of the range rather than of |p|.
        if fit_range[0] <= value <= fit_range[1] and abs(value) > half_range:
            return half_range
        return abs(value) if value != 0 else 1.0
    if name == "mu":
        return half_range
    if name == "k":
        return 1.0 / half_range
    if name in ("A", "sigma") and value != 0:
        return abs(value)
    return max(1.0, abs(value))


def _default_bounds(name: str, edges: np.ndarray) -> tuple[float, float]:
    if name == "A":
        return (0.0, np.inf)
    if name == "sigma":
        # Relative to the histogram range only, so the bound does not depend on units.
        return (float(np.ptp(edges)) * 1e-6, np.inf)
    if name.startswith("alpha"):
        return (1e-3, 100.0)
    if name.startswith("n"):
        return (1.0001, 1e4)
    return (-np.inf, np.inf)


def _bound_note(
    name: str,
    value: float,
    uncertainty: float | None,
    scale: float,
    bounds: tuple[float, float],
    entered: tuple[float | None, float | None],
) -> str | None:
    """Say that a parameter stopped at a bound, or return None if it did not.

    A weakly constrained parameter can stop slightly beside its bound. The distance is
    then small compared with both its scale and its uncertainty.
    """
    for side, bound, own in zip(("lower", "upper"), bounds, entered, strict=True):
        distance = abs(value - bound)
        limit = 1e-6 * scale if uncertainty is None else min(1e-3 * scale, 0.01 * uncertainty)
        if np.isfinite(bound) and distance <= max(limit, 1e-9 * abs(bound)):
            default = (
                " (a default, which can be changed under Override initial parameters and bounds)"
                if own is None
                else ""
            )
            return f"{name} stopped at its {side} bound {bound:.10g}{default}."
    return None


@dataclass(frozen=True)
class _FitAttempt:
    """Result of the minimisation from one start."""

    converged: bool
    values: np.ndarray
    statistic: float
    solution: OptimizeResult
    natural_scales: np.ndarray
    # Units of the variables and residuals that the minimisation used.
    scales: np.ndarray
    residual_scale: float


def _is_better(first: _FitAttempt | None, second: _FitAttempt | None) -> bool:
    """Return whether the first attempt describes the data better than the second."""
    if first is None or second is None:
        return first is not None
    return first.statistic < second.statistic * (1 - 1e-6)


def _best_attempt(attempts: list[_FitAttempt], *, converged: bool) -> _FitAttempt | None:
    """Return the best attempt, or the earliest of several that reach the same minimum."""
    best = None
    for attempt in attempts:
        if attempt.converged == converged and _is_better(attempt, best):
            best = attempt
    return best


def fit_histogram_1d(
    histogram: hist.Hist,
    config: FitConfig,
    *,
    variances: np.ndarray | None = None,
    count_errors: bool = False,
) -> FitResult:
    """Fit an existing histogram without rebinning or invoking Streamlit.

    Range selection includes full bins whose centres are inside the range.
    With use_variances=True, only bins with finite positive stored variances
    contribute; excluded bins are reported in FitResult. Explicit visible-bin
    `variances` replace the storage variances, e.g. ROOT's sqrt(N) errors of a
    persisted histogram without Sumw2, so the fit uses the errors drawn.
    `count_errors` marks such sqrt(N) variances, which are only meaningful for
    unweighted counts, so the result can say that they were assumed.
    """
    count_errors = count_errors and config.use_variances
    objective = (
        "Variance-weighted least squares" if config.use_variances else "Ordinary least squares"
    )
    if count_errors:
        objective += " with √N errors"

    def failed(message: str, *, bins_used: int = 0, bins_excluded: int = 0) -> FitResult:
        return FitResult(
            config.model,
            False,
            {},
            {},
            None,
            None,
            bins_used,
            bins_excluded,
            objective,
            None,
            message,
        )

    expression = config.expression if config.model == "Custom expression" else None
    if config.model == "Custom expression":
        try:
            names = discover_fit_parameters(expression or "")
        except ValueError as exc:
            return failed(f"Invalid custom fit expression: {exc}")
    elif config.model in FIT_MODELS:
        if config.expression is not None:
            return failed("Custom expression is only supported for the Custom expression model.")
        names = FIT_MODELS[config.model]
    else:
        return failed(f"Unknown fit model: {config.model}")
    if histogram.ndim != 1:
        return failed("Fitting is supported for 1D histograms only.")
    edges = np.asarray(histogram.axes[0].edges, dtype=float)
    values = np.asarray(histogram.values(), dtype=float)
    if len(values) == 0 or not np.all(np.isfinite(edges)) or not np.all(np.diff(edges) > 0):
        return failed("The histogram does not contain valid bin edges.")
    if not np.all(np.isfinite(values)):
        return failed("Histogram bin contents must be finite.")
    lower = float(edges[0] if config.fit_range[0] is None else config.fit_range[0])
    upper = float(edges[-1] if config.fit_range[1] is None else config.fit_range[1])
    if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
        return failed("Fit range must have finite bounds with minimum < maximum.")
    centers = (edges[:-1] + edges[1:]) / 2
    selected = (centers >= lower) & (centers <= upper)
    excluded = 0
    bin_variances = np.ones(len(values))
    if config.use_variances:
        if variances is None:
            # Unweighted event histograms carry no explicit sum(w²); hist would
            # otherwise silently substitute Poisson variances equal to the counts.
            if histogram.storage_type is not hist.storage.Weight:
                return failed(
                    "Explicit stored sum(w²) variances are unavailable for this histogram."
                )
            variances = histogram.variances()
            if variances is None:
                return failed("This histogram has no stored bin variances.")
        bin_variances = np.asarray(variances, dtype=float)
        if bin_variances.shape != values.shape:
            return failed("Bin variances do not match the histogram bins.")
        usable = np.isfinite(bin_variances) & (bin_variances > 0)
        excluded = int(np.count_nonzero(selected & ~usable))
        selected &= usable

    indices = np.flatnonzero(selected)
    nparams = len(names)
    if len(indices) <= nparams:
        return failed(
            f"Insufficient usable bins: {len(indices)} for {nparams} free parameters. "
            "Widen the fit range or reduce the number of parameters.",
            bins_used=len(indices),
            bins_excluded=excluded,
        )
    # Selection may contain gaps from excluded zero-variance bins. Evaluate
    # each original pair of bin edges, never inventing contiguous rebinned data.
    fit_left, fit_right = edges[indices], edges[indices + 1]
    selected_values = values[indices]
    # Vectorised evaluation: each pair is represented by a two-element array;
    # keeping the original boundaries avoids rebinning gaps.
    fit_edges = np.column_stack((fit_left, fit_right))
    # Centre of the bins actually fitted, not of the typed range: typed ranges that
    # select the same bins must give the same parameters, and a typed range beyond
    # the histogram must not move the reference point far from the data (#192).
    x0 = float((fit_left[0] + fit_right[-1]) / 2)
    # Position at which predict() takes the amplitude of an exponential.
    amplitude_x = x0
    sigma = np.sqrt(bin_variances[indices])
    predict: Callable[[dict[str, float]], np.ndarray]
    if expression is not None:
        predict = _custom_bin_integrator(expression, fit_left, fit_right)
    elif config.model == "Exponential":

        def predict(parameters: dict[str, float]) -> np.ndarray:
            return _exponential_bin_integrals(
                fit_left, fit_right, parameters["A"], parameters["k"], amplitude_x
            )

    else:
        intervals, step = np.append(fit_left, fit_right[-1]), 1
        if np.any(fit_right[:-1] != fit_left[1:]):
            # Every second interval is a selected bin, the others are the gaps that
            # excluded bins leave.
            intervals, step = fit_edges.ravel(), 2

        def predict(parameters: dict[str, float]) -> np.ndarray:
            return model_bin_integrals(config.model, intervals, parameters, x0=x0)[::step]

    def residual(params: np.ndarray) -> np.ndarray:
        predictions = predict(dict(zip(names, params, strict=True)))
        return np.asarray((predictions - selected_values) / sigma, dtype=float)

    initial_values = config.initial_values or {}
    allowed = set(names)
    if config.initial_values and not set(config.initial_values).issubset(allowed):
        return failed(
            "Unknown initial-value parameter.", bins_used=len(indices), bins_excluded=excluded
        )
    if config.bounds and not set(config.bounds).issubset(allowed):
        return failed("Unknown parameter bound.", bins_used=len(indices), bins_excluded=excluded)

    lower_bounds: list[float] = []
    upper_bounds: list[float] = []
    for name in names:
        # Default bounds follow the fitted bins: a distant excluded bin must not set
        # the smallest allowed width (#192).
        low, high = (
            (-np.inf, np.inf)
            if expression is not None
            else _default_bounds(name, np.array([fit_left[0], fit_right[-1]]))
        )
        if config.bounds and name in config.bounds:
            # A one-sided override keeps the default on the side left unset.
            override_low, override_high = config.bounds[name]
            low = low if override_low is None else float(override_low)
            high = high if override_high is None else float(override_high)
        initial = initial_values.get(name)
        if not np.isnan(low) and not np.isnan(high) and low >= high:
            return failed(
                f"Bounds for {name} are empty: lower {low:g} is not below upper {high:g}. "
                "A blank bound keeps the model's default; enter inf or -inf to remove it.",
                bins_used=len(indices),
                bins_excluded=excluded,
            )
        if (initial is not None and not np.isfinite(initial)) or np.isnan(low) or np.isnan(high):
            return failed(
                f"Invalid initial value or bounds for {name}.",
                bins_used=len(indices),
                bins_excluded=excluded,
            )
        if initial is not None and not low <= initial <= high:
            return failed(
                f"Initial value for {name} lies outside its bounds.",
                bins_used=len(indices),
                bins_excluded=excluded,
            )
        lower_bounds.append(low)
        upper_bounds.append(high)
    low_array = np.asarray(lower_bounds, dtype=float)
    high_array = np.asarray(upper_bounds, dtype=float)
    fitted_range = (float(fit_left[0]), float(fit_right[-1]))

    def linear_column(name: str, values: dict[str, float]) -> np.ndarray:
        """Return the change of the residuals when a linear parameter grows by 1."""
        # It does not depend on the other linear parameters. At their actual values,
        # which can be large, the change could be lost by rounding.
        zero = {n: 0.0 if role == "linear" else values[n] for n, role in roles.items()}
        return np.asarray((predict({**zero, name: 1.0}) - predict(zero)) / sigma, dtype=float)

    def typical_size(name: str, values: dict[str, float]) -> float:
        """Return the size on which a parameter changes the model, also if it is zero."""
        half_range = 0.5 * (fitted_range[1] - fitted_range[0])
        role = roles.get(name)
        if expression is None and role != "width":
            return _parameter_scale(name, values[name], fitted_range, custom=False)
        if role == "linear":
            # The change of the parameter that changes the model by the size of the data.
            norm = np.linalg.norm(linear_column(name, values))
            size = float(np.linalg.norm(selected_values / sigma) / norm)
            if np.isfinite(size) and size > 0:
                return size
        if role == "rate":
            return 1 / half_range
        if role == "width" or (role is not None and "position" in role):
            return half_range
        return abs(values[name]) or 1.0

    def natural_scale(name: str, start: dict[str, float], guess: dict[str, float]) -> float:
        """Return the scale on which the solver varies a parameter."""
        if roles.get(name) == "linear":
            # The size of a small start, such as an amplitude of 1 for a peak of height
            # 10000, would only allow tiny steps.
            with np.errstate(all="ignore"):
                size = typical_size(name, {**start, name: guess[name]})
            if abs(start[name]) < 0.1 * size:
                return size
        return _parameter_scale(name, start[name], fitted_range, custom=expression is not None)

    def start_values(guess: dict[str, float]) -> np.ndarray:
        """Combine the initial values entered by the user with a guess for the others.

        The solver hardly moves a parameter that starts at one of its bounds, even if
        the best value is far away. Such a start is moved inside by a small step.
        """
        values = {name: float(initial_values.get(name, guess[name])) for name in names}
        placed = dict(values)
        limits = dict(zip(names, zip(lower_bounds, upper_bounds, strict=True), strict=True))
        # The size of a linear parameter depends on the others, so these come first.
        for name in sorted(names, key=lambda name: roles.get(name) == "linear"):
            value = values[name]
            low, high = limits[name]
            if not np.isfinite(low) and not np.isfinite(high):
                continue
            with np.errstate(all="ignore"):
                size = typical_size(name, {**placed, name: guess[name]})
            # A width far below the bin width would only describe one bin.
            step = (0.1 if roles.get(name) == "width" else 0.01) * size
            if np.isfinite(low) and np.isfinite(high):
                if value < low or value > high:
                    value = (low + high) / 2
                step = min(step, (high - low) / 4)
            if value - low < 1e-4 * step:
                value = max(low + step, float(np.nextafter(low, np.inf)))
            elif high - value < 1e-4 * step:
                value = min(high - step, float(np.nextafter(high, -np.inf)))
            placed[name] = value
        return np.array([placed[name] for name in names], dtype=float)

    def complete_custom_guess(shape: dict[str, float]) -> tuple[np.ndarray, np.ndarray] | None:
        """Calculate the linear parameters for given values of the others.

        Returns the start values and the scale of each parameter, or None if the
        model is undefined there.
        """
        placed = dict(zip(names, start_values({**dict.fromkeys(names, 1.0), **shape}), strict=True))
        fixed = {name: placed[name] for name in names if name in {*shape, *initial_values}}
        free = [name for name in names if name not in fixed]
        # Without the bin contents, which would hide small contributions by rounding.
        base = predict({**dict.fromkeys(names, 0.0), **fixed}) / sigma
        columns = np.array([linear_column(name, placed) for name in free]).reshape(
            len(free), len(base)
        )
        if not np.all(np.isfinite(base)) or not np.all(np.isfinite(columns)):
            return None
        norms = np.linalg.norm(columns, axis=1)
        if not np.all(norms > 0):
            return None
        target = selected_values / sigma - base
        solution = np.linalg.lstsq((columns / norms[:, None]).T, target, rcond=None)[0]
        guess = {**fixed, **dict(zip(free, (solution / norms).tolist(), strict=True))}
        start = start_values(guess)
        # A linear parameter near zero, such as a small background, still varies on
        # the scale that changes the model by the size of the data.
        data_scale = float(np.linalg.norm(selected_values / sigma)) or 1.0
        typical = dict(zip(free, (data_scale / norms).tolist(), strict=True))
        half_range = 0.5 * (fitted_range[1] - fitted_range[0])
        typical.update({name: half_range for name in shape if "position" in roles[name]})
        started = dict(zip(names, start.tolist(), strict=True))
        scales = np.array(
            [typical.get(name) or natural_scale(name, started, guess) for name in names]
        )
        return start, scales

    # The fit starts from each of these and keeps the best result.
    starts: list[tuple[np.ndarray, np.ndarray]] = []
    roles = (
        {"A": "linear", "sigma": "width"}
        if expression is None
        else expression_parameter_roles(expression)
    )
    guess = dict.fromkeys(names, 1.0)
    if expression is None:
        guess = _initial_guess(config.model, fit_edges, selected_values, x0=x0)
    elif set(names) - set(initial_values):
        limits = dict(zip(names, zip(lower_bounds, upper_bounds, strict=True), strict=True))
        for shape in _custom_shape_guesses(roles, limits, fit_edges, selected_values, x0=x0):
            completed = complete_custom_guess(shape)
            if completed is not None:
                starts.append(completed)
    start = start_values(guess)
    started = dict(zip(names, start.tolist(), strict=True))
    natural = [
        natural_scale(name, started, guess)
        if expression is None or name in initial_values
        else _parameter_scale(name, started[name], fitted_range, custom=True)
        for name in names
    ]
    starts.append((start, np.array(natural)))
    # A small amplitude can also be a good start, for example for a small peak on a large
    # background. Large steps could then miss the best curve, so also try small ones.
    small_steps = [
        _parameter_scale(name, started[name], fitted_range, custom=expression is not None)
        for name in names
    ]

    def solve(start: np.ndarray, natural_scales: np.ndarray, max_nfev: int) -> _FitAttempt:
        # Solve for u = (p - p0) / s with a characteristic scale s per parameter, so the
        # result does not depend on the units of x (see _parameter_scale). The residual
        # and custom expressions still receive physical parameters and physical x.
        #
        # A parameter far from zero relative to its scale (a peak at 1e6 with width 0.01) is
        # only resolved to eps * |p|, so a finite-difference step of sqrt(eps) * scale would
        # span just a few rounding units. Widening the variable's unit to sqrt(|p| * scale)
        # balances rounding against curvature in the steps; x_scale restores the natural
        # scale for the solver's trust region, so only the finite differences change.
        scales = natural_scales * np.sqrt(np.maximum(1.0, np.abs(start) / natural_scales))

        def physical(u: np.ndarray) -> np.ndarray:
            # Rounding in start + scales * u must not step outside the bounds.
            return np.asarray(np.clip(start + scales * u, low_array, high_array), dtype=float)

        # least_squares stops when the gradient of the cost falls below an absolute
        # tolerance. For small yields (a normalised histogram, small weights) the residuals
        # and their gradient are tiny from the start, so it would stop before the shape is
        # resolved (#199). Optimise residuals divided by the typical size of the data in
        # residual units instead: scaling all contents by c then leaves the optimisation
        # unchanged. The statistic and covariance below are converted back.
        residual_scale = float(np.sqrt(np.mean((selected_values / sigma) ** 2)))
        if not np.isfinite(residual_scale) or residual_scale <= 0:
            residual_scale = 1.0

        def scaled_residual(u: np.ndarray) -> np.ndarray:
            result = residual(physical(u)) / residual_scale
            # Undefined model values become a huge, finite penalty; applied after scaling
            # so that the penalty cannot shrink for large data.
            return np.asarray(
                np.nan_to_num(result, nan=1e100, posinf=1e100, neginf=-1e100), dtype=float
            )

        scaled_low = np.asarray((low_array - start) / scales, dtype=float)
        scaled_high = np.asarray((high_array - start) / scales, dtype=float)
        solution = least_squares(
            scaled_residual,
            np.zeros(nparams),
            bounds=(scaled_low, scaled_high),
            # Not "jac": scaling by the Jacobian lets weakly constrained parameters (a
            # large Crystal Ball n) take huge steps into flat regions of the chi-square.
            x_scale=natural_scales / scales,
            max_nfev=max_nfev,
        )
        return _FitAttempt(
            converged=bool(solution.success),
            values=physical(solution.x),
            statistic=residual_scale**2 * float(np.sum(solution.fun**2)),
            solution=solution,
            natural_scales=natural_scales,
            scales=scales,
            residual_scale=residual_scale,
        )

    failure = ""
    attempts: list[_FitAttempt] = []

    def run(start: np.ndarray, natural_scales: np.ndarray, max_nfev: int) -> None:
        nonlocal failure
        try:
            attempt = solve(start, natural_scales, max_nfev)
        except (ValueError, RuntimeError, FloatingPointError, OverflowError, TypeError) as exc:
            failure = failure or f"Fit failed: {exc}"
            return
        if not attempt.converged:
            failure = failure or f"Fit did not converge: {attempt.solution.message}"
        if np.all(np.isfinite(attempt.values)):
            attempts.append(attempt)

    max_steps = 3000
    # Factor from the solved amplitude of an exponential to A at the centre, and the
    # derivative of A with respect to k in units of that factor.
    to_centre: tuple[float, float] | None = None
    scan = None
    one_bin_message = (
        "The slope cannot be determined, because the best curve only describes one bin. Exclude "
        "a spike at the edge with a shorter fit range, use other bins, or set a lower and an "
        "upper bound of k."
    )
    slope_bounded = config.model == "Exponential" and bool(
        np.isfinite(lower_bounds[1]) and np.isfinite(upper_bounds[1])
    )
    if config.model == "Exponential":
        # At the centre of a long range, the curve can be many orders of magnitude below
        # the data. A is then too small to be resolved, and the fit stopped at a wrong
        # slope (#266). The scan finds the best curve for any initial values.
        scan = _scan_exponential(
            fit_left,
            fit_right,
            selected_values,
            sigma,
            amplitude_limits=(lower_bounds[0], upper_bounds[0]),
            slope_limits=(lower_bounds[1], upper_bounds[1]),
        )
    if scan is not None:
        shift = x0 - scan.position
        too_long = abs(scan.k * shift) > 700 or (
            abs(scan.amplitude) * np.exp(scan.k * shift) < np.finfo(float).tiny
        )
        if (not scan.determined or (too_long and scan.single_bin)) and not slope_bounded:
            return failed(
                one_bin_message,
                bins_used=len(indices),
                bins_excluded=excluded,
            )
        if too_long:
            return failed(
                "The fit range is too long compared with the decay length to calculate A at "
                "its centre. Use a shorter range.",
                bins_used=len(indices),
                bins_excluded=excluded,
            )
        amplitude = scan.amplitude
        if scan.limited:
            # The bound of A must hold during the fit, so solve for A at the centre.
            amplitude *= float(np.exp(scan.k * shift))
        else:
            # Solve for the amplitude where the curve is large, and convert it.
            amplitude_x = scan.position
            low_array = np.array([0.0 if amplitude > 0 else -np.inf, lower_bounds[1]])
            high_array = np.array([np.inf if amplitude > 0 else 0.0, upper_bounds[1]])
        slope_scale = max(1 / (0.5 * (fitted_range[1] - fitted_range[0])), abs(scan.k))
        run(
            np.array([amplitude, scan.k]).clip(
                np.nextafter(low_array, np.inf), np.nextafter(high_array, -np.inf)
            ),
            np.array([abs(amplitude), slope_scale]),
            max_steps,
        )
        if attempts and not scan.limited:
            to_centre = float(np.exp(attempts[0].values[1] * shift)), attempts[0].values[0] * shift
            at_centre = attempts[0].values[0] * to_centre[0]
            bounded_amplitude = float(np.clip(at_centre, lower_bounds[0], upper_bounds[0]))
            if abs(at_centre - bounded_amplitude) > 1e-9 * abs(at_centre):
                # The fit moved past a bound of A, so repeat it at the centre from this bound.
                attempts.clear()
                to_centre = None
                amplitude_x = x0
                low_array = np.asarray(lower_bounds, dtype=float)
                high_array = np.asarray(upper_bounds, dtype=float)
                run(
                    np.array([bounded_amplitude, scan.k]).clip(
                        np.nextafter(low_array, np.inf), np.nextafter(high_array, -np.inf)
                    ),
                    np.array([abs(bounded_amplitude) or abs(at_centre), slope_scale]),
                    max_steps,
                )
    else:
        # The starts share the step limit of a single fit.
        for start, natural_scales in starts:
            run(start, natural_scales, max_steps // len(starts))
        if small_steps != natural:
            # A good start needs few steps. A bad one would use up any limit.
            starts.append((start, np.array(small_steps)))
            run(*starts[-1], max_steps // 10)
    unfinished = _best_attempt(attempts, converged=False)
    best = _best_attempt(attempts, converged=True)
    if unfinished is not None and len(starts) > 1 and _is_better(unfinished, best):
        # Do not replace the best curve by a worse one that finished earlier.
        run(unfinished.values, unfinished.natural_scales, max_steps - max_steps // len(starts))
        unfinished = _best_attempt(attempts, converged=False)
        best = _best_attempt(attempts, converged=True)
    if expression is None:
        hint = ""
    elif set(names) - set(initial_values):
        hint = (
            " Try setting initial values: without them, the fit starts from estimates based "
            "on the histogram and from 1 for every parameter."
        )
    else:
        hint = " Try other initial values or bounds."
    if best is None:
        return failed(failure + hint, bins_used=len(indices), bins_excluded=excluded)
    solution, scales, residual_scale = best.solution, best.scales, best.residual_scale

    parameters = dict(zip(names, best.values.tolist(), strict=True))
    if to_centre is not None:
        parameters["A"] = float(
            np.clip(parameters["A"] * to_centre[0], lower_bounds[0], upper_bounds[0])
        )
    statistic = best.statistic
    if not np.isfinite(statistic) or float(np.sum(solution.fun**2)) > 1e150:
        return failed(
            "Model is undefined or numerically unstable over the selected bins." + hint,
            bins_used=len(indices),
            bins_excluded=excluded,
        )
    ndof = len(indices) - nparams
    uncertainties: dict[str, float | None] = dict.fromkeys(parameters)
    notes = []
    if _is_better(unfinished, best):
        notes.append(
            "Another curve describes the data better, but its fit did not converge. Try setting "
            "initial values or bounds, or use fewer parameters."
        )
    try:
        # Normalise the Jacobian columns to unit length so that the rank test does not
        # depend on units; the physical column norms are divided out again below.
        jacobian = np.asarray(solution.jac, dtype=float)
        scaled_norms = np.linalg.norm(jacobian, axis=0)
        if not np.all(scaled_norms > 0):
            raise np.linalg.LinAlgError("A parameter does not affect the model.")
        # Undo both the parameter scaling and the residual normalisation.
        physical_norms = scaled_norms * residual_scale / scales
        _, singular_values, vt = np.linalg.svd(jacobian / scaled_norms, full_matrices=False)
        # The finite-difference Jacobian carries relative noise of order sqrt(eps), so
        # numpy's default rank tolerance would mistake that noise for an identifiable
        # direction and yield arbitrary or negative variances.
        if len(singular_values) == nparams and singular_values[-1] > (
            _SINGULAR_RTOL * singular_values[0]
        ):
            scale = 1.0 if config.use_variances else statistic / ndof
            diagonal = (
                np.sum((vt / singular_values[:, None]) ** 2, axis=0) / physical_norms**2 * scale
            )
            if to_centre is not None:
                roots = vt / singular_values[:, None] / physical_norms
                diagonal[0] = np.sum((roots[:, 0] + to_centre[1] * roots[:, 1]) ** 2) * scale
            if np.all(np.isfinite(diagonal)) and np.all(diagonal >= 0):
                errors = np.sqrt(diagonal)
                if to_centre is not None:
                    errors[0] *= to_centre[0]
                uncertainties = dict(zip(parameters, errors.tolist(), strict=True))
            else:
                notes.append("Covariance is singular; uncertainties are unavailable.")
        else:
            notes.append("Covariance is singular; uncertainties are unavailable.")
    except np.linalg.LinAlgError:
        notes.append("Covariance is singular; uncertainties are unavailable.")

    if scan is not None:
        slope_error = uncertainties["k"]
        # A flat curve can also have most of its weight in one bin, if that bin is wide.
        if (
            scan.single_bin
            and scan.steep
            and not slope_bounded
            and slope_error is not None
            and slope_error > abs(parameters["k"])
        ):
            return failed(one_bin_message, bins_used=len(indices), bins_excluded=excluded)
        if scan.other_is_better:
            notes.append(
                "Another curve fits better, but mainly describes one bin. To get it, set a "
                "lower and an upper bound of k."
            )
    bound_notes = []
    for name, natural_scale, low, high in zip(
        names, best.natural_scales, lower_bounds, upper_bounds, strict=True
    ):
        # A of an exponential was solved at another position than x0.
        scale = abs(parameters[name]) if scan is not None and name == "A" else natural_scale
        note = _bound_note(
            name,
            parameters[name],
            uncertainties[name],
            float(scale),
            (low, high),
            (config.bounds or {}).get(name, (None, None)),
        )
        if note is not None:
            bound_notes.append(note)
    notes.extend(bound_notes)
    if any(error is not None for error in uncertainties.values()):
        if bound_notes:
            notes.append("The uncertainties may therefore not be meaningful.")
        if not config.use_variances:
            notes.append(
                "The uncertainties assume the same error in every bin. For counts, they are "
                "usually too small and should not be quoted."
            )
    if expression is not None and not expression_contains_x(expression):
        notes.append("The expression does not contain x, so a constant was fitted.")
    if count_errors:
        notes.append(
            "The histogram stores no Sumw2, so ROOT's default bin errors √N of the bin "
            "contents are assumed. They are only meaningful if the bins hold unweighted counts."
        )
    if excluded:
        reason = (
            "their content is zero, so √N gives no usable error"
            if count_errors
            else "stored variances were not positive and finite"
        )
        notes.append(f"{excluded} bin(s) excluded because {reason}.")
    if config.use_variances and statistic > 10 * ndof:
        change = "Other initial values" if scan is None else "Bounds of k"
        notes.append(
            f"The chi-squared per degree of freedom is {statistic / ndof:.3g}, so the curve does "
            f"not describe the data within the errors. {change}, another fit range or another "
            "model may help."
        )
    return FitResult(
        config.model,
        True,
        parameters,
        uncertainties,
        statistic,
        ndof,
        len(indices),
        excluded,
        objective,
        (float(fit_left[0]), float(fit_right[-1])),
        "Fit converged. " + " ".join(notes),
        reference_x=x0,
        expression=expression,
    )
