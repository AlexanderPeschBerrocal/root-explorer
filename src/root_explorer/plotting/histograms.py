"""Shared static rendering of already-binned, persisted ROOT histograms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import hist
import matplotlib.pyplot as plt
import numpy as np

from ..analysis.fitting import FitConfig, FitResult, fit_histogram_1d
from ..io.histograms import PersistedHistogram
from .plots import (
    InvalidAxisScaleError,
    apply_axis_limits,
    apply_log_histogram_y_axis,
    create_static_figure,
    draw_fit_overlay,
    draw_histogram_2d,
)


@dataclass(frozen=True)
class HistogramPlotSpec:
    root_path: str
    object_path: str
    style: dict[str, Any]
    labels: dict[str, str]
    fit_config: FitConfig | None = None
    fit_per_unit: bool = False


def histogram_errors(data: PersistedHistogram, *, per_unit: bool = False) -> np.ndarray | None:
    """Use ROOT's fallback Poisson errors only for counts."""
    variance = data.profile_variances
    if variance is None:
        if data.histogram.storage_type is not hist.storage.Weight:
            if per_unit:
                return None
            # Without Sumw2, ROOT's error is the root of the absolute bin content.
            return np.asarray(np.sqrt(np.abs(data.histogram.values())), dtype=float)
        variance = data.histogram.variances()
    if variance is None:
        return None
    variances = np.asarray(variance, dtype=float)
    return np.asarray(np.sqrt(np.clip(variances, 0, None)), dtype=float)


def supports_per_unit_fit(data: PersistedHistogram) -> bool:
    """Offer the choice only where bin widths can affect the fitted shape."""
    if data.is_profile or data.histogram.ndim != 1:
        return False
    axis = data.histogram.axes[0]
    if isinstance(axis, hist.axis.Regular) and axis.transform is None:
        return False
    widths = axis.widths
    if len(widths) < 2:
        return False
    # Rounding the edges of an equal grid at a large offset can make
    # adjacent widths differ by one unit in the last place of the edges.
    atol = np.spacing(np.max(np.abs(axis.edges)))
    return not np.isclose(np.min(widths), np.max(widths), rtol=1e-12, atol=atol)


def fit_persisted_histogram(
    data: PersistedHistogram, config: FitConfig, *, per_unit: bool = False
) -> FitResult:
    """Fit with the same uncertainties that the error bars display.

    ROOT's fallback sqrt(|N|) errors apply only to counts.
    """
    if per_unit:
        if not supports_per_unit_fit(data):
            raise ValueError("Per-unit fitting requires a non-profile TH1 with unequal bin widths.")
        # hist scales a copy, multiplying stored variances by the squared widths.
        # Without Sumw2, let the fitter reject variance weighting as usual.
        integrated = data.histogram * data.histogram.axes[0].widths
        return fit_histogram_1d(integrated, config)
    errors = histogram_errors(data) if config.use_variances else None
    # Without Sumw2, Uproot gives a storage without variances.
    count_errors = (
        data.profile_variances is None and data.histogram.storage_type is not hist.storage.Weight
    )
    return fit_histogram_1d(
        data.histogram,
        config,
        variances=None if errors is None else np.square(errors),
        count_errors=count_errors,
    )


def draw_persisted_fit(
    figure: Any, data: PersistedHistogram, result: FitResult, *, per_unit: bool
) -> None:
    """Draw bin integrals or bin averages in the original histogram's units."""
    if result.success:
        draw_fit_overlay(
            figure.axes[0], data.histogram, result, density_denominator=1.0 if per_unit else None
        )
        figure.tight_layout()


def visible_profile_occupancy(data: PersistedHistogram) -> np.ndarray:
    """Return bin occupancy for plotting, excluding retained flow bins.

    For a counting histogram all visible bins remain drawable, including
    genuinely empty count bins. For a profile, ROOT's effective entries (not
    the mean itself) determine which visible bins contain measurements.
    """
    if data.profile_entries is None:
        return np.ones(data.histogram.values().shape, dtype=bool)
    visible = data.profile_entries[tuple(slice(1, -1) for _ in data.histogram.axes)]
    return np.isfinite(visible) & (visible > 0)


def render_histogram_data(
    data: PersistedHistogram,
    style: dict[str, Any],
    labels: dict[str, str],
    *,
    per_unit: bool = False,
    warnings: list[str] | None = None,
) -> Any:
    """Draw prepared histogram bins directly; never reconstruct pseudo-events."""
    h = data.histogram
    fig, ax = create_static_figure(style)
    try:
        if h.ndim == 1:
            edges = np.asarray(h.axes[0].edges, dtype=float)
            values = np.asarray(h.values(), dtype=float)
            occupied = visible_profile_occupancy(data)
            # NaNs split step paths without changing the original hist.Hist.
            # The mask is based on entries, not on whether the mean is zero.
            display_values = np.where(occupied, values, np.nan)
            mode = str(style.get("histogram_mode", "Error bars" if data.is_profile else "Step"))
            if mode not in {"Step", "Error bars", "Step + error bars", "Filled"}:
                raise ValueError(f"Unknown histogram drawing mode: {mode}")
            if mode in {"Step", "Step + error bars", "Filled"}:
                ax.stairs(display_values, edges, fill=(mode == "Filled"), color="tab:blue")
            if mode in {"Error bars", "Step + error bars"}:
                errors = histogram_errors(data, per_unit=per_unit)
                if per_unit and errors is None and warnings is not None:
                    warnings.append(
                        "Error bars omitted for per-unit contents or averages without stored Sumw2."
                    )
                centers = (edges[:-1] + edges[1:]) / 2
                ax.errorbar(
                    centers[occupied],
                    values[occupied],
                    yerr=None if errors is None else errors[occupied],
                    fmt="o",
                    color="tab:blue",
                    markersize=4,
                    capsize=2,
                    linestyle="none",
                )
            if style.get("log_x", False):
                if not np.all(np.isfinite(edges)) or np.any(edges <= 0):
                    raise InvalidAxisScaleError("Log x-axis requires positive histogram edges.")
                ax.set_xscale("log")
            if style.get("log_y", False):
                apply_log_histogram_y_axis(ax, display_values)
            ax.set_xlabel(labels.get("custom_x") or data.x_label)
            ax.set_ylabel(labels.get("custom_y") or data.y_label)
        elif h.ndim == 2:
            # Unoccupied profile cells are hidden; zero-valued means with
            # positive occupancy remain visible.
            draw_histogram_2d(
                fig,
                ax,
                h,
                log_scale=bool(style.get("log_z", False)),
                colorbar_label=labels.get("custom_z") or data.colorbar_label,
                style=style,
                hidden_bins=~visible_profile_occupancy(data),
            )
            if style.get("log_x", False):
                if np.any(np.asarray(h.axes[0].edges) <= 0):
                    raise InvalidAxisScaleError("Log x-axis requires positive histogram edges.")
                ax.set_xscale("log")
            if style.get("log_y", False):
                if np.any(np.asarray(h.axes[1].edges) <= 0):
                    raise InvalidAxisScaleError("Log y-axis requires positive histogram edges.")
                ax.set_yscale("log")
            ax.set_xlabel(labels.get("custom_x") or data.x_label)
            ax.set_ylabel(labels.get("custom_y") or data.y_label)
        else:
            raise ValueError("Only 1D and 2D persisted histograms can be rendered.")
        ax.set_title(labels.get("title") or data.title or "ROOT histogram")
        apply_axis_limits(ax, style)
        if style.get("grid", False):
            ax.grid(alpha=0.3)
        fig.tight_layout()
        return fig
    except Exception:
        plt.close(fig)
        raise
