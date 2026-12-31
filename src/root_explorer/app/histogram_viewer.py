"""Streamlit master-detail controls for persisted ROOT histogram objects."""

from __future__ import annotations

from typing import Any

import numpy as np
import streamlit as st

from ..io.histograms import PersistedHistogram, UnsupportedHistogramError, read_histogram
from ..io.root import ObjectReadError, RemoteBackendUnavailableError, object_read_errors
from ..io.source import SourceVersion, source_version
from ..plotting.histograms import (
    HistogramPlotSpec,
    draw_persisted_fit,
    fit_persisted_histogram,
    render_histogram_data,
    supports_per_unit_fit,
)
from ..plotting.plots import (
    InvalidAxisLimitError,
    InvalidAxisScaleError,
    InvalidColorScaleError,
    validate_plot_labels,
)
from .controls import color_scale_controls, fit_controls, slider_or_number_input
from .results import (
    close_plot_result,
    discard_plot_result,
    show_cached_plot_result,
    show_technical_details,
    store_plot_result,
)


@st.cache_data(show_spinner="Reading histogram…", max_entries=16)
def _cached_histogram(
    root_path: str, object_path: str, version: SourceVersion
) -> PersistedHistogram:
    """Load one histogram; ``version`` invalidates the cache when the file changes."""
    with object_read_errors(root_path, object_path, "histogram", keep=(UnsupportedHistogramError,)):
        return read_histogram(root_path, object_path)


def render_histogram_controls(
    root_path: str, object_path: str, classname: str, *, shortcuts_enabled: bool = True
) -> tuple[Any, ...] | None:
    """Load only the explicitly opened histogram and configure its presentation.

    Returns the current settings, which the output compares with those of the
    displayed plot, or ``None`` if the histogram cannot be shown.
    """
    st.subheader(f"Histogram: {object_path.rsplit('/', 1)[-1]}", anchor=False)
    st.caption(f"`{classname}` · `{object_path}`")
    try:
        version = source_version(root_path)
        data = _cached_histogram(root_path, object_path, version)
    except (
        UnsupportedHistogramError,
        RemoteBackendUnavailableError,
        OSError,
        ValueError,
        KeyError,
    ) as exc:
        discard_plot_result("root_histogram_result")
        st.warning(str(exc))
        if isinstance(exc, ObjectReadError):
            show_technical_details(exc)
        return None
    h = data.histogram
    st.caption(" x ".join(f"{len(axis)} bins" for axis in h.axes))
    if data.is_profile:
        # Errors are not drawn for two-dimensional objects.
        errors = f" Errors: {data.error_description}." if h.ndim == 1 else ""
        st.caption(f"Profile: bin values are means, not event counts.{errors}")
    else:
        st.caption(f"Visible sum of bin contents: {float(np.sum(h.values())):g}")
    st.markdown("#### Histogram configuration", anchors=False)
    # Limits, log scales, labels and fits belong to this object; the remaining
    # presentation settings are shared by all stored histograms.
    identity = str(abs(hash((root_path, object_path, version))))
    style: dict[str, object] = {
        "fig_width": slider_or_number_input("Figure width", 4.0, 16.0, 8.0, key="hist_fig_width"),
        "fig_height": slider_or_number_input(
            "Figure height", 3.0, 12.0, 6.0, key="hist_fig_height"
        ),
        "display_dpi": 200,
    }
    if h.ndim == 1:
        modes = ("Step", "Error bars", "Step + error bars", "Filled")
        style["histogram_mode"] = st.selectbox(
            "Drawing mode", modes, index=1 if data.is_profile else 0, key=f"hist_mode_{object_path}"
        )
    else:
        style.update(
            color_scale_controls(
                "hist",
                log_style_key="log_z",
                log_widget_key=f"hist_log_z_{identity}",
                limit_suffix=f"_{identity}",
            )
        )
    style["log_x"] = st.checkbox("Log x-axis", key=f"hist_log_x_{identity}")
    style["log_y"] = st.checkbox("Log y-axis", key=f"hist_log_y_{identity}")
    style["grid"] = st.checkbox("Grid", key="hist_grid")
    manual = st.checkbox("Apply manual axis limits", key=f"hist_manual_limits_{identity}")
    for key, title in (
        ("x_min_text", "X minimum"),
        ("x_max_text", "X maximum"),
        ("y_min_text", "Y minimum"),
        ("y_max_text", "Y maximum"),
    ):
        style[key] = (
            st.text_input(title, key=f"hist_{key}_{identity}", placeholder="Automatic")
            if manual
            else ""
        )
    st.markdown("#### Labels", anchors=False)
    labels = {
        "title": st.text_input("Title", value=data.title, key=f"hist_title_{identity}"),
        "custom_x": st.text_input("X label", value=data.x_label, key=f"hist_x_{identity}"),
        "custom_y": st.text_input("Y label", value=data.y_label, key=f"hist_y_{identity}"),
    }
    if h.ndim == 2:
        labels["custom_z"] = st.text_input(
            "Colour-bar label", value=data.colorbar_label, key=f"hist_z_{identity}"
        )
    fit_config = (
        fit_controls(f"persisted_{identity}", "1D histogram")
        if h.ndim == 1 and not data.is_profile
        else None
    )
    fit_per_unit = False
    if fit_config is not None and supports_per_unit_fit(data):
        fit_per_unit = st.checkbox(
            "Contents are per unit of x, or averages",
            key=f"persisted_{identity}_fit_per_unit",
            help=(
                "Leave off for counts. When selected, the fit multiplies each bin's content "
                "and error by its width. Weighted fits then require stored Sumw2."
            ),
        )
    settings = (style, labels, fit_config, fit_per_unit)
    make_plot = st.button(
        "Make plot",
        key="hist_make_plot",
        type="primary",
        shortcut="P" if shortcuts_enabled else None,
    )
    if "root_histogram_result" not in st.session_state or make_plot:
        figure = None
        try:
            validate_plot_labels(labels)
            spec = HistogramPlotSpec(
                root_path,
                object_path,
                style,
                labels,
                fit_config=fit_config,
                fit_per_unit=fit_per_unit,
            )
            fit_result = None
            if fit_config is not None:
                with st.spinner("Fitting histogram…"):
                    fit_result = fit_persisted_histogram(data, fit_config, per_unit=fit_per_unit)
            warnings: list[str] = []
            with st.spinner("Rendering plot…"):
                figure = render_histogram_data(
                    data, spec.style, spec.labels, per_unit=fit_per_unit, warnings=warnings
                )
                if fit_result is not None:
                    draw_persisted_fit(figure, data, fit_result, per_unit=fit_per_unit)
            from ..plotting.histogram_codegen import generate_histogram_plot_code

            try:
                code = generate_histogram_plot_code(spec)
            except (ValueError, TypeError, RuntimeError, OSError) as exc:
                code = None
                warnings.append(f"Plot-code export unavailable: {exc}")
            store_plot_result(
                "root_histogram_result",
                {
                    "kind": "matplotlib",
                    "figure": figure,
                    "code": code,
                    "file_name": "root_histogram",
                    "warnings": warnings,
                    "fit_result": fit_result,
                    "fit_per_unit": fit_per_unit,
                    "settings": settings,
                },
            )
        except (
            InvalidAxisLimitError,
            InvalidAxisScaleError,
            InvalidColorScaleError,
            ValueError,
        ) as exc:
            if figure is not None:
                close_plot_result({"kind": "matplotlib", "figure": figure})
            discard_plot_result("root_histogram_result")
            st.warning(str(exc))
    return settings


def render_histogram_output(current_settings: tuple[Any, ...] | None = None) -> None:
    show_cached_plot_result(
        "root_histogram_result",
        current_settings=current_settings,
        export_prefix="histogram",
        download_key="histogram_export",
        make_plot_label="Make plot",
        make_plot_shortcut="P",
        empty_message="Configure the histogram and click Make plot.",
    )
