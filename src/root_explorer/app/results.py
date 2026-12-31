"""Streamlit result display and small application file helpers."""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import math
import os
import stat
import tempfile
import uuid
from pathlib import Path
from typing import Any, overload

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from streamlit.runtime.uploaded_file_manager import UploadedFile

from ..analysis.fitting import FitResult, fit_model_formula
from ..analysis.histograms import HistogramNormalisationResult
from ..analysis.statistics import QuantileResult, ThresholdResult
from ..io.root import FieldReadError, ObjectReadError
from ..io.source import SourcePath, absolute_path, is_remote_source
from ..models import FieldInfo
from ..plotting.plots import (
    DEFAULT_EXPORT_DPI,
    ColorClippingResult,
    CorrelationResult,
    InvalidPlotResolutionError,
    matplotlib_figure_bytes,
    plotly_figure_html,
    safe_filename,
    validate_raster_resolution,
)
from .controls import export_controls
from .tables import render_dataframe

_MODEL_FUNCTION_HELP = (
    "The function is per unit of x. The plotted curve is its integral over each bin, "
    "about the function value times the bin width."
)
_MODEL_FUNCTION_UNIT_AREA_HELP = (
    "The function is per unit of x and describes the histogram before normalisation. The "
    "plotted curve is about the function value divided by the normalisation sum."
)


def show_technical_details(error: BaseException) -> None:
    """Offer the traceback of a failure without making it the primary message.

    For a failed read, the traceback of the reader's original error is shown,
    since the wrapping FieldReadError or ObjectReadError only adds context to its
    message.
    """

    cause = error.__cause__ if isinstance(error, (FieldReadError, ObjectReadError)) else None
    with st.expander("Technical details"):
        st.exception(cause or error)


def close_plot_result(result: Any) -> None:
    """Release a cached Matplotlib figure from pyplot's global registry."""

    if not isinstance(result, dict) or result.get("kind") != "matplotlib":
        return
    figure = result.get("figure")
    if figure is not None:
        plt.close(figure)


def store_plot_result(result_key: str, result: dict[str, Any]) -> None:
    """Replace a cached plot without retaining pyplot figure managers."""

    previous = st.session_state.get(result_key)
    st.session_state[result_key] = result
    close_plot_result(previous)
    # Closing only unregisters the manager. Session state retains the Figure,
    # which remains usable by st.pyplot(), savefig(), and download generation.
    close_plot_result(result)


def discard_plot_result(result_key: str) -> None:
    """Remove a cached plot and release any Matplotlib figure it owns."""

    close_plot_result(st.session_state.pop(result_key, None))


def settings_equal(left: Any, right: Any) -> bool:
    """Compare plot settings, treating NaN floats as equal to each other.

    Invalid numeric text fields are stored as NaN. Ordinary equality would then
    report every comparison as changed, so the outdated-plot notice would remain
    even after the plot was remade with the same settings. Dataclasses, mappings
    and sequences are compared recursively, descending only into unequal parts.
    """

    if left is right or left == right:
        return True
    if isinstance(left, float) and isinstance(right, float):
        return math.isnan(left) and math.isnan(right)
    if type(left) is not type(right):
        return False
    if dataclasses.is_dataclass(left) and not isinstance(left, type):
        return all(
            settings_equal(getattr(left, field.name), getattr(right, field.name))
            for field in dataclasses.fields(left)
            if field.compare
        )
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            settings_equal(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, list | tuple):
        return len(left) == len(right) and all(
            settings_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return False


def show_cached_plot_result(
    result_key: str,
    *,
    export_prefix: str,
    download_key: str,
    make_plot_label: str,
    make_plot_shortcut: str,
    empty_message: str,
    current_settings: Any = None,
) -> None:
    """Display the most recently generated plot and its download buttons.

    Streamlit buttons are momentary: changing an export setting triggers a rerun
    where the original "Make plot" button is no longer pressed. Keeping the last
    figure in session state lets the plot and its downloads remain on that rerun.

    A result records the settings that produced it under ``"settings"``. When
    ``current_settings`` differs, a notice says that the plot is out of date.
    """

    result = st.session_state.get(result_key)
    if result is None:
        st.info(empty_message)
        return

    if current_settings is not None and not settings_equal(
        result.get("settings"), current_settings
    ):
        st.info(
            "The settings have changed since this plot was made. "
            f"Click **{make_plot_label}** or **press {make_plot_shortcut}** to update it."
        )

    summary = result.get("summary")
    if summary is not None:
        render_dataframe(summary)
        sample_caption = "Summary statistics describe all finite observations remaining after cuts."
        if result.get("plot_type") in {"1D histogram", "2D histogram"}:
            sample_caption += " Histogram limits and flow settings do not change the sample."
        st.caption(sample_caption)
        if result.get("exclusion_note"):
            st.caption(result["exclusion_note"])

    weighted_summary = result.get("weighted_summary")
    if weighted_summary is not None:
        render_dataframe(weighted_summary)
        for note in result.get("summary_notes", []):
            st.caption(note)

    fig = result["figure"]
    kind = result["kind"]

    if kind == "plotly":
        st.plotly_chart(fig, width="stretch")
        metadata = fig.layout.meta
        overlay = metadata.get("geometry_overlay", {}) if isinstance(metadata, dict) else {}
        if overlay.get("truncated"):
            st.warning(
                f"Geometry display was truncated to {overlay['shown_vertices']:,} vertices. "
                "Increase max geometry vertices to draw to show more."
            )
    elif kind == "matplotlib":
        st.pyplot(fig, width="stretch")
    else:
        st.error(f"Unknown cached plot kind: {kind}")
        return
    if result.get("sampling_note"):
        st.caption(result["sampling_note"])

    normalisation = result.get("normalisation_result")
    if isinstance(normalisation, HistogramNormalisationResult):
        bounds = result.get("normalisation_range")
        if normalisation.valid:
            interval = (
                f"[{bounds[0]:g}, {bounds[1]:g}]"
                if bounds is not None
                else "the nominal histogram range"
            )
            mode = result.get("histogram_flow_mode", "ignore")
            domain = (
                "including folded underflow/overflow"
                if mode == "fold"
                else "excluding underflow/overflow"
            )
            density_kind = (
                "Signed unit-integral density"
                if normalisation.signed_weights
                else "Unit-area density"
            )
            st.caption(
                f"{density_kind} over {interval} ({domain}); "
                f"normalisation sum of weights: {normalisation.denominator:.6g}. "
                "Original yields and sample statistics are unchanged."
            )
        else:
            st.caption("Unit-area normalisation unavailable; showing unnormalised bin yields.")

    for warning in result.get("warnings", []):
        st.warning(warning)

    color_clipping_result = result.get("color_clipping_result")
    if isinstance(color_clipping_result, ColorClippingResult):
        _show_color_clipping_result(color_clipping_result)

    flow_summary = result.get("histogram_flow_summary")
    if flow_summary is not None:
        st.markdown("#### Histogram flow", anchors=False)
        st.caption(
            f"Nominal range: [{flow_summary.lower:g}, {flow_summary.upper:g}] · "
            f"mode: {result.get('histogram_flow_mode', 'ignore')}."
        )
        rows = []
        for title, name in (
            ("Underflow", "underflow"),
            ("In range", "in_range"),
            ("Overflow", "overflow"),
        ):
            row = {"Region": title, "Entries": getattr(flow_summary, f"{name}_entries")}
            if flow_summary.weighted:
                row["Sum of weights"] = getattr(flow_summary, f"{name}_sumw")
                row["Sum of squared weights"] = getattr(flow_summary, f"{name}_sumw2")
            rows.append(row)
        render_dataframe(pd.DataFrame(rows))

    threshold_result = result.get("threshold_result")
    if isinstance(threshold_result, ThresholdResult):
        _show_threshold_result(threshold_result)

    quantile_result = result.get("quantile_result")
    if isinstance(quantile_result, QuantileResult):
        _show_quantile_result(quantile_result)

    fit_result = result.get("fit_result")
    if isinstance(fit_result, FitResult):
        st.markdown("#### Histogram fit", anchors=False)
        st.caption(fit_result.objective)
        formula = fit_model_formula(fit_result)
        if formula is None and fit_result.expression is not None:
            formula = ""  # the expression follows below, as entered
        if formula is not None:
            unit_area = isinstance(normalisation, HistogramNormalisationResult) and (
                normalisation.valid
            )
            model_help = _MODEL_FUNCTION_UNIT_AREA_HELP if unit_area else _MODEL_FUNCTION_HELP
            if result.get("fit_per_unit"):
                model_help = "The plotted curve shows the average of the function over each bin."
            st.caption(
                f"Model function: {formula}".rstrip(),
                help=model_help,
            )
        if result.get("histogram_flow_mode") == "fold":
            st.caption(
                "The fit uses only entries inside the histogram range; the underflow and "
                "overflow folded into the edge bins are drawn but not fitted."
            )
        if fit_result.expression is not None:
            st.code(fit_result.expression, language="text")
        if fit_result.success:
            rows = [
                {"Parameter": key, "Value": value, "Uncertainty": fit_result.uncertainties.get(key)}
                for key, value in fit_result.parameters.items()
            ]
            render_dataframe(pd.DataFrame(rows))
            label = (
                "Chi-squared"
                if fit_result.objective.startswith("Variance")
                else "Sum of squared residuals"
            )
            st.caption(
                f"{label}: {fit_result.statistic:.6g} · ndof: {fit_result.ndof} · fitted bins: {fit_result.bins_used}"
            )
            if fit_result.bins_excluded or fit_result.message != "Fit converged. ":
                st.caption(fit_result.message)
        else:
            st.warning(f"Histogram fit: {fit_result.message}")

    correlation_result = result.get("correlation_result")
    if isinstance(correlation_result, CorrelationResult):
        _show_correlation_result(correlation_result)

    preview = result.get("preview")
    if preview is not None and len(preview) > 0:
        st.markdown("#### Data preview", anchors=False)
        render_dataframe(preview)

    export = export_controls(export_prefix, kind, default_file_name=result["file_name"])
    download_name = safe_filename(export["file_name"])

    if kind == "plotly":
        st.download_button(
            "Download HTML",
            data=lambda: plotly_figure_html(fig),
            file_name=f"{download_name}.html",
            mime="text/html",
            key=f"{download_key}_download_html",
            on_click="ignore",
        )
        return

    export_dpi = int(export.get("export_dpi", DEFAULT_EXPORT_DPI))
    resolution_error = None
    try:
        validate_raster_resolution(fig, export_dpi)
    except InvalidPlotResolutionError as exc:
        resolution_error = str(exc)
        st.warning(resolution_error)
    code = result.get("code")
    png_column, pdf_column, *code_column = st.columns(3 if code is not None else 2)
    with png_column:
        st.download_button(
            "Download PNG",
            data=lambda: matplotlib_figure_bytes(fig, "png", dpi=export_dpi),
            file_name=f"{download_name}.png",
            mime="image/png",
            key=f"{download_key}_download_png",
            on_click="ignore",
            width="stretch",
            # PDF stays available: its text and vector lines do not depend on the DPI.
            disabled=resolution_error is not None,
        )
    with pdf_column:
        st.download_button(
            "Download PDF",
            data=lambda: matplotlib_figure_bytes(fig, "pdf", dpi=export_dpi),
            file_name=f"{download_name}.pdf",
            mime="application/pdf",
            key=f"{download_key}_download_pdf",
            on_click="ignore",
            width="stretch",
        )
    if code is not None:
        with code_column[0]:
            st.download_button(
                "Download plot code",
                data=code,
                file_name=f"{download_name}.py",
                mime="text/x-python",
                key=f"{download_key}_download_code",
                on_click="ignore",
                width="stretch",
            )


def color_clipping_summary(result: ColorClippingResult) -> str | None:
    """Return a concise description of actually clipped scatter colour values."""

    parts: list[str] = []
    if result.below_count > 0 and result.color_min is not None:
        noun = "point" if result.below_count == 1 else "points"
        text = f"{result.below_count} {noun} below color min {result.color_min:g}"
        if result.below_weight is not None:
            text += f" (sum of weights: {result.below_weight:g})"
        parts.append(text)
    if result.above_count > 0 and result.color_max is not None:
        noun = "point" if result.above_count == 1 else "points"
        text = f"{result.above_count} {noun} above color max {result.color_max:g}"
        if result.above_weight is not None:
            text += f" (sum of weights: {result.above_weight:g})"
        parts.append(text)
    return "Color clipping: " + " · ".join(parts) if parts else None


def _show_color_clipping_result(result: ColorClippingResult) -> None:
    summary = color_clipping_summary(result)
    if summary is not None:
        st.caption(summary)


def _show_threshold_result(result: ThresholdResult) -> None:
    """Display one cached threshold calculation next to the plot summary."""

    st.markdown("#### Threshold calculator", anchors=False)
    total_text = f"Selected values: {result.total_count}"
    if result.weighted:
        assert result.total_weight is not None
        total_text += f" · Total sum of weights: {result.total_weight:g}"
    st.caption(total_text)
    st.caption("Fractions use the full selected sample after cuts, including histogram flow.")
    rows: list[dict[str, object]] = [
        {
            "selection": f"x ≤ {result.threshold:g}",
            "count": result.below_count,
            "fraction": result.below_fraction,
        },
        {
            "selection": f"x > {result.threshold:g}",
            "count": result.above_count,
            "fraction": result.above_fraction,
        },
    ]
    if result.weighted:
        rows[0]["sum of weights"] = result.below_weight
        rows[1]["sum of weights"] = result.above_weight
        rows[0]["weighted fraction"] = rows[0].pop("fraction")
        rows[1]["weighted fraction"] = rows[1].pop("fraction")
    dataframe = pd.DataFrame(rows)
    render_dataframe(dataframe)

    if result.total_count == 0:
        st.warning("The selected sample is empty; threshold fractions are unavailable.")
    elif result.weighted and result.below_fraction is None:
        st.warning(
            "The total sum of weights is zero; weighted fractions are unavailable. "
            "Counts and signed sums of weights are still shown."
        )
    elif result.weighted and result.has_negative_weights:
        st.caption("Weighted fractions use signed sums of weights and may lie outside 0 to 1.")


def _show_quantile_result(result: QuantileResult) -> None:
    """Display one cached quantile calculation."""

    st.markdown("#### Quantile calculator", anchors=False)
    st.caption("Quantiles use the full selected sample after cuts, including histogram flow.")
    value_text = "unavailable" if result.value is None else f"{result.value:g}"
    dataframe = pd.DataFrame([{"percentile (%)": result.percentile, "quantile": value_text}])
    render_dataframe(dataframe)
    if result.total_count == 0:
        st.warning("The selected sample is empty; the quantile is unavailable.")
    elif result.weighted and result.has_negative_weights:
        st.warning(
            "Weighted quantiles are unavailable for signed weights because the signed "
            "cumulative weight is not a monotonic empirical distribution."
        )
    elif result.weighted and result.value is None:
        st.warning("The total non-negative weight is zero; the weighted quantile is unavailable.")


def _show_correlation_result(result: CorrelationResult) -> None:
    """Display pairwise statistics for the full filtered 2D-scatter sample."""

    st.markdown("#### Correlations", anchors=False)
    dataframe = pd.DataFrame(
        [
            {
                "Pearson r": result.pearson_r,
                "Spearman \u03c1": result.spearman_rho,
            }
        ]
    )
    render_dataframe(dataframe)


def collection_summary(field_info: list[FieldInfo], *, item_plural: str = "fields") -> pd.DataFrame:
    rows = []
    by_collection: dict[str, list[FieldInfo]] = {}
    for field in field_info:
        by_collection.setdefault(field.collection, []).append(field)
    for collection, items in sorted(by_collection.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        fields = ", ".join(item.field for item in items[:12])
        if len(items) > 12:
            fields += ", ..."
        rows.append(
            {
                "collection": collection,
                item_plural: len(items),
                f"example {item_plural}": fields,
            }
        )
    return pd.DataFrame(rows)


@overload
def local_absolute_path(path: str) -> str: ...
@overload
def local_absolute_path(path: SourcePath) -> SourcePath: ...
def local_absolute_path(path: SourcePath) -> SourcePath:
    """Return ``path`` made absolute unless it names a remote source.

    Exported plot scripts embed the ROOT path, so a path relative to the app's
    working directory would break when the script runs from elsewhere.
    """

    if not isinstance(path, str):
        return tuple(local_absolute_path(file) for file in path)
    return path if is_remote_source(path) else absolute_path(path)


UPLOAD_PATHS_KEY = "uploaded_file_paths"
# Byte limits keep stored names well below the common 255-byte filename limit.
_UPLOAD_STEM_BYTES = 100
_UPLOAD_SUFFIX_BYTES = 16
# 128 bits of SHA-256 keep accidental collisions between uploads negligible.
_UPLOAD_DIGEST_LENGTH = 32


class UploadStorageError(OSError):
    """An upload cannot be stored; the message is meant for the user."""


# Python silently ignores a TMPDIR that does not exist.
_CHOOSE_TMPDIR = (
    "set the environment variable `TMPDIR` to an existing folder of your own and restart the app."
)


def _upload_directory() -> Path:
    """Return a folder for uploads that only the current user can access.

    The temporary directory is often shared by all users of a machine. Another user
    could own a folder of the expected name, so owner and type are checked.
    """
    user = f"_{os.getuid()}" if hasattr(os, "getuid") else ""
    try:
        temporary = Path(tempfile.gettempdir())
    except OSError as exc:
        raise UploadStorageError(
            "The upload could not be stored, because no writable temporary directory was "
            f"found. Free some disk space, or {_CHOOSE_TMPDIR}"
        ) from exc
    directory = temporary / f"root_explorer_uploads{user}"
    try:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if user:
            status = directory.lstat()
            if not stat.S_ISDIR(status.st_mode) or status.st_uid != os.getuid():
                raise FileExistsError
            if stat.S_IMODE(status.st_mode) != 0o700:
                directory.chmod(0o700)
    except FileExistsError as exc:
        raise UploadStorageError(
            f"Uploads cannot be stored, because `{directory}` belongs to another user, is a "
            f"link or is not a folder. To use another place, {_CHOOSE_TMPDIR}"
        ) from exc
    except OSError as exc:
        raise _upload_failure(directory, exc) from exc
    return directory


def _upload_failure(directory: Path, exc: OSError) -> UploadStorageError:
    reason = exc.strerror or type(exc).__name__
    return UploadStorageError(f"The upload could not be stored in `{directory}`: {reason}.")


def store_uploaded_file(uploaded: UploadedFile) -> str:
    """Publish a content-addressed upload once, preserving its source identity.

    Streamlit supplies the same upload on every rerun. Rewriting it would change
    its mtime and invalidate every cached plot/ranking. Publish a complete file
    atomically so concurrent sessions cannot observe a partially written upload.
    The stored path is remembered per upload, so large files are hashed once.
    A failure raises :class:`UploadStorageError` with a message for the user.
    """
    file_id = getattr(uploaded, "file_id", None)
    stored_paths: dict[str, str] = st.session_state.setdefault(UPLOAD_PATHS_KEY, {})
    cached_path = stored_paths.get(file_id) if file_id is not None else None
    # A folder that lost its permissions is repaired or reported below.
    with contextlib.suppress(OSError):
        if cached_path is not None and Path(cached_path).is_file():
            return cached_path
    suffix = "." + "".join(c for c in Path(uploaded.name).suffix[1:] if c.isalnum())
    if suffix == "." or len(suffix.encode()) > _UPLOAD_SUFFIX_BYTES:
        suffix = ".root"
    data = uploaded.getbuffer()
    digest = hashlib.sha256(data).hexdigest()[:_UPLOAD_DIGEST_LENGTH]
    temp_dir = _upload_directory()
    stem = safe_filename(Path(uploaded.name).stem)
    stem = stem.encode()[:_UPLOAD_STEM_BYTES].decode(errors="ignore")
    path = temp_dir / f"{stem}_{digest}{suffix}"
    if not path.exists():
        temporary_path = None
        try:
            # Unlike NamedTemporaryFile (always 0600), mode 0666 lets the server's
            # umask decide the permissions, as for any other file it writes.
            temporary_path = temp_dir / f".{path.name}.{uuid.uuid4().hex}.tmp"
            descriptor = os.open(temporary_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
            with os.fdopen(descriptor, "wb") as temporary:
                temporary.write(data)
            try:
                os.link(temporary_path, path)
            except FileExistsError:
                # Another session has already published the identical upload.
                pass
            except OSError:
                # Some filesystems do not support hard links. Replacing is also
                # atomic and, for identical content, harmless if it races.
                os.replace(temporary_path, path)
        except OSError as exc:
            raise _upload_failure(temp_dir, exc) from exc
        finally:
            if temporary_path is not None:
                with contextlib.suppress(OSError):
                    temporary_path.unlink(missing_ok=True)
    if file_id is not None:
        stored_paths[file_id] = str(path)
    return str(path)
