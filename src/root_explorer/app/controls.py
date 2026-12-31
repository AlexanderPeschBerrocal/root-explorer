"""Streamlit controls for selecting variables and plot options."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, get_args

import streamlit as st

from ..analysis.arrays import reduction_can_lack_value
from ..analysis.precision import is_inexact_integer_bound
from ..config import DEFAULT_MAX_POINTS
from ..io.root import choose_default, split_collection
from ..io.source import code_span
from ..models import FieldInfo, FieldStructure, VariableSpec
from ..plotting.plots import (
    DEFAULT_EXPORT_DPI,
    MAX_EXPORT_DPI,
    ContourConfigurationError,
    parse_contour_levels,
    parse_optional_float,
)

if TYPE_CHECKING:
    from ..analysis.fitting import FitConfig

DEFAULT_STATIC_DISPLAY_DPI = 200
MAX_CUTS = 20
_SIDES = ("min", "max")
STATIC_EXPORT_DPI_OPTIONS = (150, DEFAULT_EXPORT_DPI, MAX_EXPORT_DPI)


def slider_or_number_input(
    label: str,
    min_value: Any,
    max_value: Any,
    value: Any,
    *,
    key: str,
    step: Any = None,
    help: str | None = None,
) -> Any:
    """Render a slider that a compact button can switch to a number input.

    The slider is the default. Switching copies the current value to the other
    widget, so the setting is preserved in both directions, and the chosen mode
    is remembered for the session. Both widgets use the same bounds and step.
    The slider keeps ``key``; the number input uses ``f"{key}_input"``.
    """

    mode_key = f"{key}_mode"
    input_key = f"{key}_input"
    typed = st.session_state.get(mode_key) == "number"

    def toggle_mode() -> None:
        # Runs before the next script run, while the visible widget still holds its value.
        if st.session_state.get(mode_key) == "number":
            st.session_state[key] = st.session_state[input_key]
            st.session_state[mode_key] = "slider"
        else:
            st.session_state[input_key] = st.session_state.get(key, value)
            st.session_state[mode_key] = "number"

    widget_column, button_column = st.columns([1, 0.1], vertical_alignment="bottom", gap="small")
    with widget_column:
        widget_key = input_key if typed else key
        # Keep the widget default constant on every render. Omitting it after
        # the first render resets the browser slider to its minimum even when
        # Python-side session state still holds the user's selection.
        widget = st.number_input if typed else st.slider
        result = widget(
            label,
            min_value=min_value,
            max_value=max_value,
            value=value,
            step=step,
            key=widget_key,
            help=help,
        )
    with button_column:
        st.button(
            "",
            icon=":material/linear_scale:" if typed else ":material/keyboard:",
            key=f"{key}_toggle",
            help="Use a slider" if typed else "Type a value",
            on_click=toggle_mode,
            type="tertiary",
        )
    return result


def field_structure_label(field: FieldInfo) -> str:
    """Return the compact structural badge text for one source field."""

    if field.structure == "regular" and field.fixed_shape:
        dimensions = "x".join(str(size) for size in field.fixed_shape)
        return f"fixed {dimensions}"
    return field.structure


def field_option_labels(field_info: Sequence[FieldInfo]) -> dict[str, str]:
    """Return name-first selector labels with structural and dtype badges."""

    labels: dict[str, str] = {}
    for field in field_info:
        badges = [field_structure_label(field)]
        if field.dtype not in {"unknown", "record"}:
            badges.append(field.dtype)
        labels[field.name] = f"{field.name}  " + " ".join(f"[{badge}]" for badge in badges)
    return labels


_FIELD_BADGES = re.compile(
    rf"  \[(?:{'|'.join(map(re.escape, get_args(FieldStructure)))}|fixed [\dx]+)\](?: \[[^\[\]]+\])?$"
)


def field_of_label(text: str) -> str:
    """Return the field name of a label from ``field_option_labels``."""

    return _FIELD_BADGES.sub("", text)


def restore_field_selections(fields: Sequence[str]) -> None:
    """Keep selected fields when the badges in the selectors change.

    The browser sends the label of a selected option. After the labels change, it can
    still send the old one, which Streamlit would replace by the default field.
    """

    for key, value in list(st.session_state.items()):
        if isinstance(value, str) and field_of_label(value) != value:
            name = field_of_label(value)
            if name in fields:
                st.session_state[key] = name


def rapidity_default(options: Sequence[str]) -> int | None:
    """Return the index of the branch that is most likely a rapidity, if there is one."""

    candidates = [
        option
        for option in options
        if split_collection(option)[1].casefold() == "y"
        or ("rapidity" in option.casefold() and "pseudorapidity" not in option.casefold())
    ]
    if not candidates:
        return None
    return list(options).index(candidates[choose_default(candidates, ["rapidity", "y"])])


def variable_selector(
    prefix: str,
    fields: list[str],
    preferred: Sequence[str],
    *,
    item_name: str,
    field_info: Sequence[FieldInfo] = (),
    show_field_details: bool = False,
    allow_event_reductions: bool = True,
    display_prefix: str | None = None,
) -> VariableSpec:
    display_prefix = display_prefix or prefix
    metadata_by_name = {field.name: field for field in field_info}
    option_labels = field_option_labels(field_info) if show_field_details else {}

    def format_field(field_name: str) -> str:
        return option_labels.get(field_name, field_name)

    mode_labels = {
        "branch": f"Direct {item_name} values: A",
        "absolute": "|A|",
        "multiplicity": "Multiplicity per event",
        "nth": "nth object per event",
        "sum": "Sum per event",
        "mean": "Mean per event",
        "max": "Max per event",
        "min": "Min per event",
        "sum_ab": "A + B",
        "difference": "A - B",
        "ratio": "A / B",
        "product": "A * B",
        "magnitude_3d": "sqrt(A² + B² + C²)",
        "r_xy": "r = sqrt(x² + y²)",
        "phi_xy": "phi = atan2(y, x)",
        "eta_xyz": "eta = asinh(z / sqrt(x²+y²))",
        "energy_massless": "Energy (massless)",
        "energy_massive": "Energy (with mass)",
        "invariant_mass": "Invariant mass (single particle)",
        "delta_phi": "delta phi",
        "delta_eta": "delta eta",
        "delta_r": "delta R",
    }
    if not allow_event_reductions:
        for mode in [
            "multiplicity",
            "nth",
            "sum",
            "mean",
            "max",
            "min",
        ]:
            mode_labels.pop(mode)

    mode = st.selectbox(
        f"{display_prefix}: variable type",
        list(mode_labels),
        format_func=mode_labels.__getitem__,
        key=f"{prefix}_mode",
    )
    options = fields

    if mode in {"branch", "multiplicity", "nth", "sum", "mean", "max", "min"}:
        branch = st.selectbox(
            f"{display_prefix}: {item_name}",
            options,
            index=choose_default(options, preferred),
            format_func=format_field,
            key=f"{prefix}_branch",
        )
        index = 0
        if mode == "nth":
            index = st.number_input(
                f"{display_prefix}: object index",
                min_value=0,
                max_value=1000,
                value=0,
                step=1,
                key=f"{prefix}_index",
            )
        if show_field_details and mode in {"multiplicity", "nth", "sum", "mean", "max", "min"}:
            source = metadata_by_name.get(branch)
            if source is not None:
                st.caption(
                    "Result: one event-level scalar per event from "
                    f"[{field_structure_label(source)}] [{source.dtype}] input."
                )
        return VariableSpec(mode=mode, branch=branch, index=int(index))

    if mode == "absolute":
        a = st.selectbox(
            f"{display_prefix}: A",
            options,
            index=choose_default(options, preferred),
            format_func=format_field,
            key=f"{prefix}_a",
        )
        return VariableSpec(mode=mode, branch_a=a)

    if mode in {"r_xy", "phi_xy", "ratio", "difference", "sum_ab", "product"}:
        field_labels = {
            "r_xy": ("x", "y"),
            "phi_xy": ("x", "y"),
            "ratio": ("A", "B"),
            "difference": ("A", "B"),
            "sum_ab": ("A", "B"),
            "product": ("A", "B"),
        }
        label_a, label_b = field_labels[mode]

        a = st.selectbox(
            f"{display_prefix}: {label_a}",
            options,
            index=choose_default(options, preferred),
            format_func=format_field,
            key=f"{prefix}_a",
        )
        b = st.selectbox(
            f"{display_prefix}: {label_b}",
            options,
            index=min(1, len(options) - 1),
            format_func=format_field,
            key=f"{prefix}_b",
        )
        return VariableSpec(mode=mode, branch_a=a, branch_b=b)

    if mode == "eta_xyz":
        a = st.selectbox(
            f"{display_prefix}: x",
            options,
            index=choose_default(options, ["x", "px"]),
            format_func=format_field,
            key=f"{prefix}_x",
        )
        b = st.selectbox(
            f"{display_prefix}: y",
            options,
            index=choose_default(options, ["y", "py"]),
            format_func=format_field,
            key=f"{prefix}_y",
        )
        c = st.selectbox(
            f"{display_prefix}: z",
            options,
            index=choose_default(options, ["z", "pz"]),
            format_func=format_field,
            key=f"{prefix}_z",
        )
        return VariableSpec(mode=mode, branch_a=a, branch_b=b, branch_c=c)

    if mode == "magnitude_3d":
        a = st.selectbox(
            f"{display_prefix}: A",
            options,
            index=choose_default(options, ["px", "x"]),
            format_func=format_field,
            key=f"{prefix}_a",
        )
        b = st.selectbox(
            f"{display_prefix}: B",
            options,
            index=choose_default(options, ["py", "y"]),
            format_func=format_field,
            key=f"{prefix}_b",
        )
        c = st.selectbox(
            f"{display_prefix}: C",
            options,
            index=choose_default(options, ["pz", "z"]),
            format_func=format_field,
            key=f"{prefix}_c",
        )
        return VariableSpec(mode=mode, branch_a=a, branch_b=b, branch_c=c)

    if mode in {"energy_massless", "energy_massive"}:
        pt = st.selectbox(
            f"{display_prefix}: pT",
            options,
            index=choose_default(options, ["pt"]),
            format_func=format_field,
            key=f"{prefix}_pt",
        )
        longitudinal_labels = {"eta": "eta (pseudorapidity)", "y": "y (rapidity)"}
        longitudinal_kind = st.selectbox(
            f"{display_prefix}: longitudinal coordinate",
            list(longitudinal_labels),
            format_func=longitudinal_labels.__getitem__,
            key=f"{prefix}_longitudinal_kind",
        )
        longitudinal_default = (
            choose_default(options, ["eta"])
            if longitudinal_kind == "eta"
            else rapidity_default(options)
        )
        longitudinal = st.selectbox(
            f"{display_prefix}: {longitudinal_kind}",
            options,
            index=longitudinal_default or 0,
            format_func=format_field,
            # One key per coordinate: a shared key would keep the eta branch for y.
            key=f"{prefix}_longitudinal_{longitudinal_kind}",
        )
        if longitudinal_default is None:
            st.caption("No branch name looks like a rapidity. Check the selected branch.")
        mass = None
        if mode == "energy_massive":
            mass = st.selectbox(
                f"{display_prefix}: mass",
                options,
                index=choose_default(options, ["mass", "m"]),
                format_func=format_field,
                key=f"{prefix}_mass",
            )
        return VariableSpec(
            mode=mode,
            branch_a=pt,
            branch_b=longitudinal,
            branch_c=mass,
            longitudinal_kind=longitudinal_kind,
        )

    if mode == "invariant_mass":
        branches = []
        for component, preferred_components in [
            ("E", ["energy", "E"]),
            ("px", ["px"]),
            ("py", ["py"]),
            ("pz", ["pz"]),
        ]:
            branches.append(
                st.selectbox(
                    f"{display_prefix}: {component}",
                    options,
                    index=choose_default(options, preferred_components),
                    format_func=format_field,
                    key=f"{prefix}_{component.lower()}",
                )
            )
        return VariableSpec(
            mode=mode,
            branch_a=branches[0],
            branch_b=branches[1],
            branch_c=branches[2],
            branch_d=branches[3],
        )

    if mode == "delta_phi":
        a = st.selectbox(
            f"{display_prefix}: phi 1",
            options,
            index=choose_default(options, ["phi"]),
            format_func=format_field,
            key=f"{prefix}_phi1",
        )
        b = st.selectbox(
            f"{display_prefix}: phi 2",
            options,
            index=choose_default(options, ["phi"]),
            format_func=format_field,
            key=f"{prefix}_phi2",
        )
        return VariableSpec(mode=mode, branch_a=a, branch_b=b)

    if mode == "delta_eta":
        a = st.selectbox(
            f"{display_prefix}: eta 1",
            options,
            index=choose_default(options, ["eta"]),
            format_func=format_field,
            key=f"{prefix}_eta1",
        )
        b = st.selectbox(
            f"{display_prefix}: eta 2",
            options,
            index=choose_default(options, ["eta"]),
            format_func=format_field,
            key=f"{prefix}_eta2",
        )
        return VariableSpec(mode=mode, branch_a=a, branch_b=b)

    if mode == "delta_r":
        a = st.selectbox(
            f"{display_prefix}: eta 1",
            options,
            index=choose_default(options, ["eta"]),
            format_func=format_field,
            key=f"{prefix}_eta1",
        )
        b = st.selectbox(
            f"{display_prefix}: phi 1",
            options,
            index=choose_default(options, ["phi"]),
            format_func=format_field,
            key=f"{prefix}_phi1",
        )
        c = st.selectbox(
            f"{display_prefix}: eta 2",
            options,
            index=choose_default(options, ["eta"]),
            format_func=format_field,
            key=f"{prefix}_eta2",
        )
        d = st.selectbox(
            f"{display_prefix}: phi 2",
            options,
            index=choose_default(options, ["phi"]),
            format_func=format_field,
            key=f"{prefix}_phi2",
        )
        return VariableSpec(mode=mode, branch_a=a, branch_b=b, branch_c=c, branch_d=d)

    raise RuntimeError("Unreachable variable selector state.")


PLOT_TYPES = ["1D histogram", "2D histogram", "2D scatter", "3D scatter interactive"]
COLOR_SCALES = ["Viridis", "Plasma", "Inferno", "Magma", "Cividis", "Greys", "Coolwarm"]


def empty_collection_caption(
    spec: VariableSpec, field_info: Sequence[FieldInfo], *, role: str
) -> None:
    """Explain that a colour or cut reduction has no value for some events.

    Such events are excluded by the shared finite-value mask, which is expected
    for a cut but easily overlooked when the reduction only colours the points.
    """

    if not reduction_can_lack_value(spec):
        return
    source = next((field for field in field_info if field.name == spec.branch), None)
    # A scalar branch is its own mean, max and min; only a later nth index is missing.
    is_scalar = source is not None and source.structure == "scalar"
    if is_scalar and (spec.mode != "nth" or spec.index == 0):
        return
    if spec.mode == "nth":
        missing = (
            f"Events without an object at index {spec.index}, or with a missing value there, "
            "have no value"
        )
    else:
        missing = f"Events without any value in the collection have no {spec.mode}"
    effect = "their objects are not plotted" if role == "colour" else "they fail this cut"
    st.caption(f"{missing}, so {effect}.")


def color_scale_controls(
    prefix: str,
    suffix: str = "",
    *,
    log_style_key: str | None = None,
    log_widget_key: str | None = None,
    limit_suffix: str | None = None,
) -> dict[str, Any]:
    """Render the colour map, optional log scale and colour-limit controls.

    Shared by 2D histograms, persisted 2D histograms and coloured scatter plots
    so that equivalent colour settings look and behave identically. ``limit_suffix``
    replaces ``suffix`` in the keys of the colour limits, so that these can belong to
    one object while the colour map is shared.
    """

    limit_suffix = suffix if limit_suffix is None else limit_suffix
    style: dict[str, Any] = {}
    style["colorscale"] = st.selectbox(
        "Colour map", COLOR_SCALES, key=f"{prefix}_colorscale{suffix}"
    )
    style["reverse_colorscale"] = st.checkbox(
        "Reverse colour map", key=f"{prefix}_reverse_colorscale{suffix}"
    )
    if log_style_key is not None:
        style[log_style_key] = st.checkbox(
            "Log colour scale",
            value=False,
            key=log_widget_key or f"{prefix}_{log_style_key}{suffix}",
        )
    min_column, max_column = st.columns(2)
    with min_column:
        style["color_min_text"] = st.text_input(
            "Colour minimum",
            value="",
            key=f"{prefix}_color_min{limit_suffix}",
            placeholder="Automatic",
        )
    with max_column:
        style["color_max_text"] = st.text_input(
            "Colour maximum",
            value="",
            key=f"{prefix}_color_max{limit_suffix}",
            placeholder="Automatic",
        )
    return style


def needs_y_variable(plot_type: str) -> bool:
    return plot_type in {"2D histogram", "2D scatter", "3D scatter interactive"}


def needs_z_variable(plot_type: str) -> bool:
    return plot_type == "3D scatter interactive"


def supports_point_color(plot_type: str) -> bool:
    return plot_type in {"2D scatter", "3D scatter interactive"}


def supports_histogram_weights(plot_type: str) -> bool:
    return plot_type in {"1D histogram", "2D histogram"}


def histogram_weight_selector(
    prefix: str,
    plot_type: str,
    fields: list[str],
    *,
    item_name: str,
    field_info: Sequence[FieldInfo] = (),
    show_field_details: bool = False,
) -> str | None:
    if not supports_histogram_weights(plot_type):
        return None
    weights_key, branch_key = f"{prefix}_use_weights", f"{prefix}_weight_branch"
    notice_key = f"{prefix}_notice_weights"
    if st.session_state.get(weights_key):
        st.session_state.pop(notice_key, None)
        branch = field_of_label(st.session_state.get(branch_key) or "")
        if branch and branch not in fields:
            # Otherwise another branch would silently be used as weight.
            st.session_state[weights_key] = False
            st.session_state[notice_key] = branch
    use_weights = st.checkbox("Use weights", value=False, key=weights_key)
    if not use_weights:
        missing = st.session_state.get(notice_key)
        if missing is not None and missing not in fields:
            st.warning(
                "**Use weights** was switched off, because the selected data do not offer the "
                f"{item_name} {code_span(missing)}."
            )
        return None
    option_labels = field_option_labels(field_info) if show_field_details else {}
    return st.selectbox(
        f"Weight {item_name}",
        fields,
        index=choose_default(fields, ["weight", "genWeight", "eventWeight"]),
        format_func=lambda field_name: option_labels.get(field_name, field_name),
        key=branch_key,
    )


def _parse_fit_number(text: str, label: str, *, allow_infinite: bool = False) -> float | None:
    """Parse an optional fit setting, warning inline about invalid text.

    Invalid text becomes NaN, which the fit rejects with its own message, so a
    mistyped setting can never silently fall back to an automatic value.
    """

    if not text.strip():
        return None
    value = parse_optional_float(text)
    if value is None or math.isnan(value) or (not allow_infinite and not math.isfinite(value)):
        requirement = "a number" if allow_infinite else "a finite number"
        st.warning(f"{label} must be {requirement}. Correct it before plotting.")
        return float("nan")
    return value


def fit_controls(
    prefix: str, plot_type: str, *, default_use_variances: bool = False
) -> FitConfig | None:
    """Configure a binned least-squares fit for a 1D histogram."""
    if plot_type != "1D histogram":
        return None
    from ..analysis.fit_expressions import discover_fit_parameters
    from ..analysis.fitting import FIT_MODELS, FitConfig

    if not st.checkbox("Enable fit", value=False, key=f"{prefix}_fit_enabled"):
        return None
    model = st.selectbox("Fit model", [*FIT_MODELS, "Custom expression"], key=f"{prefix}_fit_model")
    expression = None
    names = FIT_MODELS.get(model, ())
    if model == "Custom expression":
        expression = st.text_input(
            "Mathematical expression",
            value="A * exp(-0.5 * ((x - mu) / sigma)**2) + c",
            key=f"{prefix}_fit_expression",
            help="Use x, numeric constants, arithmetic, and whitelisted mathematical functions.",
        )
        try:
            names = discover_fit_parameters(expression)
            st.caption("Discovered parameters: " + ", ".join(names))
        except ValueError as exc:
            st.warning(f"Invalid custom fit expression: {exc}")
            names = ()
    variances_key = f"{prefix}_fit_variances"
    default_key = f"{variances_key}_default"
    previous_default = st.session_state.get(default_key)
    # A keyed checkbox ignores later changes to its default. Follow the weight
    # selection unless the user changed the checkbox themselves.
    if variances_key not in st.session_state or (
        default_use_variances != previous_default
        and st.session_state[variances_key] == previous_default
    ):
        st.session_state[variances_key] = default_use_variances
    st.session_state[default_key] = default_use_variances
    use_variances = st.checkbox(
        "Use stored bin variances (weighted least squares)",
        key=variances_key,
        help=(
            "Weight each bin by its stored variance, sum(w²). A stored count histogram without "
            "Sumw2 uses ROOT's default √N errors, which assume unweighted counts. When "
            "disabled, all selected bins receive equal weight."
        ),
    )
    range_enabled = st.checkbox("Custom fit range", key=f"{prefix}_fit_range_enabled")
    fit_range: tuple[float | None, float | None] = (None, None)
    if range_enabled:
        left, right = st.columns(2)
        with left:
            minimum = st.text_input("Fit minimum", key=f"{prefix}_fit_min", placeholder="Automatic")
        with right:
            maximum = st.text_input("Fit maximum", key=f"{prefix}_fit_max", placeholder="Automatic")

        fit_range = (
            _parse_fit_number(minimum, "Fit minimum"),
            _parse_fit_number(maximum, "Fit maximum"),
        )

    initial = {}
    bounds = {}
    if model == "Custom expression" or st.checkbox(
        "Override initial parameters and bounds", key=f"{prefix}_fit_override"
    ):
        st.caption(
            "Leave fields blank for initial values estimated from the histogram and default bounds."
        )
        for name in names:
            cols = st.columns(4)
            cols[0].markdown(f"**{name}**")
            fields = []
            for col, suffix in zip(cols[1:], ("initial", "lower", "upper"), strict=True):
                with col:
                    value = st.text_input(
                        suffix,
                        key=f"{prefix}_fit_{model}_{name}_{suffix}",
                        label_visibility="collapsed",
                        placeholder=suffix.capitalize(),
                    )
                fields.append(value)
            values = [
                _parse_fit_number(fields[0], f"{name} initial value"),
                # Infinite bounds are valid and remove a bound, whereas a blank field
                # keeps the model's default bound on that side.
                _parse_fit_number(fields[1], f"{name} lower bound", allow_infinite=True),
                _parse_fit_number(fields[2], f"{name} upper bound", allow_infinite=True),
            ]
            if values[0] is not None:
                initial[name] = values[0]
            if values[1] is not None or values[2] is not None:
                bounds[name] = (values[1], values[2])
    return FitConfig(
        model,
        fit_range=fit_range,
        initial_values=initial,
        bounds=bounds,
        use_variances=use_variances,
        expression=expression,
    )


def distribution_calculator_controls(
    prefix: str, plot_type: str
) -> tuple[float | None, float | None]:
    """Return an optional threshold or quantile percentile for a 1D histogram."""

    if plot_type != "1D histogram":
        return None, None
    enabled = st.checkbox(
        "Calculate threshold / quantile",
        value=False,
        key=f"{prefix}_distribution_enabled",
        help="Uses every selected observation after cuts, including histogram underflow and overflow.",
    )
    if not enabled:
        return None, None
    st.caption(
        "Uses the full selected sample after cuts, including values outside the histogram "
        "range. Histogram flow settings do not change these calculations."
    )
    mode = st.selectbox(
        "Calculator mode",
        ["Threshold", "Quantile"],
        key=f"{prefix}_distribution_mode",
    )
    if mode == "Threshold":
        threshold = st.number_input(
            "Threshold", value=0.0, format="%.6g", key=f"{prefix}_threshold"
        )
        return float(threshold), None
    percentile = st.number_input(
        "Quantile percentile (%)",
        min_value=0.0,
        max_value=100.0,
        value=50.0,
        step=1.0,
        format="%.6g",
        key=f"{prefix}_quantile_percentile",
    )
    return None, float(percentile)


def _missing_cut_branches(cut_key: str, fields: Sequence[str]) -> list[str]:
    """Return the branches selected for a cut that the current data do not have.

    Streamlit keeps a selection until its widget is drawn again, and then replaces
    it by the default if it is no longer an option.
    """

    other_settings = {f"{cut_key}_{name}" for name in ("mode", "longitudinal_kind", "min", "max")}
    selected = [
        field_of_label(value)
        for key, value in st.session_state.items()
        if str(key).startswith(f"{cut_key}_")
        and key not in other_settings
        and isinstance(value, str)
    ]
    return sorted(set(selected) - set(fields))


def _remove_cuts_on_missing_branches(
    prefix: str, n_cuts: int, fields: Sequence[str], item_name: str
) -> set[int]:
    """Clear the limits of cuts whose branch is missing, and return the inactive cuts.

    The limits must not apply to another branch. Even without limits, a cut drops the
    missing values of its branch, so it stays inactive until the user enters limits.
    """

    inactive = set()
    for i in range(MAX_CUTS):
        cut_key, notice_key = f"{prefix}_cut_{i}", f"{prefix}_notice_cut_{i}"
        limits = [str(st.session_state.get(f"{cut_key}_{side}", "")).strip() for side in _SIDES]
        missing = _missing_cut_branches(cut_key, fields) if i < n_cuts else []
        if missing and (any(limits) or notice_key not in st.session_state):
            old = ", ".join(
                f"{side}imum {code_span(limit)}"
                for side, limit in zip(_SIDES, limits, strict=True)
                if limit
            )
            for side in _SIDES:
                st.session_state[f"{cut_key}_{side}"] = ""
            # The message stays until the user reacts, so it must remain true if the
            # first data are selected again.
            st.session_state[notice_key] = (
                f"Cut {i + 1}{f' ({old})' if old else ''} was removed when you selected data "
                f"that do not offer the {item_name} {' and '.join(map(code_span, missing))}. "
                "Enter limits to use it again."
            )
        elif i >= n_cuts or any(limits):
            # The user removed the cut or entered new limits.
            st.session_state.pop(notice_key, None)
        if notice_key in st.session_state:
            st.warning(st.session_state[notice_key])
            inactive.add(i)
    return inactive


def range_cut_controls(
    prefix: str,
    fields: list[str],
    *,
    item_name: str,
    field_info: Sequence[FieldInfo] = (),
    show_field_details: bool = False,
    allow_event_reductions: bool = True,
) -> tuple[list[VariableSpec], list[tuple[float | None, float | None]]]:
    st.markdown("### Cuts", anchors=False)
    n_cuts = st.number_input(
        "Number of cuts",
        min_value=0,
        max_value=MAX_CUTS,
        value=0,
        step=1,
        key=f"{prefix}_n_cuts",
        help="Leave the minimum empty for no lower bound, and leave the maximum empty for no upper bound.",
    )
    inactive = _remove_cuts_on_missing_branches(prefix, int(n_cuts), fields, item_name)
    cut_specs: list[VariableSpec] = []
    cut_bounds: list[tuple[float | None, float | None]] = []
    for i in range(int(n_cuts)):
        with st.expander(f"Cut {i + 1}", expanded=i < 3):
            cut_spec = variable_selector(
                f"{prefix}_cut_{i}",
                fields,
                ["pt", "eta", "mass"],
                item_name=item_name,
                field_info=field_info,
                show_field_details=show_field_details,
                allow_event_reductions=allow_event_reductions,
                display_prefix=f"cut_{i + 1}",
            )
            empty_collection_caption(cut_spec, field_info, role="cut")
            lo = st.text_input(
                f"Cut {i + 1} minimum",
                value="",
                key=f"{prefix}_cut_{i}_min",
                placeholder="No lower bound",
            )
            hi = st.text_input(
                f"Cut {i + 1} maximum",
                value="",
                key=f"{prefix}_cut_{i}_max",
                placeholder="No upper bound",
            )
            lo_value = parse_optional_float(lo)
            hi_value = parse_optional_float(hi)
            # inf and -inf are valid open bounds; unparseable text and nan are not.
            if str(lo).strip() and (lo_value is None or math.isnan(lo_value)):
                st.warning(f"Cut {i + 1} minimum must be a number. Correct it before plotting.")
                lo_value = float("nan")
            if str(hi).strip() and (hi_value is None or math.isnan(hi_value)):
                st.warning(f"Cut {i + 1} maximum must be a number. Correct it before plotting.")
                hi_value = float("nan")
            for name, text, value in (("minimum", lo, lo_value), ("maximum", hi, hi_value)):
                if value is not None and is_inexact_integer_bound(text):
                    st.warning(
                        f"Cut {i + 1} {name} {str(text).strip()} is beyond 2⁵³ and is used as "
                        f"{value:.17g}, the nearest floating-point value. See Numeric "
                        "precision in the user guide."
                    )
            if i not in inactive:
                cut_specs.append(cut_spec)
                cut_bounds.append((lo_value, hi_value))
    return cut_specs, cut_bounds


def histogram_analysis_controls(
    prefix: str,
    plot_type: str,
    *,
    default_bins: int = 100,
) -> dict[str, Any]:
    """Configure the calculation of 1D and 2D histograms, not their presentation."""

    if not supports_histogram_weights(plot_type):
        return {}

    style: dict[str, Any] = {}
    if plot_type == "1D histogram":
        style["manual_histogram_limits"] = st.checkbox(
            "Custom histogram range and flow handling",
            value=False,
            key=f"{prefix}_manual_histogram_limits",
        )
        style["hist_x_min_text"] = ""
        style["hist_x_max_text"] = ""
        style["hist_flow_mode"] = "ignore"
        if style["manual_histogram_limits"]:
            st.caption(
                "Set histogram bin edges and choose how observations outside them are handled. "
                "Leave either bound blank for its automatic value; both blank retains "
                "automatic binning. Statistical calculators still use the full selected sample."
            )
            hmin_col, hmax_col = st.columns(2)
            with hmin_col:
                style["hist_x_min_text"] = st.text_input(
                    "Histogram minimum", key=f"{prefix}_hist_x_min", placeholder="Automatic"
                )
            with hmax_col:
                style["hist_x_max_text"] = st.text_input(
                    "Histogram maximum", key=f"{prefix}_hist_x_max", placeholder="Automatic"
                )
            style["hist_flow_mode"] = st.selectbox(
                "Underflow / overflow",
                ["ignore", "fold", "separate"],
                format_func=lambda value: {
                    "ignore": "Ignore (report separately)",
                    "fold": "Fold into edge bins",
                    "separate": "Show separate bins",
                }[value],
                key=f"{prefix}_hist_flow_mode",
            )
        style["bins_x"] = slider_or_number_input("Bins", 5, 500, default_bins, key=f"{prefix}_bins")
        separate_flow = (
            style["manual_histogram_limits"]
            and style["hist_flow_mode"] == "separate"
            and bool(style["hist_x_min_text"].strip() or style["hist_x_max_text"].strip())
        )
        # Clear the widget value before creating it; disabled Streamlit checkboxes
        # otherwise retain a stale, visually checked session-state value.
        if separate_flow:
            st.session_state[f"{prefix}_normalise_unit_area"] = False
        normalise_requested = st.checkbox(
            "Normalise to unit area",
            value=False,
            key=f"{prefix}_normalise_unit_area",
            disabled=separate_flow,
            help=(
                "Display a density: the sum of (bin height times bin width) is one. "
                "Only nominal bins contribute in Ignore mode; folded flow is included in Fold mode."
            ),
        )
        style["normalise_unit_area"] = bool(normalise_requested and not separate_flow)
        if separate_flow:
            st.caption(
                "Unit-area density cannot include separate underflow/overflow categories "
                "because they have no finite bin widths. Choose Ignore or Fold."
            )
    else:
        style["bins_x"] = slider_or_number_input(
            "X bins", 5, 500, default_bins, key=f"{prefix}_bins_x"
        )
        style["bins_y"] = slider_or_number_input(
            "Y bins", 5, 500, default_bins, key=f"{prefix}_bins_y"
        )

    style["show_kde"] = st.checkbox("Show KDE", value=False, key=f"{prefix}_show_kde")
    style["kde_bandwidth"] = "scott"
    style["kde_custom_factor"] = 1.0
    if style["show_kde"]:
        bandwidth_label = st.selectbox(
            "KDE bandwidth",
            ["Scott", "Silverman", "Custom factor"],
            key=f"{prefix}_kde_bandwidth",
            help=(
                "KDE construction uses at most 5,000 deterministically selected points "
                "to keep large plots responsive."
            ),
        )
        style["kde_bandwidth"] = bandwidth_label.casefold().split()[0]
        if style["kde_bandwidth"] == "custom":
            style["kde_custom_factor"] = st.number_input(
                "KDE bandwidth factor",
                min_value=0.001,
                value=1.0,
                step=0.1,
                format="%.3f",
                key=f"{prefix}_kde_custom_factor",
            )

    if plot_type == "2D histogram":
        style["show_contours"] = st.checkbox(
            "Show contours", value=False, key=f"{prefix}_show_contours"
        )
        style["contour_levels"] = []
        if style["show_contours"]:
            contour_text = st.text_input(
                "Contour levels (%)",
                value="68, 95, 99",
                key=f"{prefix}_contour_levels",
                help="Highest-density regions enclosing these percentages of the histogram content.",
            )
            try:
                style["contour_levels"] = parse_contour_levels(contour_text)
            except ContourConfigurationError as exc:
                style["show_contours"] = False
                st.warning(str(exc))

    return style


def plot_style_controls(
    prefix: str,
    plot_type: str,
    *,
    color_enabled: bool = False,
    default_marker_size_2d: float = 2.0,
    default_marker_size_3d: float = 2.5,
    default_opacity_2d: float = 0.45,
    default_opacity_3d: float = 0.65,
    default_equal_aspect: bool = False,
) -> dict[str, Any]:
    """Show only the style settings relevant to the selected plot type."""

    style: dict[str, Any] = {}

    if plot_type in {"1D histogram", "2D histogram", "2D scatter"}:
        style["fig_width"] = slider_or_number_input(
            "Figure width",
            4.0,
            16.0,
            8.0,
            key=f"{prefix}_fig_width",
            help=f"Static previews are rendered at {DEFAULT_STATIC_DISPLAY_DPI} DPI.",
        )
        style["fig_height"] = slider_or_number_input(
            "Figure height", 3.0, 12.0, 6.0, key=f"{prefix}_fig_height"
        )
        style["display_dpi"] = DEFAULT_STATIC_DISPLAY_DPI
        style["log_x"] = st.checkbox("Log x-axis", value=False, key=f"{prefix}_log_x")
        style["log_y"] = st.checkbox("Log y-axis", value=False, key=f"{prefix}_log_y")
        style["manual_axis_limits"] = st.checkbox(
            "Manual plot limits", value=False, key=f"{prefix}_manual_axis_limits"
        )
        style["x_min_text"] = ""
        style["x_max_text"] = ""
        style["y_min_text"] = ""
        style["y_max_text"] = ""
        if style["manual_axis_limits"]:
            st.caption("Leave a bound blank to use the automatic limit for that side.")
            x_min_column, x_max_column = st.columns(2)
            with x_min_column:
                style["x_min_text"] = st.text_input(
                    "X minimum", value="", key=f"{prefix}_x_min", placeholder="Automatic"
                )
            with x_max_column:
                style["x_max_text"] = st.text_input(
                    "X maximum", value="", key=f"{prefix}_x_max", placeholder="Automatic"
                )
            y_min_column, y_max_column = st.columns(2)
            with y_min_column:
                style["y_min_text"] = st.text_input(
                    "Y minimum", value="", key=f"{prefix}_y_min", placeholder="Automatic"
                )
            with y_max_column:
                style["y_max_text"] = st.text_input(
                    "Y maximum", value="", key=f"{prefix}_y_max", placeholder="Automatic"
                )

    if plot_type == "1D histogram":
        style["grid"] = st.checkbox("Grid", value=True, key=f"{prefix}_grid")

    elif plot_type == "2D histogram":
        style.update(
            color_scale_controls(
                prefix, "_hist2d", log_style_key="log_z", log_widget_key=f"{prefix}_log_z"
            )
        )
        style["equal_aspect"] = st.checkbox(
            "Equal aspect", value=default_equal_aspect, key=f"{prefix}_equal_aspect"
        )
        style["grid"] = st.checkbox("Grid", value=True, key=f"{prefix}_grid")

    elif plot_type == "2D scatter":
        style["marker_size_2d"] = slider_or_number_input(
            "Marker size", 0.2, 50.0, default_marker_size_2d, key=f"{prefix}_marker_size_2d"
        )
        style["opacity_2d"] = slider_or_number_input(
            "Marker opacity", 0.05, 1.0, default_opacity_2d, key=f"{prefix}_opacity_2d"
        )
        style["max_points"] = st.number_input(
            "Maximum scatter points",
            min_value=1_000,
            max_value=10_000_000,
            value=DEFAULT_MAX_POINTS,
            step=10_000,
            key=f"{prefix}_max_points_2d",
        )
        if color_enabled:
            style.update(color_scale_controls(prefix, "_2d", log_style_key="log_color"))
        style["equal_aspect"] = st.checkbox(
            "Equal aspect", value=default_equal_aspect, key=f"{prefix}_equal_aspect"
        )
        style["grid"] = st.checkbox("Grid", value=True, key=f"{prefix}_grid")

    elif plot_type == "3D scatter interactive":
        style["marker_size_3d"] = slider_or_number_input(
            "Marker size", 1.0, 20.0, default_marker_size_3d, key=f"{prefix}_marker_size_3d"
        )
        style["opacity_3d"] = slider_or_number_input(
            "Marker opacity", 0.05, 1.0, default_opacity_3d, key=f"{prefix}_opacity_3d"
        )
        style["max_points"] = st.number_input(
            "Maximum scatter points",
            min_value=1_000,
            max_value=10_000_000,
            value=DEFAULT_MAX_POINTS,
            step=10_000,
            key=f"{prefix}_max_points_3d",
        )
        style["aspectmode"] = st.selectbox(
            "Aspect mode", ["data", "cube", "auto"], key=f"{prefix}_aspectmode"
        )
        if color_enabled:
            style.update(color_scale_controls(prefix, "_3d"))

    return style


def label_controls(
    prefix: str, plot_type: str, *, default_title: str = "", has_colorbar: bool = False
) -> dict[str, Any]:
    controls = {
        "title": st.text_input("Title", value=default_title, key=f"{prefix}_title"),
        "custom_x": st.text_input("X-axis label override", value="", key=f"{prefix}_custom_x"),
        "custom_y": st.text_input("Y-axis label override", value="", key=f"{prefix}_custom_y"),
        "custom_z": "",
        "custom_colorbar": "",
    }
    if needs_z_variable(plot_type):
        controls["custom_z"] = st.text_input(
            "Z-axis label override", value="", key=f"{prefix}_custom_z"
        )
    if has_colorbar and plot_type in {"2D histogram", "2D scatter", "3D scatter interactive"}:
        controls["custom_colorbar"] = st.text_input(
            "Colour-bar label override", value="", key=f"{prefix}_custom_colorbar"
        )
    return controls


def export_controls(prefix: str, plot_kind: str, *, default_file_name: str) -> dict[str, Any]:
    """Render the download settings beneath an already-generated plot."""

    st.markdown("### Export", anchors=False)
    controls: dict[str, Any] = {}
    key = f"{prefix}_file_name"
    default_key = f"{key}_default"
    previous_default = st.session_state.get(default_key)
    # A keyed widget ignores later changes to its default, e.g. the event number
    # of a new event plot. Follow the default unless the user edited the name.
    if key not in st.session_state or (
        default_file_name != previous_default and st.session_state[key] == previous_default
    ):
        st.session_state[key] = default_file_name
    st.session_state[default_key] = default_file_name
    controls["file_name"] = st.text_input(
        "Filename",
        key=key,
        help="Name of the downloaded file; the file extension is added automatically.",
    )
    if plot_kind == "matplotlib":
        controls["export_dpi"] = st.selectbox(
            "Raster export resolution",
            STATIC_EXPORT_DPI_OPTIONS,
            index=STATIC_EXPORT_DPI_OPTIONS.index(DEFAULT_EXPORT_DPI),
            format_func=lambda dpi: f"{dpi} DPI",
            key=f"{prefix}_export_dpi",
            help=(
                "Controls PNG pixel dimensions and the resolution of any rasterized content "
                "inside PDF files. PDF text and vector lines remain resolution-independent."
            ),
        )
    return controls
