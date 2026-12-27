"""Event selection and ranking controls."""

from __future__ import annotations

import streamlit as st

from ..analysis.precision import integer_precision_warnings
from ..analysis.ranking import compute_event_metric, metric_dataframe
from ..io.root import FieldReadError, choose_default
from ..models import VariableSpec
from .controls import field_option_labels, slider_or_number_input
from .results import show_technical_details
from .state import DataContext
from .tables import render_dataframe

RANKING_KEYS = (
    "rank_metric",
    "rank_settings",
    "rank_df",
    "rank_label",
    "rank_table_key",
    "rank_warnings",
)


def clear_ranking() -> None:
    """Discard the computed ranking and the table derived from it."""

    for key in RANKING_KEYS:
        st.session_state.pop(key, None)


def render_event_selection(context: DataContext) -> int:
    """Render event index and ranking controls, returning the selected event."""

    st.subheader("Event inspection", anchor=False)
    # The input owns the ``event_index`` state through its key, so a jump from the
    # ranking and a changed entry range must be applied before it is created.
    if "event_index_jump" in st.session_state:
        st.session_state["event_index"] = st.session_state.pop("event_index_jump")
    if not context.entry_start <= st.session_state.get("event_index", -1) < context.entry_stop:
        st.session_state["event_index"] = context.entry_start
    event_index = st.number_input(
        "event index",
        min_value=context.entry_start,
        max_value=context.entry_stop - 1,
        step=1,
        key="event_index",
    )

    with st.expander("Rank events", expanded=True):
        option_labels = (
            field_option_labels(context.field_info)
            if st.session_state.get("event_show_field_details", False)
            else {}
        )
        metric_branch = st.selectbox(
            f"metric {context.data_item_name}",
            context.fields,
            index=choose_default(context.fields, ["pt", "energy", "mass", "x"]),
            format_func=lambda field_name: option_labels.get(field_name, field_name),
            key="metric_branch",
        )
        metric_mode = st.selectbox(
            "metric",
            ["multiplicity", "sum", "mean", "max", "min", "count_above", "count_below"],
            key="metric_mode",
        )
        uses_values = metric_mode != "multiplicity"
        metric_abs = st.checkbox(
            "use absolute values",
            value=False,
            disabled=not uses_values,
            key="metric_abs",
            help="Not used for multiplicity, which counts objects and ignores their values.",
        )
        metric_abs = metric_abs and uses_values
        threshold = None
        if metric_mode in {"count_above", "count_below"}:
            threshold = st.number_input("threshold", value=0.0, key="metric_threshold")
        st.caption(
            f"Ranking entries {context.entry_start}-{context.entry_stop - 1} "
            f"({context.entry_stop - context.entry_start} events)."
        )
        descending = st.checkbox("largest first", value=True, key="metric_descending")
        max_rank_rows = slider_or_number_input("rows", 5, 200, 10, key="rank_rows")
        # Order and row count only re-sort the computed values; everything else
        # requires reading the data again.
        metric_settings = (metric_branch, metric_mode, metric_abs, threshold)
        if st.button("Compute ranking", key="rank_compute"):
            try:
                st.session_state["rank_metric"] = compute_event_metric(
                    context.root_path,
                    context.event_container_name,
                    metric_branch,
                    metric_mode,
                    context.entry_start,
                    context.entry_stop,
                    threshold,
                    metric_abs,
                )
                st.session_state["rank_settings"] = metric_settings
                st.session_state["rank_version"] = st.session_state.get("rank_version", 0) + 1
                metric_input = f"|{metric_branch}|" if metric_abs else metric_branch
                st.session_state["rank_label"] = f"{metric_mode}({metric_input})"
                # Multiplicity counts objects and never uses their values.
                st.session_state["rank_warnings"] = integer_precision_warnings(
                    [VariableSpec(mode="branch", branch=metric_branch)]
                    if metric_mode != "multiplicity"
                    else [],
                    [],
                    context.root_path,
                    context.event_container_name,
                    context.entry_start,
                    context.entry_stop,
                    None,
                )
            except Exception as exc:
                # The previous ranking belongs to other settings and must not remain visible.
                clear_ranking()
                st.error(str(exc) if isinstance(exc, FieldReadError) else f"Ranking failed: {exc}")
                show_technical_details(exc)
        if "rank_metric" in st.session_state:
            events, values = st.session_state["rank_metric"]
            # Sorting a large range is costly; only redo it when the order, the row
            # count or the computed metric changed.
            table_key = (st.session_state.get("rank_version", 0), descending, int(max_rank_rows))
            if st.session_state.get("rank_table_key") != table_key:
                st.session_state["rank_df"] = metric_dataframe(
                    events, values, descending, int(max_rank_rows)
                )
                st.session_state["rank_table_key"] = table_key
            if st.session_state.get("rank_settings") != metric_settings:
                st.info(
                    "The metric settings have changed since this ranking was computed. "
                    "Click **Compute ranking** to update it."
                )
        if "rank_df" in st.session_state:
            st.write(f"Metric: **{st.session_state.get('rank_label', 'metric')}**")
            for warning in st.session_state.get("rank_warnings", []):
                st.warning(warning)
            render_dataframe(st.session_state["rank_df"], height=220)
            ranked_events = st.session_state["rank_df"]["event"].astype(int).tolist()
            if ranked_events:
                selected = st.selectbox(
                    "jump to event", ranked_events, format_func=lambda event: f"event {event}"
                )
                if st.button("Use selected event"):
                    st.session_state["event_index_jump"] = int(selected)
                    st.rerun()
    return int(event_index)
