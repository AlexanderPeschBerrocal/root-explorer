"""ROOT-file input controls for the Streamlit application."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import streamlit as st

from ..config import DEFAULT_MAX_ENTRIES
from ..io.root import (
    event_container_infos,
    event_container_kind_from_info,
    get_entry_count,
    get_field_info,
    get_root_catalogue,
    numeric_fields,
    parse_cli_rootfile,
    read_error_reason,
)
from ..io.source import (
    SourceUnavailableError,
    is_remote_source,
    reload_source,
    source_version,
)
from ..models import RootObjectInfo
from .ranking import clear_ranking
from .results import (
    UploadStorageError,
    discard_plot_result,
    local_absolute_path,
    store_uploaded_file,
)
from .state import DataContext, RootFileContext


def render_data_input() -> RootFileContext:
    """Render sidebar ROOT input controls and return the selected data context.

    A missing or unreadable file stops the run with ``st.stop``. Once the file's
    catalogue is available, the run continues even if the selected event container
    is empty or unreadable or the read range is invalid, so the ROOT object browser
    and geometry remain usable.
    """

    cli_path = parse_cli_rootfile()
    st.header("Input", anchor=False)
    source_mode = st.radio("File source", ["Path", "Upload"], horizontal=True)
    root_path = ""
    if source_mode == "Path":
        root_path = st.text_input("ROOT file path", value=cli_path or "", key="root_path")
        # Pasted paths often carry invisible surrounding whitespace, and `~` is the
        # usual home-directory shorthand that the command-line launcher also expands.
        root_path = root_path.strip()
        if root_path and not is_remote_source(root_path):
            root_path = os.path.expanduser(root_path)
    else:
        uploaded = st.file_uploader("Upload ROOT file", type=["root"])
        if uploaded is not None:
            try:
                root_path = store_uploaded_file(uploaded)
            except UploadStorageError as exc:
                st.error(str(exc))
                st.stop()
            st.caption(f"Uploaded copy: `{root_path}`")

    if not root_path:
        st.info("Provide a ROOT file to begin.")
        st.stop()

    root_path_obj = Path(root_path)
    if (
        source_mode == "Path"
        and not root_path_obj.exists()
        and not root_path.startswith(("root://", "http://", "https://"))
    ):
        st.error(f"File does not exist: {root_path}")
        st.stop()
    # Read, cache and export a local file under one absolute path, so that a
    # relative path typed in the box is not cached twice.
    root_path = local_absolute_path(root_path)

    try:
        version = source_version(root_path)
    except SourceUnavailableError as exc:
        st.error(str(exc))
        st.stop()
    if is_remote_source(root_path) and st.button(
        "Reload source",
        key="reload_remote_source",
        help=(
            "Remote files are cached until they are reloaded. "
            "Read this file again to pick up changes."
        ),
    ):
        reload_source(root_path)
        version = source_version(root_path)

    try:
        with st.spinner("Reading the ROOT file catalogue…"):
            catalogue = get_root_catalogue(root_path)
    except Exception as exc:
        st.error(f"Could not open ROOT file: {read_error_reason(exc)}")
        st.stop()

    available_container_infos = event_container_infos(catalogue)
    if not available_container_infos:
        st.info(
            "No TTrees or RNTuples containing event data were found. "
            "The ROOT object browser remains available."
        )
        return RootFileContext(root_path=root_path, catalogue=catalogue, data=None)

    available_containers = [info.path for info in available_container_infos]
    event_container_name = st.selectbox("Event container", available_containers, index=0)
    selected_container = next(
        info for info in available_container_infos if info.path == event_container_name
    )
    container_kind = event_container_kind_from_info(selected_container)
    try:
        n_entries = get_entry_count(root_path, event_container_name)
    except Exception as exc:
        return _without_event_data(
            root_path, catalogue, "unreadable_container", container_kind, exc
        )
    st.write(f"Entries/events: **{n_entries:,}**")
    if n_entries <= 0:
        return _without_event_data(root_path, catalogue, "empty_container", container_kind)

    st.subheader("Read range", anchor=False)
    entry_start = st.number_input(
        "entry start", min_value=0, max_value=max(n_entries - 1, 0), value=0, step=1
    )
    entry_stop = st.number_input(
        "entry stop",
        min_value=1,
        max_value=n_entries,
        value=min(n_entries, DEFAULT_MAX_ENTRIES),
        step=1,
    )
    if entry_stop <= entry_start:
        return _without_event_data(root_path, catalogue, "invalid_entry_range", container_kind)

    try:
        item_plural = "fields" if container_kind == "RNTuple" else "branches"
        with st.spinner(f"Reading {item_plural} of the selected {container_kind}…"):
            field_info = get_field_info(root_path, event_container_name)
    except Exception as exc:
        return _without_event_data(
            root_path, catalogue, "unreadable_container", container_kind, exc
        )
    data_context = DataContext(
        root_path=root_path,
        event_container_name=event_container_name,
        n_entries=n_entries,
        entry_start=int(entry_start),
        entry_stop=int(entry_stop),
        field_info=field_info,
        fields=numeric_fields(field_info),
        container_kind=container_kind,
        source_version=version,
    )
    return RootFileContext(root_path=root_path, catalogue=catalogue, data=data_context)


def _without_event_data(
    root_path: str,
    catalogue: tuple[RootObjectInfo, ...],
    reason: Literal["empty_container", "unreadable_container", "invalid_entry_range"],
    container_kind: str,
    error: Exception | None = None,
) -> RootFileContext:
    """Report an unusable event container while keeping the rest of the file available."""

    if reason == "invalid_entry_range":
        st.warning(
            "entry stop must be larger than entry start. "
            "You can still browse the other ROOT objects in this file."
        )
    elif reason == "empty_container":
        st.warning(
            f"The selected {container_kind} has no entries to plot or inspect. "
            "You can still browse the other ROOT objects in this file."
        )
    else:
        st.error(
            f"Could not read the selected {container_kind}: "
            f"{read_error_reason(error) if error is not None else 'unknown error'}. "
            "You can still browse the other ROOT objects in this file."
        )
    return RootFileContext(root_path=root_path, catalogue=catalogue, data=None)


def clear_data_results() -> None:
    """Discard plot, event-plot and ranking results that belong to event data."""

    for key in ["plot_result", "event_plot_result"]:
        discard_plot_result(key)
    clear_ranking()
    for key in ["event_index", "event_index_jump", "data_context"]:
        st.session_state.pop(key, None)


def invalidate_data_results(context: DataContext) -> None:
    """Clear result state whenever the selected data range changes."""

    if st.session_state.get("data_context") == context.cache_key:
        return
    clear_data_results()
    st.session_state["event_index"] = context.entry_start
    st.session_state["data_context"] = context.cache_key
