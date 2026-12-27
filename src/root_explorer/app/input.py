"""ROOT-file input controls for the Streamlit application."""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from itertools import accumulate
from typing import Literal

import streamlit as st
from streamlit.errors import StreamlitAPIException

from ..config import DEFAULT_MAX_ENTRIES
from ..io.root import (
    FileSetError,
    event_container_infos,
    event_container_kind_from_info,
    get_container_availability,
    get_entry_count,
    get_field_info,
    get_file_set_schema,
    get_root_catalogue,
    numeric_fields,
    parse_cli_rootfile,
    read_error_reason,
)
from ..io.source import (
    ResolvedSource,
    SourcePath,
    SourceUnavailableError,
    code_span,
    file_labels,
    is_remote_source,
    reload_source,
    resolve_local_source,
    source_files,
    source_version,
)
from ..models import EventContainerAvailability, RootObjectInfo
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

    A directory or a pattern selects several files, which are read as one dataset.
    """

    cli_path = parse_cli_rootfile()
    st.header("Input", anchor=False)
    source_mode = st.radio("File source", ["Path", "Upload"], horizontal=True)
    root_path = ""
    if source_mode == "Path":
        root_path = st.text_input(
            "ROOT file path",
            value=cli_path or "",
            key="root_path",
            help=(
                "A ROOT file, a directory or a pattern such as `/data/sample/*.root`. "
                "Several files are read as one dataset."
            ),
        )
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
            st.caption(f"Uploaded copy: {code_span(root_path)}")

    if not root_path:
        st.info("Provide a ROOT file to begin.")
        st.stop()

    resolved = ResolvedSource(root_path)
    try:
        if not is_remote_source(root_path):
            resolved = resolve_local_source(root_path)
        # Read, cache and export a local file under one absolute path, so that a
        # relative path typed in the box is not cached twice.
        source: SourcePath = local_absolute_path(resolved.path)
        if len(source_files(source)) == 1:
            source = source_files(source)[0]
        version = source_version(source)
    except SourceUnavailableError as exc:
        st.error(str(exc))
        st.stop()
    files = source_files(source)
    # The object browser shows one file; event data come from the whole source.
    root_path = files[0]
    if not isinstance(resolved.path, str):
        _show_matched_files(files, resolved)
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
            # Several files are opened together first, because its errors name the file.
            shared = None if isinstance(source, str) else get_container_availability(source)
            catalogue = get_root_catalogue(root_path)
            availability = (
                tuple(EventContainerAvailability(info) for info in event_container_infos(catalogue))
                if shared is None
                else shared
            )
    except FileSetError as exc:
        st.error(f"Could not open {exc}")
        st.stop()
    except Exception as exc:
        st.error(f"Could not open ROOT file: {read_error_reason(exc)}")
        st.stop()

    if not availability:
        st.info(
            "No TTrees or RNTuples containing event data were found. "
            "The ROOT object browser remains available."
        )
        return RootFileContext(root_path, catalogue, data=None, n_files=len(files))

    # Start with a container that all files share, if there is one.
    complete = [index for index, item in enumerate(availability) if not item.problems]
    event_container_name = st.selectbox(
        "Event container",
        [item.info.path for item in availability],
        index=complete[0] if complete else 0,
    )
    selected = next(item for item in availability if item.info.path == event_container_name)
    container_kind = event_container_kind_from_info(selected.info)
    if selected.problems:
        st.error(
            f"{code_span(event_container_name)} cannot be read as one dataset: "
            f"{_shortened(selected.problems)}. Choose another event container or a pattern "
            "that matches only suitable files."
        )
        return RootFileContext(root_path, catalogue, data=None, n_files=len(files))
    incomplete = [item for item in availability if item.problems]
    if incomplete:
        st.caption(
            "Not in all files: "
            + "; ".join(
                f"{code_span(item.info.path)} ({_shortened(item.problems)})" for item in incomplete
            )
            + "."
        )
    try:
        with (
            nullcontext()
            if isinstance(source, str)
            else st.spinner("Comparing the files…", show_time=True)
        ):
            n_entries = get_entry_count(source, event_container_name)
    except Exception as exc:
        return _without_event_data(
            root_path, catalogue, "unreadable_container", container_kind, exc, len(files)
        )
    st.write(f"Entries/events: **{n_entries:,}**")
    if n_entries <= 0:
        return _without_event_data(
            root_path, catalogue, "empty_container", container_kind, n_files=len(files)
        )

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
        return _without_event_data(
            root_path, catalogue, "invalid_entry_range", container_kind, n_files=len(files)
        )

    try:
        item_plural = "fields" if container_kind == "RNTuple" else "branches"
        with st.spinner(f"Reading {item_plural} of the selected {container_kind}…"):
            field_info = get_field_info(source, event_container_name)
        if not isinstance(source, str):
            _show_file_set_notes(
                source, event_container_name, int(entry_start), int(entry_stop), item_plural
            )
    except Exception as exc:
        return _without_event_data(
            root_path, catalogue, "unreadable_container", container_kind, exc, len(files)
        )
    data_context = DataContext(
        root_path=source,
        event_container_name=event_container_name,
        n_entries=n_entries,
        entry_start=int(entry_start),
        entry_stop=int(entry_stop),
        field_info=field_info,
        fields=numeric_fields(field_info),
        container_kind=container_kind,
        source_version=version,
    )
    return RootFileContext(root_path, catalogue, data=data_context, n_files=len(files))


def _show_matched_files(files: tuple[str, ...], resolved: ResolvedSource) -> None:
    """Report which files a directory or pattern matched, and what was left out."""

    labels = file_labels(files)
    if len(files) == 1:
        st.caption(f"Matched **1** ROOT file: {code_span(labels[0])}")
    else:
        st.caption(
            f"Matched **{len(files):,}** ROOT files, read in this order: "
            f"{code_span(labels[0])} … {code_span(labels[-1])}"
        )
    if resolved.duplicates:
        # Relative paths, if the bare names would not tell the links from the files.
        links = file_labels((*files, *resolved.duplicates))[len(files) :]
        names = _shortened(tuple(map(code_span, links)))
        st.caption(f"Not read again, because they are links to files listed above: {names}.")
    if resolved.unreadable:
        names = _shortened(tuple(map(code_span, resolved.unreadable)))
        st.warning(f"The dataset may be incomplete. Could not be searched: {names}.")
    if resolved.invalid:
        names = _shortened(tuple(map(code_span, resolved.invalid)))
        st.warning(
            "The dataset is incomplete. These files are left out, because their names "
            f"contain invalid characters: {names}."
        )


def _shortened(items: tuple[str, ...], limit: int = 3) -> str:
    """Join the first items and count the rest."""

    rest = len(items) - limit
    return ", ".join(items[:limit]) + (f" and {rest} more" if rest > 0 else "")


def _show_file_set_notes(
    paths: tuple[str, ...],
    container_name: str,
    entry_start: int,
    entry_stop: int,
    item_plural: str,
) -> None:
    """Say which files the read range covers and which fields cannot be combined."""

    schema = get_file_set_schema(paths, container_name)
    stops = list(accumulate(schema.entry_counts))
    covered = sum(
        stop > entry_start and stop - count < entry_stop and count > 0
        for stop, count in zip(stops, schema.entry_counts, strict=True)
    )
    st.caption(f"The read range covers {covered:,} of {len(paths):,} files.")
    if schema.empty_files:
        names = _shortened(tuple(map(code_span, schema.empty_files)))
        st.caption(f"Without entries, so their {item_plural} are not compared: {names}.")
    if schema.excluded:
        st.warning(
            f"{len(schema.excluded):,} {item_plural} are not offered, because they are not "
            "the same in all files."
            if len(schema.excluded) > 1
            else f"1 {'field' if item_plural == 'fields' else 'branch'} is not offered, "
            "because it is not the same in all files."
        )
        # Wrapped text, because a table cuts the reasons off in the narrow sidebar.
        with (
            st.expander(f"Excluded {item_plural}"),
            st.container(height=300 if len(schema.excluded) > 8 else "content"),
        ):
            st.markdown(
                "\n".join(f"- {code_span(name)}: {why}" for name, why in schema.excluded.items())
            )


def _without_event_data(
    root_path: str,
    catalogue: tuple[RootObjectInfo, ...],
    reason: Literal["empty_container", "unreadable_container", "invalid_entry_range"],
    container_kind: str,
    error: Exception | None = None,
    n_files: int = 1,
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
            f"{read_error_reason(error).rstrip('.') if error is not None else 'unknown error'}. "
            "You can still browse the other ROOT objects in this file."
        )
    return RootFileContext(root_path, catalogue, data=None, n_files=n_files)


def keep_event_settings() -> None:
    """Keep the settings of the event-data tabs while these tabs are not shown.

    Streamlit deletes the value of a widget that is not drawn. Without this, cuts and
    weights would silently be gone after a short time without usable event data, for
    example while the entry range is changed.
    """

    settings = (
        *("plot_", "event_", "metric_", "rank_rows", "field_table_filter"),
        *("x_", "y_", "z_", "color_"),  # the variables of the Plotter
    )
    # The value of a button cannot be set. The open tab is not kept, because the browser
    # can apply it to the tabs that are shown without event data.
    not_kept = re.compile(r"_(make|toggle|download_\w+)$|^event_file_tabs$")
    unfinished = st.session_state.pop("restored_event_settings", {})
    kept = st.session_state.setdefault("kept_event_settings", unfinished)
    for key, value in st.session_state.items():
        if str(key).startswith(settings) and not not_kept.search(str(key)):
            kept[key] = value


@contextmanager
def restored_event_settings() -> Iterator[None]:
    """Set the kept settings again for the widgets drawn in this context.

    The browser gets a value only if it is set in the same run as the widget is drawn.
    A widget drawn later would show its default while the kept value is used, so the
    values of widgets that were not drawn are dropped at the end.
    """

    if "kept_event_settings" in st.session_state:
        # Streamlit deleted only the values of widgets, so the other entries are still there.
        st.session_state["restored_event_settings"] = {
            key: value
            for key, value in st.session_state.pop("kept_event_settings").items()
            if key not in st.session_state
        }
    # If the user interrupts the run, not all widgets are drawn, and the next run starts again.
    restored = st.session_state.get("restored_event_settings", {})
    for key, value in restored.items():
        st.session_state[key] = value
    try:
        yield
    except Exception:
        # Otherwise a setting that causes an error would be set again in every run.
        st.session_state.pop("restored_event_settings", None)
        raise
    for key, value in restored.items():
        try:
            st.session_state[key] = value
        except StreamlitAPIException:
            continue  # The widget was drawn, so its value can no longer be set.
        del st.session_state[key]
    st.session_state.pop("restored_event_settings", None)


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
