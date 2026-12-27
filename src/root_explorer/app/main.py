"""Thin Streamlit application orchestration entrypoint."""

from __future__ import annotations

from contextlib import nullcontext
from importlib.resources import files

import streamlit as st

from .. import installed_version
from ..config import APP_TITLE
from .controls import restore_field_selections
from .geometry import invalidate_geometry_results, render_geometry_sidebar, render_geometry_tab
from .input import (
    clear_data_results,
    invalidate_data_results,
    keep_event_settings,
    render_data_input,
    restored_event_settings,
)
from .pages import render_contents_tab, render_help_tab, render_root_objects_browser
from .plotting import render_event_plot_tab, render_plot_tab
from .ranking import render_event_selection

APP_ICON = files("root_explorer").joinpath("assets/root-explorer-app-icon-transparent-edges.png")

GITHUB_URL = "https://github.com/AlexanderPeschBerrocal/root-explorer"


def about_text() -> str:
    """Return the About menu text with the currently installed version.

    The version is read on every run rather than once at import, so a reinstalled
    package is reflected after the next rerun without restarting Streamlit.
    """

    return f"""
**{APP_TITLE}**

**Version:** `{installed_version()}`

[View the project on GitHub]({GITHUB_URL})
"""


def main() -> None:
    """Configure the page and compose the focused Streamlit UI sections."""

    st.set_page_config(
        page_title=APP_TITLE,
        page_icon=APP_ICON.read_bytes(),
        layout="wide",
        menu_items={"About": about_text()},
    )
    st.title(APP_TITLE, anchor=False)
    st.caption(
        "Browse TTrees and RNTuples in HEP ROOT files, make plots, fit histograms and inspect individual events."
    )
    with st.sidebar:
        file_context = render_data_input()
        geometry = render_geometry_sidebar()

    invalidate_geometry_results()
    context = file_context.data
    if context is None or not context.fields:
        # Results from a previously selected container must not reappear later.
        clear_data_results()
        keep_event_settings()
    if context is None:
        root_objects_tab, geometry_tab = st.tabs(
            ["ROOT objects", "Geometry"], key="object_only_tabs", on_change="rerun"
        )
        with root_objects_tab:
            render_root_objects_browser(
                file_context.catalogue,
                file_name=file_context.root_path,
                n_files=file_context.n_files,
                shortcuts_enabled=bool(root_objects_tab.open),
            )
        with geometry_tab:
            render_geometry_tab(geometry)
        return

    with restored_event_settings() if context.fields else nullcontext():
        invalidate_data_results(context)
        restore_field_selections(context.fields)
        contents_label = f"{context.data_item_plural.title()} and objects"
        plot_tab, event_tab, contents_tab, geometry_tab, help_tab = st.tabs(
            [
                "Plotter",
                "Event inspection",
                contents_label,
                "Geometry",
                "Help",
            ],
            key="event_file_tabs",
            on_change="rerun",
        )
        with contents_tab:
            render_contents_tab(
                context,
                file_context.catalogue,
                file_name=file_context.root_path,
                n_files=file_context.n_files,
                shortcuts_enabled=bool(contents_tab.open),
            )
        with geometry_tab:
            render_geometry_tab(geometry)
        with help_tab:
            render_help_tab(context)
        with plot_tab:
            render_plot_tab(context, geometry, shortcuts_enabled=bool(plot_tab.open))
        with event_tab:
            if context.fields:
                event_index = render_event_selection(context)
                render_event_plot_tab(
                    context, geometry, event_index, shortcuts_enabled=bool(event_tab.open)
                )
            else:
                st.info("This event container has no supported numeric fields to inspect or rank.")
