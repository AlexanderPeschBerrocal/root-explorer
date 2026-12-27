"""Regression tests for widget state that must follow the displayed results."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import awkward as ak
import numpy as np
import pytest
import streamlit as st
import uproot
from streamlit.testing.v1 import AppTest

from root_explorer.app.plotting import PlotRequest
from root_explorer.app.results import local_absolute_path, settings_equal
from root_explorer.app.state import DataContext, GeometryState
from root_explorer.models import VariableSpec

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OBJECTS_PATH = PROJECT_ROOT / "tests" / "data" / "test_objects.root"


def _app(path: Path | str) -> AppTest:
    at = AppTest.from_file(PROJECT_ROOT / "streamlit_app.py", default_timeout=20).run()
    return at.text_input(key="root_path").input(str(path)).run()


def _notices(at: AppTest, text: str = "settings have changed") -> list[str]:
    return [info.value for info in at.info if text in info.value]


@dataclass(frozen=True)
class _Settings:
    bounds: tuple[float | None, float | None]
    options: dict[str, list[float]]


def test_settings_equal_treats_nested_nan_as_equal() -> None:
    nan = float("nan")
    assert settings_equal(
        _Settings((float("nan"), 1.0), {"values": [float("nan"), 2.0]}),
        _Settings((float("nan"), 1.0), {"values": [float("nan"), 2.0]}),
    )
    assert not settings_equal(_Settings((nan, 1.0), {}), _Settings((nan, 2.0), {}))
    assert not settings_equal(_Settings((nan, 1.0), {}), _Settings((0.0, 1.0), {}))
    assert not settings_equal({"a": [nan]}, {"a": [nan, nan]})
    assert not settings_equal({"a": nan}, {"b": nan})
    assert not settings_equal((nan,), [nan])
    assert not settings_equal(None, _Settings((None, None), {}))


def _enable_fit(at: AppTest) -> AppTest:
    at.checkbox(key="plot_fit_enabled").check().run()
    return at


@pytest.mark.parametrize("text", ["abc", "nan", "inf"])
def test_invalid_fit_minimum_warns_fails_the_fit_and_clears_the_notice(root_path, text) -> None:
    at = _enable_fit(_app(root_path))
    at.checkbox(key="plot_fit_range_enabled").check().run()
    at.text_input(key="plot_fit_min").input(text).run()
    assert [warning.value for warning in at.warning] == [
        "Fit minimum must be a finite number. Correct it before plotting."
    ]

    at.button(key="plot_make").click().run()
    assert not at.exception
    fit_result = at.session_state["plot_result"]["fit_result"]
    assert not fit_result.success
    assert "Fit range must have finite bounds" in fit_result.message
    # The invalid value is stored as NaN, which must still match the current settings.
    assert not _notices(at)
    at.run()
    assert not _notices(at)


def test_invalid_fit_parameters_warn_and_fail_the_fit(root_path) -> None:
    at = _enable_fit(_app(root_path))
    at.checkbox(key="plot_fit_override").check().run()
    initial = next(widget for widget in at.text_input if widget.key.endswith("_initial"))
    lower = next(widget for widget in at.text_input if widget.key.endswith("_lower"))
    name = initial.key.removeprefix("plot_fit_").removesuffix("_initial").split("_", 1)[1]
    initial.input("1e").run()
    lower = at.text_input(key=lower.key).input("x").run()
    assert {warning.value for warning in at.warning} == {
        f"{name} initial value must be a finite number. Correct it before plotting.",
        f"{name} lower bound must be a number. Correct it before plotting.",
    }

    at.button(key="plot_make").click().run()
    fit_result = at.session_state["plot_result"]["fit_result"]
    assert not fit_result.success
    assert fit_result.message.startswith("Invalid initial value or bounds")
    assert not _notices(at)


def test_infinite_fit_bounds_remain_valid(root_path) -> None:
    at = _enable_fit(_app(root_path))
    at.checkbox(key="plot_fit_override").check().run()
    upper = next(widget for widget in at.text_input if widget.key.endswith("_upper"))
    upper.input("inf").run()
    assert not at.warning


def test_quantile_percentile_displays_the_value_used(root_path) -> None:
    at = _app(root_path)
    at.checkbox(key="plot_distribution_enabled").check().run()
    at.selectbox(key="plot_distribution_mode").select("Quantile").run()
    percentile = at.number_input(key="plot_quantile_percentile")
    assert percentile.format == "%.6g"
    assert percentile.format % 99.95 == "99.95"


def _event_index(at: AppTest, value: int) -> AppTest:
    return next(item for item in at.number_input if item.label == "event index").set_value(value)


def test_event_plot_file_name_follows_the_plotted_event(root_path) -> None:
    at = _app(root_path)
    at.button(key="event_make").click().run()
    assert at.text_input(key="event_file_name").value == "root_explorer_event_plot_0"

    _event_index(at, 3).run()
    at.button(key="event_make").click().run()
    assert at.text_input(key="event_file_name").value == "root_explorer_event_plot_3"

    # A name entered by the user is kept for later events.
    at.text_input(key="event_file_name").input("my_event").run()
    _event_index(at, 5).run()
    at.button(key="event_make").click().run()
    assert at.text_input(key="event_file_name").value == "my_event"


def test_ranking_order_and_rows_update_the_cached_ranking(root_path) -> None:
    at = _app(root_path)
    at.selectbox(key="metric_branch").select("Muon_pt")
    at.selectbox(key="metric_mode").select("sum").run()
    at.button(key="rank_compute").click().run()
    descending = at.session_state["rank_df"]["metric"].tolist()
    assert descending == sorted(descending, reverse=True)

    next(widget for widget in at.checkbox if widget.label == "largest first").uncheck().run()
    ascending = at.session_state["rank_df"]["metric"].tolist()
    assert ascending == sorted(ascending)
    assert ascending != descending
    at.slider(key="rank_rows").set_value(5).run()
    assert len(at.session_state["rank_df"]) == 5
    assert not _notices(at, "metric settings have changed")

    next(widget for widget in at.checkbox if widget.label == "use absolute values").check().run()
    assert _notices(at, "metric settings have changed") == [
        "The metric settings have changed since this ranking was computed. "
        "Click **Compute ranking** to update it."
    ]
    at.button(key="rank_compute").click().run()
    assert at.session_state["rank_label"] == "sum(|Muon_pt|)"
    assert not _notices(at, "metric settings have changed")


def test_absolute_values_are_disabled_for_multiplicity(root_path) -> None:
    at = _app(root_path)
    at.selectbox(key="metric_mode").select("sum").run()
    absolute = next(widget for widget in at.checkbox if widget.label == "use absolute values")
    absolute.check().run()
    at.selectbox(key="metric_mode").select("multiplicity").run()
    absolute = next(widget for widget in at.checkbox if widget.label == "use absolute values")
    assert absolute.disabled
    at.button(key="rank_compute").click().run()
    assert at.session_state["rank_label"] == f"multiplicity({at.session_state['metric_branch']})"


def test_object_selector_keeps_the_opened_object_in_the_compact_layout() -> None:
    at = _app(OBJECTS_PATH)
    selector = next(item for item in at.selectbox if item.label == "Object to inspect")
    selector.select("plain_graph (TGraph)").run()
    at.button(key="root_object_open").click().run()
    assert at.session_state["root_inspector_open"][1] == "plain_graph;1"

    selector = next(item for item in at.selectbox if item.label == "Object to inspect")
    assert selector.value == "plain_graph;1"
    assert any("Ready to open: `plain_graph;1`" in caption.value for caption in at.caption)


def test_invalid_entry_range_keeps_root_objects_available(root_path) -> None:
    at = _app(root_path)
    next(item for item in at.number_input if item.label == "entry start").set_value(5).run()
    next(item for item in at.number_input if item.label == "entry stop").set_value(5).run()

    assert not at.exception
    assert [tab.label for tab in at.tabs] == ["ROOT objects", "Geometry"]
    assert [warning.value for warning in at.sidebar.warning] == [
        "entry stop must be larger than entry start. "
        "You can still browse the other ROOT objects in this file."
    ]


def test_event_plot_shortcut_is_only_active_in_its_tab(root_path, monkeypatch) -> None:
    shortcuts: dict[str, object] = {}
    button = st.button

    def recording_button(*args, **kwargs):
        shortcuts[kwargs.get("key")] = kwargs.get("shortcut")
        return button(*args, **kwargs)

    monkeypatch.setattr(st, "button", recording_button)
    _app(root_path)
    # The Plotter tab is open initially.
    assert shortcuts["plot_make"] == "P"
    assert shortcuts["event_make"] is None


def _request(root_path: str) -> PlotRequest:
    context = DataContext(root_path, "Events", 1, 0, 1, [], ["x"])
    return PlotRequest(
        context=context,
        plot_type="1D histogram",
        x_spec=VariableSpec("direct", "x"),
        y_spec=None,
        z_spec=None,
        color_spec=None,
        weight_branch=None,
        cut_specs=[],
        cut_bounds=[],
        style={},
        labels={},
        geometry=GeometryState(scene=None, options={}),
        event_index=None,
        preview=False,
        file_name="plot",
    )


def test_exported_plot_spec_uses_absolute_local_paths() -> None:
    assert _request("data.root").to_static_spec().root_path == os.path.abspath("data.root")
    remote = "root://eos.example.org//store/data.root"
    assert _request(remote).to_static_spec().root_path == remote
    assert local_absolute_path("https://example.org/data.root") == "https://example.org/data.root"


def test_persisted_graph_code_uses_an_absolute_path(monkeypatch) -> None:
    monkeypatch.chdir(OBJECTS_PATH.parent)
    at = _app(OBJECTS_PATH.name)
    selector = next(item for item in at.selectbox if item.label == "Object to inspect")
    selector.select("plain_graph (TGraph)").run()
    at.button(key="root_object_open").click().run()
    assert not at.exception
    code = at.session_state["root_graph_result"]["code"]
    assert repr(str(OBJECTS_PATH)) in code


def test_stored_variance_default_follows_later_weight_changes(root_path) -> None:
    at = _app(root_path)
    at.checkbox(key="plot_fit_enabled").check().run()
    assert at.checkbox(key="plot_fit_variances").value is False

    at.checkbox(key="plot_use_weights").check().run()
    assert at.checkbox(key="plot_fit_variances").value is True
    at.checkbox(key="plot_use_weights").uncheck().run()
    assert at.checkbox(key="plot_fit_variances").value is False

    # An explicit choice is kept when the weight selection changes.
    at.checkbox(key="plot_fit_variances").check().run()
    at.checkbox(key="plot_use_weights").check().run()
    at.checkbox(key="plot_fit_variances").uncheck().run()
    at.checkbox(key="plot_use_weights").uncheck().run()
    assert at.checkbox(key="plot_fit_variances").value is False
    assert not at.exception
    assert not any("Session State API" in warning.value for warning in at.warning)


def test_ranking_absolute_value_choice_survives_multiplicity(root_path) -> None:
    at = _app(root_path)
    at.selectbox(key="metric_mode").select("sum").run()
    at.checkbox(key="metric_abs").check().run()
    at.selectbox(key="metric_mode").select("multiplicity").run()
    assert at.checkbox(key="metric_abs").disabled
    at.selectbox(key="metric_mode").select("sum").run()
    assert at.checkbox(key="metric_abs").value is True


def test_ranking_table_is_only_rebuilt_when_its_inputs_change(root_path, monkeypatch) -> None:
    from root_explorer.app import ranking

    builds: list[tuple[bool, int]] = []
    build_table = ranking.metric_dataframe

    def counting_table(events, values, descending, rows):
        builds.append((descending, rows))
        return build_table(events, values, descending, rows)

    monkeypatch.setattr(ranking, "metric_dataframe", counting_table)
    at = _app(root_path)
    at.selectbox(key="metric_mode").select("sum").run()
    at.button(key="rank_compute").click().run()
    at.run()
    at.run()
    assert builds == [(True, 10)]
    largest_first = next(widget for widget in at.checkbox if widget.label == "largest first")
    largest_first.uncheck().run()
    at.run()
    assert builds == [(True, 10), (False, 10)]
    at.button(key="rank_compute").click().run()
    assert builds == [(True, 10), (False, 10), (False, 10)]


def test_relative_local_paths_are_used_as_absolute_paths(root_path, monkeypatch) -> None:
    monkeypatch.chdir(root_path.parent)
    at = _app(root_path.name)
    assert not at.exception
    context = at.session_state["data_context"]
    assert str(root_path) in repr(context)
    assert f"'{root_path.name}'" not in repr(context)


def _open_object(at: AppTest, option: str) -> AppTest:
    selector = next(item for item in at.selectbox if item.label == "Object to inspect")
    selector.select(option).run()
    return at.button(key="root_object_open").click().run()


def _viewer_widget(at: AppTest, prefix: str, kind: str, label: str):
    """Return a stored-object viewer widget; the Plotter uses some of the same labels."""

    return next(
        item
        for item in at.get(kind)
        if item.label == label and str(item.key).startswith(f"{prefix}_")
    )


@pytest.mark.parametrize("prefix", ["hist", "graph"])
def test_limits_and_log_scales_belong_to_the_opened_object(tmp_path, prefix) -> None:
    if prefix == "hist":
        path = tmp_path / "histograms.root"
        with uproot.recreate(path) as file:
            file["first"] = np.histogram([1.0, 5.0], bins=10, range=(1, 11))
            file["second"] = np.histogram([1002.0, 1005.0], bins=10, range=(1000, 1010))
        options = ["first (TH1D)", "second (TH1D)"]
    else:
        path = OBJECTS_PATH
        options = ["plain_graph (TGraph)", "symmetric_graph (TGraphErrors)"]
    result_key = "root_histogram_result" if prefix == "hist" else "root_graph_result"

    at = _open_object(_app(path), options[0])
    _viewer_widget(at, prefix, "checkbox", "Log x-axis").check().run()
    _viewer_widget(at, prefix, "checkbox", "Apply manual axis limits").check().run()
    _viewer_widget(at, prefix, "text_input", "X minimum").input("1").run()
    _viewer_widget(at, prefix, "text_input", "X maximum").input("10").run()
    at.checkbox(key=f"{prefix}_grid").set_value(prefix == "hist").run()
    at.button(key=f"{prefix}_make_plot").click().run()
    assert at.session_state[result_key]["figure"].axes[0].get_xlim() == (1.0, 10.0)
    # The settings stay in place while the object remains open.
    assert _viewer_widget(at, prefix, "text_input", "X maximum").value == "10"

    at = _open_object(at, options[1])
    assert not at.exception
    assert not _viewer_widget(at, prefix, "checkbox", "Log x-axis").value
    assert not _viewer_widget(at, prefix, "checkbox", "Apply manual axis limits").value
    axes = at.session_state[result_key]["figure"].axes[0]
    assert axes.get_xscale() == "linear"
    assert axes.get_xlim() != (1.0, 10.0)
    # Presentation settings are shared.
    assert at.checkbox(key=f"{prefix}_grid").value is (prefix == "hist")


def test_colour_limits_belong_to_the_opened_histogram(tmp_path) -> None:
    path = tmp_path / "histograms.root"
    with uproot.recreate(path) as file:
        for name in ("first", "second"):
            file[name] = np.histogram2d([0.5, 1.5, 1.5], [0.5, 1.5, 1.5], bins=2)
    at = _open_object(_app(path), "first (TH2D)")
    _viewer_widget(at, "hist", "selectbox", "Colour map").select("Plasma").run()
    _viewer_widget(at, "hist", "checkbox", "Log colour scale").check().run()
    _viewer_widget(at, "hist", "text_input", "Colour minimum").input("0.5").run()

    at = _open_object(at, "second (TH2D)")
    assert not at.exception
    assert _viewer_widget(at, "hist", "text_input", "Colour minimum").value == ""
    assert not _viewer_widget(at, "hist", "checkbox", "Log colour scale").value
    assert _viewer_widget(at, "hist", "selectbox", "Colour map").value == "Plasma"


def _index_input(at: AppTest):
    return next(item for item in at.number_input if item.label == "event index")


def _output_heading(at: AppTest) -> str:
    return next(item.value for item in at.subheader if item.value.startswith("Output: event"))


def test_every_event_index_change_takes_effect(root_path) -> None:
    at = _app(root_path)
    for expected in (1, 2, 3):
        _index_input(at).increment().run()
        assert _index_input(at).value == expected
        assert _output_heading(at) == f"Output: event {expected}"
    for value in (5, 9, 4):
        _index_input(at).set_value(value).run()
        assert _index_input(at).value == value
    assert not at.exception


def test_ranking_jumps_follow_and_precede_manual_changes(root_path) -> None:
    at = _app(root_path)
    at.button(key="rank_compute").click().run()
    events = at.session_state["rank_df"]["event"].astype(int).tolist()
    for event in events[:2]:
        jump = next(item for item in at.selectbox if item.label == "jump to event")
        jump.select(event).run()
        next(item for item in at.button if item.label == "Use selected event").click().run()
        assert _index_input(at).value == event
        manual = 0 if event else 1
        _index_input(at).set_value(manual).run()
        assert _index_input(at).value == manual
    assert not at.exception


def test_event_output_heading_names_the_plotted_event(root_path) -> None:
    at = _app(root_path)
    at.button(key="event_make").click().run()
    assert _output_heading(at) == "Output: event 0"
    _index_input(at).set_value(7).run()
    assert _output_heading(at) == "Output: event 0"
    assert _notices(at)
    at.button(key="event_make").click().run()
    assert _output_heading(at) == "Output: event 7"
    assert not _notices(at)


@pytest.mark.parametrize("compact", [False, True])
def test_a_row_that_cannot_be_opened_never_opens_another_object(monkeypatch, compact) -> None:
    at = _app(OBJECTS_PATH)
    if compact:
        _open_object(at, "plain_graph (TGraph)")
    opened = at.session_state["root_inspector_open"] if compact else None
    # AppTest cannot click a table row, so report one as selected.
    dataframe = st.dataframe
    selected = "Events"

    def selecting_dataframe(data, *args, **kwargs):
        result = dataframe(data, *args, **kwargs)
        if not str(kwargs.get("key")).startswith("root_object_selection_"):
            return result
        row = [str(name).split(";")[0] for name in data["object"]].index(selected)
        return SimpleNamespace(selection=SimpleNamespace(rows=[row]))

    monkeypatch.setattr(st, "dataframe", selecting_dataframe)
    at.run()
    assert at.button(key="root_object_open").disabled
    assert _notices(at, "`Events;1` (TTree) cannot be opened in the viewer")
    assert not any("Ready to open" in caption.value for caption in at.caption)
    assert not any(item.label == "Object to inspect" for item in at.selectbox)
    if compact:
        assert at.session_state["root_inspector_open"] == opened

    selected = "histogram_1d"
    at.run()
    assert not at.button(key="root_object_open").disabled
    at.button(key="root_object_open").click().run()
    assert at.session_state["root_inspector_open"][1] == "histogram_1d;1"
    assert not at.exception


def _set_entry_range(at: AppTest, start: int | None = None, stop: int | None = None) -> None:
    for label, value in (("entry start", start), ("entry stop", stop)):
        if value is not None:
            next(item for item in at.number_input if item.label == label).set_value(value).run()


def _event_settings(at: AppTest) -> dict[str, object]:
    """Return the values of the widgets in the plot and event tabs, by key."""
    kinds = ("checkbox", "number_input", "radio", "selectbox", "slider", "text_input", "toggle")
    widgets = [widget for kind in kinds for widget in getattr(at, kind)]
    # The entry range changes in the tests, and the event index follows it.
    other = ("data_", "geometry_", "root_", "event_index")
    return {w.key: w.value for w in widgets if w.key and not w.key.startswith(other)}


@pytest.fixture
def ranges_path(tmp_path) -> Path:
    path = tmp_path / "ranges.root"
    values = np.arange(300.0)
    with uproot.recreate(path) as file:
        file["Events"] = {"MET_pt": values, "MET_phi": values / 100, "w": values % 3}
        file.mktree("Without_entries", {"MET_pt": "float64"})
        file["Without_numbers"] = {"name": ak.Array(["a", "b"])}
        file["Other"] = {"MET_phi": values, "w": values}
        file["Only_MET"] = {"MET_pt": values}
    return path


def test_settings_survive_an_invalid_entry_range(ranges_path) -> None:
    at = _app(ranges_path)
    _set_entry_range(at, stop=100)
    at.selectbox(key="x_branch").select("MET_phi").run()
    at.text_input(key="plot_custom_x").input("phi [rad]").run()
    for prefix in ("plot", "event"):
        at.number_input(key=f"{prefix}_n_cuts").set_value(2).run()
        at.selectbox(key=f"{prefix}_cut_1_branch").select("MET_phi").run()
        at.text_input(key=f"{prefix}_cut_1_min").input("0.2").run()
        at.text_input(key=f"{prefix}_title").input("My title").run()
        at.button(key=f"{prefix}_bins_toggle").click().run()
        at.number_input(key=f"{prefix}_bins_input").set_value(17).run()
        at.checkbox(key=f"{prefix}_use_weights").check().run()
        at.selectbox(key=f"{prefix}_weight_branch").select("w").run()
    at.selectbox(key="metric_mode").select("count_above").run()
    at.number_input(key="metric_threshold").set_value(5.0).run()
    at.checkbox(key="metric_descending").uncheck().run()
    settings = _event_settings(at)
    assert len(settings) > 40

    # Entering the new start first makes the range invalid.
    _set_entry_range(at, start=150)
    assert [tab.label for tab in at.tabs] == ["ROOT objects", "Geometry"]
    # The browser could apply the open tab to these two tabs instead.
    assert "plot_n_cuts" in at.session_state["kept_event_settings"]
    assert "event_file_tabs" not in at.session_state["kept_event_settings"]
    at.text_input(key="root_object_filter").input("Events").run()
    _set_entry_range(at, stop=250)
    assert not at.exception
    assert _event_settings(at) == settings
    # A browser draws the widgets with their defaults, unless it gets the kept values.
    for widget in (
        at.selectbox(key="x_branch"),
        at.number_input(key="plot_n_cuts"),
        at.selectbox(key="plot_cut_1_branch"),
        at.text_input(key="plot_cut_1_min"),
        at.checkbox(key="plot_use_weights"),
        at.selectbox(key="plot_weight_branch"),
        at.number_input(key="plot_bins_input"),
    ):
        assert widget.proto.set_value, widget.key

    # The kept values must not press a button.
    assert "plot_result" not in at.session_state
    at.button(key="plot_make").click().run()
    assert not at.exception
    assert at.session_state["plot_result"]


def _select_container(at: AppTest, name: str) -> None:
    next(item for item in at.selectbox if item.label == "Event container").select(name).run()


def test_all_variables_survive_an_invalid_entry_range(ranges_path) -> None:
    at = _app(ranges_path)
    _set_entry_range(at, stop=100)
    at.selectbox(key="plot_type").select("3D scatter interactive").run()
    at.checkbox(key="plot_color_points").check().run()
    for axis in ("x", "y", "z", "color"):
        at.selectbox(key=f"{axis}_mode").select("nth").run()
        at.selectbox(key=f"{axis}_branch").select("w").run()
        at.number_input(key=f"{axis}_index").set_value(3).run()
    settings = _event_settings(at)

    _set_entry_range(at, start=150)
    _set_entry_range(at, stop=250)
    assert not at.exception
    assert _event_settings(at) == settings


def test_export_settings_after_an_invalid_entry_range_are_those_shown(ranges_path) -> None:
    at = _app(ranges_path)
    _set_entry_range(at, stop=100)
    at.button(key="plot_make").click().run()
    at.text_input(key="plot_file_name").input("mine").run()
    at.selectbox(key="plot_export_dpi").select(600).run()

    _set_entry_range(at, start=150)
    _set_entry_range(at, stop=250)
    # The plot is gone, so these widgets are not drawn. A kept value would later be used
    # while the browser shows the default.
    assert "plot_file_name" not in at.session_state
    assert "plot_export_dpi" not in at.session_state
    at.button(key="plot_make").click().run()
    assert at.text_input(key="plot_file_name").value == "root_explorer_plot"
    assert at.text_input(key="plot_file_name").proto.set_value
    assert at.selectbox(key="plot_export_dpi").value == 300


def test_settings_survive_a_container_without_numeric_fields(ranges_path) -> None:
    at = _app(ranges_path)
    at.number_input(key="plot_n_cuts").set_value(1).run()
    at.selectbox(key="plot_cut_0_branch").select("MET_phi").run()
    at.text_input(key="plot_cut_0_min").input("0.2").run()
    at.checkbox(key="plot_use_weights").check().run()
    at.selectbox(key="plot_weight_branch").select("w").run()
    settings = _event_settings(at)
    for containers in (["Without_numbers"], ["Without_entries", "Without_numbers"]):
        for name in containers:
            _select_container(at, name)
            assert not at.exception
        _select_container(at, "Events")
        assert not at.exception
        assert _event_settings(at) == settings
        assert at.number_input(key="plot_n_cuts").proto.set_value


def test_weights_can_be_used_again_after_the_branch_is_gone(ranges_path) -> None:
    at = _app(ranges_path)
    at.checkbox(key="plot_use_weights").check().run()
    at.selectbox(key="plot_weight_branch").select("w").run()
    _select_container(at, "Without_entries")
    _select_container(at, "Only_MET")
    assert not at.checkbox(key="plot_use_weights").value
    assert any("**Use weights** was switched off" in warning.value for warning in at.warning)
    at.checkbox(key="plot_use_weights").check().run()
    assert at.checkbox(key="plot_use_weights").value
    assert at.selectbox(key="plot_weight_branch").value == "MET_pt"


def test_cuts_after_an_empty_container_follow_the_new_branches(ranges_path) -> None:
    at = _app(ranges_path)
    at.number_input(key="plot_n_cuts").set_value(2).run()
    at.selectbox(key="plot_cut_0_branch").select("MET_pt").run()
    at.text_input(key="plot_cut_0_min").input("20").run()
    at.selectbox(key="plot_cut_1_branch").select("MET_phi").run()
    at.text_input(key="plot_cut_1_max").input("2").run()

    _select_container(at, "Without_entries")
    assert [tab.label for tab in at.tabs] == ["ROOT objects", "Geometry"]
    _select_container(at, "Other")
    assert not at.exception
    # The branch of the first cut is missing, so its limit must not apply to another one.
    assert at.text_input(key="plot_cut_0_min").value == ""
    assert any("Cut 1 (minimum `20`) was removed" in warning.value for warning in at.warning)
    assert at.selectbox(key="plot_cut_1_branch").value == "MET_phi"
    assert at.text_input(key="plot_cut_1_max").value == "2"
