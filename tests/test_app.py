from __future__ import annotations

import gc
import weakref
from pathlib import Path

import awkward as ak
import matplotlib.pyplot as plt
import numpy as np
import pytest
import uproot
from streamlit.testing.v1 import AppTest

from root_explorer.app.controls import rapidity_default
from root_explorer.app.main import APP_ICON
from root_explorer.io import histograms as root_histograms

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_app_test() -> AppTest:
    return AppTest.from_file(PROJECT_ROOT / "streamlit_app.py", default_timeout=10)


def test_help_tab_starts_with_documentation_link(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)
    help_tab = next(tab for tab in at.tabs if tab.label == "Help")
    first = help_tab.markdown[0].value
    assert "[full documentation](https://root-explorer.readthedocs.io/)" in first


def test_branches_and_fields_are_pluralised_in_the_collections_table_and_help(
    root_path, rntuple_path
) -> None:
    for path, plural in ((root_path, "branches"), (rntuple_path, "fields")):
        at = _load_root_file(make_app_test(), path)
        tables = [list(table.value.columns) for table in at.dataframe]
        assert ["collection", plural, f"example {plural}"] in tables
        help_tab = next(tab for tab in at.tabs if tab.label == "Help")
        text = "\n".join(markdown.value for markdown in help_tab.markdown)
        assert f"Besides direct {plural}," in text
        assert f"weight {plural} are also" in text
        assert f"many cached {plural}," in text
        assert "branchs" not in text


def test_plotter_reports_invalid_math_labels_and_renders_valid_ones(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)
    at.text_input(key="plot_custom_x").input(r"$\pt$").run()
    at.button(key="plot_make").click().run()
    assert not at.exception
    assert any("contains invalid math" in warning.value for warning in at.warning)
    assert "plot_result" not in at.session_state

    at.text_input(key="plot_custom_x").input("$p_T$ [GeV]").run()
    at.button(key="plot_make").click().run()
    assert not at.exception
    assert not any("invalid math" in warning.value for warning in at.warning)
    assert at.session_state["plot_result"]["figure"].axes[0].get_xlabel() == "$p_T$ [GeV]"


def test_3d_scatter_skips_math_label_validation(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)
    at.selectbox(key="plot_type").select("3D scatter interactive").run()
    at.text_input(key="plot_custom_x").input(r"$\pt$").run()
    at.button(key="plot_make").click().run()
    assert not at.exception
    assert at.session_state["plot_result"]["kind"] == "plotly"


@pytest.mark.parametrize(
    ("option", "result_key", "make_key", "label_name"),
    [
        ("histogram_1d (TH1D)", "root_histogram_result", "hist_make_plot", "X label"),
        ("plain_graph (TGraph)", "root_graph_result", "graph_make_plot", "X label"),
    ],
)
def test_persisted_viewers_report_invalid_math_labels(
    option: str, result_key: str, make_key: str, label_name: str
) -> None:
    at = _load_root_file(make_app_test(), PROJECT_ROOT / "tests" / "data" / "test_objects.root")
    selector = next(item for item in at.selectbox if item.label == "Object to inspect")
    selector.select(option).run()
    at.button(key="root_object_open").click().run()
    assert result_key in at.session_state

    label = next(widget for widget in at.text_input if widget.label == label_name)
    label.input("$p_{T$").run()
    at.button(key=make_key).click().run()
    assert not at.exception
    assert any("missing closing }" in warning.value for warning in at.warning)
    assert result_key not in at.session_state


def test_slider_settings_can_switch_to_number_input_and_back(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)
    assert at.slider(key="plot_bins").value == 100
    assert not any(widget.key == "plot_bins_input" for widget in at.number_input)
    slider_default = list(at.slider(key="plot_bins").proto.default)
    at.run()
    assert list(at.slider(key="plot_bins").proto.default) == slider_default
    assert at.slider(key="plot_bins").value == 100

    at.slider(key="plot_bins").set_value(250).run()
    at.button(key="plot_bins_toggle").click().run()
    assert not any(widget.key == "plot_bins" for widget in at.slider)
    number = at.number_input(key="plot_bins_input")
    assert number.value == 250
    assert (number.min, number.max) == (5, 500)

    at.number_input(key="plot_bins_input").set_value(123).run()
    at.button(key="plot_make").click().run()
    assert not at.exception
    histogram_bars = at.session_state["plot_result"]["figure"].axes[0].patches
    assert len(histogram_bars) == 123

    # The chosen mode persists across reruns until the toggle is used again.
    at.run()
    assert at.number_input(key="plot_bins_input").value == 123
    at.button(key="plot_bins_toggle").click().run()
    assert at.slider(key="plot_bins").value == 123
    assert not any(widget.key == "plot_bins_input" for widget in at.number_input)


def test_typed_and_slider_values_produce_identical_plots(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)
    at.slider(key="plot_fig_width").set_value(9.5).run()
    at.button(key="plot_make").click().run()
    slider_result = at.session_state["plot_result"]
    slider_code, slider_size = slider_result["code"], slider_result["figure"].get_size_inches()

    at.button(key="plot_fig_width_toggle").click().run()
    assert at.number_input(key="plot_fig_width_input").value == pytest.approx(9.5)
    at.button(key="plot_make").click().run()
    typed_result = at.session_state["plot_result"]
    assert typed_result["code"] == slider_code
    assert list(typed_result["figure"].get_size_inches()) == list(slider_size)


@pytest.mark.parametrize("plot_type", ["1D histogram", "2D histogram", "2D scatter"])
def test_every_plotter_slider_offers_a_number_input_toggle(root_path, plot_type) -> None:
    at = _load_root_file(make_app_test(), root_path)
    at.selectbox(key="plot_type").select(plot_type).run()
    at.selectbox(key="event_plot_type").select(plot_type).run()
    assert at.slider
    for slider in at.slider:
        assert slider.key is not None
        assert at.button(key=f"{slider.key}_toggle").label == ""


def test_persisted_viewer_sliders_offer_a_number_input_toggle() -> None:
    at = _load_root_file(make_app_test(), PROJECT_ROOT / "tests" / "data" / "test_objects.root")
    selector = next(item for item in at.selectbox if item.label == "Object to inspect")
    selector.select("plain_graph (TGraph)").run()
    at.button(key="root_object_open").click().run()
    for key in ("graph_marker_size", "graph_line_width", "graph_fig_width", "graph_fig_height"):
        assert at.button(key=f"{key}_toggle")
    at.button(key="graph_line_width_toggle").click().run()
    assert at.number_input(key="graph_line_width_input").value == pytest.approx(1.5)


def test_geometry_opacity_offers_a_number_input_toggle(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)
    at.sidebar.checkbox(key="geometry_enabled").check().run()
    at.sidebar.button(key="geometry_opacity_toggle").click().run()
    number = at.sidebar.number_input(key="geometry_opacity_input")
    assert number.value == pytest.approx(0.30)
    assert (number.min, number.max) == pytest.approx((0.02, 1.0))


WEIGHTED_COLUMNS = ["sum of weights", "N_eff", "weighted mean", "weighted std"]


@pytest.mark.parametrize("scale", [1e154, 1e-200])
def test_weighted_plot_accepts_extreme_finite_weights(tmp_path, scale) -> None:
    path = tmp_path / "extreme_weights.root"
    with uproot.recreate(path) as root_file:
        root_file.mktree("Events", {"x": np.array([1.0, 2.0]), "w": np.array([scale, scale])})
    at = _load_root_file(make_app_test(), path)
    at.selectbox(key="x_branch").select("x").run()
    at.checkbox(key="plot_use_weights").check().run()
    at.selectbox(key="plot_weight_branch").select("w").run()
    at.button(key="plot_make").click().run()
    assert not at.exception
    summary = at.session_state["plot_result"]["weighted_summary"].iloc[0]
    assert summary["N_eff"] == pytest.approx(2.0)
    assert summary["weighted mean"] == pytest.approx(1.5)
    assert summary["weighted std"] == pytest.approx(0.5)


def test_weighted_summary_for_object_values_with_event_weights(tmp_path) -> None:
    from conftest import _generate_test_root

    path = _generate_test_root(tmp_path / "weighted.root", n_events=400, seed=7)
    at = _load_root_file(make_app_test(), path)
    at.selectbox(key="x_branch").select("Muon_pt").run()
    at.button(key="plot_make").click().run()
    unweighted = at.session_state["plot_result"]
    assert unweighted["weighted_summary"] is None
    assert unweighted["summary_notes"] == []

    at.checkbox(key="plot_use_weights").check().run()
    at.selectbox(key="plot_weight_branch").select("genWeight").run()
    at.button(key="plot_make").click().run()
    assert not at.exception
    result = at.session_state["plot_result"]
    assert list(result["weighted_summary"].columns) == ["variable", *WEIGHTED_COLUMNS]
    assert not set(WEIGHTED_COLUMNS) & set(result["summary"].columns)
    row = result["weighted_summary"].iloc[0]

    events = uproot.open(path)["Events"]
    muon_pt = events["Muon_pt"].array()
    values = np.asarray(ak.flatten(muon_pt), dtype=float)
    weights = np.repeat(events["genWeight"].array(library="np"), ak.num(muon_pt)).astype(float)
    mean = np.average(values, weights=weights)
    assert row["sum of weights"] == pytest.approx(weights.sum(), rel=1e-6)
    assert row["N_eff"] == pytest.approx(weights.sum() ** 2 / np.sum(weights**2), rel=1e-6)
    assert row["weighted mean"] == pytest.approx(mean, rel=1e-6)
    assert row["weighted std"] == pytest.approx(
        np.sqrt(np.average((values - mean) ** 2, weights=weights)), rel=1e-6
    )
    # The unweighted summary is unchanged.
    assert result["summary"].iloc[0]["mean"] == pytest.approx(values.mean(), rel=1e-6)
    assert "use the weights from `genWeight`" in result["summary_notes"][0]
    assert any("weights are negative" in note for note in result["summary_notes"])
    assert any("use the weights from" in caption.value for caption in at.caption)


def test_weighted_summary_reports_non_positive_sum_of_weights(root_path) -> None:
    # The 12-event fixture has a negative total genWeight for Muon_pt.
    at = _load_root_file(make_app_test(), root_path)
    at.selectbox(key="x_branch").select("Muon_pt").run()
    at.checkbox(key="plot_use_weights").check().run()
    at.selectbox(key="plot_weight_branch").select("genWeight").run()
    at.button(key="plot_make").click().run()
    assert not at.exception
    result = at.session_state["plot_result"]
    row = result["weighted_summary"].iloc[0]
    assert row["sum of weights"] <= 0
    assert np.isnan(row["weighted mean"]) and np.isnan(row["weighted std"])
    assert any("sum of weights is not positive" in note for note in result["summary_notes"])


def test_app_starts_without_input() -> None:
    at = make_app_test().run()

    assert not at.exception
    assert APP_ICON.is_file()
    assert at.title[0].value == "ROOT Explorer"
    assert at.text_input(key="root_path").label == "ROOT file path"


def test_app_shows_invalid_path_error() -> None:
    at = make_app_test().run()
    at.text_input(key="root_path").input("/not/a/real/file.root").run()

    assert not at.exception
    assert at.error[0].value == "File does not exist: `/not/a/real/file.root`"


def _load_root_file(at: AppTest, root_path) -> AppTest:
    at.run()
    return at.text_input(key="root_path").input(str(root_path)).run()


def test_app_loads_root_file_and_makes_static_plot(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)

    assert not at.exception
    assert [tab.label for tab in at.tabs] == [
        "Plotter",
        "Event inspection",
        "Branches and objects",
        "Geometry",
        "Help",
    ]
    assert len(at.dataframe) >= 2
    assert at.selectbox(key="x_mode").options == [
        "Direct branch values: A",
        "|A|",
        "Multiplicity per event",
        "nth object per event",
        "Sum per event",
        "Mean per event",
        "Max per event",
        "Min per event",
        "A + B",
        "A - B",
        "A / B",
        "A * B",
        "sqrt(A² + B² + C²)",
        "r = sqrt(x² + y²)",
        "phi = atan2(y, x)",
        "eta = asinh(z / sqrt(x²+y²))",
        "Energy (massless)",
        "Energy (with mass)",
        "Invariant mass (single particle)",
        "delta phi",
        "delta eta",
        "delta R",
    ]
    assert at.selectbox(key="x_branch").label == "x: branch"
    assert "Muon_pt" in at.selectbox(key="x_branch").options
    assert not any("[jagged]" in option for option in at.selectbox(key="x_branch").options)
    assert at.toggle(key="plot_show_field_details").label == "Show branch details in selectors"
    assert not at.toggle(key="plot_show_field_details").value
    assert at.toggle(key="event_show_field_details").label == "Show branch details in selectors"
    assert not at.toggle(key="event_show_field_details").value
    branch_table = next(
        dataframe.value
        for dataframe in at.dataframe
        if {"structure", "dtype"}.issubset(dataframe.value.columns)
    )
    assert {"structure", "dtype"}.issubset(branch_table.columns)
    initial_dataframes = len(at.dataframe)
    at.selectbox(key="x_branch").select("Muon_pt").run()
    assert at.selectbox(key="x_branch").value == "Muon_pt"

    at.button(key="plot_make").click().run()
    assert not at.exception
    at.text_input(key="plot_file_name").input("muon_pt").run()
    assert not at.exception
    result = at.session_state["plot_result"]
    assert len(at.dataframe) > initial_dataframes
    assert result["kind"] == "matplotlib"
    assert result["summary"].iloc[0]["n"] > 0
    assert result["figure"].dpi == 200
    assert at.text_input(key="plot_file_name").value == "muon_pt"
    assert at.selectbox(key="plot_export_dpi").value == 300
    assert at.selectbox(key="plot_export_dpi").options == ["150 DPI", "300 DPI", "600 DPI"]
    # Export settings are not plot settings, so the plot is not reported as outdated.
    assert not any("settings have changed" in info.value for info in at.info)
    assert result["code"].startswith('"""Standalone plot exported by ROOT Explorer.')
    code_download = next(
        button for button in at.get("download_button") if button.key == "plot_export_download_code"
    )
    assert code_download.label == "Download plot code"


def test_repeated_static_plot_generation_does_not_accumulate_pyplot_figures(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)
    baseline = set(plt.get_fignums())

    at.button(key="plot_make").click().run()
    first_figure_reference = weakref.ref(at.session_state["plot_result"]["figure"])

    for _ in range(24):
        at.button(key="plot_make").click().run()
        assert not at.exception
        assert set(plt.get_fignums()) == baseline

    gc.collect()
    assert first_figure_reference() is None
    result = at.session_state["plot_result"]
    assert result["kind"] == "matplotlib"
    assert result["figure"].axes


def test_root_object_browser_shows_nontrivial_catalogue(catalogue_root_path) -> None:
    at = _load_root_file(make_app_test(), catalogue_root_path)

    assert not at.exception
    assert "Fields and objects" in [tab.label for tab in at.tabs]
    table = next(
        dataframe.value
        for dataframe in at.dataframe
        if {"ROOT class", "kind", "cycle", "path"}.issubset(dataframe.value.columns)
    )
    assert {
        "Events",
        "Analysis",
        "Analysis/nested",
        "Analysis/nested/Events",
        "Analysis/h_mass",
        "Control/h_mass",
        "Analysis/repeated",
        "metadata",
    }.issubset(set(table["path"]))
    assert table.loc[table["path"] == "Analysis/repeated", "cycle"].item() == 2

    object_table_index = next(
        i
        for i, dataframe in enumerate(at.dataframe)
        if {"ROOT class", "kind", "cycle", "path"}.issubset(dataframe.value.columns)
    )
    field_table_index = next(
        i
        for i, dataframe in enumerate(at.dataframe)
        if {"structure", "dtype"}.issubset(dataframe.value.columns)
    )
    assert object_table_index < field_table_index

    at.toggle(key="root_object_show_all_cycles").set_value(True).run()
    table = next(
        dataframe.value
        for dataframe in at.dataframe
        if {"ROOT class", "kind", "cycle", "path"}.issubset(dataframe.value.columns)
    )
    repeated = table[table["path"] == "Analysis/repeated"]
    assert repeated["cycle"].tolist() == [1, 2]


def test_object_only_root_file_remains_browseable(object_only_root_path) -> None:
    at = _load_root_file(make_app_test(), object_only_root_path)

    assert not at.exception
    assert [tab.label for tab in at.tabs] == ["ROOT objects", "Geometry"]
    assert any(
        "No TTrees or RNTuples containing event data were found" in info.value for info in at.info
    )
    table = next(
        dataframe.value
        for dataframe in at.dataframe
        if {"ROOT class", "kind", "cycle", "path"}.issubset(dataframe.value.columns)
    )
    assert set(table["path"]) >= {"Analysis", "Analysis/h_values", "Analysis/note"}
    assert "histogram" in set(table["kind"])
    assert "other" in set(table["kind"])


def test_object_only_root_file_can_render_histogram(object_only_root_path) -> None:
    """Persisted histogram plotting must work without any TTree/RNTuple."""
    at = _load_root_file(make_app_test(), object_only_root_path)
    at.session_state["root_inspector_open"] = (
        str(object_only_root_path),
        "Analysis/h_values;1",
        "TH1D",
    )
    at.run()

    assert not at.exception
    assert at.selectbox(key="hist_mode_Analysis/h_values;1").value == "Step"
    result = at.session_state["root_histogram_result"]
    assert result["kind"] == "matplotlib"
    assert result["figure"].axes[0].get_title()
    assert "read_histogram" in result["code"]
    download = next(
        button
        for button in at.get("download_button")
        if button.key == "histogram_export_download_code"
    )
    assert download.label == "Download plot code"


def test_new_single_particle_variable_controls_are_available(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)
    mode = at.selectbox(key="x_mode")

    assert mode.options[:8] == [
        "Direct branch values: A",
        "|A|",
        "Multiplicity per event",
        "nth object per event",
        "Sum per event",
        "Mean per event",
        "Max per event",
        "Min per event",
    ]
    assert {
        "|A|",
        "sqrt(A² + B² + C²)",
        "Energy (massless)",
        "Energy (with mass)",
        "Invariant mass (single particle)",
    }.issubset(mode.options)

    mode.select("Energy (with mass)").run()
    coordinate = at.selectbox(key="x_longitudinal_kind")
    assert coordinate.options == ["eta (pseudorapidity)", "y (rapidity)"]
    coordinate.select("y (rapidity)").run()
    assert at.selectbox(key="x_longitudinal_y").label == "x: y"


@pytest.mark.parametrize("mode", ["Energy (massless)", "Energy (with mass)"])
@pytest.mark.parametrize("prefix", ["x", "event_x"])
def test_choosing_rapidity_also_changes_the_branch(tmp_path, mode, prefix) -> None:
    path = tmp_path / "kinematics.root"
    with uproot.recreate(path) as file:
        file.mktree("Events", dict.fromkeys(("pt", "eta", "rapidity", "mass"), np.float64))
        file["Events"].extend({name: np.ones(2) for name in ("pt", "eta", "rapidity", "mass")})
    at = _load_root_file(make_app_test(), path)

    at.selectbox(key=f"{prefix}_mode").select(mode).run()
    assert at.selectbox(key=f"{prefix}_longitudinal_eta").value == "eta"
    at.selectbox(key=f"{prefix}_longitudinal_kind").select("y (rapidity)").run()
    assert at.selectbox(key=f"{prefix}_longitudinal_y").value == "rapidity"
    at.selectbox(key=f"{prefix}_longitudinal_kind").select("eta (pseudorapidity)").run()
    assert at.selectbox(key=f"{prefix}_longitudinal_eta").value == "eta"


def test_a_missing_rapidity_branch_is_pointed_out(tmp_path) -> None:
    path = tmp_path / "kinematics.root"
    fields = ("event", "pt", "eta", "pseudorapidity", "posY")
    with uproot.recreate(path) as file:
        file.mktree("Events", dict.fromkeys(fields, np.float64))
        file["Events"].extend({name: np.ones(2) for name in fields})
    at = _load_root_file(make_app_test(), path)

    def notes() -> list[str]:
        return [item.value for item in at.caption if "looks like a rapidity" in item.value]

    at.selectbox(key="x_mode").select("Energy (massless)").run()
    assert not notes()
    at.selectbox(key="x_longitudinal_kind").select("y (rapidity)").run()
    assert not at.exception
    assert len(notes()) == 1
    assert at.selectbox(key="x_longitudinal_y").value == "event"


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (["eta", "y", "rapidity"], "rapidity"),
        (["pseudorapidity", "Jet_y"], "Jet_y"),
        (["posY", "jetRapidity"], "jetRapidity"),
        (["energy", "posY", "pseudorapidity"], None),
    ],
)
def test_rapidity_default(options, expected) -> None:
    index = rapidity_default(options)
    assert (None if index is None else options[index]) == expected


@pytest.mark.parametrize(
    "names",
    [
        ("px", "py", "pz"),
        ("hit_px", "hit_py", "hit_pz"),
        ("posX", "posY", "posZ"),
        ("hit_pos_x", "hit_pos_y", "hit_pos_z"),
        ("x", "y", "z"),
    ],
)
def test_axes_start_with_different_components(tmp_path, names) -> None:
    path = tmp_path / "vectors.root"
    fields = ("event", *names)
    with uproot.recreate(path) as file:
        file.mktree("Events", dict.fromkeys(fields, np.float64))
        file["Events"].extend({name: np.ones(2) for name in fields})
    at = _load_root_file(make_app_test(), path)

    for plot, prefix in (("plot", ""), ("event_plot", "event_")):
        at.selectbox(key=f"{plot}_type").select("3D scatter interactive").run()
        assert tuple(at.selectbox(key=f"{prefix}{axis}_branch").value for axis in "xyz") == names


def test_field_detail_toggle_applies_badges_to_all_field_selectors(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)
    at.toggle(key="plot_show_field_details").set_value(True).run()

    badge = "Muon_pt  [jagged] [float32]"
    assert badge in at.selectbox(key="x_branch").options

    at.checkbox(key="plot_use_weights").check().run()
    assert "genWeight  [scalar] [float32]" in at.selectbox(key="plot_weight_branch").options

    at.number_input(key="plot_n_cuts").set_value(1).run()
    assert badge in at.selectbox(key="plot_cut_0_branch").options

    at.selectbox(key="plot_type").select("2D scatter").run()
    at.checkbox(key="plot_color_points").check().run()
    assert badge in at.selectbox(key="color_branch").options

    assert not any("[jagged]" in option for option in at.selectbox(key="event_x_branch").options)
    at.toggle(key="event_show_field_details").set_value(True).run()
    assert badge in at.selectbox(key="event_x_branch").options
    assert badge in at.selectbox(key="metric_branch").options


def test_event_reduction_explains_the_resulting_shape(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)
    at.toggle(key="plot_show_field_details").set_value(True).run()
    at.selectbox(key="x_mode").select("Sum per event").run()
    at.selectbox(key="x_branch").select("Muon_pt").run()

    assert any(
        "one event-level scalar per event from [jagged] [float32] input" in caption.value
        for caption in at.caption
    )


def test_app_labels_weighted_histogram_with_weight_sum(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)
    at.toggle(key="plot_show_field_details").set_value(True).run()
    at.selectbox(key="x_branch").select("Muon_pt").run()
    at.checkbox(key="plot_use_weights").check().run()
    assert "genWeight  [scalar] [float32]" in at.selectbox(key="plot_weight_branch").options
    at.button(key="plot_make").click().run()

    assert not at.exception
    axes = at.session_state["plot_result"]["figure"].axes[0]
    assert axes.get_ylabel() == "sum weights (genWeight)"


def test_histogram_kde_controls_offer_all_bandwidth_modes(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)

    at.checkbox(key="plot_show_kde").check().run()
    bandwidth = at.selectbox(key="plot_kde_bandwidth")
    assert bandwidth.options == ["Scott", "Silverman", "Custom factor"]
    bandwidth.select("Custom factor").run()
    assert at.number_input(key="plot_kde_custom_factor").value == 1.0

    at.selectbox(key="plot_type").select("2D histogram").run()
    assert at.checkbox(key="plot_show_kde").label == "Show KDE"


def test_scatter_correlations_use_full_filtered_sample_before_downsampling(tmp_path) -> None:
    root_path = tmp_path / "correlations.root"
    x = np.linspace(-5.0, 5.0, 3_000)
    y = x**3
    y[-1] = np.nan
    with uproot.recreate(root_path) as root_file:
        root_file.mktree("Events", {"x": x, "y": y})

    at = _load_root_file(make_app_test(), root_path)
    initial_dataframes = len(at.dataframe)
    at.selectbox(key="plot_type").select("2D scatter").run()
    at.selectbox(key="x_branch").select("x")
    at.selectbox(key="y_branch").select("y")
    at.number_input(key="plot_n_cuts").set_value(1).run()
    at.selectbox(key="plot_cut_0_branch").select("x")
    at.text_input(key="plot_cut_0_min").input("0").run()
    at.number_input(key="plot_max_points_2d").set_value(1_000).run()
    at.button(key="plot_make").click().run()

    limited = at.session_state["plot_result"]
    limited_correlation = limited["correlation_result"]
    assert limited_correlation.n_pairs == 1_499
    assert limited["summary"].iloc[0]["n"] == 1_499
    assert len(limited["figure"].axes[0].collections[0].get_offsets()) == 1_000
    assert len(at.dataframe) >= initial_dataframes + 2
    assert any(markdown.value == "#### Correlations" for markdown in at.markdown)

    at.number_input(key="plot_max_points_2d").set_value(2_000).run()
    at.button(key="plot_make").click().run()
    full = at.session_state["plot_result"]
    full_correlation = full["correlation_result"]

    assert len(full["figure"].axes[0].collections[0].get_offsets()) == 1_499
    assert full_correlation.pearson_r == pytest.approx(limited_correlation.pearson_r)
    assert full_correlation.spearman_rho == pytest.approx(limited_correlation.spearman_rho)


def test_app_warns_for_invalid_logarithmic_axis(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)
    at.selectbox(key="x_branch").select("Muon_eta").run()
    at.checkbox(key="plot_log_x").check().run()
    at.button(key="plot_make").click().run()

    assert not at.exception
    assert "plot_result" not in at.session_state
    assert any("strictly positive" in warning.value for warning in at.warning)


def test_app_applies_and_validates_explicit_axis_limits(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)
    at.selectbox(key="x_branch").select("Muon_pt").run()
    assert not any(widget.key == "plot_x_min" for widget in at.text_input)
    at.checkbox(key="plot_manual_axis_limits").check().run()
    at.text_input(key="plot_x_min").input("10").run()
    at.text_input(key="plot_x_max").input("80").run()
    at.button(key="plot_make").click().run()

    assert not at.exception
    assert at.session_state["plot_result"]["figure"].axes[0].get_xlim() == pytest.approx(
        (10.0, 80.0)
    )

    at.text_input(key="plot_x_min").input("100").run()
    at.text_input(key="plot_x_max").input("10").run()
    at.button(key="plot_make").click().run()

    assert not at.exception
    assert "plot_result" not in at.session_state
    assert any("minimum must be smaller" in warning.value for warning in at.warning)


def test_app_calculates_threshold_fractions_with_optional_weights(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)
    initial_dataframes = len(at.dataframe)
    at.selectbox(key="x_branch").select("Muon_pt").run()
    at.checkbox(key="plot_distribution_enabled").check().run()
    at.selectbox(key="plot_distribution_mode").select("Threshold").run()
    at.number_input(key="plot_threshold").set_value(50.0).run()
    at.button(key="plot_make").click().run()

    result = at.session_state["plot_result"]
    threshold = result["threshold_result"]
    assert threshold is not None
    assert not threshold.weighted
    assert threshold.below_count + threshold.above_count == threshold.total_count
    assert threshold.total_count == result["summary"].iloc[0]["n"]
    assert threshold.below_fraction + threshold.above_fraction == pytest.approx(1.0)
    assert len(at.dataframe) >= initial_dataframes + 2

    at.number_input(key="plot_n_cuts").set_value(1).run()
    at.selectbox(key="plot_cut_0_branch").select("Muon_pt").run()
    at.text_input(key="plot_cut_0_min").input("40").run()
    at.button(key="plot_make").click().run()
    cut_result = at.session_state["plot_result"]
    cut_threshold = cut_result["threshold_result"]
    assert cut_threshold.total_count == cut_result["summary"].iloc[0]["n"]
    assert cut_threshold.total_count < threshold.total_count

    at.checkbox(key="plot_use_weights").check().run()
    at.button(key="plot_make").click().run()
    weighted = at.session_state["plot_result"]["threshold_result"]
    assert weighted.weighted
    assert weighted.total_weight == pytest.approx(weighted.below_weight + weighted.above_weight)


def test_app_loads_rntuple_and_makes_static_plot(rntuple_path) -> None:
    at = _load_root_file(make_app_test(), rntuple_path)

    assert not at.exception
    assert (
        next(widget for widget in at.selectbox if widget.label == "Event container").value
        == "Events"
    )
    assert "Fields and objects" in [tab.label for tab in at.tabs]
    assert at.selectbox(key="x_mode").options[0] == "Direct field values: A"
    assert at.selectbox(key="x_branch").label == "x: field"
    assert at.toggle(key="plot_show_field_details").label == "Show field details in selectors"
    assert at.selectbox(key="x_branch").options.count("Muon_pt") == 1
    at.toggle(key="plot_show_field_details").set_value(True).run()
    assert "Muon_pt  [jagged] [float32]" in at.selectbox(key="x_branch").options
    assert "event  [scalar] [uint64]" in at.selectbox(key="x_branch").options
    at.selectbox(key="x_branch").select("Muon_pt").run()
    at.button(key="plot_make").click().run()

    assert not at.exception
    result = at.session_state["plot_result"]
    assert result["kind"] == "matplotlib"
    assert result["summary"].iloc[0]["n"] > 0


def test_app_updates_data_item_terminology_for_the_selected_container(
    mixed_event_containers_path,
) -> None:
    at = _load_root_file(make_app_test(), mixed_event_containers_path)
    container = next(widget for widget in at.selectbox if widget.label == "Event container")

    container.select("ntuples/Events").run()
    assert at.selectbox(key="x_mode").options[0] == "Direct field values: A"
    assert at.selectbox(key="x_branch").label == "x: field"

    container = next(widget for widget in at.selectbox if widget.label == "Event container")
    container.select("trees/Events").run()
    assert at.selectbox(key="x_mode").options[0] == "Direct branch values: A"
    assert at.selectbox(key="x_branch").label == "x: branch"


def test_app_ranks_events_and_makes_3d_event_plot(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)
    initial_dataframes = len(at.dataframe)
    at.button(key="rank_compute").click().run()
    assert not at.exception
    assert not at.session_state["rank_df"].empty
    assert at.session_state["rank_label"] == f"multiplicity({at.session_state['metric_branch']})"
    assert len(at.dataframe) > initial_dataframes

    at.selectbox(key="event_plot_type").select("3D scatter interactive").run()
    assert not at.checkbox(key="event_color_points").value
    at.selectbox(key="event_x_branch").select("Muon_px")
    at.selectbox(key="event_y_branch").select("Muon_py")
    at.selectbox(key="event_z_branch").select("Muon_pz").run()
    at.button(key="event_make").click().run()

    assert not at.exception
    result = at.session_state["event_plot_result"]
    assert result["kind"] == "plotly"
    assert result["figure"].data[0].type == "scatter3d"
    assert not any("settings have changed" in info.value for info in at.info)


def test_ranking_label_includes_absolute_value_transformation(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)
    at.selectbox(key="metric_branch").select("Muon_pt")
    at.selectbox(key="metric_mode").select("sum").run()
    next(widget for widget in at.checkbox if widget.label == "use absolute values").check().run()
    at.button(key="rank_compute").click().run()

    assert not at.exception
    assert at.session_state["rank_label"] == "sum(|Muon_pt|)"
    assert any("Metric: **sum(|Muon_pt|)**" in markdown.value for markdown in at.markdown)


@pytest.mark.parametrize(
    ("color_min", "color_max", "message"),
    [
        ("not-a-number", "", "color min must be a finite number"),
        ("nan", "", "color min must be a finite number"),
        ("10", "2", "color min must be smaller than color max"),
    ],
)
def test_3d_scatter_rejects_invalid_color_limits(
    root_path, color_min: str, color_max: str, message: str
) -> None:
    at = _load_root_file(make_app_test(), root_path)
    at.selectbox(key="plot_type").select("3D scatter interactive").run()
    at.checkbox(key="plot_color_points").check().run()
    at.text_input(key="plot_color_min_3d").input(color_min)
    at.text_input(key="plot_color_max_3d").input(color_max).run()
    at.button(key="plot_make").click().run()

    assert not at.exception
    assert any(message in warning.value for warning in at.warning)
    assert "plot_result" not in at.session_state


def test_3d_scatter_applies_valid_color_limits(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)
    at.selectbox(key="plot_type").select("3D scatter interactive").run()
    assert not at.checkbox(key="plot_color_points").value
    assert not any(widget.key == "plot_custom_colorbar" for widget in at.text_input)
    at.checkbox(key="plot_color_points").check().run()
    at.text_input(key="plot_color_min_3d").input("2.5")
    at.text_input(key="plot_color_max_3d").input("50").run()
    at.text_input(key="plot_custom_colorbar").input("muon pT").run()
    at.button(key="plot_make").click().run()

    assert not at.exception
    result = at.session_state["plot_result"]
    marker = result["figure"].data[0].marker
    assert marker.cmin == pytest.approx(2.5)
    assert marker.cmax == pytest.approx(50.0)
    assert marker.colorbar.title.text == "muon pT"
    clipping = result["color_clipping_result"]
    assert (clipping.color_min, clipping.color_max) == (2.5, 50.0)
    assert clipping.below_count + clipping.above_count > 0
    assert any(caption.value.startswith("Color clipping:") for caption in at.caption)


def test_ranking_selection_updates_event_index(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)
    at.button(key="rank_compute").click().run()

    ranked_events = at.session_state["rank_df"]["event"].astype(int).tolist()
    selected = ranked_events[-1]
    next(widget for widget in at.selectbox if widget.label == "jump to event").select(selected)
    next(widget for widget in at.button if widget.label == "Use selected event").click().run()

    assert not at.exception
    assert at.session_state["event_index"] == selected


def test_event_inspection_is_constrained_to_the_selected_entry_range(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)

    next(widget for widget in at.number_input if widget.label == "entry start").set_value(5).run()
    next(widget for widget in at.number_input if widget.label == "entry stop").set_value(10).run()

    event_index = next(widget for widget in at.number_input if widget.label == "event index")
    assert not at.exception
    assert event_index.min == 5
    assert event_index.max == 9
    assert event_index.value == 5
    assert at.session_state["event_index"] == 5


def test_changing_entry_range_resets_event_index_to_the_new_start(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)
    event_index = next(widget for widget in at.number_input if widget.label == "event index")
    event_index.set_value(3).run()

    next(widget for widget in at.number_input if widget.label == "entry start").set_value(5).run()

    event_index = next(widget for widget in at.number_input if widget.label == "event index")
    assert not at.exception
    assert event_index.min == 5
    assert event_index.value == 5
    assert at.session_state["event_index"] == 5


def test_app_loads_geometry_path(tiny_gdml_path, root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)
    at.checkbox(key="geometry_enabled").check().run()
    at.text_input(key="geometry_path").input(str(tiny_gdml_path)).run()

    assert not at.exception
    assert any("Loaded geometry" in success.value for success in at.success)


def test_app_calculates_quantile_and_marks_histogram(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)
    initial_dataframes = len(at.dataframe)
    at.selectbox(key="x_branch").select("Muon_pt").run()
    at.checkbox(key="plot_distribution_enabled").check().run()
    at.selectbox(key="plot_distribution_mode").select("Quantile").run()
    at.number_input(key="plot_quantile_percentile").set_value(50.0).run()
    at.button(key="plot_make").click().run()

    result = at.session_state["plot_result"]
    quantile = result["quantile_result"]
    assert quantile is not None
    assert quantile.value is not None
    assert len(at.dataframe) >= initial_dataframes + 2
    axes = result["figure"].axes[0]
    assert axes.lines[-1].get_xdata()[0] == pytest.approx(quantile.value)


def test_2d_scatter_offers_log_color_scale(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)
    at.selectbox(key="plot_type").select("2D scatter").run()
    at.checkbox(key="plot_color_points").check().run()
    assert at.checkbox(key="plot_log_color_2d").label == "Log colour scale"


def test_colour_controls_are_shared_by_2d_histogram_and_scatter(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)
    at.selectbox(key="plot_type").select("2D histogram").run()
    assert at.selectbox(key="plot_colorscale_hist2d").label == "Colour map"
    assert at.checkbox(key="plot_reverse_colorscale_hist2d").label == "Reverse colour map"
    assert at.checkbox(key="plot_log_z").label == "Log colour scale"
    assert at.text_input(key="plot_color_min_hist2d").label == "Colour minimum"
    assert at.text_input(key="plot_color_max_hist2d").label == "Colour maximum"
    assert at.text_input(key="plot_custom_colorbar").label == "Colour-bar label override"

    at.selectbox(key="plot_colorscale_hist2d").select("Greys").run()
    at.checkbox(key="plot_reverse_colorscale_hist2d").check().run()
    at.text_input(key="plot_color_max_hist2d").input("1").run()
    at.text_input(key="plot_custom_colorbar").input("muons").run()
    at.button(key="plot_make").click().run()
    assert not at.exception
    figure = at.session_state["plot_result"]["figure"]
    assert figure.axes[0].collections[0].cmap.name == "Greys_r"
    assert figure.axes[0].collections[0].norm.vmax == 1.0
    assert figure.axes[1].get_ylabel() == "muons"

    # The scatter colour bar label is only offered once points are coloured.
    at.selectbox(key="plot_type").select("2D scatter").run()
    assert not any(widget.key == "plot_custom_colorbar" for widget in at.text_input)
    at.checkbox(key="plot_color_points").check().run()
    assert at.selectbox(key="plot_colorscale_2d").label == "Colour map"
    assert at.text_input(key="plot_custom_colorbar").label == "Colour-bar label override"


@pytest.mark.parametrize(
    ("target", "classname", "dimension"),
    [
        ("histogram_1d;1", "TH1D", 1),
        ("histogram_2d;1", "TH2D", 2),
    ],
)
def test_histogram_open_action_from_browser(target, classname, dimension) -> None:
    """The browser must expose Open before an inspection session exists."""
    root_file = PROJECT_ROOT / "tests" / "data" / "test_objects.root"
    at = _load_root_file(make_app_test(), root_file)
    assert not at.exception
    assert at.button(key="root_object_open").label == "Open selected object"

    # Exercise the real controls rather than assigning root_inspector_open.
    selector = next(item for item in at.selectbox if item.label == "Object to inspect")
    option = f"{target.split(';')[0]} ({classname})"
    assert option in selector.options
    selector.select(option).run()
    assert not at.exception
    at.button(key="root_object_open").click().run()
    assert not at.exception
    opened = at.session_state["root_inspector_open"]
    assert opened[1:] == (target, classname)
    assert at.session_state["root_histogram_result"]["kind"] == "matplotlib"
    if dimension == 1:
        assert at.selectbox(key=f"hist_mode_{target}").value == "Step"
    else:
        assert at.selectbox(key="hist_colorscale").value == "Viridis"
        assert at.checkbox(key="hist_reverse_colorscale").value is False
        limits = [item for item in at.text_input if str(item.key).startswith("hist_color_m")]
        assert [item.value for item in limits] == ["", ""]


def test_histogram_open_action_object_only_file(object_only_root_path) -> None:
    """The fallback action must work without a TTree or RNTuple."""
    at = _load_root_file(make_app_test(), object_only_root_path)
    assert not at.exception
    assert at.button(key="root_object_open").label == "Open selected object"
    selector = next(item for item in at.selectbox if item.label == "Object to inspect")
    selector.select("Analysis/h_values (TH1D)").run()
    at.button(key="root_object_open").click().run()
    assert not at.exception
    assert at.session_state["root_inspector_open"][1] == "Analysis/h_values;1"
    assert at.session_state["root_histogram_result"]["kind"] == "matplotlib"


@pytest.mark.parametrize(
    ("target", "classname", "dimension"),
    [
        ("profile_1d;1", "TProfile", 1),
        ("nested/profile_2d;1", "TProfile2D", 2),
    ],
)
def test_profile_open_action_from_browser(target, classname, dimension) -> None:
    """Exercise the full browser workflow against the committed PyROOT profiles."""
    root_file = PROJECT_ROOT / "tests" / "data" / "test_objects.root"
    at = _load_root_file(make_app_test(), root_file)
    assert not at.exception
    assert at.button(key="root_object_open").label == "Open selected object"

    selector = next(item for item in at.selectbox if item.label == "Object to inspect")
    option = f"{target.split(';')[0]} ({classname})"
    assert option in selector.options, (
        "Regenerate tests/data/test_objects.root using tests/data/generate_graph_fixture.py"
    )
    selector.select(option).run()
    at.button(key="root_object_open").click().run()

    assert not at.exception
    assert at.session_state["root_inspector_open"][1:] == (target, classname)
    result = at.session_state["root_histogram_result"]
    assert result["kind"] == "matplotlib"
    assert target in result["code"]
    (caption,) = (
        item.value for item in at.caption if "Profile: bin values are means" in item.value
    )
    # Errors are only drawn in one dimension.
    assert ("Errors: standard error on the mean." in caption) == (dimension == 1)
    if dimension == 1:
        assert at.selectbox(key=f"hist_mode_{target}").value == "Error bars"
        assert result["figure"].axes[0].containers
    else:
        assert at.selectbox(key="hist_colorscale").value == "Viridis"
        assert len(result["figure"].axes) == 2  # Main plot and colour bar.


def test_fit_controls_run_end_to_end_and_preserve_histogram(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)
    assert at.checkbox(key="plot_fit_enabled").label == "Enable fit"
    at.checkbox(key="plot_fit_enabled").check().run()
    assert at.selectbox(key="plot_fit_model").options == [
        "Gaussian",
        "Exponential",
        "Crystal Ball",
        "Double-sided Crystal Ball",
        "Custom expression",
    ]
    assert at.checkbox(key="plot_fit_variances").value is False
    at.selectbox(key="x_branch").select("Muon_pt").run()
    at.button(key="plot_make").click().run()
    assert not at.exception
    result = at.session_state["plot_result"]
    assert result["fit_result"].objective == "Ordinary least squares"
    assert result["fit_result"].success
    assert any(patch.get_label() == "Gaussian fit" for patch in result["figure"].axes[0].patches)
    assert any("Histogram fit" in x.value for x in at.markdown)
    assert "def fit_histogram_1d(" in result["code"]

    at.checkbox(key="plot_fit_range_enabled").check().run()
    at.text_input(key="plot_fit_min").input("10000").run()
    at.text_input(key="plot_fit_max").input("10001").run()
    at.button(key="plot_make").click().run()
    assert not at.exception
    failed = at.session_state["plot_result"]
    assert not failed["fit_result"].success
    assert failed["figure"].axes[0].patches
    assert at.warning


def test_fit_controls_only_for_1d_histograms(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)
    assert at.checkbox(key="plot_fit_enabled")
    at.selectbox(key="plot_type").select("2D histogram").run()
    assert not [widget for widget in at.checkbox if widget.key == "plot_fit_enabled"]


def test_persisted_th1_fit_controls_use_same_backend(object_only_root_path) -> None:
    at = _load_root_file(make_app_test(), object_only_root_path)
    at.session_state["root_inspector_open"] = (
        str(object_only_root_path),
        "Analysis/h_values;1",
        "TH1D",
    )
    at.run()
    toggle = next(
        item
        for item in at.checkbox
        if str(item.key).endswith("_fit_enabled") and str(item.key).startswith("persisted_")
    )
    toggle.check().run()
    at.button(key="hist_make_plot").click().run()
    assert not at.exception
    result = at.session_state["root_histogram_result"]
    assert result["fit_result"] is not None
    assert result["fit_result"].objective == "Ordinary least squares"
    assert "def fit_histogram_1d(" in result["code"]


def test_custom_fit_controls_and_invalid_expression_keep_histogram(root_path):
    at = _load_root_file(make_app_test(), root_path)
    at.checkbox(key="plot_fit_enabled").check().run()
    at.selectbox(key="plot_fit_model").select("Custom expression").run()
    assert at.text_input(key="plot_fit_expression")
    at.text_input(key="plot_fit_expression").input("a*x + b").run()
    assert at.text_input(key="plot_fit_Custom expression_a_initial")
    assert at.text_input(key="plot_fit_Custom expression_b_lower")
    assert not [x for x in at.text_input if x.key == "plot_fit_Custom expression_A_initial"]
    at.selectbox(key="x_branch").select("Muon_pt").run()
    at.text_input(key="plot_fit_Custom expression_a_initial").input("1").run()
    at.text_input(key="plot_fit_Custom expression_b_initial").input("1").run()
    at.button(key="plot_make").click().run()
    assert not at.exception
    assert at.session_state["plot_result"]["figure"].axes
    at.text_input(key="plot_fit_expression").input("np.exp(x)").run()
    assert at.warning
    at.button(key="plot_make").click().run()
    assert not at.exception
    result = at.session_state["plot_result"]
    assert not result["fit_result"].success
    assert result["figure"].axes[0].patches


def test_persisted_histogram_custom_fit_controls(object_only_root_path):
    at = _load_root_file(make_app_test(), object_only_root_path)
    at.session_state["root_inspector_open"] = (
        str(object_only_root_path),
        "Analysis/h_values;1",
        "TH1D",
    )
    at.run()
    toggle = next(
        widget
        for widget in at.checkbox
        if str(widget.key).startswith("persisted_") and str(widget.key).endswith("_fit_enabled")
    )
    toggle.check().run()
    model = next(
        widget
        for widget in at.selectbox
        if str(widget.key).startswith("persisted_") and str(widget.key).endswith("_fit_model")
    )
    model.select("Custom expression").run()
    expression = next(
        widget
        for widget in at.text_input
        if str(widget.key).startswith("persisted_") and str(widget.key).endswith("_fit_expression")
    )
    assert expression.value
    at.button(key="hist_make_plot").click().run()
    assert not at.exception
    assert at.session_state["root_histogram_result"]["fit_result"] is not None


def test_manual_histogram_flow_controls_work_in_streamlit(root_path):
    at = _load_root_file(make_app_test(), root_path)
    assert not any(widget.key == "plot_hist_x_min" for widget in at.text_input)
    at.checkbox(key="plot_manual_histogram_limits").check().run()
    at.text_input(key="plot_hist_x_min").input("15").run()
    at.text_input(key="plot_hist_x_max").input("35").run()
    at.selectbox(key="plot_hist_flow_mode").select("fold").run()
    at.button(key="plot_make").click().run()
    assert not at.exception
    result = at.session_state["plot_result"]
    assert result["histogram_flow_mode"] == "fold"
    assert result["histogram_flow_summary"] is not None
    assert result["histogram_flow_summary"].lower == pytest.approx(15.0)
    assert result["histogram_flow_summary"].upper == pytest.approx(35.0)
    at.text_input(key="plot_hist_x_min").input("100").run()
    at.text_input(key="plot_hist_x_max").input("10").run()
    at.button(key="plot_make").click().run()
    assert not at.exception
    assert "plot_result" not in at.session_state
    assert any("Histogram minimum" in warning.value for warning in at.warning)


def test_histogram_analysis_controls_are_grouped_and_preserve_keys(root_path):
    at = _load_root_file(make_app_test(), root_path)
    assert not at.exception
    headings = [widget.value for widget in at.tabs[0].markdown]
    cuts = next(i for i, text in enumerate(headings) if "### Cuts" in text)
    analysis = next(i for i, text in enumerate(headings) if "### Histogram analysis" in text)
    assert cuts < analysis
    assert [expander.label for expander in at.tabs[0].expander][-2:] == ["Style", "Labels"]
    assert at.checkbox(key="plot_manual_histogram_limits").label == (
        "Custom histogram range and flow handling"
    )
    assert at.slider(key="plot_bins")
    assert at.checkbox(key="plot_show_kde")
    assert at.checkbox(key="plot_fit_enabled")
    assert at.checkbox(key="plot_manual_axis_limits")
    assert not any(widget.key == "plot_hist_flow_mode" for widget in at.selectbox)
    at.checkbox(key="plot_manual_histogram_limits").check().run()
    assert at.selectbox(key="plot_hist_flow_mode")
    assert at.text_input(key="plot_hist_x_min")
    assert at.text_input(key="plot_hist_x_max")

    at.selectbox(key="plot_type").select("2D histogram").run()
    assert any("### Histogram analysis" in widget.value for widget in at.tabs[0].markdown)
    assert at.slider(key="plot_bins_x")
    assert at.slider(key="plot_bins_y")
    assert at.checkbox(key="plot_show_contours")
    assert not any(widget.key == "plot_fit_enabled" for widget in at.checkbox)
    assert not any(widget.key == "plot_manual_histogram_limits" for widget in at.checkbox)

    at.selectbox(key="plot_type").select("2D scatter").run()
    assert not any("### Histogram analysis" in widget.value for widget in at.tabs[0].markdown)
    assert "Style" in [expander.label for expander in at.tabs[0].expander]


def test_normalisation_control_and_output_in_streamlit(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)
    assert not at.checkbox(key="plot_normalise_unit_area").value
    at.checkbox(key="plot_normalise_unit_area").check().run()
    at.button(key="plot_make").click().run()
    result = at.session_state["plot_result"]
    assert result["normalisation_result"].valid
    assert result["figure"].axes[0].get_ylabel() == "Normalised density"
    assert any("Unit-area density" in item.value for item in at.caption)
    assert result["code"] is not None
    assert "normalise_histogram_1d" in result["code"]

    labels = {button.label for button in at.get("download_button")}
    assert {"Download PNG", "Download PDF"} <= labels


def test_separate_flow_disables_and_clears_density_checkbox(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)
    at.checkbox(key="plot_normalise_unit_area").check().run()
    assert at.checkbox(key="plot_normalise_unit_area").value

    at.checkbox(key="plot_manual_histogram_limits").check().run()
    at.text_input(key="plot_hist_x_min").input("15").run()
    at.text_input(key="plot_hist_x_max").input("30").run()
    at.selectbox(key="plot_hist_flow_mode").select("separate").run()

    checkbox = at.checkbox(key="plot_normalise_unit_area")
    assert checkbox.disabled
    assert not checkbox.value
    assert not at.session_state["plot_normalise_unit_area"]

    at.button(key="plot_make").click().run()
    assert at.session_state["plot_result"]["normalisation_result"] is None

    at.selectbox(key="plot_hist_flow_mode").select("ignore").run()
    checkbox = at.checkbox(key="plot_normalise_unit_area")
    assert not checkbox.disabled
    assert not checkbox.value


def test_unit_area_control_is_1d_only(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)
    assert at.checkbox(key="plot_normalise_unit_area")
    at.selectbox(key="plot_type").select("2D histogram").run()
    assert not any(widget.key == "plot_normalise_unit_area" for widget in at.checkbox)


def test_event_plot_selectors_use_the_same_axis_labels_as_the_plotter(root_path) -> None:
    at = _load_root_file(make_app_test(), root_path)
    at.selectbox(key="event_plot_type").select("2D scatter").run()
    at.checkbox(key="event_color_points").check().run()
    assert at.selectbox(key="x_mode").label == "x: variable type"
    for axis in ["x", "y", "color"]:
        assert at.selectbox(key=f"event_{axis}_mode").label == f"{axis}: variable type"
    assert at.selectbox(key="event_x_branch").label == "x: branch"


@pytest.mark.parametrize("error", [OSError("no source"), ValueError("not bundleable")])
def test_graph_plot_survives_plot_code_export_failure(monkeypatch, error) -> None:
    def failing_export(spec):
        raise error

    monkeypatch.setattr(
        "root_explorer.plotting.graph_codegen.generate_graph_plot_code", failing_export
    )
    at = _load_root_file(make_app_test(), PROJECT_ROOT / "tests" / "data" / "test_objects.root")
    selector = next(item for item in at.selectbox if item.label == "Object to inspect")
    selector.select("plain_graph (TGraph)").run()
    at.button(key="root_object_open").click().run()

    assert not at.exception
    result = at.session_state["root_graph_result"]
    assert result["code"] is None
    assert result["figure"].axes
    assert any(f"Plot-code export unavailable: {error}" in w.value for w in at.warning)
    assert any(button.label == "Download PNG" for button in at.get("download_button"))


def test_static_plot_code_export_failure_keeps_the_plot(monkeypatch) -> None:
    from root_explorer.app import plotting

    def failing_export(request):
        raise OSError("could not get source code")

    monkeypatch.setattr(plotting, "generate_static_plot_code", failing_export)
    warnings: list[str] = []
    assert plotting._safe_generate_plot_code(None, warnings) is None  # type: ignore[arg-type]
    assert warnings == ["Plot-code export unavailable: could not get source code"]


def _write_cycles(path: Path) -> None:
    """Write two cycles of ``h``, filled once and twice, and one cycle of ``other``."""
    with uproot.recreate(path) as file:
        for entries in (1, 2):
            file["folder/h"] = np.histogram(np.zeros(entries), bins=3, range=(-1, 2))
        file["other"] = np.histogram(np.zeros(5), bins=3, range=(-1, 2))


def test_every_listed_cycle_can_be_opened(tmp_path) -> None:
    path = tmp_path / "cycles.root"
    _write_cycles(path)
    at = _load_root_file(make_app_test(), path)

    def selector():
        return next(box for box in at.selectbox if box.label == "Object to inspect")

    assert [option.split(" (")[0] for option in selector().options] == ["folder/h", "other"]
    at.toggle(key="root_object_show_all_cycles").set_value(True).run()
    names = [option.split(" (")[0] for option in selector().options]
    assert names == ["folder/h;1", "folder/h;2", "other"]

    for name, entries in (("folder/h;1", 1), ("folder/h;2", 2), ("folder/h;1", 1)):
        selector().select_index(names.index(name)).run()
        at.button(key="root_object_open").click().run()
        assert not at.exception
        assert at.session_state["root_inspector_open"][1] == name
        table = next(frame.value for frame in at.dataframe if "object" in frame.value.columns)
        assert [text.strip(" ↳") for text in table["object"]] == ["folder", "h;1", "h;2", "other"]
        contents = root_histograms.read_histogram(str(path), name).histogram.values()
        assert contents.sum() == entries


def test_object_labels_only_change_together_with_the_selector(tmp_path) -> None:
    path = tmp_path / "mixed.root"
    with uproot.recreate(path) as file:
        file["aa"] = np.histogram(np.zeros(1), bins=3, range=(-1, 2))
        file["mixed"] = "a text, which cannot be opened"
        file["mixed"] = np.histogram(np.zeros(2), bins=3, range=(-1, 2))
    at = _load_root_file(make_app_test(), path)
    # A browser would lose the selection if the labels of the same selector changed.
    seen = {}
    for all_cycles in (False, True):
        at.toggle(key="root_object_show_all_cycles").set_value(all_cycles).run()
        for query in ("", "mixed", "TH1D"):
            at.text_input(key="root_object_filter").input(query).run()
            box = next(item for item in at.selectbox if item.label == "Object to inspect")
            assert seen.setdefault(box.key, box.options) == box.options
            assert box.options[-1] == "mixed (TH1D)"


def test_replaced_file_and_unusual_names_keep_the_selector_unique(tmp_path) -> None:
    def selector(at):
        return next(box for box in at.selectbox if box.label == "Object to inspect")

    values, edges = np.zeros(3), np.arange(4.0)
    path = tmp_path / "names.root"
    with uproot.recreate(path) as file:
        file["h"] = (values, edges)
        file["h"] = (values, edges)
        file["h;1"] = (values, edges)
    at = _load_root_file(make_app_test(), path)
    at.toggle(key="root_object_show_all_cycles").set_value(True).run()
    options = [option.split(" (")[0] for option in selector(at).options]
    assert sorted(options) == ["h;1", "h;1;1", "h;2"]

    # Other classes give other labels, so the selector must be a new one.
    key = selector(at).key
    with uproot.recreate(path) as file:
        for name in ("h", "h", "h;1"):
            file[name] = (np.zeros((3, 3)), edges, edges)
    at.run()
    assert all("(TH2D)" in option for option in selector(at).options)
    assert selector(at).key != key
