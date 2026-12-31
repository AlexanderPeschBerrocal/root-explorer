"""Numerical ROOT histogram round-trip tests without a PyROOT test dependency."""

from __future__ import annotations

import io
import os
import subprocess
import sys
import types
from contextlib import redirect_stdout
from pathlib import Path

import hist
import matplotlib.pyplot as plt
import numpy as np
import pytest
import uproot
from conftest import _histogram
from matplotlib.colors import to_rgba
from streamlit.testing.v1 import AppTest
from uproot.writing.identify import to_TAxis, to_TH1x, to_TH2x, to_TProfile, to_TProfile2D

from root_explorer.analysis.fitting import FitConfig
from root_explorer.io.histograms import (
    UnsupportedHistogramError,
    histogram_from_object,
    read_histogram,
)
from root_explorer.plotting.histogram_codegen import generate_histogram_plot_code
from root_explorer.plotting.histograms import (
    HistogramPlotSpec,
    fit_persisted_histogram,
    histogram_errors,
    render_histogram_data,
    supports_per_unit_fit,
    visible_profile_occupancy,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_weighted_histogram_preserves_sumw2_flow_and_variable_bins(tmp_path):
    path = tmp_path / "weights.root"
    original = hist.Hist(
        hist.axis.Variable([0.0, 1.0, 4.0], underflow=True, overflow=True),
        storage=hist.storage.Weight(),
    )
    original.fill(np.array([-1.0, 0.5, 0.7, 3.0, 8.0]), weight=[9.0, 2.0, -3.0, 4.0, -5.0])
    with uproot.recreate(path) as root_file:
        root_file["weighted"] = original

    data = read_histogram(str(path), "weighted;1")
    np.testing.assert_allclose(data.histogram.axes[0].edges, [0.0, 1.0, 4.0])
    np.testing.assert_allclose(data.histogram.values(flow=True), [9.0, -1.0, 4.0, -5.0])
    np.testing.assert_allclose(data.histogram.variances(flow=True), [81.0, 13.0, 16.0, 25.0])
    np.testing.assert_allclose(histogram_errors(data), [np.sqrt(13.0), 4.0])


def _axis(name: str, title: str):
    return to_TAxis(fName=name, fTitle=title, fNbins=2, fXmin=0.0, fXmax=2.0)


def test_root_profile_mean_errors_and_axis_metadata(tmp_path):
    path = tmp_path / "profile.root"
    profile = to_TProfile(
        fName="profile",
        fTitle="Mean energy;Position;Energy [GeV]",
        data=np.array([0.0, 6.0, 9.0, 0.0], dtype=np.float64),
        fEntries=5.0,
        fTsumw=5.0,
        fTsumw2=5.0,
        fTsumwx=0.0,
        fTsumwx2=0.0,
        fTsumwy=15.0,
        fTsumwy2=55.0,
        fSumw2=np.array([0.0, 20.0, 35.0, 0.0]),
        fBinEntries=np.array([0.0, 2.0, 3.0, 0.0]),
        fBinSumw2=np.array([], dtype=np.float64),
        fXaxis=_axis("xaxis", "Position [cm]"),
    )
    with uproot.recreate(path) as root_file:
        root_file["profile"] = profile

    with uproot.open(path) as root_file:
        original = root_file["profile"]
        expected_errors = original.errors()
        expected_mean = original.values()

    data = read_histogram(str(path), "profile")
    assert data.classname == "TProfile"
    assert data.kind == "MEAN"
    assert data.is_profile
    np.testing.assert_allclose(data.histogram.values(), expected_mean)
    np.testing.assert_allclose(histogram_errors(data), expected_errors)
    assert data.title == "Mean energy"
    assert data.x_label == "Position [cm]"
    assert data.y_label == "Energy [GeV]"

    figure = render_histogram_data(data, {"fig_width": 7, "fig_height": 5}, {})
    try:
        assert figure.axes[0].get_ylabel() == "Energy [GeV]"
        assert figure.axes[0].containers  # Default profile presentation includes error bars.
    finally:
        import matplotlib.pyplot as plt

        plt.close(figure)


def test_root_profile2d_fallback_retains_mean_and_errors(tmp_path):
    path = tmp_path / "profile2d.root"
    raw = np.zeros(16, dtype=np.float64)
    entries = np.zeros(16, dtype=np.float64)
    second_moment = np.zeros(16, dtype=np.float64)
    raw[5] = 6.0
    entries[5] = 2.0
    second_moment[5] = 20.0

    profile = to_TProfile2D(
        fName="profile2d",
        fTitle="Mean response;eta;pt;response",
        data=raw,
        fEntries=2.0,
        fTsumw=2.0,
        fTsumw2=2.0,
        fTsumwx=0.0,
        fTsumwx2=0.0,
        fTsumwy=0.0,
        fTsumwy2=0.0,
        fTsumwxy=0.0,
        fTsumwz=6.0,
        fTsumwz2=20.0,
        fSumw2=second_moment,
        fBinEntries=entries,
        fBinSumw2=np.array([], dtype=np.float64),
        fXaxis=_axis("xaxis", "eta"),
        fYaxis=_axis("yaxis", "pt"),
    )
    with uproot.recreate(path) as root_file:
        root_file["nested/profile2d"] = profile

    with uproot.open(path) as root_file:
        source = root_file["nested/profile2d"]
        expected_values = source.values(flow=True)
        expected_variances = source.variances(flow=True)

    data = read_histogram(str(path), "nested/profile2d;1")
    assert data.histogram.ndim == 2
    assert data.kind == "MEAN"
    np.testing.assert_allclose(data.histogram.values(flow=True), expected_values)
    np.testing.assert_allclose(data.histogram.variances(flow=True), expected_variances)
    assert data.colorbar_label == "response"
    assert data.x_label == "eta"
    assert data.y_label == "pt"


def test_export_executes_without_root_explorer_import(tmp_path):
    path = tmp_path / "histogram.root"
    with uproot.recreate(path) as root_file:
        root_file["hist"] = np.histogram([1.5, 2.5, 2.6], bins=3, range=(1.0, 4.0))

    spec = HistogramPlotSpec(
        str(path),
        "hist;1",
        {"fig_width": 7.0, "fig_height": 5.0, "histogram_mode": "Step"},
        {"title": "Reproducible"},
    )
    source = generate_histogram_plot_code(spec)
    assert "from root_explorer" not in source
    assert "import streamlit" not in source
    export = tmp_path / "hist_export.py"
    export.write_text(source, encoding="utf-8")
    environment = os.environ.copy()
    environment["MPLBACKEND"] = "Agg"
    result = subprocess.run(
        [sys.executable, str(export)],
        capture_output=True,
        text=True,
        env=environment,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_sparse_profile1d_distinguishes_empty_bins_from_measured_zero(tmp_path):
    """Occupancy must not be inferred from the value or error of a bin."""
    import matplotlib.pyplot as plt

    from root_explorer.plotting.histograms import visible_profile_occupancy

    path = tmp_path / "sparse_profile1d.root"
    # Three regular bins: empty, occupied with mean zero, occupied with mean 3.
    # One underflow observation proves occupancy retains flow semantics.
    root_file_data = to_TProfile(
        fName="sparse",
        fTitle="Sparse profile;x;mean",
        data=np.array([8.0, 0.0, 0.0, 6.0, 0.0]),
        fEntries=4.0,
        fTsumw=4.0,
        fTsumw2=4.0,
        fTsumwx=0.0,
        fTsumwx2=0.0,
        fTsumwy=14.0,
        fTsumwy2=52.0,
        fSumw2=np.array([64.0, 0.0, 0.0, 20.0, 0.0]),
        fBinEntries=np.array([1.0, 0.0, 1.0, 2.0, 0.0]),
        fBinSumw2=np.array([], dtype=float),
        fXaxis=to_TAxis(fName="xaxis", fTitle="x", fNbins=3, fXmin=0, fXmax=3),
    )
    with uproot.recreate(path) as root_file:
        root_file["sparse"] = root_file_data
    data = read_histogram(str(path), "sparse")
    np.testing.assert_array_equal(data.profile_entries, [1.0, 0.0, 1.0, 2.0, 0.0])
    np.testing.assert_array_equal(data.histogram.values(), [0.0, 0.0, 3.0])
    np.testing.assert_array_equal(visible_profile_occupancy(data), [False, True, True])

    # Markers must not include the empty bin; a genuine zero mean must remain.
    fig = render_histogram_data(
        data,
        {"fig_width": 6, "fig_height": 4, "histogram_mode": "Error bars"},
        {},
    )
    try:
        points = fig.axes[0].lines[0]
        np.testing.assert_allclose(points.get_xdata(), [1.5, 2.5])
        np.testing.assert_allclose(points.get_ydata(), [0.0, 3.0])
    finally:
        plt.close(fig)

    # Step and filled modes must break across missing bins, not invent zeros.
    for mode in ("Step", "Filled", "Step + error bars"):
        fig = render_histogram_data(
            data, {"fig_width": 6, "fig_height": 4, "histogram_mode": mode}, {}
        )
        try:
            vertices = fig.axes[0].patches[0].get_path().vertices
            # Matplotlib discards non-finite staircase segments from the
            # Path. No vertex may remain in the empty first bin (x < 1).
            assert len(vertices) > 0
            assert np.min(vertices[:, 0]) >= 1.0
            if mode == "Step + error bars":
                step_color = to_rgba(fig.axes[0].patches[0].get_edgecolor())
                marker_color = to_rgba(fig.axes[0].lines[0].get_color())
                assert step_color == marker_color == to_rgba("tab:blue")
        finally:
            plt.close(fig)
    np.testing.assert_array_equal(data.histogram.values(), [0.0, 0.0, 3.0])


def test_sparse_profile2d_masks_empty_cells_but_not_measured_zero(tmp_path):
    """Profile occupancy is stored in ROOT's effective bin-entry array."""
    import matplotlib.pyplot as plt

    from root_explorer.plotting.histograms import visible_profile_occupancy

    path = tmp_path / "sparse_profile2d.root"
    raw = np.zeros(16)
    raw[5] = 0.0  # Bin (0, 0) is occupied, with mean exactly zero.
    raw[10] = 6.0  # Bin (1, 1) is occupied, with mean three.
    entries = np.zeros(16)
    entries[[5, 10]] = 2.0
    second_moment = np.zeros(16)
    second_moment[[5, 10]] = [2.0, 20.0]
    profile = to_TProfile2D(
        fName="sparse2d",
        fTitle="Sparse 2D;x;y;mean",
        data=raw,
        fEntries=4.0,
        fTsumw=4.0,
        fTsumw2=4.0,
        fTsumwx=0.0,
        fTsumwx2=0.0,
        fTsumwy=0.0,
        fTsumwy2=0.0,
        fTsumwxy=0.0,
        fTsumwz=6.0,
        fTsumwz2=22.0,
        fSumw2=second_moment,
        fBinEntries=entries,
        fBinSumw2=np.array([], dtype=float),
        fXaxis=_axis("xaxis", "x"),
        fYaxis=_axis("yaxis", "y"),
    )
    with uproot.recreate(path) as root_file:
        root_file["sparse2d"] = profile
    data = read_histogram(str(path), "sparse2d")
    expected_occupancy = np.array([[True, False], [False, True]])
    np.testing.assert_array_equal(visible_profile_occupancy(data), expected_occupancy)
    np.testing.assert_array_equal(data.histogram.values(), [[0.0, 0.0], [0.0, 3.0]])

    for style in (
        {"fig_width": 6, "fig_height": 4},
        {"fig_width": 6, "fig_height": 4, "log_z": True},
    ):
        fig = render_histogram_data(data, style, {})
        try:
            mesh = fig.axes[0].collections[0]
            masked = np.ma.getmaskarray(mesh.get_array()).reshape(2, 2)
            expected = ~expected_occupancy.T
            if style.get("log_z"):
                expected |= np.array([[True, False], [False, False]])
            np.testing.assert_array_equal(masked, expected)
            if not style.get("log_z"):
                np.testing.assert_allclose(np.ma.compressed(mesh.get_array()), [0, 3])
        finally:
            plt.close(fig)

    np.testing.assert_array_equal(data.histogram.values(), [[0.0, 0.0], [0.0, 3.0]])


def test_persisted_2d_histogram_colour_settings_and_export(tmp_path) -> None:
    import matplotlib.pyplot as plt

    path = tmp_path / "colour.root"
    with uproot.recreate(path) as root_file:
        root_file["h2"] = np.histogram2d([0.1, 0.1, 0.6, 0.9], [0.1, 0.6, 0.6, 0.9], bins=2)
    style = {
        "fig_width": 6,
        "fig_height": 4,
        "colorscale": "Cividis",
        "reverse_colorscale": True,
        "color_min_text": "1.5",
        "color_max_text": "",
    }
    labels = {"custom_z": "stored entries"}
    figure = render_histogram_data(read_histogram(str(path), "h2"), style, labels)
    try:
        mesh = figure.axes[0].collections[0]
        assert mesh.cmap.name == "cividis_r"
        assert mesh.norm.vmin == 1.5
        assert mesh.colorbar.extend == "min"
        assert figure.axes[1].get_ylabel() == "stored entries"
    finally:
        plt.close(figure)

    source = generate_histogram_plot_code(HistogramPlotSpec(str(path), "h2", style, labels))
    assert "from root_explorer" not in source
    # Register the generated code as a real module so its dataclasses resolve.
    module = types.ModuleType("exported_histogram")
    sys.modules[module.__name__] = module
    try:
        exec(compile(source, "exported_histogram.py", "exec"), module.__dict__)
        plot = module.PLOT
        exported = module.render_histogram_data(
            module.read_histogram(plot.root_path, plot.object_path), plot.style, plot.labels
        )
    finally:
        sys.modules.pop(module.__name__, None)
    try:
        assert exported.axes[0].collections[0].cmap.name == "cividis_r"
        assert exported.axes[0].collections[0].norm.vmin == 1.5
        assert exported.axes[1].get_ylabel() == "stored entries"
    finally:
        plt.close(exported)


def _profile_with_mode(path, mode, *, two_dimensional=False):
    """Bins: 100 values alternating 0 and 2, four values of 3, weighted, empty."""
    entries = np.array([100.0, 4.0, 3.0, 0.0])
    sum_w2 = np.array([100.0, 4.0, 5.0, 0.0])
    sums = np.array([100.0, 12.0, 6.0, 0.0])
    squares = np.array([200.0, 36.0, 18.0, 0.0])
    axis = {"fNbins": 4, "fXmin": 0.0, "fXmax": 4.0}

    def with_flow(values):
        if not two_dimensional:
            return np.concatenate(([0.0], values, [0.0]))
        full = np.zeros((3, 6))
        full[1, 1:5] = values
        return full.ravel()

    moments = ["fTsumw", "fTsumw2", "fTsumwx", "fTsumwx2", "fTsumwy", "fTsumwy2"]
    arguments = {
        "fName": "profile",
        "fTitle": "",
        "data": with_flow(sums),
        "fEntries": 107.0,
        "fSumw2": with_flow(squares),
        "fBinEntries": with_flow(entries),
        "fBinSumw2": with_flow(sum_w2),
        "fErrorMode": mode,
        "fXaxis": to_TAxis(fName="xaxis", fTitle="", **axis),
    }
    if two_dimensional:
        moments += ["fTsumwxy", "fTsumwz", "fTsumwz2"]
        arguments["fYaxis"] = to_TAxis(fName="yaxis", fTitle="", fNbins=1, fXmin=0.0, fXmax=1.0)
    build = to_TProfile2D if two_dimensional else to_TProfile
    with uproot.recreate(path) as root_file:
        root_file["profile"] = build(**arguments, **dict.fromkeys(moments, 1.0))
    return str(path)


@pytest.mark.parametrize("two_dimensional", [False, True])
@pytest.mark.parametrize(
    ("mode", "expected", "description"),
    [
        # The weighted bin has sum(w) = 3, sum(w^2) = 5, mean 2 and spread sqrt(2).
        (0, [0.1, 0, np.sqrt(2 / (9 / 5)), 0], "standard error on the mean"),
        (1, [1, 0, np.sqrt(2), 0], "spread"),
        (2, [0.1, 1 / np.sqrt(48), np.sqrt(2 / (9 / 5)), 0], "integer"),
        (3, [0.1, 0.5, 1 / np.sqrt(3), 0], "1/√(sum of weights)"),
    ],
)
def test_profile_errors_follow_the_stored_mode(
    tmp_path, mode, expected, description, two_dimensional
):
    path = _profile_with_mode(tmp_path / "p.root", mode, two_dimensional=two_dimensional)
    data = read_histogram(path, "profile")
    np.testing.assert_allclose(np.ravel(histogram_errors(data)), expected, atol=1e-12)
    np.testing.assert_allclose(np.ravel(data.histogram.values()), [1, 3, 2, 0])
    assert np.ravel(visible_profile_occupancy(data)).tolist() == [True, True, True, False]
    assert description in data.error_description


def test_the_app_names_the_stored_profile_error_mode(tmp_path):
    path = _profile_with_mode(tmp_path / "p.root", 1)
    at = AppTest.from_file(PROJECT_ROOT / "streamlit_app.py", default_timeout=30).run()
    at.text_input(key="root_path").input(path).run()
    at.button(key="root_object_open").click().run()
    assert not at.exception
    (caption,) = (item.value for item in at.caption if "Profile: bin values" in item.value)
    assert "Errors: spread" in caption


def test_an_unknown_profile_error_mode_is_refused(tmp_path):
    path = _profile_with_mode(tmp_path / "p.root", 7)
    with pytest.raises(UnsupportedHistogramError, match="Unknown profile error mode 7"):
        read_histogram(path, "profile")


def test_negative_bins_without_sumw2_keep_their_error(tmp_path):
    path = tmp_path / "negative.root"
    contents = np.array([4.0, -9.0, 16.0, 25.0, 9.0, 0.0])
    with uproot.recreate(path) as root_file:
        root_file["plain"] = (contents, np.arange(7.0))
    data = read_histogram(str(path), "plain")
    np.testing.assert_allclose(histogram_errors(data), [2, 3, 4, 5, 3, 0])
    result = fit_persisted_histogram(
        data, FitConfig("Custom expression", expression="a*x + b", use_variances=True)
    )
    assert (result.bins_used, result.bins_excluded) == (5, 1)


def _buffered(first, *, automatic_range=False, classname="TH1D", contents=None):
    """A histogram as ROOT writes it; ``first`` is the number of unbinned entries."""
    maximum = 0.0 if automatic_range else 4.0
    axis = {"fTitle": "", "fNbins": 4, "fXmin": 0.0, "fXmax": maximum}
    arguments = {
        "fName": "buffered",
        "fTitle": "",
        "data": np.zeros(6) if contents is None else np.array([0.0, *contents, 0.0]),
        "fXaxis": to_TAxis(fName="xaxis", **axis),
    }
    moments = ["fEntries", "fTsumw", "fTsumw2", "fTsumwx", "fTsumwx2"]
    if classname == "TProfile":
        moments += ["fTsumwy", "fTsumwy2"]
        arguments |= {name: np.zeros(6) for name in ("fSumw2", "fBinEntries", "fBinSumw2")}
        build = to_TProfile
    elif classname == "TH2D":
        moments += ["fTsumwy", "fTsumwy2", "fTsumwxy"]
        arguments |= {"data": np.zeros(36), "fYaxis": to_TAxis(fName="yaxis", **axis)}
        arguments["fSumw2"] = None
        build = to_TH2x
    elif classname == "TProfile2D":
        moments += ["fTsumwy", "fTsumwy2", "fTsumwxy", "fTsumwz", "fTsumwz2"]
        arguments |= {"data": np.zeros(36), "fYaxis": to_TAxis(fName="yaxis", **axis)}
        arguments |= {name: np.zeros(36) for name in ("fSumw2", "fBinEntries", "fBinSumw2")}
        build = to_TProfile2D
    else:
        arguments["fSumw2"] = None
        build = to_TH1x
    # Each entry has a weight and its coordinates; big-endian as in the file.
    values_per_entry = {"TH1D": 2, "TH2D": 3, "TProfile": 3, "TProfile2D": 4}[classname]
    buffer = np.concatenate(([first], np.ones(100 * values_per_entry))).astype(">f8")
    return build(
        **arguments, **dict.fromkeys(moments, 0.0), fBuffer=buffer, fBufferSize=len(buffer)
    )


@pytest.mark.parametrize("automatic_range", [False, True])
@pytest.mark.parametrize("classname", ["TH1D", "TH2D", "TProfile", "TProfile2D"])
def test_unbinned_buffered_entries_are_refused(tmp_path, classname, automatic_range):
    path = tmp_path / "buffered.root"
    with uproot.recreate(path) as root_file:
        root_file["h"] = _buffered(100.0, automatic_range=automatic_range, classname=classname)
    message = f"This {classname} was saved before ROOT filled its 100 buffered entries into bins"
    with pytest.raises(UnsupportedHistogramError, match=message):
        read_histogram(str(path), "h")


def test_unbinned_entries_are_refused_if_other_entries_are_in_the_bins(tmp_path):
    # ROOT writes this if SetBuffer is called after some entries were filled.
    path = tmp_path / "buffered.root"
    with uproot.recreate(path) as root_file:
        root_file["h"] = _buffered(50.0, contents=[10.0, 20.0, 30.0, 40.0])
    with pytest.raises(UnsupportedHistogramError, match=r"50 buffered entries .* are missing"):
        read_histogram(str(path), "h")


@pytest.mark.parametrize("first", [0.0, -100.0])
def test_a_buffer_without_unbinned_entries_is_accepted(tmp_path, first):
    # ROOT can keep the buffer with a count of zero or, if it held all entries, a
    # negative count after filling its entries into bins.
    path = tmp_path / "buffered.root"
    contents = [10.0, 20.0, 30.0, 40.0]
    with uproot.recreate(path) as root_file:
        root_file["h"] = _buffered(first, contents=contents)
    assert read_histogram(str(path), "h").histogram.values().tolist() == contents


def test_an_object_without_a_buffer_member_is_accepted():
    histogram = _buffered(100.0, contents=[1.0, 2.0, 3.0, 4.0])
    for base in histogram.bases:
        base._members.pop("fBuffer", None)
    assert histogram.member("fBuffer", none_if_missing=True) is None
    assert histogram_from_object(histogram).histogram.values().tolist() == [1, 2, 3, 4]


def test_the_app_and_the_export_explain_buffered_entries(tmp_path):
    path = tmp_path / "buffered.root"
    with uproot.recreate(path) as root_file:
        root_file["h"] = _buffered(100.0)
    at = AppTest.from_file(PROJECT_ROOT / "streamlit_app.py", default_timeout=30).run()
    at.text_input(key="root_path").input(str(path)).run()
    at.button(key="root_object_open").click().run()
    assert not at.exception
    assert any("100 buffered entries" in item.value for item in at.warning)
    assert "root_histogram_result" not in at.session_state

    spec = HistogramPlotSpec(str(path), "h;1", {"fig_width": 7.0, "fig_height": 5.0}, {})
    namespace = types.ModuleType("exported_buffer")
    sys.modules[namespace.__name__] = namespace
    try:
        exec(generate_histogram_plot_code(spec), namespace.__dict__)
        with pytest.raises(ValueError, match="100 buffered entries"):
            namespace.main()
    finally:
        sys.modules.pop(namespace.__name__, None)


@pytest.mark.parametrize(
    ("model", "log_y", "size", "sample"),
    [("Exponential", True, (8.0, 6.0), (1.0, 5000)), ("Gaussian", False, (4.0, 3.0), (2.0, 100))],
)
def test_exported_fit_has_the_layout_of_the_app(tmp_path, monkeypatch, model, log_y, size, sample):
    path = tmp_path / "fit.root"
    values = np.random.default_rng(1).exponential(*sample)
    with uproot.recreate(path) as root_file:
        root_file["hist"] = np.histogram(values, bins=30, range=(0, 12))
    at = AppTest.from_file(PROJECT_ROOT / "streamlit_app.py", default_timeout=30).run()
    at.text_input(key="root_path").input(str(path)).run()
    at.button(key="root_object_open").click().run()
    at.slider(key="hist_fig_width").set_value(size[0]).run()
    at.slider(key="hist_fig_height").set_value(size[1]).run()
    next(item for item in at.checkbox if item.label == "Log y-axis").set_value(log_y).run()
    next(item for item in at.checkbox if item.label == "Enable fit").check().run()
    assert not any("per unit of x" in item.label for item in at.checkbox)
    next(item for item in at.selectbox if item.label == "Fit model").select(model).run()
    at.button(key="hist_make_plot").click().run()
    assert not at.exception
    result = at.session_state["root_histogram_result"]
    assert result["fit_result"].success

    monkeypatch.setattr(plt, "show", lambda: None)
    module = types.ModuleType("exported_fit")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    exec(result["code"], module.__dict__)
    module.main()
    exported = plt.gcf()
    try:
        np.testing.assert_allclose(
            exported.axes[0].get_position().bounds,
            result["figure"].axes[0].get_position().bounds,
            atol=1e-6,
        )
    finally:
        plt.close(exported)


def test_per_unit_choice_distinguishes_unequal_bins_from_roundoff(tmp_path):
    path = tmp_path / "widths.root"
    # Keep the original variable edges, including differences below 1e-5.
    with uproot.recreate(path) as file:
        file["unequal"] = _histogram([0, 1, 2.000005, 3.000014], [1, 1, 1])
        file["equal"] = _histogram(1e9 + np.linspace(0, 1, 11), np.ones(10))
    assert supports_per_unit_fit(read_histogram(str(path), "unequal"))
    assert not supports_per_unit_fit(read_histogram(str(path), "equal"))


@pytest.mark.parametrize(
    ("axis", "expected"),
    [
        (hist.axis.Regular(29, 1e9, 1e9 + 2.9), False),
        (hist.axis.Regular(4, 1, 16, transform=hist.axis.transform.log), True),
        # At 1e15 the spacing between adjacent floats is 0.125.
        (hist.axis.Variable(1e15 + np.array([0, 1, 2.125, 3.125, 4.25])), False),
        (hist.axis.Variable(1e15 + np.array([0, 1.125, 2.125, 3.375, 4.5])), True),
        (hist.axis.Variable(1e15 + np.array([0, 1, 2.5, 3.5, 5])), True),
    ],
)
def test_per_unit_choice_uses_physical_bin_widths(tmp_path, axis, expected):
    path = tmp_path / "physical_widths.root"
    with uproot.recreate(path) as file:
        file["h"] = hist.Hist(axis)
    assert supports_per_unit_fit(read_histogram(str(path), "h")) is expected


def test_per_unit_error_bars_require_stored_variances(tmp_path):
    path = tmp_path / "efficiency.root"
    edges = [0, 1, 3, 6]
    values = [0.25] * 3
    with uproot.recreate(path) as file:
        file["plain"] = _histogram(edges, values)
        file["weighted"] = _histogram(edges, values, variances=[0.01] * 3)
    plain = read_histogram(str(path), "plain")
    np.testing.assert_allclose(histogram_errors(plain), 0.5)
    assert histogram_errors(plain, per_unit=True) is None
    weighted = read_histogram(str(path), "weighted")
    np.testing.assert_allclose(histogram_errors(weighted, per_unit=True), 0.1)


def test_unequal_bin_fit_per_unit_is_opt_in_and_exported(tmp_path, monkeypatch):
    path = tmp_path / "flat.root"
    edges = np.array([0, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 10])
    with uproot.recreate(path) as file:
        file["density"] = (np.full(len(edges) - 1, 100.0), edges)
    at = AppTest.from_file(PROJECT_ROOT / "streamlit_app.py", default_timeout=30).run()
    at.text_input(key="root_path").input(str(path)).run()
    at.button(key="root_object_open").click().run()
    mode = next(item for item in at.selectbox if item.label == "Drawing mode")
    mode.select("Step + error bars").run()
    next(item for item in at.checkbox if item.label == "Enable fit").check().run()
    next(item for item in at.selectbox if item.label == "Fit model").select("Exponential").run()
    at.button(key="hist_make_plot").click().run()
    per_unit = next(item for item in at.checkbox if "per unit of x" in item.label)
    assert not per_unit.value
    default = at.session_state["root_histogram_result"]
    assert default["fit_result"].parameters["k"] < -0.5
    assert default["figure"].axes[0].containers[0].has_yerr
    per_unit.check().run()
    assert any("settings have changed" in info.value for info in at.info)
    at.button(key="hist_make_plot").click().run()
    assert not at.exception
    result = at.session_state["root_histogram_result"]
    assert result["fit_result"].success
    assert result["fit_result"].parameters == pytest.approx({"A": 100, "k": 0}, abs=1e-7)
    model = next(item for item in at.caption if item.value.startswith("Model function:"))
    assert "average" in model.help
    warning = "Error bars omitted for per-unit contents or averages without stored Sumw2."
    assert any(item.value == warning for item in at.warning)

    monkeypatch.setattr(plt, "show", lambda: None)
    module = types.ModuleType("exported_per_unit")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    exec(result["code"], module.__dict__)
    with redirect_stdout(io.StringIO()) as output:
        module.main()
    exported = plt.gcf()
    try:
        assert f"ROOT Explorer warning: {warning}" in output.getvalue().splitlines()
        for figure in (result["figure"], exported):
            ax = figure.axes[0]
            np.testing.assert_allclose(ax.patches[1].get_data().values, 100)
            assert not ax.containers[0].has_yerr
            np.testing.assert_allclose(ax.containers[0].lines[0].get_ydata(), 100)
    finally:
        plt.close(exported)

    # Without Sumw2, a density has no count-based uncertainty to use for weighting.
    weighted = fit_persisted_histogram(
        read_histogram(str(path), "density"),
        FitConfig("Exponential", use_variances=True),
        per_unit=True,
    )
    assert not weighted.success
    assert "variances" in weighted.message


@pytest.mark.parametrize("use_variances", [False, True])
def test_per_unit_fit_matches_explicit_bin_integrals(tmp_path, use_variances):
    path = tmp_path / "weighted.root"
    edges = np.array([0, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 10])
    widths = np.diff(edges)
    values = np.array([100, 98, 94, 91, 72, 67, 44, 18])
    errors = np.array([4, 3, 2, 0, 1, 2, 1, 3])
    with uproot.recreate(path) as file:
        file["density"] = _histogram(edges, values, variances=errors**2)
        file["counts"] = _histogram(edges, values * widths, variances=(errors * widths) ** 2)
    config = FitConfig("Exponential", fit_range=(0.1, 9), use_variances=use_variances)
    data = read_histogram(str(path), "density")
    result = fit_persisted_histogram(data, config, per_unit=True)
    counts = fit_persisted_histogram(read_histogram(str(path), "counts"), config)
    assert result.success and counts.success
    assert result.bins_excluded == (1 if use_variances else 0)
    assert result.parameters == pytest.approx(counts.parameters)
    assert result.statistic == pytest.approx(counts.statistic)
    np.testing.assert_array_equal(data.histogram.values(), values)
    np.testing.assert_array_equal(histogram_errors(data), errors)


@pytest.mark.parametrize("encoding", ["ascii", "cp1252"])
def test_exported_fit_prints_in_any_output_encoding(tmp_path, encoding):
    path = tmp_path / "decay.root"
    with uproot.recreate(path) as root_file:
        root_file["hist"] = (1000 * np.exp(-np.arange(0.5, 10) / 2.5), np.arange(11.0))
    config = FitConfig("Custom expression", expression="A * exp(-x / τ)", use_variances=True)
    style = {"fig_width": 7.0, "fig_height": 5.0}
    script = tmp_path / "fit.py"
    script.write_text(
        generate_histogram_plot_code(
            HistogramPlotSpec(str(path), "hist;1", style, {}, fit_config=config)
        ),
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, str(script)],
        env={**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": encoding},
        capture_output=True,
        encoding=encoding,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert r"least squares with \u221aN errors" in result.stdout
    assert r"\u03c4 = 2.5" in result.stdout
