"""Directories and patterns read as one logical dataset (#45)."""

from __future__ import annotations

import errno
import glob
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import awkward as ak
import matplotlib.pyplot as plt
import numpy as np
import pytest
import uproot
from conftest import _generate_event_fields, _generate_object_only_root
from streamlit.testing.v1 import AppTest

from root_explorer.analysis.ranking import compute_event_metric
from root_explorer.app.results import local_absolute_path
from root_explorer.io import root as root_io
from root_explorer.io.source import (
    SourceUnavailableError,
    _without_duplicates,
    absolute_path,
    code_span,
    file_labels,
    resolve_local_source,
    source_version,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COUNTS = (12, 0, 7, 20)
TOTAL = sum(COUNTS)


def _resolve(text: str) -> str | tuple[str, ...]:
    return resolve_local_source(text).path


def _write(path: Path, fields: dict[str, object], kind: str = "TTree") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with uproot.recreate(path) as file:
        if kind == "TTree":
            file.mktree("Events", fields)
        else:
            file.mkrntuple("Events", fields)
    return path


def _fields(n_events: int, seed: int) -> dict[str, object]:
    fields = _generate_event_fields(n_events=max(n_events, 1), seed=seed)
    fields["fixed"] = np.arange(3 * max(n_events, 1), dtype=np.float32).reshape(-1, 3) + seed
    return {name: values[:n_events] for name, values in fields.items()}


@pytest.fixture(params=["TTree", "RNTuple"])
def dataset(tmp_path, request) -> tuple[tuple[str, ...], dict[str, ak.Array]]:
    """Write four files, one of them without events, and return the expected data."""

    parts = [_fields(count, seed) for seed, count in enumerate(COUNTS)]
    for index, part in enumerate(parts):
        _write(tmp_path / "data" / f"part_{index}.root", part, request.param)
    expected = {
        name: ak.concatenate([ak.Array(part[name]) for part in parts if len(part[name])])
        for name in parts[0]
    }
    paths = _resolve(str(tmp_path / "data"))
    assert isinstance(paths, tuple)
    return paths, expected


@pytest.fixture
def tree_directory(tmp_path) -> Path:
    for index, count in enumerate((12, 7, 20)):
        _write(tmp_path / "data" / f"part_{index}.root", _fields(count, index))
    return tmp_path / "data"


def _app(path: Path | str) -> AppTest:
    at = AppTest.from_file(PROJECT_ROOT / "streamlit_app.py", default_timeout=30).run()
    return at.text_input(key="root_path").input(str(path)).run()


def _texts(elements) -> str:
    return "\n".join(element.value for element in elements)


# --- Resolving the input ------------------------------------------------------------------


def _names(source) -> list[str]:
    assert isinstance(source, tuple)
    return [Path(path).name for path in source]


def test_directories_and_patterns_resolve_to_ordered_root_files(tmp_path) -> None:
    for name in ("f_10.root", "f_2.root", "g.ROOT", "notes.txt", ".hidden.root", "sub/s.root"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).touch()
    (tmp_path / "folder.root").mkdir()

    expected = ["f_2.root", "f_10.root", "g.ROOT"]
    assert _names(_resolve(str(tmp_path))) == expected
    assert _names(_resolve(f"{tmp_path}{os.sep}")) == expected
    assert _names(_resolve(str(tmp_path / "*"))) == expected
    assert _names(_resolve(str(tmp_path / "f_*.root"))) == expected[:2]
    assert _names(_resolve(str(tmp_path / "f_[2].root"))) == ["f_2.root"]
    assert _names(_resolve(str(tmp_path / "**" / "s*.root"))) == ["s.root"]


def test_existing_files_are_taken_literally(tmp_path) -> None:
    path = tmp_path / "run[1]*.root"
    path.touch()
    assert _resolve(str(path)) == str(path)
    directory = tmp_path / "set[1]"
    directory.mkdir()
    (directory / "a.root").touch()
    assert _names(_resolve(str(directory))) == ["a.root"]


def test_inputs_without_root_files_are_explained(tmp_path) -> None:
    (tmp_path / "notes.txt").touch()
    with pytest.raises(SourceUnavailableError, match=r"No ROOT files .* in directory"):
        _resolve(str(tmp_path))
    with pytest.raises(SourceUnavailableError, match=r"No ROOT files .* match"):
        _resolve(str(tmp_path / "*.root"))
    with pytest.raises(SourceUnavailableError, match="File does not exist"):
        _resolve(str(tmp_path / "missing.root"))


def test_dangling_links_are_reported_instead_of_dropped(tmp_path) -> None:
    (tmp_path / "a.root").touch()
    (tmp_path / "b.root").symlink_to(tmp_path / "gone.root")
    paths = _resolve(str(tmp_path))
    assert _names(paths) == ["a.root", "b.root"]
    with pytest.raises(SourceUnavailableError, match=r"b\.root"):
        source_version(paths)


def test_links_to_another_match_are_read_once(tmp_path) -> None:
    _write(tmp_path / "run1.root", {"x": np.ones(5)})
    (tmp_path / "latest.root").symlink_to(tmp_path / "run1.root")
    (tmp_path / "z.root").hardlink_to(tmp_path / "run1.root")
    resolved = resolve_local_source(str(tmp_path))
    assert _names(resolved.path) == ["run1.root"]
    # A link to the directory itself does not change the choice.
    outside = tmp_path.with_name(f"{tmp_path.name}_link")
    outside.symlink_to(tmp_path)
    assert _names(resolve_local_source(str(outside)).path) == ["run1.root"]
    assert [Path(path).name for path in resolved.duplicates] == ["latest.root", "z.root"]
    at = _app(tmp_path)
    assert "Entries/events: **5**" in _texts(at.markdown)
    assert "links to files listed above: `latest.root`, `z.root`" in _texts(at.caption)


def test_linked_directories_are_named_with_their_path(tmp_path) -> None:
    _write(tmp_path / "data" / "job_2" / "out.root", {"x": np.ones(5)})
    (tmp_path / "data" / "a_latest").symlink_to("job_2")
    (tmp_path / "link").symlink_to("data")
    for start in ("data", "link"):
        resolved = resolve_local_source(str(tmp_path / start / "*" / "out.root"))
        assert resolved.path == (str(tmp_path / start / "job_2" / "out.root"),)
        assert resolved.duplicates == (str(tmp_path / start / "a_latest" / "out.root"),)
    at = _app(tmp_path / "data" / "*" / "out.root")
    assert "links to files listed above: `a_latest/out.root`" in _texts(at.caption)


@pytest.mark.parametrize(
    ("pattern", "suggestion"),
    [("*/", "*"), ("*/.", "*"), ("run_*", "run_*"), ("run_*/", "run_*"), ("**/", "**")],
)
def test_patterns_for_directories_do_not_open_files(tmp_path, pattern, suggestion) -> None:
    (tmp_path / "top.root").touch()
    for index in range(2):
        (tmp_path / f"run_{index}").mkdir()
        (tmp_path / f"run_{index}" / "out.root").touch()
    with pytest.raises(SourceUnavailableError) as error:
        resolve_local_source(f"{tmp_path}{os.sep}{pattern}")
    better = str(tmp_path / suggestion / "*.root")
    assert str(error.value).endswith(f"in the matching directories, use `{better}`")
    assert len(_resolve(better)) >= 2


def test_a_trailing_slash_without_matches_gets_no_suggestion(tmp_path) -> None:
    with pytest.raises(SourceUnavailableError) as error:
        resolve_local_source(f"{tmp_path}{os.sep}x*{os.sep}")
    assert str(error.value) == f"No ROOT files (`*.root`) match: `{tmp_path}{os.sep}x*{os.sep}`"


@pytest.mark.parametrize("pattern", ["*/*.root", "**/*.root", "**"])
@pytest.mark.parametrize(
    ("code", "reported"), [(errno.ESTALE, True), (errno.EIO, True), (errno.ENOENT, False)]
)
def test_directories_with_system_errors_are_reported(
    tmp_path, monkeypatch, pattern, code, reported
) -> None:
    for name in ("run_1", "run_2"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "out.root").touch()
    scandir = os.scandir

    def failing(path):
        if str(path).endswith("run_2"):
            raise OSError(code, os.strerror(code))
        return scandir(path)

    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", failing)
        resolved = resolve_local_source(str(tmp_path / pattern))
    assert resolved.path == (str(tmp_path / "run_1" / "out.root"),)
    assert resolved.unreadable == ((str(tmp_path / "run_2"),) if reported else ())


def test_self_links_and_inaccessible_link_targets(locked_directory) -> None:
    parent = locked_directory.parent
    (parent / "loop").symlink_to("loop")
    assert resolve_local_source(str(parent / "*" / "*.root")).unreadable == (str(locked_directory),)
    (locked_directory.parent.parent / "far").mkdir()
    link = locked_directory.parent.parent / "far" / "into"
    link.symlink_to(locked_directory / "deeper")
    (link.parent / "a.root").touch()
    assert resolve_local_source(str(link.parent / "**")).unreadable == (str(link),)


@pytest.fixture
def locked_directory(tmp_path) -> Path:
    if os.geteuid() == 0:
        pytest.skip("root can read every directory")
    for name in ("ok", "sub"):
        _write(tmp_path / "data" / name / "a.root", {"x": np.ones(2)})
    locked = tmp_path / "data" / "sub"
    locked.chmod(0)
    yield locked
    locked.chmod(0o700)


@pytest.mark.parametrize("pattern", ["*/a.root", "**/*.root", "*/*.root", "**", "**/a.root"])
def test_patterns_name_directories_without_permission(locked_directory, pattern) -> None:
    resolved = resolve_local_source(str(locked_directory.parent / pattern))
    assert len(resolved.path) == 1
    assert resolved.unreadable == (str(locked_directory),)
    at = _app(locked_directory.parent / pattern)
    assert f"Could not be searched: `{locked_directory}`" in _texts(at.warning)


@pytest.mark.parametrize("mode", [0o400, 0o100])
def test_listing_and_access_are_both_needed(locked_directory, mode) -> None:
    locked_directory.chmod(mode)
    parent = locked_directory.parent
    assert resolve_local_source(str(parent / "*" / "*.root")).unreadable == (str(locked_directory),)
    # A plain name does not need the directory listing.
    plain = resolve_local_source(str(parent / "*" / "a.root"))
    assert (len(plain.path), len(plain.unreadable)) == ((2, 0) if mode == 0o100 else (1, 1))


def test_recursive_patterns_enter_linked_directories_once(tmp_path) -> None:
    outside = tmp_path / "outside"
    for path in ("data/x/a.root", "data/y/b.root", "outside/c.root", "data/.hidden/d.root"):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).touch()
    # Two loops made glob follow exponentially many paths.
    (tmp_path / "data" / "x" / "up").symlink_to("..")
    (tmp_path / "data" / "y" / "up").symlink_to("..")
    (tmp_path / "data" / "x" / "far").symlink_to(outside)
    for pattern in ("**", "**/*.root", "**/**/*.root"):
        resolved = resolve_local_source(str(tmp_path / "data" / pattern))
        assert _names(resolved.path) == ["a.root", "c.root", "b.root"]
        assert resolved.path[0] == str(tmp_path / "data" / "x" / "a.root")
        assert (resolved.duplicates, resolved.unreadable) == ((), ())


def test_patterns_agree_with_glob(tmp_path, monkeypatch) -> None:
    for path in (
        "a.root",
        "b1.root",
        "s/a.root",
        "s/t/b2.root",
        "s/.h/x.root",
        ".c.root",
        "S/é.root",
    ):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).touch()
    monkeypatch.chdir(tmp_path)
    for pattern in (
        "*.root", "**", "**/*.root", "**/b[0-9].root", "s/**/*.root", "?/*.root", "[!s]/*",
        "s/../*.root", ".*.root", "./*.root", "*/t/*", "s/**/t/*.root", "**/s/a*",
    ):  # fmt: skip
        for prefix in ("", f"{tmp_path}{os.sep}"):
            expected = {
                os.path.abspath(match)
                for match in glob.glob(prefix + pattern, recursive=True)
                if os.path.isfile(match)
            }
            assert set(_resolve(prefix + pattern)) == expected, prefix + pattern


def test_names_that_are_not_text_are_left_out_with_a_warning(tmp_path) -> None:
    _write(tmp_path / "a.root", {"x": np.ones(2)})
    invalid = os.path.join(os.fsencode(tmp_path), b"z\xff.root")
    try:
        with open(invalid, "wb"):
            pass
    except OSError:
        pytest.skip("the file system only accepts valid names")
    at = _app(tmp_path)
    assert not at.exception
    assert "Entries/events: **2**" in _texts(at.markdown)
    assert "contain invalid characters" in _texts(at.warning)
    (tmp_path / "a.root").unlink()
    with pytest.raises(SourceUnavailableError, match="invalid characters"):
        resolve_local_source(str(tmp_path))


def test_equal_inodes_on_different_devices_are_different_files(tmp_path, monkeypatch) -> None:
    paths = [str(tmp_path / name) for name in ("a.root", "b.root")]
    devices = dict(zip(paths, (1, 2), strict=True))
    with monkeypatch.context() as patch:
        patch.setattr(os, "stat", lambda path: SimpleNamespace(st_dev=devices[path], st_ino=7))
        assert _without_duplicates(paths) == (tuple(paths), ())


@pytest.mark.parametrize(
    ("text", "expected"),
    [("/d/*.root", "`/d/*.root`"), ("a`b", "`` a`b ``"), ("z\udcff", "`z?`")],
)
def test_code_span_keeps_the_text(text, expected) -> None:
    assert code_span(text) == expected


def test_paths_without_permission_are_not_called_missing(locked_directory) -> None:
    for name in ("", "a.root", "*.root"):
        with pytest.raises(SourceUnavailableError, match=r"Cannot access .*Permission denied"):
            resolve_local_source(str(locked_directory / name))
    with pytest.raises(SourceUnavailableError, match="could not be searched"):
        resolve_local_source(str(locked_directory.parent / "s*" / "a.root"))


def test_files_with_equal_names_are_told_apart(tmp_path) -> None:
    _write(tmp_path / "job_1" / "out.root", {"x": np.ones(2), "y": np.ones(2)})
    _write(tmp_path / "job_2" / "out.root", {"x": np.ones(2)})
    paths = _resolve(str(tmp_path / "*" / "out.root"))
    assert file_labels(paths) == ("job_1/out.root", "job_2/out.root")
    assert root_io.get_file_set_schema(paths, "Events").excluded == {
        "y": "missing in `job_2/out.root`"
    }
    at = _app(tmp_path / "*" / "out.root")
    assert "`job_1/out.root` … `job_2/out.root`" in _texts(at.caption)


def test_source_version_follows_every_file_and_the_order(tmp_path) -> None:
    paths = tuple(str(tmp_path / name) for name in ("a.root", "b.root"))
    for path in paths:
        Path(path).write_bytes(b"1")
    version = source_version(paths)
    assert version == source_version(paths)
    assert version != source_version(paths[:1])
    assert version != source_version(paths[::-1])
    Path(paths[1]).write_bytes(b"12")
    assert version != source_version(paths)
    version = source_version(paths)
    os.utime(paths[1], ns=(1, 1))  # Same size, different time.
    assert version != source_version(paths)


# --- Reading ------------------------------------------------------------------------------


def test_ranges_equal_the_concatenated_files(dataset) -> None:
    paths, expected = dataset
    assert root_io.get_entry_count(paths, "Events") == TOTAL
    names = {field.name for field in root_io.get_field_info(paths, "Events")}
    assert set(expected) <= names
    ranges = [(0, None), (0, TOTAL), (3, 9), (5, 15), (12, 19), (11, 20), (18, 39), (38, 39)]
    for name in ("event", "Muon_pt", "genWeight", "fixed", "nJet"):
        for start, stop in ranges:
            values = root_io.read_field(paths, "Events", name, start, stop)
            assert ak.array_equal(values, expected[name][start:stop], dtype_exact=True), name
        # An empty range keeps the type.
        empty = root_io.read_field(paths, "Events", name, 4, 4)
        assert len(empty) == 0
        assert empty.type.content == root_io.read_field(paths, "Events", name, 0, 1).type.content


def test_events_equal_the_concatenated_files(dataset) -> None:
    paths, expected = dataset
    for index in range(TOTAL):
        value = root_io.read_event_field(paths, "Events", "Muon_pt", index)
        np.testing.assert_array_equal(np.asarray(value), np.asarray(expected["Muon_pt"][index]))
    for index in (-1, TOTAL):
        with pytest.raises(root_io.FieldReadError, match="outside the 4 files"):
            root_io.read_event_field(paths, "Events", "Muon_pt", index)


def test_only_the_files_of_the_range_are_opened(dataset, monkeypatch) -> None:
    paths, _ = dataset
    root_io.get_entry_count(paths, "Events")
    opened = []
    open_source = root_io.open_uproot_source

    def recording_open(path):
        opened.append(Path(path).name)
        return open_source(path)

    monkeypatch.setattr(root_io, "open_uproot_source", recording_open)
    root_io.read_field(paths, "Events", "event", 13, 18)
    assert opened == ["part_2.root"]
    opened.clear()
    root_io.read_field(paths, "Events", "event", 10, 14)
    assert opened == ["part_0.root", "part_2.root"]
    opened.clear()
    root_io.read_event_field(paths, "Events", "event", 30)
    assert opened == ["part_3.root"]


def test_ranking_uses_global_event_numbers(dataset) -> None:
    paths, expected = dataset
    events, values = compute_event_metric(
        paths, "Events", "Muon_pt", "sum", 10, 30, threshold=None, abs_value=False
    )
    assert events.tolist() == list(range(10, 30))
    np.testing.assert_allclose(values, ak.sum(expected["Muon_pt"][10:30], axis=1), rtol=1e-5)


# --- Compatibility ------------------------------------------------------------------------


def test_fields_that_differ_between_files_are_named_and_not_offered(tmp_path) -> None:
    _write(tmp_path / "a.root", {"x": np.ones(2), "first": np.ones(2), "y": np.ones(2)})
    _write(
        tmp_path / "b.root",
        {"x": np.ones(2), "second": np.ones(2), "y": np.ones(2, dtype=np.float32)},
    )
    paths = _resolve(str(tmp_path))
    schema = root_io.get_file_set_schema(paths, "Events")
    assert [field.name for field in schema.field_info] == ["x"]
    assert schema.excluded == {
        "first": "missing in `b.root`",
        "second": "missing in `a.root`",
        "y": "float64 in `a.root`; float32 in `b.root`",
    }


@pytest.mark.parametrize(
    ("first", "second", "types"),
    [
        ([[1.0], [2.0]], [1.0, 2.0], ("var * float64", "float64")),
        (np.ones((2, 2)), np.ones((2, 3)), ("2 * float64", "3 * float64")),
        (np.ones(2, np.int32), np.ones(2, np.uint32), ("int32", "uint32")),
        ([[[1.0]], [[2.0]]], [[[[1.0]]], [[[2.0]]]], ("var * var * float64", "var * var * var")),
        (
            ak.to_regular([[[1.0, 2.0]]], axis=2),
            ak.to_regular([[[1.0, 2.0, 3.0]]], axis=2),
            ("var * 2 * float64", "var * 3 * float64"),
        ),
    ],
)
def test_every_type_difference_excludes_the_field(tmp_path, first, second, types) -> None:
    for name, values in (("a", first), ("b", second)):
        values = values if isinstance(values, np.ndarray) else ak.Array(values)
        _write(tmp_path / f"{name}.root", {"x": np.ones(len(values)), "v": values}, "RNTuple")
    schema = root_io.get_file_set_schema(_resolve(str(tmp_path)), "Events")
    assert [field.name for field in schema.field_info] == ["x"]
    assert schema.excluded["v"].startswith(f"{types[0]} in `a.root`; {types[1]}")


def test_missing_values_do_not_make_types_different(tmp_path) -> None:
    _write(tmp_path / "a.root", {"v": ak.Array([1.0, None])}, "RNTuple")
    _write(tmp_path / "b.root", {"v": np.array([3.0])}, "RNTuple")
    paths = _resolve(str(tmp_path))
    assert not root_io.get_file_set_schema(paths, "Events").excluded
    assert root_io.read_field(paths, "Events", "v", 0, None).to_list() == [1.0, None, 3.0]


def test_files_without_entries_do_not_exclude_branches(tmp_path) -> None:
    _write(tmp_path / "a.root", {"other": np.ones(0)})
    _write(tmp_path / "b.root", {"x": np.ones(2)})
    paths = _resolve(str(tmp_path))
    schema = root_io.get_file_set_schema(paths, "Events")
    assert [field.name for field in schema.field_info] == ["x"]
    assert (schema.excluded, schema.empty_files) == ({}, ("a.root",))
    assert root_io.read_field(paths, "Events", "x", 0, None).to_list() == [1.0, 1.0]
    assert len(root_io.read_field(paths, "Events", "x", 0, 0)) == 0
    at = _app(tmp_path)
    captions = _texts(at.caption)
    assert "Without entries, so their branches are not compared: `a.root`" in captions
    assert "The read range covers 1 of 2 files." in captions
    # Internal details of the comparison are not shown in the table of branches.
    columns = {column for table in at.dataframe for column in table.value.columns}
    assert "typename" in columns
    assert "value_type" not in columns


def test_read_errors_name_the_file_and_its_position(tree_directory, monkeypatch) -> None:
    paths = _resolve(str(tree_directory))
    root_io.get_entry_count(paths, "Events")
    open_source = root_io.open_uproot_source

    def failing_open(path):
        if path.endswith("part_1.root"):
            raise OSError("disk error")
        return open_source(path)

    monkeypatch.setattr(root_io, "open_uproot_source", failing_open)
    expected = "File `part_1.root`, whose entry 0 is entry 12 of the dataset: "
    with pytest.raises(root_io.FieldReadError, match=expected) as error:
        root_io.read_field(paths, "Events", "event", 0, None)
    assert "(entries 0-6): disk error" in str(error.value)
    assert str(error.value.__cause__) == "disk error"
    with pytest.raises(root_io.FieldReadError, match=expected):
        root_io.read_event_field(paths, "Events", "event", 14)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_a_file_with_too_few_entries_does_not_shift_the_others(
    tree_directory, monkeypatch, index
) -> None:
    paths = _resolve(str(tree_directory))
    # The file is replaced after the entries were counted. A branch that is shorter than
    # its tree, which ROOT can write but Uproot cannot, gives the same picture.
    monkeypatch.setattr(root_io, "file_entry_counts", lambda *args: (12, 7, 20))
    _write(Path(paths[index]), _fields(5, 0))
    message = rf"File `part_{index}\.root`.*5 instead of {(12, 7, 20)[index]} entries were found"
    with pytest.raises(root_io.FieldReadError, match=message):
        root_io.read_field_uncached(paths, "Events", "event", 0, None)


def test_parent_directories_of_links_are_not_shortened_as_text(tmp_path, monkeypatch) -> None:
    for path, value in (("elsewhere/x/a.root", 111.0), ("x/a.root", 222.0)):
        (tmp_path / path).parent.mkdir(parents=True)
        _write(tmp_path / path, {"x": np.full(2, value)})
    (tmp_path / "elsewhere" / "deep").mkdir()
    (tmp_path / "link").symlink_to("elsewhere/deep")
    wanted = str(tmp_path / "elsewhere" / "x" / "a.root")
    for name in ("a.root", "*.root"):
        text = f"{tmp_path}/link/../x/{name}"
        assert local_absolute_path(resolve_local_source(text).path) in (wanted, (wanted,))
    # Without such a link, the path is only shortened.
    monkeypatch.chdir(tmp_path / "x")
    assert absolute_path("../x/a.root") == str(tmp_path / "x" / "a.root")
    assert absolute_path("../missing.root") == str(tmp_path / "missing.root")


def test_containers_name_the_files_that_lack_them(tmp_path) -> None:
    _write(tmp_path / "a.root", {"x": np.ones(2)})
    _write(tmp_path / "b.root", {"x": np.ones(2)}, "RNTuple")
    _generate_object_only_root(tmp_path / "c.root")
    (container,) = root_io.get_container_availability(_resolve(str(tmp_path)))
    assert container.info.path == "Events"
    assert container.problems == ("RNTuple in `b.root`", "missing in `c.root`")


def test_the_container_list_follows_a_replaced_file(tmp_path) -> None:
    for name in ("a.root", "b.root"):
        _write(tmp_path / name, {"x": np.ones(2)})
    paths = _resolve(str(tmp_path))
    (container,) = root_io.get_container_availability(paths)
    assert container.problems == ()
    _generate_object_only_root(tmp_path / "b.root")
    (container,) = root_io.get_container_availability(paths)
    assert container.problems == ("missing in `b.root`",)


def test_app_refuses_a_container_that_is_missing_in_a_file(tmp_path) -> None:
    _write(tmp_path / "a.root", {"x": np.ones(2)})
    _generate_object_only_root(tmp_path / "b.root")
    at = _app(tmp_path)
    assert not at.exception
    assert "`Events` cannot be read as one dataset: missing in `b.root`" in _texts(at.error)
    assert [tab.label for tab in at.tabs] == ["ROOT objects", "Geometry"]


def test_app_starts_with_a_shared_container_and_names_the_others(tmp_path) -> None:
    for name, trees in (("a", ("AExtra", "Events")), ("b", ("Events",))):
        with uproot.recreate(tmp_path / f"{name}.root") as file:
            for tree in trees:
                file.mktree(tree, {"x": np.ones(3)})
    at = _app(tmp_path)
    container = next(item for item in at.selectbox if item.label == "Event container")
    assert container.value == "Events"
    assert "Not in all files: `AExtra` (missing in `b.root`)." in _texts(at.caption)
    container.select("AExtra").run()
    assert "`AExtra` cannot be read as one dataset" in _texts(at.error)


@pytest.mark.parametrize("name", ["part_0.root", "part_1.root", "part_2.root"])
@pytest.mark.parametrize("content", [b"not a ROOT file at all", b""])
def test_app_names_an_unreadable_file(tree_directory, name, content) -> None:
    (tree_directory / name).write_bytes(content)
    at = _app(tree_directory)
    assert not at.exception
    assert f"Could not open `{name}`: " in _texts(at.error)


@pytest.mark.parametrize("name", ["a.root", "b.root"])
def test_app_names_a_file_with_incomplete_metadata(tmp_path, name) -> None:
    for file in ("a.root", "b.root", "c.root"):
        _write(tmp_path / file, {"x": np.arange(1000.0)}, "RNTuple")
    content = (tmp_path / name).read_bytes()
    (tmp_path / name).write_bytes(content[: len(content) // 2])
    at = _app(tmp_path)
    assert not at.exception
    errors = _texts([*at.error, *at.warning])
    assert f"`{name}`: The file is truncated or incomplete" in errors
    assert ".." not in errors


def test_a_repeated_branch_name_does_not_hide_a_missing_branch(tmp_path, monkeypatch) -> None:
    _write(tmp_path / "a.root", {"x": np.ones(2), "y": np.ones(2)})
    _write(tmp_path / "b.root", {"y": np.ones(2)})
    field_info = root_io.container_field_info
    # Uproot cannot write a TTree with two branches of the same name.
    monkeypatch.setattr(root_io, "container_field_info", lambda tree: field_info(tree) * 2)
    schema = root_io.get_file_set_schema(_resolve(str(tmp_path)), "Events")
    assert schema.excluded == {"x": "missing in `b.root`"}


def test_object_browser_shows_the_first_file(tmp_path) -> None:
    for name in ("first", "second"):
        with uproot.recreate(tmp_path / f"{name}.root") as root_file:
            root_file.mktree("Events", {"x": np.float64}).extend({"x": np.ones(2)})
            root_file[f"only_{name}"] = np.histogram([1.0, 2.0])
    at = _app(tmp_path)
    options = " ".join(str(option) for box in at.selectbox for option in box.options)
    assert "only_first" in options
    assert "only_second" not in options


def test_names_with_backticks_are_shown_unchanged(tmp_path) -> None:
    for name in ("a`b.root", "c.root"):
        _write(tmp_path / name, {"x": np.ones(2)})
    assert "order: `` a`b.root `` … `c.root`" in _texts(_app(tmp_path).caption)


# --- Application --------------------------------------------------------------------------


def _expected(directory: Path, field: str) -> ak.Array:
    return ak.concatenate(
        [uproot.open(path)["Events"][field].array() for path in sorted(directory.glob("*.root"))]
    )


@pytest.mark.parametrize("pattern", ["", "*.root"])
def test_app_plots_and_inspects_events_across_files(tree_directory, pattern) -> None:
    at = _app(tree_directory / pattern)
    assert not at.exception
    assert not at.error
    captions = _texts(at.caption)
    assert "Matched **3** ROOT files" in captions
    assert "The read range covers 3 of 3 files." in captions
    assert "Entries/events: **39**" in _texts(at.markdown)
    assert any("first of the 3 files" in info.value for info in at.info)

    at.selectbox(key="x_branch").select("Muon_pt").run()
    at.button(key="plot_make").click().run()
    assert not at.exception
    summary = at.session_state["plot_result"]["summary"]
    expected = _expected(tree_directory, "Muon_pt")
    assert str(ak.count(expected)) in summary.to_string()

    index = next(item for item in at.number_input if item.label == "event index")
    index.set_value(25).run()
    at.selectbox(key="event_x_branch").select("event").run()
    at.button(key="event_make").click().run()
    assert not at.exception
    summary = at.session_state["event_plot_result"]["summary"]
    assert float(summary["mean"].iloc[0]) == float(_expected(tree_directory, "event")[25])


def test_app_follows_added_files(tree_directory) -> None:
    at = _app(tree_directory)
    at.button(key="plot_make").click().run()
    assert "plot_result" in at.session_state
    _write(tree_directory / "part_3.root", _fields(5, 9))
    at.run()
    assert "Matched **4** ROOT files" in _texts(at.caption)
    assert "Entries/events: **44**" in _texts(at.markdown)
    assert "plot_result" not in at.session_state


def test_app_discards_plots_when_a_file_is_replaced(tree_directory) -> None:
    at = _app(tree_directory)
    at.button(key="plot_make").click().run()
    assert "plot_result" in at.session_state
    # The number of entries and the file names stay the same.
    path = _write(tree_directory / "part_1.root", _fields(7, 9))
    os.utime(path, ns=(1, 1))
    at.run()
    assert "Entries/events: **39**" in _texts(at.markdown)
    assert "plot_result" not in at.session_state


def test_app_names_excluded_branches(tmp_path) -> None:
    _write(tmp_path / "a.root", {"x": np.ones(2), "only_a": np.ones(2)})
    _write(tmp_path / "b.root", {"x": np.ones(2)})
    at = _app(tmp_path)
    assert "1 branch is not offered" in _texts(at.warning)
    assert at.selectbox(key="x_branch").options == ["x"]
    assert "- `only_a`: missing in `b.root`" in _texts(at.sidebar.markdown)


def test_reasons_count_the_files(tmp_path) -> None:
    for index in range(6):
        fields = {"x": np.ones(2), "t": np.ones(2, np.float32 if index % 2 else np.float64)}
        if index == 0:
            fields["rare"] = np.ones(2)
        _write(tmp_path / f"{index}.root", fields)
    assert root_io.get_file_set_schema(_resolve(str(tmp_path)), "Events").excluded == {
        "rare": "missing in `1.root`, `2.root`, `3.root` and 2 more",
        "t": "float64 in `0.root`, `2.root`, `4.root`; float32 in `1.root`, `3.root`, `5.root`",
    }


@pytest.mark.parametrize(
    ("start", "stop", "covered"), [(0, 12, 1), (0, 13, 2), (12, 19, 1), (11, 19, 2), (18, 39, 2)]
)
def test_read_range_note_counts_the_covered_files(tree_directory, start, stop, covered) -> None:
    at = _app(tree_directory)
    next(item for item in at.number_input if item.label == "entry stop").set_value(stop).run()
    next(item for item in at.number_input if item.label == "entry start").set_value(start).run()
    assert f"The read range covers {covered} of 3 files." in _texts(at.caption)


def _delete_after_reading_the_fields(monkeypatch, file: Path) -> None:
    from root_explorer.app import input as app_input

    read_info = app_input.get_field_info

    def vanishing(paths, container):
        info = read_info(paths, container)
        file.unlink(missing_ok=True)
        return info

    monkeypatch.setattr(app_input, "get_field_info", vanishing)


@pytest.mark.parametrize("name", ["part_0.root", "part_1.root"])
def test_app_survives_a_file_that_vanishes_during_a_run(tree_directory, monkeypatch, name) -> None:
    _delete_after_reading_the_fields(monkeypatch, tree_directory / name)
    at = _app(tree_directory)
    assert not at.exception
    assert name in _texts(at.sidebar.error)
    # The object browser shows the first file.
    message = f"Source is not available: `{tree_directory / name}`"
    assert (message in _texts(at.main.error)) == (name == "part_0.root")


def test_app_survives_a_single_file_that_vanishes_during_a_run(root_path, monkeypatch) -> None:
    _delete_after_reading_the_fields(monkeypatch, root_path)
    at = _app(root_path)
    assert not at.exception
    assert f"Source is not available: `{root_path}`" in _texts(at.main.error)


def test_a_single_match_behaves_like_the_file(root_path) -> None:
    at = _app(root_path.parent)
    assert "Matched **1** ROOT file: `test_nanoaod.root`" in _texts(at.caption)
    assert at.session_state["data_context"][0] == str(root_path)
    assert not any("first of the" in info.value for info in at.info)


def test_app_explains_a_pattern_without_matches(tmp_path) -> None:
    at = _app(tmp_path / "*.root")
    assert _texts(at.error) == f"No ROOT files (`*.root`) match: `{tmp_path / '*.root'}`"


# --- Export -------------------------------------------------------------------------------


def _run_exported_script(code: str, folder: Path) -> np.ndarray:
    """Run the script in a new process and return the bin contents it draws."""
    script = folder / "plot.py"
    check = (
        "\nimport numpy as np\n"
        "np.save('heights.npy', [p.get_height() for p in plt.gcf().axes[0].patches])\n"
    )
    script.write_text(code + check)
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=folder,
        env={**os.environ, "MPLBACKEND": "Agg"},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return np.load(folder / "heights.npy")


def test_exported_script_opens_only_the_files_it_needs(tree_directory, tmp_path) -> None:
    at = _app(tree_directory)
    next(item for item in at.number_input if item.label == "entry stop").set_value(5).run()
    at.selectbox(key="x_branch").select("Muon_pt").run()
    at.button(key="plot_make").click().run()
    expected = ak.count(_expected(tree_directory, "Muon_pt")[:5])
    # The first five entries are all in the first file.
    (tree_directory / "part_1.root").unlink()
    (tree_directory / "part_2.root").unlink()
    heights = _run_exported_script(at.session_state["plot_result"]["code"], tmp_path)
    assert heights.sum() == expected > 0
    plt.close("all")


# The three files hold the entries 0-11, 12-18 and 19-38.
@pytest.mark.parametrize(("start", "stop"), [(0, 39), (14, 17), (15, 30), (19, 20)])
def test_exported_script_reads_all_files_without_root_explorer(
    tree_directory, tmp_path, start, stop
) -> None:
    at = _app(tree_directory)
    next(item for item in at.number_input if item.label == "entry stop").set_value(stop).run()
    next(item for item in at.number_input if item.label == "entry start").set_value(start).run()
    at.selectbox(key="x_branch").select("Muon_pt").run()
    at.button(key="plot_make").click().run()
    code = at.session_state["plot_result"]["code"]
    assert "part_0.root" in code
    assert "part_2.root" in code
    assert "root_explorer." not in code
    figure = at.session_state["plot_result"]["figure"]
    heights = [patch.get_height() for patch in figure.axes[0].patches]
    assert sum(heights) == ak.count(_expected(tree_directory, "Muon_pt")[start:stop])
    np.testing.assert_allclose(_run_exported_script(code, tmp_path), heights)
    plt.close("all")
