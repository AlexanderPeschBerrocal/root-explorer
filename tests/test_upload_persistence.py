"""Uploads must retain plots and rankings across ordinary Streamlit reruns."""

import errno
import os
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from root_explorer.app import results
from root_explorer.app.results import UPLOAD_PATHS_KEY, UploadStorageError, store_uploaded_file
from root_explorer.io.source import source_version


class Upload:
    def __init__(self, name, data, file_id=None):
        self.name = name
        self.data = data
        if file_id is not None:
            self.file_id = file_id

    def getbuffer(self):
        return memoryview(self.data)


@pytest.mark.parametrize("suffix", ["root", "gdml"])
def test_upload_is_written_once_and_recreated_if_removed(tmp_path, monkeypatch, suffix):
    monkeypatch.setattr("root_explorer.app.results.tempfile.gettempdir", lambda: str(tmp_path))
    upload = Upload(f"data.{suffix}", b"original data")
    path = Path(store_uploaded_file(upload))
    os.utime(path, ns=(1_000_000_000, 1_000_000_000))
    version = source_version(str(path))
    assert store_uploaded_file(upload) == str(path)
    assert source_version(str(path)) == version
    other = Path(store_uploaded_file(Upload(upload.name, b"changed data")))
    assert other != path
    assert path.read_bytes() == b"original data"
    path.unlink()
    assert store_uploaded_file(upload) == str(path)
    assert path.read_bytes() == b"original data"


@pytest.fixture
def upload_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("root_explorer.app.results.tempfile.gettempdir", lambda: str(tmp_path))
    st.session_state.pop(UPLOAD_PATHS_KEY, None)
    yield tmp_path / f"root_explorer_uploads_{os.getuid()}"
    st.session_state.pop(UPLOAD_PATHS_KEY, None)


@pytest.mark.parametrize("stem", ["a" * 250, "é" * 200])
def test_long_upload_names_fit_the_filename_limit(upload_dir, stem):
    path = Path(store_uploaded_file(Upload(f"{stem}.root", b"data")))
    assert len(path.name.encode()) <= 160
    assert path.suffix == ".root"
    assert path.read_bytes() == b"data"


def test_upload_is_published_without_hard_link_support(upload_dir, monkeypatch):
    def no_links(source, destination):
        raise PermissionError("hard links are not supported")

    monkeypatch.setattr(results.os, "link", no_links)
    path = Path(store_uploaded_file(Upload("data.root", b"data")))
    assert path.read_bytes() == b"data"
    assert list(upload_dir.iterdir()) == [path]


def test_upload_is_hashed_once_per_file_id_and_recreated_if_removed(upload_dir, monkeypatch):
    hashes = []
    sha256 = results.hashlib.sha256

    def counting_sha256(data):
        hashes.append(len(data))
        return sha256(data)

    monkeypatch.setattr(results.hashlib, "sha256", counting_sha256)
    upload = Upload("data.root", b"data", file_id="upload-1")
    path = Path(store_uploaded_file(upload))
    assert store_uploaded_file(upload) == str(path)
    assert len(hashes) == 1

    path.unlink()
    assert store_uploaded_file(upload) == str(path)
    assert path.read_bytes() == b"data"
    assert len(hashes) == 2

    # A different upload of the same name is hashed separately.
    other = Path(store_uploaded_file(Upload("data.root", b"other", file_id="upload-2")))
    assert other != path
    assert len(hashes) == 3


def test_uploaded_root_keeps_plot_and_ranking_on_widget_reruns(root_path, monkeypatch):
    upload = Upload("events.root", root_path.read_bytes())
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: upload)
    at = AppTest.from_file(
        Path(__file__).resolve().parents[1] / "streamlit_app.py", default_timeout=20
    ).run()
    at.radio[0].set_value("Upload").run()
    at.button(key="plot_make").click().run()
    assert not at.exception
    figure = at.session_state["plot_result"]["figure"]
    at.button(key="rank_compute").click().run()
    at.text_input(key="plot_title").set_value("New title").run()
    assert not at.exception
    assert at.session_state["plot_result"]["figure"] is figure
    assert "rank_df" in at.session_state
    assert any("settings have changed" in info.value for info in at.info)


def test_upload_suffix_is_sanitised_and_file_is_readable(upload_dir):
    path = Path(store_uploaded_file(Upload("data.ro ot/../x", b"data")))
    assert path.parent == upload_dir
    assert path.suffix == ".root"
    assert Path(store_uploaded_file(Upload("geometry.gdml", b"<gdml/>"))).suffix == ".gdml"
    umask = os.umask(0)
    os.umask(umask)
    assert path.stat().st_mode & 0o777 == 0o666 & ~umask


def test_published_uploads_follow_a_restrictive_umask(upload_dir):
    previous = os.umask(0o077)
    try:
        path = Path(store_uploaded_file(Upload("private.root", b"data")))
    finally:
        os.umask(previous)
    assert path.stat().st_mode & 0o777 == 0o600
    assert not [entry for entry in upload_dir.iterdir() if entry.name.endswith(".tmp")]


def test_upload_folder_is_private(upload_dir):
    upload_dir.mkdir()
    upload_dir.chmod(0o755)  # Independent of the umask.
    path = Path(store_uploaded_file(Upload("data.root", b"data")))
    assert path.parent == upload_dir
    assert upload_dir.stat().st_mode & 0o777 == 0o700


def test_two_users_have_separate_folders(upload_dir, monkeypatch):
    first = Path(store_uploaded_file(Upload("data.root", b"data")))
    uid = os.getuid() + 1
    monkeypatch.setattr(results.os, "getuid", lambda: uid)
    # The new folder still belongs to the real user, so the ownership check refuses it.
    with pytest.raises(UploadStorageError, match=f"root_explorer_uploads_{uid}.*another user"):
        store_uploaded_file(Upload("data.root", b"data"))
    assert (upload_dir.parent / f"root_explorer_uploads_{uid}").is_dir()
    assert list(upload_dir.iterdir()) == [first]


def test_a_linked_upload_folder_is_refused(upload_dir, tmp_path):
    (tmp_path / "elsewhere").mkdir()
    upload_dir.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(UploadStorageError, match="is a link"):
        store_uploaded_file(Upload("data.root", b"data"))
    assert not list((tmp_path / "elsewhere").iterdir())


def test_a_failed_write_is_reported_without_leftovers(upload_dir, monkeypatch):
    def full_disk(*args):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(results.os, "link", full_disk)
    monkeypatch.setattr(results.os, "replace", full_disk)
    with pytest.raises(UploadStorageError, match="No space left on device"):
        store_uploaded_file(Upload("data.root", b"data"))
    assert not list(upload_dir.iterdir())


def test_app_reports_an_upload_that_cannot_be_stored(upload_dir, root_path, monkeypatch):
    upload_dir.write_bytes(b"")  # A file blocks the folder's name.
    upload = Upload("events.root", root_path.read_bytes())
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: upload)
    at = AppTest.from_file(
        Path(__file__).resolve().parents[1] / "streamlit_app.py", default_timeout=20
    ).run()
    at.radio[0].set_value("Upload").run()
    assert not at.exception
    (error,) = at.error
    assert f"because `{upload_dir}` belongs to another user, is a link or is not a folder" in (
        error.value
    )
    assert "`TMPDIR`" in error.value


def test_a_missing_temporary_directory_is_explained(monkeypatch):
    def no_directory():
        raise FileNotFoundError(errno.ENOENT, "No usable temporary directory found")

    monkeypatch.setattr(results.tempfile, "gettempdir", no_directory)
    with pytest.raises(UploadStorageError, match="no writable temporary directory was found"):
        store_uploaded_file(Upload("data.root", b"data"))


def test_app_stays_usable_if_a_gdml_upload_cannot_be_stored(upload_dir, root_path, monkeypatch):
    upload_dir.write_bytes(b"")  # A file blocks the folder's name.
    upload = Upload("detector.gdml", b"<gdml/>")
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: upload)
    at = AppTest.from_file(
        Path(__file__).resolve().parents[1] / "streamlit_app.py", default_timeout=20
    ).run()
    at.text_input(key="root_path").input(str(root_path)).run()
    at.checkbox(key="geometry_enabled").check().run()
    at.radio(key="geometry_source_mode").set_value("Upload").run()
    assert not at.exception
    (error,) = at.error
    assert f"because `{upload_dir}` belongs to another user, is a link or is not a folder" in (
        error.value
    )
    assert "`TMPDIR`" in error.value
    at.button(key="plot_make").click().run()
    assert not at.exception
    assert "plot_result" in at.session_state


def test_a_locked_folder_is_repaired_for_an_open_upload(upload_dir):
    if os.geteuid() == 0:
        pytest.skip("root can read every directory")
    upload = Upload("data.root", b"data", file_id="upload-1")
    path = store_uploaded_file(upload)
    upload_dir.chmod(0)
    assert store_uploaded_file(upload) == path
    assert Path(path).read_bytes() == b"data"
