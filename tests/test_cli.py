"""Tests for the ``root-explorer`` launcher (#132)."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import tomllib
import urllib.request
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from root_explorer import cli
from root_explorer.io.root import parse_cli_rootfile
from root_explorer.io.source import (
    REMOTE_PREFIXES,
    SourceUnavailableError,
    resolve_local_source,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_console_script_is_declared() -> None:
    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["scripts"]["root-explorer"] == "root_explorer.cli:main"


def test_remote_source_backends_are_available() -> None:
    import uproot

    from root_explorer.io.root import uproot_open_options

    # http(s):// sources use Uproot's HTTPSource, which needs only the standard
    # library, so no extra transport package is required (#196).
    for url in ("http://example.org/f.root", "https://example.org/f.root"):
        assert uproot_open_options(url)["handler"] is uproot.source.http.HTTPSource
    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    xrootd = pyproject["project"]["optional-dependencies"]["xrootd"]
    assert any(requirement.startswith("fsspec-xrootd") for requirement in xrootd)


def test_packaged_app_script_runs_the_application() -> None:
    script = Path(str(cli.APP_SCRIPT))
    assert script.is_file()
    assert script.parent == Path(cli.__file__).parent
    assert "from root_explorer.app.main import main" in script.read_text(encoding="utf-8")


def test_without_file_only_defaults_are_passed() -> None:
    arguments = cli.streamlit_arguments([])
    assert arguments == ["run", str(cli.APP_SCRIPT), *cli.DEFAULT_STREAMLIT_OPTIONS]
    assert "--" not in arguments


def test_defaults_listen_on_loopback_and_hide_tracebacks() -> None:
    arguments = cli.streamlit_arguments([])
    assert "--server.address=127.0.0.1" in arguments
    assert "--client.showErrorDetails=type" in arguments


def test_forwarded_server_address_overrides_the_loopback_default() -> None:
    arguments = cli.streamlit_arguments(["--server.address", "0.0.0.0"])
    # Streamlit uses the last value given for an option.
    assert arguments.index("--server.address=0.0.0.0") > arguments.index(
        "--server.address=127.0.0.1"
    )


def test_repository_config_matches_the_launcher_defaults() -> None:
    config = tomllib.loads((PROJECT_ROOT / ".streamlit" / "config.toml").read_text())
    assert config["server"]["address"] == "127.0.0.1"
    assert config["client"]["showErrorDetails"] == "type"


def test_relative_file_is_resolved_against_the_working_directory(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    arguments = cli.streamlit_arguments(["data/events.root"])
    assert arguments[-2:] == ["--", str((tmp_path / "data" / "events.root").resolve())]


def test_absolute_and_home_paths_are_absolute() -> None:
    absolute = str(Path("/data/events.root").resolve())
    assert cli.streamlit_arguments([absolute])[-1] == absolute
    assert cli.streamlit_arguments(["~/events.root"])[-1] == str(
        Path("~/events.root").expanduser().resolve()
    )


@pytest.mark.parametrize(
    "url", ["root://eos.example.org//store/data.root", "https://example.org/data.root"]
)
def test_remote_sources_are_passed_unchanged(url) -> None:
    assert cli.streamlit_arguments([url])[-2:] == ["--", url]


def test_port_no_browser_and_forwarded_options() -> None:
    arguments = cli.streamlit_arguments(
        ["events.root", "--port", "8600", "--no-browser", "--server.maxUploadSize=200"]
    )
    assert "--server.port=8600" in arguments
    assert "--server.headless=true" in arguments
    # Forwarded options follow the defaults, so they take precedence.
    default = arguments.index("--server.maxUploadSize=4096")
    assert arguments.index("--server.maxUploadSize=200") > default
    # The ROOT file is passed to the app script after "--", not to Streamlit.
    assert arguments[-2] == "--"


def test_cli_and_source_detection_use_the_same_remote_prefixes() -> None:
    assert cli.REMOTE_PREFIXES == REMOTE_PREFIXES


@pytest.mark.parametrize("position", [None, 0, 2, 4])
def test_split_streamlit_options_do_not_consume_the_root_file(position) -> None:
    tokens = ["--server.address", "127.0.0.1", "--server.headless", "true"]
    if position is not None:
        tokens.insert(position, "events.root")
    arguments = cli.streamlit_arguments(tokens)
    assert "--server.address=127.0.0.1" in arguments
    assert "--server.headless=true" in arguments
    if position is None:
        assert "--" not in arguments
    else:
        assert arguments[-2:] == ["--", str(Path("events.root").resolve())]


@pytest.mark.parametrize("suffix", [[], ["--no-browser"], ["--"]])
def test_split_streamlit_option_requires_a_value(suffix) -> None:
    with pytest.raises(SystemExit) as error:
        cli.streamlit_arguments(["--server.address", *suffix])
    assert error.value.code == 2


def test_separator_preserves_a_filename_that_looks_like_an_option() -> None:
    arguments = cli.streamlit_arguments(["--", "--server.address.root"])
    assert arguments[-2:] == ["--", str(Path("--server.address.root").resolve())]


@pytest.mark.parametrize(
    ("tokens", "unexpected"),
    [
        (["a.root", "b.root"], "b.root"),
        (["a.root", "--", "b.root"], "b.root"),
        (["--", "a.root", "b.root"], "b.root"),
        (["--", "a.root", "--b.root"], "--b.root"),
        (["a.root", "--server.headless=true", "b.root"], "b.root"),
        (["--server.address", "127.0.0.1", "a.root", "b.root"], "b.root"),
    ],
)
def test_more_than_one_root_file_is_rejected(tokens, unexpected, capsys) -> None:
    with pytest.raises(SystemExit) as error:
        cli.streamlit_arguments(tokens)
    assert error.value.code == 2
    error = capsys.readouterr().err
    assert f"unexpected argument {unexpected!r}" in error
    assert "pattern in quotes" in " ".join(error.split())


def test_separator_without_a_file_opens_nothing() -> None:
    arguments = cli.streamlit_arguments(["--no-browser", "--"])
    assert "--" not in arguments


def test_main_starts_streamlit_with_the_translated_arguments(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        "streamlit.web.cli.main", lambda args, prog_name: calls.append((args, prog_name))
    )
    cli.main(["events.root", "--no-browser"])
    assert calls == [(cli.streamlit_arguments(["events.root", "--no-browser"]), "streamlit")]


def test_app_receives_the_file_passed_after_the_separator(monkeypatch) -> None:
    # Streamlit passes everything after "--" to the app script as its sys.argv.
    monkeypatch.setattr(sys, "argv", [str(cli.APP_SCRIPT), "/data/events.root"])
    assert parse_cli_rootfile() == "/data/events.root"


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], None),
        (["/data/a.root"], "/data/a.root"),
        (["--", "/data/a.root"], "/data/a.root"),
        # Ambiguous: neither file is opened instead of silently picking one.
        (["b.root", "/data/a.root"], None),
        (["b.root", "--", "/data/a.root"], None),
    ],
)
def test_app_only_prefills_an_unambiguous_root_file(argv, expected) -> None:
    assert parse_cli_rootfile(argv) == expected


@pytest.mark.parametrize("option", ["--help", "--version"])
def test_python_module_entry_point_works_without_streamlit_warnings(option) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "root_explorer", option],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0
    assert "root-explorer" in result.stdout
    assert "WARNING" not in result.stderr


def test_packaged_app_prefills_and_opens_the_file_given_on_the_command_line(
    root_path, monkeypatch
) -> None:
    # Streamlit passes the arguments after "--" to the app script as sys.argv.
    monkeypatch.setattr(sys, "argv", [str(cli.APP_SCRIPT), str(root_path)])
    at = AppTest.from_file(str(cli.APP_SCRIPT), default_timeout=20).run()
    assert not at.exception
    assert at.text_input(key="root_path").value == str(root_path)
    assert "Plotter" in [tab.label for tab in at.tabs]


def test_python_module_launch_serves_the_application(root_path, tmp_path) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "root_explorer",
            "--server.address",
            "127.0.0.1",
            str(root_path),
            "--no-browser",
            "--port",
            str(port),
        ],
        cwd=tmp_path,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 60
        while True:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health") as response:
                    assert response.status == 200
                    break
            except OSError:
                assert process.poll() is None, "root-explorer exited before serving the app"
                assert time.monotonic() < deadline, "root-explorer did not start in time"
                time.sleep(0.5)
    finally:
        process.terminate()
        process.wait(timeout=20)


@pytest.mark.parametrize("ending", ["/", "/."])
def test_a_pattern_for_directories_does_not_open_a_file(tmp_path, monkeypatch, ending) -> None:
    (tmp_path / "run_1").mkdir()
    for name in ("run_1/data.root", "run_2.root"):
        (tmp_path / name).touch()
    monkeypatch.chdir(tmp_path)

    argument = cli.streamlit_arguments([f"run_*{ending}"])[-1]
    with pytest.raises(SourceUnavailableError, match=r"use `.*run_\*/\*\.root`"):
        resolve_local_source(argument)
    # Without the slash, and for a directory, nothing changes.
    assert cli.streamlit_arguments(["run_*"])[-1] == str(tmp_path.resolve() / "run_*")
    assert cli.streamlit_arguments(["run_1/"])[-1] == str(tmp_path.resolve() / "run_1")
