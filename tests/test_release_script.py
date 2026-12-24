"""The release helper undoes its changes when it cannot create the release commit."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    os.name == "nt" or shutil.which("git") is None, reason="needs git and POSIX scripts"
)


def git(checkout: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=checkout, text=True).strip()


def write_tool(folder: Path, name: str, script: str) -> None:
    tool = folder / name
    tool.write_text(f"#!/bin/sh\n{script}\n")
    tool.chmod(0o755)


@pytest.fixture
def checkout(tmp_path, monkeypatch) -> Path:
    """A clean main checkout, with stand-ins for bump-my-version and uv on PATH."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "Test")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "test@example.invalid")
    tools = tmp_path / "tools"
    tools.mkdir()
    monkeypatch.setenv("PATH", str(tools), prepend=os.pathsep)
    write_tool(
        tools,
        "bump-my-version",
        """printf '[project]\\nversion = "2026.12.0"\\n' > pyproject.toml""",
    )
    write_tool(
        tools,
        "uv",
        """printf '[[package]]\\nname = "root-explorer"\\nversion = "2026.12.0"\\n' > uv.lock""",
    )

    checkout = tmp_path / "checkout"
    (checkout / "scripts").mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / "release.py", checkout / "scripts")
    (checkout / "pyproject.toml").write_text('[project]\nversion = "2026.10.1"\n')
    (checkout / "uv.lock").write_text(
        '[[package]]\nname = "root-explorer"\nversion = "2026.10.1"\n'
    )
    git(checkout, "init", "--quiet", "--initial-branch=main")
    git(checkout, "add", ".")
    git(checkout, "commit", "--quiet", "-m", "Start")
    return checkout


def release(checkout: Path) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, "scripts/release.py", "release"]
    return subprocess.run(command, cwd=checkout, capture_output=True, text=True, timeout=60)


def test_release_creates_one_commit_with_an_annotated_tag(checkout) -> None:
    result = release(checkout)
    assert result.returncode == 0, result.stderr
    assert git(checkout, "log", "-1", "--format=%s") == "Release: 2026.12.0"
    assert git(checkout, "cat-file", "-t", "v2026.12.0") == "tag"
    assert git(checkout, "status", "--porcelain") == ""
    assert "git push --atomic --follow-tags" in result.stdout


@pytest.mark.parametrize("failure", ["lock", "commit", "existing tag"])
def test_failed_release_leaves_the_checkout_unchanged(checkout, failure) -> None:
    if failure == "lock":
        write_tool(checkout.parent / "tools", "uv", "echo broken > uv.lock; exit 2")
    elif failure == "commit":
        write_tool(checkout / ".git" / "hooks", "pre-commit", "exit 1")
    else:
        git(checkout, "tag", "v2026.12.0")
    head = git(checkout, "rev-parse", "HEAD")
    tags = git(checkout, "tag")

    assert release(checkout).returncode != 0

    assert git(checkout, "rev-parse", "HEAD") == head
    assert git(checkout, "tag") == tags
    assert git(checkout, "status", "--porcelain") == ""
