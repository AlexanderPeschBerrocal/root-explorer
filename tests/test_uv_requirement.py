"""The hash-checked uv requirement that Docker and Read the Docs install."""

from __future__ import annotations

import importlib
import sys
import tomllib
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def uv_requirement(monkeypatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    monkeypatch.delitem(sys.modules, "uv_requirement", raising=False)
    return importlib.import_module("uv_requirement")


def locked_uv(version: str, *hashes: str) -> dict:
    wheels = [{"url": f"https://example.invalid/{i}.whl", "hash": h} for i, h in enumerate(hashes)]
    return {"name": "uv", "version": version, "wheels": wheels}


def test_requirement_pins_the_locked_version_with_every_wheel_hash(uv_requirement) -> None:
    lock = {
        "package": [
            {"name": "uvicorn", "version": "0.54.0", "wheels": [{"hash": "sha256:cc"}]},
            locked_uv("0.13.6", "sha256:aa", "sha256:bb"),
        ]
    }

    assert uv_requirement.uv_requirement(lock) == "uv==0.13.6 --hash=sha256:aa --hash=sha256:bb"


@pytest.mark.parametrize(
    ("packages", "message"),
    [
        ([], "exactly once, not 0 times"),
        ([locked_uv("0.13.6", "sha256:aa"), locked_uv("0.13.7", "sha256:bb")], "not 2 times"),
        ([locked_uv("0.13.6")], "no wheels for uv 0.13.6"),
    ],
)
def test_requirement_refuses_a_lock_without_one_hashed_uv(
    uv_requirement, packages, message
) -> None:
    with pytest.raises(ValueError, match=message):
        uv_requirement.uv_requirement({"package": packages})


def test_command_line_prints_the_requirement_or_exits_with_the_reason(
    uv_requirement, tmp_path, capsys
) -> None:
    lock = tmp_path / "uv.lock"
    lock.write_text(
        '[[package]]\nname = "uv"\nversion = "0.13.6"\nwheels = [{ hash = "sha256:aa" }]\n'
    )
    uv_requirement.main([str(lock)])
    assert capsys.readouterr().out == "uv==0.13.6 --hash=sha256:aa\n"

    lock.write_text("version = 1\n")
    with pytest.raises(SystemExit, match="must lock uv exactly once"):
        uv_requirement.main([str(lock)])
    with pytest.raises(SystemExit, match="usage"):
        uv_requirement.main([])


def test_project_lock_pins_uv_exactly_for_every_docker_platform(uv_requirement) -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    (package,) = (p for p in lock["package"] if p["name"] == "uv")

    # The `uv` group's exact pin is the one uv version; uv.lock agrees with it.
    assert pyproject["dependency-groups"]["uv"] == [f"uv=={package['version']}"]
    assert uv_requirement.uv_requirement(lock).startswith(f"uv=={package['version']} --hash=")
    # Developers keep their own uv; only CI, Docker and Read the Docs install this one.
    assert {"include-group": "uv"} not in pyproject["dependency-groups"]["dev"]
    # The Docker image is built for linux/amd64 and linux/arm64 on glibc.
    wheels = [wheel["url"].rsplit("/", 1)[1] for wheel in package["wheels"]]
    for arch in ("x86_64", "aarch64"):
        assert any("manylinux" in wheel and wheel.endswith(f"_{arch}.whl") for wheel in wheels)
