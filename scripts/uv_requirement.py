"""Print the uv locked in uv.lock as a hash-checked pip requirement.

The ``uv`` dependency group in pyproject.toml sets the uv version for CI, Docker
and Read the Docs, and uv.lock records it with the hashes of its wheels. Docker
and Read the Docs need uv before they can use the lock, so they install it with
pip, which refuses a wheel whose hash is not in the lock::

    python scripts/uv_requirement.py uv.lock > uv-requirement.txt
    python -m pip install --require-hashes --no-deps --only-binary=:all: \\
        -r uv-requirement.txt

Only the standard library is used, so this runs before anything is installed.
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path
from typing import Any


def uv_requirement(lock: dict[str, Any]) -> str:
    """Return ``uv==<locked version>`` with a ``--hash`` for every locked wheel."""
    packages = [package for package in lock.get("package", []) if package["name"] == "uv"]
    if len(packages) != 1:
        raise ValueError(f"uv.lock must lock uv exactly once, not {len(packages)} times")
    (package,) = packages
    hashes = [f"--hash={wheel['hash']}" for wheel in package.get("wheels", [])]
    if not hashes:
        raise ValueError(f"uv.lock records no wheels for uv {package['version']}")
    return " ".join([f"uv=={package['version']}", *hashes])


def main(argv: list[str]) -> None:
    if len(argv) != 1:
        sys.exit("usage: uv_requirement.py UV_LOCK")
    try:
        print(uv_requirement(tomllib.loads(Path(argv[0]).read_text())))
    except ValueError as error:
        sys.exit(f"{argv[0]}: {error}")


if __name__ == "__main__":
    main(sys.argv[1:])
