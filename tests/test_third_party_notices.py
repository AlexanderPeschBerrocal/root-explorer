"""The licence table must list exactly the direct runtime dependencies."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_licence_table_lists_exactly_the_runtime_dependencies() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    declared = {
        re.split(r"[^\w.-]", item, maxsplit=1)[0].lower() for item in project["dependencies"]
    }

    notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| *([^|]+?) *\| *([^|]+?) *\|$", notices, re.M)
    assert rows[:2] == [("Package", "Licence"), ("---", "---")]
    listed = [package.lower() for package, _ in rows[2:]]

    assert sorted(listed) == sorted(declared)
