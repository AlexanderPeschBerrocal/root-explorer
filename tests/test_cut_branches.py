"""Cuts and weights stay with their branch when other data are opened (#278)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import uproot
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIRST = ("pt", "MET_pt", "mass", "w")


def _write(path: Path, *trees: tuple[str, ...]) -> Path:
    with uproot.recreate(path) as file:
        for index, names in enumerate(trees):
            file.mktree(f"tree{index}", dict.fromkeys(names, np.float64))
            file[f"tree{index}"].extend({name: np.arange(20.0) for name in names})
    return path


def _open(at: AppTest, path: Path) -> AppTest:
    at.text_input(key="root_path").input(str(path)).run()
    assert not at.exception
    return at


def _app(path: Path) -> AppTest:
    app = AppTest.from_file(PROJECT_ROOT / "streamlit_app.py", default_timeout=20).run()
    return _open(app, path)


def _add_cut(at: AppTest, prefix: str, branch: str, index: int = 0) -> None:
    at.number_input(key=f"{prefix}_n_cuts").set_value(index + 1).run()
    at.selectbox(key=f"{prefix}_cut_{index}_branch").select(branch).run()
    at.text_input(key=f"{prefix}_cut_{index}_min").input("10").run()


def _notices(at: AppTest) -> list[str]:
    return [
        item.value
        for item in at.warning
        if "was removed" in item.value or "switched off" in item.value
    ]


@pytest.mark.parametrize("prefix", ["plot", "event"])
def test_limits_are_removed_if_the_new_file_lacks_the_branch(tmp_path, prefix) -> None:
    at = _app(_write(tmp_path / "a.root", FIRST))
    _add_cut(at, prefix, "MET_pt")
    _open(at, _write(tmp_path / "b.root", ("pt", "other")))

    message = (
        "Cut 1 (minimum `10`) was removed, because the selected data have no branch "
        "`MET_pt`. Enter new limits to use it again."
    )
    assert _notices(at) == [message]
    assert at.text_input(key=f"{prefix}_cut_0_min").value == ""
    at.run()
    assert _notices(at) == [message]  # until the user reacts

    at.text_input(key=f"{prefix}_cut_0_max").input("5").run()
    assert _notices(at) == []
    assert at.text_input(key=f"{prefix}_cut_0_max").value == "5"


def test_the_plot_after_the_change_has_no_unwanted_cut(tmp_path) -> None:
    at = _app(_write(tmp_path / "a.root", FIRST))
    _add_cut(at, "plot", "MET_pt")
    path = tmp_path / "b.root"
    with uproot.recreate(path) as file:
        file.mktree("tree0", {"pt": np.float64, "x": np.float64})
        # The cut would start with ``pt``, whose missing values must not matter.
        file["tree0"].extend({"pt": np.array([1.0, np.nan, 30.0]), "x": np.arange(3.0)})
    _open(at, path)
    at.selectbox(key="x_branch").select("x").run()

    def selected() -> int:
        at.button(key="plot_make").click().run()
        assert not at.exception
        return at.session_state["plot_result"]["summary"].iloc[0]["n"]

    assert selected() == 3
    at.text_input(key="plot_cut_0_min").input("10").run()
    assert selected() == 1


def test_a_cut_is_kept_if_the_new_file_has_the_branch(tmp_path) -> None:
    at = _app(_write(tmp_path / "a.root", FIRST))
    _add_cut(at, "plot", "MET_pt")
    _open(at, _write(tmp_path / "b.root", ("other", "MET_pt")))
    assert _notices(at) == []
    assert at.selectbox(key="plot_cut_0_branch").value == "MET_pt"
    assert at.text_input(key="plot_cut_0_min").value == "10"


def test_only_the_affected_cut_changes(tmp_path) -> None:
    at = _app(_write(tmp_path / "a.root", FIRST))
    _add_cut(at, "plot", "pt")
    _add_cut(at, "plot", "MET_pt", index=1)
    _open(at, _write(tmp_path / "b.root", ("other", "pt")))
    assert [at.text_input(key=f"plot_cut_{i}_min").value for i in (0, 1)] == ["10", ""]
    assert at.selectbox(key="plot_cut_0_branch").value == "pt"
    assert len(_notices(at)) == 1

    at.number_input(key="plot_n_cuts").set_value(1).run()
    assert _notices(at) == []


def test_every_branch_of_a_ratio_is_checked(tmp_path) -> None:
    at = _app(_write(tmp_path / "a.root", FIRST))
    at.number_input(key="plot_n_cuts").set_value(1).run()
    at.selectbox(key="plot_cut_0_mode").select("A / B").run()
    at.selectbox(key="plot_cut_0_a").select("pt").run()
    at.selectbox(key="plot_cut_0_b").select("MET_pt").run()
    at.text_input(key="plot_cut_0_max").input("2").run()
    _open(at, _write(tmp_path / "b.root", ("pt", "other")))
    assert at.text_input(key="plot_cut_0_max").value == ""
    assert "Cut 1 (maximum `2`)" in _notices(at)[0]
    assert "no branch `MET_pt`. Enter" in _notices(at)[0]


def test_another_tree_of_the_same_file_is_checked(tmp_path) -> None:
    at = _app(_write(tmp_path / "a.root", FIRST, ("other",)))
    _add_cut(at, "plot", "MET_pt")
    container = next(box for box in at.selectbox if any("tree1" in o for o in box.options))
    container.select_index(1).run()
    assert at.text_input(key="plot_cut_0_min").value == ""
    assert len(_notices(at)) == 1


def test_weights_are_switched_off_if_the_branch_is_missing(tmp_path) -> None:
    at = _app(_write(tmp_path / "a.root", FIRST))
    at.checkbox(key="plot_use_weights").check().run()
    at.selectbox(key="plot_weight_branch").select("w").run()
    _open(at, _write(tmp_path / "b.root", ("w", "other")))
    assert at.checkbox(key="plot_use_weights").value is True
    assert at.selectbox(key="plot_weight_branch").value == "w"
    assert _notices(at) == []

    _open(at, _write(tmp_path / "c.root", ("pt", "weight")))
    assert at.checkbox(key="plot_use_weights").value is False
    message = "**Use weights** was switched off, because the selected data have no branch `w`."
    assert _notices(at) == [message]
    at.checkbox(key="plot_use_weights").check().run()
    assert _notices(at) == []
    assert at.selectbox(key="plot_weight_branch").value == "weight"
