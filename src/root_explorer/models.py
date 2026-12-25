"""Small data models shared by ROOT Explorer components."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

FieldStructure = Literal[
    "scalar",
    "regular",
    "jagged",
    "nested/record",
    "unknown",
    "unsupported",
]


RootObjectKind = Literal[
    "directory",
    "ttree",
    "rntuple",
    "histogram",
    "graph",
    "workspace",
    "other",
]


@dataclass(frozen=True)
class RootObjectInfo:
    """Metadata-only description of one keyed object in a ROOT file."""

    path: str
    name: str
    classname: str
    parent: str
    cycle: int | None
    kind: RootObjectKind

    @property
    def qualified_path(self) -> str:
        """Return the ROOT path including its cycle when one is available."""

        if self.cycle is None:
            return self.path
        return f"{self.path};{self.cycle}"


@dataclass(frozen=True)
class GraphData:
    """Point coordinates, uncertainties, and labels detached from Uproot models."""

    x: np.ndarray
    y: np.ndarray
    xerr_low: np.ndarray | None = None
    xerr_high: np.ndarray | None = None
    yerr_low: np.ndarray | None = None
    yerr_high: np.ndarray | None = None
    title: str = ""
    x_label: str = ""
    y_label: str = ""


@dataclass(frozen=True)
class FieldInfo:
    """Small summary of one field in an event container."""

    name: str
    typename: str
    interpretation: str
    collection: str
    field: str
    description: str | None = None
    structure: FieldStructure = "unknown"
    dtype: str = "unknown"
    fixed_shape: tuple[int, ...] = ()
    # Full type without optionality, e.g. ``var * var * float64``; empty if unknown.
    value_type: str = ""


@dataclass(frozen=True)
class VariableSpec:
    """A user-selected variable definition."""

    mode: str
    branch: str | None = None
    index: int = 0
    branch_a: str | None = None
    branch_b: str | None = None
    branch_c: str | None = None
    branch_d: str | None = None
    label: str = ""
    longitudinal_kind: str = "eta"


@dataclass(frozen=True)
class EventContainerAvailability:
    """An event container of a multi-file dataset and the files that lack it.

    ``problems`` describes every file in which the container is missing or has
    another storage type. The container can only be read if there are none.
    """

    info: RootObjectInfo
    problems: tuple[str, ...] = ()


@dataclass(frozen=True)
class FileSetSchema:
    """What the files of a multi-file dataset have in common for one event container.

    ``excluded`` maps each field that is missing or has another type in some files to
    the reason, so the application can name it instead of dropping it silently.
    ``empty_files`` have no entries; their fields are not compared, because outputs
    without selected events often lack them.
    """

    entry_counts: tuple[int, ...]
    field_info: list[FieldInfo]
    excluded: dict[str, str]
    empty_files: tuple[str, ...] = ()
