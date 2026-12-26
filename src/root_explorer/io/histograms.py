"""Read persisted ROOT histograms into the canonical Scikit-HEP representation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import hist
import numpy as np

from .root import open_uproot_source


class UnsupportedHistogramError(ValueError):
    """The selected ROOT object cannot be displayed as a 1D or 2D histogram."""


# ROOT's TProfile::fErrorMode: Uproot's name for it and the meaning of the errors.
PROFILE_ERROR_MODES = {
    0: ("", "standard error on the mean"),
    1: ("s", "spread (standard deviation) of the values, ROOT option s"),
    2: ("i", "error on the mean for integer values, ROOT option i"),
    3: ("g", "1/√(sum of weights), for combining measurements with weights 1/σ², ROOT option g"),
}


@dataclass(frozen=True)
class PersistedHistogram:
    """A canonical histogram with ROOT-specific display metadata.

    `histogram` contains all bins, including flow bins. `profile_variances`
    contains the visible squared errors of profiles in the stored ROOT error mode,
    which `error_description` names; they are not Poisson count variances.
    `profile_entries` stores ROOT's effective number of entries, including
    flow bins. It distinguishes an empty profile bin from a measured mean of
    zero, which have identical numerical histogram values.
    """

    histogram: hist.Hist
    classname: str
    kind: str
    title: str
    x_label: str
    y_label: str
    colorbar_label: str
    profile_variances: np.ndarray | None = None
    profile_entries: np.ndarray | None = None
    error_description: str = ""

    @property
    def is_profile(self) -> bool:
        return self.kind == "MEAN"


def _axis_title(obj: Any, member: str, fallback: str) -> str:
    """Prefer the stored ROOT axis title over semicolon-delimited title text."""
    try:
        title = str(obj.member(member).member("fTitle") or "").strip()
    except (AttributeError, KeyError, ValueError):
        title = ""
    return title or fallback


def _profile_error_mode(obj: Any) -> tuple[str, str]:
    """Return how ROOT calculates the errors of this profile."""
    mode = int(obj.member("fErrorMode"))
    if mode not in PROFILE_ERROR_MODES:
        raise UnsupportedHistogramError(f"Unknown profile error mode {mode}.")
    return PROFILE_ERROR_MODES[mode]


def _profile2d_fallback(obj: Any) -> hist.Hist:
    """Adapt a ROOT TProfile2D while Uproot's to_boost is unimplemented.

    This preserves the bin means and their errors in the stored ROOT error mode,
    including flow bins. The Weight storage is used *only* to store these
    two arrays; it does not imply that profile means are sums of weights.
    """
    axes = [
        hist.axis.Variable(
            np.asarray(obj.axis(i).edges(), dtype=float),
            name=("x", "y")[i],
            label=str(obj.axis(i).member("fTitle") or ""),
            underflow=True,
            overflow=True,
        )
        for i in range(2)
    ]
    result = hist.Hist(*axes, storage=hist.storage.Weight())
    view = result.view(flow=True)
    view.value[...] = np.asarray(obj.values(flow=True), dtype=float)
    view.variance[...] = np.asarray(
        obj.variances(flow=True, error_mode=_profile_error_mode(obj)[0]), dtype=float
    )
    return result


def _refuse_buffered_entries(obj: Any) -> None:
    """Refuse a histogram with entries that ROOT has not filled into the bins yet.

    ROOT keeps entries in ``fBuffer`` if the axis range is automatic or ``SetBuffer``
    was called. They are missing from the bins of an object written in this state,
    which are usually all empty. ROOT fills them after reading; Uproot does not. The
    first buffer element is their number, zero or negative once they are in the bins.
    """
    buffer = obj.member("fBuffer", none_if_missing=True)
    if buffer is None or len(buffer) == 0 or buffer[0] <= 0:
        return
    raise UnsupportedHistogramError(
        f"This {obj.classname} was saved before ROOT filled its {int(buffer[0]):,} buffered "
        "entries into bins, so they are missing from the bins in the file. Call BufferEmpty() "
        "on it in ROOT and write it again."
    )


def histogram_from_object(obj: Any) -> PersistedHistogram:
    """Adapt a deserialised Uproot histogram without rebinning its contents."""
    classname = str(getattr(obj, "classname", type(obj).__name__))
    if not classname.startswith(("TH1", "TH2", "TProfile")) or classname.startswith(
        ("TH2Poly", "TH3", "TProfile3D")
    ):
        raise UnsupportedHistogramError(
            f"ROOT class {classname} is not supported for persisted histogram plotting."
        )
    kind = str(getattr(obj, "kind", ""))
    if kind not in {"COUNT", "MEAN"}:
        raise UnsupportedHistogramError(f"Unrecognised histogram semantics for {classname}: {kind}")
    _refuse_buffered_entries(obj)

    try:
        try:
            histogram = obj.to_hist()
        except NotImplementedError:
            if classname != "TProfile2D":
                raise
            histogram = _profile2d_fallback(obj)
    except (AttributeError, TypeError, ValueError, NotImplementedError) as exc:
        raise UnsupportedHistogramError(f"Cannot convert {classname} to hist.Hist: {exc}") from exc

    if not isinstance(histogram, hist.Hist) or histogram.ndim not in (1, 2):
        raise UnsupportedHistogramError(f"{classname} is not a supported 1D or 2D histogram.")

    parts = str(getattr(obj, "title", "") or "").split(";")
    title = parts[0].strip()
    x_label = _axis_title(obj, "fXaxis", parts[1].strip() if len(parts) > 1 else "")
    y_label = _axis_title(obj, "fYaxis", parts[2].strip() if len(parts) > 2 else "")
    z_label = _axis_title(obj, "fZaxis", parts[3].strip() if len(parts) > 3 else "")

    profile_variances = None
    profile_entries = None
    error_description = ""
    if kind == "MEAN":
        # Effective entries provide occupancy independently of the bin mean:
        # a populated bin with mean zero must remain visible.
        error_mode, error_description = _profile_error_mode(obj)
        profile_variances = np.asarray(
            obj.variances(flow=False, error_mode=error_mode), dtype=float
        ).copy()
        profile_entries = np.asarray(obj.counts(flow=True), dtype=float).copy()
        if profile_entries.shape != np.asarray(histogram.values(flow=True)).shape:
            raise UnsupportedHistogramError(
                f"Profile occupancy dimensions do not match {classname} histogram bins."
            )
    return PersistedHistogram(
        histogram=histogram,
        classname=classname,
        kind=kind,
        title=title,
        x_label=x_label or "x",
        y_label=y_label
        or (
            "Mean"
            if kind == "MEAN" and histogram.ndim == 1
            else "Entries"
            if histogram.ndim == 1
            else "y"
        ),
        colorbar_label=z_label or ("Mean" if kind == "MEAN" else "Bin content"),
        profile_variances=profile_variances,
        profile_entries=profile_entries,
        error_description=error_description,
    )


def read_histogram(root_path: str, object_path: str) -> PersistedHistogram:
    """Load only the selected histogram, honouring nested paths and ROOT cycles."""
    with open_uproot_source(root_path) as root_file:
        return histogram_from_object(root_file[object_path])
