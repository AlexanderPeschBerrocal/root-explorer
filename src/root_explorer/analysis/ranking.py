"""Event-ranking calculations used by the Streamlit application."""

from __future__ import annotations

import awkward as ak
import numpy as np
import pandas as pd
import streamlit as st

from ..io.root import read_field
from ..io.source import SourcePath, SourceVersion, source_version
from .arrays import (
    multiplicity_per_event,
    require_scalar_collection,
    safe_float_array,
    to_numpy_flat,
)


def compute_event_metric(
    path: SourcePath,
    tree_name: str,
    branch: str,
    mode: str,
    entry_start: int,
    entry_stop: int,
    threshold: float | None,
    abs_value: bool,
) -> tuple[np.ndarray, np.ndarray]:
    # The ranking cache sits above read_field(), so it needs its own source version:
    # a cache hit here must not mask a replaced file.
    return _cached_event_metric(
        path,
        source_version(path),
        tree_name,
        branch,
        mode,
        entry_start,
        entry_stop,
        threshold,
        abs_value,
    )


@st.cache_data(show_spinner="Computing event ranking…", max_entries=32)
def _cached_event_metric(
    path: SourcePath,
    version: SourceVersion,
    tree_name: str,
    branch: str,
    mode: str,
    entry_start: int,
    entry_stop: int,
    threshold: float | None,
    abs_value: bool,
) -> tuple[np.ndarray, np.ndarray]:
    arr = read_field(path, tree_name, branch, entry_start, entry_stop)
    if mode == "multiplicity":
        values = multiplicity_per_event(arr)
    else:
        require_scalar_collection(arr, f"Ranking by {mode}")
        vals = ak.values_astype(arr, np.float64)
        if abs_value:
            vals = abs(vals)
        try:
            ak.num(vals, axis=1)
            is_jagged = True
        except Exception:
            is_jagged = False

        if is_jagged:
            # Skip stored NaN values in every measure, as in reduce_per_event().
            vals = ak.nan_to_none(vals)
            if mode == "sum":
                reduced = ak.sum(vals, axis=1)
            elif mode == "mean":
                reduced = ak.mean(vals, axis=1)
            elif mode == "max":
                reduced = ak.max(vals, axis=1, mask_identity=False)
            elif mode == "min":
                reduced = ak.min(vals, axis=1, mask_identity=False)
            elif mode == "count_above":
                reduced = ak.sum(vals > (threshold or 0.0), axis=1)
            elif mode == "count_below":
                reduced = ak.sum(vals < (threshold or 0.0), axis=1)
            else:
                raise ValueError(f"Unknown metric: {mode}")
            # A missing collection gives a missing metric for that event, keeping one
            # value per event so the event indices below stay correct.
            values = ak.to_numpy(ak.fill_none(reduced, np.nan)).astype(float)
        else:
            # One value per event, with missing values kept as NaN at their position.
            flat = safe_float_array(to_numpy_flat(vals))
            missing = ~np.isfinite(flat)
            if mode in {"sum", "mean", "max", "min"}:
                values = flat
            elif mode == "count_above":
                values = np.where(missing, np.nan, flat > (threshold or 0.0)).astype(float)
            elif mode == "count_below":
                values = np.where(missing, np.nan, flat < (threshold or 0.0)).astype(float)
            else:
                raise ValueError(f"Unknown metric: {mode}")
    values = np.asarray(values, dtype=float)
    values[~np.isfinite(values)] = np.nan
    events = np.arange(entry_start, entry_start + len(values), dtype=int)
    if len(values) != len(ak.Array(arr)):
        raise ValueError(
            f"The ranking metric for {branch!r} has {len(values)} value(s) for "
            f"{len(ak.Array(arr))} event(s); event numbers cannot be assigned reliably."
        )
    return events, values


def metric_dataframe(
    event_indices: np.ndarray, values: np.ndarray, descending: bool, max_rows: int
) -> pd.DataFrame:
    mask = np.isfinite(values)
    df = pd.DataFrame({"event": event_indices[mask].astype(int), "metric": values[mask]})
    # Ties keep ascending event order, so the table is reproducible.
    ranked = df.sort_values(["metric", "event"], ascending=[not descending, True], kind="mergesort")
    return ranked.head(max_rows).reset_index(drop=True)
