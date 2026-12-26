"""Metadata-first ROOT catalogue and event-container access helpers."""

from __future__ import annotations

import argparse
import http.client
import re
from collections.abc import Collection, Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import awkward as ak
import numpy as np
import streamlit as st
import uproot
from uproot.deserialization import DeserializationError

from ..config import REMOTE_TIMEOUT_SECONDS
from ..models import (
    EventContainerAvailability,
    FieldInfo,
    FieldStructure,
    FileSetSchema,
    RootObjectInfo,
    RootObjectKind,
)
from .source import (
    SourcePath,
    SourceVersion,
    code_span,
    file_labels,
    is_remote_source,
    source_version,
)

_ROOT_LEAFLIST_RE = re.compile(r"(?:[^:/]+(?:\[[^\]]+\])*/[BbSsIiFfDdLlOoGgCc](?::|$))+")


def split_root_cycle(key: str) -> tuple[str, int | None]:
    """Split a ROOT key into its cycle-free path and optional cycle number."""

    path, separator, cycle_text = key.rpartition(";")
    if separator and cycle_text.isdigit():
        return path, int(cycle_text)
    return key, None


def classify_root_object(classname: str) -> RootObjectKind:
    """Classify a ROOT classname without deserialising the corresponding object."""

    if classname.startswith("TDirectory"):
        return "directory"
    if classname == "TTree" or classname.startswith("TNtuple"):
        return "ttree"
    if classname == "RNTuple" or classname.endswith("::RNTuple"):
        return "rntuple"
    if classname.startswith(("TH1", "TH2", "TH3", "TProfile")):
        return "histogram"
    if classname.startswith("TGraph"):
        return "graph"
    if classname == "RooWorkspace" or classname.endswith("::RooWorkspace"):
        return "workspace"
    return "other"


def _root_object_sort_key(info: RootObjectInfo) -> tuple[str, str, int]:
    return (info.path.casefold(), info.path, -1 if info.cycle is None else info.cycle)


def build_root_catalogue(root_file: Any) -> tuple[RootObjectInfo, ...]:
    """Return metadata for all keyed ROOT objects without loading their payloads."""

    catalogue: list[RootObjectInfo] = []
    for key, classname in root_file.classnames(recursive=True, cycle=True).items():
        path, cycle = split_root_cycle(str(key))
        parent, separator, name = path.rpartition("/")
        if not separator:
            parent = ""
            name = path
        catalogue.append(
            RootObjectInfo(
                path=path,
                name=name,
                classname=str(classname),
                parent=parent,
                cycle=cycle,
                kind=classify_root_object(str(classname)),
            )
        )
    return tuple(sorted(catalogue, key=_root_object_sort_key))


def get_root_catalogue(path: str) -> tuple[RootObjectInfo, ...]:
    """Open a ROOT file and return its metadata-only object catalogue."""

    return _cached_get_root_catalogue(path, source_version(path))


@st.cache_data(show_spinner=False, max_entries=32)
def _cached_get_root_catalogue(path: str, version: SourceVersion) -> tuple[RootObjectInfo, ...]:
    """Cached implementation; ``version`` only keys the cache (see ``io.source``)."""

    with open_uproot_source(path) as root_file:
        catalogue = build_root_catalogue(root_file)
    if not catalogue and is_remote_source(path):
        # A server that returns the wrong bytes can make a non-empty file look empty;
        # an empty catalogue would then be misreported as "no event data".
        raise OSError(
            "The remote file lists no ROOT objects. If it is not empty, the server "
            "returned unexpected data; download the file and open it locally."
        )
    return catalogue


def latest_root_objects(catalogue: Sequence[RootObjectInfo]) -> tuple[RootObjectInfo, ...]:
    """Return only the highest ROOT cycle for every cycle-free object path."""

    latest: dict[str, RootObjectInfo] = {}
    for info in catalogue:
        previous = latest.get(info.path)
        previous_cycle = -1 if previous is None or previous.cycle is None else previous.cycle
        current_cycle = -1 if info.cycle is None else info.cycle
        if previous is None or current_cycle >= previous_cycle:
            latest[info.path] = info
    return tuple(sorted(latest.values(), key=_root_object_sort_key))


def filter_root_objects(
    catalogue: Sequence[RootObjectInfo],
    *,
    kinds: Collection[RootObjectKind] | None = None,
    latest_only: bool = True,
) -> tuple[RootObjectInfo, ...]:
    """Filter catalogue entries by kind, optionally keeping only the latest cycles."""

    objects = latest_root_objects(catalogue) if latest_only else tuple(catalogue)
    if kinds is None:
        return objects
    return tuple(info for info in objects if info.kind in kinds)


def event_container_infos(
    catalogue: Sequence[RootObjectInfo], *, latest_only: bool = True
) -> tuple[RootObjectInfo, ...]:
    """Return TTree and RNTuple catalogue entries."""

    return filter_root_objects(
        catalogue,
        kinds={"ttree", "rntuple"},
        latest_only=latest_only,
    )


def event_container_kind_from_info(info: RootObjectInfo) -> str:
    """Return the user-facing event-container type from catalogue metadata."""

    if info.kind == "rntuple":
        return "RNTuple"
    if info.kind == "ttree":
        return "TTree"
    raise TypeError(f"ROOT object is not an event container: {info.classname}")


def parse_cli_rootfile(argv: Sequence[str] | None = None) -> str | None:
    """Return the ROOT file passed to the app script, if exactly one was given.

    Several positional arguments are ambiguous, so none of them is pre-selected
    rather than silently opening an arbitrary one.
    """

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("rootfiles", nargs="*")
    args, _ = parser.parse_known_args(argv)
    rootfiles: list[str] = args.rootfiles
    return rootfiles[0] if len(rootfiles) == 1 else None


class RemoteBackendUnavailableError(ImportError):
    """Raised when the package needed to read a remote source is not installed."""


def remote_backend_message(path: str) -> str | None:
    """Name what to install to read ``path``, or return ``None`` for local sources."""

    # http(s):// needs no extra package: Uproot's HTTPSource uses the standard library.
    if path.startswith("root://"):
        return (
            f"Reading root:// (XRootD) sources such as `{path}` requires the optional "
            "Python packages fsspec-xrootd and xrootd. "
            "Install both with `pip install 'fsspec-xrootd>=0.5.0'`."
        )
    return None


_TRANSPORT_PACKAGES = ("fsspec_xrootd", "fsspec-xrootd", "xrootd")


@contextmanager
def explain_missing_remote_backend(path: str) -> Iterator[None]:
    """Turn a missing transport package of a remote ``path`` into a clear error."""

    try:
        yield
    except RemoteBackendUnavailableError:
        raise
    except ImportError as exc:
        message = remote_backend_message(path) if is_remote_source(path) else None
        # Only relabel errors about a transport package, not unrelated imports.
        mentioned = f"{exc.name or ''} {exc}".casefold()
        if message is None or not any(name in mentioned for name in _TRANSPORT_PACKAGES):
            raise
        raise RemoteBackendUnavailableError(message) from exc


def uproot_open_options(path: str) -> dict[str, Any]:
    """Return Uproot options that make remote reads fail clearly instead of hanging.

    For http(s):// sources, Uproot's own HTTP source is used: it insists on byte-range
    responses (status 206), so a server that ignores ranges is reported as such rather
    than silently misread, and it honours the timeout. XRootD takes whole seconds.
    """

    if path.startswith(("http://", "https://")):
        return {"handler": uproot.source.http.HTTPSource, "timeout": float(REMOTE_TIMEOUT_SECONDS)}
    if path.startswith("root://"):
        return {"timeout": int(REMOTE_TIMEOUT_SECONDS)}
    return {}


def open_uproot_source(path: str) -> Any:
    """Open ``path`` with Uproot, naming the missing backend of a remote source."""

    with explain_missing_remote_backend(path):
        return uproot.open(path, **uproot_open_options(path))


def open_uproot_source_standalone(path: str) -> Any:
    """Standalone-script equivalent of open_uproot_source.

    Outside the app, fsspec's own error already names a missing remote backend.
    """

    return uproot.open(path, **uproot_open_options(path))


def _error_chain(error: BaseException) -> Iterator[BaseException]:
    """Yield ``error`` and the exceptions it was raised from, innermost last."""

    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def read_error_reason(error: BaseException) -> str:
    """Return a short, never empty, user-facing reason for a failed read.

    Timeouts, servers without byte-range support and truncated files get an
    explanation with a remedy. Uproot's ``DeserializationError`` is reported as damaged
    or unsupported data, with the detail from its ``message``: its full text starts with
    "while reading" and contains the path. Any other error is reduced to the first line of its
    message (continued onto the next line when it ends with a comma, as Uproot's
    multi-line messages do), or its type name when the message is empty (as for
    fsspec's timeout error).
    """

    if isinstance(error, FileSetError):
        # Its message is complete, whereas the causes below do not name the file.
        return str(error)
    chain = list(_error_chain(error))
    if any(isinstance(item, TimeoutError) for item in chain):
        return (
            f"The server did not respond within {REMOTE_TIMEOUT_SECONDS} s. Check the "
            "address and your connection, then try again with Reload source."
        )
    if any(
        isinstance(item, http.client.HTTPException) and "rather than 206" in str(item)
        for item in chain
    ):
        return (
            "The server does not support HTTP range requests, which ROOT files need. "
            "Download the file and open it locally."
        )
    for item in chain:
        truncated = re.search(_TRUNCATED_READ_PATTERN, str(item))
        if truncated:
            expected, received = (int(group) for group in truncated.groups())
            return (
                "The file is truncated or incomplete: a read expected "
                f"{expected:,} bytes but received {received:,}. Check that the file was "
                "written and copied completely."
            )
    if isinstance(error, DeserializationError):
        reason = "The stored data is damaged or has an unsupported format"
        # Some messages continue with an empty line, further details and the file path.
        detail = re.split(r"\n\s*\n|\n\s*in file ", str(error.message or "").strip())[0]
        return f"{reason}: {' '.join(detail.split())}" if detail.strip() else f"{reason}."
    lines = [line.strip() for line in str(error).strip().splitlines() if line.strip()]
    if not lines:
        return type(error).__name__
    if lines[0].endswith(",") and len(lines) > 1:
        return f"{lines[0]} {lines[1]}"
    return lines[0]


# Uproot's message when a file ends before the bytes it promises, e.g. a 0-byte or
# partially copied file: "expected Chunk of length 403,\nreceived 0 bytes from ...".
# A plain string, not a compiled pattern, so that exported scripts can vendor it.
_TRUNCATED_READ_PATTERN = r"expected Chunk of length (\d+),\s*received (\d+) bytes"


class ObjectReadError(OSError):
    """Raised when a persisted ROOT object, such as a histogram, cannot be read.

    The message names the object and source; the original exception is kept as
    ``__cause__`` for technical details.
    """


@contextmanager
def object_read_errors(
    path: str,
    object_path: str,
    description: str,
    *,
    keep: tuple[type[BaseException], ...] = (),
) -> Iterator[None]:
    """Turn any failure while reading an object into an :class:`ObjectReadError`.

    Readers raise unpredictable exception types for corrupt payloads or broken
    connections (``zlib.error``, Uproot's ``DeserializationError``, or
    http.client errors), so all of them are wrapped. Errors in ``keep`` already carry
    a user-facing message and pass through unchanged, as does a missing backend.
    """

    passthrough: tuple[type[BaseException], ...] = (RemoteBackendUnavailableError, *keep)
    try:
        with explain_missing_remote_backend(path):
            yield
    except passthrough:
        raise
    except Exception as exc:
        raise ObjectReadError(
            f"Could not read {description} `{object_path}` in `{_source_name(path)}`: "
            f"{read_error_reason(exc)}"
        ) from exc


def open_root_file(path: str) -> Any:
    """Return a shared Uproot handle for the current version of ``path``."""

    return _cached_open_root_file(path, source_version(path))


@st.cache_resource(show_spinner=False, max_entries=8)
def _cached_open_root_file(path: str, version: SourceVersion) -> Any:
    """Cached implementation; ``version`` only keys the cache (see ``io.source``).

    Every source version opens a new handle, so the number of retained handles is
    bounded to avoid keeping many superseded files open.
    """

    return open_uproot_source(path)


def is_event_container(obj: Any) -> bool:
    """Return whether ``obj`` is a readable TTree or RNTuple."""

    return isinstance(
        obj,
        (
            uproot.behaviors.TTree.TTree,
            uproot.behaviors.RNTuple.RNTuple,
        ),
    )


def event_container_kind(obj: Any) -> str:
    """Return the ROOT storage type for a known event container."""

    if isinstance(obj, uproot.behaviors.RNTuple.RNTuple):
        return "RNTuple"
    if isinstance(obj, uproot.behaviors.TTree.TTree):
        return "TTree"
    raise TypeError(f"Unsupported event container type: {type(obj).__name__}")


def walk_event_containers(root_file: Any) -> list[str]:
    """Return readable TTree and RNTuple paths from the shared ROOT catalogue."""

    return [info.path for info in event_container_infos(build_root_catalogue(root_file))]


def get_entry_count(path: SourcePath, container_name: str) -> int:
    """Return the number of entries in an event container, summed over all files."""

    if not isinstance(path, str):
        return sum(get_file_set_schema(path, container_name).entry_counts)
    return _cached_get_entry_count(path, source_version(path), container_name)


@st.cache_data(show_spinner=False, max_entries=64)
def _cached_get_entry_count(path: str, version: SourceVersion, container_name: str) -> int:
    """Cached implementation; ``version`` only keys the cache (see ``io.source``)."""

    with open_uproot_source(path) as root_file:
        return int(root_file[container_name].num_entries)


def split_collection(field_name: str) -> tuple[str, str]:
    """Infer a HEP-style collection and field from a field name.

    Examples
    --------
    Muon_pt      -> (Muon, pt)
    Electron.eta -> (Electron, eta)
    eventNumber  -> (event-level, eventNumber)
    """

    if "." in field_name:
        head, tail = field_name.split(".", 1)
        return head or "event-level", tail or field_name
    if "_" in field_name:
        head, tail = field_name.split("_", 1)
        if head and tail:
            return head, tail
    return "event-level", field_name


def source_field_description(field_object: Any, field_name: str) -> str | None:
    """Return useful source-provided documentation for a field when available.

    RNTuple fields expose a dedicated ``description`` attribute. TTree branches
    generally use ``title`` for their ROOT leaf-list declaration, but files may
    replace it with human-readable documentation. Leaf-list implementation
    strings are deliberately excluded because typename and interpretation are
    already displayed separately.
    """

    for attribute in ("description", "title"):
        try:
            raw_value = getattr(field_object, attribute)
        except Exception:
            continue
        try:
            if isinstance(raw_value, bytes):
                value = raw_value.decode(errors="replace").strip()
            else:
                value = str(raw_value).strip() if raw_value is not None else ""
        except Exception:
            continue
        if not value or value == field_name or _ROOT_LEAFLIST_RE.fullmatch(value):
            continue
        return value
    return None


def _source_field_form(field_object: Any) -> ak.forms.Form | None:
    """Return one field's Awkward form using schema metadata only."""

    interpretation = getattr(field_object, "interpretation", None)
    if interpretation is not None and hasattr(interpretation, "awkward_form"):
        try:
            return interpretation.awkward_form(field_object.file)
        except Exception:
            pass

    if hasattr(field_object, "to_akform"):
        try:
            form, _ = field_object.to_akform()
            if isinstance(form, ak.forms.RecordForm) and len(form.contents) == 1:
                return form.contents[0]
            return form
        except Exception:
            pass
    return None


def _form_is_string(form: ak.forms.Form) -> bool:
    return form.parameter("__array__") in {"string", "bytestring", "char", "byte"}


def classify_field_form(
    form: ak.forms.Form,
) -> tuple[FieldStructure, str, tuple[int, ...]]:
    """Classify a schema form without reading field values."""

    if _form_is_string(form):
        return "unsupported", "string", ()

    if isinstance(
        form,
        (
            ak.forms.IndexedForm,
            ak.forms.IndexedOptionForm,
            ak.forms.ByteMaskedForm,
            ak.forms.BitMaskedForm,
            ak.forms.UnmaskedForm,
        ),
    ):
        return classify_field_form(form.content)

    if isinstance(form, ak.forms.NumpyForm):
        dtype = form.primitive
        try:
            numeric = np.issubdtype(np.dtype(dtype), np.number) or np.dtype(dtype) == np.bool_
        except TypeError:
            numeric = False
        if not numeric:
            return "unsupported", dtype, ()
        numpy_shape = tuple(int(size) for size in form.inner_shape)
        return ("regular" if numpy_shape else "scalar"), dtype, numpy_shape

    if isinstance(form, ak.forms.RegularForm):
        regular_shape: list[int] = []
        current: ak.forms.Form = form
        while isinstance(current, ak.forms.RegularForm):
            regular_shape.append(int(current.size))
            current = current.content
        structure, dtype, inner_shape = classify_field_form(current)
        if structure == "scalar":
            return "regular", dtype, (*regular_shape, *inner_shape)
        if structure == "regular":
            return "regular", dtype, (*regular_shape, *inner_shape)
        return "nested/record", dtype, ()

    if isinstance(form, (ak.forms.ListForm, ak.forms.ListOffsetForm)):
        structure, dtype, _ = classify_field_form(form.content)
        if structure == "scalar":
            return "jagged", dtype, ()
        return "nested/record", dtype, ()

    if isinstance(form, ak.forms.RecordForm):
        if len(form.contents) == 1:
            return classify_field_form(form.contents[0])
        return "nested/record", "record", ()

    if isinstance(form, ak.forms.EmptyForm):
        return "unknown", "unknown", ()
    return "unsupported", type(form).__name__.removesuffix("Form").casefold(), ()


def _fallback_field_structure(
    field_object: Any, typename: str
) -> tuple[FieldStructure, str, tuple[int, ...]]:
    """Classify unusual fields conservatively when no Awkward form is exposed."""

    lower = typename.casefold()
    if any(token in lower for token in ("string", "char*")):
        return "unsupported", "string", ()
    if getattr(field_object, "fields", None):
        return "nested/record", "record", ()
    if "vector<" in lower or typename.endswith("[]"):
        return "jagged", "unknown", ()
    fixed_sizes = tuple(int(size) for size in re.findall(r"\[(\d+)\]", typename))
    if fixed_sizes:
        return "regular", "unknown", fixed_sizes
    if is_probably_numeric_typename(typename):
        return "scalar", typename, ()
    return "unknown", "unknown", ()


def form_value_type(form: ak.forms.Form) -> str:
    """Return the complete type of a form, ignoring whether values can be missing.

    Unlike ``classify_field_form``, this keeps the nesting depth, all fixed sizes and
    the record fields, which must agree before arrays are concatenated.
    """

    if _form_is_string(form):
        return "string"
    if isinstance(form, ak.forms.NumpyForm):
        return "".join(f"{size} * " for size in form.inner_shape) + str(form.primitive)
    if isinstance(form, ak.forms.RegularForm):
        return f"{form.size} * {form_value_type(form.content)}"
    if isinstance(form, (ak.forms.ListForm, ak.forms.ListOffsetForm)):
        return f"var * {form_value_type(form.content)}"
    if isinstance(form, ak.forms.RecordForm):
        contents = [form_value_type(content) for content in form.contents]
        names = form.fields
        return "{" + ", ".join(f"{n}: {c}" for n, c in zip(names, contents, strict=True)) + "}"
    if isinstance(form, ak.forms.UnionForm):
        return "union[" + ", ".join(form_value_type(content) for content in form.contents) + "]"
    if hasattr(form, "content"):
        return form_value_type(form.content)  # option and indexed forms
    return type(form).__name__


def field_structure_metadata(
    field_object: Any, typename: str
) -> tuple[FieldStructure, str, tuple[int, ...]]:
    """Return structural category, logical dtype, and any fixed dimensions."""

    if getattr(field_object, "fields", None):
        return "nested/record", "record", ()
    form = _source_field_form(field_object)
    if form is not None:
        return classify_field_form(form)
    return _fallback_field_structure(field_object, typename)


def get_field_info(path: SourcePath, container_name: str) -> list[FieldInfo]:
    """Return display metadata for the fields in one event container.

    For several files, only the fields that are the same in all of them are returned.
    """

    if not isinstance(path, str):
        return get_file_set_schema(path, container_name).field_info
    return _cached_get_field_info(path, source_version(path), container_name)


@st.cache_data(show_spinner=False, max_entries=64)
def _cached_get_field_info(
    path: str, version: SourceVersion, container_name: str
) -> list[FieldInfo]:
    """Cached implementation; ``version`` only keys the cache (see ``io.source``)."""

    with open_uproot_source(path) as f:
        return container_field_info(f[container_name])


def container_field_info(container: Any) -> list[FieldInfo]:
    """Read the display metadata of the fields in an open event container."""

    field_names = container.keys()
    try:
        typenames = dict(container.typenames())
    except Exception:
        typenames = {}

    info: list[FieldInfo] = []
    for name in field_names:
        description = None
        structure: FieldStructure = "unknown"
        dtype = "unknown"
        fixed_shape: tuple[int, ...] = ()
        value_type = ""
        try:
            field_object = container[name]
            typename = str(typenames.get(name, getattr(field_object, "typename", "unknown")))
            interpretation = str(getattr(field_object, "interpretation", "RField"))
            description = source_field_description(field_object, name)
            structure, dtype, fixed_shape = field_structure_metadata(field_object, typename)
            form = _source_field_form(field_object)
            value_type = form_value_type(form) if form is not None else ""
        except Exception:
            typename = "unknown"
            interpretation = "unknown"
        collection, field = split_collection(name)
        info.append(
            FieldInfo(
                name,
                typename,
                interpretation,
                collection,
                field,
                description,
                structure,
                dtype,
                fixed_shape,
                value_type,
            )
        )
    return info


class FileSetError(OSError):
    """Raised when one file of a multi-file dataset cannot be used; names the file."""


@contextmanager
def _file_set_errors(label: str) -> Iterator[None]:
    """Name the file whose metadata cannot be read."""

    try:
        yield
    except Exception as exc:
        raise FileSetError(f"{code_span(label)}: {read_error_reason(exc)}") from exc


def get_container_availability(paths: tuple[str, ...]) -> tuple[EventContainerAvailability, ...]:
    """Return the event containers found in any of the files, and where they are missing."""

    return _cached_container_availability(paths, source_version(paths))


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_container_availability(
    paths: tuple[str, ...], version: SourceVersion
) -> tuple[EventContainerAvailability, ...]:
    """Cached implementation; ``version`` only keys the cache (see ``io.source``)."""

    labels = file_labels(paths)
    per_file: list[dict[str, RootObjectInfo]] = []
    for path, label in zip(paths, labels, strict=True):
        with _file_set_errors(label), open_uproot_source(path) as root_file:
            infos = event_container_infos(build_root_catalogue(root_file))
        per_file.append({info.path: info for info in infos})
    first_seen: dict[str, RootObjectInfo] = {}
    for containers in per_file:
        for name, info in containers.items():
            first_seen.setdefault(name, info)
    result = []
    for name, info in first_seen.items():
        problems = []
        for label, containers in zip(labels, per_file, strict=True):
            other = containers.get(name)
            if other is None:
                problems.append(f"missing in {code_span(label)}")
            elif other.kind != info.kind:
                kind = event_container_kind_from_info(other)
                problems.append(f"{kind} in {code_span(label)}")
        result.append(EventContainerAvailability(info, tuple(problems)))
    return tuple(result)


def get_file_set_schema(paths: tuple[str, ...], container_name: str) -> FileSetSchema:
    """Return the entries per file and the fields that all files have in common."""

    return _cached_file_set_schema(paths, source_version(paths), container_name)


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_file_set_schema(
    paths: tuple[str, ...], version: SourceVersion, container_name: str
) -> FileSetSchema:
    """Cached implementation; ``version`` only keys the cache (see ``io.source``)."""

    counts: list[int] = []
    empty_files: list[str] = []
    compared: list[str] = []
    first_info: dict[str, FieldInfo] = {}
    empty_info: list[FieldInfo] = []
    # For each field, the files that have it, grouped by its type.
    types: dict[str, dict[str, list[str]]] = {}
    for path, label in zip(paths, file_labels(paths), strict=True):
        with _file_set_errors(label), open_uproot_source(path) as root_file:
            container = root_file[container_name]
            counts.append(int(container.num_entries))
            field_info = container_field_info(container)
        if counts[-1] == 0:
            empty_files.append(label)
            empty_info = empty_info or field_info
            continue
        compared.append(label)
        for field in field_info:
            # A TTree can contain several branches of the same name.
            first_info.setdefault(field.name, field)
            types.setdefault(field.name, {}).setdefault(_field_type(field), []).append(label)
    excluded = {}
    for name, by_type in sorted(types.items()):
        reasons = []
        if len(by_type) > 1:
            reasons = [f"{kind} in {_name_files(labels)}" for kind, labels in by_type.items()]
        present = {label for labels in by_type.values() for label in labels}
        if len(present) < len(compared):
            missing = [label for label in compared if label not in present]
            reasons.append(f"missing in {_name_files(missing)}")
        if reasons:
            excluded[name] = "; ".join(reasons)
    return FileSetSchema(
        entry_counts=tuple(counts),
        field_info=[field for name, field in first_info.items() if name not in excluded]
        if compared
        else empty_info,
        excluded=excluded,
        empty_files=tuple(empty_files),
    )


def _name_files(labels: Sequence[str], limit: int = 3) -> str:
    """Name the first files and count the rest."""

    labels = list(dict.fromkeys(labels))
    rest = len(labels) - limit
    named = ", ".join(map(code_span, labels[:limit]))
    return named + (f" and {rest:,} more" if rest > 0 else "")


def _field_type(field: FieldInfo) -> str:
    """Return what must agree before a field of several files can be concatenated."""

    return field.value_type or field.typename


def file_entry_counts(paths: tuple[str, ...], container_name: str) -> Iterable[int]:
    """Return the number of entries in each file, so that reads skip unneeded files."""

    return get_file_set_schema(paths, container_name).entry_counts


def file_entry_counts_standalone(paths: tuple[str, ...], container_name: str) -> Iterable[int]:
    """Standalone-script equivalent of file_entry_counts; opens files only as needed."""

    for path in paths:
        with open_uproot_source(path) as root_file:
            yield int(root_file[container_name].num_entries)


__standalone_source_overrides__ = {
    "open_uproot_source": open_uproot_source_standalone,
    "file_entry_counts": file_entry_counts_standalone,
}


class FieldReadError(OSError):
    """Raised when a branch or field cannot be read from an event container.

    The message names the source, container, branch or field and entries, so the
    application can report a failed read concisely. The original exception is kept
    as ``__cause__`` for technical details.
    """


def _source_name(path: str) -> str:
    """Return the file name of a local source, without its server directory."""

    return path if is_remote_source(path) else Path(path).name


def _field_read_error(
    path: str,
    container_name: str,
    container: Any,
    field_name: str,
    entries: str,
    error: Exception,
) -> FieldReadError:
    item_name = "field" if isinstance(container, uproot.behaviors.RNTuple.RNTuple) else "branch"
    location = f"`{container_name}`"
    if container is not None:
        location = f"{event_container_kind(container)} {location}"
    return FieldReadError(
        f"Could not read {item_name} `{field_name}` of {location} in "
        f"{code_span(_source_name(path))} ({entries}): {read_error_reason(error)}"
    )


def _entry_range(entry_start: int, entry_stop: int | None) -> str:
    if entry_stop is None:
        return f"entries from {entry_start}"
    return f"entries {entry_start}-{entry_stop - 1}"


@contextmanager
def _dataset_position(paths: tuple[str, ...], path: str, offset: int) -> Iterator[None]:
    """Say which file a failed read concerns, and where its entries are in the dataset."""

    try:
        yield
    except FieldReadError as exc:
        label = file_labels(paths)[paths.index(path)]
        raise FieldReadError(
            f"File `{label}`, whose entry 0 is entry {offset} of the dataset: {exc}"
        ) from exc.__cause__


def _require_entries(values: ak.Array, expected: int) -> None:
    """Refuse a read of the wrong length, whose values would be paired with the wrong entries."""

    if len(values) != expected:
        raise ValueError(
            f"{len(values):,} instead of {expected:,} entries were found. The branch and "
            "its tree have different lengths, or the file changed during the read."
        )


def _read_field_of_files(
    paths: tuple[str, ...],
    container_name: str,
    field_name: str,
    entry_start: int,
    entry_stop: int | None,
) -> ak.Array:
    """Read a range of the concatenated entries, opening only the files it covers."""

    parts = []
    offset = 0
    typed_path = paths[0]
    for path, count in zip(paths, file_entry_counts(paths, container_name), strict=True):
        if count and offset == 0:
            typed_path = path  # A file without entries may lack the field.
        start = max(entry_start - offset, 0)
        stop = count if entry_stop is None else min(entry_stop - offset, count)
        if start < stop:
            with _dataset_position(paths, path, offset):
                part = read_field_uncached(path, container_name, field_name, start, stop)
                try:
                    # Otherwise the entries of all later files would silently move up.
                    _require_entries(part, stop - start)
                except ValueError as exc:
                    raise _field_read_error(
                        path, container_name, None, field_name, _entry_range(start, stop), exc
                    ) from exc
                parts.append(part)
        offset += count
        if entry_stop is not None and offset > 0 and offset >= entry_stop:
            break
    if not parts:
        # An empty range still has the type of the field.
        return read_field_uncached(typed_path, container_name, field_name, 0, 0)
    return parts[0] if len(parts) == 1 else ak.concatenate(parts)


def read_field_uncached(
    path: SourcePath,
    container_name: str,
    field_name: str,
    entry_start: int,
    entry_stop: int | None,
) -> ak.Array:
    """Read one field without framework-specific caching."""

    if not isinstance(path, str):
        return _read_field_of_files(path, container_name, field_name, entry_start, entry_stop)
    container = None
    try:
        with open_uproot_source(path) as f:
            container = f[container_name]
            arr: ak.Array = container[field_name].array(
                library="ak", entry_start=entry_start, entry_stop=entry_stop
            )
            # uproot returns fewer entries without an error if a branch ends early. A
            # single value would then be used for every event, for example as weight.
            start, stop, _ = slice(entry_start, entry_stop).indices(int(container.num_entries))
            _require_entries(arr, max(stop - start, 0))
    except Exception as exc:
        raise _field_read_error(
            path,
            container_name,
            container,
            field_name,
            _entry_range(entry_start, entry_stop),
            exc,
        ) from exc
    return arr


def read_field(
    path: SourcePath,
    container_name: str,
    field_name: str,
    entry_start: int,
    entry_stop: int | None,
) -> ak.Array:
    return _cached_read_field(
        path, source_version(path), container_name, field_name, entry_start, entry_stop
    )


@st.cache_data(show_spinner=False, max_entries=64)
def _cached_read_field(
    path: SourcePath,
    version: SourceVersion,
    container_name: str,
    field_name: str,
    entry_start: int,
    entry_stop: int | None,
) -> ak.Array:
    """Cached implementation; ``version`` only keys the cache (see ``io.source``)."""

    return read_field_uncached(path, container_name, field_name, entry_start, entry_stop)


def locate_event(paths: tuple[str, ...], container_name: str, event_index: int) -> tuple[str, int]:
    """Return the file that holds an event of the concatenated files, and its entry there."""

    offset = 0
    for path, count in zip(paths, file_entry_counts(paths, container_name), strict=True):
        if offset <= event_index < offset + count:
            return path, event_index - offset
        offset += count
    raise FieldReadError(f"Event index {event_index} is outside the {len(paths)} files.")


def read_event_range_uncached(
    path: SourcePath, container_name: str, field_name: str, event_index: int
) -> ak.Array:
    """Read one event as a one-entry array, keeping the field's type."""

    if not isinstance(path, str):
        file, entry = locate_event(path, container_name, event_index)
        with _dataset_position(path, file, event_index - entry):
            return read_event_range_uncached(file, container_name, field_name, entry)
    container = None
    try:
        with open_uproot_source(path) as f:
            container = f[container_name]
            arr = container[field_name].array(
                library="ak", entry_start=event_index, entry_stop=event_index + 1
            )
            if event_index < 0 or len(arr) != 1:
                raise IndexError(f"Event index {event_index} is outside the container")
    except Exception as exc:
        raise _field_read_error(
            path, container_name, container, field_name, f"event {event_index}", exc
        ) from exc
    return arr


def read_event_field_uncached(
    path: SourcePath, container_name: str, field_name: str, event_index: int
) -> Any:
    """Read one event field without framework-specific caching."""

    return read_event_range_uncached(path, container_name, field_name, event_index)[0]


def read_event_range(
    path: SourcePath, container_name: str, field_name: str, event_index: int
) -> ak.Array:
    # Single events have their own cache so that stepping through events does
    # not evict the full-range reads of the Plotter and ranking.
    return _cached_read_event_range(
        path, source_version(path), container_name, field_name, event_index
    )


def read_event_field(
    path: SourcePath, container_name: str, field_name: str, event_index: int
) -> Any:
    return read_event_range(path, container_name, field_name, event_index)[0]


@st.cache_data(show_spinner=False, max_entries=128)
def _cached_read_event_range(
    path: SourcePath, version: SourceVersion, container_name: str, field_name: str, event_index: int
) -> ak.Array:
    """Cached implementation; ``version`` only keys the cache (see ``io.source``)."""

    return read_event_range_uncached(path, container_name, field_name, event_index)


def is_probably_numeric_typename(typename: str) -> bool:
    lower = typename.lower()
    return any(
        token in lower for token in ["int", "float", "double", "bool", "char", "short", "long"]
    )


def numeric_fields(field_info: list[FieldInfo]) -> list[str]:
    """Prefer schema metadata; never offer known strings or record objects as numbers."""
    return [
        field.name
        for field in field_info
        if field.structure != "unsupported"
        and field.dtype != "record"
        and (
            is_probably_numeric_typename(field.dtype)
            or is_probably_numeric_typename(field.typename)
        )
    ]


def field_choices(fields: list[str], query: str = "") -> list[str]:
    if not query.strip():
        return fields
    q = query.casefold()
    return [field for field in fields if q in field.casefold()]


def choose_default(options: Sequence[str], preferred: Sequence[str]) -> int:
    """Return the index of the option that best matches the ``preferred`` names.

    An exact name wins, then the member name of a collection (``pt`` matches
    ``Muon_pt``), then a name containing the preferred one. Within each step the
    order of ``preferred`` decides. One-letter names such as ``E`` or ``x`` are part
    of almost any name, so instead of containment they only match a separate last
    letter, as in ``posX`` or ``Hit_pos_x``. Without any match, the first option is
    selected.
    """

    for item in preferred:
        if item in options:
            return list(options).index(item)
    members = [split_collection(option)[1].casefold() for option in options]
    for item in preferred:
        if item.casefold() in members:
            return members.index(item.casefold())
    for item in preferred:
        for i, option in enumerate(options):
            if len(item) == 1:
                matches = option.endswith(f"_{item.lower()}") or bool(
                    re.search(rf"[a-z0-9_]{re.escape(item.upper())}$", option)
                )
            else:
                matches = item.casefold() in option.casefold()
            if matches:
                return i
    return 0
