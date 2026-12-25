"""Versioned identities for ROOT and GDML sources used in cache keys.

Streamlit caches are keyed by function arguments. A file replaced at the same
path keeps its path, so caches keyed only by path would return data derived from
the previous file. Cached readers therefore receive a :func:`source_version` that
changes whenever the source changes.

Local files are identified by their resolved path, nanosecond modification time
and size. This is cheap enough to compute on every Streamlit rerun; content
hashes of large ROOT files are deliberately avoided. Filesystems with coarse
timestamp resolution can, in rare cases, keep the same identity for a file that
is rewritten within one timestamp tick with an identical size.

Remote sources (``root://``, ``http://``, ``https://``) cannot be checked with
``stat``. Their identity only changes when :func:`reload_source` is called, for
example from an explicit *Reload source* action, so remote data stays cached
until it is reloaded.

Several local files can be read as one logical dataset (#45). Such a source is an
ordered tuple of paths, see :func:`resolve_local_source`; a single file stays a string.
"""

from __future__ import annotations

import glob
import hashlib
import os
import re
import threading
from pathlib import Path

REMOTE_PREFIXES = ("root://", "http://", "https://")

SourceVersion = tuple[str, str, int, int]

# One ROOT file, or the ordered files of a logical multi-file dataset.
SourcePath = str | tuple[str, ...]

_reload_tokens: dict[str, int] = {}
_reload_lock = threading.Lock()


class SourceUnavailableError(OSError):
    """Raised when a local source no longer exists or cannot be inspected."""


def is_remote_source(path: str) -> bool:
    """Return whether ``path`` refers to a remote ROOT source."""

    return path.startswith(REMOTE_PREFIXES)


def source_files(path: SourcePath) -> tuple[str, ...]:
    """Return the files of a source in reading order."""

    return (path,) if isinstance(path, str) else path


def _natural_key(path: str) -> tuple[list[tuple[int, str]], str]:
    """Sort ``file_2`` before ``file_10``; the path itself makes the order unique."""

    parts = re.split(r"(\d+)", path)
    return [(int(part), "") if part.isdecimal() else (-1, part) for part in parts], path


def resolve_local_source(text: str) -> SourcePath:
    """Return the ROOT file or files that a local path, directory or pattern names.

    An existing file is always taken literally, even if its name contains wildcard
    characters. A directory stands for the ``.root`` files directly inside it, without
    hidden files. Anything else with wildcard characters is a pattern, in which ``**``
    matches any number of directories. Files not ending in ``.root`` are ignored in
    directories and patterns. The order is alphabetical, with numbers sorted by value.
    """

    if os.path.isfile(text):
        return text
    if os.path.isdir(text):
        pattern = os.path.join(glob.escape(text), "*")
        empty = f"No ROOT files (*.root) in directory: {text}"
    elif glob.has_magic(text):
        pattern = text
        empty = f"No ROOT files (*.root) match: {text}"
    elif os.path.lexists(text) or os.path.exists(text):
        return text
    else:
        raise SourceUnavailableError(f"File does not exist: {text}")
    # A dangling link is kept, so that it is reported instead of silently dropped.
    matches = {
        os.path.abspath(match)
        for match in glob.glob(pattern, recursive=True)
        if match.casefold().endswith(".root") and not os.path.isdir(match)
    }
    if not matches:
        raise SourceUnavailableError(empty)
    return tuple(sorted(matches, key=_natural_key))


def source_version(path: SourcePath) -> SourceVersion:
    """Return a cheap, hashable identity that changes when the source changes.

    A local source that cannot be inspected raises :class:`SourceUnavailableError`
    rather than returning a placeholder identity, which could otherwise be shared
    by unrelated missing files and return stale cached data. The identity of several
    files changes when any of them, their number or their order changes.
    """

    if not isinstance(path, str):
        versions = [source_version(file) for file in path]
        digest = hashlib.sha256(repr(versions).encode("utf-8", "surrogateescape")).hexdigest()
        return ("files", digest, len(versions), sum(version[3] for version in versions))
    if is_remote_source(path):
        return ("remote", path, _reload_tokens.get(path, 0), 0)
    try:
        status = os.stat(path)
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise SourceUnavailableError(f"Source is not available: {path} ({reason}).") from exc
    return ("local", str(Path(path).resolve()), status.st_mtime_ns, status.st_size)


def reload_source(path: str) -> None:
    """Give a remote source a new identity so that its cached data is read again."""

    with _reload_lock:
        _reload_tokens[path] = _reload_tokens.get(path, 0) + 1
