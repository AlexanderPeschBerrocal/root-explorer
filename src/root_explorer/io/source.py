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

import errno
import fnmatch
import glob
import hashlib
import os
import re
import stat
import threading
from dataclasses import dataclass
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


def absolute_path(path: str) -> str:
    """Return an absolute path to the same file, without ``..`` if possible.

    ``link/../x`` is the directory above the link's target. Shortening it as text to
    ``x``, as ``os.path.abspath`` does, could name another file.
    """

    shortened = os.path.abspath(path)
    if os.pardir not in Path(path).parts or not os.path.lexists(path):
        return shortened
    try:
        if os.path.samefile(path, shortened):
            return shortened
    except OSError:
        pass
    return os.path.join(os.path.realpath(os.path.dirname(path)), os.path.basename(path))


def code_span(text: str) -> str:
    """Format a path or pattern so that Markdown shows it unchanged.

    Without this, the asterisks of a pattern would be read as emphasis and disappear.
    """

    shown = text.encode("utf-8", "replace").decode().replace("\n", " ")
    fence = "`"
    while fence in shown:
        fence += "`"
    padding = " " if "`" in shown else ""
    return f"{fence}{padding}{shown}{padding}{fence}"


@dataclass(frozen=True)
class ResolvedSource:
    """The files that an input names, and what the user should know about them.

    ``duplicates`` are matches that are links to another match and are not read again.
    ``unreadable`` are paths that could not be searched, and ``invalid`` are
    files whose path is not valid text, which neither Streamlit nor scripts can handle.
    """

    path: SourcePath
    duplicates: tuple[str, ...] = ()
    unreadable: tuple[str, ...] = ()
    invalid: tuple[str, ...] = ()


def resolve_local_source(text: str) -> ResolvedSource:
    """Return the ROOT file or files that a local path, directory or pattern names.

    An existing file is always taken literally, even if its name contains wildcard
    characters. A directory stands for the ``.root`` files directly inside it, without
    hidden files. Anything else with wildcard characters is a pattern, in which ``**``
    matches any number of directories. As in a shell, a pattern ending in a slash
    matches directories only and therefore names no file. Files not ending in ``.root`` are ignored in
    directories and patterns. The order is alphabetical, with numbers sorted by value.
    """

    try:
        is_directory = stat.S_ISDIR(os.stat(text).st_mode)
        if not is_directory:
            return ResolvedSource(text)
        os.scandir(text).close()
    except (FileNotFoundError, NotADirectoryError, ValueError):
        if not glob.has_magic(text):
            raise SourceUnavailableError(f"File does not exist: {code_span(text)}") from None
        is_directory = False
    except OSError as exc:
        # A pattern can be longer than a file name may be, but not contain one.
        if isinstance(exc, PermissionError) or not glob.has_magic(text):
            reason = exc.strerror or type(exc).__name__
            raise SourceUnavailableError(f"Cannot access {code_span(text)}: {reason}.") from exc
        is_directory = False
    search = _PatternSearch()
    # Path() ignores a slash or "/." at the end, which allows directories only.
    only_directories = not is_directory and os.path.basename(text) in {"", "."}
    if is_directory:
        found = search.files_in(text)
    else:
        found = search.expand(text, only_directories=only_directories)
    # A dangling link is kept, so that it is reported instead of silently dropped.
    matches = {
        absolute_path(match)
        for match in found
        if match.casefold().endswith(".root") and not os.path.isdir(match)
    }
    invalid = {match for match in matches if not _is_valid_text(match)}
    unreadable = tuple(sorted(search.unreadable, key=_natural_key))
    left_out = tuple(sorted(invalid, key=_natural_key))
    if matches == invalid:
        where = "in directory" if is_directory else "match"
        message = f"No ROOT files (`*.root`) {where}: {code_span(text)}"
        if unreadable:
            message += f" (could not be searched: {', '.join(map(code_span, unreadable))})"
        if left_out:
            message += f" (invalid characters in the name: {', '.join(map(code_span, left_out))})"
        if not is_directory and any(map(os.path.isdir, found)):
            inside = os.path.join(os.path.dirname(text) if only_directories else text, "*.root")
            message += f". To read the files in the matching directories, use {code_span(inside)}"
        raise SourceUnavailableError(message)
    files, duplicates = _without_duplicates(sorted(matches - invalid, key=_natural_key))
    return ResolvedSource(files, duplicates, unreadable, left_out)


def _is_valid_text(path: str) -> bool:
    try:
        path.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


class _PatternSearch:
    """Expand a wildcard pattern and remember directories that cannot be searched.

    ``glob`` skips such directories silently, which would leave the dataset incomplete
    unnoticed, and it follows links to parent directories again and again. Here, ``**``
    follows links too, but enters every directory only once. As in ``glob``, wildcards
    do not match hidden names.
    """

    def __init__(self) -> None:
        self.unreadable: set[str] = set()

    def expand(self, pattern: str, *, only_directories: bool = False) -> list[str]:
        parts = Path(pattern).parts
        paths = [""]
        for index, part in enumerate(parts):
            if part == "**":
                paths = self._directories_below(paths)
                if index == len(parts) - 1 and not only_directories:
                    return [file for path in paths for file in self.files_in(path)]
            elif glob.has_magic(part):
                paths = [
                    os.path.join(path, entry.name)
                    for path in paths
                    for entry in self._entries(path)
                    if fnmatch.fnmatchcase(entry.name, part)
                    and (part.startswith(".") or not entry.name.startswith("."))
                ]
            else:
                paths = [os.path.join(path, part) for path in paths if self._has(path, part)]
        return [path for path in paths if os.path.isdir(path)] if only_directories else paths

    def files_in(self, directory: str) -> list[str]:
        """Return the entries of a directory that are neither hidden nor directories."""

        return [
            os.path.join(directory, entry.name)
            for entry in self._entries(directory)
            if not entry.name.startswith(".") and not _is_directory(entry)
        ]

    def _entries(self, directory: str) -> list[os.DirEntry[str]]:
        try:
            with os.scandir(directory or ".") as entries:
                found = list(entries)
            if not os.access(directory or ".", os.X_OK):
                raise PermissionError(errno.EACCES, "Permission denied")
        except OSError as exc:
            self._report(directory, exc)
            return []
        return found

    def _report(self, path: str, exc: OSError) -> None:
        """Remember a path that may hide files, unless it is certain that it does not."""

        # Not a directory, just removed, a link to itself, or a name that cannot exist.
        harmless = {errno.ENOTDIR, errno.ENOENT, errno.ELOOP, errno.ENAMETOOLONG}
        if exc.errno not in harmless:
            self.unreadable.add(os.path.abspath(path))

    def _has(self, directory: str, name: str) -> bool:
        try:
            os.lstat(os.path.join(directory, name))
        except ValueError:
            return False
        except OSError as exc:
            self._report(directory, exc)
            return False
        return True

    def _directories_below(self, starts: list[str]) -> list[str]:
        """Return the directories and all directories below them, each only once.

        Links are followed last, so that files are found under their own path first.
        """

        seen: set[tuple[int, int]] = set()
        found = []
        pending = list(reversed(starts))
        links: list[str] = []
        while pending or links:
            directory = pending.pop() if pending else links.pop(0)
            try:
                status = os.stat(directory or ".")
            except OSError as exc:
                self._report(directory, exc)
                continue
            identity = (status.st_dev, status.st_ino)
            if identity in seen or not stat.S_ISDIR(status.st_mode):
                continue
            seen.add(identity)
            found.append(directory)
            for entry in self._entries(directory):
                if entry.name.startswith("."):
                    continue
                path = os.path.join(directory, entry.name)
                try:
                    if entry.is_dir():
                        (links if entry.is_symlink() else pending).append(path)
                except OSError as exc:
                    self._report(path, exc)
        return found


def _is_directory(entry: os.DirEntry[str]) -> bool:
    try:
        return entry.is_dir()
    except OSError:
        return False


def _without_duplicates(paths: list[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Keep every physical file once, preferring its own name to that of a link.

    Only links below the directory shared by all paths count: how that directory itself
    was reached must not change the choice, and with it the order of the files.
    """

    common = os.path.commonpath([os.path.dirname(path) for path in paths])
    real_common = os.path.realpath(common)

    def is_own_name(path: str) -> bool:
        own_name = os.path.normpath(os.path.join(real_common, os.path.relpath(path, common)))
        return os.path.realpath(path) == own_name

    chosen: dict[object, str] = {}
    for path in paths:
        try:
            status = os.stat(path)
            identity: object = (status.st_dev, status.st_ino)
        except OSError:
            identity = path
        if identity not in chosen or (is_own_name(path) and not is_own_name(chosen[identity])):
            chosen[identity] = path
    kept = set(chosen.values())
    return (
        tuple(path for path in paths if path in kept),
        tuple(path for path in paths if path not in kept),
    )


def file_labels(paths: tuple[str, ...]) -> tuple[str, ...]:
    """Return short names that tell the files apart.

    These are the file names, or, if some of them are equal, the paths below the
    directory that all files share.
    """

    names = tuple(os.path.basename(path) for path in paths)
    if len(set(names)) == len(names):
        return names
    common = os.path.commonpath(paths)
    return tuple(os.path.relpath(path, common) for path in paths)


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
        raise SourceUnavailableError(
            f"Source is not available: {code_span(path)} ({reason})."
        ) from exc
    return ("local", str(Path(path).resolve()), status.st_mtime_ns, status.st_size)


def reload_source(path: str) -> None:
    """Give a remote source a new identity so that its cached data is read again."""

    with _reload_lock:
        _reload_tokens[path] = _reload_tokens.get(path, 0) + 1
