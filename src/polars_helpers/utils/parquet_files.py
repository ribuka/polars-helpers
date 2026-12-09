"""List the Parquet files of a file, a folder, or a sequence of files."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

from .natural_keys import natural_keys


def _same_path_key(path: Path) -> str:
    """Normalize a path to find paths that reach the same file or folder.

    Parameters
    ----------
    path : Path
        Path, resolved or not.

    Returns
    -------
    str
        The resolved path in normal case, so that paths differing only in
        case are the same on Windows.
    """
    return os.path.normcase(str(path.resolve()))


def _dedupe(paths: list[Path]) -> list[Path]:
    """Drop paths that reach the same file or folder as an earlier one.

    Parameters
    ----------
    paths : list[Path]
        Paths, in order.

    Returns
    -------
    list[Path]
        The first path of each file or folder, in their order.
    """
    seen: set[str] = set()
    out: list[Path] = []
    for path in paths:
        key = _same_path_key(path)
        if key not in seen:
            seen.add(key)
            out.append(path)
    return out


def _list_folder(folder: Path, recursive: bool, follow_links: bool, ancestors: frozenset[str]) -> list[Path]:
    """List the Parquet files in a folder.

    Parameters
    ----------
    folder : Path
        Folder, not resolved.
    recursive : bool
        Whether to look in subfolders too.
    follow_links : bool
        Whether to look in symbolic links and junctions to folders too.
    ancestors : frozenset[str]
        ``_same_path_key`` of ``folder`` and of the folders above it up to
        the folder given by the caller; a subfolder reaching one of them is
        skipped, so that a link to an ancestor does not loop.

    Returns
    -------
    list[Path]
        Files whose extension is ``.parquet`` in any case, below ``folder``
        by the paths they were found through. Files and folders whose name
        starts with ``.`` or ``_`` are skipped.
    """
    out: list[Path] = []
    with os.scandir(folder) as entries:
        children = list(entries)
    for entry in children:
        if entry.name.startswith((".", "_")):
            continue
        if entry.is_dir():
            if not recursive or (not follow_links and (entry.is_symlink() or entry.is_junction())):
                continue
            subfolder = Path(entry.path)
            key = _same_path_key(subfolder)
            if key not in ancestors:
                out.extend(_list_folder(subfolder, recursive, follow_links, ancestors | {key}))
        elif entry.is_file() and entry.name.lower().endswith(".parquet"):
            out.append(Path(entry.path))
    return out


def _sort_key(path: Path, base: Path | None) -> tuple[list[list[int | str]], str]:
    """Build the key that puts the files in natural order.

    Parameters
    ----------
    path : Path
        Absolute file.
    base : Path | None
        Absolute path the files are compared from, or ``None`` to compare
        absolute paths.

    Returns
    -------
    tuple[list[list[int | str]], str]
        The natural key of each component of the relative path, compared
        without case, then the path itself to break ties.
    """
    relative = Path(os.path.relpath(path, base)) if base is not None else path
    return [natural_keys(part.casefold()) for part in relative.parts], path.as_posix()


def _check_paths(paths: str | Path | Sequence[str | Path]) -> list[Path]:
    """Check the ``paths`` argument and make its paths absolute.

    Parameters
    ----------
    paths : str | Path | Sequence[str | Path]
        Paths given by the caller.

    Returns
    -------
    list[Path]
        The paths made absolute without resolving them, without those that
        reach the same file or folder as an earlier one.

    Raises
    ------
    TypeError
        If ``paths`` or an item of it is not a ``str`` or ``Path``.
    ValueError
        If ``paths`` is empty or holds an empty string.
    FileNotFoundError
        If a path does not exist.
    """
    if isinstance(paths, (str, Path)):
        items: list[object] = [paths]
    elif isinstance(paths, Sequence) and not isinstance(paths, (bytes, bytearray)):
        items = list(paths)
    else:
        raise TypeError(f"paths must be a str, Path, or a sequence of them, got {type(paths)}")
    if not items:
        raise ValueError("paths must not be empty")
    out: list[Path] = []
    for item in items:
        if not isinstance(item, (str, Path)):
            raise TypeError(f"paths must hold only str or Path, got {type(item)}")
        if isinstance(item, str) and not item:
            raise ValueError("paths must not hold an empty string")
        path = Path(item).absolute()
        if not path.exists():
            raise FileNotFoundError(f"No such file or directory: {item}")
        out.append(path)
    return _dedupe(out)


def list_parquet_files(
    paths: str | Path | Sequence[str | Path],
    *,
    recursive: bool = False,
    follow_links: bool = True,
) -> list[Path]:
    """List the Parquet files of a file, a folder, or a sequence of files.

    Paths are made absolute but not resolved: a file found through a
    symbolic link or a junction keeps the path through it.

    Parameters
    ----------
    paths : str | Path | Sequence[str | Path]
        A file, a folder, or a sequence of files. A file is listed whatever
        its extension. In a folder, the files whose extension is
        ``.parquet`` in any case are listed, except those whose name, or the
        name of a folder on the way, starts with ``.`` or ``_``. A folder
        must be the only path.
    recursive : bool, default False
        Whether to look in the subfolders of a folder too. It does not
        affect files.
    follow_links : bool, default True
        Whether, with ``recursive=True``, to look in symbolic links and
        junctions to folders too. A link to the given folder or to a folder
        on the way to it is skipped.

    Returns
    -------
    list[Path]
        The files in natural order of their paths relative to the folder, or
        to the common parent of the files, compared component by component
        without case (``data_2`` before ``data_10``), then by the whole
        path. A file reached by several paths, or given several times, is
        listed once, by its first path. A folder without Parquet files gives
        ``[]``.

    Raises
    ------
    TypeError
        If ``paths`` or an item of it is not a ``str`` or ``Path``, or
        ``recursive`` or ``follow_links`` is not a ``bool``.
    ValueError
        If ``paths`` is empty or holds an empty string, or mixes a folder
        with other paths.
    FileNotFoundError
        If a path does not exist.
    """
    if not isinstance(recursive, bool):
        raise TypeError(f"recursive must be a bool, got {type(recursive)}")
    if not isinstance(follow_links, bool):
        raise TypeError(f"follow_links must be a bool, got {type(follow_links)}")
    given = _check_paths(paths)
    if len(given) == 1 and given[0].is_dir():
        base: Path | None = given[0]
        files = _list_folder(given[0], recursive, follow_links, frozenset({_same_path_key(given[0])}))
    else:
        folders = [str(p) for p in given if p.is_dir()]
        if folders:
            raise ValueError(f"a folder must be the only path, got folders {folders} among {len(given)} paths")
        files = given
        try:
            base = Path(os.path.commonpath([f.parent for f in files]))
        except ValueError:
            base = None
    return _dedupe(sorted(files, key=lambda f: _sort_key(f, base)))
