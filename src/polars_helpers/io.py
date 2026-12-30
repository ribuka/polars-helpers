"""Read and write CSV files with polars."""

from __future__ import annotations

import contextlib
import os
import shutil
import uuid
from pathlib import Path
from typing import Any

import polars as pl

from .cleaning import drop_nested_type_columns
from .utils.csv_header import detect_csv_skip_lines

# Polars names UTF-8 differently from Python; other names are Python codecs.
_POLARS_UTF8_ENCODINGS = frozenset({"utf8", "utf8-lossy"})


def _with_skip_lines(source: str | Path, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Add the detected ``skip_lines`` to the keyword arguments of a CSV reader.

    Parameters
    ----------
    source : str | Path
        Path of the CSV file.
    kwargs : dict[str, Any]
        Keyword arguments for ``pl.read_csv`` or ``pl.scan_csv``. Their
        ``separator``, ``quote_char``, and ``encoding`` are used for the
        detection.

    Returns
    -------
    dict[str, Any]
        ``kwargs`` unchanged when ``skip_lines`` or ``skip_rows`` is given
        or ``has_header`` is False, otherwise a copy with ``skip_lines``
        set to the result of ``detect_csv_skip_lines``.
    """
    if (
        "skip_lines" in kwargs
        or "skip_rows" in kwargs
        or kwargs.get("has_header", True) is False
    ):
        return kwargs
    encoding = kwargs.get("encoding", "utf8")
    skip_lines = detect_csv_skip_lines(
        source,
        separator=kwargs.get("separator", ","),
        quote_char=kwargs.get("quote_char", '"'),
        encoding="utf-8-sig" if encoding in _POLARS_UTF8_ENCODINGS else encoding,
    )
    return {**kwargs, "skip_lines": skip_lines}


def read_csv(source: str | Path, **kwargs: Any) -> pl.DataFrame:  # noqa: ANN401
    """Read a CSV, skipping the metadata lines above its header.

    Behaves as ``pl.read_csv`` except that ``skip_lines`` is detected with
    ``polars_helpers.utils.detect_csv_skip_lines``.

    Parameters
    ----------
    source : str | Path
        Path of the CSV file.
    **kwargs : Any
        Passed to ``pl.read_csv`` as they are. ``separator``,
        ``quote_char``, and ``encoding`` are also used for the detection. When
        ``skip_lines`` or ``skip_rows`` is given, or ``has_header`` is
        False, nothing is detected.

    Returns
    -------
    pl.DataFrame
        The table.

    Raises
    ------
    ValueError
        If the header cannot be detected with confidence.
    """
    return pl.read_csv(source, **_with_skip_lines(source, kwargs))


def scan_csv(source: str | Path, **kwargs: Any) -> pl.LazyFrame:  # noqa: ANN401
    """Scan a CSV lazily, skipping the metadata lines above its header.

    Behaves as ``pl.scan_csv`` except that ``skip_lines`` is detected with
    ``polars_helpers.utils.detect_csv_skip_lines``, which reads only the
    first lines of the file.

    Parameters
    ----------
    source : str | Path
        Path of the CSV file.
    **kwargs : Any
        Passed to ``pl.scan_csv`` as they are. ``separator``,
        ``quote_char``, and ``encoding`` are also used for the detection. When
        ``skip_lines`` or ``skip_rows`` is given, or ``has_header`` is
        False, nothing is detected.

    Returns
    -------
    pl.LazyFrame
        The table, not yet collected.

    Raises
    ------
    ValueError
        If the header cannot be detected with confidence.
    """
    return pl.scan_csv(source, **_with_skip_lines(source, kwargs))


def _copy_access(source: Path, target: Path) -> None:
    """Give a file the owner, group, and permissions of another file.

    Parameters
    ----------
    source : Path
        File to copy from.
    target : Path
        File to change. Its owner or group stays when the OS does not let
        this process change it.
    """
    if hasattr(os, "chown"):
        stat = source.stat()
        # Separately: a user who may not give a file away may still set its
        # group to another group of theirs.
        for uid, gid in ((-1, stat.st_gid), (stat.st_uid, -1)):
            with contextlib.suppress(OSError):
                os.chown(target, uid, gid)
    shutil.copymode(source, target)


def _sink_csv_atomically(lf: pl.LazyFrame, file_path: str | Path) -> None:
    """Write a ``LazyFrame`` to CSV, replacing the destination only when done.

    The rows go to a temporary file in the folder of the destination, so
    ``lf`` may read the destination itself, and a failure leaves an existing
    file as it was.

    Parameters
    ----------
    lf : pl.LazyFrame
        Frame to write. It is not materialized.
    file_path : str | Path
        Destination CSV path. ``~`` is expanded, as ``write_csv`` does, and
        a symbolic link is kept while the file it points to is replaced. A
        pipe or a device is written to directly.
    """
    path = Path(os.path.expanduser(file_path))
    if path.exists() and not path.is_file():
        # A pipe or a device holds nothing to keep, and must not be replaced
        # with a regular file. A directory raises what polars raises.
        lf.sink_csv(path)
        return
    target = path.resolve()
    exists = target.exists()
    if exists:
        # os.replace needs no write permission on the file it replaces, so a
        # read-only destination has to be refused here.
        with target.open("ab"):
            pass
    # Only the suffix of the name is kept: polars checks it, and the whole name
    # could make the temporary one too long for the file system.
    tmp = target.with_name(f".{uuid.uuid4().hex}{target.suffix}")
    try:
        # Creates the file, and raises what polars raises for the name (such
        # as ".csv.gz"), which it does not check for an open file.
        pl.DataFrame().write_csv(tmp)
        if exists:
            _copy_access(target, tmp)
        # Given a path, a failed sink_csv may create the file after it has
        # raised, and so after the file is deleted below.
        with tmp.open("wb") as file:
            lf.sink_csv(file)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def safe_write_csv(
    df: pl.DataFrame | pl.LazyFrame, file_path: str | Path, verbose: bool = False
) -> None:
    """Write a frame to CSV after dropping columns CSV cannot represent.

    Parameters
    ----------
    df : pl.DataFrame | pl.LazyFrame
        Frame to write. Nested-typed (List, Array, Struct) columns are
        dropped first. A ``LazyFrame`` is written without materializing it,
        through a temporary file next to the destination that replaces the
        destination when it is complete.
    file_path : str | Path
        Destination CSV path.
    verbose : bool, default False
        Whether to print the names of the dropped columns and the
        destination path, which is intended for interactive notebook use.
    """
    if isinstance(df, pl.LazyFrame):
        _sink_csv_atomically(drop_nested_type_columns(df, verbose), file_path)
    else:
        drop_nested_type_columns(df, verbose).write_csv(file_path)
    if verbose:
        print(f"Written csv to {file_path}")
