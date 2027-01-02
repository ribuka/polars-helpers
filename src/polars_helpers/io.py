"""Read and write CSV files with polars."""

from __future__ import annotations

import os
import shutil
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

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


def _is_pipe_or_device(path: str) -> bool:
    """Tell whether something other than a regular file or a folder is at a path.

    Parameters
    ----------
    path : str
        Path to check. It may not exist, or be a URL.

    Returns
    -------
    bool
        True for a named pipe or a device.
    """
    return os.path.exists(path) and not os.path.isfile(path) and not os.path.isdir(path)


def _write_via_temporary_file(write: Callable[[IO[bytes]], None], path: Path) -> None:
    """Write a CSV to a temporary file, then move it over ``path``.

    ``write`` can therefore read ``path`` itself, and an existing file stays as
    it was when the writing fails.

    Parameters
    ----------
    write : Callable[[IO[bytes]], None]
        Writes the CSV to the opened file it is given.
    path : Path
        Destination CSV path, which is a regular file or does not exist. When
        it is a symbolic link, the file it points to is replaced.
    """
    target = path.resolve()
    exists = target.exists()
    if exists:
        # Raises for a read-only file, which os.replace would replace.
        target.open("ab").close()

    # Of the name, only the suffix is kept: polars checks it, and the whole
    # name could make this one longer than the file system allows.
    temporary = target.with_name(f".{uuid.uuid4().hex}{target.suffix}")
    try:
        # Creates the file, and raises what polars raises for a name such as
        # "out.csv.gz", which it does not check when it is given an open file.
        pl.DataFrame().write_csv(temporary)
        if exists:
            shutil.copymode(target, temporary)
        # Opened here because polars, given a path, can create the file again
        # after sink_csv has raised, and so after the file is deleted below.
        with temporary.open("wb") as file:
            write(file)
        os.replace(temporary, target)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except KeyboardInterrupt:
            # After one Ctrl-C, sink_csv raises KeyboardInterrupt by itself,
            # and Python raises another one for the same signal here.
            temporary.unlink(missing_ok=True)
            raise


def safe_write_csv(
    df: pl.DataFrame | pl.LazyFrame, file_path: str | Path, verbose: bool = False
) -> None:
    """Write a frame to CSV after dropping columns CSV cannot represent.

    Parameters
    ----------
    df : pl.DataFrame | pl.LazyFrame
        Frame to write. Nested-typed (List, Array, Struct) columns are
        dropped first. A ``LazyFrame`` is not materialized: it is written to
        a temporary file in the folder of the destination, which replaces the
        destination when it is complete.
    file_path : str | Path
        Destination CSV path.
    verbose : bool, default False
        Whether to print the names of the dropped columns and the
        destination path, which is intended for interactive notebook use.
    """
    if isinstance(df, pl.LazyFrame):
        write = drop_nested_type_columns(df, verbose).sink_csv
    else:
        write = drop_nested_type_columns(df, verbose).write_csv
    path = os.path.expanduser(file_path)  # As write_csv does.
    if _is_pipe_or_device(path):
        # Given a path, polars opens it, closes it, and opens it again. The
        # reader of a pipe can take the first close for the end of the data
        # and leave, and then polars waits forever or gets a broken pipe.
        with open(path, "wb") as file:
            write(file)
    elif isinstance(df, pl.LazyFrame):
        _write_via_temporary_file(write, Path(path))
    else:
        write(file_path)
    if verbose:
        print(f"Written csv to {file_path}")
