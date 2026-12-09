"""Flag the rows of a large polars LazyFrame whose values repeat, on disk."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import polars as pl

from . import _disk
from .merge_on_disk import (
    _BUCKET,
    _ROW_GROUP_ROWS,
    _bucket_expr,
    _partition,
    _rows_per_pass,
    _temporary_names,
)

# Base name of the temporary row number; ``_temporary_names`` adds a suffix
# when it is taken by a column of the frame or by the flag.
_ROW = "__polars_helpers_row"


def _resolve_subset(frame: pl.LazyFrame, subset: str | list[str] | None) -> list[str]:
    """Check ``subset`` and list the columns it names.

    Parameters
    ----------
    frame : pl.LazyFrame
        Frame to flag.
    subset : str | list[str] | None
        One column, a list of columns, or ``None`` for every column.

    Returns
    -------
    list[str]
        Columns that decide whether rows are duplicated, in the given order.

    Raises
    ------
    TypeError
        If ``subset`` is not a ``str``, a list of ``str``, or ``None``.
    ValueError
        If ``subset`` names no column or names a column more than once.
    polars.exceptions.ColumnNotFoundError
        If ``subset`` names a column that ``frame`` does not have.
    """
    if subset is None:
        columns = list(frame.collect_schema().names())
    elif isinstance(subset, str):
        columns = [subset]
    elif isinstance(subset, list) and all(isinstance(c, str) for c in subset):
        columns = list(subset)
    else:
        raise TypeError("subset must be a str, a list of str, or None")
    if not columns:
        raise ValueError("subset must name at least one column")
    seen: set[str] = set()
    duplicated: list[str] = []
    for column in columns:
        if column in seen and column not in duplicated:
            duplicated.append(column)
        seen.add(column)
    if duplicated:
        raise ValueError(f"subset has duplicated names: {duplicated!r}")
    frame.select(columns).collect_schema()
    return columns


def _check_name(name: object, columns: list[str]) -> None:
    """Check the name of the flag column.

    Parameters
    ----------
    name : object
        Name of the flag column to add.
    columns : list[str]
        Columns of the frame.

    Raises
    ------
    TypeError
        If ``name`` is not a ``str``.
    ValueError
        If ``name`` is an empty string or a column of the frame.
    """
    if not isinstance(name, str):
        raise TypeError("name must be a non-empty str")
    if not name:
        raise ValueError("name must be a non-empty str")
    if name in columns:
        raise ValueError(f"name {name!r} is already a column")


def flag_duplicates_on_disk(  # noqa: C901, PLR0915
    frame: pl.LazyFrame,
    subset: str | list[str] | None = None,
    name: str = "_duplicated",
    verbose: bool = False,
    *,
    directory: str | Path | None = None,
    delete_on_exit: bool | None = None,
    buckets: int = 16,
) -> pl.LazyFrame:
    """Flag the rows whose ``subset`` values repeat, with little memory, on disk.

    The result is every column of ``frame``, in the same order and with the
    same types, followed by the Boolean column ``name``, with the rows in the
    order of ``frame``. ``name`` is ``True`` for a row whose values of
    ``subset`` are those of another row (every row of such a group,
    including its first one) and ``False`` for a row whose values are
    unique. The result equals collecting
    ``frame.with_columns(pl.struct(subset).is_duplicated().alias(name))``;
    it is computed with its intermediate data on disk, written to Parquet
    files, and returned as a ``pl.LazyFrame`` that reads them.

    As with ``is_duplicated``, null is a value: rows whose ``subset``
    values are equal, with null in the same columns, are duplicated. NaN
    equals NaN, and ``0.0`` equals ``-0.0``.

    Only ``pl.LazyFrame`` is accepted, and a ``pl.LazyFrame`` is always
    returned, as with ``merge_on_disk``. Pass ``df.lazy()`` for a
    ``pl.DataFrame``.

    The work is done in the call:

    1. ``frame`` is copied to Parquet with the streaming engine.
    2. Only the ``subset`` columns of the copy are numbered and split on
       disk into ``buckets`` buckets by their hash, about 1 GiB at a time,
       as ``merge_on_disk`` splits its sides. Equal values are in one
       bucket.
    3. Each bucket is flagged with ``is_duplicated`` in memory and its flags
       are written sorted by row number.
    4. The rows of the copy are read a range of row numbers at a time, about
       1 GiB as ``estimated_size()`` measures it, given the flags of that
       range, and written to the result.

    The other columns are never split into buckets; they are only read from
    the copy. The result files are written before the call returns, and the
    working files are deleted. A ``select`` or ``filter`` on the returned
    frame applies when the result files are read; it does not reduce the
    work. The number of duplicated rows is
    ``out.select(pl.col(name).sum())``.

    Parameters
    ----------
    frame : pl.LazyFrame
        Frame to flag.
    subset : str | list[str] | None, default None
        Column, or columns, whose values decide whether rows are duplicated.
        If ``None``, every column.
    name : str, default "_duplicated"
        Name of the Boolean column to add. It must not be a column of
        ``frame``.
    verbose : bool, default False
        Whether to print, once the result is written, one line
        ``rows: <rows>, duplicated rows: <rows flagged True>, duplicated
        groups: <value groups of two or more rows>``.
    directory : str | Path | None, default None
        Directory to write the result in; it is created with its parents if
        missing. A relative path is taken from the current working directory
        at the call; ``~`` and environment variables are not expanded. Files
        already in it are neither read, overwritten, nor deleted: each call
        writes ``duplicates-<id>-00000.parquet``,
        ``duplicates-<id>-00001.parquet``, ... with an ``<id>`` of its own,
        and works in ``duplicates-<id>-work/``, which is deleted before
        returning. If ``None``, the same names are written directly in the
        user cache directory of the OS, the default directory of
        ``merge_on_disk`` and ``scan_parquet_relaxed``: ``%LOCALAPPDATA%``
        (or ``~/AppData/Local``) ``/polars-helpers/cache`` on Windows,
        ``~/Library/Caches/polars-helpers`` on macOS, and ``$XDG_CACHE_HOME``
        (or ``~/.cache``) ``/polars-helpers`` elsewhere. The temporary
        directory of the OS is never used; if the directory cannot be
        written, the error is raised and no other directory is tried.
    delete_on_exit : bool | None, default None
        Whether to delete the result files of this call when the process
        exits normally (``atexit``). ``None`` deletes them when
        ``directory`` is ``None`` and keeps them when it is given. Once the
        result is written, the files to delete are registered in a session
        of the process, kept as ``.polars-helpers-session-<id>.lock`` and
        ``.json`` directly in the directory and deleted with them; with a
        given ``directory``, the directories this call created are deleted
        too, the innermost first, once they are empty. The default
        directory and directories that existed before the call are kept.
        Files that cannot be deleted, for example because they are open,
        are skipped. If the process is killed, a later call of
        ``flag_duplicates_on_disk``, ``merge_on_disk``, or
        ``scan_parquet_relaxed`` on the same directory deletes the
        registered files and the session files. With ``False``, only the
        result files are written, and nothing deletes them.
    buckets : int, default 16
        Number of buckets to split the ``subset`` columns into by their
        hash. ``buckets=1`` takes the same steps on disk with one bucket.

    Returns
    -------
    pl.LazyFrame
        Frame that reads the result files. If ``frame`` has no rows, one
        result file with no rows and the schema of the result is written.

    Raises
    ------
    TypeError
        If ``frame`` is not a ``pl.LazyFrame``, if ``subset`` is not a
        ``str``, a list of ``str``, or ``None``, if ``name`` is not a
        ``str``, or if ``directory`` is not a ``str``, ``Path``, or ``None``.
    ValueError
        If ``subset`` names no column (an empty list, or ``None`` with a
        frame without columns), if ``subset`` names a column more than once,
        if ``name`` is an empty string or a column of ``frame``, if
        ``buckets`` is not a positive integer, or if ``directory`` is an
        empty string.
    polars.exceptions.ColumnNotFoundError
        If ``subset`` names a column that ``frame`` does not have.
    NotADirectoryError
        If ``directory`` is an existing file.
    OSError
        If the directory cannot be created or written.

    Notes
    -----
    Types of ``subset`` for which ``is_duplicated`` or ``hash`` cannot be
    computed raise the exception polars raises for the empty frame. Every
    check is done before anything is written. If the call fails midway, the
    files and directories it wrote are deleted before the exception is
    raised, and no session is created.

    Disk: at its peak, the call holds a copy of ``frame``, a copy of the
    ``subset`` columns and its split into buckets, the flags, and the result
    (about the size of ``frame``), as Parquet: a little more than twice
    ``frame``.

    Memory: the rows are read back about 1 GiB at a time, as
    ``estimated_size()`` measures it; the size of a row is measured on the
    first 10,000 rows, so data whose later rows are much larger, such as
    longer strings, can go beyond it. The ``subset`` columns of one bucket
    are held in memory at once, so values shared by very many rows (for
    example, every row with the same values) put them all in one bucket,
    and the peak then grows with the number of rows.

    ``frame`` can have at most ``2**32 - 1`` rows, because the rows are
    numbered with ``pl.get_index_type()``, which is ``UInt32`` in the
    default polars runtime. A larger frame fails inside polars, sometimes
    with a panic that is not a subclass of ``Exception``. With polars
    installed as ``polars[rt64]``, the row numbers are ``UInt64`` and the
    limit does not apply.

    Each call, whatever ``delete_on_exit`` is, also deletes, directly in
    the directory it uses, the files that ended processes registered there
    and left, for example because they were killed, with their session
    files. Files of living processes, unregistered files, directories, and
    other directories are left alone.
    """
    if not isinstance(frame, pl.LazyFrame):
        raise TypeError(f"frame must be polars.LazyFrame, got {type(frame)}")
    keys = _resolve_subset(frame, subset)
    schema = frame.collect_schema()
    columns = list(schema.names())
    _check_name(name, columns)
    if isinstance(buckets, bool) or not isinstance(buckets, int) or buckets < 1:
        raise ValueError(f"buckets must be a positive integer, got {buckets!r}")

    row, bucket_name = _temporary_names({*columns, name}, [_ROW, _BUCKET])
    dtypes = [schema[key] for key in keys]
    bucket = _bucket_expr(keys, dtypes, buckets, bucket_name)
    duplicated = pl.struct(keys).is_duplicated()
    empty = frame.clear().with_columns(duplicated.alias(name)).collect()
    frame.clear().select(bucket).collect()

    path = _disk.resolve_root(directory)
    created = _disk.make_directory(path)
    _disk.collect_stale_sessions(path)
    call_id = uuid.uuid4().hex
    work = path / f"duplicates-{call_id}-work"
    results: list[Path] = []
    duplicated_rows = duplicated_groups = 0

    def result_file() -> Path:
        file = path / f"duplicates-{call_id}-{len(results):05d}.parquet"
        results.append(file)
        return file

    try:
        work.mkdir(parents=True)
        source = work / "source.parquet"
        frame.sink_parquet(source, engine="streaming")
        total: int = pl.scan_parquet(source).select(pl.len()).collect().item()

        if total:
            files = _partition(pl.scan_parquet(source).select(keys), row, bucket, work / "keys")
            flags_dir = work / "flags"
            flags_dir.mkdir()
            flag_files: list[Path] = []
            for number in sorted(files):
                part = pl.scan_parquet(files[number])
                flags = part.select(row, duplicated.alias(name)).collect().sort(row)
                duplicated_rows += int(flags.get_column(name).sum())
                if verbose:
                    duplicated_groups += (
                        part.select((duplicated & pl.struct(keys).is_first_distinct()).sum())
                        .collect()
                        .item()
                    )
                file = flags_dir / f"{number:05d}.parquet"
                flags.write_parquet(file, row_group_size=_ROW_GROUP_ROWS)
                flag_files.append(file)
                del flags

            rows = _rows_per_pass(pl.scan_parquet(source))
            all_flags = pl.scan_parquet(flag_files)
            for offset in range(0, total, rows):
                end = min(offset + rows, total)
                # Sorting the collected range uses less memory than sorting
                # in the query; the range is freed before the next one.
                flags = (
                    all_flags.filter(pl.col(row).is_between(offset, end - 1)).collect().sort(row)
                )
                part = pl.scan_parquet(source).slice(offset, end - offset).collect()
                part.with_columns(flags.get_column(name)).write_parquet(result_file())
                del flags, part

        shutil.rmtree(work)

        if not results:
            empty.write_parquet(result_file())

        # Registered only once every result file is written, so that a call
        # that fails, even while registering, leaves no session files.
        if delete_on_exit is None:
            delete_on_exit = directory is None
        if delete_on_exit:
            _disk.register_on_exit(path, results, created if directory is not None else ())
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        _disk.delete_paths(results, created)
        raise

    if verbose:
        print(
            f"rows: {total}, duplicated rows: {duplicated_rows}, "
            f"duplicated groups: {duplicated_groups}"
        )
    return pl.scan_parquet(results)
