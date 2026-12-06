"""Tests for ``flag_duplicates_on_disk``."""

from __future__ import annotations

import datetime as dt
import importlib
import os
import random
import re
import subprocess
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Any

import polars as pl
import pytest

import polars_helpers as plh
from polars_helpers import _disk

module = importlib.import_module("polars_helpers.flag_duplicates_on_disk")
merge_on_disk_module = importlib.import_module("polars_helpers.merge_on_disk")

# Name of a result file of ``flag_duplicates_on_disk``.
_RESULT = re.compile(r"duplicates-[0-9a-f]{32}-\d{5}\.parquet")


@pytest.fixture(autouse=True)
def small_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Write the result 7 rows at a time and split the keys 64 rows at a time.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture used to replace ``_rows_per_pass`` and ``_slice_rows``.
    """
    monkeypatch.setattr(module, "_rows_per_pass", lambda frame: 7)
    monkeypatch.setattr(merge_on_disk_module, "_slice_rows", lambda frame: 64)


def _expected(frame: pl.LazyFrame, subset: str | list[str] | None, name: str = "_duplicated") -> pl.DataFrame:
    """Flag the duplicated rows in memory.

    Parameters
    ----------
    frame : pl.LazyFrame
        Frame to flag.
    subset : str | list[str] | None
        Columns that decide whether rows are duplicated; ``None`` for all.
    name : str, default "_duplicated"
        Name of the flag column.

    Returns
    -------
    pl.DataFrame
        ``frame`` with the flag of ``pl.struct(subset).is_duplicated()``.
    """
    keys = frame.collect_schema().names() if subset is None else subset
    return frame.with_columns(pl.struct(keys).is_duplicated().alias(name)).collect()


def _random_frame(rows: int = 300, seed: int = 0) -> pl.LazyFrame:
    """Build a frame of several types with many repeated values.

    Parameters
    ----------
    rows : int, default 300
        Number of rows.
    seed : int, default 0
        Seed of the random values.

    Returns
    -------
    pl.LazyFrame
        Columns ``f`` (Float64 with ``0.0``, ``-0.0``, NaN, and null), ``s``
        (String with null), ``i`` (Int64), ``b`` (Boolean), and ``d``
        (Date).
    """
    rng = random.Random(seed)
    floats = [0.0, -0.0, float("nan"), None, 1.5, 2.5]
    strings = ["a", "b", None]
    return pl.LazyFrame(
        {
            "f": [rng.choice(floats) for _ in range(rows)],
            "s": [rng.choice(strings) for _ in range(rows)],
            "i": [rng.randrange(400) for _ in range(rows)],
            "b": [rng.random() < 0.5 for _ in range(rows)],
            "d": [dt.date(2024, 1, 1) + dt.timedelta(days=rng.randrange(3)) for _ in range(rows)],
        },
        schema={"f": pl.Float64, "s": pl.String, "i": pl.Int64, "b": pl.Boolean, "d": pl.Date},
    )


@pytest.mark.parametrize("buckets", [1, 2, 7])
@pytest.mark.parametrize("subset", [["i"], ["f", "i"], None], ids=["one", "two", "all"])
def test_flag_duplicates_on_disk_matches_is_duplicated(
    tmp_path: Path, buckets: int, subset: list[str] | None
) -> None:
    """Give the columns, types, row order, and flags of ``is_duplicated``."""
    frame = _random_frame()
    out = plh.flag_duplicates_on_disk(frame, subset=subset, buckets=buckets, directory=tmp_path)
    result = out.collect()
    expected = _expected(frame, subset)
    assert result.equals(expected)
    assert 0 < result.get_column("_duplicated").sum() < result.height
    assert len(list(tmp_path.iterdir())) == 43  # 300 rows, 7 at a time


@pytest.mark.parametrize("buckets", [1, 2, 7])
def test_flag_duplicates_on_disk_takes_a_str_as_one_column(tmp_path: Path, buckets: int) -> None:
    """Give the same result for ``subset="f"`` and ``subset=["f"]``."""
    frame = _random_frame(seed=1)
    one = plh.flag_duplicates_on_disk(frame, subset="f", buckets=buckets, directory=tmp_path)
    listed = plh.flag_duplicates_on_disk(frame, subset=["f"], buckets=buckets, directory=tmp_path)
    assert one.collect().equals(listed.collect())
    assert one.collect().equals(_expected(frame, ["f"]))


def test_flag_duplicates_on_disk_equal_floats_and_nulls(tmp_path: Path) -> None:
    """Treat null as null, NaN as NaN, and ``0.0`` as ``-0.0``."""
    frame = pl.DataFrame({"a": [0.0, -0.0, float("nan"), float("nan"), None, None, 1.0]}).lazy()
    out = plh.flag_duplicates_on_disk(frame, subset="a", buckets=7, directory=tmp_path)
    assert out.collect().get_column("_duplicated").to_list() == [True] * 6 + [False]


def test_flag_duplicates_on_disk_with_custom_name(tmp_path: Path) -> None:
    """Name the flag column ``name``."""
    frame = _random_frame(seed=2)
    out = plh.flag_duplicates_on_disk(frame, subset=["s", "b"], name="dup", directory=tmp_path)
    assert out.collect().equals(_expected(frame, ["s", "b"], "dup"))


def test_flag_duplicates_on_disk_with_columns_named_like_temporary_ones(tmp_path: Path) -> None:
    """Keep columns named like the temporary row number and bucket."""
    frame = pl.LazyFrame(
        {
            "__polars_helpers_row": [1, 1, 2, 3],
            "__polars_helpers_bucket": [5, 5, 5, 6],
            "__polars_helpers_row_0": ["x", "x", "y", "x"],
        }
    )
    for subset in (None, ["__polars_helpers_bucket"]):
        out = plh.flag_duplicates_on_disk(frame, subset=subset, buckets=3, directory=tmp_path)
        assert out.collect().equals(_expected(frame, subset))


@pytest.mark.parametrize("buckets", [1, 4])
def test_flag_duplicates_on_disk_with_empty_frame(tmp_path: Path, buckets: int) -> None:
    """Write one empty result with the schema of the frame and the flag."""
    frame = _random_frame().clear()
    out = plh.flag_duplicates_on_disk(frame, subset=["f", "i"], buckets=buckets, directory=tmp_path)
    result = out.collect()
    assert result.height == 0
    assert result.schema == pl.Schema({**frame.collect_schema(), "_duplicated": pl.Boolean})
    assert len([p for p in tmp_path.iterdir() if _RESULT.fullmatch(p.name)]) == 1


def test_flag_duplicates_on_disk_verbose(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Print the rows, the duplicated rows, and the duplicated groups."""
    frame = pl.LazyFrame({"a": [1, 1, 2, 3, 3], "b": [0, 0, 0, 0, 0]})
    plh.flag_duplicates_on_disk(frame, subset=["a", "b"], buckets=2, verbose=True, directory=tmp_path)
    assert capsys.readouterr().out == "rows: 5, duplicated rows: 4, duplicated groups: 2\n"


@pytest.mark.parametrize("buckets", [1, 7])
def test_flag_duplicates_on_disk_verbose_counts_equal_floats_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], buckets: int
) -> None:
    """Count null, NaN, and ``0.0`` / ``-0.0`` as one group each."""
    frame = pl.LazyFrame({"a": [0.0, -0.0, float("nan"), float("nan"), None, None, 1.0]})
    plh.flag_duplicates_on_disk(frame, "a", verbose=True, directory=tmp_path, buckets=buckets)
    assert capsys.readouterr().out == "rows: 7, duplicated rows: 6, duplicated groups: 3\n"


def test_flag_duplicates_on_disk_verbose_with_empty_frame(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Print zeros for a frame without rows."""
    plh.flag_duplicates_on_disk(pl.LazyFrame({"a": []}), verbose=True, directory=tmp_path)
    assert capsys.readouterr().out == "rows: 0, duplicated rows: 0, duplicated groups: 0\n"


_FRAME = pl.LazyFrame({"k": [1, 1, 2], "a": [1, 2, 3]})
_OBJECT = pl.LazyFrame({"o": [object()], "k": [1]}, schema={"o": pl.Object, "k": pl.Int64})


def _expected_object_error() -> type[BaseException]:
    """Find the error polars raises when flagging an Object column.

    Returns
    -------
    type[BaseException]
        Type of the exception of ``is_duplicated`` on an Object column.
    """
    with pytest.raises(BaseException) as info:
        _OBJECT.clear().select(pl.struct("o").is_duplicated()).collect()
    return type(info.value)



@pytest.mark.parametrize(
    ("call", "error", "match"),
    [
        (
            lambda d: plh.flag_duplicates_on_disk(
                pl.DataFrame({"k": [1]}), "k", directory=d  # type: ignore[arg-type]
            ),
            TypeError,
            re.escape("frame must be polars.LazyFrame, got <class 'polars.dataframe.frame.DataFrame'>"),
        ),
        (
            lambda d: plh.flag_duplicates_on_disk(_FRAME, ("k",), directory=d),  # type: ignore[arg-type]
            TypeError,
            "subset must be a str, a list of str, or None",
        ),
        (
            lambda d: plh.flag_duplicates_on_disk(_FRAME, ["k", 1], directory=d),  # type: ignore[list-item]
            TypeError,
            "subset must be a str, a list of str, or None",
        ),
        (
            lambda d: plh.flag_duplicates_on_disk(_FRAME, [], directory=d),
            ValueError,
            "subset must name at least one column",
        ),
        (
            lambda d: plh.flag_duplicates_on_disk(pl.LazyFrame(), directory=d),
            ValueError,
            "subset must name at least one column",
        ),
        (
            lambda d: plh.flag_duplicates_on_disk(_FRAME, ["k", "a", "k", "a", "k"], directory=d),
            ValueError,
            re.escape("subset has duplicated names: ['k', 'a']"),
        ),
        (
            lambda d: plh.flag_duplicates_on_disk(_FRAME, ["k", "missing"], directory=d),
            pl.exceptions.ColumnNotFoundError,
            "missing",
        ),
        (
            lambda d: plh.flag_duplicates_on_disk(_FRAME, "k", name="a", directory=d),
            ValueError,
            "name 'a' is already a column",
        ),
        (
            lambda d: plh.flag_duplicates_on_disk(_FRAME, "k", name=1, directory=d),  # type: ignore[arg-type]
            TypeError,
            "name must be a non-empty str",
        ),
        (
            lambda d: plh.flag_duplicates_on_disk(_FRAME, "k", name="", directory=d),
            ValueError,
            "name must be a non-empty str",
        ),
        *(
            (
                lambda d, value=value: plh.flag_duplicates_on_disk(
                    _FRAME, "k", directory=d, buckets=value
                ),
                ValueError,
                re.escape(f"buckets must be a positive integer, got {value!r}"),
            )
            for value in [0, -1, True, 2.0]
        ),
        (
            lambda d: plh.flag_duplicates_on_disk(_OBJECT, "o", directory=d),
            _expected_object_error(),
            None,
        ),
    ],
    ids=[
        "dataframe", "subset_tuple", "subset_item", "subset_empty", "no_columns",
        "subset_duplicated", "subset_missing", "name_taken", "name_type", "name_empty",
        "buckets_zero", "buckets_negative", "buckets_bool", "buckets_float", "object",
    ],
)
def test_flag_duplicates_on_disk_rejects_before_writing(
    tmp_path: Path,
    isolated_cache: Path,
    call: Callable[[Path], pl.LazyFrame],
    error: type[BaseException],
    match: str | None,
) -> None:
    """Raise the errors of the checks and write nothing."""
    directory = tmp_path / "out"
    with pytest.raises(error, match=match):
        call(directory)
    assert not directory.exists() or not any(directory.iterdir())
    assert list(isolated_cache.iterdir()) == []


@pytest.mark.parametrize(
    ("directory", "error", "match"),
    [
        (1, TypeError, "directory must be a str, Path, or None"),
        ("", ValueError, "directory must not be an empty string"),
        ("file", NotADirectoryError, "directory is not a directory"),
    ],
    ids=["type", "empty", "file"],
)
def test_flag_duplicates_on_disk_rejects_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    isolated_cache: Path,
    directory: object,
    error: type[BaseException],
    match: str,
) -> None:
    """Reject a bad ``directory`` as ``merge_on_disk`` does, writing nothing."""
    file = tmp_path / "file"
    file.write_text("keep")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(error, match=match):
        plh.flag_duplicates_on_disk(_FRAME, "k", directory=directory)  # type: ignore[arg-type]
    assert file.read_text() == "keep"
    assert list(tmp_path.iterdir()) == [file]
    assert list(isolated_cache.iterdir()) == []


def test_flag_duplicates_on_disk_leaves_other_files_alone(tmp_path: Path) -> None:
    """Name the results by call, delete the work, and keep files already there."""
    placed = {
        "duplicates-x-00000.parquet": pl.DataFrame({"z": [9]}),
        "other.parquet": pl.DataFrame({"k": [5]}),
    }
    for name, frame in placed.items():
        frame.write_parquet(tmp_path / name)
    before = {name: (tmp_path / name).read_bytes() for name in placed}

    first_frame, second_frame = _random_frame(seed=3), _random_frame(seed=4)
    first = plh.flag_duplicates_on_disk(first_frame, ["i"], directory=tmp_path, buckets=3)
    second = plh.flag_duplicates_on_disk(second_frame, ["i"], directory=tmp_path, buckets=3)

    assert first.collect().equals(_expected(first_frame, ["i"]))
    assert second.collect().equals(_expected(second_frame, ["i"]))
    assert {name: (tmp_path / name).read_bytes() for name in placed} == before
    written = [p.name for p in tmp_path.iterdir() if p.name not in placed]
    assert len(written) == 2 * 43
    assert all(_RESULT.fullmatch(name) for name in written)
    assert len({name.split("-")[1] for name in written}) == 2
    assert not list(tmp_path.glob("*-work"))


def test_flag_duplicates_on_disk_writes_in_default_root(isolated_cache: Path) -> None:
    """Write directly in the default root of ``_disk``, never in ``tempfile``."""
    assert not hasattr(module, "tempfile")
    out = plh.flag_duplicates_on_disk(_FRAME, "k", buckets=2)
    assert out.collect().equals(_expected(_FRAME, "k"))
    root = _disk.default_root()
    assert root.is_relative_to(isolated_cache)
    names = [p.name for p in root.iterdir() if not p.name.startswith(_disk.SESSION_PREFIX)]
    assert len(names) == 1 and _RESULT.fullmatch(names[0])
    assert _disk.current_session_id(root) is not None


def _child_env(tmp_path: Path) -> tuple[dict[str, str], Path]:
    """Build the environment of a child whose default root is in ``tmp_path``.

    Parameters
    ----------
    tmp_path : Path
        Directory of the test.

    Returns
    -------
    tuple[dict[str, str], Path]
        Environment, with ``LOCALAPPDATA`` for Windows and ``HOME`` and
        ``XDG_CACHE_HOME`` for POSIX under ``tmp_path / "home"``, and the
        default root the child sees with it.
    """
    home = tmp_path / "home"
    env = {
        **os.environ,
        "LOCALAPPDATA": str(home / "AppData" / "Local"),
        "XDG_CACHE_HOME": str(home / ".cache"),
        "HOME": str(home),
        "USERPROFILE": str(home),
    }
    if sys.platform == "win32":
        root = home / "AppData" / "Local" / "polars-helpers" / "cache"
    elif sys.platform == "darwin":
        root = home / "Library" / "Caches" / "polars-helpers"
    else:
        root = home / ".cache" / "polars-helpers"
    return env, root


def _run_child(tmp_path: Path, arguments: str) -> Path:
    """Call ``flag_duplicates_on_disk`` in a child process that then exits normally.

    Parameters
    ----------
    tmp_path : Path
        Directory of the test; the child sees its default root under it.
    arguments : str
        Keyword arguments for ``directory`` and ``delete_on_exit``.

    Returns
    -------
    Path
        Default root of the child.
    """
    env, root = _child_env(tmp_path)
    code = textwrap.dedent(
        f"""
        import polars as pl

        import polars_helpers as plh

        frame = pl.LazyFrame({{"k": [1, 1, 3], "a": [1, 2, 3]}})
        plh.flag_duplicates_on_disk(frame, "k", buckets=2, {arguments}).collect()
        """
    )
    subprocess.run([sys.executable, "-c", code], check=True, env=env)
    return root


def test_flag_duplicates_on_disk_deletes_from_default_root(tmp_path: Path) -> None:
    """Delete the result and session files of the default root on exit."""
    _, root = _child_env(tmp_path)
    root.mkdir(parents=True)
    (root / "keep.txt").write_text("keep")
    _run_child(tmp_path, "directory=None")
    assert sorted(p.name for p in root.iterdir()) == ["keep.txt"]


def test_flag_duplicates_on_disk_keeps_given_directory_by_default(tmp_path: Path) -> None:
    """Keep only the result files in a given directory after the process exits."""
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("keep")
    _run_child(tmp_path, f"directory={str(out)!r}")
    names = sorted(p.name for p in out.iterdir())
    assert len(names) == 2 and names[1] == "keep.txt" and _RESULT.fullmatch(names[0])


def test_flag_duplicates_on_disk_deletes_from_given_directory(tmp_path: Path) -> None:
    """Delete the files and created directories with ``delete_on_exit=True``."""
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("keep")
    _run_child(tmp_path, f"directory={str(out / 'new' / 'sub')!r}, delete_on_exit=True")
    assert sorted(p.name for p in out.iterdir()) == ["keep.txt"]


@pytest.mark.parametrize("delete_on_exit", [None, True, False])
@pytest.mark.parametrize("use_default", [False, True], ids=["directory", "default"])
def test_flag_duplicates_on_disk_cleans_up_after_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    isolated_cache: Path,
    delete_on_exit: bool | None,
    use_default: bool,
) -> None:
    """Delete what it wrote when writing the flags of a bucket fails."""
    calls = 0
    real_write = pl.DataFrame.write_parquet

    def failing_write(self: pl.DataFrame, file: Any, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        nonlocal calls
        if Path(file).parent.name == "flags":
            calls += 1
            if calls == 2:
                raise RuntimeError("boom")
        real_write(self, file, *args, **kwargs)

    monkeypatch.setattr(pl.DataFrame, "write_parquet", failing_write)
    (tmp_path / "keep.txt").write_text("keep")
    directory = None if use_default else tmp_path / "out" / "sub"
    with pytest.raises(RuntimeError, match="boom"):
        plh.flag_duplicates_on_disk(
            _random_frame(), "i", directory=directory, delete_on_exit=delete_on_exit, buckets=4
        )
    assert calls == 2
    assert [p.name for p in tmp_path.iterdir()] == ["keep.txt"]
    assert list(isolated_cache.iterdir()) == []
    root = _disk.default_root() if use_default else tmp_path / "out" / "sub"
    assert _disk.current_session_id(root) is None


def test_flag_duplicates_on_disk_cleans_up_after_failed_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Delete the result files already written when a later range fails."""
    calls = 0
    real_write = pl.DataFrame.write_parquet

    def failing_write(self: pl.DataFrame, file: Any, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        nonlocal calls
        if _RESULT.fullmatch(Path(file).name):
            calls += 1
            if calls == 3:
                raise RuntimeError("boom")
        real_write(self, file, *args, **kwargs)

    monkeypatch.setattr(pl.DataFrame, "write_parquet", failing_write)
    (tmp_path / "keep.txt").write_text("keep")
    with pytest.raises(RuntimeError, match="boom"):
        plh.flag_duplicates_on_disk(_random_frame(), "i", directory=tmp_path, buckets=4)
    assert [p.name for p in tmp_path.iterdir()] == ["keep.txt"]
