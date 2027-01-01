"""Tests for nested-column dropping and CSV output."""

import os
import signal
import subprocess
import sys
import threading
import time
from datetime import date
from pathlib import Path

import polars as pl
import pytest

import polars_helpers as plh


@pytest.fixture
def nested_frame() -> pl.DataFrame:
    """Build a 2-row frame with flat and nested columns.

    Returns
    -------
    pl.DataFrame
        Flat columns ``id`` and ``text``, and nested columns ``lst``
        (List), ``arr`` (Array), and ``st`` (Struct).
    """
    return pl.DataFrame(
        {
            "id": [1, 2],
            "lst": [[1, 2], [3]],
            "text": ["a", "b"],
            "arr": pl.Series([[1, 2], [3, 4]], dtype=pl.Array(pl.Int64, 2)),
            "st": [{"x": 1}, {"x": 2}],
        }
    )


@pytest.mark.parametrize("lazy", [False, True])
def test_drop_nested_type_columns_drops_list_array_and_struct(
    nested_frame: pl.DataFrame,
    lazy: bool,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Drop every nested column, keep the frame kind, and print nothing."""
    source = nested_frame.lazy() if lazy else nested_frame

    result = plh.drop_nested_type_columns(source)

    assert isinstance(result, type(source))
    collected = result.collect() if isinstance(result, pl.LazyFrame) else result
    assert collected.equals(nested_frame.select("id", "text"))
    assert capsys.readouterr().out == ""


def test_drop_nested_type_columns_prints_names_when_verbose(
    nested_frame: pl.DataFrame,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Print the dropped names only when ``verbose`` is set."""
    plh.drop_nested_type_columns(nested_frame, verbose=True)

    assert "['lst', 'arr', 'st']" in capsys.readouterr().out


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("verbose", [False, True])
def test_safe_write_csv_writes_flat_columns(
    nested_frame: pl.DataFrame,
    tmp_path: Path,
    verbose: bool,
    lazy: bool,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Write the flat columns, printing the same text for both kinds if ``verbose``."""
    file_path = tmp_path / "out.csv"
    source = nested_frame.lazy() if lazy else nested_frame

    plh.safe_write_csv(source, file_path, verbose=verbose)

    assert pl.read_csv(file_path).equals(nested_frame.select("id", "text"))
    expected = f"drop_cols = ['lst', 'arr', 'st']\nWritten csv to {file_path}\n"
    assert capsys.readouterr().out == (expected if verbose else "")


@pytest.mark.parametrize("rows", [0, 1, 5])
def test_safe_write_csv_writes_the_same_bytes_for_both_kinds(
    tmp_path: Path, rows: int
) -> None:
    """Write a ``LazyFrame`` byte for byte as the same ``DataFrame``."""
    df = pl.DataFrame(
        {
            "int": [3, None, 1, -2, 0],
            "float": [0.1, float("nan"), None, float("-inf"), 1e300],
            "text": ["a,b", 'say "hi"', "two\nlines", "日本語", None],
            "day": [date(2024, 2, 29), None, date(1969, 12, 31), date(1, 1, 1), None],
            "at": pl.Series(
                ["2024-01-02T03:04:05.678901", None, None, None, None]
            ).str.to_datetime(),
            "tags": [["a"], [], None, ["b", "c"], [None]],
            "empty": pl.Series([None] * 5, dtype=pl.String),
        }
    ).head(rows)

    plh.safe_write_csv(df, tmp_path / "eager.csv")
    plh.safe_write_csv(df.lazy(), tmp_path / "lazy.csv")

    written = (tmp_path / "lazy.csv").read_bytes()
    assert written == (tmp_path / "eager.csv").read_bytes()
    assert written.startswith(b"int,float,text,day,at,empty\n")


def test_safe_write_csv_keeps_the_rows_of_a_csv_written_back_to_itself(
    tmp_path: Path,
) -> None:
    """Keep every row, in order, when the destination is the file being read."""
    path = tmp_path / "data.csv"
    df = pl.DataFrame({"id": range(50_000), "text": ["x"] * 50_000})
    df.write_csv(path)

    plh.safe_write_csv(pl.scan_csv(path), path)

    assert pl.read_csv(path).equals(df)
    assert list(tmp_path.iterdir()) == [path]


def test_safe_write_csv_keeps_the_existing_file_when_a_lazy_write_fails(
    tmp_path: Path,
) -> None:
    """Raise the polars error, keep the old content, and leave no other file."""
    path = tmp_path / "out.csv"
    path.write_text("old\n", encoding="utf-8")
    values = ["1"] * 20_000 + ["not a number"]
    lf = pl.LazyFrame({"x": values}).with_columns(pl.col("x").cast(pl.Int64))

    # Repeated, since polars can touch a path it was given after it raises.
    for _ in range(50):
        with pytest.raises(pl.exceptions.InvalidOperationError, match="not a number"):
            plh.safe_write_csv(lf, path)

    assert path.read_text(encoding="utf-8") == "old\n"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("lazy", [False, True])
def test_safe_write_csv_refuses_rows_with_only_nested_columns(
    tmp_path: Path, lazy: bool
) -> None:
    """Raise the polars error when rows remain but no column does."""
    df = pl.DataFrame({"tags": [["a"], ["b"]]})

    with pytest.raises(pl.exceptions.InvalidOperationError, match="0-width"):
        plh.safe_write_csv(df.lazy() if lazy else df, tmp_path / "out.csv")


@pytest.mark.parametrize("lazy", [False, True])
def test_safe_write_csv_refuses_a_compressed_file_name(
    tmp_path: Path, lazy: bool
) -> None:
    """Raise the polars error for ``.csv.gz`` and write nothing."""
    df = pl.DataFrame({"x": [1]})

    with pytest.raises(pl.exceptions.InvalidOperationError, match="compression"):
        plh.safe_write_csv(df.lazy() if lazy else df, tmp_path / "out.csv.gz")

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("lazy", [False, True])
def test_safe_write_csv_needs_an_existing_folder(tmp_path: Path, lazy: bool) -> None:
    """Raise ``FileNotFoundError`` instead of creating the folder."""
    df = pl.DataFrame({"x": [1]})

    with pytest.raises(FileNotFoundError):
        plh.safe_write_csv(df.lazy() if lazy else df, tmp_path / "missing" / "out.csv")

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("lazy", [False, True])
def test_safe_write_csv_expands_the_home_folder(
    tmp_path: Path, lazy: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Write a path starting with ``~`` into the home folder."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    df = pl.DataFrame({"x": [1]})

    plh.safe_write_csv(df.lazy() if lazy else df, "~/out.csv")

    assert (tmp_path / "out.csv").read_bytes() == b"x\n1\n"


@pytest.mark.parametrize("lazy", [False, True])
def test_safe_write_csv_writes_through_a_symbolic_link(
    tmp_path: Path, lazy: bool
) -> None:
    """Keep the link and replace the content of the file it points to."""
    target = tmp_path / "target.csv"
    target.write_text("old\n", encoding="utf-8")
    link = tmp_path / "link.csv"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("creating symbolic links is not permitted")
    df = pl.DataFrame({"x": [1]})

    plh.safe_write_csv(df.lazy() if lazy else df, link)

    assert link.is_symlink()
    assert target.read_bytes() == b"x\n1\n"


@pytest.mark.parametrize("lazy", [False, True])
def test_safe_write_csv_writes_a_name_of_the_longest_length(
    tmp_path: Path, lazy: bool
) -> None:
    """Write a name of 255 characters, the limit of common file systems."""
    path = tmp_path / ("n" * 251 + ".csv")
    df = pl.DataFrame({"x": [1]})

    plh.safe_write_csv(df.lazy() if lazy else df, path)

    assert path.read_bytes() == b"x\n1\n"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="the OS has no named pipes")
def test_safe_write_csv_sends_a_lazy_frame_through_a_named_pipe(
    tmp_path: Path,
) -> None:
    """Give the reader of a pipe the whole CSV, and keep the pipe."""
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    received: list[bytes] = []
    reader = threading.Thread(
        target=lambda: received.append(pipe.read_bytes()), daemon=True
    )
    reader.start()

    plh.safe_write_csv(pl.LazyFrame({"x": [1]}), pipe)

    reader.join(timeout=30)
    assert received == [b"x\n1\n"]
    assert pipe.is_fifo()


@pytest.mark.skipif(not Path("/dev/stdout").exists(), reason="no /dev/stdout")
def test_safe_write_csv_writes_a_lazy_frame_to_a_piped_standard_output() -> None:
    """Write to ``/dev/stdout`` when it is a pipe, which has no path of its own."""
    code = (
        "import polars as pl, polars_helpers as plh\n"
        "plh.safe_write_csv(pl.LazyFrame({'x': [1]}), '/dev/stdout')\n"
    )

    done = subprocess.run([sys.executable, "-c", code], capture_output=True, check=True)

    assert done.stdout == b"x\n1\n"


@pytest.mark.skipif(os.name == "nt", reason="Windows cannot send SIGINT to a child")
def test_safe_write_csv_leaves_no_temporary_file_when_interrupted(
    tmp_path: Path,
) -> None:
    """Delete the temporary file when Ctrl-C stops the writing of a ``LazyFrame``.

    Runs in a child process, so that the signal cannot stop pytest.
    """
    code = (
        "import sys, polars as pl, polars_helpers as plh\n"
        "lf = pl.LazyFrame().select(x=pl.int_range(20_000_000))\n"
        "plh.safe_write_csv(lf, sys.argv[1])\n"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", code, str(tmp_path / "out.csv")], stderr=subprocess.PIPE
    )
    try:
        deadline = time.monotonic() + 60
        while not any(file.stat().st_size for file in tmp_path.iterdir()):
            assert child.poll() is None, "the child ended before it wrote a row"
            assert time.monotonic() < deadline, "the child wrote nothing"
            time.sleep(0.005)
        child.send_signal(signal.SIGINT)
        _, stderr = child.communicate(timeout=60)
    finally:
        child.kill()
        child.wait()

    assert b"KeyboardInterrupt" in stderr
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(os.name == "nt", reason="Windows has no POSIX permission bits")
@pytest.mark.parametrize("lazy", [False, True])
def test_safe_write_csv_keeps_the_permissions_of_an_existing_file(
    tmp_path: Path, lazy: bool
) -> None:
    """Keep a private file private after overwriting it."""
    path = tmp_path / "out.csv"
    path.touch(mode=0o600)
    df = pl.DataFrame({"x": [1]})

    plh.safe_write_csv(df.lazy() if lazy else df, path)

    assert path.stat().st_mode & 0o777 == 0o600


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores the permissions"
)
@pytest.mark.parametrize("lazy", [False, True])
def test_safe_write_csv_refuses_a_read_only_file(tmp_path: Path, lazy: bool) -> None:
    """Raise ``PermissionError`` and keep the content of a read-only file."""
    path = tmp_path / "out.csv"
    path.write_text("old\n", encoding="utf-8")
    path.chmod(0o444)
    df = pl.DataFrame({"x": [1]})

    with pytest.raises(PermissionError):
        plh.safe_write_csv(df.lazy() if lazy else df, path)

    assert path.read_text(encoding="utf-8") == "old\n"
    assert list(tmp_path.iterdir()) == [path]
