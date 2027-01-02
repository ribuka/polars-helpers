"""Tests for nested-column dropping and CSV output."""

import ctypes
import os
import struct
import sys
import threading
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


@pytest.mark.parametrize("verbose", [False, True])
def test_safe_write_csv_writes_flat_columns(
    nested_frame: pl.DataFrame,
    tmp_path: Path,
    verbose: bool,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Write the flat columns, printing the result only when ``verbose``."""
    file_path = tmp_path / "out.csv"

    plh.safe_write_csv(nested_frame, file_path, verbose=verbose)

    assert pl.read_csv(file_path).equals(nested_frame.select("id", "text"))
    out = capsys.readouterr().out
    if verbose:
        assert "['lst', 'arr', 'st']" in out
        assert str(file_path) in out
    else:
        assert out == ""


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="the OS has no named pipes")
@pytest.mark.parametrize("rows", [0, 1, 50_000])
def test_safe_write_csv_sends_the_whole_csv_through_a_named_pipe(
    tmp_path: Path, rows: int
) -> None:
    """Give the reader of a pipe every row, also more than the pipe holds at once."""
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    df = pl.DataFrame({"x": ["abc"] * rows})
    received: list[bytes] = []
    # Both run in threads, so that the test fails instead of hanging when one
    # waits for the other forever.
    threads = [
        threading.Thread(
            target=lambda: received.append(pipe.read_bytes()), daemon=True
        ),
        threading.Thread(target=plh.safe_write_csv, args=(df, pipe), daemon=True),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert not any(thread.is_alive() for thread in threads)
    assert received == [b"x\n" + b"abc\n" * rows]
    assert pipe.is_fifo()


@pytest.mark.skipif(sys.platform != "linux", reason="inotify exists only on Linux")
@pytest.mark.parametrize("name", ["pipe", "~/pipe"])
def test_safe_write_csv_opens_a_named_pipe_only_once(
    tmp_path: Path, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Open the pipe once: its reader may leave as soon as a writer closes it.

    Counts the opens with inotify, since a reader that leaves too early is a
    matter of timing. The reader here stays, so that no write can block.
    """
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    os.mkfifo("pipe")
    in_close_write, in_open = 0x8, 0x20
    libc = ctypes.CDLL(None)
    reader = os.open("pipe", os.O_RDONLY | os.O_NONBLOCK)
    watch = libc.inotify_init1(os.O_NONBLOCK)
    try:
        # Without the closes, inotify would merge two opens in a row into one.
        assert libc.inotify_add_watch(watch, b"pipe", in_open | in_close_write) != -1

        plh.safe_write_csv(pl.DataFrame({"x": [1]}), name)

        events = struct.iter_unpack("iIII", os.read(watch, 4096))
        assert [mask for _, mask, _, _ in events].count(in_open) == 1
        assert os.read(reader, 100) == b"x\n1\n"
    finally:
        os.close(watch)
        os.close(reader)
