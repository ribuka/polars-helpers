"""Tests for nested-column dropping and CSV output."""

import ctypes
import os
import signal
import struct
import sys
import threading
import time
from datetime import date
from pathlib import Path

import helpers
import polars as pl
import pytest

import polars_helpers as plh

both_kinds = pytest.mark.parametrize("lazy", [False, True])


def _as_kind(df: pl.DataFrame, lazy: bool) -> pl.DataFrame | pl.LazyFrame:
    """Return a frame as the kind a test asks for.

    Parameters
    ----------
    df : pl.DataFrame
        Frame to return.
    lazy : bool
        Whether to return it as a ``LazyFrame``.

    Returns
    -------
    pl.DataFrame | pl.LazyFrame
        ``df``, or ``df.lazy()``.
    """
    return df.lazy() if lazy else df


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


@both_kinds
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

    plh.safe_write_csv(_as_kind(nested_frame, lazy), file_path, verbose=verbose)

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
            "missing": pl.Series([None] * 5, dtype=pl.String),
        }
    ).head(rows)

    plh.safe_write_csv(df, tmp_path / "eager.csv")
    plh.safe_write_csv(df.lazy(), tmp_path / "lazy.csv")

    written = (tmp_path / "lazy.csv").read_bytes()
    assert written == (tmp_path / "eager.csv").read_bytes()
    assert written.startswith(b"int,float,text,day,at,missing\n")


def test_safe_write_csv_keeps_every_row_of_a_csv_written_back_to_itself(
    tmp_path: Path,
) -> None:
    """Keep the rows, in order, when the destination is the file being read."""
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
    path.write_bytes(b"old\n")
    values = ["1"] * 20_000 + ["not a number"]
    lf = pl.LazyFrame({"x": values}).with_columns(pl.col("x").cast(pl.Int64))

    # Repeated, since a file that polars creates after it raised is a matter
    # of timing.
    for _ in range(50):
        with pytest.raises(pl.exceptions.InvalidOperationError, match="not a number"):
            plh.safe_write_csv(lf, path)

    assert path.read_bytes() == b"old\n"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.skipif(os.name == "nt", reason="Windows cannot send SIGINT to a child")
def test_safe_write_csv_leaves_no_temporary_file_after_ctrl_c(tmp_path: Path) -> None:
    """Delete the temporary file when Ctrl-C stops the writing of a ``LazyFrame``.

    Runs in a child process, so that the signal cannot stop pytest.
    """
    code = (
        "import sys, polars as pl, polars_helpers as plh\n"
        "lf = pl.LazyFrame().select(x=pl.int_range(20_000_000))\n"
        "plh.safe_write_csv(lf, sys.argv[1])\n"
    )
    with helpers.start(code, str(tmp_path / "out.csv")) as child:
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

    assert "KeyboardInterrupt" in stderr
    assert list(tmp_path.iterdir()) == []


@both_kinds
def test_safe_write_csv_refuses_rows_with_only_nested_columns(
    tmp_path: Path, lazy: bool
) -> None:
    """Raise the polars error when rows remain but no column does."""
    df = pl.DataFrame({"tags": [["a"], ["b"]]})

    with pytest.raises(pl.exceptions.InvalidOperationError, match="0-width"):
        plh.safe_write_csv(_as_kind(df, lazy), tmp_path / "out.csv")


@both_kinds
def test_safe_write_csv_refuses_the_name_of_a_compressed_file(
    tmp_path: Path, lazy: bool
) -> None:
    """Raise the polars error for ``.csv.gz`` and write nothing."""
    df = pl.DataFrame({"x": [1]})

    with pytest.raises(pl.exceptions.InvalidOperationError, match="compression"):
        plh.safe_write_csv(_as_kind(df, lazy), tmp_path / "out.csv.gz")

    assert list(tmp_path.iterdir()) == []


@both_kinds
def test_safe_write_csv_does_not_create_a_missing_folder(
    tmp_path: Path, lazy: bool
) -> None:
    """Raise ``FileNotFoundError`` when the folder does not exist."""
    df = pl.DataFrame({"x": [1]})

    with pytest.raises(FileNotFoundError):
        plh.safe_write_csv(_as_kind(df, lazy), tmp_path / "missing" / "out.csv")

    assert list(tmp_path.iterdir()) == []


@both_kinds
def test_safe_write_csv_expands_the_home_folder(
    tmp_path: Path, lazy: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Write a path starting with ``~`` into the home folder."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))

    plh.safe_write_csv(_as_kind(pl.DataFrame({"x": [1]}), lazy), "~/out.csv")

    assert (tmp_path / "out.csv").read_bytes() == b"x\n1\n"


@both_kinds
def test_safe_write_csv_writes_through_a_symbolic_link(
    tmp_path: Path, lazy: bool
) -> None:
    """Keep the link and replace the content of the file it points to."""
    target = tmp_path / "target.csv"
    target.write_bytes(b"old\n")
    link = tmp_path / "link.csv"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("creating symbolic links is not permitted")

    plh.safe_write_csv(_as_kind(pl.DataFrame({"x": [1]}), lazy), link)

    assert link.is_symlink()
    assert target.read_bytes() == b"x\n1\n"


@both_kinds
def test_safe_write_csv_writes_a_name_of_the_longest_length(
    tmp_path: Path, lazy: bool
) -> None:
    """Write a name of 255 characters, the limit of common file systems."""
    path = tmp_path / ("n" * 251 + ".csv")

    plh.safe_write_csv(_as_kind(pl.DataFrame({"x": [1]}), lazy), path)

    assert path.read_bytes() == b"x\n1\n"


@pytest.mark.skipif(os.name == "nt", reason="Windows has no POSIX permission bits")
@both_kinds
def test_safe_write_csv_keeps_the_permissions_of_an_existing_file(
    tmp_path: Path, lazy: bool
) -> None:
    """Keep a private file private after overwriting it."""
    path = tmp_path / "out.csv"
    path.touch(mode=0o600)

    plh.safe_write_csv(_as_kind(pl.DataFrame({"x": [1]}), lazy), path)

    assert path.stat().st_mode & 0o777 == 0o600


@pytest.mark.skipif(os.name == "nt", reason="Windows has no POSIX permission bits")
@both_kinds
def test_safe_write_csv_gives_a_new_file_the_usual_permissions(
    tmp_path: Path, lazy: bool
) -> None:
    """Create a file with the permissions that any new file gets."""
    (tmp_path / "usual").touch()

    plh.safe_write_csv(_as_kind(pl.DataFrame({"x": [1]}), lazy), tmp_path / "out.csv")

    usual = (tmp_path / "usual").stat().st_mode
    assert (tmp_path / "out.csv").stat().st_mode == usual


@pytest.fixture
def file_of_another_group(tmp_path: Path) -> Path:
    """Create a file whose group is not the one that new files get.

    Returns
    -------
    Path
        The file, which its group may read.
    """
    if os.name == "nt":
        pytest.skip("Windows has no POSIX groups")
    path = tmp_path / "out.csv"
    path.write_bytes(b"old\n")
    path.chmod(0o640)
    usual = path.stat().st_gid
    # Root may use any group, other users only the ones they are in.
    groups = [usual + 1] if os.geteuid() == 0 else os.getgroups()
    other = next((group for group in groups if group != usual), None)
    if other is None:
        pytest.skip("the user is in one group only")
    os.chown(path, -1, other)
    return path


@both_kinds
def test_safe_write_csv_keeps_the_group_of_an_existing_file(
    file_of_another_group: Path, lazy: bool
) -> None:
    """Keep the group, so that the same people can read the file as before."""
    group = file_of_another_group.stat().st_gid

    plh.safe_write_csv(
        _as_kind(pl.DataFrame({"x": [1]}), lazy), file_of_another_group
    )

    assert file_of_another_group.read_bytes() == b"x\n1\n"
    assert file_of_another_group.stat().st_gid == group
    assert file_of_another_group.stat().st_mode & 0o777 == 0o640


def test_safe_write_csv_keeps_the_existing_file_when_its_group_cannot_be_kept(
    file_of_another_group: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Raise instead of letting the members of another group read the CSV."""

    def refuse(*args: object) -> None:
        raise PermissionError

    # As the OS does for a user who is not in the group.
    monkeypatch.setattr(os, "fchown", refuse)

    with pytest.raises(PermissionError):
        plh.safe_write_csv(pl.LazyFrame({"x": [1]}), file_of_another_group)

    assert file_of_another_group.read_bytes() == b"old\n"
    assert list(file_of_another_group.parent.iterdir()) == [file_of_another_group]


def _build_acl(other_user: int) -> bytes:
    """Build an access control list that lets one more user read, but no group.

    Parameters
    ----------
    other_user : int
        ID of the user that may read.

    Returns
    -------
    bytes
        Value of the extended attribute that holds the list on Linux.
    """
    no_id = 0xFFFFFFFF
    # Owner rw, other_user r, group none, mask r, others none.
    entries = [(1, 6, no_id), (2, 4, other_user), (4, 0, no_id), (16, 4, no_id)]
    entries.append((32, 0, no_id))
    return struct.pack("<I", 2) + b"".join(struct.pack("<HHI", *e) for e in entries)


@pytest.mark.skipif(sys.platform != "linux", reason="uses the ACLs of Linux")
@both_kinds
@pytest.mark.parametrize("has_acl", [False, True])
def test_safe_write_csv_keeps_the_access_control_list_of_an_existing_file(
    tmp_path: Path, has_acl: bool, lazy: bool
) -> None:
    """Keep the list of the file, and add none when only the folder has one."""
    path = tmp_path / "out.csv"
    path.touch(mode=0o640)
    try:
        if has_acl:
            os.setxattr(path, "system.posix_acl_access", _build_acl(1234))
        os.setxattr(tmp_path, "system.posix_acl_default", _build_acl(5678))
    except OSError:
        pytest.skip("the file system has no access control lists")

    plh.safe_write_csv(_as_kind(pl.DataFrame({"x": [1]}), lazy), path)

    assert path.read_bytes() == b"x\n1\n"
    assert path.stat().st_mode & 0o777 == 0o640
    if has_acl:
        assert os.getxattr(path, "system.posix_acl_access") == _build_acl(1234)
    else:
        assert "system.posix_acl_access" not in os.listxattr(path)


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores the permissions"
)
@both_kinds
def test_safe_write_csv_refuses_a_read_only_file(tmp_path: Path, lazy: bool) -> None:
    """Raise ``PermissionError`` and keep the content of a read-only file."""
    path = tmp_path / "out.csv"
    path.write_bytes(b"old\n")
    path.chmod(0o444)

    with pytest.raises(PermissionError):
        plh.safe_write_csv(_as_kind(pl.DataFrame({"x": [1]}), lazy), path)

    assert path.read_bytes() == b"old\n"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="the OS has no named pipes")
@both_kinds
@pytest.mark.parametrize("rows", [0, 1, 50_000])
def test_safe_write_csv_sends_the_whole_csv_through_a_named_pipe(
    tmp_path: Path, rows: int, lazy: bool
) -> None:
    """Give the reader of a pipe every row, also more than the pipe holds at once."""
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    df = _as_kind(pl.DataFrame({"x": ["abc"] * rows}), lazy)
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
@both_kinds
@pytest.mark.parametrize("name", ["pipe", "~/pipe"])
def test_safe_write_csv_opens_a_named_pipe_only_once(
    tmp_path: Path, name: str, lazy: bool, monkeypatch: pytest.MonkeyPatch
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

        plh.safe_write_csv(_as_kind(pl.DataFrame({"x": [1]}), lazy), name)

        events = struct.iter_unpack("iIII", os.read(watch, 4096))
        assert [mask for _, mask, _, _ in events].count(in_open) == 1
        assert os.read(reader, 100) == b"x\n1\n"
    finally:
        os.close(watch)
        os.close(reader)


@pytest.mark.skipif(not Path("/dev/stdout").exists(), reason="no /dev/stdout")
@both_kinds
def test_safe_write_csv_writes_to_a_piped_standard_output(lazy: bool) -> None:
    """Write to ``/dev/stdout`` when it is a pipe, which has no path of its own."""
    code = (
        "import polars as pl, polars_helpers as plh\n"
        f"df = pl.{'LazyFrame' if lazy else 'DataFrame'}({{'x': [1]}})\n"
        "plh.safe_write_csv(df, '/dev/stdout')\n"
    )

    assert helpers.run(code) == "x\n1\n"


@pytest.mark.skipif(not Path("/dev/fd").exists(), reason="no /dev/fd")
@pytest.mark.parametrize("name", ["/dev/stdout", "/dev/fd/1", "link"])
def test_safe_write_csv_keeps_what_else_is_printed_to_a_redirected_output(
    tmp_path: Path, name: str
) -> None:
    """Write a ``LazyFrame`` between the other lines when the output is a file."""
    (tmp_path / "link").symlink_to("/dev/stdout")
    code = (
        "import os, sys, polars as pl, polars_helpers as plh\n"
        "os.dup2(os.open(sys.argv[1], os.O_CREAT | os.O_WRONLY), 1)\n"
        "print('before', flush=True)\n"
        "plh.safe_write_csv(pl.LazyFrame({'x': [1]}), sys.argv[2])\n"
        "print('after')\n"
    )

    helpers.run(code, str(tmp_path / "out.txt"), name, cwd=tmp_path)

    assert (tmp_path / "out.txt").read_bytes() == b"before\nx\n1\nafter\n"
