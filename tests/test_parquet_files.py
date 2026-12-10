"""Tests for ``list_parquet_files``: rules, order, duplicates, links, and errors."""

import os
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from polars_helpers.utils import list_parquet_files

FOLDER_FILES = [
    "10.parquet",
    "2.parquet",
    "a.parquet",
    "B.parquet",
    "data_10.parquet",
    "data_2.parquet",
    "x.PARQUET",
    "_skip.parquet",
    ".hidden.parquet",
    "note.txt",
    "_sub/y.parquet",
    "sub/z.parquet",
]


def touch(path: Path) -> Path:
    """Create an empty file, with its folder.

    Parameters
    ----------
    path : Path
        File to create.

    Returns
    -------
    Path
        ``path``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return path


def make_symlink(link: Path, target: Path) -> None:
    """Make a symbolic link to a folder, or skip the test.

    Parameters
    ----------
    link : Path
        Link to create.
    target : Path
        Folder it points to.
    """
    try:
        os.symlink(target, link, target_is_directory=True)
    except OSError:
        pytest.skip("symbolic links cannot be created here")


def make_junction(link: Path, target: Path) -> None:
    """Make a junction to a folder; only on Windows.

    Parameters
    ----------
    link : Path
        Junction to create.
    target : Path
        Folder it points to.
    """
    # _winapi exists only on Windows.
    import _winapi

    _winapi.CreateJunction(str(target), str(link))


@pytest.fixture(params=["symlink", "junction"])
def make_link(request: pytest.FixtureRequest) -> Callable[[Path, Path], None]:
    """Give the function making a link to a folder, of each kind.

    Parameters
    ----------
    request : pytest.FixtureRequest
        The kind of link: ``symlink`` or ``junction``.

    Returns
    -------
    Callable[[Path, Path], None]
        Function taking the link and its target.
    """
    if request.param == "junction":
        if sys.platform != "win32":
            pytest.skip("junctions exist only on Windows")
        return make_junction
    return make_symlink


# ---------------------------------------------------------------- folders


@pytest.mark.parametrize(
    ("recursive", "expected"),
    [
        (
            False,
            [
                "2.parquet",
                "10.parquet",
                "a.parquet",
                "B.parquet",
                "data_2.parquet",
                "data_10.parquet",
                "x.PARQUET",
            ],
        ),
        (
            True,
            [
                "2.parquet",
                "10.parquet",
                "a.parquet",
                "B.parquet",
                "data_2.parquet",
                "data_10.parquet",
                "sub/z.parquet",
                "x.PARQUET",
            ],
        ),
    ],
)
def test_folder_follows_the_rules_in_natural_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recursive: bool, expected: list[str]
) -> None:
    """List ``.parquet`` files in any case, skip ``.`` and ``_``, numbers first.

    A relative folder gives absolute paths from the current folder.
    """
    for name in FOLDER_FILES:
        touch(tmp_path / "data" / name)
    monkeypatch.chdir(tmp_path)
    out = list_parquet_files("data", recursive=recursive)
    assert out == [Path.cwd() / "data" / name for name in expected]


def test_hidden_folders_on_the_way_are_skipped(tmp_path: Path) -> None:
    """Skip files below a folder whose name starts with ``.`` or ``_``."""
    touch(tmp_path / "sub" / "_inner" / "a.parquet")
    touch(tmp_path / "sub" / ".inner" / "b.parquet")
    touch(tmp_path / "sub" / "inner" / "c.parquet")
    assert list_parquet_files(tmp_path, recursive=True) == [tmp_path / "sub" / "inner" / "c.parquet"]


def test_order_by_component(tmp_path: Path) -> None:
    """Compare relative paths one component at a time."""
    for name in ["s10/a.parquet", "s2/b.parquet", "s2.parquet"]:
        touch(tmp_path / name)
    out = list_parquet_files(tmp_path, recursive=True)
    assert out == [tmp_path / "s2" / "b.parquet", tmp_path / "s2.parquet", tmp_path / "s10" / "a.parquet"]


def test_names_equal_without_case_are_ordered_by_path(tmp_path: Path) -> None:
    """Break a tie of names equal without case by the path itself."""
    touch(tmp_path / "a.parquet")
    if (tmp_path / "A.parquet").exists():
        pytest.skip("the file system ignores case")
    touch(tmp_path / "A.parquet")
    assert list_parquet_files(tmp_path) == [tmp_path / "A.parquet", tmp_path / "a.parquet"]


@pytest.mark.parametrize("names", [[], ["note.txt", "_a.parquet", ".b.parquet"]])
def test_folder_without_parquet_files_is_empty(tmp_path: Path, names: list[str]) -> None:
    """Give ``[]`` for a folder without Parquet files, not an error."""
    for name in names:
        touch(tmp_path / name)
    assert list_parquet_files(tmp_path, recursive=True) == []


def test_sequence_of_one_folder_is_the_folder(tmp_path: Path) -> None:
    """Treat a sequence holding one folder, given twice, as that folder."""
    a = touch(tmp_path / "d" / "a.parquet")
    assert list_parquet_files([tmp_path / "d", str(tmp_path / "d")]) == [a]


# ---------------------------------------------------------------- files


def test_one_file_whatever_its_extension(tmp_path: Path) -> None:
    """List one file as it is, whatever its name."""
    f = touch(tmp_path / "_x.bin")
    assert list_parquet_files(f) == [f]


def test_files_in_natural_order_from_common_parent(tmp_path: Path) -> None:
    """Order files by their paths from their common parent."""
    b10 = touch(tmp_path / "b10" / "x.parquet")
    b9 = touch(tmp_path / "b9" / "x.parquet")
    one = touch(tmp_path / "b9" / "1.csv")
    assert list_parquet_files([b10, str(b9), one]) == [one, b9, b10]


def test_files_given_twice_are_listed_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """List a file given in several spellings once, by its first spelling."""
    a = touch(tmp_path / "a.parquet")
    monkeypatch.chdir(tmp_path)
    paths: list[str | Path] = ["a.parquet", a, str(tmp_path / "." / "a.parquet")]
    if sys.platform == "win32":
        paths.append(str(a).upper())
    assert list_parquet_files(paths) == [Path.cwd() / "a.parquet"]


# ---------------------------------------------------------------- links


def build_linked_folder(root: Path, make_link: Callable[[Path, Path], None]) -> Path:
    """Build a folder with links outside, to an ancestor, and to a sibling.

    Parameters
    ----------
    root : Path
        Empty folder to build in.
    make_link : Callable[[Path, Path], None]
        Function making a link to a folder.

    Returns
    -------
    Path
        The folder ``data``, holding ``a.parquet``, ``sub/s.parquet``,
        ``ext`` (a link to ``other`` holding ``o.parquet``), ``loop`` (a link
        to ``data``), ``sub/up`` (a link to ``data``), and ``alias`` (a link
        to ``sub``).
    """
    data = root / "data"
    touch(data / "a.parquet")
    touch(data / "sub" / "s.parquet")
    touch(root / "other" / "o.parquet")
    make_link(data / "ext", root / "other")
    make_link(data / "loop", data)
    make_link(data / "sub" / "up", data)
    make_link(data / "alias", data / "sub")
    return data


def test_follow_links_reads_linked_folders_once(tmp_path: Path, make_link: Callable[[Path, Path], None]) -> None:
    """Read linked folders by the link's path, skip loops, list each file once.

    ``alias/s.parquet`` and ``sub/s.parquet`` are the same file; the first
    in the order is kept.
    """
    data = build_linked_folder(tmp_path, make_link)
    assert list_parquet_files(data, recursive=True) == [
        data / "a.parquet",
        data / "alias" / "s.parquet",
        data / "ext" / "o.parquet",
    ]


def test_no_follow_links_skips_linked_folders(tmp_path: Path, make_link: Callable[[Path, Path], None]) -> None:
    """Skip every link to a folder with ``follow_links=False``."""
    data = build_linked_folder(tmp_path, make_link)
    assert list_parquet_files(data, recursive=True, follow_links=False) == [
        data / "a.parquet",
        data / "sub" / "s.parquet",
    ]


def test_links_are_not_read_without_recursive(tmp_path: Path, make_link: Callable[[Path, Path], None]) -> None:
    """Look only at the files directly in the folder without ``recursive``."""
    data = build_linked_folder(tmp_path, make_link)
    assert list_parquet_files(data) == [data / "a.parquet"]


def test_folder_given_through_a_link_keeps_the_link(
    tmp_path: Path, make_link: Callable[[Path, Path], None]
) -> None:
    """List the files of a linked folder by the path given, not resolved."""
    touch(tmp_path / "real" / "data_10.parquet")
    touch(tmp_path / "real" / "data_2.parquet")
    make_link(tmp_path / "link", tmp_path / "real")
    out = list_parquet_files(tmp_path / "link")
    assert out == [tmp_path / "link" / "data_2.parquet", tmp_path / "link" / "data_10.parquet"]


# ---------------------------------------------------------------- errors


@pytest.mark.parametrize(
    ("paths", "kwargs", "error", "match"),
    [
        ([], {}, ValueError, "^paths must not be empty$"),
        ("", {}, ValueError, "^paths must not hold an empty string$"),
        ([""], {}, ValueError, "^paths must not hold an empty string$"),
        (b"a.parquet", {}, TypeError, "^paths must be a str, Path, or a sequence of them, got <class 'bytes'>$"),
        (123, {}, TypeError, "^paths must be a str, Path, or a sequence of them, got <class 'int'>$"),
        ((p for p in ["a"]), {}, TypeError, "^paths must be a str, Path, or a sequence of them"),
        ([123], {}, TypeError, "^paths must hold only str or Path, got <class 'int'>$"),
        ("a.parquet", {"recursive": 1}, TypeError, "^recursive must be a bool, got <class 'int'>$"),
        ("a.parquet", {"follow_links": "yes"}, TypeError, "^follow_links must be a bool, got <class 'str'>$"),
    ],
)
def test_empty_and_wrongly_typed_arguments_are_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    paths: object,
    kwargs: dict[str, object],
    error: type[Exception],
    match: str,
) -> None:
    """Reject empty and wrongly typed arguments with their messages."""
    touch(tmp_path / "a.parquet")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(error, match=match):
        list_parquet_files(paths, **kwargs)  # type: ignore[arg-type]


def test_missing_path(tmp_path: Path) -> None:
    """Raise FileNotFoundError naming the missing path as given."""
    a = touch(tmp_path / "a.parquet")
    with pytest.raises(FileNotFoundError, match="^No such file or directory: .*missing.parquet$"):
        list_parquet_files([a, tmp_path / "missing.parquet"])


@pytest.mark.parametrize("second", ["d2", "d1/a.parquet"])
def test_folder_must_be_alone(tmp_path: Path, second: str) -> None:
    """Reject a folder among other paths."""
    touch(tmp_path / "d1" / "a.parquet")
    touch(tmp_path / "d2" / "b.parquet")
    with pytest.raises(ValueError, match=r"^a folder must be the only path, got folders \[.*d1.*\] among 2 paths"):
        list_parquet_files([tmp_path / "d1", tmp_path / second])
