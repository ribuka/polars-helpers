"""Tests for the public API of ``polars_helpers``."""

import subprocess
import sys

import pytest

import polars_helpers as plh


def test_public_api_exports_every_name() -> None:
    """Expose every name listed in ``__all__`` and nothing else by design."""
    assert sorted(plh.__all__) == [
        "HOW",
        "RelaxedSchema",
        "VALIDATE",
        "drop_all_null_columns",
        "drop_nested_type_columns",
        "flag_duplicates_on_disk",
        "get_columns",
        "get_common_dtype",
        "get_numeric_columns",
        "get_relaxed_schema",
        "get_schema",
        "get_shape",
        "get_unique_values",
        "get_value_counts",
        "merge",
        "merge_on_disk",
        "read_csv",
        "safe_write_csv",
        "scan_csv",
        "scan_parquet_relaxed",
    ]
    for name in plh.__all__:
        assert hasattr(plh, name)


def test_natural_keys_is_not_top_level() -> None:
    """Keep ``natural_keys`` under ``polars_helpers.utils`` only."""
    assert not hasattr(plh, "natural_keys")


def test_list_parquet_files_is_not_top_level() -> None:
    """Keep ``list_parquet_files`` under ``polars_helpers.utils`` only."""
    from polars_helpers import utils

    assert "list_parquet_files" in utils.__all__
    assert not hasattr(plh, "list_parquet_files")


def test_unknown_name_raises_attribute_error() -> None:
    """Raise AttributeError naming a name that is not public."""
    with pytest.raises(AttributeError, match="module 'polars_helpers' has no attribute 'missing'"):
        plh.missing  # noqa: B018 - the lookup is what is checked


def test_dir_lists_every_public_name() -> None:
    """List every name of ``__all__`` in ``dir()``, before any is used."""
    assert set(plh.__all__) <= set(dir(plh))


def test_import_does_not_import_polars() -> None:
    """Import polars only when a public name of the top level is first used."""
    code = (
        "import sys\n"
        "import polars_helpers, polars_helpers.utils\n"
        "from polars_helpers.utils import list_parquet_files, natural_keys, detect_csv_skip_lines\n"
        "print('polars' in sys.modules)\n"
        "polars_helpers.merge\n"
        "print('polars' in sys.modules)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "True"]


@pytest.mark.parametrize(
    "first",
    [
        "plh.flag_duplicates_on_disk",
        "import polars_helpers.merge, polars_helpers.merge_on_disk, polars_helpers.flag_duplicates_on_disk",
        "from polars_helpers.merge import HOW",
        "from polars_helpers.flag_duplicates_on_disk import flag_duplicates_on_disk",
    ],
)
def test_names_sharing_a_module_name_are_the_public_names(first: str) -> None:
    """Give the function, not the module, for names that are also module names.

    Importing the module ``merge`` sets it on the package under that name;
    the function ``merge`` stays there whatever imported the module first.
    """
    code = (
        "import types\n"
        "import polars_helpers as plh\n"
        f"{first}\n"
        "from polars_helpers import merge\n"
        "names = ['flag_duplicates_on_disk', 'merge_on_disk', 'merge']\n"
        "print([isinstance(getattr(plh, n), types.ModuleType) for n in names], callable(merge))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[False, False, False] True"
