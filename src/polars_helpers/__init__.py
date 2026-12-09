"""Small helpers for polars DataFrames and LazyFrames.

Use it as ``import polars_helpers as plh``.

Each public name is imported from its module when it is first used, so that
``import polars_helpers`` and ``import polars_helpers.utils`` do not import
polars.
"""

from __future__ import annotations

import importlib
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .cleaning import drop_all_null_columns, drop_nested_type_columns
    from .dtypes import get_common_dtype
    from .flag_duplicates_on_disk import flag_duplicates_on_disk
    from .info import (
        get_columns,
        get_numeric_columns,
        get_schema,
        get_shape,
        get_unique_values,
        get_value_counts,
    )
    from .io import read_csv, safe_write_csv, scan_csv
    from .merge import HOW, VALIDATE, merge
    from .merge_on_disk import merge_on_disk
    from .parquet import RelaxedSchema, get_relaxed_schema, scan_parquet_relaxed

# Module defining each public name.
_MODULES = {
    "HOW": "merge",
    "VALIDATE": "merge",
    "RelaxedSchema": "parquet",
    "drop_all_null_columns": "cleaning",
    "drop_nested_type_columns": "cleaning",
    "flag_duplicates_on_disk": "flag_duplicates_on_disk",
    "get_columns": "info",
    "get_common_dtype": "dtypes",
    "get_numeric_columns": "info",
    "get_relaxed_schema": "parquet",
    "get_schema": "info",
    "get_shape": "info",
    "get_unique_values": "info",
    "get_value_counts": "info",
    "merge": "merge",
    "merge_on_disk": "merge_on_disk",
    "read_csv": "io",
    "safe_write_csv": "io",
    "scan_csv": "io",
    "scan_parquet_relaxed": "parquet",
}

__all__ = [
    "HOW",
    "VALIDATE",
    "RelaxedSchema",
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


def __getattr__(name: str) -> object:
    """Import a public name from its module when it is first used.

    Parameters
    ----------
    name : str
        Name looked up on the package.

    Returns
    -------
    object
        The public name.

    Raises
    ------
    AttributeError
        If ``name`` is not a public name.
    """
    module = _MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    importlib.import_module(f".{module}", __name__)
    # Importing a module sets it as an attribute of the package, hiding a
    # public name of the same name (``merge``); bind every public name whose
    # module is now imported, including the modules it imported.
    for public, defining in _MODULES.items():
        loaded = sys.modules.get(f"{__name__}.{defining}")
        if loaded is not None:
            globals()[public] = getattr(loaded, public)
    return globals()[name]


def __dir__() -> list[str]:
    """List the names of the package, including every public name.

    Returns
    -------
    list[str]
        The names, sorted.
    """
    return sorted(set(globals()) | set(__all__))
