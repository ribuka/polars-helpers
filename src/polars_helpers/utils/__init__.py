"""Helpers that do not depend on polars."""

from .csv_header import detect_csv_skip_lines
from .natural_keys import natural_keys
from .parquet_files import list_parquet_files

__all__ = ["detect_csv_skip_lines", "list_parquet_files", "natural_keys"]
