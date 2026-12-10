# polars-helpers

Small helpers for polars `DataFrame` / `LazyFrame`, for Python code that uses polars, imported as `plh`.

## Quickstart

```sh
# Install
uv add "polars-helpers @ git+https://github.com/ribuka/polars-helpers.git"
```

```python
import polars_helpers as plh

# Join like pandas.merge
merged = plh.merge(left, right, on=["id"], how="left")
# (rows, columns), without collecting a LazyFrame
n_rows, n_cols = plh.get_shape(lazy_frame)
```

## Docs

- [Behavior of every helper](docs/behavior.md): `DataFrame` or `LazyFrame`, collecting, and `verbose`

## API

See the docstrings for arguments and details.

| Name | Description |
|---|---|
| [`merge`](docs/merge.md) | Join two frames like `pandas.merge`, with coalesced keys, an indicator column, and a deterministic row order. |
| [`merge_on_disk`](docs/merge_on_disk.md) | `merge` with little memory, keeping the intermediate data and the result on disk. |
| [`flag_duplicates_on_disk`](docs/flag_duplicates_on_disk.md) | Flag the rows whose values of some columns are those of another row, with little memory, on disk. |
| [`HOW`](docs/merge.md) | The join strategies `merge` accepts. |
| [`VALIDATE`](docs/merge.md) | The key relations `merge` and `merge_on_disk` can check with `validate`. |
| [`scan_parquet_relaxed`](docs/scan_parquet_relaxed.md) | Stack Parquet files whose columns and types differ, with little memory. |
| [`get_relaxed_schema` / `RelaxedSchema`](docs/get_relaxed_schema.md) | The schema `scan_parquet_relaxed` gives, without reading the data. |
| [`get_common_dtype`](docs/get_common_dtype.md) | The type that `vertical_relaxed` gives columns of some types. |
| [`get_shape`](docs/get_shape.md) | `(rows, columns)`. |
| [`get_columns`](docs/get_columns.md) | Column names. |
| [`get_schema`](docs/get_schema.md) | `pl.Schema`, optionally limited to some columns. |
| [`get_numeric_columns`](docs/get_numeric_columns.md) | Names of the numeric columns. |
| [`get_unique_values`](docs/get_unique_values.md) | Distinct non-null values of a column, sorted. |
| [`get_value_counts`](docs/get_value_counts.md) | Count of each distinct value of a column. |
| [`read_csv` / `scan_csv`](docs/read_csv.md) | `pl.read_csv` / `pl.scan_csv` that skip metadata lines above the header. |
| [`drop_all_null_columns`](docs/drop_all_null_columns.md) | Drop columns that are (almost) entirely missing. |
| [`drop_nested_type_columns`](docs/drop_nested_type_columns.md) | Drop List, Array, and Struct columns. |
| [`safe_write_csv`](docs/safe_write_csv.md) | Write a CSV after dropping nested-typed columns. |
