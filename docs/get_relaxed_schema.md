# `get_relaxed_schema` / `RelaxedSchema`

Get the schema that [`scan_parquet_relaxed`](scan_parquet_relaxed.md) would
give for the same files, without reading their data and without writing
anything.

Only the metadata of the files is read, one file at a time. The files are
listed, deduplicated, and ordered as `scan_parquet_relaxed` does, and each
column gets the type that `vertical_relaxed` gives it, by the same rule
([`get_common_dtype`](get_common_dtype.md)).

## Try it

Write three small Parquet files to a temporary folder, where the type of `x`
differs between them.

```python
import tempfile
from pathlib import Path

import polars as pl
import polars_helpers as plh

folder = Path(tempfile.mkdtemp())
pl.DataFrame({"x": [1, 2]}, schema={"x": pl.Int32}).with_columns(
    label=pl.lit("a")
).write_parquet(folder / "data_1.parquet")
pl.DataFrame({"x": [0.5]}, schema={"x": pl.Float32}).write_parquet(folder / "data_2.parquet")
pl.DataFrame({"x": [1.5, 2.5, 3.5]}).write_parquet(folder / "data_10.parquet")

relaxed = plh.get_relaxed_schema(folder)
print({name: str(dtype) for name, dtype in relaxed.schema.items()})
print([f.name for f in relaxed.files])
print(relaxed.rows)
print({name: [str(d) for d in types] for name, types in relaxed.variants.items()})
```

```text
{'x': 'Float64', 'label': 'String'}
['data_1.parquet', 'data_2.parquet', 'data_10.parquet']
[2, 1, 3]
{'x': ['Int32', 'Float32', 'Float64']}
```

The result is a frozen dataclass, `RelaxedSchema`:

- `schema`: the columns in the order they first appear, with their common
  types.
- `files`: the resolved files, in the order they are stacked.
- `rows`: the number of rows of each file, in the order of `files`.
- `variants`: only the columns whose type differs between files, with every
  type they have in the files, in the order the types first appear. A type
  equal to the common type so far (`Float64` above) is still listed.

## The same schema as `scan_parquet_relaxed`

`schema` is what `scan_parquet_relaxed(paths, recursive=...)` returns as its
`collect_schema()`, but no part is written:

```python
lf = plh.scan_parquet_relaxed(folder)
print(lf.collect_schema() == relaxed.schema)
```

```text
True
```

`paths`, `recursive`, and `follow_links` mean the same as for `scan_parquet_relaxed`, and so do
the errors: a column without a common type, for example datetimes of
different time zones, raises a `ValueError` naming the column and the files.
