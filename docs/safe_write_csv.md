# `safe_write_csv`

Write a `DataFrame` or a `LazyFrame` to CSV after dropping the `List`, `Array`,
and `Struct` columns, which polars would otherwise refuse to write.

## Try it

```python
import tempfile
from pathlib import Path

import polars as pl
import polars_helpers as plh

df = pl.DataFrame({"id": [1, 2], "tags": [["a", "b"], ["c"]], "name": ["first", "second"]})

path = Path(tempfile.mkdtemp()) / "out.csv"
plh.safe_write_csv(df, path)
print(path.read_text(encoding="utf-8"))
```

```text
id,name
1,first
2,second
```

`df.write_csv(path)` would raise an error because of the `tags` column.

## Writing a `LazyFrame`

```python
# Reads and writes the same file, without loading the whole file into memory.
lf = pl.scan_csv(path).with_columns(pl.col("name").str.to_uppercase())
plh.safe_write_csv(lf, path)
print(path.read_text(encoding="utf-8"))
```

```text
id,name
1,FIRST
2,SECOND
```

## Seeing what was dropped

`verbose=True` prints the dropped columns and then the destination, as
`drop_cols = ['tags']` and `Written csv to <file_path>`.

```python
plh.safe_write_csv(df, path, verbose=True)
```

## Things to know

- **The data in nested columns is lost** without a warning, unless
  `verbose=True`. To keep it, flatten those columns first (see
  [`drop_nested_type_columns`](drop_nested_type_columns.md)).
- **A `LazyFrame` is written without loading the whole frame into memory.** The
  rows go to a temporary file in the folder of `file_path`, which replaces
  `file_path` when it is complete.
  - Until then, the disk needs free space for the temporary file.
  - The folder must be writable, and the file must be replaceable: a single file
    mounted into a container (`docker run -v ./out.csv:/app/out.csv`) is not.
  - When writing fails, an existing file stays as it was.
  - A pipe or a device is written to directly.
- An existing file at `file_path` is overwritten.
- Other options (separator, date format, ...) are not available. When you need
  them:
  - For a `DataFrame`, call
    `plh.drop_nested_type_columns(df).write_csv(path, ...)`.
  - For a `LazyFrame`, call
    `plh.drop_nested_type_columns(lf).sink_csv(path, ...)`. **Never give it a
    `path` that `lf` reads**: the data is lost without an error.
