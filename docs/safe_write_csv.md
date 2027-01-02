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
# lf reads the file that it is written back to.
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
  - The disk needs free space for the temporary file until then.
  - When the writing fails, an existing file stays as it was.
  - The new file keeps the group and permissions of an existing one, but belongs
    to the user who runs the code. It raises an error when that user may not
    give a file to the group.
  - It raises an error when the folder is not writable, or when `file_path` is
    a single file mounted into a container
    (`docker run -v ./out.csv:/app/out.csv`), which cannot be replaced.
- An existing file at `file_path` is overwritten.
- `file_path` can be a named pipe or a device, which is written to directly.
- Other options (separator, date format, ...) are not available; call
  `write_csv`, or `sink_csv` for a `LazyFrame`, yourself, as below, when you
  need them.
  - **Never give `sink_csv` the path of a file that the `LazyFrame` reads**: the
    data is lost without an error.
  - For a named pipe, give them the opened file: polars opens a path twice, and
    can wait forever for a reader that left after the first time.

```python
# For a LazyFrame, to another file than the one it reads:
flat_lf = plh.drop_nested_type_columns(lf)
flat_lf.sink_csv(path.with_name("other.csv"), separator=";")

# For a DataFrame:
flat = plh.drop_nested_type_columns(df)
flat.write_csv(path, separator=";")

# For a named pipe:
with open(path, "wb") as file:
    flat.write_csv(file, separator=";")
```
