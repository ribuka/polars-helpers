# Behavior of every helper

What every helper of `polars_helpers` does the same way.

- **`DataFrame` or `LazyFrame`.** Helpers accept both `pl.DataFrame` and
  `pl.LazyFrame` where they can, and return the same kind they were given.
  [`merge_on_disk`](merge_on_disk.md) and
  [`flag_duplicates_on_disk`](flag_duplicates_on_disk.md) are the exceptions;
  their pages say what they accept and return.
- **No collect for metadata.** A `LazyFrame` is never collected just to read
  its schema or shape.
- **Quiet by default.** Nothing is printed unless `verbose=True` is passed.

```python
import polars as pl
import polars_helpers as plh

df = pl.DataFrame({"id": [1, 2], "tags": [["a"], ["b", "c"]]})
# The same kind comes back, and nothing is printed without verbose=True.
print(type(plh.drop_nested_type_columns(df)).__name__)
print(type(plh.drop_nested_type_columns(df.lazy())).__name__)
```

```text
DataFrame
LazyFrame
```
