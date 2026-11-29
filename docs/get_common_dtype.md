# `get_common_dtype`

Get the type that stacking columns of these types with
`pl.concat(..., how="vertical_relaxed")` gives, without building any data.
It is the rule [`scan_parquet_relaxed`](scan_parquet_relaxed.md) and
[`get_relaxed_schema`](get_relaxed_schema.md) use for a column whose type
differs between files.

## Try it

Types can be given as classes (`pl.Int32`) or instances (`pl.Int32()`); the
result is always an instance.

```python
import polars as pl
import polars_helpers as plh

print(plh.get_common_dtype([pl.Int32, pl.Float32]))
print(plh.get_common_dtype([pl.Int8(), pl.Int16(), pl.Int8()]))
print(plh.get_common_dtype([pl.Date]))
```

```text
Float64
Int16
Date
```

The types are folded from the first, and a type that is the same as the type
so far is skipped, so one type, or many of the same type, costs nothing.

## No common type

When the types have no common type, a `ValueError` names the two types that
clash. The polars exception is its `__cause__`.

```python
try:
    plh.get_common_dtype([pl.Boolean, pl.Date])
except ValueError as e:
    print(e)
    print(isinstance(e.__cause__, pl.exceptions.PolarsError))
```

```text
dtypes have no common type: Boolean and Date
True
```

At least one type is needed: an empty sequence raises `ValueError`, and
anything other than a sequence of polars data types raises `TypeError`.
