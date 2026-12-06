# `flag_duplicates_on_disk`

Add a Boolean column that tells, for each row, whether its values of some
columns (`subset`) are those of another row, with little memory: the flags are
computed with the intermediate data on disk, the result is written to Parquet
files, and a `pl.LazyFrame` that reads them is returned.

It accepts only `pl.LazyFrame` and always returns a `pl.LazyFrame`, like
[`merge_on_disk`](merge_on_disk.md). See the docstring for every argument.

## Try it

```python
import tempfile
from pathlib import Path

import polars as pl
import polars_helpers as plh

folder = Path(tempfile.mkdtemp())
pl.DataFrame(
    {
        "id": [1, 2, 1, 3, 2, 1],
        "day": ["mon", "mon", "mon", "tue", "tue", "wed"],
        "score": [10, 20, 11, 30, 21, 12],
    }
).write_parquet(folder / "scores.parquet")

frame = pl.scan_parquet(folder / "scores.parquet")

out = plh.flag_duplicates_on_disk(frame, subset=["id", "day"])
for row in out.collect().to_dicts():
    print(row)
```

```text
{'id': 1, 'day': 'mon', 'score': 10, '_duplicated': True}
{'id': 2, 'day': 'mon', 'score': 20, '_duplicated': False}
{'id': 1, 'day': 'mon', 'score': 11, '_duplicated': True}
{'id': 3, 'day': 'tue', 'score': 30, '_duplicated': False}
{'id': 2, 'day': 'tue', 'score': 21, '_duplicated': False}
{'id': 1, 'day': 'wed', 'score': 12, '_duplicated': False}
```

The result is every column of `frame`, in the same order and with the same
types, followed by the flag column (`name`, `"_duplicated"` by default), with
the rows in the order of `frame`. A row is `True` when its `subset` values are
those of another row: **every** row of such a group is `True`, its first row
included. `subset` is one column name, a list of names, or `None` (the
default) for every column.

The result is the same as `pl.struct(subset).is_duplicated()` computed in
memory:

```python
same = frame.with_columns(pl.struct(["id", "day"]).is_duplicated().alias("_duplicated")).collect()
print(out.collect().equals(same))
```

```text
True
```

## Null, NaN, and `-0.0`

As with `is_duplicated`, null is a value like any other: rows with null in the
same `subset` columns and equal other values are duplicated. NaN equals NaN,
and `0.0` equals `-0.0`:

```python
values = pl.LazyFrame({"x": [0.0, -0.0, float("nan"), float("nan"), None, None, 1.0]})
print(plh.flag_duplicates_on_disk(values, subset="x").collect().get_column("_duplicated").to_list())
```

```text
[True, True, True, True, True, True, False]
```

## Counting the duplicated rows

The result holds only the flags. Count the duplicated rows from it, or keep
them with a filter:

```python
print(out.select(pl.col("_duplicated").sum()).collect().item())
print(out.filter(pl.col("_duplicated")).select("id", "day", "score").collect().rows())
```

```text
2
[(1, 'mon', 10), (1, 'mon', 11)]
```

`verbose=True` prints, once the result is written, the rows, the duplicated
rows, and the groups of values that two or more rows share:

```python
out = plh.flag_duplicates_on_disk(frame, subset="id", name="id_repeats", verbose=True)
print(out.collect_schema().names())
```

```text
rows: 6, duplicated rows: 5, duplicated groups: 2
['id', 'day', 'score', 'id_repeats']
```

## The work is done in the call

The flags are computed and the result is written **before**
`flag_duplicates_on_disk` returns. A `select` or `filter` on the returned frame
applies when the result files are read; it does not make the work cheaper. To
do less, narrow `frame` first.

`frame` is copied to Parquet first. Only its `subset` columns are numbered and
split on disk by their hash into `buckets` parts, and each part is flagged in
memory; equal values are always in the same part. The rows of the copy are
then read back a range at a time, given their flags, and written to the
result.

## Where the result is written, and how long it stays

By default, in the user cache directory of the OS, the same directory as
[`merge_on_disk`](merge_on_disk.md) and
[`scan_parquet_relaxed`](scan_parquet_relaxed.md) use
(`%LOCALAPPDATA%\polars-helpers\cache\` on Windows,
`~/Library/Caches/polars-helpers/` on macOS, and `$XDG_CACHE_HOME/polars-helpers/`
or `~/.cache/polars-helpers/` elsewhere). The temporary directory of the OS is
never used. These files are deleted when the process exits normally, so use
the returned frame within the process that made it.

Pass `directory=` to write somewhere else, for example the cache directory of
your application. Each call writes files named `duplicates-<id>-00000.parquet`,
... with an id of its own, works in `duplicates-<id>-work/` in the same
directory, which is deleted before the call returns, and leaves the other files
of the directory alone. With `directory=`, the files are kept after the process
exits, unless `delete_on_exit=True`:

```python
results = folder / "results"
out = plh.flag_duplicates_on_disk(frame, subset=["id", "day"], directory=results)
names = [p.name for p in results.iterdir()]
print(all(name.startswith("duplicates-") and name.endswith(".parquet") for name in names))
print(pl.read_parquet(results).height)
```

```text
True
6
```

`delete_on_exit=False` keeps the result files of the default directory too.
Nothing else deletes them then, so delete them yourself when you are done.

If a process is killed before it deletes its files, a later call of
`flag_duplicates_on_disk`, `merge_on_disk`, or `scan_parquet_relaxed` on the
same directory deletes them.

## `buckets`

The `subset` columns are split into `buckets` parts (16 by default) by their
hash, and the parts are flagged one at a time; the memory of the flagging is
that of one part. `buckets=1` takes the same steps on disk with one part, so
it holds every `subset` value at once; it gives the same result:

```python
out = plh.flag_duplicates_on_disk(frame, subset=["id", "day"], buckets=1)
print(out.select("_duplicated").collect().get_column("_duplicated").to_list())
```

```text
[True, False, True, False, False, False]
```

## Choices made

- **Every row of a group is flagged**, its first row included, as with
  `is_duplicated`. There is no `keep="first"` / `"last"`, no way to drop the
  duplicated rows, and no column of group sizes.
- **Null, NaN, and `-0.0`** are compared as `is_duplicated` compares them (see
  above), so the flags never depend on `buckets`: polars hashes equal values,
  null, NaN, and `-0.0` included, alike, and equal values always share a
  bucket.
- **The result is the whole frame with the flag**, written to Parquet and
  read back as a `LazyFrame`, like `merge_on_disk`, so that it can be
  filtered, plotted, or shown as is. The number of groups is not returned;
  `verbose=True` prints it, and the number of duplicated rows is cheap to
  count from the result.
- **LazyFrames only**, like `merge_on_disk`: the input is always copied to
  disk, so accepting a `DataFrame` would save nothing.
- **`buckets=1` takes the disk steps too.** Flagging in one go with
  `is_duplicated` holds every `subset` value in memory, which this function is
  there to avoid.
- **Only the `subset` columns are split into buckets**; the other columns are
  only read back from the copy, which saves disk and time.
- **Files go to `directory`**, the working files included, never to the
  temporary directory of the OS, and they are managed like those of
  `merge_on_disk`.
- **Time is not a goal.** Flagging on disk is slower than in memory (7.2-7.4 s
  against about 4.1-4.5 s in memory for 24 million rows below); a peak memory
  that does not grow with the rows comes first.

## Things to know

- **Disk.** The call holds, at its peak, a copy of `frame`, a copy of the
  `subset` columns and their split into buckets, the flags, and the result
  (about the size of `frame`), as Parquet: a little more than twice `frame`.
  A write fails when the disk is full. The working files are deleted before
  the call returns, and everything the call wrote is deleted when it fails.
- **Memory.** Collecting the whole returned frame loads the result into
  memory like any collect. For a large result, aggregate it, filter it, or
  write it with a `sink_*` method. Inside the call, the rows are read back
  about 1 GiB at a time, as `estimated_size()` measures it; the size of a row
  is measured on the first 10,000 rows, so data whose later rows are much
  larger can go beyond it. The `subset` columns of one bucket are held in
  memory at once, so values that very many rows share (for example, every row
  with the same values) all go to one bucket, and the memory then grows with
  the number of rows.
- **Measured.** On a 12-thread Windows 11 machine with 31 GiB of memory, a
  frame of 52 columns (an Int64 and a String `subset`, and 50 Float64 columns)
  where half the rows are duplicated took, with `buckets=16`, a peak of
  2.1-2.4 GiB in 1.9-2.0 s for 6 million rows and 2.5-2.7 GiB in 7.2-7.4 s for
  24 million rows. Flagging the same frame with `pl.struct(subset).is_duplicated()`
  and the streaming engine took a peak of 3.6 GiB and 13.6 GiB.
- **Rows.** `frame` can have at most `2**32 - 1` rows, because the rows are
  numbered with `pl.get_index_type()`, which is `UInt32` in the default polars
  runtime. A larger frame fails inside polars, sometimes with a panic that is
  not a subclass of `Exception`. With polars installed as `polars[rt64]`, the
  row numbers are `UInt64` and the limit does not apply.
- **LazyFrames only.** Pass `df.lazy()` for a `DataFrame`; anything else
  raises a `TypeError`.
- **Checks.** A bad argument (`subset`, `name`, `buckets`, `directory`), a
  missing column, or a `subset` type that polars cannot hash or compare
  raises before anything is written. `name` must not be a column of `frame`.
