# Writing tests for polars-helpers

Follow [common/testing.md](common/testing.md) first; this file adds what is specific to polars-helpers.

## Shared setup

- `isolated_cache` (`tests/conftest.py`, autouse) points the cache folders the disk helpers use by default into a temporary folder, for every test and the child processes it starts.
- `tests/helpers.py` starts child processes for the tests of the disk helpers (a child that the parent lets exit or kills); use it instead of writing another one.

## Edge cases of this package

Add these to the checklist of common/testing.md when the code handles them:

- Both a `pl.DataFrame` and a `pl.LazyFrame` as input, and the kind of frame returned.
- A `LazyFrame` that must not be collected to read its schema or shape.
- An empty frame, and a frame with no columns.
- Null values, and columns that are null in every row.
- Nested types (List, Array, Struct).

## Lowest versions

- The CI `test-lowest` job runs the tests with the lowest Python and polars that `pyproject.toml` allows; a test that passes only on a newer polars fails there.
