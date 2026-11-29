"""Find the type that stacking columns of different types gives."""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl


def _as_instance(dtype: object) -> pl.DataType:
    """Turn a type given by the caller into a type instance.

    Parameters
    ----------
    dtype : object
        A ``pl.DataType`` instance, or a ``pl.DataType`` class such as
        ``pl.Int64``.

    Returns
    -------
    pl.DataType
        The type as an instance.

    Raises
    ------
    TypeError
        If ``dtype`` is neither.
    """
    if isinstance(dtype, pl.DataType):
        return dtype
    if isinstance(dtype, type) and issubclass(dtype, pl.DataType):
        return pl.Schema({"": dtype})[""]
    raise TypeError(f"dtypes must hold only polars data types, got {dtype!r}")


def get_common_dtype(dtypes: Sequence[pl.DataType]) -> pl.DataType:
    """Get the type that ``pl.concat(how="vertical_relaxed")`` gives.

    The types are folded from the first: each next type that is not the same
    as the type so far (by ``DataType.is_``) is combined with it by
    stacking two empty frames with ``vertical_relaxed``. When there is one
    type, or every type is the same, nothing is stacked.

    Parameters
    ----------
    dtypes : Sequence[pl.DataType]
        Types to combine, at least one. Instances (``pl.Int64()``) and
        classes (``pl.Int64``) are accepted, like in a polars schema.

    Returns
    -------
    pl.DataType
        The common type, always an instance.

    Raises
    ------
    TypeError
        If ``dtypes`` is a ``str``, not a sequence (a generator, for
        example), or holds an item that is not a polars data type.
    ValueError
        If ``dtypes`` is empty, or the types have no common type; then the
        polars exception is its ``__cause__``.

    Examples
    --------
    >>> get_common_dtype([pl.Int32, pl.Float32])
    Float64
    """
    if isinstance(dtypes, str) or not isinstance(dtypes, Sequence):
        raise TypeError(f"dtypes must be a sequence of polars data types, got {type(dtypes)}")
    items = [_as_instance(dtype) for dtype in dtypes]
    if not items:
        raise ValueError("dtypes must not be empty")
    dtype = items[0]
    for other in items[1:]:
        if other.is_(dtype):
            continue
        try:
            dtype = pl.concat(
                [pl.DataFrame(schema={"": dtype}), pl.DataFrame(schema={"": other})],
                how="vertical_relaxed",
            ).schema[""]
        except pl.exceptions.PolarsError as e:
            raise ValueError(f"dtypes have no common type: {dtype} and {other}") from e
    return dtype
