"""Tests for ``get_common_dtype``."""

import polars as pl
import pytest

import polars_helpers as plh


def test_classes_and_instances() -> None:
    """Accept classes and instances, and return an instance."""
    out = plh.get_common_dtype([pl.Int32, pl.Float32])
    assert out == pl.Float64()
    assert isinstance(out, pl.DataType)
    assert plh.get_common_dtype([pl.Int32(), pl.Float32(), pl.Float64()]) == pl.Float64()
    single = plh.get_common_dtype([pl.Int64])
    assert isinstance(single, pl.DataType)
    assert single == pl.Int64()


@pytest.mark.parametrize(
    "dtypes",
    [
        [pl.Int8(), pl.UInt16()],
        [pl.Int32(), pl.Float32()],
        [pl.Int64(), pl.String()],
        [pl.Null(), pl.Date()],
        [pl.Date(), pl.Datetime("ms")],
        [pl.Datetime("ms", "UTC"), pl.Datetime("us", "UTC")],
        [pl.List(pl.Int32()), pl.List(pl.Float64())],
        [pl.Int8(), pl.Int16(), pl.Float32(), pl.Int8()],
    ],
    ids=str,
)
def test_matches_vertical_relaxed(dtypes: list[pl.DataType]) -> None:
    """Give the type that stacking with ``vertical_relaxed`` gives."""
    frames = [pl.DataFrame(schema={"c": dtype}) for dtype in dtypes]
    expected = pl.concat(frames, how="vertical_relaxed").schema["c"]
    assert plh.get_common_dtype(dtypes) == expected


def test_same_types_skip_concat(monkeypatch: pytest.MonkeyPatch) -> None:
    """Find the type without ``pl.concat`` when there is one type."""
    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("pl.concat was called")

    monkeypatch.setattr(pl, "concat", fail)
    assert plh.get_common_dtype([pl.Int64]) == pl.Int64()
    assert plh.get_common_dtype([pl.Datetime("ms", "UTC")] * 3) == pl.Datetime("ms", "UTC")


def test_an_empty_sequence_is_rejected() -> None:
    """Reject an empty sequence."""
    with pytest.raises(ValueError, match="must not be empty"):
        plh.get_common_dtype([])


@pytest.mark.parametrize(
    "dtypes",
    ["Int64", (d for d in [pl.Int64]), [1], [pl.Int64, "Int64"], pl.Int64],
    ids=["str", "generator", "int item", "str item", "single type"],
)
def test_what_is_not_a_sequence_of_dtypes_is_rejected(dtypes: object) -> None:
    """Reject what is not a sequence of polars data types."""
    with pytest.raises(TypeError):
        plh.get_common_dtype(dtypes)  # type: ignore[arg-type]


def test_no_common_type() -> None:
    """Name both types and keep the polars exception as the cause."""
    with pytest.raises(ValueError) as info:
        plh.get_common_dtype([pl.Boolean, pl.Date])
    assert str(info.value) == "dtypes have no common type: Boolean and Date"
    assert isinstance(info.value.__cause__, pl.exceptions.PolarsError)


def test_no_common_type_names_the_folded_type() -> None:
    """Name the type folded so far, not only the first one."""
    utc = [pl.Datetime("us", "UTC"), pl.Datetime("ms", "UTC")]
    folded = plh.get_common_dtype(utc)
    assert not folded.is_(utc[0])
    tokyo = pl.Datetime("us", "Asia/Tokyo")
    with pytest.raises(ValueError) as info:
        plh.get_common_dtype([*utc, tokyo])
    assert str(info.value) == f"dtypes have no common type: {folded} and {tokyo}"
