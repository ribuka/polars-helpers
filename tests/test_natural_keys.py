"""Tests for natural sort keys."""

import sys

import pytest

from polars_helpers.utils import natural_keys


def test_natural_keys_orders_embedded_numbers_numerically() -> None:
    """Place ``item-2`` before ``item-10``."""
    values = ["item-10", "item-2", "item-1", "item-20"]

    assert sorted(values, key=natural_keys) == ["item-1", "item-2", "item-10", "item-20"]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("a12b3", ["a", 12, "b", 3, ""]),
        ("plain", ["plain"]),
        ("第１回", ["第", 1, "回"]),
        ("10²", ["", 10, "²"]),
        ("a_1²", ["a_", 1, "²"]),
        ("①", ["①"]),
        (7, ["", 7, ""]),
        (-1, ["", -1, ""]),
        (True, ["True"]),
    ],
)
def test_natural_keys_splits_text_and_digits(
    value: int | str | bool,
    expected: list[int | str],
) -> None:
    """Split text into text and integer fragments; keep ints and stringify bools.

    Digit-like characters that are not decimal digits, such as ``²`` and
    ``①``, stay text.
    """
    assert natural_keys(value) == expected


@pytest.mark.parametrize("limit", [0, 640, 4300])
def test_natural_keys_reads_runs_of_any_length(limit: int) -> None:
    """Convert runs longer than the int string limit, whatever it is set to."""
    previous = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(limit)
    try:
        assert sorted(["1" * 5000, "9" * 4999], key=natural_keys) == ["9" * 4999, "1" * 5000]
        assert natural_keys("1" * 5000)[1] == (10**5000 - 1) // 9
        assert natural_keys("x" + "0" * 700 + "12") == ["x", 12, ""]
    finally:
        sys.set_int_max_str_digits(previous)


def test_natural_keys_sorts_ints_by_value() -> None:
    """Keep the numeric order of integers, negatives included."""
    assert sorted([10, 2, -1, -10], key=natural_keys) == [-10, -1, 2, 10]


def test_natural_keys_sorts_ints_with_strings() -> None:
    """Sort integers together with strings as their decimal text."""
    assert sorted([10, "item2", 2], key=natural_keys) == [2, 10, "item2"]
    assert sorted(["a", 7], key=natural_keys) == [7, "a"]
    assert sorted(["3x", 7, "1"], key=natural_keys) == ["1", "3x", 7]
