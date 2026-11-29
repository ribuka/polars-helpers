"""Natural (human) sort key generation."""

from __future__ import annotations

import re
import sys

_DIGIT_RUNS = re.compile(r"(\d+)")

# Longest run converted by one ``int()`` call. It is the smallest limit that
# ``sys.set_int_max_str_digits`` accepts, so the conversion works whatever
# limit is set.
_CHUNK_DIGITS = sys.int_info.str_digits_check_threshold


def _digits_to_int(run: str) -> int:
    """Convert a run of decimal digits to ``int``, however long it is.

    Parameters
    ----------
    run : str
        Decimal digits (``str.isdecimal``), as split out of the text.

    Returns
    -------
    int
        The value of the digits. A run longer than the limit of
        ``sys.get_int_max_str_digits`` is converted chunk by chunk.
    """
    if len(run) <= _CHUNK_DIGITS:
        return int(run)
    value = 0
    for start in range(0, len(run), _CHUNK_DIGITS):
        chunk = run[start : start + _CHUNK_DIGITS]
        value = value * 10 ** len(chunk) + int(chunk)
    return value


def natural_keys(text: int | str | bool) -> list[int | str]:
    """Build a sort key that orders embedded numbers numerically.

    Sorting by this key places ``"item-2"`` before ``"item-10"``, unlike plain
    lexicographic ordering. The key alternates text and numbers, always
    starting with text: ``"a12b3"`` gives ``["a", 12, "b", 3, ""]`` and
    ``"10²"`` gives ``["", 10, "²"]``. Only decimal digits (``str.isdecimal``)
    are numbers, with any number of digits; other digit-like characters such
    as ``²`` or ``①`` are text.

    An integer ``n`` gives ``["", n, ""]``, the key of its decimal text with
    its sign kept, so that integers sort by value and can be sorted together
    with strings. Booleans are treated as their text form so that they never
    compare as the integers ``0`` and ``1``.

    Parameters
    ----------
    text : int | str | bool
        Value to derive a sort key from.

    Returns
    -------
    list[int | str]
        Text fragments at even positions and integers at odd positions,
        comparable against the key of any other value.
    """
    if isinstance(text, bool):
        text = str(text)

    if isinstance(text, int):
        return ["", text, ""]

    return [
        _digits_to_int(fragment) if index % 2 else fragment
        for index, fragment in enumerate(_DIGIT_RUNS.split(str(text)))
    ]
