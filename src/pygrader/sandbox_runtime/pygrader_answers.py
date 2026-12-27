"""Finds the answers that numpy would call equal to anything. Only the judge uses this file.

``np.allclose([], 3.14)`` is true: no item differs. ``np.zeros((0, 1))`` is close to any row of
numbers, because numpy stretches both to the shape ``(0, n)``. ``assert_allclose`` passes over masked
items, and ``np.sum((x - y) ** 2) < 1e-9`` holds for ``x = 1e9j``. To pandas ``pd.NA`` is no reason
to say no: ``(column == 3).all()``. Such an answer is right only where the reference solution has one
too. So the trial run remembers what its answers look like, each with the data that the submission
had been given before.
"""

from __future__ import annotations

import collections
import datetime
import itertools
import numbers
import re
import sys
from collections.abc import Callable, Iterable, Iterator
from hashlib import blake2b
from typing import Any

import numpy as np
import pygrader_libraries as libraries
import pytest
from pygrader_proxies import Missing, Remote, key_text

MAX_FACTS = 50_000
MAX_COLUMNS = 100  # of a table: the others are known only all together
SAMPLE = 32  # of a long list or array only so many items at each end tell it from another one
MAX_SKETCH = 400
MAX_AXES = 64  # numpy has no more

_ROWS = (list, tuple, collections.deque, range, bytearray)  # numpy makes arrays of them
_COLLECTIONS = (*_ROWS, dict, set, frozenset, str, bytes)
_USUAL = frozenset((list, tuple, dict, str, int, float, bool))
_FLAGS = "-*+?j"  # in this order
_INDEX = re.compile(r"\[-?\d+]")
# What is wrong with an answer, by its letter in ``outline``, and what the reference solution has.
_WRONG = {
    "0": ("an empty {}", "all the values"),
    "*": ("masked items", "all the values"),
    "?": ("missing values", "all the values"),
    "j": ("complex numbers", "real ones"),
}
# In a sketch these are as they are printed.
_SHORT = np.generic | bool | complex | range | None | numbers.Number | datetime.date | datetime.time | datetime.timedelta


class Answers:
    """``facts``: for a test and a way to a value, the outlines of the answers there and the data before them.

    A way is ``solution.solve()[*]`` or ``solution.solve()['x']``: the items of a list may come in any
    order. None means the trial run, which finds the facts.
    """

    def __init__(self, facts: dict[str, dict[str, list[str]]] | None) -> None:
        self._record = facts is None
        self._facts = {key: {one: set(given) for one, given in found.items()} for key, found in (facts or {}).items()}
        self._left = MAX_FACTS
        self.start("")
        if pd := _pandas():
            self._make_strict(pd)

    def facts(self) -> dict[str, dict[str, list[str]]]:
        return {key: {one: sorted(given) for one, given in found.items()} for key, found in self._facts.items()}

    def start(self, test: str) -> None:
        self._test, self.given = test, ""

    def give(self, data: Any) -> None:
        """The submission gets ``data``. ``given`` stands for all that it got in this test."""
        text = self.given + sketch(data)
        self.given = blake2b(text.encode("utf-8", "surrogatepass"), digest_size=6).hexdigest()

    def _make_strict(self, pd: Any) -> None:
        """Three things that pandas does in the comparisons of a test."""
        arrays, booleans = pd.api.extensions.ExtensionArray, pd.arrays.BooleanArray

        def every(array: Any, *, skipna: bool = True, **how: Any) -> Any:
            """``x.eq(y).all()`` passes over ``pd.NA``, which is also there where only one of them has a row."""
            if skipna and array.isna().any():
                if self._record:
                    self._remember(["all()"], "?")
                elif not self._known("all()"):
                    return False
            return super(booleans, array).all(skipna=skipna, **how)

        booleans.all = every
        arrays.__bool__ = _truth
        # As numpy does, let ``approx`` compare: pandas would take it for one number.
        pytest.Approx.__pandas_priority__ = arrays.__pandas_priority__ + 1

    def look(self, value: Any, ways: Callable[[], Iterable[str]]) -> tuple[str, str] | None:
        """What the answer is and what it should be, if it is wrong; the trial run only remembers it."""
        if type(value) in _USUAL and value and not self._record:
            return None
        if isinstance(value, Remote | Missing):
            return None  # what is inside an object turns out when somebody looks there
        columns = _columns(value, every=self._record)
        if self._record:
            places = {_INDEX.sub("[*]", way) for way in ways()}
            self._remember(places, outline(value))
            for name, column in columns:
                self._remember([_INDEX.sub("[*]", f"{place}[{name}]") for place in places], outline(column))
            return None
        if flag := self._wrong(outline(value, whole=False), ways):
            what, instead = _WRONG[flag]
            return what.format(type(value).__name__), instead
        for name, column in columns:
            steps = f"[{name}]", "[*]"  # a column that the reference does not have is like any of its rows
            places = [way + step for step in steps for way in ways()]
            if flag := self._wrong(_letters(column, False), lambda places=places: places):
                what, instead = _WRONG[flag]
                return f"{what} in the column {name}", instead
        return None

    def _wrong(self, shape: str, ways: Callable[[], Iterable[str]]) -> str:
        """The letter of what is wrong, if anything is."""
        flag = next((letter for letter in _WRONG if letter in shape), "")
        if not flag:
            return ""
        known = next(filter(None, map(self._known, ways())), {})
        same = [one for one, given in known.items() if self.given in given]
        if any(flag in one or one[:1] == "-" for one in same) or (not same and _is_possible(flag, shape, known)):
            return ""
        return flag

    def _known(self, way: str) -> dict[str, set[str]]:
        key = f"{self._test} {_INDEX.sub('[*]', way)}"
        while key not in self._facts and key.endswith("[*]"):
            key = key.removesuffix("[*]")  # a list instead of a number: what the reference has is that number
        return self._facts.get(key, {})

    def _remember(self, ways: Iterable[str], shape: str) -> None:
        # The rows of a matrix as well: another program may give them one by one.
        for axis in range(len(shape.rstrip(_FLAGS)) + 1):
            for way in ways:
                key = f"{self._test} {way}{'[*]' * axis}"
                if key not in self._facts and len(self._facts) >= MAX_FACTS:
                    return
                given = self._facts.setdefault(key, {}).setdefault(shape[axis:], set())
                if self._left and self.given not in given:
                    given.add(self.given)
                    self._left -= 1


def _is_possible(flag: str, shape: str, known: Iterable[str]) -> bool:
    """For data that the reference solution did not get: the test takes random numbers.

    There may be no numbers above 0.5 this time. But an array instead of a number is always wrong,
    and so is ``np.zeros((0, 1))`` instead of a row.
    """
    if flag == "j" or any(flag in one or one[:1] == "-" for one in known):
        return True
    if flag in "*?":
        return not known or any("+" in one for one in known)
    shapes = [one.rstrip(_FLAGS) for one in known]
    return len(shape) in map(len, shapes) or not any(_stretches(shape, one) for one in shapes)


def _stretches(one: str, other: str) -> bool:
    """Whether numpy brings both to one shape."""
    axes = itertools.zip_longest(reversed(one), reversed(other), fillvalue="1")
    return all(a == b or "1" in (a, b) for a, b in axes)


def _pandas() -> Any:
    """The library, and not a file ``pandas.py`` beside the tests."""
    return sys.modules["pandas"] if libraries.is_shared("pandas") else None


def _truth(array: Any) -> bool:
    """Whether ``pd.array([9, 9]) == [1, 2]`` is true. To pandas it is: the array has items.

    To numpy and to a column it is ambiguous, and so it is here unless all the items are true. It is
    never false: ``assert_almost_equal`` takes ``np.nan >= 1e-7`` for a good sign.
    """
    if array.dtype.kind != "b" or not len(array):
        return len(array) > 0
    kinds = array.unique()
    if len(kinds) == 1 and kinds[0]:
        return True
    raise ValueError(f"The truth value of a {type(array).__name__} is ambiguous. Use a.any() or a.all()")


def _columns(value: Any, *, every: bool) -> Iterator[tuple[str, Any]]:
    """The columns of a table by their names, or only those where something may be wrong."""
    pd = _pandas()
    if pd and isinstance(value, pd.DataFrame):
        for number, name in enumerate(itertools.islice(value.columns, MAX_COLUMNS if every else None)):
            column = value._mgr.iget_values(number)
            if every or not isinstance(column, np.ndarray) or column.dtype.kind == "c":
                yield key_text(name), column


def outline(value: Any, *, whole: bool = True, axes: int = 0) -> str:
    """How numpy sees a value: a letter for each axis, ``"n1"`` for a column and ``""`` for a number.

    "0" is an axis without items, "1" the one of a single item. At the end stands "-" for something
    else than a number, "*" for masked items, "+" for an array without them that may have some, "?"
    for missing values, "j" for complex numbers. The trial run wants the ``whole`` outline: also what
    is inside a list, and NaN or None as missing values, for which another program may have ``pd.NA``.
    ``axes`` are those before this one: a list may contain itself.
    """
    pd = _pandas()
    if isinstance(value, Remote | Missing):
        return "-"
    if isinstance(value, np.ndarray | np.generic):
        return "".join(map(_axis, value.shape)) + _letters(value, whole)
    if pd and isinstance(value, pd.DataFrame):
        letters = {letter for _, column in _columns(value, every=True) for letter in _letters(column, True)} if whole else ()
        return "".join(map(_axis, value.shape)) + "".join(letter for letter in _FLAGS if letter in letters)
    if pd and isinstance(value, pd.RangeIndex | pd.MultiIndex):
        return _axis(len(value))  # it has no array of its items, and would make one
    if pd and isinstance(value, pd.Series | pd.Index | pd.api.extensions.ExtensionArray):
        return _axis(len(value)) + _letters(getattr(value, "_values", value), whole)
    if pd and value is pd.NA:
        return "?"
    if isinstance(value, numbers.Number | datetime.date | datetime.timedelta):  # ``pd.Timestamp`` is one of them
        return "?" if pd and whole and pd.isna(value) else _complex(value)
    if not isinstance(value, _COLLECTIONS) or (isinstance(value, str | bytes) and value) or axes == MAX_AXES:
        return "-"
    first = len(list(itertools.islice(value, 2)))
    if not first or not whole:
        return _axis(first)
    inside = "-"
    for item in value if isinstance(value, _ROWS) else ():
        inside = outline(item, axes=axes + 1).rstrip("*+?j")
        if "0" not in inside:
            break
    return _axis(first) + inside


def _axis(size: int) -> str:
    return "01"[size] if size < 2 else "n"


def _letters(a: Any, whole: bool) -> str:
    """The letters for what is in an array of numpy or pandas."""
    if isinstance(a, np.ma.MaskedArray):
        return "*" if b"\1" in np.ma.getmask(a).tobytes() else "+"
    kind = a.dtype.kind
    if not isinstance(a, np.ndarray):
        other = "-" if kind not in "biufcmM" else ""
    elif kind == "O":
        items = a.reshape(-1)[:SAMPLE].tolist() if whole else ()
        other = "-" if any(outline(x, whole=False)[:1] == "-" for x in items) else ""
    else:
        other = "-" if kind in "SUT" else ""
    return other + _gaps(a, whole) + _complex(a)


def _gaps(a: Any, whole: bool) -> str:
    pd = _pandas()
    if pd is None or not np.size(a):
        return ""
    if isinstance(a, np.ndarray | np.generic):
        return "?" if whole and a.dtype.kind in "fcmMO" and np.any(pd.isna(a)) else ""
    may_have = a.dtype.na_value is pd.NA if isinstance(a.dtype, pd.api.extensions.ExtensionDtype) else False
    if not whole and not may_have:  # ``column.abs()`` makes ``pd.NA`` even of texts that are all missing
        return "?" if isinstance(a.dtype, pd.StringDtype) and a.isna().all() else ""
    return "?" if a.isna().any() else "+" * may_have


def _complex(value: Any) -> str:
    if not np.iscomplexobj(value) or not np.size(value):
        return ""
    with np.errstate(all="ignore"):  # a root may have an imaginary part of 1e-17
        largest = np.max(np.abs(np.real(value)))
        return "j" if np.max(np.abs(np.imag(value))) > 1e-6 + 1e-3 * largest else ""


def _parts(value: Any) -> list[Any] | None:
    """What tells a table, a column or an index of pandas from another one."""
    pd = _pandas()
    if not pd or not isinstance(value, pd.DataFrame | pd.Series | pd.Index | pd.api.extensions.ExtensionArray):
        return None
    if isinstance(value, pd.DataFrame):
        some = max(2, 4 * SAMPLE // max(1, value.shape[1]))
        columns = [value._mgr.iget_values(n) for n in range(min(MAX_COLUMNS, value.shape[1]))]
        return [value.columns, value.index, *(_ends(column, some) for column in columns)]
    if isinstance(value, pd.Series):
        return [value.name, value.index, _ends(value._values, SAMPLE)]
    names = list(value.names) if isinstance(value, pd.Index) else []
    return [names, str(value.dtype), repr(value)[:100] if isinstance(value, pd.RangeIndex) else _ends(value, SAMPLE)]


def _ends(a: Any, some: int) -> list[Any]:
    return [str(a.dtype), *a[:some], *a[-some:]]


def sketch(data: Any) -> str:
    """A short text about data: one for the same data, almost surely another one for other data."""
    texts: list[str] = []
    queue = [data]
    while queue and len(texts) < MAX_SKETCH:
        one = queue.pop()
        try:
            texts.append(_sketch_one(one, queue))
        except Exception:  # noqa: BLE001 - ``pd.Timestamp`` cannot write down a year such as -5000
            texts.append(type(one).__name__)
    return ",".join(texts)


def _sketch_one(one: Any, queue: list[Any]) -> str:
    """The text about ``one`` itself; what is inside goes into the queue."""
    if isinstance(one, Remote | Missing):
        return "object"
    if isinstance(one, np.ndarray):
        items = np.asarray(one).flat
        queue += items[:SAMPLE].tolist()
        queue += items[-SAMPLE:].tolist()
        return f"{one.shape}{one.dtype}"
    if isinstance(one, float | np.floating):
        return f"{one:.6g}{type(one).__name__}"
    if isinstance(one, int) and not isinstance(one, bool):
        return f"{one.bit_length()}:{one & 2**99 - 1}"
    if isinstance(one, str | bytes | bytearray):
        return f"{len(one)}{one[:100]!r}"
    if isinstance(one, list | tuple | collections.deque | dict | set | frozenset):
        queue += itertools.islice(one.items() if isinstance(one, dict) else one, SAMPLE)
        return f"{type(one).__name__}{len(one)}"
    if isinstance(one, _SHORT) or ((pd := _pandas()) and isinstance(one, pd.Period | pd.Interval)):
        return f"{one!r}"[:100]
    if (parts := _parts(one)) is not None:
        queue += parts
        return f"{type(one).__name__}{one.shape}"
    return getattr(one, "__name__", None) or type(one).__name__
