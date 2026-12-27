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
import functools
import itertools
import math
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
from pygrader_wire import MIN_PACKED

MAX_FACTS = 50_000
MAX_NEW = 5_000  # ways in one answer: a tree of dicts may have a million of them
MAX_COLUMNS = 100  # of a table: the others are known only all together
MAX_FIXED = 16  # a list of texts and other things is one instead of a tuple, when it is so short
MAX_EXACT = 4  # so many steps at the end of a way say which item of a tuple it is
MAX_WAY = 200  # letters
SAMPLE = 32  # of a long list or array only so many items at each end tell it from another one
MAX_SKETCH = 400
MAX_AXES = 64  # numpy has no more
MAX_LEARNED = 100_000  # lists and tuples in one answer

_VIEWS = (type({}.keys()), type({}.values()), type({}.items()))
_ROWS = (list, tuple, collections.deque, range, bytearray)  # numpy makes arrays of them
_POLYNOMIALS = (np.poly1d, *np.polynomial.Polynomial.__bases__)
_COLLECTIONS = (*_ROWS, dict, set, frozenset, str, bytes, *_VIEWS)
_WITH_ITEMS = (list, tuple, collections.deque, dict, set, frozenset, *_VIEWS)
_USUAL = frozenset((list, tuple, dict, str, int, float, bool))
_NUMBERS = (bool, int, float, complex, np.number, np.bool_)
_SIMPLE = frozenset((type(None), bool, int, float, str))
_FLAGS = "-*+?j"  # in this order
_INDEX = re.compile(r"\[(-?\d+)]")
_STEP = re.compile(r"\[(?:-?\d+!?|\*)]")
_LAST_INDEX = re.compile(r"\[(?:-?\d+|\*)]$")
_LAST_STEP = re.compile(r"(?:\.\w+|\(\)|\[[^]]*])$")
# What is wrong with an answer, by its letter in ``outline``, and what the reference solution has.
_WRONG = {
    "0": ("an empty {}", "all the values"),
    "*": ("masked items", "all the values"),
    "?": ("missing values", "all the values"),
    "j": ("complex numbers", "real ones"),
}
# In a sketch these are as they are printed.
_SHORT = np.generic | bool | complex | range | None | numbers.Number | datetime.date | datetime.time | datetime.timedelta

Ways = Callable[[], Iterable[str]]


class Answers:
    """``facts``: for a test and a way to a value, the outlines of the answers there and the data before them.

    A way is ``solution.solve()[*]`` or ``solution.solve()['x']``: the items of a list may come in any
    order. Those of a tuple may not: ``solution.solve()[0!]``. None instead of facts means the trial
    run, which finds them.
    """

    def __init__(self, facts: dict[str, dict[str, list[str]]] | None) -> None:
        self._record = facts is None
        self._facts = {key: {one: set(given) for one, given in found.items()} for key, found in (facts or {}).items()}
        self._left = self._most = MAX_FACTS
        # For ``learn``: outlines by id() and the ways, the lists that are being looked through, what is remembered.
        self._seen: dict[Any, str] = {}
        self._open: set[int] = set()
        self._done: set[Any] = set()
        self._loose = False
        self.matters = False  # whether what ``look`` has said would be another thing after other data
        self.asked: frozenset[str] = frozenset()  # letters of the last question to an object in place of plain data
        self.start("")
        if pd := _pandas():
            self._make_strict(pd)

    def facts(self) -> dict[str, dict[str, list[str]]]:
        return {key: {one: sorted(given) for one, given in found.items()} for key, found in self._facts.items()}

    def data(self) -> Any:
        """All that ``look`` depends on besides the value and the way to it."""
        return self.test, self.given, self.asked

    def start(self, test: str) -> None:
        self.test, self.given = test, ("", "")
        self._gave: frozenset[str] = frozenset()  # letters of all that the submission got in this test

    def give(self, data: Any, way_of: Callable[[Any], str], letters: frozenset[str]) -> None:
        """The submission gets ``data``. ``given`` stands for all that it got in this test.

        It does so twice. In the second one what the submission itself has made goes by its way to the
        test: another program may have made something else.
        """
        first, second = sketch(data), sketch(data, way_of)
        self.given = _digest(self.given[0] + first), _digest(self.given[1] + second)
        self._gave |= letters

    @staticmethod
    def letters(arguments: Iterable[Any]) -> frozenset[str]:
        """The letters of the arguments of a call and of all that is in them."""
        found: set[str] = set()
        queue = [*arguments]
        for one in queue:
            if isinstance(one, _WITH_ITEMS) and one:
                items = one.items() if isinstance(one, dict) else one
                queue += itertools.islice(items, max(0, MAX_SKETCH - len(queue)))
            else:
                found.update(outline(one, whole=True))
        return frozenset(found)

    def _make_strict(self, pd: Any) -> None:
        """Three things that pandas does in the comparisons of a test."""
        arrays, booleans = pd.api.extensions.ExtensionArray, pd.arrays.BooleanArray

        def every(array: Any, *, skipna: bool = True, **how: Any) -> Any:
            """``x.eq(y).all()`` passes over ``pd.NA``, which is also there where only one of them has a row."""
            if skipna and array.isna().any():
                if self._record:
                    self._put(["all()"], "?")
                elif not self._known("all()"):
                    return False
            return super(booleans, array).all(skipna=skipna, **how)

        booleans.all = every
        arrays.__bool__ = _truth
        # As numpy does, let ``approx`` compare: pandas would take it for one number.
        pytest.Approx.__pandas_priority__ = arrays.__pandas_priority__ + 1

    # -- the trial run --

    def learn(self, value: Any, ways: Iterable[str], *, loose: bool = False) -> None:
        """Remember how an answer looks, and everything in it.

        ``loose``: it comes from a plot. A test may accept several of them, each with a way of its own
        to the same numbers. So a list of lines or of texts may be empty, and a list of numbers may not.
        """
        if isinstance(value, Remote | Missing):
            return  # what is in an object turns out when the test looks there
        self._seen, self._open, self._done, self._loose = {}, set(), set(), loose
        self._most = min(MAX_FACTS, len(self._facts) + MAX_NEW)
        shape = self._learn(value, ways := _in_any_order(ways))
        self._most = MAX_FACTS
        self._put(ways, shape)
        self._loose = False

    def learn_count(self, count: int, ways: Iterable[str], *, loose: bool) -> None:
        """An object or a generator of the reference solution has given so many items."""
        self._put(_in_any_order(ways), "-" if loose else _axis(count))

    def learn_data(self) -> None:
        """A call after this data has come to its end. What it has not changed, it leaves alone."""
        self._put(("",), "")

    def _learn(self, value: Any, ways: tuple[str, ...]) -> str:
        """The outline of ``value``."""
        if type(value) in _SIMPLE:
            shape = outline(value, whole=True)
            self._put_once(ways, shape)
            return shape
        if isinstance(value, Remote | Missing) or id(value) in self._open:
            return "-"
        array = _as_array(value)
        if not isinstance(array, _WITH_ITEMS) or not array:
            return self._learn_array(value, array, ways)
        key = id(value), ways  # the same list may be in another one a thousand times
        if key not in self._seen and len(self._open) < MAX_AXES and len(self._seen) < MAX_LEARNED:
            self._open.add(id(value))
            shapes = {self._learn(item, _longer(ways, names)) for names, item in _steps(value)}
            self._open.remove(id(value))
            letters = {letter for shape in shapes for letter in shape} & {*"*+?j"}
            shape = min((shape.rstrip("*+?j") for shape in shapes), key=lambda one: ("0" in one, not one, one))
            shape = shape if isinstance(value, _ROWS) else "-"
            self._seen[key] = _axis(len(value)) + shape + "".join(one for one in _FLAGS if one in letters)
        shape = self._seen.get(key, "-")
        self._put_once(ways, shape)
        return shape

    def _learn_array(self, value: Any, array: Any, ways: tuple[str, ...]) -> str:
        shape = outline(array, whole=True)
        for axis in range(len(shape.rstrip(_FLAGS)) + 1):  # another program may give the rows one by one
            self._put_once(tuple(f"{way}{'[*]' * axis}" for way in ways), shape[axis:])
            if shape[axis : axis + 1] == "0":
                break
        if isinstance(value, np.ndarray) and value.dtype.kind == "O" and value.ndim and len(self._open) < MAX_AXES:
            self._open.add(id(value))
            for item in _different(value.reshape(-1)[:MAX_LEARNED].tolist()):
                self._learn(item, _longer(ways, ("[*]",)))
            self._open.remove(id(value))
        for number, name, column in _columns(value, every=True):
            names = name, f"[{number} of {value.shape[1]}]", "[columns]"
            self._put([way + step for way in ways for step in names], _letters(column, True))
        return shape

    def _put_once(self, ways: tuple[str, ...], shape: str) -> None:
        if (ways, shape) not in self._done:
            self._done.add((ways, shape))
            self._put(ways, shape)

    def _put(self, ways: Iterable[str], shape: str) -> None:
        data = {self.given[0], self.given[0] if self.given[0] == self.given[1] else f"~{self.given[1]}"}
        for way, one in itertools.product(ways, (shape, "-") if self._loose and "-" in shape[1:] else (shape,)):
            key = self._key(way)
            if key not in self._facts and len(self._facts) >= self._most:
                return
            given = self._facts.setdefault(key, {}).setdefault(one, set())
            for text in data - given if self._left else ():
                given.add(text)
                self._left -= 1

    def _key(self, way: str) -> str:
        return f"{self.test} {way if len(way) <= MAX_WAY else _digest(way)}"

    # -- other runs --

    def look(self, value: Any, ways: Ways, *, alone: bool = False, above: bool = False) -> tuple[str, str] | None:
        """What the answer is and what it should be, if it is wrong.

        ``alone``: it is wrong as well when the reference solution leaves this value of the test alone.
        ``above``: the value comes from an object in place of plain data, so perhaps the reference
        solution has nothing at this way, only at a shorter one.
        """
        self.matters = False
        if type(value) is list and len(value) >= MIN_PACKED and isinstance(value[0], np.complexfloating):
            array = np.array(value)  # see ``_complex``
        elif (type(value) in _USUAL and value) or isinstance(value, Remote | Missing):
            return None  # what is inside was looked at before, or it turns out when somebody looks there
        else:
            array = value
        alone = alone and self.given[0] in self._facts.get(self._key(""), {}).get("", ())
        if flag := self._wrong(outline(array), ways, alone, above):
            what, instead = _WRONG[flag]
            return what.format(type(value).__name__), instead
        for number, name, column in _columns(value, every=False):
            letters = _letters(column, False)
            places = self._places_of_column(ways(), name, number, value.shape[1]) if letters.strip("-+") else []
            if places and (flag := self._wrong(letters, lambda places=places: places, alone, above)):
                what, instead = _WRONG[flag]
                return f"{what} in the column {name[1:-1].removesuffix('!')}", instead
        return None

    def _places_of_column(self, ways: Iterable[str], name: str, number: int, count: int) -> list[str]:
        """A column that the reference solution does not have may be anything, but not one with another name."""
        ways = list(ways)
        for step in name, f"[{number} of {count}]":
            places = [one + step for way in ways for one in _names(way)]
            if any(self._key(place) in self._facts for place in places):
                return places
        has_table = any(self._known(f"{way}[columns]") for way in ways)
        return [] if has_table and number < MAX_COLUMNS else [f"{way}[*]" for way in ways]

    def _wrong(self, shape: str, ways: Ways, alone: bool, above: bool) -> str:
        """The letter of what is wrong, if anything is."""
        flag = next((letter for letter in _WRONG if letter in shape), "")
        if not flag:
            return ""
        self.matters = True
        known = next(filter(None, map(self._known, ways())), {})
        if above and not known:
            known = next(filter(None, map(self._known_above, ways())), {})
            return "" if not known or flag in self.asked or _has(flag, known) else flag
        same = [one for one, given in known.items() if self.given[0] in given]
        if same or alone:
            # A list of different things may have them in another order.
            others = (self._facts.get(self._key(way), {}) for way in _in_any_order(ways()))
            anywhere = any(flag in one and self.given[0] in given for found in others for one, given in found.items())
            return "" if _has(flag, same) or anywhere else flag
        if flag in "*j" and flag not in self._gave and any(f"~{self.given[1]}" in given for given in known.values()):
            return "" if _has(flag, known) else flag
        return "" if _is_possible(flag, shape, known) else flag

    def _known(self, way: str) -> dict[str, set[str]]:
        cut = False
        while True:
            for one in _names(way):
                if found := self._facts.get(self._key(one)):
                    # A list instead of a number: what the reference has is that number. But if it has a
                    # list as well, then this item is one that it does not have.
                    return {shape: given for shape, given in found.items() if not cut or shape[:1] not in ("1", "n")}
            shorter, cut = _LAST_INDEX.sub("", way), True
            if shorter == way:
                return {}
            way = shorter

    def _known_above(self, way: str) -> dict[str, set[str]]:
        while (shorter := _LAST_STEP.sub("", way)) != way:
            way = shorter
            if found := self._known(way):
                return found
        return {}


def _has(flag: str, shapes: Iterable[str]) -> bool:
    return any(flag in one or one[:1] == "-" for one in shapes)


def _in_any_order(ways: Iterable[str]) -> tuple[str, ...]:
    """``f()[*].x`` of ``f()[3].x``."""
    return tuple(dict.fromkeys(_INDEX.sub("[*]", way) for way in ways))


def _names(way: str) -> Iterator[str]:
    """``f()[0!][2!]``, ``f()[0!][*]``, ``f()[*][2!]`` and ``f()[*][*]`` of ``f()[0][2]``."""
    steps = _STEP.findall(way)
    exact = len(steps) - MAX_EXACT
    names = [
        (step,) if step[-2] in "*!" else ("[*]",) if place < exact else (f"{step[:-1]}!]", "[*]")
        for place, step in enumerate(steps)
    ]
    for choice in itertools.product(*names):
        yield "".join(itertools.chain.from_iterable(zip(_STEP.split(way), (*choice, ""), strict=True)))


@functools.lru_cache(maxsize=10_000)
def _longer(ways: tuple[str, ...], names: tuple[str, ...]) -> tuple[str, ...]:
    """The ways with one step more. Only the last steps say which item it is, see ``_names``."""
    longer = [way + name for way in ways for name in names]
    return tuple(dict.fromkeys(_STEP.sub("[*]", way, max(0, len(_STEP.findall(way)) - MAX_EXACT) or -1) for way in longer))


def _step(key: object) -> str:
    """The step to the item of a dict or the column of a table: a number tells exactly which one it is."""
    return _INDEX.sub(r"[\1!]", f"[{key_text(key)}]")


def _steps(value: Any) -> Iterator[tuple[tuple[str, ...], Any]]:
    """Each item of a list, a tuple or a dict with the names of the step to it."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield ("[key]",), key
            yield (_step(key),), item
        return
    items, is_tuple = list(value), isinstance(value, tuple)
    if names := getattr(value, "_fields", ()):
        yield from (((f"[{number}!]", f".{name}"), items[number]) for number, name in enumerate(names))
        return
    texts = {one is None or isinstance(one, str) for one in items} if len(items) <= MAX_FIXED else set()
    if is_tuple and texts:
        yield from (((f"[{number}!]",), item) for number, item in enumerate(items))
    elif len(texts) == 2:  # texts and something else: such a list is one instead of a tuple
        yield from (((f"[{number}!]", "[*]"), item) for number, item in enumerate(items))
    else:
        yield from ((("[*]",), item) for item in _different(items))


def _different(items: list[Any]) -> Iterable[Any]:
    """Of texts, numbers and objects only one of each kind: there may be a million of them."""

    def kind(one: Any) -> Any:
        if isinstance(one, Remote):
            return Remote
        if type(one) not in _SIMPLE:
            return id(one)
        return type(one), one == "" or (type(one) is float and math.isnan(one))

    return {kind(one): one for one in items}.values()


def _as_array(value: Any) -> Any:
    """An array in place of a list of numbers, or of rows of them: it looks the same, and quicker."""
    if not isinstance(value, list | tuple) or not value:
        return value
    items: Iterable[Any] = value
    if all(type(row) in (list, tuple) for row in value) and len(set(map(len, value))) == 1:
        items = itertools.chain.from_iterable(value)
    if not all(issubclass(kind, _NUMBERS) for kind in set(map(type, items))):
        return value
    try:
        return np.array(value)
    except (OverflowError, TypeError, ValueError):  # ``[10 ** 400, 0.5]``
        return value


def array_of(owner: Any, dtype: Any) -> np.ndarray:
    """What numpy makes of an object of the submission that has a length and items."""
    __tracebackhide__ = True
    try:
        items = list(owner)
    except KeyError:  # for numpy such an object is one item, as a dict is
        return np.fromiter([owner], object, 1).reshape(())
    owner._pg_peer.count_items(owner, len(items))
    return np.array(items, dtype)


def _digest(text: str) -> str:
    return blake2b(text.encode("utf-8", "surrogatepass"), digest_size=6).hexdigest()


def _is_possible(flag: str, shape: str, known: Iterable[str]) -> bool:
    """For data that the reference solution did not get: the test takes random numbers.

    There may be no numbers above 0.5 this time. But an array instead of a number is always wrong,
    and so is ``np.zeros((0, 1))`` instead of a row.
    """
    if flag == "j" or _has(flag, known):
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


def _columns(value: Any, *, every: bool) -> Iterator[tuple[int, str, Any]]:
    """The columns of a table by their numbers and names, or only those where something may be wrong."""
    pd = _pandas()
    if pd and isinstance(value, pd.DataFrame):
        for number, name in enumerate(itertools.islice(value.columns, MAX_COLUMNS if every else None)):
            column = value._mgr.iget_values(number)
            if every or not isinstance(column, np.ndarray) or column.dtype.kind in "cO":
                yield number, _step(name), column


def outline(value: Any, *, whole: bool = False) -> str:
    """How numpy sees a value: a letter for each axis, ``"n1"`` for a column and ``""`` for a number.

    "0" is an axis without items, "1" the one of a single item. At the end stands "-" for something
    else than a number, "*" for masked items, "+" for an array without them that may have some, "?"
    for missing values, "j" for complex numbers. What is inside a list has an outline of its own. The
    trial run wants the ``whole`` one: also NaN and None are missing values, for which another program
    may have ``pd.NA``.
    """
    if type(value) in _SIMPLE:  # most of them, and ten times quicker
        if value is None or type(value) is str:
            return "0" if value == "" else "-"
        return "?" if whole and value != value and _pandas() else ""  # noqa: PLR0124 - NaN
    if isinstance(value, Remote | Missing):
        return "-"
    pd = _pandas()
    if isinstance(value, _POLYNOMIALS):
        parts = [value.coeffs] if isinstance(value, np.poly1d) else [value.coef, value.domain, value.window]
        return _axis(len(parts[0])) + "".join(dict.fromkeys("".join(_letters(np.asarray(a), whole) for a in parts)))
    if isinstance(value, np.ndarray | np.generic):
        return "".join(map(_axis, value.shape)) + _letters(value, whole)
    if pd and isinstance(value, pd.DataFrame):
        columns = _columns(value, every=True) if whole else ()
        letters = {letter for _number, _name, column in columns for letter in _letters(column, True)}
        return "".join(map(_axis, value.shape)) + "".join(letter for letter in _FLAGS if letter in letters)
    if pd and isinstance(value, pd.RangeIndex | pd.MultiIndex):
        return _axis(len(value[:2]))  # it has no array of its items, and may have more of them than ``len`` can tell
    if pd and isinstance(value, pd.Series | pd.Index | pd.api.extensions.ExtensionArray):
        return _axis(len(value)) + _letters(getattr(value, "_values", value), whole)
    if pd and value is pd.NA:
        return "?"
    if isinstance(value, numbers.Number | datetime.date | datetime.timedelta):  # ``pd.Timestamp`` is one of them
        return "?" if pd and whole and pd.isna(value) else _complex(value)
    if not isinstance(value, _COLLECTIONS) or (isinstance(value, str | bytes) and value):
        return "-"
    return _axis(len(value) if not isinstance(value, range) else bool(value) + bool(value[1:]))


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
        other = "-" if any(outline(x)[:1] == "-" for x in items) else ""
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
    are_many = isinstance(value, np.ndarray) and value.dtype.kind == "O" and value.size >= MIN_PACKED
    if are_many and isinstance(value.flat[0], np.complexfloating):
        value = np.array(value.tolist())  # they come together, and nobody has looked at each of them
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


def sketch(data: Any, way_of: Callable[[Any], str] = lambda _one: "") -> str:
    """A short text about data: one for the same data, almost surely another one for other data.

    What came from the submission has only its way in this text, if ``way_of`` knows it.
    """
    texts: list[str] = []
    queue = [data]
    while queue and len(texts) < MAX_SKETCH:
        one = queue.pop()
        try:
            texts.append(way_of(one) or _sketch_one(one, queue))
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
        return f"{one.shape}{one.dtype}{'Masked' * isinstance(one, np.ma.MaskedArray)}"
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
        return f"{type(one).__name__}{one!r}"[:100]
    if (parts := _parts(one)) is not None:
        queue += parts
        return f"{type(one).__name__}{one.shape}"
    return getattr(one, "__name__", None) or type(one).__name__
