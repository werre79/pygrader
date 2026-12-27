"""Finds the answers that numpy would call equal to anything. Only the judge uses this file.

``np.allclose([], 3.14)`` is true: no item differs. ``np.zeros((0, 1))`` is close to any row of
numbers, because numpy stretches both to the shape ``(0, n)``. ``assert_allclose`` passes over masked
items, and ``np.sum((x - y) ** 2) < 1e-9`` holds for ``x = 1e9j``. Such an answer is right only where
the reference solution has one too. So the trial run remembers what its answers look like, each with
the data that the submission had been given before.
"""

from __future__ import annotations

import collections
import itertools
import re
from collections.abc import Callable, Iterable
from hashlib import blake2b
from typing import Any

import numpy as np
from pygrader_proxies import Missing, Remote

MAX_FACTS = 50_000
SAMPLE = 32  # of a long list or array only so many items at each end tell it from another one
MAX_SKETCH = 400

_ROWS = (list, tuple, collections.deque, range, bytearray)  # numpy makes arrays of them
_COLLECTIONS = (*_ROWS, dict, set, frozenset, str, bytes)
_USUAL = frozenset((list, tuple, dict, str, int, float, bool))
_FLAGS = "*+j-"
_INDEX = re.compile(r"\[-?\d+]")
# What is wrong with an answer, by its letter in ``outline``, and what the reference solution has.
_WRONG = {"0": ("an empty {}", "all the values"), "*": ("masked items", "all the values"), "j": ("complex numbers", "real ones")}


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

    def facts(self) -> dict[str, dict[str, list[str]]]:
        return {key: {one: sorted(given) for one, given in found.items()} for key, found in self._facts.items()}

    def start(self, test: str) -> None:
        self._test, self.given = test, ""

    def give(self, data: Any) -> None:
        """The submission gets ``data``. ``given`` stands for all that it got in this test."""
        text = self.given + sketch(data)
        self.given = blake2b(text.encode("utf-8", "surrogatepass"), digest_size=6).hexdigest()

    def look(self, value: Any, ways: Callable[[], Iterable[str]]) -> tuple[str, str] | None:
        """What the answer is and what it should be, if it is wrong; the trial run only remembers it."""
        if type(value) in _USUAL and value and not self._record:
            return None
        if isinstance(value, Remote | Missing):
            return None  # what is inside an object turns out when somebody looks there
        if self._record:
            self._remember({_INDEX.sub("[*]", way) for way in ways()}, outline(value))
            return None
        shape = outline(value, whole=False)
        flag = next((letter for letter in _WRONG if letter in shape), None)
        if flag is None:
            return None
        known = next(filter(None, map(self._known, ways())), {})
        same = [one for one, given in known.items() if self.given in given]
        if any(flag in one or one == "-" for one in same) or (not same and _is_possible(flag, shape, known)):
            return None
        what, instead = _WRONG[flag]
        return what.format(type(value).__name__), instead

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
    if flag == "j" or any(flag in one or one == "-" for one in known):
        return True
    if flag == "*":
        return not known or any("+" in one for one in known)
    shapes = [one.rstrip(_FLAGS) for one in known]
    return len(shape) in map(len, shapes) or not any(_stretches(shape, one) for one in shapes)


def _stretches(one: str, other: str) -> bool:
    """Whether numpy brings both to one shape."""
    axes = itertools.zip_longest(reversed(one), reversed(other), fillvalue="1")
    return all(a == b or "1" in (a, b) for a, b in axes)


def outline(value: Any, *, whole: bool = True) -> str:
    """How numpy sees a value: a letter for each axis, ``"n1"`` for a column and ``""`` for a number.

    "0" is an axis without items, "1" the one of a single item. At the end stands "-" for something
    else than a number, "*" for masked items, "+" for a masked array without them, "j" for complex
    numbers. Without ``whole`` a list has one axis, whatever is inside.
    """
    if isinstance(value, Remote | Missing):
        return "-"
    if isinstance(value, np.ndarray | np.generic):
        kind = "" if isinstance(value, np.ndarray) or value.dtype.kind in "biufcmM" else "-"
        return "".join(map(_axis, value.shape)) + (kind or _flags(value))
    if isinstance(value, int | float | complex):
        return _flags(value)
    if not isinstance(value, _COLLECTIONS) or (isinstance(value, str | bytes) and value):
        return "-"
    first = len(list(itertools.islice(value, 2)))
    if not first or not whole:
        return _axis(first)
    inside = "-"
    for item in value if isinstance(value, _ROWS) else ():
        inside = outline(item).rstrip("*+j")
        if "0" not in inside:
            break
    return _axis(first) + inside


def _axis(size: int) -> str:
    return "01"[size] if size < 2 else "n"


def _flags(value: Any) -> str:
    if isinstance(value, np.ma.MaskedArray):
        return "*" if b"\1" in np.ma.getmask(value).tobytes() else "+"
    if not np.iscomplexobj(value) or not np.size(value):
        return ""
    with np.errstate(all="ignore"):  # a root may have an imaginary part of 1e-17
        largest = np.max(np.abs(np.real(value)))
        return "j" if np.max(np.abs(np.imag(value))) > 1e-6 + 1e-3 * largest else ""


def sketch(data: Any) -> str:
    """A short text about data: one for the same data, almost surely another one for other data."""
    texts: list[str] = []
    queue = [data]
    while queue and len(texts) < MAX_SKETCH:
        one = queue.pop()
        if isinstance(one, Remote | Missing):
            texts.append("object")
        elif isinstance(one, np.ndarray):
            texts.append(f"{one.shape}{one.dtype}")
            items = np.asarray(one).flat
            queue += items[:SAMPLE].tolist()
            queue += items[-SAMPLE:].tolist()
        elif isinstance(one, float | np.floating):
            texts.append(f"{one:.6g}{type(one).__name__}")
        elif isinstance(one, int) and not isinstance(one, bool):
            texts.append(f"{one.bit_length()}:{one & 2**99 - 1}")
        elif isinstance(one, str | bytes | bytearray):
            texts.append(f"{len(one)}{one[:100]!r}")
        elif isinstance(one, list | tuple | collections.deque | dict | set | frozenset):
            texts.append(f"{type(one).__name__}{len(one)}")
            queue += itertools.islice(one.items() if isinstance(one, dict) else one, SAMPLE)
        elif isinstance(one, np.generic | bool | complex | range | None):
            texts.append(f"{one!r}"[:100])
        else:
            texts.append(getattr(one, "__name__", None) or type(one).__name__)
    return ",".join(texts)
