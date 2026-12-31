"""Examples from a description of data, for the checks that a teacher writes in a few lines of Python::

    xs = lists(integers(-100, 100), 1, 30)
    k = integers(1, len(xs))
    top_k(xs, k)

The lines with ``=`` prepare data, the last one is compared. Whatever has a word of the description in
it (``lists``, ``integers``) and does not need the program is data: it is chosen before the program is
asked, and it is the same for everybody. The other lines ask the program, for every example anew.

This file is one of the test files of the judge, so it sees the program through the proxies of the
judge, and what a test may replace is replaced here too.
"""

from __future__ import annotations

import ast
import base64
import builtins
import cmath
import collections
import contextlib
import copy
import dataclasses
import datetime
import decimal
import fractions
import functools
import hashlib
import importlib
import io
import itertools
import marshal
import math
import operator
import random
import re
import runpy
import statistics
import string
import sys
import time
import traceback
import types
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import Any

import pygrader_libraries as libraries
import pygrader_replaced as replaced
import pygrader_wire as wire
import pytest
from pygrader_proxies import (
    Missing,
    StudentClass,
    StudentFunction,
    StudentGoneError,
    StudentObject,
    UnexpectedObjectError,
    describe,
    is_remote,
)

MAX_ITEMS = 10_000  # in one list or text
MAX_ALL_ITEMS = 100_000  # in one example or answer
MAX_ACTIONS = 12
MAX_DEPTH = 40  # of lists in an answer
MAX_SAID, MAX_SHOWN = 500, 2_000  # characters of an answer and of an example
MAX_RECORD = 4 * 1024 * 1024  # of all the checks together
MAX_OWN_S = 20.0  # that the judge itself may work on the examples of all the checks
MAX_MATRIX = 20  # rows
MAX_MOVED = 10_000  # calls of ``round`` in one record: each is a question of the program to the judge
LONG_TEXT = 40
FRUITLESS_TRIES, FRUITLESS_ITEMS = 400, 1_000_000  # after so many without a new example there are no others
TINY = 2.0**-40  # a change of a number that must not change the answer
ORDER = (
    "відповідь еталона залежить від порядку, якого Python не обіцяє: так стоять елементи множини (set) і рівні елементи після argsort чи "
    "sort_values. Правильна програма може мати інший. Порівнюйте в останньому рядку sorted(...) чи set(...) або опишіть дані без повторів"
)
SLOWER, LEAST_MS = 20, 150.0  # the reference is stuck when it thinks so many times longer than before, and at least so long
HUGE = 1e12  # an answer so many times bigger than the data is what rounding has left in place of a zero

# {"data": {name: value}, "steps": [(number of the action, {name: value})]}
Case = dict[str, Any]
# One for each step: ("ok", value), ("refused", "ValueError: negative"), ("object", "об'єкт Stack"),
# ("endless", the beginning). For the values see ``_Reader`` and ``_answer``.
Answers = list[tuple[str, Any]]


class LineError(Exception):
    """A line of the description cannot be done. ``line`` is its number in the form."""

    def __init__(self, line: int, text: str) -> None:
        super().__init__(text)
        self.line = line


class NoData(Exception):
    """There is nothing to choose from: an empty list, a range from 5 to 1."""


class Refusal(Exception):
    """What a word of the description says to the teacher in place of a value."""


# --- words ------------------------------------------------------------------------------


class Source:
    """Where the values of one example come from.

    ``edge``: special values are wanted. ``size``, from 0 to 1, says how big the usual ones may be.
    """

    def __init__(self, chance: random.Random, edge: bool, size: float) -> None:
        self.chance, self.edge, self.size = chance, edge, size
        self.ends: dict[float, int] = {}  # whole ones of the ranges of ``floats``: 1 is lower, -1 is upper, 0 is both
        self._made = [0]  # items in all lists and texts

    def takes_all_sizes(self, reach: float, simplest: float) -> bool:
        """In a wide range every second number has a random order of magnitude: few numbers up to a million are like 49."""
        return reach > 100 * max(10, abs(simplest)) and self.chance.random() < 0.5

    @property
    def items(self) -> int:
        return self._made[0]

    def usual(self) -> Source:
        other = copy.copy(self)
        other.edge, other.size = False, 1.0
        return other

    def draw(self, value: Any) -> Any:
        """A value for its description. Lists, tuples, sets and dicts may have descriptions inside."""
        if isinstance(value, Data):
            return value.draw(self)
        if type(value) in (list, tuple, set, frozenset):
            return type(value)(map(self.draw, value))
        if type(value) is dict:
            return {self.draw(key): self.draw(one) for key, one in value.items()}
        return copy.copy(value) if hasattr(type(value), "__array__") else value

    def limits(self, low: Any, high: Any) -> tuple[Any, Any]:
        low = self.draw(low)
        high = low if high is None else self.draw(high)
        if low > high:
            raise NoData
        return low, high

    def length(self, low: int, high: int) -> int:
        if low < 0:
            raise NoData
        if high > MAX_ITEMS:
            raise Refusal("в одному списку, масиві чи тексті може бути до 10 000 елементів")
        if self.edge:
            size = self.chance.choice(sorted({low, min(low + 1, high), min(low + 2, high), high}))
        else:
            size = self.chance.randint(low, min(high, low + math.ceil((high - low) * self.size)))
        self._made[0] += size
        if self._made[0] > MAX_ALL_ITEMS:
            raise Refusal("приклад завеликий: у всіх його списках і текстах разом може бути до 100 000 елементів")
        return size


class Data:
    """A word of the description: what a value may be."""

    def draw(self, source: Source) -> Any:
        raise NotImplementedError


class integers(Data):
    def __init__(self, low: Any, high: Any) -> None:
        self.low, self.high = low, high

    def draw(self, source: Source) -> int:
        low, high = source.limits(self.low, self.high)
        if source.edge:
            few = {low, low + 1, high - 1, high, -1, 0, 1, 2}
            return source.chance.choice(sorted(n for n in few if low <= n <= high))
        simplest = min(max(0, low), high)
        reach = (high - low) * int(source.size * 100) // 100
        if source.takes_all_sizes(reach, simplest):
            reach >>= source.chance.randrange(reach.bit_length())
        reach = max(3, reach)
        return source.chance.randint(max(low, simplest - reach), min(high, simplest + reach))


class floats(Data):
    def __init__(self, low: Any, high: Any) -> None:
        self.low, self.high = low, high

    def draw(self, source: Source) -> float:
        limits = source.limits(self.low, self.high)
        low, high = map(float, limits)
        if not (math.isfinite(low) and math.isfinite(high)):
            raise Refusal("межі floats мають бути звичайними числами")
        for end, limit, way in zip((low, high), limits, (1, -1), strict=True):
            if type(limit) is int:  # every program computes ``a + b`` or ``0.07 * 100`` in its own way
                source.ends[end] = way if source.ends.get(end, way) == way else 0
        if source.edge:
            few = {low, high, -1.0, -0.5, 0.0, 0.1, 0.5, 1.0, 2.0}
            return source.chance.choice(sorted(x for x in few if low <= x <= high))
        digits = source.chance.randint(0, 2)
        if 0 < high - low < 1:  # 0.001 needs more of them
            digits += math.ceil(-math.log10(high - low))
        simplest, reach = min(max(0.0, low), high), high - low
        if source.takes_all_sizes(reach, simplest):
            reach **= source.chance.random()
        number = source.chance.uniform(max(low, simplest - reach), min(high, simplest + reach))
        return min(max(round(number, digits) + 0.0, low), high)  # never -0.0


class booleans(Data):
    def draw(self, source: Source) -> bool:
        return source.chance.random() < 0.5


class one_of(Data):
    def __init__(self, *values: Any) -> None:
        if len(values) == 1 and not isinstance(values[0], (str, bytes, dict)) and hasattr(values[0], "__iter__"):
            values = tuple(values[0])  # ``one_of([1, 2, 3])``
        self.values = values

    def draw(self, source: Source) -> Any:
        if not self.values:
            raise NoData
        return source.draw(source.chance.choice(self.values))


class texts(Data):
    def __init__(self, letters: Sequence[str], low: Any, high: Any = None) -> None:
        self.letters, self.low, self.high = letters, low, high

    def draw(self, source: Source) -> str:
        size = source.length(*source.limits(self.low, self.high))
        letters, chance = source.draw(self.letters), source.chance
        if size and not letters:
            raise NoData
        if source.edge or chance.random() < 0.4:  # the same letters again and again
            letters = chance.sample(letters, min(len(letters), chance.choice((1, 1, 2)) if source.edge else 2))
        return "".join(chance.choices(letters, k=size))


class lists(Data):
    make: Callable[[list[Any]], Any] = list

    def __init__(self, what: Any, low: Any, high: Any = None, unique: bool = False) -> None:
        self.what, self.low, self.high, self.unique = what, low, high, unique

    def draw(self, source: Source) -> Any:
        low, high = source.limits(self.low, self.high)
        size, chance = source.length(low, high), source.chance
        kind = chance.choice(("edges", "any", "same", "up", "down")) if source.edge else "any"
        few = 1 if kind == "same" else 0
        if not source.edge and chance.random() < 0.3:
            few = chance.randint(1, 3)
        if source.edge and kind != "edges":
            source = source.usual()
        if self.unique:
            items = self._different(source, size)
        elif few and size:
            some = [source.draw(self.what) for _ in range(few)]
            items = [source.draw(chance.choice(some)) for _ in range(size)]
        else:
            items = [source.draw(self.what) for _ in range(size)]
        if len(items) < low:
            raise NoData
        if kind in ("up", "down"):
            with contextlib.suppress(TypeError, ValueError):  # not everything has an order
                items.sort(reverse=kind == "down")
        return type(self).make(items)

    def _different(self, source: Source, size: int) -> list[Any]:
        """Items without repetitions, fewer than ``size`` if there are no others."""
        items: list[Any] = []
        seen = set()
        misses = 0
        while len(items) < size and misses <= 50 + 5 * len(items):
            item = source.draw(self.what)
            try:
                hash(key := item)
            except TypeError:  # a list
                key = _text(item)
            misses += 1
            if key not in seen:
                seen.add(key)
                items.append(item)
                misses = 0
        return items


class tuples(lists):
    make = tuple


class sets(lists):
    make = set

    def __init__(self, what: Any, low: Any, high: Any = None) -> None:
        super().__init__(what, low, high, unique=True)


class dicts(Data):
    def __init__(self, key: Any, value: Any, low: Any, high: Any = None) -> None:
        self.keys, self.value = lists(key, low, high, unique=True), value

    def draw(self, source: Source) -> dict[Any, Any]:
        keys = self.keys.draw(source)
        value = source.draw(self.value) if keys and source.chance.random() < 0.2 else self.value  # the same for all
        return {key: source.draw(value) for key in keys}


class arrays(Data):
    def __init__(self, what: Any, *shape: Any) -> None:
        self.what, self.shape = what, shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape

    def draw(self, source: Source) -> Any:
        numpy = importlib.import_module("numpy")
        shape = [source.draw(size) for size in self.shape]
        items = lists(self.what, math.prod(shape)).draw(source)
        kind = numpy.array(items or [source.draw(self.what)]).dtype  # no whole numbers are still whole numbers
        return numpy.array(items, kind).reshape(shape)


class _Chance(random.Random):
    """``random`` of a description. ``random.seed(42)`` in it must not make all examples the same."""

    def __init__(self, seed: str) -> None:
        super().__init__()
        super().seed(seed)

    def seed(self, *_args: Any, **_kwargs: Any) -> None:
        pass


class _Later(Data):
    """An expression that is counted for every item anew: ``str(integers(0, 9))`` inside of ``lists``."""

    def __init__(self, count: Callable[[Source], Any]) -> None:
        self.count = count

    def draw(self, source: Source) -> Any:
        return self.count(source)


def keyboard(*lines: Any) -> list[str]:
    """What is typed in for a program that reads it by ``input()``: a list goes as one line."""
    typed: list[str] = []
    for line in lines:
        line = line.tolist() if hasattr(line, "tolist") else line
        if not isinstance(line, (list, tuple)):
            typed += str(line).split("\n")
        elif any(isinstance(item, (list, tuple)) for item in line):  # a table: its rows
            typed += keyboard(*line)
        else:
            typed.append(" ".join(map(str, line)))
    return typed


WORDS: dict[str, Any] = {
    word.__name__: word
    for word in (integers, floats, booleans, one_of, texts, lists, tuples, sets, dicts, arrays)
}
MODULES = {"math": math, "string": string, "datetime": datetime, "random": random}
LIBRARIES = {"np": "numpy", "pd": "pandas"}

# --- lines ------------------------------------------------------------------------------

_FILE = "<description>"
_LOOPS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_NO_VALUES = (ast.Starred, ast.Slice, ast.FormattedValue)  # parts of an expression that have no value themselves
_CLOCK = ("today", "now", "utcnow")


def _parsed(text: str) -> Any:
    return ast.parse(text, mode="eval").body


def _names(node: ast.AST) -> set[str]:
    """The names whose values a piece of code needs."""
    found = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
        found.add(node.target.id)
    return found


def _given(node: ast.stmt) -> tuple[set[str], set[str]]:
    """The names that a line gives values to, and those whose insides it changes: ``xs`` of ``xs[0] = 5``."""
    given, changed = {n.target.id for n in ast.walk(node) if isinstance(n, ast.NamedExpr)}, set()
    targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, "target", ast.Pass())]
    for n in (n for target in targets for n in ast.walk(target)):
        if not isinstance(getattr(n, "ctx", None), ast.Store):
            continue
        owner: Any = n
        while isinstance(owner, (ast.Subscript, ast.Attribute)):
            owner = owner.value
        if isinstance(owner, ast.Name):
            (given if owner is n else changed).add(owner.id)
    return given, changed


def _constants(node: ast.AST) -> Iterator[Any]:
    """``5`` and a billion of ``f(5, 10**9)[7] * 1000``: nothing is added to an index or a factor, so their size does not matter."""
    if isinstance(node, ast.Constant):
        yield node.value
    elif isinstance(node, ast.BinOp) and _is_constant(node):
        with contextlib.suppress(Exception):  # ``1 / 0``
            yield eval(compile(ast.Expression(node), _FILE, "eval"))
    else:
        factors = isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow))
        for part in [node.value] if isinstance(node, ast.Subscript) else ast.iter_child_nodes(node):
            if not (factors and _is_constant(part)):
                yield from _constants(part)


def _is_constant(node: ast.AST) -> bool:
    kinds = (ast.Constant, ast.UnaryOp, ast.BinOp, ast.unaryop, ast.operator)
    return all(isinstance(part, kinds) for part in ast.walk(node))


def _is_word(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in WORDS


def _chosen(node: ast.AST) -> Any:
    """What makes this code give another value every time: a word, ``random``, the present time."""
    for n in ast.walk(node):
        if _is_word(n) or (isinstance(n, ast.Name) and n.id == "random"):
            return n
        if isinstance(n, ast.Attribute) and (n.attr in _CLOCK or _dotted(n) == "np.random"):
            return n
    return None


def _dotted(node: ast.AST) -> str:
    """``random.choice``; nothing for ``f(1).choice``."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return ".".join([node.id, *reversed(parts)]) if isinstance(node, ast.Name) else ""


def _is_choice(node: ast.AST) -> bool:
    """``lists(...)``, ``random.choice(xs)``, ``datetime.date.today()``."""
    return _is_word(node) or (isinstance(node, ast.Call) and bool(_dotted(node.func) and _chosen(node.func)))


class _Values(ast.NodeTransformer):
    """Turns descriptions into values: ``xs = lists(...)`` into ``xs = _from.draw(lists(...))``."""

    def visit_Name(self, node: ast.Name) -> ast.AST:
        return _parsed("_from.chance") if node.id == "random" and isinstance(node.ctx, ast.Load) else node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        if not _is_word(node):
            return self.generic_visit(node)
        drawn = _parsed("_from.draw()")
        drawn.args = [self._item(node)]
        return drawn

    def _item(self, node: Any) -> Any:
        """An argument of a word stays a description: a value is drawn from it for every item anew."""
        if _chosen(node) is None:
            return node
        if isinstance(node, ast.Starred):
            node.value = self.visit(node.value)
        elif _is_word(node):
            node.args = [self._item(arg) for arg in node.args]
            for part in ast.walk(node) if node.func.id == "floats" else ():  # ``1e6`` is as exact as a million
                if isinstance(part, ast.Constant) and type(part.value) is float and part.value.is_integer():
                    part.value = int(part.value)
        elif isinstance(node, (ast.List, ast.Tuple, ast.Set)) and not any(isinstance(e, ast.Starred) for e in node.elts):
            node.elts = [self._item(one) for one in node.elts]
        elif isinstance(node, ast.Dict) and None not in node.keys:
            node.keys, node.values = ([self._item(one) for one in some] for some in (node.keys, node.values))
        else:
            later = _parsed("_later(lambda _from: 0)")
            later.args[0].body = self.visit(node)
            return later
        return node


class _Holes(ast.NodeTransformer):
    """Finds the data in code that asks the program, and puts a name in place of each part.

    A part is as large as it can be: of ``f(sorted(lists(...)), 2)`` it is ``sorted(lists(...))``.
    """

    def __init__(self, block: Block) -> None:
        self.block = block
        self.found: list[tuple[str, Any]] = []

    def visit(self, node: Any) -> Any:
        if _chosen(node) is None:
            return node
        names, block, loop = _names(node), self.block, isinstance(node, _LOOPS)
        asks = bool(names & block.program)
        if isinstance(node, ast.Lambda) or (asks and loop):
            if loop:  # the first list of a loop is made once, all the rest many times
                node.generators[0].iter = self.visit(node.generators[0].iter)
            if (part := _chosen(node)) is not None:
                block.refuse(part, "стоїть там, де виконується не один раз. Підготуйте ці дані окремим рядком")
            return node
        if _is_choice(node) and asks:
            again = names & block.program <= block.again
            block.refuse(node, "залежить від імені, яке до цього вже мало інше значення. Назвіть нові дані інакше"
                         if again else "залежить від програми, а приклади вигадуються до її запуску")
        # What the program has got is taken as it was before, but ``xs.append(integers(0, 9))`` has to wait.
        waits = names & block.seen and not (_is_choice(node) or loop)
        slices = isinstance(node, ast.Tuple) and any(isinstance(part, ast.Slice) for part in node.elts)
        if asks or waits or slices or isinstance(node, _NO_VALUES) or not isinstance(node, ast.expr):
            return self._inside(node)
        name = f"_{block.next_number()}"
        self.found.append((name, block.compiled(_Values().visit(node), "eval")))
        return ast.Name(name, ast.Load())

    def _inside(self, node: Any) -> Any:
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            return self.generic_visit(node)
        method, node.func = node.func, ast.Constant(None)  # of ``lists(...).count(f(1))`` only the list is data
        method.value = self.visit(method.value)
        self.generic_visit(node)
        node.func = method
        return node


class _Noted(ast.NodeTransformer):
    """In a condition, has every answer of the program remembered: ``0 <= _note(0, i) <= 5``."""

    def __init__(self, block: Block) -> None:
        self.program, self.given, self.questions = block.program, block.program - {*block.uses}, block.questions

    def visit(self, node: Any) -> Any:
        first = node
        while isinstance(first, (ast.Call, ast.Attribute, ast.Subscript)):  # ``s`` of ``s.items(1)[0].first``
            if first is node and isinstance(node, ast.Subscript):  # ``f(xs)[0]``: the whole list says more
                break
            first = first.func if isinstance(first, ast.Call) else first.value
        if not (isinstance(first, ast.Name) and first.id in (self.given if first is node else self.program)):
            return self.generic_visit(node)
        self.questions.append(copy.deepcopy(node))
        note = _parsed(f"_note({len(self.questions) - 1})")
        note.args.append(node)
        return note


_ASKED = {ast.Eq: "eq", ast.NotEq: "ne", ast.Lt: "lt", ast.LtE: "le", ast.Gt: "gt", ast.GtE: "ge"}  # as ``operator`` calls them


def _with_near(node: Any) -> Any:
    """Has ``_Near`` compare what a condition asks about, but not what it counts: ``len([x for x in xs if x <= 0.3])``."""
    if isinstance(node, ast.BoolOp):
        node.values = [*map(_with_near, node.values)]
    elif isinstance(node, (ast.GeneratorExp, ast.ListComp)):
        node.elt = _with_near(node.elt)
    elif isinstance(node, ast.Call) and _dotted(node.func) in ("all", "np.all") and len(node.args) == 1:
        node.args = [_with_near(node.args[0])]
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "all":  # ``(a @ x == b).all()``
        node.func.value = _with_near(node.func.value)
    elif isinstance(node, ast.Compare) and all(type(op) in _ASKED for op in node.ops):
        near = _parsed(f"_near({' '.join(_ASKED[type(op)] for op in node.ops)!r})")
        near.args += [node.left, *node.comparators]
        return near
    return node


class _Lent(ast.NodeTransformer):
    """Has the data that the program gets go through ``_Lender``: ``find(_lent("xs", xs), x)``."""

    def __init__(self, block: Block, given: AbstractSet[str]) -> None:
        self.uses, self.program, self.asks = frozenset(block.uses), block.program | given, False

    def visit_Call(self, node: ast.Call) -> ast.AST:
        first: ast.AST = node
        while isinstance(first, (ast.Call, ast.Attribute, ast.Subscript)):  # ``s`` of ``s.items(1)[0].first``
            first = first.func if isinstance(first, ast.Call) else first.value
        asks = isinstance(first, ast.Name) and first.id in self.program
        given = [*node.args, *(one.value for one in node.keywords)]
        asks = asks or any(isinstance(one, ast.Name) and one.id in self.uses for one in given)  # ``sorted(rows, key=f)``
        node.func = self.visit(node.func)
        before, self.asks = self.asks, self.asks or asks
        node.args = [self.visit(one) for one in node.args]
        node.keywords = [self.visit(one) for one in node.keywords]
        self.asks = before
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if self.asks and isinstance(node.ctx, ast.Load):
            return _parsed(f"_lent({node.id!r}, {node.id})")
        return node


class _Line:
    """Code that asks the program: ``tree`` has a name in place of every part that is data."""

    def __init__(self, block: Block, node: Any) -> None:
        self.given, self.changed = _given(node)
        if isinstance(node, ast.AugAssign):
            self.changed |= self.given
        holes = _Holes(block)
        self.tree = holes.visit(node)
        self.holes = holes.found
        block.lines.update(dict.fromkeys((name for name, _ in self.holes), block.line + node.lineno - 1))
        self.data = _names(self.tree) - block.program  # also names of functions and modules of Python
        self.compile(block, self.tree)

    def compile(self, block: Block, tree: Any) -> None:
        tree = _Lent(block, self.given).visit(copy.deepcopy(tree))
        self.code = block.compiled(tree, "eval" if isinstance(tree, ast.expr) else "exec")

    @property
    def constant(self) -> ast.expr | None:
        """``-5`` of ``limit = -5``: it is shown where it is used."""
        if isinstance(self.tree, ast.Assign) and self.given and not self.changed and len(self.tree.targets) == 1:
            value = self.tree.value.operand if isinstance(self.tree.value, ast.UnaryOp) else self.tree.value
            if isinstance(value, ast.Constant) and len(repr(value.value)) <= LONG_TEXT:
                return self.tree.value
        return None

    def shown(self, values: dict[str, ast.expr]) -> str:
        return ast.unparse(_Put({k: v for k, v in values.items() if k in self.data}).visit(copy.deepcopy(self.tree)))


class Block:
    """The lines of one check. ``uses`` are the names that it takes from the program. For ``live`` see ``_Lender``."""

    def __init__(self, text: str, uses: Sequence[str], line: int, live: Iterable[str] | None = None) -> None:
        self.text, self.uses, self.line = text, tuple(uses), line
        *before, last = ast.parse(text).body
        assert isinstance(last, ast.Expr)
        value: Any = last.value
        word = value.func.id if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) else ""
        self.script = word == "keyboard"
        self.last_line = line + last.lineno - 1
        self.lines = {"_typed": self.last_line}  # where each piece of data comes from
        self.ends: Mapping[float, int] = {}  # of ``floats`` in the latest example: see ``Source``
        self.raises: str | None = None
        self.errors: dict[str, type | None] = {}  # their names; a built-in one has to be the real class
        actions = _actions(last)
        if word == "raises":
            errors, value = value.args
            self.raises = ast.unparse(errors)
            named = errors.elts if isinstance(errors, ast.Tuple) else [errors]
            self.errors = {_dotted(one).rpartition(".")[2]: None for one in named}
            self.errors |= {one.id: getattr(builtins, one.id, None) for one in named if isinstance(one, ast.Name) and one.id not in uses}
            actions = [value]
        self.scenario = len(actions) > 1

        self._number = 0
        self._libraries = {short: name for short, name in LIBRARIES.items() if any(short in _names(n) for n in (*before, last))}
        self.stretches = bool(self._libraries)  # numpy calls an empty array equal to anything: ``np.allclose([], 5)``
        self._prepared: list[tuple[str, Any]] = []  # done once for an example; with a name, the value is kept
        self.repeated: list[_Line] = []  # constants and functions: done again before the program is asked
        self.asked: list[_Line] = []  # the lines before the last one that ask the program
        self._drawn: set[str] = set()  # variables that differ from example to example
        self.program = set(uses)  # what only the program can give
        self.again: set[str] = set()  # among them, names that got other data after the program had seen the first
        self.seen: set[str] = set()  # data that the program has got, and may have changed
        for node in before:
            self._sort(node)
        self.condition = not self.scenario and self.raises is None and _is_condition(value, self.program)
        self.unit = max(_unit(action, self.program | self.seen) for action in actions)
        if self.script:
            actions = []
            self._prepared.append(("_typed", self.compiled(_Values().visit(value), "eval")))
        self.actions = [_Line(self, action) for action in actions]
        self.questions: list[ast.expr] = []  # of a condition to the program
        if self.condition:
            self.actions[0].compile(self, _with_near(_Noted(self).visit(copy.deepcopy(self.actions[0].tree))))
        self.told = set().union(*(self._told(action) for action in actions), *(_compared(line.tree, self.program) for line in self.asked))
        self.live = None if live is None else self.told.union(live)
        self.touched: set[str] = set()  # data that the reference changes
        self._drop_what_nobody_needs()
        lines = [*self.repeated, *self.asked, *self.actions]
        self.biggest = _biggest(filter(_is_number, (number for one in lines for number in _constants(one.tree))))
        names = dict.fromkeys(name for one in lines for name in sorted(one.data))
        self._kept = [name for name in names if name in self._drawn]
        givers = collections.Counter(name for one in self.repeated for name in one.given)
        self._constants = {
            name: one.constant
            for one in self.repeated
            for name in one.given
            if one.constant is not None and givers[name] == 1
        }

    def _told(self, node: ast.expr) -> set[str]:
        """Data that the last line shows as they are in the end: ``xs`` of ``add(xs, 5), xs``."""
        found, items = _compared(node, self.program), [node]
        for one in items:
            if isinstance(one, (ast.Tuple, ast.List, ast.Set)):
                items += one.elts
            elif isinstance(one, ast.Dict):
                items += one.values
            elif isinstance(one, ast.Name):
                found.add(one.id)
        return found

    def _drop_what_nobody_needs(self) -> None:
        for line in [*self.repeated]:
            if (line.data | line.given) & self._drawn and not _has_function(line.tree):
                self.repeated.remove(line)  # a later line has changed it
                self._drawn |= line.given
        needed = {name for line in (*self.asked, *self.actions) for name in line.data}
        for line in reversed([*self.repeated]):
            if (line.given | line.changed | (line.data if isinstance(line.tree, ast.Expr) else set())) & needed:
                needed |= line.data
            else:
                self.repeated.remove(line)

    def _sort(self, node: ast.stmt) -> None:
        """Whether a line prepares data or asks the program."""
        names, (given, changed), chosen = _names(node), _given(node), _chosen(node)
        self.lines.update(dict.fromkeys(given, self.line + node.lineno - 1))
        if chosen is not None and isinstance(getattr(node, "value", None), ast.Lambda):
            self.refuse(chosen, "усередині lambda дасть кожній програмі інше. Підготуйте ці дані окремим рядком")
        asks = names & self.program or (names & self.seen and not (given and chosen is not None))
        if asks or given & self.seen:
            self.asked.append(_Line(self, node))
            if not asks:
                self.again |= given
            self.program |= given | changed
            self.seen |= names | given
            return
        differs = chosen is not None or bool(names & self._drawn)
        if chosen is None and (not differs or _has_function(node)):
            self.repeated.append(_Line(self, copy.deepcopy(node)))
        elif isinstance(node, ast.Expr):  # ``xs.append(integers(0, 9))``
            self._drawn |= names
        else:
            self._drawn |= given | changed
        self._prepared.append(("", self.compiled(_Values().visit(node), "exec")))

    def refuse(self, node: Any, why: str) -> None:
        raise LineError(self.line + node.lineno - 1, f"{ast.unparse(node)} {why}")

    def next_number(self) -> int:
        self._number += 1
        return self._number

    def compiled(self, tree: Any, mode: str) -> Any:
        whole: Any = ast.Expression(tree) if mode == "eval" else ast.Module([tree], [])
        return compile(ast.fix_missing_locations(whole), _FILE, mode, dont_inherit=True)

    def space(self) -> dict[str, Any]:
        """What every line may use without the program."""
        libraries = {short: importlib.import_module(name) for short, name in self._libraries.items()}
        return {"__builtins__": vars(builtins), **MODULES, **libraries}

    def new(self, source: Source) -> Case:
        """One example. ``NoData`` if there is none for these random numbers."""
        space = self.space() | WORDS | {"keyboard": keyboard, "_later": _Later, "_from": source}
        data, self.ends = {}, source.ends
        for name, code in (*self._prepared, *(hole for line in self.asked for hole in line.holes)):
            value = self._made(code, space)
            if name:
                data[name] = value
        if self.script:
            return {"data": {}, "steps": [(0, data)]}
        data |= {name: space[name] for name in self._kept}
        count = 1
        if self.scenario:
            most = MAX_ACTIONS if source.edge else max(2, round(MAX_ACTIONS * source.size))
            count = source.chance.randint(1, most)
        numbers = [source.chance.randrange(len(self.actions)) for _ in range(count)]
        return {"data": data, "steps": [(n, {k: self._made(code, space) for k, code in self.actions[n].holes}) for n in numbers]}

    def _made(self, code: Any, space: dict[str, Any]) -> Any:
        try:
            return eval(code, space)
        except (NoData, LineError):
            raise
        except Exception as error:  # noqa: BLE001 - the teacher has to see whatever it is
            lines = [n for frame, n in traceback.walk_tb(error.__traceback__) if frame.f_code.co_filename == _FILE]
            text = str(error) if isinstance(error, Refusal) else f"{type(error).__name__}: {error}"
            raise LineError(self.line + (lines[-1] if lines else 1) - 1, text) from None

    def show(self, case: Case) -> str:
        """The example as code that a student can run; for a program with a keyboard, what is typed in."""
        if self.script:
            return "\n".join(case["steps"][0][1]["_typed"])
        data = case["data"]
        done = [(line, data) for line in (*self.repeated, *self.asked)]
        done += [(self.actions[number], data | holes) for number, holes in case["steps"]]
        met = collections.Counter(
            n.id for line, _ in done for n in ast.walk(line.tree) if isinstance(n, ast.Name) and n.id in line.data
        )
        changed = {name for line, _ in done for name in line.changed & line.data}
        named = [name for name in self._kept if name in changed or (met[name] > 1 and _is_big(data[name]))]
        constants = {name: value for name, value in self._constants.items() if name not in changed}
        text = [f"{name} = {_code(data[name])}" for name in named]
        for line, values in done:
            if line.constant is None or not line.given <= constants.keys():
                text.append(line.shown(constants | {k: _as_code(v) for k, v in values.items() if k not in named}))
        return "\n".join(text)


def _actions(last: ast.Expr) -> list[ast.expr]:
    """``s.push(1) | s.pop()`` has two actions, but ``(a | b)`` and ``f(a | b)`` ask one question."""
    node, actions = last.value, []
    start = (last.lineno, last.col_offset)
    while (node.lineno, node.col_offset) == start and isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        actions.append(node.right)
        node = node.left
    return [node, *reversed(actions)]


def _has_function(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Lambda) for n in ast.walk(node))


def _compared(node: ast.AST, program: AbstractSet[str]) -> set[str]:
    """Data that a line looks at to see what the program has made of them: ``xs == old``, ``ys is not xs``.

    ``unpack(pack(xs)) == xs`` is not one of these, it says what the answer has to be.
    """
    found = set()
    for one in ast.walk(node):
        if isinstance(one, ast.Compare):
            for a, how, b in zip([one.left, *one.comparators], one.ops, one.comparators, strict=False):
                for name, other in ((a, b), (b, a)):
                    alone = isinstance(how, (ast.Eq, ast.NotEq)) and not _names(other) & program
                    same = isinstance(how, (ast.Is, ast.IsNot)) and not isinstance(other, ast.Constant)
                    if isinstance(name, ast.Name) and (alone or same):
                        found.add(name.id)
    return found


def _is_condition(node: ast.expr, answers: AbstractSet[str]) -> bool:
    """Whether the line says how an answer has to be: ``0 <= i <= len(xs)``, but not ``Point(1) == Point(2)``.

    The program may answer the second question with ``False`` and be right.
    """
    if isinstance(node, ast.Compare):
        if len(node.ops) > 1 or not _names(node.comparators[0]) & answers:
            return True
        return not (_names(node.left) & answers or isinstance(node.ops[0], (ast.In, ast.NotIn)))
    if isinstance(node, ast.Call):
        whole = isinstance(node.func, ast.Attribute) and node.func.attr == "all"  # ``(f(a) > 0).all()``
        return whole or _dotted(node.func) in ("all", "np.allclose", "np.array_equal", "math.isclose")
    return isinstance(node, ast.BoolOp) or (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not))


def _unit(node: ast.expr, answers: AbstractSet[str]) -> float:
    """One unit of the last digit if the line rounds an answer: 0.01 for ``round(f(x), 2)``, else 0."""
    answers, unit = set(answers), 0.0
    for n in ast.walk(node):
        if isinstance(n, ast.comprehension) and _names(n.iter) & answers:
            answers |= {part.id for part in ast.walk(n.target) if isinstance(part, ast.Name)}
    for n in ast.walk(node):
        if not isinstance(n, ast.Call) or not _names(n) & answers:
            continue
        name = _dotted(n.func)
        if name in ("round", "np.round", "np.around"):
            digits = [*n.args[1:], *(one.value for one in n.keywords)]
        elif isinstance(n.func, ast.Attribute) and n.func.attr == "round":
            digits = [*n.args, *(one.value for one in n.keywords)]
        else:
            continue
        with contextlib.suppress(ValueError):
            unit = max(unit, 1.001 * 10.0 ** -(ast.literal_eval(digits[0]) if digits else 0))
    return unit


# --- how an example looks ---------------------------------------------------------------


class _Put(ast.NodeTransformer):
    """Puts values in place of names."""

    def __init__(self, values: dict[str, ast.expr]) -> None:
        self.values = values

    def visit_Name(self, node: ast.Name) -> ast.AST:
        return self.values.get(node.id, node) if isinstance(node.ctx, ast.Load) else node

    def generic_visit(self, node: ast.AST) -> ast.AST:
        if isinstance(node, (*_LOOPS, ast.Lambda)):  # ``x`` of ``[x for x in xs]`` is another ``x``
            own = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
            own |= {n.arg for n in ast.walk(node) if isinstance(n, ast.arg)}
            if own & self.values.keys():
                return _Put({k: v for k, v in self.values.items() if k not in own}).visit(node)
        return super().generic_visit(node)


def _is_big(value: Any) -> bool:
    if isinstance(value, str):
        return len(value) > LONG_TEXT
    return isinstance(value, (list, tuple, set, frozenset, dict)) or hasattr(type(value), "__array__")


def _as_code(value: Any) -> ast.expr:
    text = _code(value)
    # A name may be any text; only numbers sometimes need brackets: ``(-5) ** 2``.
    return _parsed(text) if isinstance(value, (int, float, complex)) and len(text) < MAX_SHOWN else ast.Name(text, ast.Load())


def _code(value: Any) -> str:
    """The value as Python. ``repr`` would give ``nan`` and ``array([1, 2])``, which nobody can run."""
    kind, pandas = type(value), sys.modules.get("pandas")
    if isinstance(value, float) and not math.isfinite(value):
        return f"float('{value}')"
    if kind in (list, tuple):
        inside = ", ".join(map(_code, value))
        return f"[{inside}]" if kind is list else f"({inside}{',' if len(value) == 1 else ''})"
    if kind in (set, frozenset):
        items = list(value)
        with contextlib.suppress(TypeError):
            items.sort()
        text = "{" + ", ".join(map(_code, items)) + "}"
        return text if kind is set and items else f"{kind.__name__}({text if items else ''})"
    if kind is dict:
        return "{" + ", ".join(f"{_code(key)}: {_code(one)}" for key, one in value.items()) + "}"
    if pandas is not None and isinstance(value, (pandas.DataFrame, pandas.Series)):
        content = value.to_dict("list") if isinstance(value, pandas.DataFrame) else value.tolist()
        index = "" if value.index.equals(pandas.RangeIndex(len(value))) else f", index={_code(value.index.tolist())}"
        return f"pd.{kind.__name__}({_code(content)}{index})"
    if kind.__module__.startswith("pandas"):
        return "pd.NA" if value is pandas.NA else f"pd.{value!r}"  # type: ignore[union-attr]
    if kind.__name__ == "ndarray" and kind.__module__ == "numpy":
        items = value.tolist()
        again = importlib.import_module("numpy").array(items)
        text = _code(items) + ("" if again.dtype == value.dtype else f", dtype='{value.dtype}'")
        return f"np.array({text})" + ("" if again.shape == value.shape else f".reshape{value.shape}")
    name = getattr(value, "__qualname__", None) or getattr(value, "__name__", "")
    if callable(value) and name.replace(".", "").isidentifier():
        first, *rest = (getattr(value, "__module__", None) or kind.__module__).split(".")
        first = next((short for short, full in LIBRARIES.items() if full == first), first)
        return ".".join([*([] if first == "builtins" else [first, *rest]), name])
    return _text(value)


def _text(value: Any) -> str:
    """``repr``, but Python refuses to write a number of more than 4300 digits."""
    try:
        return repr(value)
    except ValueError:
        return _shown(value)


def _size(value: Any) -> int:
    """How complicated a value looks."""
    if value is None or isinstance(value, bool):
        return 1
    if isinstance(value, (int, float, complex)):
        text = _text(value)
        return len(text) + (text[0] == "-")
    if isinstance(value, (str, bytes)):
        return 1 + 2 * len(value)
    if hasattr(type(value), "tolist"):
        value = value.tolist()
    elif hasattr(type(value), "to_dict"):
        value = value.to_dict("list")
    if isinstance(value, dict):
        return 1 + sum(_size(key) + _size(one) + 1 for key, one in value.items())
    if isinstance(value, (list, tuple, set, frozenset)):
        return 1 + sum(_size(one) + 1 for one in value)
    return 5


def case_size(case: Case) -> int:
    """How complicated an example looks to a person: the simplest one is shown first."""
    return sum(map(_size, case["data"].values())) + sum(6 + sum(map(_size, new.values())) for _, new in case["steps"])


def _fingerprint(block: Block, case: Case) -> bytes:
    values = [*case["data"].values(), *(value for number, new in case["steps"] for value in (number, *new.values()))]
    try:
        return hashlib.sha256(_code(values).encode("utf-8", "surrogatepass")).digest()
    except RecursionError:
        raise LineError(block.line, "у даних надто глибоко вкладені списки, або список містить сам себе") from None


def examples(block: Block, seed: str) -> Iterator[Case]:
    """Different examples. Every second one has special values, the others grow from small to big."""
    chance = _Chance(f"{seed}\n{block.text}")
    seen: set[bytes] = set()
    tries = misses = lost = 0
    while misses < FRUITLESS_TRIES and lost < FRUITLESS_ITEMS:
        tries += 1
        source = Source(chance, edge=tries % 2 == 1, size=min(1.0, 0.1 + tries / 100))
        key = b""
        with contextlib.suppress(NoData):
            case = block.new(source)
            key = _fingerprint(block, case)
        if not key or key in seen:
            misses += 1
            lost += source.items
            continue
        seen.add(key)
        misses = lost = 0
        yield case


# --- answers ----------------------------------------------------------------------------

MORE, EMPTY = ("more",), ("empty",)  # the rest of an endless answer; a cell of a table without a value
_SIMPLE = frozenset({type(None), bool, int, float, str, bytes, complex, fractions.Fraction})


def _mark(value: Any) -> str:
    """What stands before plain data in an answer: ``set``, ``changed``. Numbers, texts and lists have nothing."""
    return value[0] if type(value) is tuple else ""


class _Unclear(Exception):
    """There is an object where data should be. The text says it to a person."""


class _Reader:
    """Makes plain data of an answer: numbers, texts and lists, and a tuple with the kind for all the rest.

    ``("tuple", [1, 2])``, ``("set", [1, 2])``, ``("map", [[key, value], ...])``, ``("other", "datetime.date(2026, 1, 5)")``,
    ``("table", columns, labels, False)``. Labels that may be only the numbers of rows: ``("table", columns, [0, 1], True)``,
    ``("rows", [1.5, 2.5], [0, 1])``. It takes ``longest`` items of an iterator, and ``room`` in all.
    """

    def __init__(self, longest: int = MAX_ITEMS, room: int = MAX_ALL_ITEMS) -> None:
        self.longest, self.room, self.cut = longest, room, False

    def read(self, value: Any, depth: int = 0) -> Any:
        kind = type(value)
        if kind in _SIMPLE:
            return value
        if depth > MAX_DEPTH:
            raise _Unclear("у відповіді надто глибоко вкладені списки")
        own = is_remote(value) or issubclass(kind, Missing)
        if not own and kind.__module__.partition(".")[0] in LIBRARIES.values():
            return self._of_library(value, depth)
        if isinstance(value, Iterator):
            return self._items(value, depth, self.longest)
        if own or not wire.is_plain(value):
            return self._other(value, own, depth)
        if isinstance(value, decimal.Decimal):
            return math.nan if value.is_nan() else value
        if kind is bytearray:
            return bytes(value)
        base = wire.container_kind(kind)
        if base in wire.DICTS:
            return "map", self._pairs(wire.contents(value), depth)
        if kind in (set, frozenset):
            return "set", self._items(value, depth)
        if kind in (type({}.keys()), type({}.items())):
            return "keys", self._items(value, depth)
        if kind is tuple:
            return "tuple", self._items(value, depth)
        if base is not None or kind in (range, type({}.values())):
            return self._items(value, depth)
        return "other", repr(value)

    def _other(self, value: Any, own: bool, depth: int) -> Any:
        """A function of Python, an object of a class that extends ``list`` or ``int``, or no data at all."""
        if not own:
            module, path = libraries.place_of(value)
            if path:
                return "other", ".".join(path if module == "builtins" else [module, *path])
            with contextlib.suppress(wire.NotPlainError):
                return self.read(wire.base_value(value), depth)
        elif issubclass(type(value), StudentObject) and (base := value._pg_peer.base(value)) is not None:
            return self.read(base[0], depth)
        raise _Unclear(f"у відповіді є {_called(value)}" if depth else _called(value))

    def _items(self, items: Iterable[Any], depth: int, most: int = MAX_ALL_ITEMS) -> list[Any]:
        if type(items) is list and len(items) <= self.room and _SIMPLE.issuperset(map(type, items)):
            self.room -= len(items)
            return items.copy()
        read: list[Any] = []
        for item in items:
            self.room -= 1
            if self.room < 0 or len(read) == most:
                self.cut = True
                return [*read, MORE]
            read.append(self.read(item, depth + 1))
        return read

    def _pairs(self, pairs: Iterable[Any], depth: int) -> list[Any]:
        read: list[Any] = []
        for key, value in pairs:
            self.room -= 1
            if self.room < 0:
                self.cut = True
                return [*read, [MORE, MORE]]
            read.append([self.read(key, depth + 1), self.read(value, depth + 1)])
        return read

    def _of_library(self, value: Any, depth: int) -> Any:
        numpy, pandas = sys.modules.get("numpy"), sys.modules.get("pandas")
        if pandas is not None:
            if value is pandas.NaT or value is pandas.NA:
                return EMPTY
            if isinstance(value, pandas.Timestamp):
                return self.read(value.to_pydatetime(warn=False), depth)
            if isinstance(value, pandas.Timedelta):
                return self.read(value.to_pytimedelta(), depth)
            if isinstance(value, (pandas.DataFrame, pandas.Series)):
                index = value.index
                counted = index.name is None and pandas.api.types.is_integer_dtype(index.dtype)
                if counted:
                    labels = [one if type(one) is int else EMPTY for one in index[: max(self.room, 0)].tolist()]
                else:  # ``groupby`` and ``value_counts`` name the index: it holds marks or years
                    labels = self._items(index, depth)
                if isinstance(value, pandas.DataFrame):
                    return "table", [[self.read(name, depth + 1), self._cells(one, depth)] for name, one in value.items()], labels, counted
                cells = self._cells(value, depth)
                return _labelled(cells, labels) if labels and not counted else ("rows", cells, labels)
        if numpy is not None and isinstance(value, (numpy.ndarray, numpy.generic)):
            if value.dtype.kind in "mM":
                value = value.astype(f"{value.dtype.kind}8[us]")
            if isinstance(value, numpy.ndarray) and value.size > max(self.room, 0):
                value, self.cut = value.flat[: max(self.room, 0)], True
            data = value.tolist()
            if isinstance(data, numpy.generic):  # a long double stays what it is
                data = complex(data) if data.dtype.kind == "c" else float(data)  # type: ignore[arg-type]
            return self.read(data, depth)
        module, path = libraries.place_of(value)
        if path:
            return "other", ".".join([module, *path])
        if isinstance(value, collections.abc.Iterable):  # an index, a polynomial
            return self._items(value, depth)
        return "other", repr(value)

    def _cells(self, column: Any, depth: int) -> list[Any]:
        """``None`` and ``nan`` are the same empty cell of a table."""
        cells = self._items(column.array, depth)
        return [EMPTY if one is None or _is_nan(one) else one for one in cells]


def _labelled(cells: list[Any], labels: list[Any]) -> tuple[str, list[Any]]:
    return "map", [list(pair) for pair in zip(labels, cells, strict=False)]


def _called(value: Any) -> str:
    """An object of the program, as a person would call it."""
    if issubclass(type(value), Missing):
        value = vars(value).get("_pg_value", value)
    kind, name = type(value), ""
    is_class = issubclass(kind, (type, StudentClass))
    if not is_class and not (issubclass(kind, StudentFunction) or isinstance(value, _FUNCTIONS)):
        return f"об'єкт {kind.__name__}"
    try:
        name = str(value.__name__)
    except StudentGoneError:
        raise
    except Exception:  # noqa: BLE001 - it has no name, or the program does not tell it
        name = ""
    return f"{'клас' if is_class else 'функція'} {name if name.isidentifier() else ''}".rstrip()


_FUNCTIONS = (types.FunctionType, types.BuiltinFunctionType, types.MethodType, functools.partial)


class _Lender:
    """The program gets copies of the data. What it does with them is its own business: it may take a list apart.

    Only the data in ``live`` are given as they are, as Python does it. That is what the line shows after the program
    has had it, ``add(xs, 5), xs``, and what the reference changes, where the answers depend on that: ``sort(xs)``.
    """

    def __init__(self, live: AbstractSet[str] | None) -> None:
        self.live = live  # ``None``: all the data
        self.copies: dict[str, Any] = {}  # the last one of each
        self._given: dict[tuple[str, int], tuple[Any, bytes]] = {}  # with what was in it

    def __call__(self, name: str, value: Any) -> Any:
        objects: dict[int, Any] = {}  # of the program: they stay what they are
        if not _can_change(value) or not (now := _frozen(value, objects)):
            return value
        if self.live is not None and name not in self.live:
            if name not in self.copies or _frozen(self.copies[name]) != now:
                self.copies[name] = copy.deepcopy(value, objects)
            value = self.copies[name]  # the program may have it already
        self._given.setdefault((name, id(value)), (value, now))
        return value

    def changed(self) -> set[str]:
        return {name for (name, _), (value, before) in self._given.items() if _frozen(value) != before}


class _Near:
    """``f(xs) * len(xs) == sum(xs)`` of a condition: fractions are compared as in an answer, all the rest as Python does it."""

    def __init__(self, block: Block, case: Case) -> None:
        self._block, self._case, self._rule = block, case, Rule()

    def __call__(self, names: str, *values: Any) -> Any:
        """``values`` is one longer than ``names``: ``0 <= x < 5``."""
        result: Any = True
        for number, (name, a, b) in enumerate(zip(names.split(), values, values[1:], strict=False)):
            if number and not result:
                break
            result = getattr(operator, name)(a, b)
            if name not in ("eq", "le", "ge"):
                continue
            if _is_of_library(result) and getattr(result, "ndim", 0):
                result = self._each(a, b, result)
            elif not result:
                result = self._same(a, b)
        return result

    @functools.cached_property
    def _scale(self) -> float:
        return scales_of(self._block, self._case)[0]

    def _same(self, a: Any, b: Any) -> bool:
        a, b = (one.item() if _is_of_library(one) and getattr(one, "ndim", 1) == 0 else one for one in (a, b))
        if isinstance(a, (float, complex)) or isinstance(b, (float, complex)):
            return _is_number(a) and _is_number(b) and self._rule.numbers(a, b, self._scale)
        if type(a) is not type(b) or type(a) not in (list, tuple, dict) or len(a) != len(b):
            return bool(a == b)
        if type(a) is dict:
            return a.keys() == b.keys() and all(self._same(value, b[key]) for key, value in a.items())
        return all(map(self._same, a, b))

    def _each(self, a: Any, b: Any, result: Any) -> Any:
        """Of two arrays."""
        with contextlib.suppress(Exception):  # texts, for example
            distance = abs(a - b)
            if distance.dtype.kind in "fc":
                return result | (distance <= self._rule.near * (abs(b) + 1e-3 * self._scale))
        return result


def ask(block: Block, case: Case, program: Any, like: Answers | None = None) -> Answers:
    """What the program answers to an example: one answer for each step.

    ``like`` are the answers of the reference. They tell what to look at when nothing is returned, and
    where to stop reading an endless answer.
    """
    if isinstance(program, _NotLoaded):
        return [("refused", program.why)]
    if (peer := vars(replaced).get("PEER")) is not None:
        peer.start_example()
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        if block.script:
            return [_typed(case["steps"][0][1]["_typed"], program.__name__, out, work=like is not None)]
        lender = _Lender(block.live)
        space = block.space() | {"_lent": lender, "_near": _Near(block, case)}
        for name in block.uses:  # only these: each of them is a question to the program
            try:
                space[name] = getattr(program, name)
            except AttributeError:
                return [("refused", f"у програмі немає {name}")]
        try:
            space |= (data := copy.deepcopy(case["data"]))
            for line in block.repeated:
                eval(line.code, space)
            space |= data
            for line in block.asked:
                eval(line.code, space)
        except StudentGoneError:
            raise
        except (Exception, SystemExit) as error:  # noqa: BLE001 - whatever the program raises is its answer
            return [("refused", _refusal(error))]
        answers = []
        for step, (number, holes) in enumerate(case["steps"]):
            wanted = like[step] if like and step < len(like) else None
            given = {} if block.scenario else case["data"] | holes  # as they were before any question
            answers.append(_answer(block, block.actions[number], space | copy.deepcopy(holes), given, out, wanted))
        if like is None:
            block.touched |= lender.changed()
        return answers


def _refusal(error: BaseException) -> str:
    return describe(error)[:1000]


class _Keyboard(io.StringIO):
    """The lines that are typed in. ``cuts`` says how much of ``out`` was there each time the program read."""

    def __init__(self, lines: Iterable[str], out: io.StringIO) -> None:
        super().__init__("".join(f"{line}\n" for line in lines))
        self.out = out
        self.cuts: list[int] = []

    def read(self, *size: Any) -> str:
        self.cuts.append(self.out.tell())
        return super().read(*size)

    def readline(self, *size: Any) -> str:
        self.cuts.append(self.out.tell())
        return super().readline(*size)


@contextlib.contextmanager
def _typing(lines: Iterable[str], out: io.StringIO) -> Iterator[list[int]]:
    """Meanwhile ``input()`` and ``sys.stdin`` of the program have these lines and nothing more."""
    typed = _Keyboard(lines, out)

    def read(_prompt: object = "", /) -> str:
        line = typed.readline()
        if not line:
            raise EOFError("EOF when reading a line")
        return line.removesuffix("\n")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "stdin", typed)
        patch.setattr(builtins, "input", read)
        yield typed.cuts


def _typed(lines: list[str], name: str, out: io.StringIO, *, work: bool) -> tuple[str, Any]:
    """What a program prints when these lines are typed in for it.

    A student may write ``input()`` at the end, to see the window until a key is pressed. What such a program has
    printed is compared as usual, but the reference has to manage with the lines that the teacher has described.
    """
    with _typing(lines, out) as cuts:
        try:
            runpy.run_module(name, run_name="__main__")
        except SystemExit:
            pass
        except StudentGoneError:
            raise
        except Exception as error:  # noqa: BLE001 - whatever the program raises is its answer
            if work and isinstance(error, EOFError):
                return "ok", ("printed", out.getvalue(), "", cuts, _refusal(error))
            return "refused", _refusal(error)
    return "ok", ("printed", out.getvalue(), "", cuts)


def _pieces(given: Sequence[Answers]) -> list[list[list[str]]]:
    """For each example the lines that a program has printed before each time it read something, and after the last one."""
    found = []
    for [(_, value)] in given:
        text, cuts = (value[1], value[3]) if _mark(value) == "printed" else ("", [])
        found.append([text[start:end].splitlines() for start, end in itertools.pairwise([0, *cuts, len(text)])])
    return found


def _take_prompts(pieces: list[list[list[str]]]) -> list[str]:
    """Take away what is printed before the program reads, the same in all examples: ``print("n = ")``, a title."""
    asked = []
    for number in range(max(map(len, pieces), default=1) - 1):  # no pieces when no example is left
        here, same = [piece[number] for piece in pieces if number < len(piece) - 1], 0
        while all(len(lines) > same for lines in here) and len({lines[-1 - same] for lines in here}) == 1:
            same += 1
        if same:
            asked += here[0][-same:]
            for lines in here:
                del lines[-same:]
    return asked


def _without_prompts(given: Sequence[Answers], *, alike: bool, answer: Callable[[tuple[str, ...]], bool] = lambda _: True) -> list[Answers]:
    """What a program prints without the words with which it asks for a line.

    Before it reads, these are the lines that are the same in all examples (``alike``), and those whose words cannot
    be a part of an ``answer``.
    """
    pieces = _pieces(given)
    if alike:
        _take_prompts(pieces)
    bare: list[Answers] = []
    for [(kind, value)], (*before, last) in zip(given, pieces, strict=True):
        if _mark(value) == "printed":
            lines = [line for line in itertools.chain(*before) if answer(_words(line))]
            value = ("printed", "\n".join(lines + last), "нічого, крім запрошень до вводу" if value[1].strip() else "", [], *value[4:])
        bare.append([(kind, value)])
    return bare


def _words(line: str) -> tuple[str, ...]:
    """With nothing in place of a number, or of several numbers."""
    words = ("" if _NUMBER.fullmatch(word) or _DATE.fullmatch(word) else word for word in _PRINTED.findall(line))
    return tuple(word for word, _ in itertools.groupby(words))


def _texts(given: Sequence[Answers]) -> list[str]:
    return [value[1] for [(_, value)] in given]


def _asks(given: Sequence[Answers]) -> tuple[str, str]:
    """What the reference prints before it reads a line, for the teacher: what is not compared, and what is."""
    pieces = _pieces(given)
    asked = _take_prompts(pieces)
    if not any(line.strip() for piece in pieces for line in itertools.chain(*piece)):  # there is nothing else to compare
        asked, pieces = [], _pieces(given)
    told = [line for *before, _last in pieces for line in itertools.chain(*before)]
    return _quoted(asked, 3), _quoted(told, 2)


def _quoted(lines: Iterable[str], most: int) -> str:
    different = [*dict.fromkeys(line.strip() for line in lines if line.strip())]
    text = ", ".join(f"«{_short(_visible(line), 60)}»" for line in different[:most])
    return f"{text} і ще {len(different) - most}" if len(different) > most else text


def _shortened(got: Answers, one: Example, rule: Rule) -> Answers:
    """The same answer, but not much longer than the right one: a hundred of them have to be kept."""
    [(kind, value)], [(_, right)] = got, one.answers
    room = 10_000 + 10 * len(right[1]) + 100 * len(one.case["steps"][0][1]["_typed"])
    if _mark(value) != "printed" or len(value[1]) <= room:
        return got
    if agree(got, one.answers, rule, one.scale, scenario=False):
        return one.answers  # there are only many spaces
    return [(kind, ("printed", f"{value[1][:room]}\n...", *value[2:]))]


def _as_it_asks(typed: Sequence[Answers], recorded: Sequence[Example], rule: Rule) -> Iterator[tuple[Example, Answers, Answers]]:
    """What is compared when a program reads lines: a statement seldom says how it has to ask for them.

    So the answers may agree without the prompts of the program and those of the reference. A prompt has a word that is
    in no right answer, or it is like none of their lines. But all examples are looked at in the same way: with another
    one for each of them a program could have two guesses.
    """
    right = [one.answers for one in recorded[: len(typed)]]

    def wrong(way: tuple[Sequence[Answers], Sequence[Answers]]) -> int:
        return sum(not agree(*pair, rule, one.scale, scenario=False) for one, *pair in zip(recorded, *way, strict=False))

    best = typed, right
    if typed and wrong(best):
        ways = []
        for answers in (_without_prompts(right, alike=True), right):
            if any(map(str.strip, texts := _texts(answers))):
                lines = {("",), *(_words(line) for text in texts for line in text.splitlines())}  # numbers alone too
                known = set(itertools.chain(*lines)).issuperset
                rules = (len(typed) > 1, known), (False, known), (False, lines.__contains__)
                ways += [(_without_prompts(typed, alike=alike, answer=answer), answers) for alike, answer in rules]
        best = min([*ways, best], key=wrong)
    return zip(recorded, *best, strict=False)


class _NotLoaded:
    """In place of a program that has raised an exception while it was loaded: its answer to everything."""

    def __init__(self, why: str) -> None:
        self.why = why


def _loaded(name: str, uses: Sequence[str]) -> Any:
    if not uses:  # only ``keyboard``: such a program is not loaded but run, for every example anew
        return types.SimpleNamespace(__name__=name)
    try:
        return importlib.import_module(name)
    except StudentGoneError:
        raise
    except (Exception, SystemExit) as error:  # noqa: BLE001 - whatever the program raises is its answer
        why = _refusal(error)
        if isinstance(error, EOFError):
            why += '. Програма читає клавіатуру, щойно її завантажили: сховайте це під if __name__ == "__main__"'
        return _NotLoaded(why)


def _answer(
    block: Block, line: _Line, space: dict[str, Any], given: dict[str, Any], out: io.StringIO, like: tuple[str, Any] | None
) -> tuple[str, Any]:
    """The answer to one question. Besides what ``_Reader`` gives, its value may be:

    ``("printed", text, note)`` or ``("changed", [[name, value], ...], note)`` when nothing is returned
    (a whole program has one part more, how much was printed each time it read a line, and perhaps how it broke off),
    ``("nothing", note)`` when the reference returns something here, ``("raised", "ValueError")``. A
    note is for a person: it says what the program did instead. ``("held", True, "i = 5", [0])`` is of
    a condition. The last list has the numbers of questions to which an empty answer is a usual one.
    """
    wanted = like[1] if like else None
    kind = _mark(wanted)
    data = [name for name in sorted(line.data) if _can_change(space.get(name))]
    before = _state(space, [name for name in data if name not in given])
    start = out.tell()
    notes: dict[int, Any] = {}

    def note(number: int, value: Any) -> Any:
        notes[number] = value
        return value

    try:
        value = eval(line.code, space | {"_note": note})
        if block.condition:
            noted = _noted(block, notes, space)
            empty = [number for number, one in sorted(notes.items()) if block.stretches and _is_empty(one)]
            if value and wanted and not set(empty) <= set(wanted[3]):
                return "ok", ("held", False, f"порожня відповідь: {noted}", empty)
            return "ok", ("held", bool(value), noted, empty)
        if kind == "changed":
            reader = _Reader(*_limits(wanted))
            after = [[name, reader.read(space[name])] for name, _ in wanted[1]]
            before |= _state(given, [name for name, _ in after if name in given])
            same = all(_text(now) == _text(before.get(name)) for name, now in after)
            returned = "" if value is None else f"повернуто {_brief(value)}, а "
            return "endless" if reader.cut else "ok", ("changed", after, f"{returned}дані не змінилися" if same else "")
        if kind == "printed":
            text = out.getvalue()[start:]
            nothing = "" if value is None else f"повернуто {_brief(value)}, а надруковано нічого"
            return "ok", ("printed", text, "" if text.strip() else nothing)
        reader = _Reader(*_limits(wanted)) if like else _Reader()
        plain = reader.read(value)  # the program still works while its generator is read
    except _Unclear as error:
        return "object", str(error)
    except StudentGoneError:
        raise
    except (Exception, SystemExit) as error:  # noqa: BLE001 - whatever the program raises is its answer
        if isinstance(error, UnexpectedObjectError):  # of the judge: ``f(x) + 1`` with an object that would do it
            return "refused" if like else "object", "у відповіді об'єкт замість звичайних даних"
        if any(cls.__name__ in block.errors and block.errors[cls.__name__] in (None, cls) for cls in type(error).__mro__):
            return "ok", ("raised", block.raises)
        asked = _noted(block, notes, space)
        return "refused", _refusal(error) + (f" ({asked})" if asked else "")
    if plain is not None or block.raises:
        return "endless" if reader.cut else "ok", plain
    text = out.getvalue()[start:]
    before |= _state(given, [name for name in data if name in given])
    space |= space["_lent"].copies
    changed = [[name, now] for name, now in _state(space, data).items() if _text(now) != _text(before.get(name))]
    if like is None:
        return "ok", ("changed", changed, "") if changed else ("printed", text, "") if text.strip() else None
    if changed or text.strip():
        return "ok", ("nothing", f"None, а {_changes(changed) if changed else 'надруковано ' + _visible(text.strip())}")
    return "ok", None


def _is_empty(value: Any) -> bool:
    """An empty list, array or table, or one that has such an item."""
    if type(value) in (list, tuple):
        return not value or any(map(_is_empty, value))
    return _is_of_library(value) and getattr(value, "size", 1) == 0


def _is_of_library(value: Any) -> bool:
    return type(value).__module__.partition(".")[0] in LIBRARIES.values()


def _can_change(value: Any) -> bool:
    return isinstance(value, tuple) or wire.container_kind(type(value)) is not None


def _state(space: dict[str, Any], names: Iterable[str]) -> dict[str, Any]:
    """What is in the data now, to see whether the program changes it."""
    state = {}
    for name in names:
        with contextlib.suppress(_Unclear):
            state[name] = _Reader().read(space[name])
    return state


def _limits(wanted: Any) -> tuple[int, int]:
    """How much of an answer to read when the reference has this one: a bit more, to see that it is longer."""
    lists = [value for value in _inside(wanted) if isinstance(value, list)]
    return 1 + max(map(len, lists), default=0), 100 + 2 * sum(map(len, lists))


def _inside(value: Any) -> Iterator[Any]:
    """The value and everything in it."""
    yield value
    if isinstance(value, (list, tuple)):
        for one in value:
            yield from _inside(one)


def _noted(block: Block, notes: dict[int, Any], space: dict[str, Any]) -> str:
    """What the program has answered while a condition was checked: ``i = 5``."""
    data = {name: value for name, value in space.items() if name not in block.program and name not in ("__builtins__", "_lent", "_near")}
    short = {  # stand in the question instead of their names: ``root(5)``
        name: _as_code(value) for name, value in data.items()
        if name[0] == "_" or type(value) in (int, float, bool, str) and not _is_big(value)
    }
    texts = {}
    for number, value in sorted(notes.items()):
        question = _Put(short).visit(copy.deepcopy(block.questions[number]))
        texts[_short(ast.unparse(question), 80)] = _brief(value)
    return _short(", ".join(f"{question} = {answer}" for question, answer in texts.items()), 300)


# --- how an answer looks ----------------------------------------------------------------


def said(block: Block, answers: Answers, *, labels: bool = False) -> str:
    """The last of these answers for a person. The numbers of rows are shown when ``labels`` matter."""
    kind, value = answers[-1]
    if labels and _mark(value) == "rows":
        value = _labelled(*value[1:])
    mark = _mark(value)
    if kind not in ("ok", "endless"):
        text = _visible(value)
    elif mark == "printed":
        text, end = _visible(value[1]).strip("\n") if value[1].strip() else value[2], "".join(value[4:])
        text = f"{text} ({end})" if text and end else text or end or "нічого не надруковано"
    elif mark == "changed":
        text = value[2] or _changes(value[1])
    elif mark == "nothing":
        text = value[1]
    elif mark == "held":
        text = f"{value[1]} ({value[2]})" if value[2] else str(value[1])
    elif mark == "raised":
        text = f"виняток {value[1]}"
    else:
        text = _shown(value)
    return _short(text + (", без винятку" if block.raises and kind == "ok" and mark != "raised" else ""), MAX_SAID)


def _changes(changed: list[Any]) -> str:
    named = [f"{name} = {_shown(value)}" for name, value in changed if name[0] != "_"]
    others = [_shown(value) for name, value in changed if name[0] == "_"]
    return ", ".join([*named, *([f"дані стали {' і '.join(others)}"] if others else [])])


def _shown(value: Any) -> str:
    """Plain data the way Python prints it."""
    if isinstance(value, list):
        return f"[{', '.join(map(_shown, value))}]"
    if not isinstance(value, tuple):
        try:
            return repr(value)
        except ValueError:  # a number of more than 4300 digits
            return hex(value)
    kind, *rest = value
    if kind == "tuple":
        return f"({', '.join(map(_shown, rest[0]))}{',' if len(rest[0]) == 1 else ''})"
    if kind == "set":
        return f"{{{', '.join(map(_shown, sorted(rest[0], key=_order)))}}}" if rest[0] else "set()"
    if kind in ("map", "table"):
        pairs = "{" + ", ".join("..." if key == MORE else f"{_shown(key)}: {_shown(one)}" for key, one in rest[0]) + "}"
        index = f", index={_shown(rest[1])}" if len(rest) > 1 and rest[1] and not rest[2] else ""
        return pairs if kind == "map" else f"pd.DataFrame({pairs}{index})"
    if kind in ("keys", "rows"):
        return _shown(rest[0])
    return rest[0] if kind == "other" else {MORE: "...", EMPTY: "nan"}[value]


def _brief(value: Any) -> str:
    if isinstance(value, Iterator):
        return "генератор"  # reading it here would leave nothing for the others
    try:
        return _short(_shown(_Reader(room=100).read(value)), 120)
    except _Unclear as error:
        return str(error)


def _visible(text: str) -> str:
    """Line breaks stay, other characters that nobody sees become ``\\x1b``."""
    return "".join(
        one if one.isprintable() or one == "\n" else "    " if one == "\t" else one.encode("unicode_escape").decode()
        for one in text[: 100 * MAX_SAID]
    )


def _short(text: str, most: int) -> str:
    return text if len(text) <= most else f"{text[: most - most // 3 - 5]} ... {text[-(most // 3) :]}"


# --- two answers ------------------------------------------------------------------------

_FRACTION = re.compile(r"((?<![\d.])-?\d+\.\d+(?!\.?\d))")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
_DATE = re.compile(r"\d+(?:\.\d+){2,}")  # or a version, or an address: no number at all
_WORD = rf"\w+?(?=(?<!\d){_DATE.pattern})|\w+"  # ``v`` in ``v1.10.4``
_PRINTED = re.compile(rf"{_DATE.pattern}|(?:(?<![\w.)\]])-(?!{_DATE.pattern}))?{_NUMBER.pattern[2:]}|{_WORD}|[^\w\s]")
_IN_BRACES = re.compile(r"""\{(?:[^{}'"]++|'(?:[^'\\]|\\.)*+'|"(?:[^"\\]|\\.)*+")*+\}?""")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float, complex, fractions.Fraction, decimal.Decimal))


def _is_nan(value: Any) -> bool:
    return isinstance(value, float) and math.isnan(value)


class Rule:
    """How two answers are compared.

    Floats are the same when they differ by ``near`` of their size, or of a thousandth of ``scale``: rounding makes
    such differences between right programs, see ``Record._find_scales``. ``step`` is one unit of the last digit where
    the line has ``round(f(x), 2)``. ``bools``: the reference says only yes or no, so ``None`` is a no.
    """

    def __init__(self, near: float = 1e-6, step: float = 0.0, bools: bool = False) -> None:
        self.near, self.step, self.bools = near, step, bools

    def agree(self, right: Any, value: Any, scale: float) -> bool:
        """``right`` is from the reference."""
        kind, other = _mark(right), _mark(value)
        if kind == "printed":
            return kind == other and self._printed(right[1], value[1], scale)
        if kind == "changed":
            return kind == other and self.same(right[1], value[1], scale)
        if kind in ("held", "raised"):
            return kind == other and right[1] == value[1]
        value = None if other == "nothing" else value
        if self.bools:
            return right is (bool(value[1]) if other in ("tuple", "set", "keys", "map", "rows") else bool(value))
        return self.same(right, value, scale)

    def same(self, a: Any, b: Any, scale: float) -> bool:
        if a == b:
            return True
        if _is_number(a):
            return _is_nan(a) if b == EMPTY else _is_number(b) and self.numbers(a, b, scale)
        if a is None:
            return b == EMPTY
        if isinstance(a, (str, bytes)):
            return type(a) is type(b) is str and self._alike(a, b, scale)
        if a == EMPTY:
            return b is None or _is_nan(b)
        if _mark(a) == _mark(b) == "table":
            return self._tables(*a[1:], *b[1:], scale)
        if _mark(a) == "map" and _mark(b) == "rows":
            b = _labelled(*b[1:])
        elif _mark(a) == "rows" and _mark(b) == "map":
            if self._may_be_rows(key for key, _ in b[1]) and self.same(a[1], [cell for _, cell in b[1]], scale):
                return True
            a = _labelled(*a[1:])
        (kind, items), (other, theirs) = _opened(a), _opened(b)
        if kind in ("set", "keys"):
            return other in ("list", "set", "keys") and self._any_order(items, theirs, scale)
        if kind == "map":
            return kind == other and self._any_order(items, theirs, scale)
        if kind != "list" or other not in ("list", "keys") or len(items) != len(theirs):
            return False
        return all(self.same(one, another, scale) for one, another in zip(items, theirs, strict=True))

    @staticmethod
    def _may_be_rows(labels: Iterable[Any]) -> bool:
        """Two right programs often have different numbers of rows, so these are not compared."""
        return all(type(one) is int for one in labels)

    def _tables(
        self, columns: list[Any], labels: list[Any], counted: bool, others: list[Any], theirs: list[Any], theirs_counted: bool, scale: float
    ) -> bool:
        if counted and (theirs_counted or self._may_be_rows(theirs)):
            alike = self._any_order(columns, others, scale)
            if alike or theirs_counted:
                return alike
        columns, labels = _by_label(columns, labels)
        others, theirs = _by_label(others, theirs)
        return self.same(labels, theirs, scale) and self._any_order(columns, others, scale)

    def numbers(self, a: Any, b: Any, scale: float) -> bool:
        if isinstance(a, int) and isinstance(b, int):
            return abs(a - b) <= self.step
        try:
            x, y = complex(a), complex(b)
            size, distance = max(abs(x), abs(y)), abs(x - y)
        except OverflowError:  # 10 ** 400 and a float
            return False
        if cmath.isnan(x) or cmath.isnan(y):
            return cmath.isnan(x) and cmath.isnan(y)
        if math.isinf(size):
            return x == y
        if self.step:  # the teacher has said how exact the answer is
            return distance <= max(self.step, 1e-12 * size)
        if isinstance(a, int) != isinstance(b, int) and _is_part(x, y):
            return False
        return distance <= self.near * max(size, 1e-3 * scale)

    def _any_order(self, a: list[Any], b: list[Any], scale: float) -> bool:
        if len(a) != len(b):
            return False
        left = collections.Counter(map(_text, b))
        rest = []
        for one in a:
            if left[key := _text(one)]:
                left[key] -= 1
            else:
                rest.append(one)
        theirs = []
        for one in b:
            if left[key := _text(one)]:
                left[key] -= 1
                theirs.append(one)
        pairs = zip(sorted(rest, key=_order), sorted(theirs, key=_order), strict=True)
        missed = [pair for pair in pairs if not self.same(*pair, scale)]
        if len(missed) > 300:
            return False
        others = [one for _, one in missed]  # almost equal floats may stand in another order
        for one, _ in missed:
            found = next((n for n, another in enumerate(others) if self.same(one, another, scale)), None)
            if found is None:
                return False
            del others[found]
        return True

    def _printed(self, a: str, b: str, scale: float) -> bool:
        """Words and numbers matter, spaces do not."""
        a, b = _sets_in_order(a), _sets_in_order(b)
        words = itertools.zip_longest(_PRINTED.finditer(a), _PRINTED.finditer(b))  # one of them may be a million words long
        return all(one and other and self._word(one[0], other[0], scale) for one, other in words)

    def _word(self, a: str, b: str, scale: float) -> bool:
        if a == b or not (_NUMBER.fullmatch(a) and _NUMBER.fullmatch(b)):
            return a == b
        whole = a.removeprefix("-").isdecimal(), b.removeprefix("-").isdecimal()
        if all(whole) or (any(whole) and _is_part(float(a), float(b))):
            return False  # 09:05 is not 9:5
        return self._alike(a, b, scale) or self.numbers(float(a), float(b), scale)

    def _alike(self, a: str, b: str, scale: float) -> bool:
        """Two texts that differ only by one unit of the last digit in some numbers: ``0.12`` and ``0.13``.

        ``0.8900000000000001`` is what Python makes of a number that nobody has rounded, so it is compared as a number.
        In a column its digits take the place of spaces: ``f"{x:>20}"``.
        """
        x, y = _FRACTION.split(_sets_in_order(a)), _FRACTION.split(_sets_in_order(b))
        if len(x) != len(y):
            return False
        for place in range(1, len(x), 2):
            one, other = x[place], y[place]
            digits, numbers = len(one.partition(".")[2]), (float(one), float(other))
            if len(other.partition(".")[2]) == digits and abs(numbers[0] - numbers[1]) <= 1.001 * 10.0**-digits:
                continue
            exact = max(len(text.lstrip("-0.").replace(".", "")) for text in (one, other)) >= 15
            if not (exact and self.numbers(*numbers, scale)):
                return False
            for some in (x, y):
                some[place - 1], some[place + 1] = some[place - 1].rstrip(" "), some[place + 1].lstrip(" ")
        return x[::2] == y[::2]


def _sets_in_order(text: str) -> str:
    """``{14, 6}`` is ``{6, 14}``: which item Python shows first depends on how the set was made."""

    def put(found: re.Match[str]) -> str:
        try:
            with warnings.catch_warnings(action="ignore"):
                shown = ast.parse(found[0], mode="eval").body
            items = [ast.unparse(one) for one in shown.elts] if isinstance(shown, ast.Set) else []
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return found[0]
        if f"{{{', '.join(items)}}}" != found[0]:
            return found[0]
        items.sort(key=lambda item: (0, float(item), item) if _NUMBER.fullmatch(item) else (1, 0.0, item))
        return f"{{{', '.join(items)}}}"

    return _IN_BRACES.sub(put, text) if "{" in text and len(text) <= MAX_ALL_ITEMS else text


def _is_part(whole: complex, broken: complex) -> bool:
    """A half of a million is only a millionth of it, but ``n / 2`` is not ``n // 2``. Rounding makes less of a mistake."""
    return abs(whole - broken) >= 0.25 and abs(whole) < 1e12


def _opened(value: Any) -> tuple[str, Any]:
    if isinstance(value, list):
        return "list", value
    kind = _mark(value)
    return "list" if kind in ("tuple", "rows") else kind, value[1] if kind and len(value) > 1 else None


def _by_label(columns: list[Any], labels: list[Any]) -> tuple[list[Any], list[Any]]:
    """The rows of a table that have labels, in the order of these labels: ``groupby`` sorts them, a loop does not."""
    names = sorted(range(len(columns)), key=lambda n: _order(columns[n][0]))
    rows = sorted(range(len(labels)), key=lambda n: [_order(labels[n]), *(_order(columns[k][1][n]) for k in names)])
    return [[name, [cells[n] for n in rows]] for name, cells in columns], [labels[n] for n in rows]


def _order(value: Any) -> tuple[Any, ...]:
    """To sort any plain data: what is almost equal comes together."""
    if _is_number(value):
        try:
            size = complex(value)
        except OverflowError:
            return 0, math.inf if value > 0 else -math.inf, 0.0
        return (1, 0.0, 0.0) if cmath.isnan(size) else (0, float(f"{size.real:.5g}"), float(f"{size.imag:.5g}"))
    if isinstance(value, str):
        return 2, value
    if isinstance(value, list) or (isinstance(value, tuple) and len(value) > 1 and isinstance(value[1], list)):
        return 3, [_order(one) for one in (value if isinstance(value, list) else value[1])]
    return 4, repr(value)


def differs_at(got: Answers, expected: Answers, rule: Rule, scale: float, *, scenario: bool) -> int | None:
    """The first step where the program does not agree with the reference."""
    for step, (one, (_, right)) in enumerate(zip(got, expected, strict=False)):
        if not _agrees(one, right, rule, scale, scenario):
            return step
    return None if len(got) == len(expected) else min(len(got), len(expected)) - 1


def agree(got: Answers, expected: Answers, rule: Rule, scale: float, *, scenario: bool) -> bool:
    return differs_at(got, expected, rule, scale, scenario=scenario) is None


def _agrees(one: tuple[str, Any], right: Any, rule: Rule, scale: float, scenario: bool) -> bool:
    kind, value = one
    if kind == "refused":
        return False
    if right is None and scenario:  # nothing to compare: ``s.push(1)`` may return the stack
        return True
    if kind == "object":  # always a yes, such as a match of ``re``
        return rule.bools and right is True
    return kind == "ok" and rule.agree(right, value, scale)


def _numbers_in(value: Any) -> Iterator[Any]:
    return filter(_is_number, _inside(value))


def _biggest(numbers: Iterable[Any]) -> float:
    big = 0.0
    for number in numbers:
        with contextlib.suppress(OverflowError):  # 10 ** 400
            size = abs(complex(number))
            big = max(big, size) if math.isfinite(size) else big
    return big


def scales_of(block: Block, case: Case) -> tuple[float, float]:
    """The biggest number of the data, but not less than 1, and the biggest of those that ``_nudged`` does not move.

    A sum of such numbers cannot be more exact than they are.
    """
    big, still = max(1.0, block.biggest), block.biggest
    for name, value in _all_data(case):
        with contextlib.suppress(_Unclear):
            moves: Callable[[Any], Any] = _TYPED_FLOAT.fullmatch if name == "_typed" else _is_fraction
            numbers = [*(_NUMBER.findall("\n".join(value)) if name == "_typed" else _numbers_in(_Reader().read(value)))]
            still = max(still, _biggest(number for number in numbers if not moves(number)))
            big = max(big, still, _biggest(filter(moves, numbers)))
    return big, still


def _all_data(case: Case) -> Iterator[tuple[str, Any]]:
    yield from case["data"].items()
    for _, holes in case["steps"]:
        yield from holes.items()


def _is_fraction(number: Any) -> bool:
    return isinstance(number, (float, fractions.Fraction, decimal.Decimal))


def _measured(answers: Answers) -> list[float]:
    """The numbers of an answer that are compared approximately: its fractions, or the whole ones if there are no others."""
    whole: list[float] = []
    broken: list[float] = []
    for _, value in answers:
        if _mark(value) == "printed":
            for word in filter(_NUMBER.fullmatch, _PRINTED.findall(value[1])):
                (whole if word.removeprefix("-").isdecimal() else broken).append(float(word))
            continue
        for one in _numbers_in(value):
            with contextlib.suppress(OverflowError):  # 10 ** 400
                if isinstance(one, complex):
                    broken += [one.real, one.imag]
                else:
                    (whole if isinstance(one, int) else broken).append(float(one))
    return [*filter(math.isfinite, broken or whole)]


# --- the record of the reference --------------------------------------------------------


def _changed(value: Any, move: Callable[[Any], Any]) -> Any:
    """The same data with other fractions: ``move`` tells a new one for each."""
    kind = type(value)
    if _is_fraction(value):
        return kind(move(value))
    if kind in (list, tuple, set, frozenset):
        return kind(_changed(one, move) for one in value)
    if kind is dict:
        return {key: _changed(one, move) for key, one in value.items()}
    if hasattr(kind, "columns"):  # a table
        return value.apply(lambda column: _changed(column, move))
    if hasattr(kind, "__array__") and value.dtype.kind == "f":
        numpy = importlib.import_module("numpy")
        steps = [move(one) - one if isinstance(one, float) and math.isfinite(one) else 0.0 for one in numpy.asarray(value).ravel().tolist()]
        return value + numpy.array(steps).reshape(value.shape)  # a sum of two close numbers is exact, and a mask stays where it is
    return value


def _shifted(number: Any, step: int) -> Any:
    """The number changed by so many thousandths of ``TINY``, which is about 1e-12 of it."""
    return number * (1 + (step * TINY if isinstance(number, float) else step * type(number)(1) / 2**40) / 1000)


_TYPED_FLOAT = re.compile(r"(?<![\w.])-?\d+\.\d+(?![\w.])")


def _with_other_numbers(case: Case, move: Callable[[Any], Any]) -> Case:
    def changed(data: dict[str, Any]) -> dict[str, Any]:
        return {
            name: [_TYPED_FLOAT.sub(lambda found: repr(move(float(found[0]))), line) for line in value]
            if name == "_typed" else _changed(value, move)
            for name, value in data.items()
        }

    return {"data": changed(case["data"]), "steps": [(number, changed(holes)) for number, holes in case["steps"]]}


def _in_other_units(case: Case, way: int, ends: Mapping[float, int]) -> Case | None:
    """All the numbers are a trifle bigger, or smaller, and 0.1, 0.2 and 0.3 are now 1, 2 and 3 times the same number.

    It has few binary digits, so 0.1 + 0.2 is exactly 0.3 there. ``None`` if there is nothing to add, or no room for it.
    """
    numbers = [abs(one) for one in _floats_of(case) if one and math.isfinite(one)]
    places = max((0 if one.is_integer() else -decimal.Decimal(repr(one)).as_tuple().exponent for one in numbers), default=0)
    if len(numbers) < 2 or not places or (most := max(numbers) * 10.0**places) > 2**25:
        return None
    used = round(most).bit_length()  # of 53 digits. Five are for the sums, but the change has to be about 1e-10 or less
    digits = min(40, max(48 - used, min(33, 53 - used))) + (10**places).bit_length()
    unit = 2**digits // 10**places + (way > 0)

    def move(number: Any) -> Any:
        if number in ends or not isinstance(number, float) or not math.isfinite(number):
            return number
        return math.ldexp(round(number * 10.0**places) * unit, -digits)

    return _with_other_numbers(case, move)


def _floats_of(case: Case) -> Iterator[float]:
    for name, value in _all_data(case):
        if name == "_typed":
            yield from map(float, _TYPED_FLOAT.findall("\n".join(value)))
        else:
            with contextlib.suppress(_Unclear):
                yield from (float(one) for one in _numbers_in(_Reader().read(value)) if isinstance(one, float))


def _matrices(value: Any) -> Iterator[Any]:
    """Rows of numbers that are equally long, also among other data."""
    if type(value) in (list, tuple) and value:
        if all(type(row) in (list, tuple) and row for row in value) and len({*map(len, value)}) == 1 and all(
            isinstance(x, int) or (isinstance(x, float) and math.isfinite(x)) for row in value for x in row
        ):
            yield value
        else:
            for one in value:
                yield from _matrices(one)


def _first_zero(rows: Any, size: int, *, search: bool) -> int:
    """The column where elimination meets a zero that it cannot divide by, or ``size``. ``search``: it may take another row.

    The numbers are exact: 7.7 is 77/10 here, and all the fractions are counted by the remainders of a big prime number.
    """
    prime = 2**61 - 1
    exact = [[fractions.Fraction(repr(float(x)) if isinstance(x, float) else x) for x in row[:size]] for row in rows]
    left = [[x.numerator * pow(x.denominator, -1, prime) % prime for x in row] for row in exact]
    for column in range(size):
        best = next((row for row in left if row[column]), left[0]) if search else left[0]
        if not best[column]:
            return column
        left.remove(best)
        share = pow(best[column], -1, prime)
        left = [[(x - row[column] * share * y) % prime for x, y in zip(row, best, strict=True)] for row in left]
    return size


def _is_plain(rows: Any, size: int, *, search: bool) -> bool:
    """Whether no program can miss this zero: until it is there, everybody divides only by 1, 2, 4, 0.5 and so on."""
    picks: list[Callable[[Any], Any]] = [lambda number: 1, abs]  # the first row with a number there, or the biggest one
    for pick in picks if search else picks[:1]:
        left = [[*map(fractions.Fraction, row[:size])] for row in (rows if search else rows[:size])]
        for column in range(size):
            best = max(left, key=lambda row: pick(row[column]) if row[column] else -1)
            if not (by := best[column]):
                break
            if any(x.numerator.bit_length() + x.denominator.bit_length() > 26 for row in left for x in row):  # 0.1 has more
                return False
            if (abs(by.numerator) - 1) & abs(by.numerator):  # the denominators are always such
                return False
            left.remove(best)
            left = [[x - row[column] / by * y for x, y in zip(row, best, strict=True)] for row in left]
    return True


def _zeros(case: Case, *, plain: bool = False) -> set[str]:
    """What the matrices of an example do not have: an "inverse", and in how many corners the determinant is zero.

    ``plain``: only where rounding cannot hide that from any program.
    """
    found = set()
    for rows in itertools.chain.from_iterable(map(_matrices, _plain_data(case))):
        if (size := min(len(rows), len(rows[0]))) <= MAX_MATRIX:
            corner = _first_zero(rows, size, search=False)
            if corner < size and not (plain and not _is_plain(rows, corner + 1, search=False)):
                found |= {"any corner", "corner"} if corner < size - 1 else {"any corner"}
            if _first_zero(rows, size, search=True) < size and not (plain and not _is_plain(rows, size, search=True)):
                found.add("inverse")
    return found


def _holds(answers: Answers) -> bool:
    kind, value = answers[-1]
    return kind == "ok" and type(value) is tuple and value[0] == "held" and value[1]


def _nudged(case: Case, way: int, seed: float, ends: Mapping[float, int] | None = None) -> Case:
    """The same example, but each float is a trifle bigger, or smaller when ``way`` is -1.

    Each goes its own part of the way, or the sum of two would still be equal to the third. With ``ends`` two equal
    numbers go together: one of them may be looked for among the others. Three do not, their mean depends on rounding.
    The numbers of ``ends`` go only up (1) or down (-1), or stay (0).
    """
    chance = random.Random(seed)
    last: dict[Any, int] = {}
    pairs: set[Any] = set()

    def move(number: Any) -> Any:
        size = chance.randint(1000, 1999)
        if ends is not None and number in last:
            size = -last[number] if number in pairs else last[number]
            pairs.add(number)
        last[number] = size
        return _shifted(number, ends[number] * abs(size) * (1 if number > 0 else -1) if ends and number in ends else way * size)

    return _with_other_numbers(case, move)


class _StuckError(Exception):
    """The reference thinks about a trifle bigger numbers so long that perhaps it would never answer."""


@dataclasses.dataclass(slots=True)
class Example:
    """A question with the answers of the reference."""

    case: Case
    answers: Answers
    scale: float = 1.0  # how exact the answers are, for ``Rule``
    still: float = 0.0  # the biggest number that no trifle has changed: a whole one
    change: float = 0.0  # how far the numbers of the answers go when the data change by a trifle


class Record:
    """The examples of one check and the answers of the reference, from the simplest one.

    An example is dropped when the reference refuses it, is slow or gives no number, when it does not
    repeat its answer, and when a change in the 12th digit gives another one: correct programs differ there.
    """

    def __init__(
        self, block: Block, seed: str, count: int, program: Any, budget_ms: float, spent_ms: Callable[[], float],
        *, room: int = MAX_RECORD, own_s: float = MAX_OWN_S, hurry: Callable[[float | None], None] = lambda _: None,
        move: Callable[[int], Any] = lambda _: None,
    ) -> None:
        self.block, self.program, self._seed, self._count = block, program, seed, count
        self._room, self._own_s, self._hurry, self._move = room, own_s, hurry, move
        self.examples: list[Example] = []
        self.bools = False
        self.dropped: collections.Counter[str] = collections.Counter()
        self.refusal = ""  # what the reference has said, or its object, where that is the most frequent reason
        self.edge: Case | None = None  # the simplest of the examples that were dropped as an edge
        self.tiny = False  # some number of the answers is so small that zero would be accepted too
        self.stopped: str | None = None
        self.live: AbstractSet[str] = frozenset()  # data that the reference changes, where the answers depend on that
        self.current: Case = {"data": {}, "steps": []}
        self.moved = 0
        self._refused: list[tuple[Case, str]] = []
        self._broken: list[tuple[Case, str, LineError]] = []
        self._budget, self._spent_ms, self._spent, self._size = budget_ms, spent_ms, 0.0, 0
        self._chance = random.Random(f"{seed}\n{block.text}")
        self._rule = Rule(step=block.unit)
        self._seen: set[bytes] = set()
        self._emptied: collections.Counter[str] = collections.Counter()
        self._said: dict[str, str] = {}  # with the first of the examples that were dropped for this reason

    def make(self) -> Record:
        """``current`` is the example that the program works on: it may hang, and then there is no end."""
        block, fruitless = self.block, 0
        block.live = frozenset() if block.condition else None
        started, waited = time.perf_counter(), self._spent_ms()
        for case in examples(block, self._seed):
            kept, dropped = len(self.examples), self.dropped.total()
            self._add(case)
            fruitless += len(self.examples) == kept and self.dropped.total() == dropped
            if self.stopped or len(self.examples) + self.dropped.total() >= self._count or fruitless > 3 * self._count:
                break
            if time.perf_counter() - started - (self._spent_ms() - waited) / 1000 > self._own_s:
                self.stopped = "slow"
                break
        else:
            self.stopped = "few"
        if not self.examples:
            self.dropped += self._emptied
        if self.dropped["unstable"]:  # it is random, and not only where sets are turned round
            self.dropped["unstable"] += self.dropped.pop("order", 0)
        if self.dropped["order"] > len(self.examples):
            raise LineError(block.last_line, ORDER)
        self._drop_hidden()
        self._even_out()
        self._drop_huge()
        self._find_scales()
        self._lend()
        self.refusal = next((self._said[why] for why, _ in self.dropped.most_common() if why in self._said), "")
        self.examples.sort(key=lambda one: self._place(one.case))
        given = [value for one in self.examples for _, value in one.answers if value is not None or not block.scenario]
        self.bools = bool(given) and all(type(value) is bool for value in given)
        return self

    def _lend(self) -> None:
        """From here on programs get copies of the data, if the answers of the reference are the same with them."""
        block = self.block
        if block.condition:
            block.live, again = block.told | self.live, block.touched & (block.told | self.live)
        else:
            block.live, again = block.told, block.touched - block.told
        for one in self.examples if again else ():
            self.current = one.case
            answers = ask(block, one.case, self.program, one.answers)
            if block.condition:
                self._why(answers)  # it may break its own condition: ``total(xs) == 5 and xs == old``
            elif not agree(answers, one.answers, self._rule, one.scale, scenario=block.scenario):
                self.live = again
                block.live = block.told | again
                break

    def _place(self, case: Case) -> tuple[int, str]:
        """Short examples go in the order of a dictionary: ``f(0)``, ``f(1)``, ``f(2)``."""
        size = case_size(case)
        return size, self.block.show(case) if size < 100 else ""

    def _add(self, case: Case) -> None:
        block, self.current = self.block, case
        _packed(block, case, [], 1.0)  # says which line gives what cannot be written down, or even copied
        answers, took = self._timed(case)
        if block.scenario and len(answers) == len(case["steps"]):
            good = [step for step, (kind, _) in zip(case["steps"], answers, strict=True) if kind != "refused"]
            if len(good) < len(answers):  # ``pop`` of an empty stack
                if not good:
                    self._emptied[self._why(answers)] += 1
                    return
                self.current = case = case | {"steps": good}
                answers, took = self._timed(case)
            key = _fingerprint(block, case)
            if key in self._seen:
                return
            self._seen.add(key)
        why = self._why(answers) or ("slow" if took > self._budget / 3 else "")
        (scale, still), change = scales_of(block, case), 0.0
        if not why:
            try:
                why, change = self._shaky(case, answers, scale, max(LEAST_MS, SLOWER * took))
            except _StuckError:
                why = "stuck"
            self._spent += took
            if self._spent >= self._budget:
                self.stopped = "slow"
        if why.startswith("refused"):
            self._refused.append((case, why))
        if why:
            self.dropped[why] += 1
            if self.dropped["slow"] == 5 or self.dropped["stuck"] == 10:
                self.stopped = "slow"
            if why == "edge":
                self.edge = min(case, self.edge or case, key=self._place)
            return
        self.examples.append(Example(case, answers, scale, still, change))
        self._size += len(_packed(block, case, answers, scale))
        if self._size > self._room:
            self.stopped = "big"

    def _timed(self, case: Case) -> tuple[Answers, float]:
        """Only measured: a program that is stopped in the middle of its work cannot be asked again."""
        start, block = self._spent_ms(), self.block
        answers = ask(block, case, self.program)
        if block.condition and not _holds(answers) and block.touched - self.live and not _zeros(case):
            block.live = frozenset(block.touched)  # ``sort(xs) is None and xs == sorted(xs)``
            if _holds(again := ask(block, case, self.program)):
                answers, self.live = again, block.live
            block.live = self.live
        spent = self._spent_ms() - start
        if self.block.scenario:  # ``push`` may return the stack: this is not compared
            answers = [("ok", None) if kind == "object" else (kind, value) for kind, value in answers]
        return answers, spent

    def _why(self, answers: Answers) -> str:
        """Why these answers cannot be compared with others."""
        for kind, value in answers:
            if kind in ("refused", "object"):
                why = f"refused:{value.partition(':')[0]}" if kind == "refused" else kind
                self._said.setdefault(why, value)
                return why
            if kind == "endless":
                return kind
            mark = value[0] if type(value) is tuple else ""
            if self.block.raises and mark != "raised":
                return "answered"
            if mark == "held" and not value[1]:
                example = self.block.show(self.current).replace("\n", "; ")
                text = f"еталон не виконує цієї умови: {said(self.block, answers)}. Приклад: {_short(example, 200)}. "
                hint = "Якщо це запитання з відповіддю «так» чи «ні», а не умова, візьміть його в bool(...)"
                error = LineError(self.block.last_line, text + hint)
                if not _zeros(self.current):
                    raise error
                self._broken.append((self.current, _word(answers), error))  # perhaps the matrix is to blame
                return "hidden"
        if not _finite(value for _, value in answers) and _finite(_plain_data(self.current)):
            return "infinite"
        return ""

    def _shaky(self, case: Case, answers: Answers, scale: float, limit_ms: float) -> tuple[str, float]:
        """Whether a trifle in the data changes the answer, and if not, how far the numbers in it go."""
        block, chance, numbers, change = self.block, self._chance, sorted(_measured(answers)), 0.0

        def ask_moved(ends: Mapping[float, int] | None = None) -> Iterator[Answers]:
            seed = chance.random()
            for way in (1, -1):
                with self._moving(way):
                    yield self._ask_about(_nudged(case, way, seed, ends), answers, limit_ms)

        def good(again: Answers) -> bool:
            return agree(again, answers, self._rule, scale, scenario=block.scenario)

        def hides_something() -> bool:
            """The reference does not know that some numbers are equal, or that they add up: rounding is in the way."""
            beyond = False
            for way, ends in ((-1, {}), (1, {}), (-1, block.ends)):
                if ends and not beyond:
                    break
                if (other := _in_other_units(case, way, ends)) is None or good(again := self._ask_about(other, answers, limit_ms)):
                    return False
                beyond |= _is_beyond(again, answers)
            return True

        def is_rounded() -> bool:
            """It says that 0.3 * 53 + 0.7 * 63 is less than 60, though the data are whole numbers. See ``pygrader_edges.py``."""
            for way in (4, 5, 6):
                with self._moving(way) as is_question:
                    if is_question is not False and not good(self._ask_about(case, answers, limit_ms)):
                        return True
            return False

        moved = [*ask_moved()]
        if not all(map(good, moved)):  # equal numbers may have to stay equal, and the data never leave their ranges
            ends = block.ends if any(_is_beyond(again, answers) for again in moved) else {}
            moved = [*ask_moved(ends), *ask_moved(dict.fromkeys(ends, 0))]
        if not all(map(good, moved)) or hides_something() or is_rounded():
            if not good(ask(block, case, self.program, answers)):
                return "unstable", 0.0
            for way in (2, 3):  # only the order of sets and of equal items
                with self._moving(way):
                    if not good(self._ask_about(case, answers, limit_ms)):
                        return "order", 0.0
            return "edge", 0.0
        for again in moved:
            if len(others := sorted(_measured(again))) == len(numbers):
                change = max([change, *(abs(a - b) for a, b in zip(numbers, others, strict=True))])
        return "", change

    def _ask_about(self, moved: Case, answers: Answers, limit_ms: float) -> Answers:
        """The reference may never end its work on numbers that nobody has described."""
        started = self._spent_ms()
        self._hurry(limit_ms)
        try:
            again = ask(self.block, moved, self.program, answers)
        finally:
            self._hurry(None)
        if self._spent_ms() - started > limit_ms:
            raise _StuckError
        return again

    @contextlib.contextmanager
    def _moving(self, way: int) -> Iterator[Any]:
        """Meanwhile ``round``, ``int`` and others get a trifle bigger or smaller numbers: 0.125 is rounded in two ways.

        See ``pygrader_edges.py``: with -1 and 2 the program also goes through its sets the other way round, with 1 and 3
        equal items stay in their order when they are sorted, with 4 it compares as if nothing had been rounded, and with
        5 and 6 its averages are a trifle more or less. Without averages these two are no questions: ``False``.
        """
        numpy, pandas = sys.modules.get("numpy"), sys.modules.get("pandas")
        places: list[tuple[Any, str]] = [(builtins, "round")]
        if numpy is not None:
            places += [(numpy, "round"), (numpy, "around")]
        if pandas is not None:
            places += [(pandas.Series, "round"), (pandas.DataFrame, "round")]
        with pytest.MonkeyPatch.context() as patch:
            for owner, name in places if self.moved < MAX_MOVED and way in (1, -1) else ():
                patch.setattr(owner, name, self._moved(getattr(owner, name), way, patch))
            is_question = self._move(way)
            try:
                yield is_question
            finally:
                self._move(0)

    def _moved(self, real: Callable[..., Any], way: int, patch: pytest.MonkeyPatch) -> Callable[..., Any]:
        def moved(value: Any, *digits: Any, **named: Any) -> Any:
            self.moved += 1
            if self.moved >= MAX_MOVED:
                patch.undo()
            if type(value) is int:  # 25 is between 20 and 30
                tens = bool(digits) and type(digits[0]) is int and digits[0] < 0
                return int(real(fractions.Fraction(4 * value + way, 4), *digits)) if tens else real(value, *digits, **named)
            return real(_changed(value, lambda number: _shifted(number, 1000 * way)), *digits, **named)

        return moved

    def _drop_hidden(self) -> None:
        """Some matrices have no inverse, and from some of those rounding hides that: 1 - 1 / 49 * 49 is not zero.

        The reference shows whether it looks for a zero: where everybody sees one, it refuses, or says something that it does
        not say about matrices without it. Where it did not notice such a zero, another right program would.
        """
        told = [*self._refused, *((one.case, _word(one.answers)) for one in self.examples), *((case, word) for case, word, _ in self._broken)]
        some = [(case, word, _zeros(case)) for case, word in told] if any(word for _, word in told) else []
        plain = [(word, _zeros(case, plain=True)) for case, word, zeros in some if zeros]
        hidden: set[int] = set()
        for zero in ("inverse", "corner", "any corner"):
            usual = {word for _, word, zeros in some if zero not in zeros} or {""}
            found = {word for _, word, zeros in some if zero in zeros} - usual
            if found and not any(word in usual and zero in zeros for word, zeros in plain):
                hidden |= {id(case) for case, word, zeros in some if zero in zeros and word in usual}
        for case, _, error in self._broken:
            if id(case) not in hidden:
                raise error
        good = [one for one in self.examples if id(one.case) not in hidden]
        if len(good) < len(self.examples):
            self.dropped["hidden"] += len(self.examples) - len(good)
            self.examples = good

    def _even_out(self) -> None:
        """What a function changes in one example, or prints, is looked at in all of them.

        A list that is already sorted stays as it is, and the program has to leave it so.
        """
        changing: dict[int, set[str]] = collections.defaultdict(set)
        printing: set[int] = set()
        silent = True
        for one in self.examples:
            for (number, _), (_, value) in zip(one.case["steps"], one.answers, strict=True):
                if _mark(value) == "changed":
                    changing[number] |= {name for name, _ in value[1]}
                elif _mark(value) == "printed" and value[1].strip():
                    printing.add(number)
                silent = silent and (value is None or (_mark(value) == "printed" and not value[1].strip()))
        if silent and self.examples:
            self.dropped["silent"] += len(self.examples)
            self.examples = []

        empty = sorted({n for one in self.examples for _, value in one.answers if _mark(value) == "held" for n in value[3]})

        def looked_at(number: int, answer: tuple[str, Any]) -> tuple[str, Any]:
            kind, value = answer
            if _mark(value) == "held":
                return kind, (*value[:3], empty)
            names = sorted(changing[number])
            if names and (value is None or _mark(value) == "printed" or (_mark(value) == "changed" and [name for name, _ in value[1]] != names)):
                return "ok", ("changed", [[name, None] for name in names], "")
            return ("ok", ("printed", "", "")) if value is None and number in printing else (kind, value)

        for one in self.examples:
            like = [looked_at(number, answer) for (number, _), answer in zip(one.case["steps"], one.answers, strict=True)]
            if like != one.answers:
                one.answers = like if self.block.condition else ask(self.block, one.case, self.program, like)

    def _drop_huge(self) -> None:
        """A system without a solution gives 3e16 or an exception: that depends on how the program rounds.

        ``energy(mass)`` is always that big, so an answer is also compared with the usual one here.
        """
        sizes = [
            max((abs(x) for _, value in one.answers for x in _numbers_in(value) if isinstance(x, float) and math.isfinite(x)), default=0.0)
            for one in self.examples
        ]
        usual = statistics.median(sizes) if sizes else 0.0
        good = [one for one, size in zip(self.examples, sizes, strict=True) if size <= HUGE * max(usual, one.scale)]
        if len(good) < len(sizes):
            self.dropped["huge"] = len(sizes) - len(good)
            self.examples = good

    def _find_scales(self) -> None:
        """For each example, a number whose billionth part does not matter in the answer.

        A sum cannot be more exact than the biggest number in it. But an answer may be much smaller than the data,
        such as the days in 1.7e9 seconds, and then a billionth of the data hides any mistake. How exact such answers
        are is seen from what a trifle in the data changes in them.

        Whole numbers are never changed. There the usual size of the answers has to tell, but the squares of numbers
        up to ten million may leave more, and in answers from them less than a tenth is rare. Of ``sum(x - mean)``
        rounding leaves nothing but its own mistakes, other ones in every right program. They are as small as the
        charge of an electron, so in both cases nobody is asked for more than before.
        """
        numbers = [[*map(abs, _measured(one.answers))] for one in self.examples]
        sizes = [max(some, default=0.0) for some in numbers]
        exact = all(number.is_integer() for some in numbers for number in some)
        size = max(sizes, default=0.0) if exact else _nearly_biggest(sizes)
        change = _nearly_biggest([one.change for one in self.examples])
        whole = max((one.still for one in self.examples), default=0.0)
        unsure = not exact and (whole > 0 or change < size * TINY / 100)
        rest = max(1e-6, 1e-13 * whole) if unsure else 0.0
        if change < size / 100 and size >= rest:
            least, usual = min(1.0, 1000 * size), 10_000 * size
            for one in self.examples:
                still = one.still if size > 0.1 and one.still < 1e7 else min(one.still, usual)
                one.scale = max(least, min(one.scale, max(still, change / TINY, one.change / TINY)))
        even = len({*map(len, numbers)}) == 1  # ``E`` of each ``wave, E``, but not of lists of any length
        self._allow_roots(numbers, even, rest)
        near = [self._rule.step or self._rule.near * 1e-3 * one.scale for one in self.examples]
        same_place = zip(*numbers, strict=True) if even else [sizes]
        self.tiny = not exact and any(any(some) and all(map(operator.le, some, near)) for some in same_place)

    def _allow_roots(self, numbers: list[list[float]], even: bool, rest: float) -> None:
        """Where the answer is nothing, a right program may have the root of what rounding has left there.

        That is the 8th digit and not the 16th one: the deviation of five equal numbers near 170 is 0.0 or 0.0000019,
        the angle between (1, 1) and (4, 4) is 0.0 or 0.0000012 of a degree. It is less than a millionth of the usual
        answer, but a point one step away from a line may be a thousand steps along it. So a thousandth is nothing there
        too, when no other answer is that small. Of several numbers that are nothing together the biggest root counts,
        but at most a tenth of the biggest number in the place of each, unless that one is only rounding.

        A number may be nothing in all examples: ``f([x] * 5)``. It is less than what is compared at all, or than ``rest``,
        which may be only rounding. There is no usual answer then, and the data have to tell. When the answers have no
        other numbers, which would be compared less exactly for it, there is more room. But a hundredth is nothing only
        among big numbers.
        """
        pairs = [[(number, one.change) for number in some] for one, some in zip(self.examples, numbers, strict=True)]
        places: list[tuple[float, float, float, float]] = []
        data = _nearly_biggest([one.scale for one in self.examples])
        rest = max(rest, self._rule.near * 1e-3 * data)
        alone = _nearly_biggest([*itertools.chain(*numbers)]) <= rest
        never = max(5e-7 * data, min(9e-3, (1e-4 if alone else 5e-6) * data))
        for place in zip(*pairs, strict=True) if even else [[*itertools.chain(*pairs)]]:
            usual, biggest = _nearly_biggest([number for number, _ in place]), max((number for number, _ in place), default=0.0)
            root, left, dust = (never, 0.0, rest) if usual <= rest else (1e-3 * usual, 1e-5 * usual, 1e-10 * usual)
            root = min([root, *(number / 10 for number, moved in place if not _is_nothing(number, moved, left, dust))])
            places.append((root, biggest / 10 if biggest > rest else math.inf, left, dust))
        for one, some in zip(self.examples, numbers, strict=True):
            roots, limits = [], []
            for number, (root, limit, left, dust) in zip(some, places if even else places * len(some), strict=True):
                if _is_nothing(number, one.change, left, dust):
                    roots.append(root)
                    limits.append(limit)
                else:
                    limits.append(number / 100)
            if roots:
                one.scale = max(one.scale, 1e3 / self._rule.near * min(max(roots), *limits))


def _is_nothing(number: float, change: float, left: float, dust: float) -> bool:
    """Whether this answer may be only what rounding has left. ``change`` is what a trifle in the data adds to it.

    Sometimes that is only a trifle of the 4e-17 that rounding has left, so nothing up to ``dust`` counts as an answer.
    Whole numbers are never changed. From them the reference may have a root of rounding itself, which is less than
    ``left``, and that is never as short as 0.0002.
    """
    if number <= dust:
        return True
    return number <= 1e-6 * change / TINY if change else number <= left and number != round(number, 6)


def _nearly_biggest(numbers: list[float]) -> float:
    """One of ten may be bigger: it does not say much about the others."""
    return sorted(numbers)[len(numbers) * 9 // 10] if numbers else 0.0


def _word(answers: Answers) -> str:
    """An answer without numbers, which many examples may have: ``None``, ``True`` or "немає". In a condition, all that was answered."""
    with contextlib.suppress(ValueError):  # 10 ** 5000
        text = repr([value[2] if _mark(value) == "held" else (kind, value) for kind, value in answers])
        return "" if any(map(str.isdigit, text)) else text
    return ""


def _is_beyond(again: Answers, answers: Answers) -> bool:
    """Whether the reference refuses now, or gives an answer of another kind: ``None`` instead of a number."""
    kinds, others = ([type(value) if kind == "ok" else kind for kind, value in some] for some in (again, answers))
    return kinds != others


def _plain_data(case: Case) -> Iterator[Any]:
    for _, value in _all_data(case):
        with contextlib.suppress(_Unclear):
            yield _Reader().read(value)


def _finite(values: Iterable[Any]) -> bool:
    floats = (number for value in values for number in _numbers_in(value) if isinstance(number, (float, complex)))
    return all(map(cmath.isfinite, floats))


# --- the record as text -----------------------------------------------------------------


class _Writer(wire.Codec):
    """Functions and classes that a description may name are written by their names: ``math.sin``."""

    def encode_other(self, value: Any, depth: int) -> Any:
        module, path = libraries.place_of(value)
        owner = getattr(value, "__objclass__", None)
        if not path and owner is not None and getattr(owner, value.__name__, None) is value:  # ``str.upper``
            module, path = libraries.place_of(owner)
            path = [*path, value.__name__]
        if path:
            return {"t": "place", "v": [module, *path]}
        return super().encode_other(value, depth)

    def decode_other(self, tag: str, data: dict[str, Any]) -> Any:
        if tag != "place":
            return super().decode_other(tag, data)
        module, *path = data["v"]
        if module.partition(".")[0] not in _KNOWN:
            raise wire.ProtocolError("unknown module")
        return functools.reduce(getattr, path, importlib.import_module(module))


_KNOWN = frozenset({"builtins", *MODULES, *LIBRARIES.values()})


class _Snapshot(_Writer):
    """Writes data down only to compare them later, and puts the objects of the program among them aside."""

    def __init__(self, objects: dict[int, Any]) -> None:
        super().__init__()
        self._objects = objects

    def encode_other(self, value: Any, depth: int) -> Any:
        if is_remote(value) or issubclass(type(value), Missing):
            self._objects[id(value)] = value
            return {"t": "object", "v": id(value)}
        return super().encode_other(value, depth)


def _frozen(value: Any, objects: dict[int, Any] | None = None) -> bytes:
    """All of the data, to see later whether they have changed. Nothing if they are not only data."""
    if "numpy" not in sys.modules:  # it would write an array without its shape
        with contextlib.suppress(ValueError):  # a date, an object of the program
            return marshal.dumps(value, 2)
    with contextlib.suppress(wire.NotPlainError):
        return b"".join(_Snapshot({} if objects is None else objects).message([value]))
    return b""


def _packed(block: Block, case: Case, answers: Answers, scale: float) -> bytes:
    try:
        return b"".join(_Writer().message([case, answers, scale]))
    except wire.NotPlainError:
        for name, value in _all_data(case):
            try:
                _Writer().message(value)
            except wire.NotPlainError as error:
                kind = re.search(r"of type (\w+)$", str(error))
                why = f"є значення типу {kind[1]}, а записати можна лише звичайні дані: числа, тексти, списки" if kind else "надто глибоко вкладені або завеликі дані"
                raise LineError(block.lines.get(name, block.last_line), f"у прикладі {why}") from None
        raise LineError(block.last_line, "відповідь еталона завелика або надто глибоко вкладена") from None


def store(record: Record) -> str:
    """The examples and the answers as a text: the format of messages, one for each example, nothing that is run."""
    parts = [_packed(record.block, one.case, one.answers, one.scale) for one in record.examples]
    return base64.b64encode(bytes([record.bools]) + b"".join(parts)).decode("ascii")


def restore(text: str) -> tuple[list[Example], bool]:
    data = memoryview(base64.b64decode(text, validate=True))
    found, start = [], 1
    while start < len(data):
        size, raw = wire._HEADER.unpack_from(data, start)
        start += wire._HEADER.size
        message = wire.parse(bytes(data[start : start + size]), bytes(data[start + size : start + size + raw]))
        found.append(Example(*_Writer().unpack(message)))
        start += size + raw
    return found, data[0] == 1


# --- what the teacher has to know about the answers -------------------------------------


def told(record: Record) -> dict[str, Any]:
    """What a program may guess in this check, what is not compared there, and what is, though nobody expects it."""
    block, given = record.block, [one.answers for one in record.examples]
    asks, tells = _asks(given) if block.script else ("", "")
    signs, layout = _printing(given)
    order = any(map(_is_unordered, _inside([value for answers in given for _, value in answers])))
    loose = [name for name, some in {"order": order, "layout": layout}.items() if some]
    return {"asks": asks, "tells": tells, "always": _always(record, given), "signs": signs, "loose": loose}


def _always(record: Record, given: Sequence[Answers]) -> str:
    """The answer that is right in all examples: ``is_armstrong(integers(100, 999))`` seldom says yes."""
    block = record.block
    if len(given) < 2 or block.scenario or block.condition or block.raises:
        return ""
    if block.script and any(map(str.strip, _texts(bare := _without_prompts(given, alike=True)))):
        given = bare
    rule, scales = Rule(step=block.unit, bools=record.bools), [one.scale for one in record.examples]
    alike = all(agree(given[0], answers, rule, scale, scenario=False) for answers, scale in zip(given, scales, strict=True))
    return said(block, given[0]) if alike else ""


def _is_unordered(value: Any) -> bool:
    """Pairs of a dictionary and rows with labels are compared in any order."""
    items = {"map": 1, "table": 2}.get(_mark(value))
    return items is not None and len(value[items]) > 1 and not (items == 2 and value[3])


def _printing(given: Sequence[Answers]) -> tuple[str, bool]:
    """Lines like ``-----`` that stand beside words in every example, and whether the places of the words may matter."""
    printed = [value for answers in given for _, value in answers if _mark(value) == "printed"]
    if not printed or len(printed) != len(given):
        return "", False
    texts = [value[1][value[3][-1] if len(value) > 3 and value[3] else 0 :].strip("\n") for value in printed]
    lines = [[line.strip() for line in text.splitlines() if line.strip()] for text in texts]
    words = re.compile(r"[^\W_]").search
    common = [line for line in lines[0] if not words(line) and all(line in some for some in lines)]
    layout = any(len(some) > 1 or "  " in text or text[:1] == " " for some, text in zip(lines, texts, strict=True))
    return _quoted(common, 3) if any(map(words, texts)) else "", layout


# --- the two runs -----------------------------------------------------------------------


def run(number: int, name: str) -> None:
    """One check. The suite that the host writes has a test for each: ``def test_0(): run(0, "solution")``.

    What it finds goes into the report of the judge, also when the program does not live to the end.
    """
    __tracebackhide__ = True
    peer: Any = replaced.PEER
    check, result = peer.job["checks"][number], {}
    peer.results[str(number)] = result
    with _typing([], io.StringIO()):  # nobody types anything in, until an example says so
        try:
            if peer.job["mode"] == "make":
                _make(check, name, peer, result)
            else:
                _compare(check, name, result)
        except StudentGoneError:
            result.setdefault("broke_on", "")  # while it was loaded
            raise
        except LineError as error:
            result.update(line=error.line, error=_short(_visible(str(error)), MAX_SAID))
            pytest.fail(f"line {error.line}: {error}", pytrace=False)


def _make(check: dict[str, Any], name: str, peer: Any, result: dict[str, Any]) -> None:
    """The trial run: examples and the answers of the reference."""
    __tracebackhide__ = True
    job = peer.job
    block = Block(check["text"], check["uses"], check["line"])
    used = sum(len(other.get("data", "")) for other in peer.results.values()) * 3 // 4
    move = functools.partial(peer.tell, "way")
    move(0)
    program, peer.borrowed = _loaded(name, check["uses"]), ""
    record = Record(
        block, job["seed"], job["count"], program, job["budget_ms"], lambda: peer.student_ms,
        room=MAX_RECORD - used, own_s=MAX_OWN_S / len(job["only"]), hurry=peer.hurry, move=move,
    )
    try:
        record.make()
    except StudentGoneError:
        result["broke_on"] = _example(block, record.current)
        raise
    if peer.borrowed:
        raise LineError(block.last_line, f"файл «{peer.borrowed}» прийшов разом з еталоном, у студента його може не бути")
    if record.stopped == "big":
        result["stopped"] = "big"
        pytest.fail("the examples are too big", pytrace=False)
    result.update(
        examples=len(record.examples),
        typed=block.script,
        dropped=dict(record.dropped),
        refusal=_short(_visible(record.refusal), MAX_SAID),
        tiny=record.tiny,
        live=sorted(record.live),
        edge=_short(_example(block, record.edge).replace("\n", "; "), 200) if record.edge else "",
        stopped=record.stopped,
        shown=[[_example(block, one.case), said(block, one.answers)] for one in map(record.examples.__getitem__, _ten(len(record.examples)))],
        data=store(record),
        **told(record),
    )


def _compare(check: dict[str, Any], name: str, result: dict[str, Any]) -> None:
    """A submission gets the same examples, from the simplest one."""
    __tracebackhide__ = True
    block = Block(check["text"], check["uses"], check["line"], check["live"])
    recorded, bools = restore(check["data"])
    rule = Rule(step=block.unit, bools=bools)
    result.update(examples=len(recorded), wrong=0)
    program = _loaded(name, check["uses"])
    typed: list[Answers] = []

    def compare(one: Example, got: Answers, expected: Answers) -> None:
        step = differs_at(got, expected, rule, one.scale, scenario=block.scenario)
        if step is None:
            return
        result["wrong"] += 1
        if result["wrong"] == 1:
            nothing = block.scenario and expected[step][1] is None
            labels = "map" in (_mark(got[step][1]), _mark(expected[step][1]))
            result.update(
                example=_example(block, one.case | {"steps": one.case["steps"][: step + 1]}),
                got=said(block, got[: step + 1], labels=labels),
                expected="без винятку" if nothing else said(block, expected[: step + 1], labels=labels),
            )

    try:
        for one in recorded:
            got = ask(block, one.case, program, one.answers)
            if block.script:
                typed.append(_shortened(got, one, rule))
            else:
                compare(one, got, one.answers)
    except StudentGoneError:
        result["broke_on"] = _example(block, one.case)
        raise
    finally:
        for other, got, expected in _as_it_asks(typed, recorded, rule):
            compare(other, got, expected)
        if "broke_on" in result:
            result.setdefault("expected", said(block, one.answers))
    if result["wrong"]:
        pytest.fail(f"{result['wrong']} of {len(recorded)} examples", pytrace=False)


def _example(block: Block, case: Case) -> str:
    text = block.show(case)
    return _short(_visible(text), MAX_SHOWN) if text.strip() else "(порожній рядок)"


def _ten(count: int) -> Iterable[int]:
    """The examples to show to a teacher: the simplest five and five from all the others, up to the last one."""
    return range(count) if count <= 10 else [*range(5), *(4 + (count - 5) * part // 5 for part in range(1, 6))]
