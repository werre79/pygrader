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
import builtins
import collections
import contextlib
import copy
import datetime
import hashlib
import importlib
import math
import random
import string
import sys
import traceback
from collections.abc import Callable, Iterator, Sequence
from collections.abc import Set as AbstractSet
from typing import Any

MAX_ITEMS = 10_000  # in one list or text
MAX_ALL_ITEMS = 100_000  # in one example
MAX_ACTIONS = 12
LONG_TEXT = 40
FRUITLESS_TRIES, FRUITLESS_ITEMS = 400, 1_000_000  # after so many without a new example there are no others

# {"data": {name: value}, "steps": [(number of the action, {name: value})]}
Case = dict[str, Any]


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
        self._made = [0]  # items in all lists and texts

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
        reach = max(3, (high - low) * int(source.size * 100) // 100)
        return source.chance.randint(max(low, simplest - reach), min(high, simplest + reach))


class floats(Data):
    def __init__(self, low: Any, high: Any) -> None:
        self.low, self.high = low, high

    def draw(self, source: Source) -> float:
        low, high = map(float, source.limits(self.low, self.high))
        if not (math.isfinite(low) and math.isfinite(high)):
            raise Refusal("межі floats мають бути звичайними числами")
        if source.edge:
            few = {low, high, -1.0, -0.5, 0.0, 0.1, 0.5, 1.0, 2.0}
            return source.chance.choice(sorted(x for x in few if low <= x <= high))
        digits = source.chance.randint(0, 2)
        if 0 < high - low < 1:  # 0.001 needs more of them
            digits += math.ceil(-math.log10(high - low))
        return min(max(round(source.chance.uniform(low, high), digits) + 0.0, low), high)  # never -0.0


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
                key = repr(item)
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


class _Line:
    """Code that asks the program: ``tree`` has a name in place of every part that is data."""

    def __init__(self, block: Block, node: Any) -> None:
        self.given, self.changed = _given(node)
        if isinstance(node, ast.AugAssign):
            self.changed |= self.given
        holes = _Holes(block)
        self.tree = holes.visit(node)
        self.holes = holes.found
        self.data = _names(self.tree) - block.program  # also names of functions and modules of Python
        self.code = block.compiled(copy.deepcopy(self.tree), "eval" if isinstance(self.tree, ast.expr) else "exec")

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
    """The lines of one check. ``uses`` are the names that it takes from the program."""

    def __init__(self, text: str, uses: Sequence[str], line: int) -> None:
        self.text, self.uses, self.line = text, tuple(uses), line
        *before, last = ast.parse(text).body
        assert isinstance(last, ast.Expr)
        value: Any = last.value
        word = value.func.id if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) else ""
        self.script = word == "keyboard"
        self.raises: str | None = None
        actions = _actions(last)
        if word == "raises":
            self.raises, value = ast.unparse(value.args[0]), value.args[1]
            actions = [value]
        self.scenario = len(actions) > 1

        self._number = 0
        self._libraries = {short: name for short, name in LIBRARIES.items() if any(short in _names(n) for n in (*before, last))}
        self._prepared: list[tuple[str, Any]] = []  # done once for an example; with a name, the value is kept
        self.repeated: list[_Line] = []  # constants and functions: done again before the program is asked
        self.asked: list[_Line] = []  # the lines before the last one that ask the program
        self._drawn: set[str] = set()  # variables that differ from example to example
        self.program = set(uses)  # what only the program can give
        self.again: set[str] = set()  # among them, names that got other data after the program had seen the first
        self.seen: set[str] = set()  # data that the program has got, and may have changed
        for node in before:
            self._sort(node)
        answers = self.program | self.seen
        self.condition = not self.scenario and self.raises is None and _is_condition(value, answers)
        self.unit = max(_unit(action, answers) for action in actions)
        if self.script:
            actions = []
            self._prepared.append(("typed", self.compiled(_Values().visit(value), "eval")))
        self.actions = [_Line(self, action) for action in actions]
        self._drop_what_nobody_needs()
        lines = [*self.repeated, *self.asked, *self.actions]
        names = dict.fromkeys(name for one in lines for name in sorted(one.data))
        self._kept = [name for name in names if name in self._drawn]
        givers = collections.Counter(name for one in self.repeated for name in one.given)
        self._constants = {
            name: one.constant
            for one in self.repeated
            for name in one.given
            if one.constant is not None and givers[name] == 1
        }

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
        data = {}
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
            return "\n".join(case["steps"][0][1]["typed"])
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


def _is_condition(node: ast.expr, answers: AbstractSet[str]) -> bool:
    """Whether the line says how an answer has to be: ``0 <= i <= len(xs)``, but not ``Point(1) == Point(2)``.

    The program may answer the second question with ``False`` and be right.
    """
    if isinstance(node, ast.Compare):
        if len(node.ops) > 1 or not _names(node.comparators[0]) & answers:
            return True
        return not (_names(node.left) & answers or isinstance(node.ops[0], (ast.In, ast.NotIn)))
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
    return _parsed(text) if isinstance(value, (int, float, complex)) else ast.Name(text, ast.Load())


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
    return repr(value)


def _size(value: Any) -> int:
    """How complicated a value looks."""
    if value is None or isinstance(value, bool):
        return 1
    if isinstance(value, (int, float, complex)):
        text = repr(value)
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
            values = [*case["data"].values(), *(value for number, new in case["steps"] for value in (number, *new.values()))]
            key = hashlib.sha256(_code(values).encode("utf-8", "surrogatepass")).digest()
        if not key or key in seen:
            misses += 1
            lost += source.items
            continue
        seen.add(key)
        misses = lost = 0
        yield case
